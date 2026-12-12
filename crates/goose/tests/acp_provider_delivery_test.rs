use agent_client_protocol::schema::v1::{
    ContentBlock, ContentChunk, InitializeRequest, InitializeResponse, NewSessionRequest,
    NewSessionResponse, PromptRequest, PromptResponse, SessionId, SessionNotification,
    SessionUpdate, StopReason, TextContent, Usage,
};
use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::{on_receive_request, Agent as SacpAgent, ByteStreams, ConnectionTo};
use futures::StreamExt;
use goose::acp::{AcpProvider, AcpProviderConfig};
use goose::config::GooseMode;
use goose::conversation::message::{Message, MessageContent};
use goose::providers::base::Provider;
use oi_kit_providers::conversation::token_usage::ProviderUsage;
use oi_kit_providers::model::ModelConfig;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::{sleep, timeout, Duration};
use tokio_util::compat::{TokioAsyncReadCompatExt, TokioAsyncWriteCompatExt};

const SESSION: &str = "scripted-session";

enum PromptScript {
    ChunksThenEndTurn(usize),
    EndTurnThenChunk(&'static str),
    Text(&'static str),
    Fail,
    ChunkThenNeverAnswer(&'static str),
}

fn text_chunk(cx: &ConnectionTo<agent_client_protocol::Client>, text: impl Into<String>) {
    cx.send_notification(SessionNotification::new(
        SessionId::new(SESSION),
        SessionUpdate::AgentMessageChunk(ContentChunk::new(ContentBlock::Text(TextContent::new(
            text,
        )))),
    ))
    .expect("agent should send a chunk");
}

type NotificationCallback = Arc<dyn Fn(SessionNotification) + Send + Sync>;

async fn connect(scripts: Vec<PromptScript>) -> (AcpProvider, JoinHandle<()>) {
    connect_observed(scripts, None).await
}

async fn connect_observed(
    scripts: Vec<PromptScript>,
    notification_callback: Option<NotificationCallback>,
) -> (AcpProvider, JoinHandle<()>) {
    let (client_read, agent_write) = tokio::io::duplex(64 * 1024);
    let (agent_read, client_write) = tokio::io::duplex(64 * 1024);
    let scripts = Arc::new(Mutex::new(VecDeque::from(scripts)));

    let agent = tokio::spawn(async move {
        let _ = SacpAgent
            .builder()
            .name("scripted-agent")
            .on_receive_request(
                async |_req: InitializeRequest, responder, _cx| {
                    responder.respond(InitializeResponse::new(ProtocolVersion::LATEST))
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async |_req: NewSessionRequest, responder, _cx| {
                    responder.respond(NewSessionResponse::new(SessionId::new(SESSION)))
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |_req: PromptRequest, responder, cx| {
                    let script = scripts
                        .lock()
                        .unwrap()
                        .pop_front()
                        .expect("unexpected prompt");
                    match script {
                        PromptScript::ChunksThenEndTurn(count) => {
                            for i in 0..count {
                                text_chunk(&cx, format!("chunk-{i};"));
                            }
                            responder.respond(
                                PromptResponse::new(StopReason::EndTurn)
                                    .usage(Usage::new(30, 10, 20)),
                            )
                        }
                        PromptScript::EndTurnThenChunk(text) => {
                            responder.respond(PromptResponse::new(StopReason::EndTurn))?;
                            text_chunk(&cx, text);
                            Ok(())
                        }
                        PromptScript::Text(text) => {
                            text_chunk(&cx, text);
                            responder.respond(PromptResponse::new(StopReason::EndTurn))
                        }
                        PromptScript::ChunkThenNeverAnswer(text) => {
                            text_chunk(&cx, text);
                            let _unanswered = responder;
                            std::future::pending::<()>().await;
                            Ok(())
                        }
                        PromptScript::Fail => responder.respond_with_error(
                            agent_client_protocol::Error::internal_error().data("scripted failure"),
                        ),
                    }
                },
                on_receive_request!(),
            )
            .connect_to(ByteStreams::new(
                agent_write.compat_write(),
                agent_read.compat(),
            ))
            .await;
    });

    let provider = AcpProvider::connect_with_transport(
        "scripted-acp".to_string(),
        GooseMode::default(),
        AcpProviderConfig {
            command: "unused".into(),
            args: vec![],
            env: vec![],
            env_remove: vec![],
            work_dir: std::env::temp_dir(),
            mcp_servers: vec![],
            session_mode_id: None,
            session_config_options: vec![],
            model_config_option_id: None,
            mode_mapping: HashMap::new(),
            notification_callback,
        },
        ByteStreams::new(client_write.compat_write(), client_read.compat()),
    )
    .await
    .expect("provider should connect to the scripted agent");

    (provider, agent)
}

struct Turn {
    text: String,
    usage: Option<ProviderUsage>,
    errored: bool,
}

async fn run_turn(provider: &AcpProvider, prompt: &str, read_delay: Duration) -> Turn {
    let model = ModelConfig::new("test-model");
    let messages = [Message::user().with_text(prompt)];
    let mut stream = provider
        .stream(&model, "", &messages, &[])
        .await
        .expect("prompt should be sent");

    let mut turn = Turn {
        text: String::new(),
        usage: None,
        errored: false,
    };
    while let Some(item) = stream.next().await {
        match item {
            Ok((message, usage)) => {
                for content in message.iter().flat_map(|m| m.content.iter()) {
                    if let MessageContent::Text(text) = content {
                        turn.text.push_str(&text.text);
                    }
                }
                if usage.is_some() {
                    turn.usage = usage;
                }
            }
            Err(_) => turn.errored = true,
        }
        sleep(read_delay).await;
    }
    turn
}

#[tokio::test]
async fn slow_consumer_receives_every_chunk_and_the_usage() {
    let (provider, agent) = connect(vec![PromptScript::ChunksThenEndTurn(200)]).await;

    let turn = run_turn(&provider, "go", Duration::from_millis(1)).await;

    let expected: String = (0..200).map(|i| format!("chunk-{i};")).collect();
    assert_eq!(turn.text, expected);
    let usage = turn.usage.expect("completion should carry usage");
    assert_eq!(usage.usage.total_tokens, Some(30));
    assert!(!turn.errored);

    drop(provider);
    agent.abort();
}

// The race needs the stream's reader to fall behind the dispatch loop, so one
// connection only shows it some of the time.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chunk_after_prompt_response_stays_out_of_the_finished_turn() {
    for attempt in 0..100 {
        let (seen_tx, mut seen_rx) = mpsc::unbounded_channel();
        let callback: NotificationCallback = Arc::new(move |notification| {
            let _ = seen_tx.send(notification);
        });
        let (provider, agent) = connect_observed(
            vec![
                PromptScript::EndTurnThenChunk("after-response"),
                PromptScript::Text("second-turn"),
            ],
            Some(callback),
        )
        .await;

        let first = run_turn(&provider, "first", Duration::ZERO).await;
        assert_eq!(first.text, "", "attempt {attempt}");
        assert!(!first.errored, "attempt {attempt}");

        // The second prompt must not start before the client has handled the
        // post-response chunk, or that chunk rightly belongs to the second turn.
        timeout(Duration::from_secs(5), seen_rx.recv())
            .await
            .expect("the post-response chunk should reach the client")
            .expect("notification channel open");

        let second = run_turn(&provider, "second", Duration::ZERO).await;
        assert_eq!(second.text, "second-turn", "attempt {attempt}");
        assert!(!second.errored, "attempt {attempt}");

        drop(provider);
        agent.abort();
    }
}

#[tokio::test]
async fn prompt_error_response_ends_the_turn_and_keeps_the_connection() {
    let (provider, agent) =
        connect(vec![PromptScript::Fail, PromptScript::Text("recovered")]).await;

    let failed = run_turn(&provider, "first", Duration::ZERO).await;
    assert!(failed.errored);

    let recovered = run_turn(&provider, "second", Duration::ZERO).await;
    assert_eq!(recovered.text, "recovered");
    assert!(!recovered.errored);

    drop(provider);
    agent.abort();
}

#[tokio::test]
async fn agent_closing_before_answering_ends_the_turn_with_an_error() {
    let (provider, agent) = connect(vec![PromptScript::ChunkThenNeverAnswer("partial")]).await;

    let model = ModelConfig::new("test-model");
    let messages = [Message::user().with_text("go")];
    let mut stream = provider
        .stream(&model, "", &messages, &[])
        .await
        .expect("prompt should be sent");

    let (first, _) = stream
        .next()
        .await
        .expect("the chunk should arrive")
        .expect("the chunk should not be an error");
    assert_eq!(first.expect("chunk message").as_concat_text(), "partial");

    agent.abort();
    let _ = agent.await;

    let errored = timeout(Duration::from_secs(5), async {
        let mut errored = false;
        while let Some(item) = stream.next().await {
            errored |= item.is_err();
        }
        errored
    })
    .await
    .expect("the turn should end once the agent is gone");
    assert!(errored, "the turn should end with an error");
}
