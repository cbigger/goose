use agent_client_protocol::schema::v1::{
    Content, ContentBlock, ContentChunk, InitializeRequest, InitializeResponse, NewSessionRequest,
    NewSessionResponse, PermissionOption, PermissionOptionKind, PromptRequest, PromptResponse,
    RequestPermissionOutcome, RequestPermissionRequest, SessionId, SessionNotification,
    SessionUpdate, StopReason, TextContent, ToolCall, ToolCallContent, ToolCallStatus,
    ToolCallUpdate, ToolCallUpdateFields, ToolKind, Usage,
};
use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::{on_receive_request, Agent as SacpAgent, ByteStreams, Client};
use futures::StreamExt;
use goose::acp::{AcpProvider, AcpProviderConfig};
use goose::config::GooseMode;
use goose::conversation::message::{Message, MessageContent};
use goose::permission::permission_confirmation::PrincipalType;
use goose::permission::{Permission, PermissionConfirmation};
use goose::providers::base::{AgentInitiatedEvent, Provider};
use oi_kit_providers::conversation::token_usage::ProviderUsage;
use oi_kit_providers::model::ModelConfig;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::{sleep, timeout, Duration};
use tokio_util::compat::{TokioAsyncReadCompatExt, TokioAsyncWriteCompatExt};

const SESSION: &str = "scripted-session";
const WAIT: Duration = Duration::from_secs(5);

enum PromptScript {
    ChunksThenEndTurn(usize),
    EndTurnThenChunk(&'static str),
    Text(&'static str),
    Fail,
    ChunkThenNeverAnswer(&'static str),
    Updates {
        before: Vec<SessionUpdate>,
        after: Vec<SessionUpdate>,
    },
    EndTurnThenPermission(&'static str),
}

type PermissionResult = Result<RequestPermissionOutcome, String>;

struct Harness {
    provider: AcpProvider,
    agent: JoinHandle<()>,
    permission_results: mpsc::UnboundedReceiver<PermissionResult>,
}

impl Harness {
    async fn permission_result(&mut self) -> PermissionResult {
        timeout(WAIT, self.permission_results.recv())
            .await
            .expect("the agent should get an answer to its permission request")
            .expect("agent still running")
    }

    fn finish(self) {
        drop(self.provider);
        self.agent.abort();
    }
}

fn text_update(text: impl Into<String>) -> SessionUpdate {
    SessionUpdate::AgentMessageChunk(ContentChunk::new(ContentBlock::Text(TextContent::new(
        text,
    ))))
}

fn send_updates(
    cx: &agent_client_protocol::ConnectionTo<Client>,
    updates: Vec<SessionUpdate>,
) -> Result<(), agent_client_protocol::Error> {
    for update in updates {
        cx.send_notification(SessionNotification::new(SessionId::new(SESSION), update))?;
    }
    Ok(())
}

fn tool_output(text: &str) -> Vec<ToolCallContent> {
    vec![ToolCallContent::Content(Content::new(ContentBlock::Text(
        TextContent::new(text),
    )))]
}

fn permission_request(tool_call_id: &str) -> RequestPermissionRequest {
    RequestPermissionRequest::new(
        SessionId::new(SESSION),
        ToolCallUpdate::new(
            tool_call_id.to_string(),
            ToolCallUpdateFields::new()
                .title("Run build")
                .raw_input(serde_json::json!({"cmd": "make"})),
        ),
        vec![
            PermissionOption::new("allow", "Allow", PermissionOptionKind::AllowOnce),
            PermissionOption::new("reject", "Reject", PermissionOptionKind::RejectOnce),
        ],
    )
}

async fn connect(scripts: Vec<PromptScript>) -> Harness {
    connect_in_mode(scripts, GooseMode::default()).await
}

async fn connect_in_mode(scripts: Vec<PromptScript>, goose_mode: GooseMode) -> Harness {
    let (client_read, agent_write) = tokio::io::duplex(64 * 1024);
    let (agent_read, client_write) = tokio::io::duplex(64 * 1024);
    let scripts = Arc::new(Mutex::new(VecDeque::from(scripts)));
    let (permission_tx, permission_results) = mpsc::unbounded_channel();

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
                            send_updates(
                                &cx,
                                (0..count)
                                    .map(|i| text_update(format!("chunk-{i};")))
                                    .collect(),
                            )?;
                            responder.respond(
                                PromptResponse::new(StopReason::EndTurn)
                                    .usage(Usage::new(30, 10, 20)),
                            )
                        }
                        PromptScript::EndTurnThenChunk(text) => {
                            responder.respond(PromptResponse::new(StopReason::EndTurn))?;
                            send_updates(&cx, vec![text_update(text)])
                        }
                        PromptScript::Text(text) => {
                            send_updates(&cx, vec![text_update(text)])?;
                            responder.respond(PromptResponse::new(StopReason::EndTurn))
                        }
                        PromptScript::ChunkThenNeverAnswer(text) => {
                            send_updates(&cx, vec![text_update(text)])?;
                            let _unanswered = responder;
                            std::future::pending::<()>().await;
                            Ok(())
                        }
                        PromptScript::Fail => responder.respond_with_error(
                            agent_client_protocol::Error::internal_error().data("scripted failure"),
                        ),
                        PromptScript::Updates { before, after } => {
                            send_updates(&cx, before)?;
                            responder.respond(PromptResponse::new(StopReason::EndTurn))?;
                            send_updates(&cx, after)
                        }
                        PromptScript::EndTurnThenPermission(tool_call_id) => {
                            responder.respond(PromptResponse::new(StopReason::EndTurn))?;
                            let requester = cx.clone();
                            let results = permission_tx.clone();
                            cx.spawn(async move {
                                let result = requester
                                    .send_request(permission_request(tool_call_id))
                                    .block_task()
                                    .await
                                    .map(|response| response.outcome)
                                    .map_err(|error| error.to_string());
                                let _ = results.send(result);
                                Ok(())
                            })
                        }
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
        goose_mode,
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
            notification_callback: None,
        },
        ByteStreams::new(client_write.compat_write(), client_read.compat()),
    )
    .await
    .expect("provider should connect to the scripted agent");

    Harness {
        provider,
        agent,
        permission_results,
    }
}

struct Turn {
    text: String,
    messages: Vec<Message>,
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
        messages: Vec::new(),
        usage: None,
        errored: false,
    };
    while let Some(item) = stream.next().await {
        match item {
            Ok((message, usage)) => {
                if let Some(message) = message {
                    turn.text.push_str(&message.as_concat_text());
                    turn.messages.push(message);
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

async fn next_late_event(
    events: &mut mpsc::UnboundedReceiver<AgentInitiatedEvent>,
) -> AgentInitiatedEvent {
    timeout(WAIT, events.recv())
        .await
        .expect("a late event should arrive")
        .expect("late events still open")
}

async fn next_late_message(events: &mut mpsc::UnboundedReceiver<AgentInitiatedEvent>) -> Message {
    match next_late_event(events).await {
        AgentInitiatedEvent::Message(message) => message,
        AgentInitiatedEvent::RunEnded => panic!("expected a late message, got the end of the run"),
    }
}

fn content_json(message: &Message) -> serde_json::Value {
    serde_json::json!({
        "role": message.role,
        "content": message.content,
    })
}

fn tool_work(tool_call_id: &str) -> Vec<SessionUpdate> {
    vec![
        text_update("starting the build"),
        SessionUpdate::AgentThoughtChunk(ContentChunk::new(ContentBlock::Text(TextContent::new(
            "it should pass",
        )))),
        SessionUpdate::ToolCall(
            ToolCall::new(tool_call_id.to_string(), "Run build")
                .kind(ToolKind::Execute)
                .status(ToolCallStatus::InProgress)
                .raw_input(serde_json::json!({"cmd": "make"}))
                .content(tool_output("compiling")),
        ),
        SessionUpdate::ToolCallUpdate(ToolCallUpdate::new(
            tool_call_id.to_string(),
            ToolCallUpdateFields::new()
                .status(ToolCallStatus::Completed)
                .content(tool_output("done")),
        )),
    ]
}

#[tokio::test]
async fn slow_consumer_receives_every_chunk_and_the_usage() {
    let harness = connect(vec![PromptScript::ChunksThenEndTurn(200)]).await;

    let turn = run_turn(&harness.provider, "go", Duration::from_millis(1)).await;

    let expected: String = (0..200).map(|i| format!("chunk-{i};")).collect();
    assert_eq!(turn.text, expected);
    let usage = turn.usage.expect("completion should carry usage");
    assert_eq!(usage.usage.total_tokens, Some(30));
    assert!(!turn.errored);

    harness.finish();
}

// The race needs the stream's reader to fall behind the dispatch loop, so one
// connection only shows it some of the time.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chunk_after_prompt_response_is_a_late_turn() {
    for attempt in 0..100 {
        let harness = connect(vec![
            PromptScript::EndTurnThenChunk("after-response"),
            PromptScript::Text("second-turn"),
        ])
        .await;
        let mut late = harness
            .provider
            .take_agent_initiated_events()
            .expect("late events");

        let first = run_turn(&harness.provider, "first", Duration::ZERO).await;
        assert_eq!(first.text, "", "attempt {attempt}");
        assert!(!first.errored, "attempt {attempt}");

        let chunk = next_late_message(&mut late).await;
        assert_eq!(
            chunk.as_concat_text(),
            "after-response",
            "attempt {attempt}"
        );
        assert!(chunk.metadata.agent_initiated, "attempt {attempt}");

        let second = run_turn(&harness.provider, "second", Duration::ZERO).await;
        assert_eq!(second.text, "second-turn", "attempt {attempt}");
        assert!(!second.errored, "attempt {attempt}");

        harness.finish();
    }
}

#[tokio::test]
async fn late_events_can_only_be_taken_once() {
    let harness = connect(vec![]).await;
    assert!(harness.provider.take_agent_initiated_events().is_some());
    assert!(harness.provider.take_agent_initiated_events().is_none());
    harness.finish();
}

#[tokio::test]
async fn late_content_matches_what_the_same_updates_give_in_a_prompt() {
    let prompted = connect(vec![PromptScript::Updates {
        before: tool_work("tool-1"),
        after: vec![],
    }])
    .await;
    let in_prompt = run_turn(&prompted.provider, "build", Duration::ZERO).await;
    prompted.finish();
    assert_eq!(in_prompt.messages.len(), 4);
    assert!(in_prompt
        .messages
        .iter()
        .all(|message| !message.metadata.agent_initiated));

    let harness = connect(vec![
        PromptScript::Updates {
            before: vec![],
            after: tool_work("tool-1"),
        },
        PromptScript::Text("next"),
    ])
    .await;
    let mut late = harness
        .provider
        .take_agent_initiated_events()
        .expect("late events");
    let turn = run_turn(&harness.provider, "build", Duration::ZERO).await;
    assert!(turn.messages.is_empty());

    for expected in &in_prompt.messages {
        let message = next_late_message(&mut late).await;
        assert!(message.metadata.agent_initiated);
        assert_eq!(content_json(&message), content_json(expected));
    }

    run_turn(&harness.provider, "next", Duration::ZERO).await;
    assert!(matches!(
        next_late_event(&mut late).await,
        AgentInitiatedEvent::RunEnded
    ));

    harness.finish();
}

#[tokio::test]
async fn late_permission_is_answered_by_an_auto_approving_mode() {
    let mut harness = connect_in_mode(
        vec![PromptScript::EndTurnThenPermission("perm-1")],
        GooseMode::Auto,
    )
    .await;
    let _late = harness.provider.take_agent_initiated_events();

    run_turn(&harness.provider, "go", Duration::ZERO).await;

    let RequestPermissionOutcome::Selected(selected) = harness.permission_result().await.unwrap()
    else {
        panic!("expected a selected option");
    };
    assert_eq!(selected.option_id.0.as_ref(), "allow");
    harness.finish();
}

#[tokio::test]
async fn late_permission_waits_for_an_answer_from_the_listener() {
    let mut harness = connect_in_mode(
        vec![PromptScript::EndTurnThenPermission("perm-1")],
        GooseMode::Approve,
    )
    .await;
    let mut late = harness
        .provider
        .take_agent_initiated_events()
        .expect("late events");

    run_turn(&harness.provider, "go", Duration::ZERO).await;

    let request = next_late_message(&mut late).await;
    assert!(request.metadata.agent_initiated);
    assert!(matches!(
        request.content.as_slice(),
        [MessageContent::ActionRequired(_)]
    ));
    assert!(
        harness
            .provider
            .handle_permission_confirmation(
                "perm-1",
                &PermissionConfirmation {
                    principal_type: PrincipalType::Tool,
                    permission: Permission::AllowOnce,
                },
            )
            .await
    );

    let RequestPermissionOutcome::Selected(selected) = harness.permission_result().await.unwrap()
    else {
        panic!("expected a selected option");
    };
    assert_eq!(selected.option_id.0.as_ref(), "allow");
    harness.finish();
}

#[tokio::test]
async fn new_prompt_cancels_an_unanswered_late_permission() {
    let mut harness = connect_in_mode(
        vec![
            PromptScript::EndTurnThenPermission("perm-1"),
            PromptScript::Text("next"),
        ],
        GooseMode::Approve,
    )
    .await;
    let mut late = harness
        .provider
        .take_agent_initiated_events()
        .expect("late events");

    run_turn(&harness.provider, "go", Duration::ZERO).await;
    next_late_message(&mut late).await;

    let next = run_turn(&harness.provider, "next", Duration::ZERO).await;
    assert_eq!(next.text, "next");
    assert_eq!(
        harness.permission_result().await,
        Ok(RequestPermissionOutcome::Cancelled)
    );
    assert!(matches!(
        next_late_event(&mut late).await,
        AgentInitiatedEvent::RunEnded
    ));
    harness.finish();
}

#[tokio::test]
async fn late_permission_with_nobody_listening_is_rejected() {
    let mut harness = connect_in_mode(
        vec![PromptScript::EndTurnThenPermission("perm-1")],
        GooseMode::Approve,
    )
    .await;

    run_turn(&harness.provider, "go", Duration::ZERO).await;

    let RequestPermissionOutcome::Selected(selected) = harness.permission_result().await.unwrap()
    else {
        panic!("expected a selected option");
    };
    assert_eq!(selected.option_id.0.as_ref(), "reject");
    harness.finish();
}

#[tokio::test]
async fn tool_rejected_outside_a_prompt_shows_as_denied_when_it_completes_in_the_next() {
    let mut harness = connect_in_mode(
        vec![
            PromptScript::EndTurnThenPermission("perm-1"),
            PromptScript::Updates {
                before: vec![SessionUpdate::ToolCallUpdate(ToolCallUpdate::new(
                    "perm-1",
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Completed)
                        .content(tool_output("ran anyway")),
                ))],
                after: vec![],
            },
        ],
        GooseMode::Approve,
    )
    .await;

    run_turn(&harness.provider, "go", Duration::ZERO).await;
    harness.permission_result().await.unwrap();
    let next = run_turn(&harness.provider, "next", Duration::ZERO).await;

    let [completion] = next.messages.as_slice() else {
        panic!("expected only the tool completion");
    };
    let MessageContent::ToolResponse(response) = &completion.content[0] else {
        panic!("expected a tool response");
    };
    let output = serde_json::to_string(&response.tool_result).unwrap();
    assert!(output.contains("Tool call was denied."), "{output}");
    assert!(!output.contains("ran anyway"), "{output}");
    harness.finish();
}

#[tokio::test]
async fn tool_call_output_survives_the_next_prompt() {
    let harness = connect(vec![
        PromptScript::Updates {
            before: vec![SessionUpdate::ToolCall(
                ToolCall::new("tool-bg", "Background build")
                    .status(ToolCallStatus::InProgress)
                    .content(tool_output("before-next-prompt")),
            )],
            after: vec![],
        },
        PromptScript::Updates {
            before: vec![SessionUpdate::ToolCallUpdate(ToolCallUpdate::new(
                "tool-bg",
                ToolCallUpdateFields::new()
                    .status(ToolCallStatus::Completed)
                    .content(tool_output("after-next-prompt")),
            ))],
            after: vec![],
        },
    ])
    .await;

    run_turn(&harness.provider, "start", Duration::ZERO).await;
    let second = run_turn(&harness.provider, "next", Duration::ZERO).await;

    let [completion] = second.messages.as_slice() else {
        panic!("expected only the tool completion");
    };
    let MessageContent::ToolResponse(response) = &completion.content[0] else {
        panic!("expected a tool response");
    };
    let output = serde_json::to_string(&response.tool_result).unwrap();
    assert!(output.contains("before-next-prompt"), "{output}");
    assert!(output.contains("after-next-prompt"), "{output}");
    harness.finish();
}

#[tokio::test]
async fn prompt_error_response_ends_the_turn_and_keeps_the_connection() {
    let harness = connect(vec![PromptScript::Fail, PromptScript::Text("recovered")]).await;

    let failed = run_turn(&harness.provider, "first", Duration::ZERO).await;
    assert!(failed.errored);

    let recovered = run_turn(&harness.provider, "second", Duration::ZERO).await;
    assert_eq!(recovered.text, "recovered");
    assert!(!recovered.errored);

    harness.finish();
}

#[tokio::test]
async fn agent_closing_before_answering_ends_the_turn_with_an_error() {
    let Harness {
        provider, agent, ..
    } = connect(vec![PromptScript::ChunkThenNeverAnswer("partial")]).await;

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

    let errored = timeout(WAIT, async {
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
