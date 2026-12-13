//! Saves and forwards what a session's agent produces outside any turn, such as a
//! report on background work that finished after its prompt had been answered.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use tokio::sync::{mpsc, oneshot};
use tracing::{error, warn};

use super::services::StateMachineServices;
use crate::conversation::message::{
    ActionRequiredData, InferenceMetadata, Message, MessageContent,
};
use crate::conversation::Conversation;
use crate::permission::permission_confirmation::PrincipalType;
use crate::permission::{Permission, PermissionConfirmation};
use crate::providers::base::{AgentInitiatedEvent, Provider};

/// A late message that is still streaming is saved once the agent has been quiet this long.
pub(super) const QUIET_PERIOD: Duration = Duration::from_secs(10);

pub(super) fn consume(
    services: &Arc<StateMachineServices>,
    session_id: &str,
    provider: &Arc<dyn Provider>,
    quiet_period: Duration,
) {
    let Some(events) = provider.take_agent_initiated_events() else {
        return;
    };
    let (registration, flushes) = services.late_turn_flushes.register(session_id);
    let consumer = LateTurnConsumer {
        services: Arc::downgrade(services),
        provider: Arc::downgrade(provider),
        session_id: session_id.to_string(),
        registration,
        open: None,
        saved_ids: HashSet::new(),
        continued_ids: HashMap::new(),
        inference: None,
    };
    tokio::spawn(consumer.run(events, flushes, quiet_period));
}

type FlushRequest = oneshot::Sender<()>;

/// Lets a new user message wait until what the agent produced before it is saved, so the
/// session keeps the order in which things arrived.
#[derive(Default)]
pub(super) struct LateTurnFlushes {
    next_registration: AtomicU64,
    consumers: std::sync::Mutex<HashMap<String, (u64, mpsc::UnboundedSender<FlushRequest>)>>,
}

impl LateTurnFlushes {
    fn register(&self, session_id: &str) -> (u64, mpsc::UnboundedReceiver<FlushRequest>) {
        let registration = self.next_registration.fetch_add(1, Ordering::Relaxed);
        let (requests, received) = mpsc::unbounded_channel();
        self.consumers
            .lock()
            .unwrap()
            .insert(session_id.to_string(), (registration, requests));
        (registration, received)
    }

    fn unregister(&self, session_id: &str, registration: u64) {
        let mut consumers = self.consumers.lock().unwrap();
        if consumers
            .get(session_id)
            .is_some_and(|(current, _)| *current == registration)
        {
            consumers.remove(session_id);
        }
    }

    pub(super) async fn flush(&self, session_id: &str) {
        let requests = self
            .consumers
            .lock()
            .unwrap()
            .get(session_id)
            .map(|(_, requests)| requests.clone());
        let Some(requests) = requests else {
            return;
        };
        let (done, saved) = oneshot::channel();
        if requests.send(done).is_ok() {
            let _ = saved.await;
        }
    }
}

struct LateTurnConsumer {
    services: Weak<StateMachineServices>,
    provider: Weak<dyn Provider>,
    session_id: String,
    registration: u64,
    /// The message still being streamed, merged from its chunks.
    open: Option<Conversation>,
    /// Ids saved during the current run. A chunk that continues one of them after a
    /// quiet period gets a new id, because saving the same id twice is not allowed.
    saved_ids: HashSet<String>,
    continued_ids: HashMap<String, String>,
    inference: Option<InferenceMetadata>,
}

impl LateTurnConsumer {
    async fn run(
        mut self,
        mut events: mpsc::UnboundedReceiver<AgentInitiatedEvent>,
        mut flushes: mpsc::UnboundedReceiver<FlushRequest>,
        quiet_period: Duration,
    ) {
        loop {
            tokio::select! {
                biased;
                Some(done) = flushes.recv() => {
                    while let Ok(event) = events.try_recv() {
                        self.handle(event).await;
                    }
                    self.save_open().await;
                    let _ = done.send(());
                }
                event = tokio::time::timeout(quiet_period, events.recv()) => match event {
                    Ok(Some(event)) => self.handle(event).await,
                    Ok(None) => break,
                    Err(_quiet) => self.save_open().await,
                },
            }
        }
        self.save_open().await;
        if let Some(services) = self.services.upgrade() {
            services
                .late_turn_flushes
                .unregister(&self.session_id, self.registration);
        }
    }

    async fn handle(&mut self, event: AgentInitiatedEvent) {
        match event {
            AgentInitiatedEvent::Message(chunk) => self.receive(chunk).await,
            AgentInitiatedEvent::RunEnded => {
                self.save_open().await;
                self.saved_ids.clear();
                self.continued_ids.clear();
                self.inference = None;
            }
        }
    }

    async fn receive(&mut self, chunk: Message) {
        let Some(services) = self.services.upgrade() else {
            return;
        };
        let chunk = self.with_late_id(chunk.with_generated_id_if_missing());
        let chunk = match self.inference(&services).await {
            Some(inference) => chunk.with_inference(inference),
            None => chunk,
        };

        if let Some(request_id) = tool_confirmation_request(&chunk) {
            if !services.runtime.is_open(&self.session_id) {
                self.deny(&request_id).await;
                return;
            }
        }
        if let Some(forward) = services.runtime.late_turns(&self.session_id) {
            let _ = forward.send((self.session_id.clone(), chunk.clone()));
        }
        self.keep(chunk).await;
    }

    fn with_late_id(&mut self, chunk: Message) -> Message {
        let id = chunk.id.clone().unwrap_or_default();
        let current = self.continued_ids.get(&id).unwrap_or(&id).clone();
        if !self.saved_ids.contains(&current) {
            return chunk.with_id(current);
        }
        let continued = format!("{id}-{}", self.saved_ids.len());
        self.continued_ids.insert(id, continued.clone());
        chunk.with_id(continued)
    }

    async fn inference(&mut self, services: &StateMachineServices) -> Option<InferenceMetadata> {
        if self.inference.is_none() {
            let provider = self.provider.upgrade()?;
            let model_config = services
                .model_config_for_session(&self.session_id)
                .await
                .ok()?;
            self.inference = Some(InferenceMetadata {
                provider: provider.get_name().to_string(),
                requested_model: model_config.model_name,
                resolved_model: None,
                provider_session_id: provider.provider_session_id(),
            });
        }
        self.inference.clone()
    }

    async fn deny(&self, request_id: &str) {
        warn!(
            session_id = %self.session_id,
            "denied a permission request the agent sent outside a turn: no client has the session open"
        );
        if let Some(provider) = self.provider.upgrade() {
            provider
                .handle_permission_confirmation(
                    request_id,
                    &PermissionConfirmation {
                        principal_type: PrincipalType::Tool,
                        permission: Permission::DenyOnce,
                    },
                )
                .await;
        }
    }

    /// Permission requests are shown but never saved: an unanswered one after the last
    /// user message would make loading the session resume a turn that does not exist.
    async fn keep(&mut self, mut chunk: Message) {
        chunk
            .content
            .retain(|content| !matches!(content, MessageContent::ActionRequired(_)));
        if chunk.content.is_empty() {
            return;
        }
        if let Some(open) = &mut self.open {
            if open.messages().first().map(|m| &m.id) == Some(&chunk.id) {
                open.push(chunk);
                return;
            }
        }
        self.save_open().await;
        self.open = Some(Conversation::new_unvalidated([chunk]));
    }

    async fn save_open(&mut self) {
        let Some(open) = self.open.take() else {
            return;
        };
        let Some(services) = self.services.upgrade() else {
            return;
        };
        for message in open.messages() {
            if let Err(e) = services
                .session_manager
                .add_message(&self.session_id, message)
                .await
            {
                error!(session_id = %self.session_id, error = %e, "failed to save a late agent message");
            }
            if let Some(id) = &message.id {
                self.saved_ids.insert(id.clone());
            }
        }
    }
}

fn tool_confirmation_request(message: &Message) -> Option<String> {
    message.content.iter().find_map(|content| match content {
        MessageContent::ActionRequired(action) => match &action.data {
            ActionRequiredData::ToolConfirmation { id, .. } => Some(id.clone()),
            _ => None,
        },
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::extension_manager::client_context;
    use crate::agents::session_runtime::Attachment;
    use crate::agents::state_machine::pending_tool_confirmations;
    use crate::agents::{GoosePlatform, StateMachineServicesConfig};
    use crate::config::permission::PermissionManager;
    use crate::config::GooseMode;
    use crate::providers::base::MessageStream;
    use crate::session::session_manager::SessionType;
    use crate::session::{Session, SessionManager};
    use futures::StreamExt;
    use oi_kit_providers::errors::ProviderError;
    use oi_kit_providers::model::ModelConfig;
    use rmcp::model::CallToolRequestParams;
    use std::sync::Mutex;
    use tempfile::TempDir;

    const QUIET: Duration = Duration::from_millis(200);

    struct LateProvider {
        events: Mutex<Option<mpsc::UnboundedReceiver<AgentInitiatedEvent>>>,
        handled: tokio::sync::Mutex<Vec<(String, Permission)>>,
    }

    impl std::fmt::Debug for LateProvider {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("LateProvider").finish()
        }
    }

    #[async_trait::async_trait]
    impl Provider for LateProvider {
        fn get_name(&self) -> &str {
            "test-late"
        }

        async fn stream(
            &self,
            _: &ModelConfig,
            _: &str,
            _: &[Message],
            _: &[rmcp::model::Tool],
        ) -> Result<MessageStream, ProviderError> {
            Ok(Box::pin(futures::stream::empty()))
        }

        fn provider_session_id(&self) -> Option<String> {
            Some("agent-session".to_string())
        }

        fn take_agent_initiated_events(
            &self,
        ) -> Option<mpsc::UnboundedReceiver<AgentInitiatedEvent>> {
            self.events.lock().unwrap().take()
        }

        async fn handle_permission_confirmation(
            &self,
            request_id: &str,
            confirmation: &PermissionConfirmation,
        ) -> bool {
            self.handled
                .lock()
                .await
                .push((request_id.to_string(), confirmation.permission.clone()));
            true
        }
    }

    struct Setup {
        services: Arc<StateMachineServices>,
        session: Session,
        provider: Arc<LateProvider>,
        events: mpsc::UnboundedSender<AgentInitiatedEvent>,
        _data_dir: TempDir,
    }

    async fn setup() -> Setup {
        let data_dir = TempDir::new().unwrap();
        let data_path = data_dir.path().to_path_buf();
        let session_manager = Arc::new(SessionManager::new(data_path.clone()));
        let services = StateMachineServices::with_config(StateMachineServicesConfig::new(
            Arc::clone(&session_manager),
            Arc::new(PermissionManager::new(data_path)),
            None,
            true,
            GoosePlatform::GooseCli,
        ));
        services.consume_late_turns(QUIET);
        let session = session_manager
            .create_session(
                data_dir.path().to_path_buf(),
                "late turns".to_string(),
                SessionType::Hidden,
                GooseMode::Approve,
            )
            .await
            .unwrap();
        let (events, receiver) = mpsc::unbounded_channel();
        let provider = Arc::new(LateProvider {
            events: Mutex::new(Some(receiver)),
            handled: tokio::sync::Mutex::new(Vec::new()),
        });
        services
            .update_provider(
                provider.clone(),
                ModelConfig::new("late-model"),
                &session.id,
            )
            .await
            .unwrap();
        Setup {
            services,
            session,
            provider,
            events,
            _data_dir: data_dir,
        }
    }

    impl Setup {
        fn send(&self, message: Message) {
            self.events
                .send(AgentInitiatedEvent::Message(message.with_agent_initiated()))
                .unwrap();
        }

        fn end_run(&self) {
            self.events.send(AgentInitiatedEvent::RunEnded).unwrap();
        }

        async fn saved(&self) -> Vec<Message> {
            self.services
                .session_manager
                .get_session(&self.session.id, true)
                .await
                .unwrap()
                .conversation
                .unwrap_or_default()
                .messages()
                .clone()
        }

        async fn wait_for_saved(&self, count: usize) -> Vec<Message> {
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let saved = self.saved().await;
                    if saved.len() >= count {
                        return saved;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .expect("late messages should be saved")
        }
    }

    fn text_chunk(id: &str, text: &str) -> Message {
        Message::assistant().with_id(id).with_text(text)
    }

    fn permission_request(id: &str) -> Message {
        Message::assistant()
            .with_action_required(id, "Run build".to_string(), Default::default(), None)
            .user_only()
    }

    #[tokio::test]
    async fn late_run_with_nothing_attached_is_saved_merged_and_in_order() {
        let setup = setup().await;

        setup.send(text_chunk("run-1", "Build "));
        setup.send(text_chunk("run-1", "passed."));
        setup.send(
            Message::assistant()
                .with_tool_request("tool-1", Ok(CallToolRequestParams::new("Run tests"))),
        );
        setup.end_run();

        let saved = setup.wait_for_saved(2).await;
        assert_eq!(saved.len(), 2);
        assert_eq!(saved[0].id.as_deref(), Some("run-1"));
        assert_eq!(saved[0].as_concat_text(), "Build passed.");
        assert!(matches!(
            saved[1].content.as_slice(),
            [MessageContent::ToolRequest(_)]
        ));
        for message in &saved {
            assert!(message.metadata.agent_initiated);
            let inference = message.metadata.inference.as_ref().expect("inference");
            assert_eq!(inference.provider, "test-late");
            assert_eq!(inference.requested_model, "late-model");
            assert_eq!(
                inference.provider_session_id.as_deref(),
                Some("agent-session")
            );
        }
    }

    #[tokio::test]
    async fn a_late_message_still_streaming_is_saved_before_the_next_user_message() {
        let setup = setup().await;

        setup.send(text_chunk("run-1", "Build passed."));
        let replies = setup
            .services
            .reply(
                Message::user().with_text("what next?"),
                crate::agents::types::SessionConfig {
                    id: setup.session.id.clone(),
                    schedule_id: None,
                    max_turns: Some(1),
                },
                None,
            )
            .await
            .unwrap();
        let _ = replies.collect::<Vec<_>>().await;

        let saved = setup.saved().await;
        assert_eq!(saved[0].as_concat_text(), "Build passed.");
        assert_eq!(saved[1].as_concat_text(), "what next?");
    }

    #[tokio::test]
    async fn a_quiet_period_saves_the_message_and_continues_it_under_a_new_id() {
        let setup = setup().await;

        setup.send(text_chunk("run-1", "First half."));
        setup.wait_for_saved(1).await;
        setup.send(text_chunk("run-1", " Second half."));
        setup.end_run();

        let saved = setup.wait_for_saved(2).await;
        assert_eq!(saved[0].id.as_deref(), Some("run-1"));
        assert_eq!(saved[0].as_concat_text(), "First half.");
        assert_ne!(saved[1].id.as_deref(), Some("run-1"));
        assert_eq!(saved[1].as_concat_text(), " Second half.");
    }

    #[tokio::test]
    async fn late_permission_with_no_client_attached_is_denied_and_never_saved() {
        let setup = setup().await;

        setup.send(text_chunk("run-1", "Needs approval."));
        setup.send(permission_request("perm-1"));
        setup.end_run();

        let saved = setup.wait_for_saved(1).await;
        assert_eq!(
            *setup.provider.handled.lock().await,
            vec![("perm-1".to_string(), Permission::DenyOnce)]
        );
        assert_eq!(saved.len(), 1);
        assert!(saved.iter().all(|message| message
            .content
            .iter()
            .all(|content| !matches!(content, MessageContent::ActionRequired(_)))));
        let conversation = Conversation::new_unvalidated(saved);
        assert!(pending_tool_confirmations(&conversation).is_empty());
    }

    #[tokio::test]
    async fn attached_client_gets_every_chunk_and_the_permission_request() {
        let setup = setup().await;
        let (forward, mut forwarded) = mpsc::unbounded_channel();
        setup
            .services
            .attach_session(
                &setup.session.id,
                1,
                Attachment {
                    client: client_context(&GoosePlatform::GooseDesktop, None),
                    session_names: None,
                    late_turns: Some(forward),
                },
            )
            .await;

        setup.send(text_chunk("run-1", "Build "));
        setup.send(text_chunk("run-1", "passed."));
        setup.send(permission_request("perm-1"));
        setup.end_run();

        let mut received = Vec::new();
        for _ in 0..3 {
            let (session_id, message) =
                tokio::time::timeout(Duration::from_secs(5), forwarded.recv())
                    .await
                    .expect("forwarded chunk")
                    .expect("forwarding open");
            assert_eq!(session_id, setup.session.id);
            received.push(message);
        }
        assert_eq!(received[0].as_concat_text(), "Build ");
        assert_eq!(received[1].as_concat_text(), "passed.");
        assert_eq!(
            tool_confirmation_request(&received[2]).as_deref(),
            Some("perm-1")
        );
        assert!(setup.provider.handled.lock().await.is_empty());

        let saved = setup.wait_for_saved(1).await;
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].as_concat_text(), "Build passed.");
    }
}
