use crate::compaction::{
    compute_context_breakdown, count_active_tool_results, estimate_projected_context_tokens,
    run_deterministic_emergency_compaction, run_kv_safe_compaction, should_full_compact,
};
use crate::guards::{
    AutoRetryPatterns, MidStreamPreflight, RepetitionLoopGuard, ResultAnomalyDetector,
};
use crate::hooks::{AgentHook, HookDecision, build_hooks};
use crate::memory::MemoryStore;
use crate::prompt::{PromptAssembly, SectionTracker, assemble_system_prompt, estimate_tokens};
use crate::store::{EventStore, render_tool_result_content};
use anyhow::Result;
use harness_llama::{
    ChatMessage, ChatRequestOptions, ChatToolCall, LlamaClient, LlamaManager, StreamAction,
    props::poll_runtime_metrics,
};
use harness_protocol::{
    AgentUpdate, AppConfig, ApprovalDecision, ApprovalMode, ApprovalRequest, CriterionItem,
    EventPayload, FinishReason, LlamaMetrics, LlamaServerState, StreamDelta, SurfaceOp, TodoItem,
    TokenUsage, ToolCallRecord, ToolResultRecord, UiCommand,
};
use harness_tools::{
    BackgroundJobManager, CheckpointSink, FileTracker, MetadataSink, SpillPolicy, ToolContext,
    ToolOutput, ToolRegistry, default_tool_registry,
};
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::time::Duration;
use tokio::sync::{Notify, Semaphore, mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};
use uuid::Uuid;

pub type PendingApprovalMap = Arc<Mutex<HashMap<String, oneshot::Sender<ApprovalDecision>>>>;

#[derive(Default)]
struct Inbox {
    steer: VecDeque<String>,
    followup: VecDeque<String>,
    inject: VecDeque<String>,
}

struct PauseGate {
    paused: AtomicBool,
    notify: Notify,
}

impl PauseGate {
    fn new() -> Self {
        Self {
            paused: AtomicBool::new(false),
            notify: Notify::new(),
        }
    }

    fn toggle(&self) -> bool {
        let now = !self.paused.load(Ordering::SeqCst);
        self.paused.store(now, Ordering::SeqCst);
        if !now {
            self.notify.notify_waiters();
        }
        now
    }

    fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }

    fn set_paused(&self, p: bool) {
        self.paused.store(p, Ordering::SeqCst);
        if !p {
            self.notify.notify_waiters();
        }
    }
}

struct StoreCheckpointSink {
    store: Arc<EventStore>,
    session_id: Arc<Mutex<String>>,
    turn_seq: Arc<AtomicI64>,
    ui_tx: mpsc::UnboundedSender<AgentUpdate>,
}

impl CheckpointSink for StoreCheckpointSink {
    fn record_file_change(
        &self,
        label: &str,
        path: &Path,
        existed_before: bool,
        before_content: Option<&str>,
        after_content: Option<&str>,
    ) -> Result<()> {
        let sid = self.session_id.lock().clone();
        let turn_seq = self.turn_seq.load(Ordering::SeqCst).max(1);
        let cp_id = self.store.record_checkpoint(
            &sid,
            turn_seq,
            label,
            path,
            existed_before,
            before_content,
            after_content,
        )?;
        let _ = self.store.append_event(
            &sid,
            SurfaceOp::MetadataOnly,
            EventPayload::CheckpointCreated {
                checkpoint_id: cp_id,
                label: label.to_owned(),
                files: vec![path.to_path_buf()],
            },
        );
        if let Ok(cps) = self.store.list_checkpoints(&sid) {
            let _ = self.ui_tx.send(AgentUpdate::CheckpointsList(cps));
        }
        Ok(())
    }
}

struct UiMetadataSink {
    ui_tx: mpsc::UnboundedSender<AgentUpdate>,
}

impl MetadataSink for UiMetadataSink {
    fn update_metadata(&self, todos: Vec<TodoItem>, criteria: Vec<CriterionItem>) {
        let _ = self
            .ui_tx
            .send(AgentUpdate::TodosUpdated { todos, criteria });
    }
}

/// Handle held by the UI or CLI to interact with the background `AgentEngine`.
pub struct AgentHandle {
    pub cmd_tx: mpsc::UnboundedSender<UiCommand>,
    pub update_rx: mpsc::UnboundedReceiver<AgentUpdate>,
    pub join_handle: tokio::task::JoinHandle<()>,
}

/// Core agent engine owning the workspace, EventStore, `llama-server`, tools, and loop.
pub struct AgentEngine {
    workspace: PathBuf,
    config: AppConfig,
    store: Arc<EventStore>,
    llama: Arc<LlamaManager>,
    registry: Arc<ToolRegistry>,
    tracker: Arc<FileTracker>,
    bg_jobs: Arc<BackgroundJobManager>,
    session_id: Arc<Mutex<String>>,
    turn_seq: Arc<AtomicI64>,
    inbox: Arc<Mutex<Inbox>>,
    pause_gate: Arc<PauseGate>,
    pending_approvals: PendingApprovalMap,
    session_allowed_tools: HashSet<String>,
    hooks: Vec<Box<dyn AgentHook>>,
    anomaly_detector: ResultAnomalyDetector,
    section_tracker: SectionTracker,
    prompt_assembly: PromptAssembly,
    tool_schema_tokens: usize,
    microcompacted: bool,
    compaction_count: u32,
    last_compaction_saved_tokens: usize,
    consecutive_compact_failures: u32,
    last_activity_at: std::time::Instant,
    last_metrics: LlamaMetrics,
    ui_tx: mpsc::UnboundedSender<AgentUpdate>,
    llama_log_tx: mpsc::UnboundedSender<String>,
    active_cancel: Option<CancellationToken>,
    goal_state: Option<(String, u32, u32, u32)>, // (objective, round, max_rounds, stalled_turns)
    subagent_depth: u8,
    subagent_read_only: bool,
}

impl AgentEngine {
    /// Spawns the `AgentEngine` inside a Tokio runtime and returns the UI bridge `AgentHandle`.
    pub fn spawn(
        workspace: PathBuf,
        config: AppConfig,
        on_update_wake: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<AgentHandle> {
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let (raw_ui_tx, mut raw_ui_rx) = mpsc::unbounded_channel();
        let (ui_tx, ui_rx) = mpsc::unbounded_channel();

        // Bridge channel that calls `ctx.request_repaint()` when an update arrives for the UI.
        tokio::spawn(async move {
            while let Some(upd) = raw_ui_rx.recv().await {
                let _ = ui_tx.send(upd);
                if let Some(wake) = &on_update_wake {
                    wake();
                }
            }
        });

        let mut engine = Self::new(workspace, config, raw_ui_tx)?;
        let join_handle = tokio::spawn(async move {
            engine.run(cmd_rx).await;
        });

        Ok(AgentHandle {
            cmd_tx,
            update_rx: ui_rx,
            join_handle,
        })
    }

    /// Creates a new `AgentEngine` instance synchronously (usable in headless mode or tests).
    pub fn new(
        workspace: PathBuf,
        config: AppConfig,
        ui_tx: mpsc::UnboundedSender<AgentUpdate>,
    ) -> Result<Self> {
        let store = Arc::new(EventStore::open_for_workspace(&workspace)?);
        let llama = Arc::new(LlamaManager::new()?);
        let registry = Arc::new(default_tool_registry());
        let tracker = Arc::new(FileTracker::new());
        let bg_jobs = Arc::new(BackgroundJobManager::new());

        let mut sessions = store.list_sessions(&workspace)?;
        let active_session = if let Some(first) = sessions.first() {
            first.clone()
        } else {
            let s = store.create_session(&workspace, "Session principale", None)?;
            sessions.push(s.clone());
            s
        };

        let _ = store.recover_dangling_tool_calls(&active_session.id);

        let model_name = config.llama.display_model_name();
        let prompt_assembly =
            assemble_system_prompt(&workspace, &model_name, config.always_on_max_chars);
        let mut section_tracker = SectionTracker::default();
        section_tracker.record_initial(&prompt_assembly.sections);

        let (llama_log_tx, mut llama_log_rx) = mpsc::unbounded_channel();
        let ui_tx_log = ui_tx.clone();
        tokio::spawn(async move {
            while let Some(line) = llama_log_rx.recv().await {
                let _ = ui_tx_log.send(AgentUpdate::LlamaLogLine(line));
            }
        });

        let tool_schema_tokens =
            estimate_tokens(&serde_json::to_string(&registry.definitions()).unwrap_or_default());
        let last_metrics = LlamaMetrics {
            context_max_tokens: config.llama.ctx_size as usize,
            auto_compact_enabled: config.context.auto_compact_enabled,
            microcompact_threshold_pct: config.context.microcompact_threshold_pct,
            auto_compact_threshold_pct: config.context.auto_compact_threshold_pct,
            ..Default::default()
        };

        let hooks = build_hooks(&workspace, &config.external_hooks);
        Ok(Self {
            workspace,
            config,
            store,
            llama,
            registry,
            tracker,
            bg_jobs,
            session_id: Arc::new(Mutex::new(active_session.id)),
            turn_seq: Arc::new(AtomicI64::new(1)),
            inbox: Arc::new(Mutex::new(Inbox::default())),
            pause_gate: Arc::new(PauseGate::new()),
            pending_approvals: Arc::new(Mutex::new(HashMap::new())),
            session_allowed_tools: HashSet::new(),
            hooks,
            anomaly_detector: ResultAnomalyDetector::default(),
            section_tracker,
            prompt_assembly,
            tool_schema_tokens,
            microcompacted: false,
            compaction_count: 0,
            last_compaction_saved_tokens: 0,
            consecutive_compact_failures: 0,
            last_activity_at: std::time::Instant::now(),
            last_metrics,
            ui_tx,
            llama_log_tx,
            active_cancel: None,
            goal_state: None,
            subagent_depth: 0,
            subagent_read_only: false,
        })
    }

    fn current_session_id(&self) -> String {
        self.session_id.lock().clone()
    }

    fn tool_context(&self) -> ToolContext {
        ToolContext {
            workspace: self.workspace.clone(),
            tracker: Arc::clone(&self.tracker),
            spill: SpillPolicy::new(&self.workspace, self.config.inline_spill_max_chars),
            bg_jobs: Arc::clone(&self.bg_jobs),
            checkpoint_sink: Some(Arc::new(StoreCheckpointSink {
                store: Arc::clone(&self.store),
                session_id: Arc::clone(&self.session_id),
                turn_seq: Arc::clone(&self.turn_seq),
                ui_tx: self.ui_tx.clone(),
            })),
            metadata_sink: Some(Arc::new(UiMetadataSink {
                ui_tx: self.ui_tx.clone(),
            })),
        }
    }

    /// Main event loop handling UI commands, `llama-server` health/auto-start, and active turns.
    pub async fn run(&mut self, mut cmd_rx: mpsc::UnboundedReceiver<UiCommand>) {
        self.emit_full_session_state();
        self.check_project_trust();

        if self.config.llama.auto_start {
            self.start_llama_in_background();
        }

        let mut tick = tokio::time::interval(Duration::from_secs(2));
        loop {
            tokio::select! {
                _ = tick.tick() => {
                    self.refresh_telemetry().await;
                }
                maybe_cmd = cmd_rx.recv() => {
                    let Some(cmd) = maybe_cmd else { break; };
                    if matches!(cmd, UiCommand::Shutdown) {
                        self.cancel_active_turn();
                        self.llama.stop().await;
                        break;
                    }
                    self.handle_command(cmd, &mut cmd_rx).await;
                }
            }
        }
    }

    fn start_llama_in_background(&self) {
        let llama = Arc::clone(&self.llama);
        let cfg = self.config.llama.clone();
        let log_tx = self.llama_log_tx.clone();
        let ui_tx = self.ui_tx.clone();
        let mut metrics = self.last_metrics.clone();
        metrics.server_state = LlamaServerState::Starting {
            message: format!("Démarrage de {}...", cfg.display_model_name()),
        };
        let _ = ui_tx.send(AgentUpdate::Metrics(metrics.clone()));

        tokio::spawn(async move {
            match llama.ensure_started(&cfg, Some(log_tx)).await {
                Ok(props) => {
                    metrics.server_state = llama.state();
                    metrics.context_max_tokens = props.n_ctx as usize;
                    metrics.props = Some(props);
                    let _ = ui_tx.send(AgentUpdate::Metrics(metrics));
                }
                Err(e) => {
                    metrics.server_state = LlamaServerState::Error(e.to_string());
                    let _ = ui_tx.send(AgentUpdate::Metrics(metrics));
                    let _ = ui_tx.send(AgentUpdate::Toast {
                        message: format!("llama-server: {e}"),
                        is_error: true,
                    });
                }
            }
        });
    }

    async fn refresh_telemetry(&mut self) {
        let jobs = self.bg_jobs.list();
        let _ = self.ui_tx.send(AgentUpdate::BackgroundJobs(jobs));

        let base_url = self.config.llama.base_url();
        let current_state = self.llama.state();
        if matches!(current_state, LlamaServerState::Healthy { .. })
            || self.llama.probe_health(&base_url).await
        {
            if !matches!(current_state, LlamaServerState::Healthy { .. }) {
                let managed = false;
                let props = harness_llama::props::fetch_props(self.llama.http(), &base_url)
                    .await
                    .ok();
                self.last_metrics.server_state = LlamaServerState::Healthy { managed };
                if let Some(p) = props {
                    self.last_metrics.context_max_tokens = p.n_ctx as usize;
                    self.last_metrics.props = Some(p);
                }
            } else {
                self.last_metrics.server_state = current_state;
                if self.last_metrics.props.is_none() {
                    self.last_metrics.props = self.llama.props();
                }
            }
            poll_runtime_metrics(self.llama.http(), &base_url, &mut self.last_metrics).await;
        } else {
            self.last_metrics.server_state = current_state;
        }

        self.recompute_context_breakdown();
        let _ = self
            .ui_tx
            .send(AgentUpdate::Metrics(self.last_metrics.clone()));
    }

    fn recompute_context_breakdown(&mut self) {
        let sid = self.current_session_id();
        if let Ok(events) = self.store.load_events(&sid) {
            let bd = compute_context_breakdown(
                &events,
                self.prompt_assembly.system_tokens,
                self.prompt_assembly.agents_tokens,
                self.prompt_assembly.skills_tokens,
                self.microcompacted,
                &self.config.context,
            );
            let (projected, using_exact) = estimate_projected_context_tokens(
                &events,
                &bd,
                self.tool_schema_tokens,
                self.microcompacted,
            );
            self.last_metrics.context_used_tokens = projected;
            self.last_metrics.breakdown = bd;
            self.last_metrics.using_exact_prompt_tokens = using_exact;
            self.last_metrics.microcompacted = self.microcompacted;
            self.last_metrics.compaction_count = self.compaction_count;
            self.last_metrics.last_compaction_saved_tokens = self.last_compaction_saved_tokens;
            self.last_metrics.auto_compact_enabled = self.config.context.auto_compact_enabled;
            self.last_metrics.microcompact_threshold_pct =
                self.config.context.microcompact_threshold_pct;
            self.last_metrics.auto_compact_threshold_pct =
                self.config.context.auto_compact_threshold_pct;
        }
    }

    fn emit_full_session_state(&mut self) {
        let sid = self.current_session_id();
        if let Ok(sessions) = self.store.list_sessions(&self.workspace) {
            if let Some(current) = sessions.iter().find(|s| s.id == sid).cloned() {
                let events = self.store.load_events(&sid).unwrap_or_default();
                let checkpoints = self.store.list_checkpoints(&sid).unwrap_or_default();
                let _ = self.ui_tx.send(AgentUpdate::SessionLoaded {
                    session: current,
                    events,
                    checkpoints,
                });
            }
            let _ = self.ui_tx.send(AgentUpdate::SessionsList(sessions));
        }
        if let Ok(diffs) = self.store.session_diffs(&sid, &self.workspace) {
            let _ = self.ui_tx.send(AgentUpdate::DiffsUpdated(diffs));
        }
        let mem = MemoryStore::new(&self.workspace).load_memory_md();
        let _ = self.ui_tx.send(AgentUpdate::MemoryLoaded(mem));
        let _ = self
            .ui_tx
            .send(AgentUpdate::ConfigSynced(self.config.clone()));
        self.recompute_context_breakdown();
        let _ = self
            .ui_tx
            .send(AgentUpdate::Metrics(self.last_metrics.clone()));
    }

    fn check_project_trust(&self) {
        if let Ok(Some(fp)) = self.config.needs_project_trust(&self.workspace) {
            let _ = self.ui_tx.send(AgentUpdate::ProjectTrustPrompt {
                workspace: self.workspace.clone(),
                fingerprint: fp,
            });
        }
    }

    fn cancel_active_turn(&mut self) {
        if let Some(tok) = self.active_cancel.take() {
            tok.cancel();
        }
        self.pause_gate.set_paused(false);
        let mut pending = self.pending_approvals.lock();
        for (_, tx) in pending.drain() {
            let _ = tx.send(ApprovalDecision::Reject);
        }
    }

    async fn handle_command(
        &mut self,
        cmd: UiCommand,
        cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>,
    ) {
        match cmd {
            UiCommand::SendPrompt { text } => {
                self.anomaly_detector.reset_on_user_input();
                self.run_prompt_with_followups(text, cmd_rx).await;
            }
            UiCommand::Steer { text } => {
                self.inbox.lock().steer.push_back(text);
                self.emit_busy_status(false);
            }
            UiCommand::QueueFollowUp { text } => {
                self.inbox.lock().followup.push_back(text);
                self.emit_busy_status(false);
            }
            UiCommand::InterruptAndSend { text } => {
                self.cancel_active_turn();
                self.run_prompt_with_followups(text, cmd_rx).await;
            }
            UiCommand::TogglePause => {
                let paused = self.pause_gate.toggle();
                self.emit_busy_status(false);
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: if paused {
                        "Agent mis en pause (F6)".to_owned()
                    } else {
                        "Agent repris".to_owned()
                    },
                    is_error: false,
                });
            }
            UiCommand::StopTurn => {
                self.goal_state = None;
                self.cancel_active_turn();
            }
            UiCommand::ResolveApproval {
                request_id,
                decision,
            } => {
                if let Some(tx) = self.pending_approvals.lock().remove(&request_id) {
                    let _ = tx.send(decision);
                }
                let _ = self.ui_tx.send(AgentUpdate::ApprovalCleared { request_id });
            }
            UiCommand::MicrocompactNow => {
                self.microcompacted = true;
                self.recompute_context_breakdown();
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::Metrics(self.last_metrics.clone()));
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message:
                        "Microcompact appliqué (anciens résultats d'outils masqués dans le prompt)."
                            .to_owned(),
                    is_error: false,
                });
            }
            UiCommand::SetAutoCompactEnabled(enabled) => {
                self.config.context.auto_compact_enabled = enabled;
                let _ = self.config.save_global();
                self.recompute_context_breakdown();
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::ConfigSynced(self.config.clone()));
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::Metrics(self.last_metrics.clone()));
            }
            UiCommand::CompactNow => {
                self.execute_manual_compaction().await;
            }
            UiCommand::Rewind {
                checkpoint_id,
                mode,
            } => {
                let sid = self.current_session_id();
                match self.store.rewind(&sid, checkpoint_id, mode) {
                    Ok(_) => {
                        self.tracker.clear();
                        self.emit_full_session_state();
                        let _ = self.ui_tx.send(AgentUpdate::Toast {
                            message: "Rewind effectué avec succès.".to_owned(),
                            is_error: false,
                        });
                    }
                    Err(e) => {
                        let _ = self.ui_tx.send(AgentUpdate::Toast {
                            message: format!("Erreur rewind: {e}"),
                            is_error: true,
                        });
                    }
                }
            }
            UiCommand::RevertFile { path } => {
                let sid = self.current_session_id();
                match self.store.revert_file_to_session_start(&sid, &path) {
                    Ok(()) => {
                        self.tracker.clear();
                        self.emit_full_session_state();
                        let _ = self.ui_tx.send(AgentUpdate::Toast {
                            message: format!("Fichier restauré: {}", path.display()),
                            is_error: false,
                        });
                    }
                    Err(e) => {
                        let _ = self.ui_tx.send(AgentUpdate::Toast {
                            message: format!("Erreur restauration: {e}"),
                            is_error: true,
                        });
                    }
                }
            }
            UiCommand::NewSession => {
                match self
                    .store
                    .create_session(&self.workspace, "Nouvelle session", None)
                {
                    Ok(s) => {
                        *self.session_id.lock() = s.id;
                        self.reset_session_runtime_state();
                        self.emit_full_session_state();
                    }
                    Err(e) => {
                        let _ = self.ui_tx.send(AgentUpdate::Toast {
                            message: format!("Erreur création session: {e}"),
                            is_error: true,
                        });
                    }
                }
            }
            UiCommand::SwitchSession { session_id } => {
                let exists = self
                    .store
                    .list_sessions(&self.workspace)
                    .map(|list| list.iter().any(|s| s.id == session_id))
                    .unwrap_or(false);
                if !exists {
                    let _ = self.ui_tx.send(AgentUpdate::Toast {
                        message: format!("Session introuvable : {session_id}"),
                        is_error: true,
                    });
                    return;
                }
                *self.session_id.lock() = session_id.clone();
                let _ = self.store.recover_dangling_tool_calls(&session_id);
                self.reset_session_runtime_state();
                self.emit_full_session_state();
            }
            UiCommand::ForkSession { from_seq, title } => {
                let sid = self.current_session_id();
                match self.store.fork_session(&sid, from_seq, title.as_deref()) {
                    Ok(forked) => {
                        *self.session_id.lock() = forked.id;
                        self.reset_session_runtime_state();
                        self.emit_full_session_state();
                    }
                    Err(e) => {
                        let _ = self.ui_tx.send(AgentUpdate::Toast {
                            message: format!("Erreur fork: {e}"),
                            is_error: true,
                        });
                    }
                }
            }
            UiCommand::DeleteSession { session_id } => {
                let _ = self.store.delete_session(&session_id);
                if self.current_session_id() == session_id {
                    let list = self
                        .store
                        .list_sessions(&self.workspace)
                        .unwrap_or_default();
                    let next = if let Some(first) = list.first() {
                        Ok(first.clone())
                    } else {
                        self.store
                            .create_session(&self.workspace, "Session principale", None)
                    };
                    match next {
                        Ok(s) => {
                            *self.session_id.lock() = s.id;
                            self.reset_session_runtime_state();
                        }
                        Err(e) => {
                            let _ = self.ui_tx.send(AgentUpdate::Toast {
                                message: format!("Erreur création session de secours: {e}"),
                                is_error: true,
                            });
                            return;
                        }
                    }
                }
                self.emit_full_session_state();
            }
            UiCommand::SetReasoningEffort(effort) => {
                self.config.llama.reasoning_effort = effort;
                let _ = self.config.save_global();
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::ConfigSynced(self.config.clone()));
            }
            UiCommand::SetApprovalMode(mode) => {
                self.config.approval_mode = mode;
                let _ = self.config.save_global();
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::ConfigSynced(self.config.clone()));
            }
            UiCommand::LlamaStart => {
                self.start_llama_in_background();
            }
            UiCommand::LlamaStop => {
                self.llama.stop().await;
                self.last_metrics.server_state = LlamaServerState::Stopped;
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::Metrics(self.last_metrics.clone()));
            }
            UiCommand::LlamaRestart => {
                let llama = Arc::clone(&self.llama);
                let cfg = self.config.llama.clone();
                let log_tx = self.llama_log_tx.clone();
                let ui_tx = self.ui_tx.clone();
                let mut metrics = self.last_metrics.clone();
                metrics.server_state = LlamaServerState::Starting {
                    message: "Redémarrage llama-server...".to_owned(),
                };
                let _ = ui_tx.send(AgentUpdate::Metrics(metrics.clone()));
                tokio::spawn(async move {
                    match llama.restart(&cfg, Some(log_tx)).await {
                        Ok(props) => {
                            metrics.server_state = llama.state();
                            metrics.context_max_tokens = props.n_ctx as usize;
                            metrics.props = Some(props);
                            let _ = ui_tx.send(AgentUpdate::Metrics(metrics));
                        }
                        Err(e) => {
                            metrics.server_state = LlamaServerState::Error(e.to_string());
                            let _ = ui_tx.send(AgentUpdate::Metrics(metrics));
                        }
                    }
                });
            }
            UiCommand::UpdateConfig(new_cfg) => {
                self.config = *new_cfg;
                let _ = self.config.save_global();
                self.last_metrics.context_max_tokens = self.config.llama.ctx_size as usize;
                self.recompute_context_breakdown();
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::ConfigSynced(self.config.clone()));
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::Metrics(self.last_metrics.clone()));
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: "Configuration sauvegardée.".to_owned(),
                    is_error: false,
                });
            }
            UiCommand::TrustProject {
                workspace,
                fingerprint,
            } => {
                self.config.trusted_project_hashes.insert(fingerprint);
                let _ = self.config.save_global();
                if let Ok(merged) = self.config.with_trusted_project_override(&workspace) {
                    self.config = merged;
                    self.hooks = build_hooks(&self.workspace, &self.config.external_hooks);
                    let _ = self
                        .ui_tx
                        .send(AgentUpdate::ConfigSynced(self.config.clone()));
                }
            }
            UiCommand::StartGoal {
                objective,
                max_rounds,
            } => {
                self.goal_state = Some((objective.clone(), 0, max_rounds.max(1), 0));
                let sid = self.current_session_id();
                self.append_and_emit(
                    &sid,
                    SurfaceOp::MetadataOnly,
                    EventPayload::GoalStatus {
                        active: true,
                        objective: objective.clone(),
                        round: 1,
                        max_rounds,
                        note: "Boucle /goal démarrée".to_owned(),
                    },
                );
                let prompt = format!(
                    "Autonomous Goal Mode activated.\nObjective: {objective}\nWork methodically step by step, verify your edits with tools, and summarize once complete."
                );
                self.run_prompt_with_followups(prompt, cmd_rx).await;
            }
            UiCommand::StopGoal => {
                if let Some((obj, round, max_rounds, _)) = self.goal_state.take() {
                    let sid = self.current_session_id();
                    self.append_and_emit(
                        &sid,
                        SurfaceOp::MetadataOnly,
                        EventPayload::GoalStatus {
                            active: false,
                            objective: obj,
                            round,
                            max_rounds,
                            note: "Boucle /goal arrêtée".to_owned(),
                        },
                    );
                }
            }
            UiCommand::RunCodeReview { focus } => {
                self.run_code_review_session(focus, cmd_rx).await;
            }
            UiCommand::KillBackgroundJob { job_id } => {
                self.bg_jobs.kill(&job_id);
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::BackgroundJobs(self.bg_jobs.list()));
            }
            UiCommand::SaveMemory { content } => {
                let store = MemoryStore::new(&self.workspace);
                match store.save_memory_md(&content) {
                    Ok(()) => {
                        let _ = self.ui_tx.send(AgentUpdate::MemoryLoaded(content));
                        let _ = self.ui_tx.send(AgentUpdate::Toast {
                            message: "MEMORY.md sauvegardé.".to_owned(),
                            is_error: false,
                        });
                    }
                    Err(e) => {
                        let _ = self.ui_tx.send(AgentUpdate::Toast {
                            message: format!("Erreur sauvegarde MEMORY.md: {e}"),
                            is_error: true,
                        });
                    }
                }
            }
            UiCommand::OpenWorkspace(raw_ws) => {
                let new_ws = dunce::canonicalize(&raw_ws).unwrap_or(raw_ws);
                if new_ws.is_dir() {
                    self.cancel_active_turn();
                    match EventStore::open_for_workspace(&new_ws) {
                        Ok(new_store) => {
                            self.workspace = new_ws.clone();
                            self.store = Arc::new(new_store);
                            self.tracker.clear();
                            self.session_allowed_tools.clear();
                            self.microcompacted = false;
                            self.compaction_count = 0;
                            self.last_compaction_saved_tokens = 0;
                            self.consecutive_compact_failures = 0;
                            self.config.record_recent_workspace(&new_ws);
                            let _ = self.config.save_global();
                            // Clear prior workspace's external hooks and re-apply only if the new workspace is trusted.
                            self.config.external_hooks.clear();
                            if let Ok(merged) = self.config.with_trusted_project_override(&new_ws) {
                                self.config = merged;
                            }
                            self.hooks = build_hooks(&new_ws, &self.config.external_hooks);
                            let sessions = self.store.list_sessions(&new_ws).unwrap_or_default();
                            let sess = if let Some(first) = sessions.first() {
                                Ok(first.clone())
                            } else {
                                self.store
                                    .create_session(&new_ws, "Session principale", None)
                            };
                            let sess = match sess {
                                Ok(s) => s,
                                Err(e) => {
                                    let _ = self.ui_tx.send(AgentUpdate::Toast {
                                        message: format!("Erreur création session: {e}"),
                                        is_error: true,
                                    });
                                    return;
                                }
                            };
                            *self.session_id.lock() = sess.id;
                            self.reset_session_runtime_state();
                            self.prompt_assembly = assemble_system_prompt(
                                &new_ws,
                                &self.config.llama.display_model_name(),
                                self.config.always_on_max_chars,
                            );
                            self.section_tracker = SectionTracker::default();
                            self.section_tracker
                                .record_initial(&self.prompt_assembly.sections);
                            let _ = self.ui_tx.send(AgentUpdate::TodosUpdated {
                                todos: Vec::new(),
                                criteria: Vec::new(),
                            });
                            self.emit_full_session_state();
                            self.check_project_trust();
                            let _ = self.ui_tx.send(AgentUpdate::Toast {
                                message: format!("Répertoire ouvert : {}", new_ws.display()),
                                is_error: false,
                            });
                        }
                        Err(e) => {
                            let _ = self.ui_tx.send(AgentUpdate::Toast {
                                message: format!("Impossible d'ouvrir le répertoire : {e}"),
                                is_error: true,
                            });
                        }
                    }
                } else {
                    let _ = self.ui_tx.send(AgentUpdate::Toast {
                        message: format!("Répertoire introuvable : {}", new_ws.display()),
                        is_error: true,
                    });
                }
            }
            UiCommand::Shutdown => {}
        }
    }

    async fn run_code_review_session(
        &mut self,
        focus: Option<String>,
        cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>,
    ) {
        let parent_sid = self.current_session_id();
        let title = format!("Revue auto ({})", chrono::Local::now().format("%H:%M"));
        match self
            .store
            .create_session(&self.workspace, &title, Some(&parent_sid))
        {
            Ok(s) => {
                *self.session_id.lock() = s.id;
                self.reset_session_runtime_state();
                self.emit_full_session_state();
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: format!("Session de revue isolée ouverte : {title} (mémoire vierge)"),
                    is_error: false,
                });
                let focus_line = focus
                    .as_deref()
                    .filter(|f| !f.trim().is_empty())
                    .map(|f| format!("\nPriorité demandée : {f}"))
                    .unwrap_or_default();
                let prompt = format!(
                    "Mode Revue de Code Automatique (session isolée à mémoire vierge).{focus_line}\n\
                     1. Inspecte l'état du projet avec `git_status`, `git_diff` et `glob` / `read_file` sur les fichiers récents.\n\
                     2. Audite rigoureusement : bugs, cas limites, sécurité, gestion d'erreurs, qualité et tests.\n\
                     3. Lance les vérifications rapides applicables (ex. `cargo test` et `cargo clippy --all-targets -- -D warnings` si projet Rust).\n\
                     4. Produis un rapport concis et actionnable classé par sévérité (Critique / Haute / Moyenne / OK), avec `fichier:ligne`."
                );
                if let Err(e) = self.run_single_turn(&prompt, cmd_rx).await {
                    let sid = self.current_session_id();
                    self.append_and_emit(
                        &sid,
                        SurfaceOp::Append,
                        EventPayload::SystemNote {
                            text: format!("Erreur pendant la revue auto: {e}"),
                            is_error: true,
                        },
                    );
                }
                self.emit_busy_status(false);
            }
            Err(e) => {
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: format!("Erreur création session de revue: {e}"),
                    is_error: true,
                });
            }
        }
    }

    async fn execute_manual_compaction(&mut self) {
        let sid = self.current_session_id();
        let client = LlamaClient::new(self.llama.http().clone(), self.config.llama.base_url());
        let tools = self.registry.definitions();
        let cancel = CancellationToken::new();
        self.emit_busy_status(true);
        match run_kv_safe_compaction(
            &self.store,
            &sid,
            &client,
            &self.config.llama,
            &self.config.context,
            self.last_metrics.props.as_ref(),
            &self.prompt_assembly.system_prompt,
            &tools,
            self.microcompacted,
            0, // Manual compact summarizes entire active window cleanly
            cancel,
        )
        .await
        {
            Ok((_, saved)) => {
                self.microcompacted = false;
                self.consecutive_compact_failures = 0;
                self.compaction_count += 1;
                self.last_compaction_saved_tokens = saved;
                self.emit_full_session_state();
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: format!("Compaction KV-safe terminée (~{saved} tokens libérés)."),
                    is_error: false,
                });
            }
            Err(e) => {
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: format!("Compaction impossible: {e}"),
                    is_error: true,
                });
            }
        }
        self.emit_busy_status(false);
    }

    async fn run_prompt_with_followups(
        &mut self,
        initial_prompt: String,
        cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>,
    ) {
        let mut next_prompt = Some(initial_prompt);

        while let Some(prompt_text) = next_prompt.take() {
            let outcome = self.run_single_turn(&prompt_text, cmd_rx).await;
            if let Err(e) = outcome {
                error!("Turn error: {e}");
                let sid = self.current_session_id();
                self.append_and_emit(
                    &sid,
                    SurfaceOp::MetadataOnly,
                    EventPayload::SystemNote {
                        text: format!("Erreur pendant le tour: {e}"),
                        is_error: true,
                    },
                );
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: format!("Erreur: {e}"),
                    is_error: true,
                });
                self.goal_state = None;
                break;
            }

            if let Some(fu) = self.inbox.lock().followup.pop_front() {
                next_prompt = Some(fu);
                continue;
            }

            // Autonomous /goal continuation with stall guard (from `a0lite`).
            if let Some((objective, mut round, max_rounds, mut stalled)) = self.goal_state.take() {
                let had_tools = outcome.unwrap_or(false);
                round += 1;
                if !had_tools {
                    stalled += 1;
                } else {
                    stalled = 0;
                }
                if round >= max_rounds || stalled >= 2 {
                    let sid = self.current_session_id();
                    let note = if stalled >= 2 {
                        "Boucle /goal mise en pause (2 tours consécutifs sans appel d'outil)."
                    } else {
                        "Boucle /goal terminée (nombre max de tours atteint)."
                    };
                    let finished_objective = objective.clone();
                    self.append_and_emit(
                        &sid,
                        SurfaceOp::MetadataOnly,
                        EventPayload::GoalStatus {
                            active: false,
                            objective,
                            round,
                            max_rounds,
                            note: note.to_owned(),
                        },
                    );
                    if self.config.auto_review_after_goal {
                        self.run_code_review_session(
                            Some(format!("Revue auto fin de /goal : {finished_objective}")),
                            cmd_rx,
                        )
                        .await;
                    }
                } else {
                    let sid = self.current_session_id();
                    self.append_and_emit(
                        &sid,
                        SurfaceOp::MetadataOnly,
                        EventPayload::GoalStatus {
                            active: true,
                            objective: objective.clone(),
                            round,
                            max_rounds,
                            note: format!("Tour {round}/{max_rounds}"),
                        },
                    );
                    self.goal_state = Some((objective.clone(), round, max_rounds, stalled));
                    next_prompt = Some(format!(
                        "Continue working toward the goal: {objective}. Verify progress or summarize if finished."
                    ));
                }
            }
        }

        self.emit_busy_status(false);
    }

    /// Executes one full user turn (possibly spanning multiple LLM + tool-batch steps)
    /// and returns `Ok(true)` if at least one tool was invoked.
    pub async fn run_single_turn(
        &mut self,
        user_text: &str,
        cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>,
    ) -> Result<bool> {
        let sid = self.current_session_id();
        let cancel = CancellationToken::new();
        self.active_cancel = Some(cancel.clone());
        self.emit_busy_status(true);

        // Update session title automatically on the first user message.
        if let Ok(events) = self.store.load_events(&sid)
            && events.is_empty()
        {
            let short_title: String = user_text.chars().take(48).collect();
            let _ = self.store.rename_session(&sid, short_title.trim());
            if let Ok(sessions) = self.store.list_sessions(&self.workspace) {
                let _ = self.ui_tx.send(AgentUpdate::SessionsList(sessions));
            }
        }

        // Check workspace section checksums without mutating Node 0 system prompt (KV-cache safe!).
        let fresh_prompt = assemble_system_prompt(
            &self.workspace,
            &self.config.llama.display_model_name(),
            self.config.always_on_max_chars,
        );
        let section_delta = self.section_tracker.diff_and_update(&fresh_prompt.sections);
        let full_user_text = match section_delta {
            Some(delta) => format!("{delta}\n\n{user_text}"),
            None => user_text.to_owned(),
        };

        let user_ev = self.append_and_emit(
            &sid,
            SurfaceOp::Append,
            EventPayload::UserMessage {
                text: full_user_text,
                hidden: false,
            },
        );
        self.turn_seq.store(user_ev.seq, Ordering::SeqCst);

        // Ensure llama-server is reachable (or auto-started).
        let base_url = self.config.llama.base_url();
        if !self.llama.probe_health(&base_url).await {
            let props = self
                .llama
                .ensure_started(&self.config.llama, Some(self.llama_log_tx.clone()))
                .await?;
            self.last_metrics.server_state = self.llama.state();
            self.last_metrics.context_max_tokens = props.n_ctx as usize;
            self.last_metrics.props = Some(props);
        }

        let client = LlamaClient::new(self.llama.http().clone(), base_url);
        let tools = self.registry.definitions();
        let mut any_tool_called = false;
        let mut length_continuations = 0u32;
        let mut preflight_aborts = 0u32;
        let mut truncated_tool_calls = 0u32;
        let mut step_count = 0u32;
        const MAX_STEPS_PER_TURN: u32 = 64;

        loop {
            if cancel.is_cancelled() {
                break;
            }
            self.wait_if_paused_with_cmds(&cancel, cmd_rx).await;
            if cancel.is_cancelled() {
                break;
            }
            step_count += 1;
            if step_count > MAX_STEPS_PER_TURN {
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: format!(
                        "Tour interrompu après {MAX_STEPS_PER_TURN} étapes (garde-fou anti-boucle)."
                    ),
                    is_error: true,
                });
                break;
            }

            // Drain non-prompt control commands between steps (pause, stop, steer, approval).
            self.drain_control_commands(cmd_rx);

            // Inject any waiting steering/inject messages cleanly as user messages.
            let (steers, injects) = {
                let mut guard = self.inbox.lock();
                let s: Vec<String> = guard.steer.drain(..).collect();
                let i: Vec<String> = guard.inject.drain(..).collect();
                (s, i)
            };
            for s in steers {
                self.append_and_emit(
                    &sid,
                    SurfaceOp::Append,
                    EventPayload::UserMessage {
                        text: format!("<steer>\n{s}\n</steer>"),
                        hidden: false,
                    },
                );
            }
            for i in injects {
                self.append_and_emit(
                    &sid,
                    SurfaceOp::Append,
                    EventPayload::UserMessage {
                        text: i,
                        hidden: true,
                    },
                );
            }

            // Check context pressure & idle TTL -> Tier-1 Microcompact -> immediate recompute -> Tier-2 Full Auto-Compact.
            self.recompute_context_breakdown();
            let mut used = self.last_metrics.context_used_tokens;
            let max_ctx = self.last_metrics.context_max_tokens.max(4_096);

            if self.config.context.auto_compact_enabled {
                let events_now = self.store.load_events(&sid)?;
                let idle_secs = self.last_activity_at.elapsed().as_secs();
                let idle_expired = self.config.context.idle_microcompact_mins > 0
                    && idle_secs >= self.config.context.idle_microcompact_mins * 60
                    && count_active_tool_results(&events_now)
                        > self.config.context.keep_recent_tool_results;

                // Tier-1 Microcompact mutates old tool outputs & reasoning in the prefix,
                // which would invalidate a hot llama.cpp KV-cache mid-session. Only trigger it
                // automatically when the session has been idle (KV cache already cold); hot
                // sessions preserve 98-100% KV reuse until Tier-2 Full Auto-Compact triggers.
                if !self.microcompacted && idle_expired {
                    let before_tok = used;
                    self.microcompacted = true;
                    self.recompute_context_breakdown();
                    used = self.last_metrics.context_used_tokens;
                    self.append_and_emit(
                        &sid,
                        SurfaceOp::MetadataOnly,
                        EventPayload::CompactionPrune {
                            cleared_tool_results: count_active_tool_results(&events_now)
                                .saturating_sub(self.config.context.keep_recent_tool_results),
                            estimated_tokens_saved: before_tok.saturating_sub(used),
                        },
                    );
                }

                // Evaluate Tier-2 right after microcompact recomputation (not `else if`!).
                if should_full_compact(
                    used,
                    max_ctx,
                    self.config.context.auto_compact_threshold_pct,
                ) && self.consecutive_compact_failures < 3
                {
                    match run_kv_safe_compaction(
                        &self.store,
                        &sid,
                        &client,
                        &self.config.llama,
                        &self.config.context,
                        self.last_metrics.props.as_ref(),
                        &self.prompt_assembly.system_prompt,
                        &tools,
                        self.microcompacted,
                        self.config.context.keep_recent_tokens,
                        cancel.clone(),
                    )
                    .await
                    {
                        Ok((_, saved)) => {
                            self.microcompacted = false;
                            self.consecutive_compact_failures = 0;
                            self.compaction_count += 1;
                            self.last_compaction_saved_tokens = saved;
                            self.emit_full_session_state();
                            let _ = self.ui_tx.send(AgentUpdate::Toast {
                                message: format!(
                                    "Auto-compaction KV-safe effectuée (~{saved} tokens libérés)."
                                ),
                                is_error: false,
                            });
                        }
                        Err(e) => {
                            self.consecutive_compact_failures += 1;
                            warn!(
                                "Auto-compaction failed ({}/3): {e}",
                                self.consecutive_compact_failures
                            );
                            if self.consecutive_compact_failures >= 3 {
                                let _ = self.ui_tx.send(AgentUpdate::Toast {
                                    message: "Auto-compact en pause après 3 échecs consécutifs."
                                        .to_owned(),
                                    is_error: true,
                                });
                            }
                        }
                    }
                }
            }
            self.last_activity_at = std::time::Instant::now();

            let events = self.store.load_events(&sid)?;
            let mut messages = EventStore::derive_messages(
                &events,
                &self.prompt_assembly.system_prompt,
                self.microcompacted
                    .then_some(self.config.context.keep_recent_tool_results),
                self.microcompacted
                    .then_some(self.config.context.prune_old_reasoning_turns),
            );

            // Dynamic max_tokens clamp (from `openfox`) so we never overflow context_window.
            let est_prompt_tokens: usize = messages
                .iter()
                .map(|m| estimate_tokens(m.content.as_deref().unwrap_or("")))
                .sum();
            let remaining = max_ctx.saturating_sub(est_prompt_tokens + 512).max(256);
            let mut clamped_max =
                (self.config.llama.max_output_tokens as usize).min(remaining) as u32;

            let mut step_result = None;
            let mut retry_seed: Option<u64> = None;
            let mut empty_attempts = 0u32;
            let mut guard_retries = 0u32;
            let mut overflow_retries = 0u32;
            let mut extra_nudge: Option<String> = None;

            for _attempt in 0..5 {
                let mut call_messages = messages.clone();
                if let Some(nudge) = &extra_nudge {
                    call_messages.push(ChatMessage {
                        role: "user".to_owned(),
                        content: Some(nudge.clone()),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                }

                let turn_id = Uuid::new_v4().to_string();
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::Stream(StreamDelta::TurnStarted { turn_id }));

                let opts = ChatRequestOptions {
                    model_name: self.config.llama.display_model_name(),
                    reasoning_effort: self.config.llama.reasoning_effort,
                    max_tokens: clamped_max,
                    temperature: self.config.llama.temperature,
                    top_p: self.config.llama.top_p,
                    top_k: self.config.llama.top_k,
                    min_p: self.config.llama.min_p,
                    seed: retry_seed,
                    tool_call_mode: self.config.llama.tool_call_mode,
                };

                let mut rep_guard = RepetitionLoopGuard::new();
                let mut pat_guard = AutoRetryPatterns::default();
                let mut preflight =
                    MidStreamPreflight::new(self.workspace.clone(), Arc::clone(&self.tracker));
                let ui_tx_stream = self.ui_tx.clone();
                let step_cancel = cancel.child_token();
                let props_snapshot = self.last_metrics.props.clone();

                let stream_res = {
                    let stream_fut = client.stream_chat(
                        &call_messages,
                        &tools,
                        props_snapshot.as_ref(),
                        &opts,
                        step_cancel,
                        |delta| {
                            if let StreamAction::Abort { reason, guard } = rep_guard.observe(delta)
                            {
                                return StreamAction::Abort { reason, guard };
                            }
                            if let StreamAction::Abort { reason, guard } = pat_guard.observe(delta)
                            {
                                return StreamAction::Abort { reason, guard };
                            }
                            if let StreamAction::Abort { reason, guard } = preflight.observe(delta)
                            {
                                return StreamAction::Abort { reason, guard };
                            }
                            let _ = ui_tx_stream.send(AgentUpdate::Stream(delta.clone()));
                            StreamAction::Continue
                        },
                    );
                    tokio::pin!(stream_fut);
                    loop {
                        tokio::select! {
                            res = &mut stream_fut => break res,
                            maybe_cmd = cmd_rx.recv() => {
                                match maybe_cmd {
                                    Some(UiCommand::Shutdown) | None => {
                                        self.cancel_active_turn();
                                    }
                                    Some(cmd) => {
                                        self.handle_non_blocking_control(cmd);
                                    }
                                }
                            }
                        }
                    }
                };

                let res = match stream_res {
                    Ok(r) => r,
                    Err(e) if is_context_length_error(&e) && overflow_retries < 2 => {
                        overflow_retries += 1;
                        clamped_max = (clamped_max / 2).max(256);
                        self.append_and_emit(
                            &sid,
                            SurfaceOp::MetadataOnly,
                            EventPayload::GuardTriggered {
                                guard: "context_overflow_recovery".to_owned(),
                                detail: format!(
                                    "Dépassement de contexte détecté; compaction d'urgence ({overflow_retries}/2)"
                                ),
                            },
                        );

                        if !self.microcompacted {
                            self.microcompacted = true;
                        }
                        let compact_ok = run_kv_safe_compaction(
                            &self.store,
                            &sid,
                            &client,
                            &self.config.llama,
                            &self.config.context,
                            self.last_metrics.props.as_ref(),
                            &self.prompt_assembly.system_prompt,
                            &tools,
                            true,
                            self.config.context.keep_recent_tokens,
                            cancel.clone(),
                        )
                        .await;
                        match compact_ok {
                            Ok((_, saved)) => {
                                self.microcompacted = false;
                                self.compaction_count += 1;
                                self.last_compaction_saved_tokens = saved;
                            }
                            Err(_) => {
                                if let Ok((_, saved)) = run_deterministic_emergency_compaction(
                                    &self.store,
                                    &sid,
                                    self.config.context.keep_recent_tokens / 2,
                                ) {
                                    self.microcompacted = false;
                                    self.compaction_count += 1;
                                    self.last_compaction_saved_tokens = saved;
                                }
                            }
                        }
                        self.emit_full_session_state();
                        let updated_events = self.store.load_events(&sid)?;
                        messages = EventStore::derive_messages(
                            &updated_events,
                            &self.prompt_assembly.system_prompt,
                            self.microcompacted
                                .then_some(self.config.context.keep_recent_tool_results),
                            self.microcompacted
                                .then_some(self.config.context.prune_old_reasoning_turns),
                        );
                        continue;
                    }
                    Err(e) if is_malformed_tool_json_error(&e) && guard_retries < 3 => {
                        guard_retries += 1;
                        retry_seed = Some(100 + u64::from(guard_retries));
                        self.append_and_emit(
                            &sid,
                            SurfaceOp::MetadataOnly,
                            EventPayload::GuardTriggered {
                                guard: "malformed_tool_json_retry".to_owned(),
                                detail: format!(
                                    "JSON d'outil invalide rejeté par llama-server; nouvel essai ({guard_retries}/3)"
                                ),
                            },
                        );
                        extra_nudge = Some(
                            "<system-reminder>Your previous tool call failed because its JSON arguments were malformed or truncated. Re-issue the tool call with valid JSON (emit one focused tool call at a time if arguments are large).</system-reminder>"
                                .to_owned(),
                        );
                        continue;
                    }
                    Err(e) => return Err(e),
                };

                let _ = self
                    .ui_tx
                    .send(AgentUpdate::Stream(StreamDelta::StepFinished {
                        finish_reason: res.finish_reason,
                        usage: res.usage.clone(),
                    }));

                // Update live speed/KV telemetry immediately from completion usage/timings.
                self.apply_step_usage(&res.usage);

                if res.finish_reason == FinishReason::Cancelled {
                    step_result = Some(res);
                    break;
                }

                // Repetition or auto-pattern abort -> record guard event & retry cleanly.
                if res.finish_reason == FinishReason::RepetitionAborted {
                    if let Some((guard_name, reason)) = &res.abort_guard {
                        self.append_and_emit(
                            &sid,
                            SurfaceOp::MetadataOnly,
                            EventPayload::GuardTriggered {
                                guard: guard_name.clone(),
                                detail: reason.clone(),
                            },
                        );
                    }
                    if guard_retries < 2 {
                        guard_retries += 1;
                        retry_seed = Some(100 + u64::from(guard_retries));
                        extra_nudge = Some(
                            "<system-reminder>Your previous generation entered a repetition or formatting loop and was aborted. Respond concisely without repeating.</system-reminder>".to_owned()
                        );
                        continue;
                    }
                    anyhow::bail!(
                        "Génération interrompue après 3 boucles de répétition consécutives."
                    );
                }

                // Empty reply healer (`a0lite`).
                if res.content.trim().is_empty()
                    && res.tool_calls.is_empty()
                    && res.reasoning.trim().is_empty()
                    && empty_attempts < 2
                {
                    empty_attempts += 1;
                    if empty_attempts == 2 {
                        extra_nudge = Some(
                            "[Your previous reply was empty. Reply with concise text or call a tool.]"
                                .to_owned(),
                        );
                    }
                    continue;
                }

                step_result = Some(res);
                break;
            }

            let Some(res) = step_result else {
                anyhow::bail!("Échec de génération après plusieurs tentatives.");
            };

            if res.finish_reason == FinishReason::Cancelled {
                self.append_and_emit(
                    &sid,
                    SurfaceOp::Append,
                    EventPayload::UserMessage {
                        text: "[Request interrupted by user]".to_owned(),
                        hidden: false,
                    },
                );
                break;
            }

            // Handle MidStreamPreflight abort on unread edit/write.
            if res.finish_reason == FinishReason::PreflightAborted
                && let Some((guard, reason)) = &res.abort_guard
            {
                self.append_and_emit(
                    &sid,
                    SurfaceOp::MetadataOnly,
                    EventPayload::GuardTriggered {
                        guard: guard.clone(),
                        detail: reason.clone(),
                    },
                );
                let tool_records: Vec<ToolCallRecord> =
                    res.tool_calls.iter().map(chat_call_to_record).collect();
                self.append_and_emit(
                    &sid,
                    SurfaceOp::Append,
                    EventPayload::AssistantMessage {
                        reasoning: res.reasoning,
                        content: res.content,
                        tool_calls: tool_records.clone(),
                        finish_reason: FinishReason::PreflightAborted,
                        usage: res.usage,
                    },
                );
                for tc in tool_records {
                    self.append_and_emit(
                        &sid,
                        SurfaceOp::Append,
                        EventPayload::ToolResult(ToolResultRecord {
                            tool_call_id: tc.id,
                            tool_name: tc.name,
                            ok: false,
                            content: render_tool_result_content(false, reason),
                            diff_preview: None,
                            spill_path: None,
                            screenshot_path: None,
                            duration_ms: 0,
                        }),
                    );
                }
                preflight_aborts += 1;
                if preflight_aborts >= 4 {
                    anyhow::bail!(
                        "Arrêt après 4 tentatives d'édition sans lecture préalable (`read_file`)."
                    );
                }
                continue;
            }

            // Length-stop guard (`pi` + `ZCode`): refuse truncated tool calls, or continue prose.
            if res.finish_reason == FinishReason::Length && !res.tool_calls.is_empty() {
                let tool_records: Vec<ToolCallRecord> =
                    res.tool_calls.iter().map(chat_call_to_record).collect();
                self.append_and_emit(
                    &sid,
                    SurfaceOp::Append,
                    EventPayload::AssistantMessage {
                        reasoning: res.reasoning,
                        content: res.content,
                        tool_calls: tool_records.clone(),
                        finish_reason: FinishReason::Length,
                        usage: res.usage,
                    },
                );
                for tc in tool_records {
                    self.append_and_emit(
                        &sid,
                        SurfaceOp::Append,
                        EventPayload::ToolResult(ToolResultRecord {
                            tool_call_id: tc.id,
                            tool_name: tc.name,
                            ok: false,
                            content: render_tool_result_content(
                                false,
                                "Tool call arguments were truncated due to output length limit (`finish_reason == length`). Re-issue the tool call concisely.",
                            ),
                            diff_preview: None,
                            spill_path: None,
                            screenshot_path: None,
                            duration_ms: 0,
                        }),
                    );
                }
                truncated_tool_calls += 1;
                if truncated_tool_calls >= 4 {
                    anyhow::bail!(
                        "Arrêt après 4 appels d'outil tronqués (`finish_reason == length`)."
                    );
                }
                continue;
            }

            let tool_records: Vec<ToolCallRecord> =
                res.tool_calls.iter().map(chat_call_to_record).collect();
            self.append_and_emit(
                &sid,
                SurfaceOp::Append,
                EventPayload::AssistantMessage {
                    reasoning: res.reasoning,
                    content: res.content,
                    tool_calls: tool_records.clone(),
                    finish_reason: res.finish_reason,
                    usage: res.usage,
                },
            );

            if tool_records.is_empty() {
                if res.finish_reason == FinishReason::Length && length_continuations < 3 {
                    length_continuations += 1;
                    self.append_and_emit(
                        &sid,
                        SurfaceOp::Append,
                        EventPayload::UserMessage {
                            text: "Output token limit hit. Resume directly where you left off — no apology.".to_owned(),
                            hidden: true,
                        },
                    );
                    continue;
                }
                break;
            }

            any_tool_called = true;
            self.execute_tool_batch(&sid, &tool_records, &cancel, cmd_rx)
                .await;
        }

        if let Ok(diffs) = self.store.session_diffs(&sid, &self.workspace) {
            let _ = self.ui_tx.send(AgentUpdate::DiffsUpdated(diffs));
        }
        self.recompute_context_breakdown();
        let _ = self
            .ui_tx
            .send(AgentUpdate::Metrics(self.last_metrics.clone()));
        self.active_cancel = None;
        Ok(any_tool_called)
    }

    /// 2-phase tool batch scheduler (`deepseek-harness`):
    /// prepares/approves calls in model order, runs `read_only` tools concurrently (`Semaphore(6)`)
    /// and mutating tools sequentially, then commits results in exact model order.
    async fn execute_tool_batch(
        &mut self,
        sid: &str,
        calls: &[ToolCallRecord],
        cancel: &CancellationToken,
        cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>,
    ) {
        enum PreparedCall {
            ImmediateError { tc: ToolCallRecord, message: String },
            Ready { tc: ToolCallRecord, read_only: bool },
        }

        let mut prepared = Vec::with_capacity(calls.len());

        // Phase 1: Prepare & check policy/hooks/approvals sequentially in model order.
        for tc in calls {
            if cancel.is_cancelled() {
                prepared.push(PreparedCall::ImmediateError {
                    tc: tc.clone(),
                    message: "[Interrupted by user]".to_owned(),
                });
                continue;
            }
            let Some(tool) = self.registry.get(&tc.name).cloned() else {
                prepared.push(PreparedCall::ImmediateError {
                    tc: tc.clone(),
                    message: format!("Unknown tool `{}`", tc.name),
                });
                continue;
            };

            if tc.name == "delegate_task" && self.subagent_depth > 0 {
                prepared.push(PreparedCall::ImmediateError {
                    tc: tc.clone(),
                    message: "Recursive `delegate_task` is disabled inside a subagent session; complete your assigned subtask directly.".to_owned(),
                });
                continue;
            }

            let read_only = tool.is_read_only(&tc.arguments)
                || (tc.name == "delegate_task"
                    && tc
                        .arguments
                        .get("read_only")
                        .and_then(Value::as_bool)
                        .unwrap_or(false));
            if self.subagent_read_only && !read_only {
                prepared.push(PreparedCall::ImmediateError {
                    tc: tc.clone(),
                    message: format!(
                        "Blocked in read-only subagent session: `{}` is mutating.",
                        tc.name
                    ),
                });
                continue;
            }
            if !read_only && matches!(self.config.approval_mode, ApprovalMode::Plan) {
                prepared.push(PreparedCall::ImmediateError {
                    tc: tc.clone(),
                    message: format!(
                        "Blocked in Plan mode: `{}` is mutating. Switch to Safe/Auto-Edits/YOLO to apply changes.",
                        tc.name
                    ),
                });
                continue;
            }

            // PreToolUse hooks
            let mut denied_reason = None;
            for hook in &self.hooks {
                if let HookDecision::Deny(msg) = hook.pre_tool_use(&tc.name, &tc.arguments) {
                    denied_reason = Some(msg);
                    break;
                }
            }
            if let Some(msg) = denied_reason {
                prepared.push(PreparedCall::ImmediateError {
                    tc: tc.clone(),
                    message: format!("Hook denied `{}`: {msg}", tc.name),
                });
                continue;
            }

            // Approval gate (fail-closed)
            let needs_approval = tool.requires_approval(&tc.arguments, self.config.approval_mode)
                && !self.session_allowed_tools.contains(&tc.name);
            if needs_approval {
                let decision = self.request_user_approval(sid, tc, cancel, cmd_rx).await;
                match decision {
                    ApprovalDecision::AllowOnce => {}
                    ApprovalDecision::AllowSession => {
                        self.session_allowed_tools.insert(tc.name.clone());
                    }
                    ApprovalDecision::Reject => {
                        prepared.push(PreparedCall::ImmediateError {
                            tc: tc.clone(),
                            message: format!("User rejected `{}` execution.", tc.name),
                        });
                        continue;
                    }
                }
            }

            prepared.push(PreparedCall::Ready {
                tc: tc.clone(),
                read_only,
            });
        }

        // Phase 2: Execute consecutive read-only runs in parallel (max 6) and mutating tools as barriers.
        let ctx = self.tool_context();
        let sem = Arc::new(Semaphore::new(6));
        let mut results: Vec<Option<(ToolCallRecord, ToolOutput, u64)>> =
            vec![None; prepared.len()];

        let mut i = 0usize;
        while i < prepared.len() {
            match &prepared[i] {
                PreparedCall::ImmediateError { tc, message } => {
                    results[i] = Some((tc.clone(), ToolOutput::err(message.clone()), 0));
                    i += 1;
                }
                PreparedCall::Ready {
                    tc,
                    read_only: false,
                } => {
                    if cancel.is_cancelled() {
                        results[i] = Some((
                            tc.clone(),
                            ToolOutput::err("Tool execution cancelled by user."),
                            0,
                        ));
                    } else if tc.name == "delegate_task" {
                        let started = std::time::Instant::now();
                        let out = self.run_delegated_subagent(tc, cancel, cmd_rx).await;
                        results[i] = Some((tc.clone(), out, started.elapsed().as_millis() as u64));
                    } else {
                        let out = self.run_single_tool(tc, &ctx).await;
                        results[i] = Some(out);
                    }
                    i += 1;
                }
                PreparedCall::Ready {
                    read_only: true, ..
                } => {
                    let start = i;
                    while i < prepared.len()
                        && matches!(
                            &prepared[i],
                            PreparedCall::Ready {
                                read_only: true,
                                ..
                            }
                        )
                    {
                        i += 1;
                    }
                    let mut handles = Vec::new();
                    for (slot_idx, item) in prepared.iter().enumerate().take(i).skip(start) {
                        if let PreparedCall::Ready { tc, .. } = item {
                            let tc_fallback = tc.clone();
                            let tc_c = tc.clone();
                            let reg = Arc::clone(&self.registry);
                            let ctx_c = ctx.clone();
                            let sem_c = Arc::clone(&sem);
                            let h = tokio::spawn(async move {
                                let _permit = sem_c.acquire().await.expect("semaphore");
                                let started = std::time::Instant::now();
                                let out = match reg.get(&tc_c.name) {
                                    Some(tool) => {
                                        match tool.execute(tc_c.arguments.clone(), &ctx_c).await {
                                            Ok(o) => o,
                                            Err(e) => ToolOutput::err(format!("{e}")),
                                        }
                                    }
                                    None => {
                                        ToolOutput::err(format!("Unknown tool `{}`", tc_c.name))
                                    }
                                };
                                (slot_idx, tc_c, out, started.elapsed().as_millis() as u64)
                            });
                            handles.push((slot_idx, tc_fallback, h));
                        }
                    }
                    for (slot_idx, tc_fallback, h) in handles {
                        match h.await {
                            Ok((idx, tc_c, out, ms)) => {
                                results[idx] = Some((tc_c, out, ms));
                            }
                            Err(e) => {
                                results[slot_idx] = Some((
                                    tc_fallback,
                                    ToolOutput::err(format!("Tool task panicked: {e}")),
                                    0,
                                ));
                            }
                        }
                    }
                }
            }
        }

        // Phase 3: Commit ToolResult events strictly in model order + run PostToolUse hooks + anomaly check.
        let mut anomalies = Vec::new();
        for entry in results.into_iter().flatten() {
            let (tc, mut out, ms) = entry;
            for hook in &self.hooks {
                hook.post_tool_use(&tc.name, &tc.arguments, &mut out);
            }
            let rendered = render_tool_result_content(out.ok, &out.content);
            if let Some(nudge) = self
                .anomaly_detector
                .record(&tc.name, &tc.arguments, &rendered)
            {
                anomalies.push(nudge);
            }
            self.append_and_emit(
                sid,
                SurfaceOp::Append,
                EventPayload::ToolResult(ToolResultRecord {
                    tool_call_id: tc.id,
                    tool_name: tc.name,
                    ok: out.ok,
                    content: rendered,
                    diff_preview: out.diff_preview,
                    spill_path: out.spill_path,
                    screenshot_path: out.screenshot_path,
                    duration_ms: ms,
                }),
            );
        }

        for nudge in anomalies {
            self.append_and_emit(
                sid,
                SurfaceOp::Append,
                EventPayload::UserMessage {
                    text: nudge,
                    hidden: true,
                },
            );
        }
    }

    /// Executes a `delegate_task` call inside an isolated child SQLite session (`parent_id = current`),
    /// returning only a compact structured synthesis to the orchestrator (one-way filter).
    async fn run_delegated_subagent(
        &mut self,
        tc: &ToolCallRecord,
        cancel: &CancellationToken,
        cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>,
    ) -> ToolOutput {
        let Some(title) = tc
            .arguments
            .get("title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
        else {
            return ToolOutput::err("delegate_task missing required parameter `title`.");
        };
        let Some(instructions) = tc
            .arguments
            .get("instructions")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
        else {
            return ToolOutput::err("delegate_task missing required parameter `instructions`.");
        };
        let files: Vec<String> = tc
            .arguments
            .get("files")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let read_only = tc
            .arguments
            .get("read_only")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let verify_command = tc
            .arguments
            .get("verify_command")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let max_steps = tc
            .arguments
            .get("max_steps")
            .and_then(Value::as_u64)
            .map_or(10u32, |v| (v as u32).clamp(1, 20));
        let subagent_effort = match tc.arguments.get("effort").and_then(Value::as_str) {
            Some("high") => harness_protocol::ReasoningEffort::High,
            Some("medium") => harness_protocol::ReasoningEffort::Medium,
            Some("off") => harness_protocol::ReasoningEffort::Off,
            _ => {
                if self.config.llama.reasoning_effort == harness_protocol::ReasoningEffort::Off {
                    harness_protocol::ReasoningEffort::Off
                } else {
                    harness_protocol::ReasoningEffort::Low
                }
            }
        };

        let parent_sid = self.current_session_id();
        let session_title = format!("[Tâche] {title}");
        let child_session =
            match self
                .store
                .create_session(&self.workspace, &session_title, Some(&parent_sid))
            {
                Ok(s) => s,
                Err(e) => return ToolOutput::err(format!("Failed to create child session: {e}")),
            };
        let child_sid = child_session.id.clone();

        if let Ok(list) = self.store.list_sessions(&self.workspace) {
            let _ = self.ui_tx.send(AgentUpdate::SessionsList(list));
        }
        let _ = self.ui_tx.send(AgentUpdate::Toast {
            message: format!("Sous-agent démarré : {title} (session vierge)"),
            is_error: false,
        });

        let mut prompt = format!("Subagent Task: {title}\n\nInstructions:\n{instructions}\n");
        if !files.is_empty() {
            prompt.push_str(&format!("\nOwned / relevant files: {}\n", files.join(", ")));
            // Pre-load small existing files directly into the subagent brief (recording them in FileTracker
            // so CAS read-before-edit stays satisfied) — eliminates a full read_file LLM round-trip while
            // keeping the Node 0 system/tool KV-cache prefix 100% intact.
            let mut preload_budget = 4_000usize;
            let mut preloaded = String::new();
            for rel in &files {
                if preload_budget == 0 {
                    break;
                }
                if let Ok(resolved) =
                    harness_tools::tracker::resolve_workspace_path(&self.workspace, rel)
                    && resolved.is_file()
                    && let Ok(bytes) = tokio::fs::read(&resolved).await
                    && bytes.len() <= preload_budget
                    && !bytes.contains(&0)
                    && let Ok(text) = std::str::from_utf8(&bytes)
                {
                    let line_count = text.lines().count();
                    if line_count <= 120 {
                        self.tracker.observe_bytes(&resolved, &bytes);
                        preload_budget = preload_budget.saturating_sub(bytes.len());
                        preloaded.push_str(&format!("\n--- {rel} ({line_count} lines) ---\n"));
                        for (idx, line) in text.lines().enumerate() {
                            preloaded.push_str(&format!("{:>4} | {line}\n", idx + 1));
                        }
                    }
                }
            }
            if !preloaded.is_empty() {
                prompt.push_str(
                    "\nPre-loaded file contents (already read in FileTracker; no need to call `read_file` again):\n",
                );
                prompt.push_str(&preloaded);
            }
        }
        if read_only {
            prompt.push_str(
                "\nConstraint: READ-ONLY mode. Do not modify any files; only inspect and report findings.\n",
            );
        }
        if let Some(cmd) = &verify_command {
            prompt.push_str(&format!(
                "\nVerification required: run `{cmd}` via `shell` before concluding.\n"
            ));
        }
        prompt.push_str(
            "\nExecute concisely: `write_file` and `edit_file` auto-format `.rs` files with `rustfmt` and report the exact formatted `total lines` — verify EVERY constraint from the instructions (including any line-count limit; filter `f64::is_finite()` on parsed floats), run the required verification once, fix failures directly, and conclude IMMEDIATELY once it passes (no extra ad-hoc shell smoke tests, no leftover temp files). Return ONLY a concise 3-line structured summary (status, modified files + exact line counts, verification output). Do not call `delegate_task`.",
        );

        let _ = self.store.append_event(
            &child_sid,
            SurfaceOp::Append,
            EventPayload::UserMessage {
                text: prompt,
                hidden: false,
            },
        );

        let prev_depth = self.subagent_depth;
        let prev_ro = self.subagent_read_only;
        self.subagent_depth = prev_depth.saturating_add(1);
        self.subagent_read_only = read_only;

        let base_url = self.config.llama.base_url();
        let client = LlamaClient::new(self.llama.http().clone(), base_url);
        let tools = self.registry.definitions();
        let mut final_summary = String::new();
        let mut steps_used = 0u32;
        let mut failed_reason: Option<String> = None;
        let mut child_anomaly = ResultAnomalyDetector::default();

        for step in 1..=max_steps {
            if cancel.is_cancelled() {
                failed_reason = Some("Interrupted by user".to_owned());
                break;
            }
            steps_used = step;
            let _ = self.ui_tx.send(AgentUpdate::SubagentProgress(Some(format!(
                "Sous-agent [{title}] · étape {step}/{max_steps} · génération..."
            ))));

            let events = self.store.load_events(&child_sid).unwrap_or_default();
            let call_messages = EventStore::derive_messages(
                &events,
                &self.prompt_assembly.system_prompt,
                None,
                Some(self.config.context.prune_old_reasoning_turns),
            );
            let opts = ChatRequestOptions {
                model_name: self.config.llama.display_model_name(),
                reasoning_effort: subagent_effort,
                max_tokens: self.config.llama.max_output_tokens.min(4_096),
                temperature: self.config.llama.temperature,
                top_p: self.config.llama.top_p,
                top_k: self.config.llama.top_k,
                min_p: self.config.llama.min_p,
                seed: None,
                tool_call_mode: self.config.llama.tool_call_mode,
            };
            let props_snapshot = self.last_metrics.props.clone();
            let step_cancel = cancel.child_token();
            let mut rep_guard = RepetitionLoopGuard::new();
            let mut pat_guard = AutoRetryPatterns::default();
            let mut preflight =
                MidStreamPreflight::new(self.workspace.clone(), Arc::clone(&self.tracker));

            let stream_res = {
                let stream_fut = client.stream_chat(
                    &call_messages,
                    &tools,
                    props_snapshot.as_ref(),
                    &opts,
                    step_cancel,
                    |delta| {
                        if let StreamAction::Abort { reason, guard } = rep_guard.observe(delta) {
                            return StreamAction::Abort { reason, guard };
                        }
                        if let StreamAction::Abort { reason, guard } = pat_guard.observe(delta) {
                            return StreamAction::Abort { reason, guard };
                        }
                        preflight.observe(delta)
                    },
                );
                tokio::pin!(stream_fut);
                loop {
                    tokio::select! {
                        res = &mut stream_fut => break res,
                        maybe_cmd = cmd_rx.recv() => {
                            match maybe_cmd {
                                Some(UiCommand::Shutdown) | None => {
                                    self.cancel_active_turn();
                                }
                                Some(cmd) => self.handle_non_blocking_control(cmd),
                            }
                        }
                    }
                }
            };

            let res = match stream_res {
                Ok(r) => r,
                Err(e) if is_malformed_tool_json_error(&e) => {
                    let _ = self.store.append_event(
                        &child_sid,
                        SurfaceOp::Append,
                        EventPayload::UserMessage {
                            text: "<system-reminder>Your previous tool call failed because its JSON arguments were malformed or truncated. Re-issue the tool call with valid JSON.</system-reminder>".to_owned(),
                            hidden: true,
                        },
                    );
                    continue;
                }
                Err(e) => {
                    failed_reason = Some(format!("Subagent LLM error: {e}"));
                    break;
                }
            };
            if res.finish_reason == FinishReason::Cancelled {
                failed_reason = Some("Interrupted by user".to_owned());
                break;
            }
            if res.finish_reason == FinishReason::RepetitionAborted {
                let _ = self.store.append_event(
                    &child_sid,
                    SurfaceOp::Append,
                    EventPayload::UserMessage {
                        text: "<system-reminder>Your previous step hit a repetition/format loop and was aborted. Reply concisely with a direct fix or summary.</system-reminder>".to_owned(),
                        hidden: true,
                    },
                );
                continue;
            }

            let tool_records: Vec<ToolCallRecord> =
                res.tool_calls.iter().map(chat_call_to_record).collect();
            let _ = self.store.append_event(
                &child_sid,
                SurfaceOp::Append,
                EventPayload::AssistantMessage {
                    reasoning: res.reasoning,
                    content: res.content.clone(),
                    tool_calls: tool_records.clone(),
                    finish_reason: res.finish_reason,
                    usage: res.usage,
                },
            );

            if tool_records.is_empty() {
                final_summary = res.content;
                break;
            }

            // Execute child tools sequentially, updating live UI progress & anomaly guard.
            let ctx = self.tool_context();
            let mut child_anomalies = Vec::new();
            for child_tc in &tool_records {
                let _ = self.ui_tx.send(AgentUpdate::SubagentProgress(Some(format!(
                    "Sous-agent [{title}] · étape {step}/{max_steps} · {}",
                    child_tc.name
                ))));
                let Some(tool) = self.registry.get(&child_tc.name).cloned() else {
                    let _ = self.store.append_event(
                        &child_sid,
                        SurfaceOp::Append,
                        EventPayload::ToolResult(ToolResultRecord {
                            tool_call_id: child_tc.id.clone(),
                            tool_name: child_tc.name.clone(),
                            ok: false,
                            content: render_tool_result_content(
                                false,
                                &format!("Unknown tool `{}`", child_tc.name),
                            ),
                            diff_preview: None,
                            spill_path: None,
                            screenshot_path: None,
                            duration_ms: 0,
                        }),
                    );
                    continue;
                };
                let is_ro = tool.is_read_only(&child_tc.arguments);
                let out = if child_tc.name == "delegate_task" {
                    ToolOutput::err("Recursive `delegate_task` is disabled inside a subagent.")
                } else if read_only && !is_ro {
                    ToolOutput::err(format!(
                        "Blocked in read-only subagent: `{}` is mutating.",
                        child_tc.name
                    ))
                } else if res.finish_reason == FinishReason::PreflightAborted
                    && let Some((_, ref reason)) = res.abort_guard
                {
                    ToolOutput::err(reason.clone())
                } else {
                    let (_, o, _) = self.run_single_tool(child_tc, &ctx).await;
                    o
                };
                let rendered = render_tool_result_content(out.ok, &out.content);
                if let Some(nudge) =
                    child_anomaly.record(&child_tc.name, &child_tc.arguments, &rendered)
                {
                    child_anomalies.push(nudge);
                }
                let _ = self.store.append_event(
                    &child_sid,
                    SurfaceOp::Append,
                    EventPayload::ToolResult(ToolResultRecord {
                        tool_call_id: child_tc.id.clone(),
                        tool_name: child_tc.name.clone(),
                        ok: out.ok,
                        content: rendered,
                        diff_preview: out.diff_preview,
                        spill_path: out.spill_path,
                        screenshot_path: out.screenshot_path,
                        duration_ms: 0,
                    }),
                );
            }
            for nudge in child_anomalies {
                let _ = self.store.append_event(
                    &child_sid,
                    SurfaceOp::Append,
                    EventPayload::UserMessage {
                        text: nudge,
                        hidden: true,
                    },
                );
            }
            if let Ok(list) = self.store.list_sessions(&self.workspace) {
                let _ = self.ui_tx.send(AgentUpdate::SessionsList(list));
            }
        }

        let _ = self.ui_tx.send(AgentUpdate::SubagentProgress(None));
        self.subagent_depth = prev_depth;
        self.subagent_read_only = prev_ro;

        if let Ok(list) = self.store.list_sessions(&self.workspace) {
            let _ = self.ui_tx.send(AgentUpdate::SessionsList(list));
        }
        if let Ok(diffs) = self.store.session_diffs(&parent_sid, &self.workspace) {
            let _ = self.ui_tx.send(AgentUpdate::DiffsUpdated(diffs));
        }

        if let Some(err) = failed_reason {
            ToolOutput::err(format!(
                "[Subagent FAILED] {title} (session: {child_sid}, steps: {steps_used}/{max_steps})\nReason: {err}"
            ))
        } else {
            let body = if final_summary.trim().is_empty() {
                "(Subagent reached max_steps without a final text summary; inspect child session for details.)".to_owned()
            } else {
                final_summary
            };
            ToolOutput::ok(format!(
                "[Subagent OK] {title} (session: {child_sid}, steps: {steps_used}/{max_steps})\n\n{body}"
            ))
        }
    }

    async fn run_single_tool(
        &self,
        tc: &ToolCallRecord,
        ctx: &ToolContext,
    ) -> (ToolCallRecord, ToolOutput, u64) {
        let started = std::time::Instant::now();
        let out = match self.registry.get(&tc.name) {
            Some(tool) => match tool.execute(tc.arguments.clone(), ctx).await {
                Ok(o) => o,
                Err(e) => ToolOutput::err(format!("{e}")),
            },
            None => ToolOutput::err(format!("Unknown tool `{}`", tc.name)),
        };
        (tc.clone(), out, started.elapsed().as_millis() as u64)
    }

    async fn request_user_approval(
        &mut self,
        sid: &str,
        tc: &ToolCallRecord,
        cancel: &CancellationToken,
        cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>,
    ) -> ApprovalDecision {
        let req_id = Uuid::new_v4().to_string();
        let path = tc
            .arguments
            .get("path")
            .and_then(Value::as_str)
            .map(PathBuf::from);
        let detail = serde_json::to_string_pretty(&tc.arguments).unwrap_or_default();
        let summary = format!("{}({})", tc.name, summarize_args(&tc.arguments));
        let req = ApprovalRequest {
            id: req_id.clone(),
            tool_name: tc.name.clone(),
            summary,
            detail,
            path,
        };

        let (tx, mut rx) = oneshot::channel();
        self.pending_approvals.lock().insert(req_id.clone(), tx);

        self.append_and_emit(
            sid,
            SurfaceOp::MetadataOnly,
            EventPayload::ApprovalAsked {
                request: req.clone(),
            },
        );
        let _ = self.ui_tx.send(AgentUpdate::ApprovalRequired(req));

        let decision = loop {
            tokio::select! {
                _ = cancel.cancelled() => {
                    self.pending_approvals.lock().remove(&req_id);
                    break ApprovalDecision::Reject;
                }
                res = &mut rx => {
                    break res.unwrap_or(ApprovalDecision::Reject);
                }
                maybe_cmd = cmd_rx.recv() => {
                    match maybe_cmd {
                        Some(UiCommand::ResolveApproval { request_id, decision }) if request_id == req_id => {
                            self.pending_approvals.lock().remove(&req_id);
                            let _ = self.ui_tx.send(AgentUpdate::ApprovalCleared { request_id });
                            break decision;
                        }
                        Some(UiCommand::StopTurn) | Some(UiCommand::Shutdown) | None => {
                            cancel.cancel();
                            self.pending_approvals.lock().remove(&req_id);
                            break ApprovalDecision::Reject;
                        }
                        Some(other) => {
                            self.handle_non_blocking_control(other);
                        }
                    }
                }
            }
        };

        self.append_and_emit(
            sid,
            SurfaceOp::MetadataOnly,
            EventPayload::ApprovalDecided {
                request_id: req_id,
                decision,
            },
        );
        decision
    }

    fn reset_session_runtime_state(&mut self) {
        self.tracker.clear();
        self.microcompacted = false;
        self.session_allowed_tools.clear();
        self.compaction_count = 0;
        self.last_compaction_saved_tokens = 0;
        self.consecutive_compact_failures = 0;
        self.anomaly_detector.reset_on_user_input();
        self.goal_state = None;
    }

    async fn wait_if_paused_with_cmds(
        &mut self,
        cancel: &CancellationToken,
        cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>,
    ) {
        while self.pause_gate.is_paused() && !cancel.is_cancelled() {
            tokio::select! {
                _ = cancel.cancelled() => break,
                maybe_cmd = cmd_rx.recv() => {
                    match maybe_cmd {
                        Some(UiCommand::Shutdown) | None => {
                            self.cancel_active_turn();
                            break;
                        }
                        Some(cmd) => {
                            self.handle_non_blocking_control(cmd);
                        }
                    }
                }
            }
        }
    }

    fn drain_control_commands(&mut self, cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>) {
        while let Ok(cmd) = cmd_rx.try_recv() {
            self.handle_non_blocking_control(cmd);
        }
    }

    fn handle_non_blocking_control(&mut self, cmd: UiCommand) {
        match cmd {
            UiCommand::Steer { text } => {
                self.inbox.lock().steer.push_back(text);
                self.emit_busy_status(true);
            }
            UiCommand::QueueFollowUp { text } => {
                self.inbox.lock().followup.push_back(text);
                self.emit_busy_status(true);
            }
            UiCommand::TogglePause => {
                self.pause_gate.toggle();
                self.emit_busy_status(true);
            }
            UiCommand::StopTurn => {
                self.goal_state = None;
                self.cancel_active_turn();
            }
            UiCommand::SetApprovalMode(m) => {
                self.config.approval_mode = m;
            }
            UiCommand::SetReasoningEffort(e) => {
                self.config.llama.reasoning_effort = e;
            }
            UiCommand::ResolveApproval {
                request_id,
                decision,
            } => {
                if let Some(tx) = self.pending_approvals.lock().remove(&request_id) {
                    let _ = tx.send(decision);
                }
                let _ = self.ui_tx.send(AgentUpdate::ApprovalCleared { request_id });
            }
            _ => {}
        }
    }

    fn append_and_emit(
        &self,
        session_id: &str,
        surface_op: SurfaceOp,
        payload: EventPayload,
    ) -> harness_protocol::SessionEvent {
        match self.store.append_event(session_id, surface_op, payload) {
            Ok(ev) => {
                let _ = self.ui_tx.send(AgentUpdate::EventAppended(ev.clone()));
                ev
            }
            Err(e) => {
                warn!("EventStore append error: {e}");
                harness_protocol::SessionEvent {
                    session_id: session_id.to_owned(),
                    seq: 0,
                    parent_seq: None,
                    timestamp: chrono::Utc::now(),
                    surface_op: SurfaceOp::MetadataOnly,
                    payload: EventPayload::SystemNote {
                        text: format!("Store error: {e}"),
                        is_error: true,
                    },
                }
            }
        }
    }

    fn apply_step_usage(&mut self, usage: &TokenUsage) {
        self.last_metrics.prompt_tokens = usage.prompt_tokens;
        self.last_metrics.cached_tokens = usage.cached_tokens;
        self.last_metrics.completion_tokens = usage.completion_tokens;
        if let Some(ps) = usage.prompt_tok_s {
            self.last_metrics.prompt_tok_s = ps;
        }
        if let Some(gs) = usage.gen_tok_s {
            self.last_metrics.gen_tok_s = gs;
            self.last_metrics.gen_history_tok_s.push(gs);
            if self.last_metrics.gen_history_tok_s.len() > 32 {
                self.last_metrics.gen_history_tok_s.remove(0);
            }
        }
        if usage.prompt_tokens > 0 {
            self.last_metrics.kv_cache_hit_ratio =
                (usage.cached_tokens as f32 / usage.prompt_tokens as f32).clamp(0.0, 1.0);
        }
        let _ = self
            .ui_tx
            .send(AgentUpdate::Metrics(self.last_metrics.clone()));
    }

    fn emit_busy_status(&self, busy: bool) {
        let guard = self.inbox.lock();
        let _ = self.ui_tx.send(AgentUpdate::AgentBusy {
            busy,
            paused: self.pause_gate.paused.load(Ordering::SeqCst),
            queued_steer: guard.steer.len(),
            queued_followup: guard.followup.len(),
        });
    }

    /// Exposes the current EventStore for headless inspection.
    #[must_use]
    pub fn store(&self) -> &Arc<EventStore> {
        &self.store
    }

    /// Exposes current session ID.
    #[must_use]
    pub fn session_id(&self) -> String {
        self.current_session_id()
    }
}

fn is_context_length_error(err: &anyhow::Error) -> bool {
    let s = err.to_string().to_lowercase();
    s.contains("context size")
        || s.contains("exceeds the available context")
        || s.contains("prompt is too long")
        || s.contains("n_ctx")
        || s.contains("maximum context length")
}

fn is_malformed_tool_json_error(err: &anyhow::Error) -> bool {
    let s = err.to_string().to_lowercase();
    s.contains("failed to parse tool call arguments as json")
        || s.contains("json.exception.parse_error")
}

fn chat_call_to_record(tc: &ChatToolCall) -> ToolCallRecord {
    let arguments = serde_json::from_str::<Value>(&tc.arguments)
        .unwrap_or_else(|_| json!({ "_raw": tc.arguments }));
    ToolCallRecord {
        id: tc.id.clone(),
        name: tc.name.clone(),
        arguments,
        raw_arguments: Some(tc.arguments.clone()),
    }
}

fn summarize_args(args: &Value) -> String {
    if let Some(p) = args.get("path").and_then(Value::as_str) {
        return p.to_owned();
    }
    if let Some(c) = args.get("command").and_then(Value::as_str) {
        return c.chars().take(60).collect();
    }
    if let Some(pat) = args.get("pattern").and_then(Value::as_str) {
        return pat.to_owned();
    }
    String::new()
}

/// Convenience helper for headless runs (`rust-harness --headless "..."`).
pub async fn run_headless_prompt(
    workspace: PathBuf,
    mut config: AppConfig,
    prompt: String,
) -> Result<String> {
    // Headless execution has no interactive approval UI; auto-approve workspace operations.
    config.approval_mode = ApprovalMode::Yolo;
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
    let (_cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();

    tokio::spawn(async move {
        while let Some(upd) = ui_rx.recv().await {
            match upd {
                AgentUpdate::Stream(StreamDelta::Reasoning(r)) => eprint!("{r}"),
                AgentUpdate::Stream(StreamDelta::Content(c)) => print!("{c}"),
                AgentUpdate::LlamaLogLine(l) => info!("[llama-server] {l}"),
                _ => {}
            }
        }
    });

    let mut engine = AgentEngine::new(workspace, config, ui_tx)?;
    let turn_res = engine.run_single_turn(&prompt, &mut cmd_rx).await;
    engine.llama.stop().await;
    turn_res?;
    let events = engine.store().load_events(&engine.session_id())?;
    let last_text = events
        .iter()
        .rev()
        .find_map(|e| match &e.payload {
            EventPayload::AssistantMessage { content, .. } if !content.is_empty() => {
                Some(content.clone())
            }
            _ => None,
        })
        .unwrap_or_default();
    Ok(last_text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_mock_llama(responses: Vec<String>) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let mut idx = 0usize;
            while let Ok((mut sock, _)) = listener.accept().await {
                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut content_len = 0usize;
                let mut header_end = None;
                loop {
                    let n = sock.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if header_end.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = Some(pos + 4);
                        let hdrs = String::from_utf8_lossy(&raw[..pos + 4]);
                        for line in hdrs.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse::<usize>().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(hend) = header_end
                        && raw.len() >= hend + content_len
                    {
                        break;
                    }
                }
                let req = String::from_utf8_lossy(&raw);
                let first_line = req.lines().next().unwrap_or("");
                if first_line.starts_with("GET /health") {
                    let resp =
                        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                    let _ = sock.write_all(resp.as_bytes()).await;
                } else if first_line.starts_with("GET /props") {
                    let body = "{\"model_alias\":\"Qwen4-Mock\",\"default_generation_settings\":{\"n_ctx\":32768},\"chat_template\":\"enable_thinking\"}";
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                } else if first_line.starts_with("POST /v1/chat/completions") {
                    let body = responses
                        .get(idx)
                        .cloned()
                        .unwrap_or_else(|| responses.last().cloned().unwrap_or_default());
                    idx += 1;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            }
        });
        port
    }

    #[tokio::test]
    async fn engine_executes_read_tool_and_guards_repetition_loop() {
        let ws = std::env::temp_dir().join(format!("rh_eng_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("hello.txt"), "world\n").unwrap();

        let sse1 = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"hello.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        // Second response simulates a repetition loop that gets aborted & retried
        let spam = "looping_token ".repeat(400);
        let sse2_loop = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":{}}}}}]}}\n\n",
            serde_json::to_string(&spam).unwrap()
        );
        let sse3_clean = "data: {\"choices\":[{\"delta\":{\"content\":\"File contains world.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";

        let port = spawn_mock_llama(vec![sse1.to_owned(), sse2_loop, sse3_clean.to_owned()]).await;

        let mut cfg = AppConfig::default();
        cfg.llama.port = port;
        cfg.llama.auto_start = false;
        cfg.approval_mode = ApprovalMode::Yolo;

        let (ui_tx, _ui_rx) = mpsc::unbounded_channel();
        let (_cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), cfg, ui_tx).unwrap();
        let called = engine
            .run_single_turn("Read hello.txt", &mut cmd_rx)
            .await
            .unwrap();
        assert!(called);

        let events = engine.store().load_events(&engine.session_id()).unwrap();
        assert!(events.iter().any(|e| matches!(
            &e.payload,
            EventPayload::GuardTriggered { guard, .. } if guard == "repetition_loop"
        )));
        assert!(events.iter().any(|e| matches!(
            &e.payload,
            EventPayload::AssistantMessage { content, .. } if content.contains("world")
        )));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn engine_refuses_truncated_length_tool_calls() {
        let ws = std::env::temp_dir().join(format!("rh_len_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();

        let sse_trunc = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_len\",\"function\":{\"name\":\"write_file\",\"arguments\":\"{\\\"path\\\":\\\"x.txt\\\",\\\"content\\\":\\\"partial\"}}]},\"finish_reason\":\"length\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let sse_ok = "data: {\"choices\":[{\"delta\":{\"content\":\"Understood, stopped safely.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";

        let port = spawn_mock_llama(vec![sse_trunc.to_owned(), sse_ok.to_owned()]).await;
        let mut cfg = AppConfig::default();
        cfg.llama.port = port;
        cfg.llama.auto_start = false;
        cfg.approval_mode = ApprovalMode::Yolo;

        let (ui_tx, _ui_rx) = mpsc::unbounded_channel();
        let (_cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), cfg, ui_tx).unwrap();
        engine
            .run_single_turn("Write x.txt", &mut cmd_rx)
            .await
            .unwrap();

        // Must NOT have created x.txt from truncated arguments!
        assert!(!ws.join("x.txt").exists());
        let events = engine.store().load_events(&engine.session_id()).unwrap();
        assert!(events.iter().any(|e| matches!(
            &e.payload,
            EventPayload::ToolResult(tr) if !tr.ok && tr.content.contains("truncated")
        )));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn engine_auto_compacts_when_threshold_exceeded() {
        let ws = std::env::temp_dir().join(format!("rh_ac_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();

        let sse_summary = "data: {\"choices\":[{\"delta\":{\"content\":\"<summary>Goal: keep coding</summary>\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let sse_reply = "data: {\"choices\":[{\"delta\":{\"content\":\"Continuing with compact context.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let port = spawn_mock_llama(vec![sse_summary.to_owned(), sse_reply.to_owned()]).await;

        let mut cfg = AppConfig::default();
        cfg.llama.port = port;
        cfg.llama.auto_start = false;
        cfg.llama.ctx_size = 4_096;
        cfg.context.auto_compact_enabled = true;
        cfg.context.microcompact_threshold_pct = 40;
        cfg.context.auto_compact_threshold_pct = 50;
        cfg.context.keep_recent_tokens = 200;
        cfg.approval_mode = ApprovalMode::Yolo;

        let (ui_tx, _ui_rx) = mpsc::unbounded_channel();
        let (_cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), cfg, ui_tx).unwrap();
        let sid = engine.session_id();

        // Seed history past 50% of 4096 tokens
        for idx in 0..4 {
            engine
                .store()
                .append_event(
                    &sid,
                    SurfaceOp::Append,
                    EventPayload::UserMessage {
                        text: format!("step {idx}: {}", "code ".repeat(400)),
                        hidden: false,
                    },
                )
                .unwrap();
        }

        engine
            .run_single_turn("Next step please", &mut cmd_rx)
            .await
            .unwrap();

        let events = engine.store().load_events(&sid).unwrap();
        assert!(events.iter().any(|e| matches!(
            &e.payload,
            EventPayload::CompactionSummary { summary, .. } if summary.contains("keep coding")
        )));
        assert!(events.iter().any(|e| matches!(
            &e.payload,
            EventPayload::AssistantMessage { content, .. } if content.contains("compact context")
        )));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn hot_session_skips_mid_turn_microcompact_to_preserve_kv_cache() {
        let ws = std::env::temp_dir().join(format!("rh_kv_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();

        let sse_reply = "data: {\"choices\":[{\"delta\":{\"content\":\"Preserved hot KV cache.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let port = spawn_mock_llama(vec![sse_reply.to_owned()]).await;

        let mut cfg = AppConfig::default();
        cfg.llama.port = port;
        cfg.llama.auto_start = false;
        cfg.llama.ctx_size = 4_096;
        cfg.context.auto_compact_enabled = true;
        cfg.context.microcompact_threshold_pct = 75;
        cfg.context.auto_compact_threshold_pct = 90;
        cfg.context.idle_microcompact_mins = 45;
        cfg.approval_mode = ApprovalMode::Yolo;

        let (ui_tx, _ui_rx) = mpsc::unbounded_channel();
        let (_cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), cfg, ui_tx).unwrap();
        let sid = engine.session_id();

        // Seed history around ~78% of 4096 tokens (above 75% microcompact, below 90% auto-compact)
        for idx in 0..6 {
            engine
                .store()
                .append_event(
                    &sid,
                    SurfaceOp::Append,
                    EventPayload::UserMessage {
                        text: format!("turn {idx}: {}", "word ".repeat(350)),
                        hidden: false,
                    },
                )
                .unwrap();
        }

        engine
            .run_single_turn("Hot follow-up", &mut cmd_rx)
            .await
            .unwrap();

        let events = engine.store().load_events(&sid).unwrap();
        assert!(
            !events
                .iter()
                .any(|e| matches!(&e.payload, EventPayload::CompactionPrune { .. })),
            "hot session must not mutate prefix via mid-turn microcompact"
        );
        assert!(events.iter().any(|e| matches!(
            &e.payload,
            EventPayload::AssistantMessage { content, .. } if content.contains("Preserved hot KV cache")
        )));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn engine_recovers_from_context_length_http_error() {
        let ws = std::env::temp_dir().join(format!("rh_ovf_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let mut post_count = 0usize;
            while let Ok((mut sock, _)) = listener.accept().await {
                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut content_len = 0usize;
                let mut header_end = None;
                loop {
                    let n = sock.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if header_end.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = Some(pos + 4);
                        let hdrs = String::from_utf8_lossy(&raw[..pos + 4]);
                        for line in hdrs.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse::<usize>().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(hend) = header_end
                        && raw.len() >= hend + content_len
                    {
                        break;
                    }
                }
                let req = String::from_utf8_lossy(&raw);
                let first_line = req.lines().next().unwrap_or("");
                if first_line.starts_with("GET /health") {
                    let _ = sock
                        .write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                        )
                        .await;
                } else if first_line.starts_with("GET /props") {
                    let body = "{\"model_alias\":\"Qwen4-Mock\",\"default_generation_settings\":{\"n_ctx\":32768},\"chat_template\":\"enable_thinking\"}";
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                } else if first_line.starts_with("POST /v1/chat/completions") {
                    post_count += 1;
                    if post_count <= 2 {
                        // Fail both the initial call AND the LLM summarizer call to verify deterministic fallback!
                        let body = "{\"error\":{\"message\":\"request exceeds the available context size\"}}";
                        let resp = format!(
                            "HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else {
                        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"Recovered after deterministic compaction.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    }
                }
            }
        });

        let mut cfg = AppConfig::default();
        cfg.llama.port = port;
        cfg.llama.auto_start = false;
        cfg.context.auto_compact_enabled = false; // Force HTTP overflow path directly
        cfg.approval_mode = ApprovalMode::Yolo;

        let (ui_tx, _ui_rx) = mpsc::unbounded_channel();
        let (_cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), cfg, ui_tx).unwrap();
        let sid = engine.session_id();
        engine
            .store()
            .append_event(
                &sid,
                SurfaceOp::Append,
                EventPayload::UserMessage {
                    text: "earlier turn".to_owned(),
                    hidden: false,
                },
            )
            .unwrap();

        engine
            .run_single_turn("Overflow turn", &mut cmd_rx)
            .await
            .unwrap();

        let events = engine.store().load_events(&sid).unwrap();
        assert!(events.iter().any(|e| matches!(
            &e.payload,
            EventPayload::GuardTriggered { guard, .. } if guard == "context_overflow_recovery"
        )));
        assert!(events.iter().any(|e| matches!(
            &e.payload,
            EventPayload::CompactionSummary { summary, .. } if summary.contains("Deterministic Fallback")
        )));
        assert!(events.iter().any(|e| matches!(
            &e.payload,
            EventPayload::AssistantMessage { content, .. } if content.contains("Recovered")
        )));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn detects_malformed_tool_json_http_500() {
        let err = anyhow::anyhow!(
            "HTTP 500 Internal Server Error from llama-server: {{\"error\":{{\"code\":500,\"message\":\"Failed to parse tool call arguments as JSON: [json.exception.parse_error.101] parse error\"}}}}"
        );
        assert!(is_malformed_tool_json_error(&err));
        assert!(!is_malformed_tool_json_error(&anyhow::anyhow!(
            "connection refused"
        )));
    }
}
