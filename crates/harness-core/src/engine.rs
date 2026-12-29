use crate::compaction::{
    compute_context_breakdown, count_active_tool_results, estimate_projected_context_tokens,
    run_deterministic_emergency_compaction, run_kv_safe_compaction, should_full_compact,
};
use crate::guards::{
    AutoRetryPatterns, MidStreamPreflight, OverthinkGuard, RepetitionLoopGuard,
    ResultAnomalyDetector,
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
    AgentUpdate, AppConfig, ApprovalDecision, ApprovalMode, ApprovalRequest, BackgroundJobInfo,
    CriterionItem, EventPayload, FinishReason, LlamaMetrics, LlamaServerState,
    ProjectConfigOverride, StreamDelta, SurfaceOp, TodoItem, TokenUsage, ToolCallRecord,
    ToolResultRecord, UiCommand,
};
use harness_tools::{
    BackgroundJobManager, CheckpointSink, FileTracker, MetadataSink, SpillPolicy, ToolContext,
    ToolOutput, ToolRegistry, default_tool_registry,
};
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::time::Duration;
use tokio::sync::{Semaphore, mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, warn};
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
}

impl PauseGate {
    fn new() -> Self {
        Self {
            paused: AtomicBool::new(false),
        }
    }

    fn toggle(&self) -> bool {
        let now = !self.paused.load(Ordering::SeqCst);
        self.paused.store(now, Ordering::SeqCst);
        now
    }

    fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }

    fn set_paused(&self, p: bool) {
        self.paused.store(p, Ordering::SeqCst);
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

/// Core agent engine owning the workspace, EventStore, `robigusd`, tools, and loop.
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
    /// Commands that interrupted the active turn because they need the idle engine (session
    /// switch, rewind, new prompt…), replayed in order as soon as the turn has unwound.
    pending_after_turn: VecDeque<UiCommand>,
    /// Set when `Shutdown` was received (or the UI dropped its command channel) while a turn was
    /// active, so the clean shutdown happens right after that turn unwinds.
    shutdown_requested: bool,
    /// Last content written to (or read from) the global config file: the reference for every
    /// value a project override replaces, so those values never leak into the global file.
    global_config: AppConfig,
    /// Trusted `.rust-harness/config.toml` of the current workspace, if any.
    project_override: Option<ProjectConfigOverride>,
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
        let panic_ui_tx = ui_tx.clone();

        // Bridge channel that calls `ctx.request_repaint()` when an update arrives for the UI.
        // The 2 s telemetry tick re-sends metrics and background jobs even when nothing changed;
        // each forwarded update repaints the UI, and with the default software renderer (WARP)
        // a repaint costs seconds of CPU across the thread pool. Identical repeats are dropped.
        tokio::spawn(async move {
            let mut last_metrics: Option<LlamaMetrics> = None;
            let mut last_jobs: Option<Vec<BackgroundJobInfo>> = None;
            while let Some(upd) = raw_ui_rx.recv().await {
                match &upd {
                    AgentUpdate::Metrics(m) => {
                        if last_metrics.as_ref() == Some(m) {
                            continue;
                        }
                        last_metrics = Some(m.clone());
                    }
                    AgentUpdate::BackgroundJobs(jobs) => {
                        if last_jobs.as_ref() == Some(jobs) {
                            continue;
                        }
                        last_jobs = Some(jobs.clone());
                    }
                    _ => {}
                }
                let _ = ui_tx.send(upd);
                if let Some(wake) = &on_update_wake {
                    wake();
                }
            }
        });

        let mut engine = Self::new(workspace, config, raw_ui_tx)?;
        let engine_task = tokio::spawn(async move {
            engine.run(cmd_rx).await;
        });
        // A panic inside the engine must not leave the UI waiting on a dead task forever: the
        // supervisor surfaces it and clears the busy state. The handle given to the UI resolves
        // when the engine is done, panic or not.
        let join_handle = {
            tokio::spawn(async move {
                if let Err(err) = engine_task.await
                    && err.is_panic()
                {
                    let payload = err.into_panic();
                    let detail = payload
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| payload.downcast_ref::<&str>().copied());
                    error!(
                        "Agent engine panicked: {}",
                        detail.unwrap_or("unknown panic")
                    );
                    let _ = panic_ui_tx.send(AgentUpdate::AgentBusy {
                        busy: false,
                        paused: false,
                        queued_steer: 0,
                        queued_followup: 0,
                    });
                    let _ = panic_ui_tx.send(AgentUpdate::Toast {
                        message: format!(
                            "Le moteur de l'agent s'est arrêté sur une erreur interne ({}) — redémarrez l'application.",
                            detail.unwrap_or("panique")
                        ),
                        is_error: true,
                    });
                }
            })
        };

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

        if let Err(e) = store.recover_dangling_tool_calls(&active_session.id) {
            tracing::warn!("Failed to recover dangling tool calls at startup: {e}");
        }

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
        // The caller hands us the effective config (global values + the workspace's trusted
        // override, if any); the global file alone holds the values that override replaces.
        let project_override = config.trusted_project_override(&workspace).ok().flatten();
        let global_config = AppConfig::load_global().unwrap_or_else(|_| config.clone());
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
            pending_after_turn: VecDeque::new(),
            shutdown_requested: false,
            global_config,
            project_override,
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

    /// Main event loop handling UI commands, `robigusd` health, and active turns.
    ///
    /// Opening the app never loads the model: that takes most of the VRAM, so it waits for an
    /// explicit start or for the first message.
    pub async fn run(&mut self, mut cmd_rx: mpsc::UnboundedReceiver<UiCommand>) {
        self.emit_full_session_state();
        self.check_project_trust();

        let mut tick = tokio::time::interval(Duration::from_secs(2));
        loop {
            // `Shutdown` and the commands that interrupted a turn are only honoured here, once
            // no turn is running.
            if self.shutdown_requested {
                self.cancel_active_turn();
                self.llama.stop().await;
                break;
            }
            if let Some(cmd) = self.pending_after_turn.pop_front() {
                self.handle_command(cmd, &mut cmd_rx).await;
                continue;
            }

            tokio::select! {
                _ = tick.tick() => {
                    self.refresh_telemetry().await;
                }
                maybe_cmd = cmd_rx.recv() => {
                    // A closed channel means the UI is gone: stop robigusd cleanly instead
                    // of relying on the Job Object to reap it at process exit.
                    let Some(cmd) = maybe_cmd else {
                        self.shutdown_requested = true;
                        continue;
                    };
                    if matches!(cmd, UiCommand::Shutdown) {
                        self.shutdown_requested = true;
                        continue;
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
                        message: format!("robigusd: {e}"),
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
        let is_robigusd = self.config.llama.is_robigusd();
        let current_state = self.llama.state();
        // Probe even when the state says Healthy: a dead server must be reflected instead of
        // freezing stale metrics behind the old short-circuit.
        if self.llama.probe_health(&base_url).await {
            if !matches!(current_state, LlamaServerState::Healthy { .. }) {
                let managed = false;
                let props = harness_llama::props::fetch_backend_props(
                    self.llama.http(),
                    &base_url,
                    Some(&self.config.llama.display_model_name()),
                    is_robigusd,
                )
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
            poll_runtime_metrics(
                self.llama.http(),
                &base_url,
                is_robigusd,
                &mut self.last_metrics,
            )
            .await;
        } else if matches!(current_state, LlamaServerState::Healthy { .. }) {
            let label = if is_robigusd {
                "robigusd"
            } else {
                "llama-server"
            };
            self.last_metrics.server_state =
                LlamaServerState::Error(format!("{label} injoignable (health check KO)"));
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
                self.prompt_assembly.memory_tokens,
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
                let (todos, criteria) = extract_latest_session_metadata(&events);
                let checkpoints = self.store.list_checkpoints(&sid).unwrap_or_default();
                let _ = self.ui_tx.send(AgentUpdate::SessionLoaded {
                    session: current,
                    events,
                    checkpoints,
                });
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::TodosUpdated { todos, criteria });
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
        // A stopped turn also forgets what was waiting to be said to it: steering and queued
        // follow-ups belong to the interrupted conversation, not to whatever comes next.
        {
            let mut inbox = self.inbox.lock();
            inbox.steer.clear();
            inbox.followup.clear();
        }
        let mut pending = self.pending_approvals.lock();
        for (_, tx) in pending.drain() {
            let _ = tx.send(ApprovalDecision::Reject);
        }
    }

    /// Rewinds the history to just before the last real user message. Returns the
    /// message's text for a re-run (edit) or None for a pure delete. ZCode-style
    /// guards: nothing to edit, or the message is not the last real user turn.
    fn edit_last_user_prompt(&mut self, new_text: Option<&str>) -> Result<Option<String>> {
        let sid = self.current_session_id();
        let events = self.store.load_events(&sid)?;
        let last_user = events
            .iter()
            .rev()
            .find(|e| matches!(&e.payload, EventPayload::UserMessage { hidden: false, .. }))
            .ok_or_else(|| anyhow::anyhow!("aucun message utilisateur à éditer"))?;
        let parent = last_user.parent_seq.unwrap_or(0);

        // Everything recorded after the target message belongs to its turn: the
        // rewind discards it (branch model), matching the edit-and-retry flow.
        self.store.rewind_to(&sid, parent)?;
        if let Some(t) = new_text {
            self.section_tracker
                .record_initial(&self.prompt_assembly.sections);
            return Ok(Some(t.to_owned()));
        }
        self.emit_full_session_state();
        Ok(None)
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
            UiCommand::EditLastPrompt { text } => {
                self.cancel_active_turn();
                self.anomaly_detector.reset_on_user_input();
                match self.edit_last_user_prompt(text.as_deref()) {
                    Ok(Some(new_text)) => {
                        self.run_prompt_with_followups(new_text, cmd_rx).await;
                    }
                    Ok(None) => {}
                    Err(e) => {
                        let _ = self.ui_tx.send(AgentUpdate::Toast {
                            message: format!("Édition impossible : {e}"),
                            is_error: true,
                        });
                        self.emit_full_session_state();
                    }
                }
            }
            UiCommand::ForceSteer => {
                let steer = self.inbox.lock().steer.pop_front();
                if let Some(text) = steer {
                    self.cancel_active_turn();
                    self.anomaly_detector.reset_on_user_input();
                    self.run_prompt_with_followups(text, cmd_rx).await;
                }
            }
            UiCommand::ClearSteers => {
                {
                    let mut inbox = self.inbox.lock();
                    inbox.steer.clear();
                    inbox.followup.clear();
                }
                self.emit_busy_status(false);
            }
            UiCommand::QueueFollowUp { text } => {
                self.inbox.lock().followup.push_back(text);
                self.emit_busy_status(false);
            }
            UiCommand::InterruptAndSend { text } => {
                self.cancel_active_turn();
                self.anomaly_detector.reset_on_user_input();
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
            UiCommand::MicrocompactNow => self.microcompact_now(),
            UiCommand::SetAutoCompactEnabled(enabled) => {
                self.set_auto_compact_enabled(enabled);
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
                        // The conversation rolled back before the reminders that were already
                        // merged into user messages: re-baseline the section checksums so an
                        // AGENTS.md / MEMORY.md change gets re-reported on the next turn.
                        self.prompt_assembly = assemble_system_prompt(
                            &self.workspace,
                            &self.config.llama.display_model_name(),
                            self.config.always_on_max_chars,
                        );
                        self.section_tracker = SectionTracker::default();
                        self.section_tracker
                            .record_initial(&self.prompt_assembly.sections);
                        self.microcompacted = false;
                        self.anomaly_detector.reset_on_user_input();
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
                    Ok(deleted) => {
                        self.tracker.clear();
                        self.emit_full_session_state();
                        let _ = self.ui_tx.send(AgentUpdate::Toast {
                            message: if deleted {
                                format!(
                                    "Fichier supprimé (créé pendant la session) : {}",
                                    path.display()
                                )
                            } else {
                                format!("Fichier restauré : {}", path.display())
                            },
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
                self.recover_dangling(&session_id);
                self.reset_session_runtime_state();
                self.emit_full_session_state();
            }
            UiCommand::ForkSession { from_seq, title } => {
                let sid = self.current_session_id();
                match self.store.fork_session(&sid, from_seq, title.as_deref()) {
                    Ok(forked) => {
                        let forked_id = forked.id;
                        *self.session_id.lock() = forked_id.clone();
                        // A fork can land on a leaf cut mid tool batch (crash): the branch must
                        // open with a valid call/result pairing.
                        self.recover_dangling(&forked_id);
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
                            let next_id = s.id;
                            *self.session_id.lock() = next_id.clone();
                            self.recover_dangling(&next_id);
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
                self.persist_config();
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::ConfigSynced(self.config.clone()));
            }
            UiCommand::SetApprovalMode(mode) => {
                self.config.approval_mode = mode;
                self.persist_config();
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
                    message: "Redémarrage robigusd...".to_owned(),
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
                self.apply_config(*new_cfg);
            }
            UiCommand::TrustProject {
                workspace,
                fingerprint,
            } => {
                self.trust_project(workspace, fingerprint);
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
                self.kill_background_job(&job_id);
            }
            UiCommand::SaveMemory { content } => {
                self.save_memory(content);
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
                            self.rebind_workspace_config(&new_ws);
                            self.persist_config();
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
                            let opened_id = sess.id;
                            *self.session_id.lock() = opened_id.clone();
                            self.recover_dangling(&opened_id);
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
            // `Shutdown` never reaches this dispatcher: `run()` intercepts it before, in or out
            // of a turn (`request_shutdown`), so there is nothing to do here.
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
        // Park the token where StopTurn/Esc can reach it: a wedged llama-server must not turn
        // a manual compaction into an unstoppable engine (the whole command loop waits here).
        self.active_cancel = Some(cancel.clone());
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
        self.active_cancel = None;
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

            // A command interrupted the turn (or the app is shutting down): it decides what
            // happens next, so neither a queued follow-up nor a `/goal` round may take over.
            if self.shutdown_requested || !self.pending_after_turn.is_empty() {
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

        // Event counts and `updated_at` changed during the turn: the sidebar list would
        // otherwise keep showing the values from the last create/switch.
        self.emit_sessions_list();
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

        // Ensure robigusd is reachable, loading the model if it is not.
        let base_url = self.config.llama.base_url();
        if !self.llama.probe_health(&base_url).await {
            if !self.config.llama.auto_start {
                anyhow::bail!(
                    "modèle non chargé ({base_url} injoignable) et chargement automatique désactivé \
                     (--no-autostart / auto_start = false)"
                );
            }
            self.load_model_for_turn(&cancel, cmd_rx).await?;
        }

        let client = LlamaClient::new(self.llama.http().clone(), base_url);
        let tools = self.registry.definitions();
        let mut any_tool_called = false;
        let mut length_continuations = 0u32;
        let mut preflight_aborts = 0u32;
        let mut truncated_tool_calls = 0u32;
        let mut step_count = 0u32;
        const MAX_STEPS_PER_TURN: u32 = 64;
        // Automatic mid-turn recoveries after un-recoverable guard failures (see
        // `RECOVERY_PROMPT`): a fresh generation reads the error + the chunked-write
        // instruction instead of the turn dying and waiting for the user to re-prompt.
        let mut turn_recoveries = 0u32;
        const MAX_TURN_RECOVERIES: u32 = 2;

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

            if self.anomaly_detector.is_stuck() {
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: "Tour interrompu : le modèle répète le même appel d'outil (garde-fou anti-boucle)."
                        .to_owned(),
                    is_error: true,
                });
                self.anomaly_detector.reset_on_user_input();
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
            // Tool-call arguments and reasoning ride along in the prompt but carry no `content`,
            // so they must be counted too or the clamp silently overshoots.
            let est_prompt_tokens: usize = messages
                .iter()
                .map(|m| {
                    estimate_tokens(m.content.as_deref().unwrap_or(""))
                        + m.reasoning_content.as_deref().map_or(0, estimate_tokens)
                        + m.tool_calls.as_deref().map_or(0, |calls| {
                            calls
                                .iter()
                                .map(|c| {
                                    estimate_tokens(&c.function.name)
                                        + estimate_tokens(&c.function.arguments)
                                })
                                .sum::<usize>()
                        })
                })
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
            // Switched on when the backend keeps rejecting native tool-call JSON: the rest of
            // the turn runs on the `<tool_call>` XML text protocol, parsed client-side.
            let mut force_text_fallback = false;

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
                    tool_call_mode: if force_text_fallback {
                        harness_protocol::ToolCallMode::TextFallback
                    } else {
                        self.config.llama.tool_call_mode
                    },
                };

                let mut rep_guard = RepetitionLoopGuard::new();
                let mut overthink_guard = OverthinkGuard::new();
                let mut pat_guard = AutoRetryPatterns::default();
                let mut preflight =
                    MidStreamPreflight::new(self.workspace.clone(), Arc::clone(&self.tracker));
                let ui_tx_stream = self.ui_tx.clone();
                let step_cancel = cancel.child_token();
                let props_snapshot = self.last_metrics.props.clone();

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
                        if let StreamAction::Abort { reason, guard } =
                            overthink_guard.observe(delta)
                        {
                            return StreamAction::Abort { reason, guard };
                        }
                        if let StreamAction::Abort { reason, guard } = pat_guard.observe(delta) {
                            return StreamAction::Abort { reason, guard };
                        }
                        if let StreamAction::Abort { reason, guard } = preflight.observe(delta) {
                            return StreamAction::Abort { reason, guard };
                        }
                        let _ = ui_tx_stream.send(AgentUpdate::Stream(delta.clone()));
                        StreamAction::Continue
                    },
                );
                let stream_res = self.stream_with_commands(stream_fut, cmd_rx).await;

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
                                // Overflow recovery just proved compaction works again: re-arm
                                // the auto-compact breaker instead of leaving it tripped for
                                // the rest of the session.
                                self.consecutive_compact_failures = 0;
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
                                    self.consecutive_compact_failures = 0;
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
                        if guard_retries >= 2 && !force_text_fallback {
                            // Native tool-call parsing keeps failing: fall back to the XML text
                            // protocol for the rest of the turn instead of burning the last
                            // retries on the same broken path.
                            force_text_fallback = true;
                            self.append_and_emit(
                                &sid,
                                SurfaceOp::MetadataOnly,
                                EventPayload::GuardTriggered {
                                    guard: "tooltext_fallback".to_owned(),
                                    detail: "Le protocole natif d'appels d'outil échoue répétitivement; bascule du tour sur le protocole texte <HARNESS_CALL> (parsé côté client)."
                                        .to_owned(),
                                },
                            );
                        }
                        self.append_and_emit(
                            &sid,
                            SurfaceOp::MetadataOnly,
                            EventPayload::GuardTriggered {
                                guard: "malformed_tool_json_retry".to_owned(),
                                detail: format!(
                                    "JSON d'outil invalide rejeté par le backend; nouvel essai ({guard_retries}/3)"
                                ),
                            },
                        );
                        extra_nudge = Some(if force_text_fallback {
                            // In text mode the model must abandon its `<tool_call>` habit: the
                            // server extracts those from the raw output and 500s on a truncated
                            // block before our client protocol can help.
                            "<system-reminder>Your previous tool call failed. Reply with ONE tool invocation in EXACTLY this format and nothing else:\n<HARNESS_CALL>{\"name\":\"TOOL\",\"arguments\":{...}}</HARNESS_CALL>\nNever write <tool_call>. Keep the JSON complete and small (one focused call); if it carries file content, write only the first ~150 lines with `write_file`, then extend the file with `edit_file` chunks (~100 lines each).</system-reminder>"
                                .to_owned()
                        } else {
                            "<system-reminder>Your previous tool call failed: its JSON arguments were malformed or cut by the output token limit. Re-issue a SMALLER call — for file writes, `write_file` only the first ~150 lines, then extend the file with `edit_file` calls (~100 lines each). Never re-emit a large file in one tool call.</system-reminder>"
                                .to_owned()
                        });
                        continue;
                    }
                    Err(e) if is_malformed_tool_json_error(&e) => {
                        // Identical-shaped retries failed 3/3: the model keeps re-emitting
                        // the same oversized call because its reasoning already contains the
                        // full content. Same-turn nudges cannot fix that - restart the work
                        // from a fresh generation that reads the failure + the chunked plan.
                        if turn_recoveries >= MAX_TURN_RECOVERIES {
                            return Err(e);
                        }
                        turn_recoveries += 1;
                        self.append_and_emit(
                            &sid,
                            SurfaceOp::MetadataOnly,
                            EventPayload::SystemNote {
                                text: format!(
                                    "JSON d'outil toujours rejeté après 3 essais — reprise automatique {turn_recoveries}/{MAX_TURN_RECOVERIES} : nouvelle tentative avec plan d'écriture par fragments."
                                ),
                                is_error: true,
                            },
                        );
                        self.append_and_emit(
                            &sid,
                            SurfaceOp::Append,
                            EventPayload::UserMessage {
                                text: RECOVERY_PROMPT.to_owned(),
                                hidden: false,
                            },
                        );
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
                        let is_overthink = res
                            .abort_guard
                            .as_ref()
                            .is_some_and(|(g, _)| g == "overthink_spiral");
                        extra_nudge = Some(if is_overthink {
                            "<system-reminder>Your previous reasoning entered an overthinking/backtracking spiral and was aborted. Commit to your best plan and emit your tool call or final answer directly without second-guessing.</system-reminder>".to_owned()
                        } else {
                            "<system-reminder>Your previous generation entered a repetition or formatting loop and was aborted. Respond concisely without repeating.</system-reminder>".to_owned()
                        });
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
                // Keep what was already generated: the user has read it, and it is what the
                // server's KV cache holds. Half-streamed tool calls are dropped.
                if !res.content.trim().is_empty() {
                    self.append_and_emit(
                        &sid,
                        SurfaceOp::Append,
                        EventPayload::AssistantMessage {
                            reasoning: res.reasoning,
                            content: res.content,
                            tool_calls: Vec::new(),
                            finish_reason: FinishReason::Cancelled,
                            usage: res.usage,
                        },
                    );
                }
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
                                "Tool call arguments were truncated by the output token limit (the JSON string ended mid-content). Do NOT re-emit the whole content in one call: split the work — first `write_file` with only the first ~150 lines, then append the remaining sections with `edit_file` calls of ~100 lines each until done.",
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
                    if turn_recoveries >= MAX_TURN_RECOVERIES {
                        anyhow::bail!(
                            "Arrêt après 4 appels d'outil tronqués (`finish_reason == length`)."
                        );
                    }
                    turn_recoveries += 1;
                    truncated_tool_calls = 0;
                    self.append_and_emit(
                        &sid,
                        SurfaceOp::MetadataOnly,
                        EventPayload::SystemNote {
                            text: format!(
                                "Contenu trop volumineux pour un seul appel d'outil — reprise automatique {turn_recoveries}/{MAX_TURN_RECOVERIES} avec plan d'écriture par fragments."
                            ),
                            is_error: true,
                        },
                    );
                    self.append_and_emit(
                        &sid,
                        SurfaceOp::Append,
                        EventPayload::UserMessage {
                            text: RECOVERY_PROMPT.to_owned(),
                            hidden: false,
                        },
                    );
                    let updated_events = self.store.load_events(&sid)?;
                    messages = EventStore::derive_messages(
                        &updated_events,
                        &self.prompt_assembly.system_prompt,
                        self.microcompacted
                            .then_some(self.config.context.keep_recent_tool_results),
                        self.microcompacted
                            .then_some(self.config.context.prune_old_reasoning_turns),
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

            // Scheduling flag only: `delegate_task` always runs as a sequential barrier (its
            // `read_only` argument only tightens the child's policy, it does not make the
            // delegation itself a read-only phase-1 call — routing it to the parallel batch
            // would execute the registry stub instead of the orchestrator).
            let read_only = tool.is_read_only(&tc.arguments);

            match self
                .gate_tool_call(sid, tc, tool.as_ref(), cancel, cmd_rx)
                .await
            {
                Ok(()) => prepared.push(PreparedCall::Ready {
                    tc: tc.clone(),
                    read_only,
                }),
                Err(message) => prepared.push(PreparedCall::ImmediateError {
                    tc: tc.clone(),
                    message,
                }),
            }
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

    /// Policy gate every tool call goes through, orchestrator and subagents alike: mutating
    /// calls are refused in a read-only subagent and in Plan mode, `PreToolUse` hooks run next,
    /// and whatever still needs approval asks the user (fail-closed). `Err` carries the message
    /// reported to the model in place of the tool result.
    async fn gate_tool_call(
        &mut self,
        sid: &str,
        tc: &ToolCallRecord,
        tool: &dyn harness_tools::Tool,
        cancel: &CancellationToken,
        cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>,
    ) -> Result<(), String> {
        let read_only = tool.is_read_only(&tc.arguments);
        if self.subagent_read_only && !read_only {
            return Err(format!(
                "Blocked in read-only subagent session: `{}` is mutating.",
                tc.name
            ));
        }
        if !read_only && matches!(self.config.approval_mode, ApprovalMode::Plan) {
            return Err(format!(
                "Blocked in Plan mode: `{}` is mutating. Switch to Safe/Auto-Edits/YOLO to apply changes.",
                tc.name
            ));
        }
        for hook in &self.hooks {
            if let HookDecision::Deny(msg) = hook.pre_tool_use(&tc.name, &tc.arguments) {
                return Err(format!("Hook denied `{}`: {msg}", tc.name));
            }
        }
        let needs_approval = !read_only
            && !self.session_allowed_tools.contains(&tc.name)
            && tool.requires_approval(&tc.arguments, self.config.approval_mode);
        if !needs_approval {
            return Ok(());
        }
        if self.subagent_depth > 0 {
            let _ = self.ui_tx.send(AgentUpdate::SubagentProgress(Some(format!(
                "Sous-agent · approbation requise pour `{}`",
                tc.name
            ))));
        }
        match self.request_user_approval(sid, tc, cancel, cmd_rx).await {
            ApprovalDecision::AllowOnce => Ok(()),
            ApprovalDecision::AllowSession => {
                self.session_allowed_tools.insert(tc.name.clone());
                Ok(())
            }
            ApprovalDecision::Reject => Err(format!(
                "User rejected `{}` execution. Do not attempt the same change through another \
                 tool (shell included): ask the user how to proceed, or continue without it.",
                tc.name
            )),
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
            .map(decode_basic_xml_entities)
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
        let read_only = match tc.arguments.get("read_only") {
            Some(Value::Bool(b)) => *b,
            Some(Value::String(s)) => {
                matches!(s.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes")
            }
            _ => false,
        };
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
            "\nExecute concisely: `write_file` and `edit_file` auto-format `.rs` files with `rustfmt` and report the exact formatted `total lines` — verify EVERY constraint from the instructions (including any line-count limit; filter `f64::is_finite()` on parsed floats), run the required verification once, fix failures directly, and conclude IMMEDIATELY once it passes (no extra ad-hoc shell smoke tests, no leftover temp files). For a local web app ALWAYS use web_app (open its loopback URL, inspect, click, screenshot and verify) instead of desktop tools. For native GUI work use computer_use semantic_windows, semantic_find with window_id, semantic_click or semantic_set_value, then verify by reading again. Use background window captures as needed. Never move the pointer, change focus, send global keys, self-approve or use shell to bypass controls. Stop and report denied or unsupported actions. Return only three short lines (status, changes or findings, verification or source URLs). Never include raw output or images. Do not call `delegate_task`.",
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
        let worker = harness_tools::worker_tool_registry(&self.config);
        let tools = worker.definitions();
        let mut final_summary = String::new();
        let mut steps_used = 0u32;
        let mut failed_reason: Option<String> = None;
        let mut child_anomaly = ResultAnomalyDetector::default();
        let mut child_force_text_fallback = false;
        let mut child_malformed_retries = 0u32;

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
                tool_call_mode: if child_force_text_fallback {
                    harness_protocol::ToolCallMode::TextFallback
                } else {
                    self.config.llama.tool_call_mode
                },
            };
            let props_snapshot = self.last_metrics.props.clone();
            let step_cancel = cancel.child_token();
            let mut rep_guard = RepetitionLoopGuard::new();
            let mut overthink_guard = OverthinkGuard::new();
            let mut pat_guard = AutoRetryPatterns::default();
            let mut preflight =
                MidStreamPreflight::new(self.workspace.clone(), Arc::clone(&self.tracker));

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
                    if let StreamAction::Abort { reason, guard } = overthink_guard.observe(delta) {
                        return StreamAction::Abort { reason, guard };
                    }
                    if let StreamAction::Abort { reason, guard } = pat_guard.observe(delta) {
                        return StreamAction::Abort { reason, guard };
                    }
                    preflight.observe(delta)
                },
            );
            let stream_res = self.stream_with_commands(stream_fut, cmd_rx).await;

            let res = match stream_res {
                Ok(r) => r,
                Err(e) if is_malformed_tool_json_error(&e) => {
                    child_malformed_retries += 1;
                    if child_malformed_retries >= 2 && !child_force_text_fallback {
                        child_force_text_fallback = true;
                        let _ = self.store.append_event(
                            &child_sid,
                            SurfaceOp::Append,
                            EventPayload::UserMessage {
                                text: "<system-reminder>Native tool-call parsing failed repeatedly; continue with the <tool_call> XML protocol.</system-reminder>".to_owned(),
                                hidden: true,
                            },
                        );
                    }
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
                final_summary = res.content.chars().take(1200).collect();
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
                let Some(tool) = worker.get(&child_tc.name).cloned() else {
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

                // Same policy as the orchestrator: a subagent inherits Plan mode, the project's
                // PreToolUse/PostToolUse hooks and the fail-closed approval prompt.
                let blocked = if child_tc.name == "delegate_task" {
                    Some("Recursive `delegate_task` is disabled inside a subagent.".to_owned())
                } else if res.finish_reason == FinishReason::PreflightAborted
                    && let Some((_, reason)) = &res.abort_guard
                {
                    Some(reason.clone())
                } else {
                    None
                };
                let mut out = match blocked {
                    Some(message) => ToolOutput::err(message),
                    None => match self
                        .gate_tool_call(&child_sid, child_tc, tool.as_ref(), cancel, cmd_rx)
                        .await
                    {
                        Err(message) => ToolOutput::err(message),
                        Ok(()) => tool
                            .execute(child_tc.arguments.clone(), &ctx)
                            .await
                            .unwrap_or_else(|err| ToolOutput::err(err.to_string())),
                    },
                };
                for hook in &self.hooks {
                    hook.post_tool_use(&child_tc.name, &child_tc.arguments, &mut out);
                }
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

        if let Err(error) = worker.shutdown().await {
            tracing::warn!(%error, "Worker tool shutdown failed");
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
                    break ApprovalDecision::Reject;
                }
                res = &mut rx => {
                    break res.unwrap_or(ApprovalDecision::Reject);
                }
                maybe_cmd = cmd_rx.recv() => {
                    match maybe_cmd {
                        Some(UiCommand::ResolveApproval { request_id, decision }) if request_id == req_id => {
                            break decision;
                        }
                        Some(UiCommand::StopTurn) => {
                            // Same semantics as an idle StopTurn: the goal loop dies and the
                            // queue is dropped, otherwise the next round would start right
                            // after the rejected approval.
                            self.handle_non_blocking_control(UiCommand::StopTurn);
                            break ApprovalDecision::Reject;
                        }
                        Some(other) => {
                            self.handle_non_blocking_control(other);
                        }
                        None => self.request_shutdown(),
                    }
                }
            }
        };

        // Whatever way the wait ended, the card must not linger in the UI.
        self.pending_approvals.lock().remove(&req_id);
        let _ = self.ui_tx.send(AgentUpdate::ApprovalCleared {
            request_id: req_id.clone(),
        });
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
                    // A closed channel means the UI is gone.
                    let Some(cmd) = maybe_cmd else {
                        self.request_shutdown();
                        break;
                    };
                    self.handle_non_blocking_control(cmd);
                }
            }
        }
    }

    /// Loads the model for the turn that needs it. The load takes tens of seconds: Stop and
    /// Shutdown abort it and release the memory; the caller then sees `cancel` set.
    async fn load_model_for_turn(
        &mut self,
        cancel: &CancellationToken,
        cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>,
    ) -> Result<()> {
        self.last_metrics.server_state = LlamaServerState::Starting {
            message: format!(
                "Chargement de {}...",
                self.config.llama.display_model_name()
            ),
        };
        let _ = self
            .ui_tx
            .send(AgentUpdate::Metrics(self.last_metrics.clone()));

        let llama = Arc::clone(&self.llama);
        let cfg = self.config.llama.clone();
        let log_tx = self.llama_log_tx.clone();
        let token = cancel.clone();
        let load = async move {
            tokio::select! {
                res = llama.ensure_started(&cfg, Some(log_tx)) => Some(res),
                () = token.cancelled() => None,
            }
        };
        match self.stream_with_commands(load, cmd_rx).await {
            Some(res) => {
                let props = res?;
                self.last_metrics.context_max_tokens = props.n_ctx as usize;
                self.last_metrics.props = Some(props);
            }
            None => {
                self.llama.stop().await;
                let sid = self.current_session_id();
                self.append_and_emit(
                    &sid,
                    SurfaceOp::Append,
                    EventPayload::UserMessage {
                        text: "[Request interrupted by user]".to_owned(),
                        hidden: false,
                    },
                );
            }
        }
        self.last_metrics.server_state = self.llama.state();
        let _ = self
            .ui_tx
            .send(AgentUpdate::Metrics(self.last_metrics.clone()));
        Ok(())
    }

    /// Drives one LLM stream to completion, answering the commands that arrive meanwhile.
    async fn stream_with_commands<F, T>(
        &mut self,
        stream_fut: F,
        cmd_rx: &mut mpsc::UnboundedReceiver<UiCommand>,
    ) -> T
    where
        F: Future<Output = T>,
    {
        tokio::pin!(stream_fut);
        loop {
            tokio::select! {
                res = &mut stream_fut => return res,
                maybe_cmd = cmd_rx.recv() => {
                    // A closed channel means the UI is gone.
                    let Some(cmd) = maybe_cmd else {
                        self.request_shutdown();
                        continue;
                    };
                    self.handle_non_blocking_control(cmd);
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
            UiCommand::Shutdown => self.request_shutdown(),
            UiCommand::ResolveApproval {
                request_id,
                decision,
            } => {
                if let Some(tx) = self.pending_approvals.lock().remove(&request_id) {
                    let _ = tx.send(decision);
                }
                let _ = self.ui_tx.send(AgentUpdate::ApprovalCleared { request_id });
            }
            // None of these depend on the running turn's session or surface: apply them at once.
            UiCommand::SetApprovalMode(mode) => {
                self.config.approval_mode = mode;
                self.persist_config();
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::ConfigSynced(self.config.clone()));
            }
            UiCommand::SetReasoningEffort(effort) => {
                self.config.llama.reasoning_effort = effort;
                self.persist_config();
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::ConfigSynced(self.config.clone()));
            }
            UiCommand::SetAutoCompactEnabled(enabled) => {
                self.set_auto_compact_enabled(enabled);
            }
            UiCommand::UpdateConfig(new_cfg) => self.apply_config(*new_cfg),
            UiCommand::SaveMemory { content } => self.save_memory(content),
            UiCommand::KillBackgroundJob { job_id } => self.kill_background_job(&job_id),
            UiCommand::TrustProject {
                workspace,
                fingerprint,
            } => self.trust_project(workspace, fingerprint),
            UiCommand::LlamaStart => self.start_llama_in_background(),
            UiCommand::MicrocompactNow => self.microcompact_now(),
            UiCommand::DeleteSession { session_id } => {
                // Another session can go right away; the running turn's own session cannot.
                if session_id == self.current_session_id() {
                    self.interrupt_for(UiCommand::DeleteSession { session_id });
                } else {
                    let _ = self.store.delete_session(&session_id);
                    self.emit_sessions_list();
                }
            }
            // Everything else needs the idle engine (session switch, rewind, new turn…).
            cmd => self.interrupt_for(cmd),
        }
    }

    /// Stops everything as soon as the active turn has unwound (see [`Self::run`]).
    fn request_shutdown(&mut self) {
        self.shutdown_requested = true;
        self.cancel_active_turn();
    }

    /// Interrupts the active turn so that `cmd` runs right after it unwinds, instead of being
    /// silently dropped as it used to be.
    fn interrupt_for(&mut self, cmd: UiCommand) {
        self.pending_after_turn.push_back(cmd);
        self.cancel_active_turn();
    }

    /// Persists the global config and says so when that is not possible, instead of dropping
    /// the change silently.
    fn persist_config(&mut self) {
        let mut global = self.config.clone();
        // Values coming from the workspace's trusted override are project-scoped: they must
        // neither reach the global file nor follow the user into another workspace.
        if let Some(ov) = &self.project_override {
            ov.unapply(&mut global, &self.global_config);
        }
        match global.save_global() {
            Ok(()) => self.global_config = global,
            Err(e) => {
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: format!("Impossible d'enregistrer la configuration : {e}"),
                    is_error: true,
                });
            }
        }
    }

    fn set_auto_compact_enabled(&mut self, enabled: bool) {
        self.config.context.auto_compact_enabled = enabled;
        self.persist_config();
        self.recompute_context_breakdown();
        let _ = self
            .ui_tx
            .send(AgentUpdate::ConfigSynced(self.config.clone()));
        let _ = self
            .ui_tx
            .send(AgentUpdate::Metrics(self.last_metrics.clone()));
    }

    fn apply_config(&mut self, new_cfg: AppConfig) {
        self.config = new_cfg;
        self.config.sanitize();
        self.persist_config();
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

    fn kill_background_job(&self, job_id: &str) {
        self.bg_jobs.kill(job_id);
        let _ = self
            .ui_tx
            .send(AgentUpdate::BackgroundJobs(self.bg_jobs.list()));
    }

    fn save_memory(&self, content: String) {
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

    fn microcompact_now(&mut self) {
        self.microcompacted = true;
        self.recompute_context_breakdown();
        let _ = self
            .ui_tx
            .send(AgentUpdate::Metrics(self.last_metrics.clone()));
        let _ = self.ui_tx.send(AgentUpdate::Toast {
            message: "Microcompact appliqué (anciens résultats d'outils masqués dans le prompt)."
                .to_owned(),
            is_error: false,
        });
    }

    /// Records the user's trust for a project config and activates its overrides and hooks.
    fn trust_project(&mut self, workspace: PathBuf, fingerprint: String) {
        self.config
            .trusted_project_hashes
            .insert(fingerprint.clone());
        self.global_config
            .trusted_project_hashes
            .insert(fingerprint);
        match self.config.trusted_project_override(&workspace) {
            Ok(Some(ov)) => {
                ov.apply(&mut self.config);
                self.project_override = Some(ov);
                self.hooks = build_hooks(&self.workspace, &self.config.external_hooks);
                let _ = self
                    .ui_tx
                    .send(AgentUpdate::ConfigSynced(self.config.clone()));
            }
            Ok(None) => {}
            Err(e) => {
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: format!("Configuration projet ignorée : {e}"),
                    is_error: true,
                });
            }
        }
        self.persist_config();
    }

    /// Rebinds the effective config to `workspace`: the previous workspace's project-scoped
    /// values are dropped (everything else, CLI flags included, is kept) and the new
    /// workspace's trusted overrides and hooks are applied.
    fn rebind_workspace_config(&mut self, workspace: &Path) {
        if let Some(previous) = &self.project_override {
            previous.unapply(&mut self.config, &self.global_config);
        }
        self.config.external_hooks.clear();
        self.project_override = None;
        match self.config.trusted_project_override(workspace) {
            Ok(Some(ov)) => {
                ov.apply(&mut self.config);
                self.project_override = Some(ov);
            }
            Ok(None) => {}
            Err(e) => {
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: format!("Configuration projet ignorée : {e}"),
                    is_error: true,
                });
            }
        }
        self.hooks = build_hooks(workspace, &self.config.external_hooks);
    }

    fn emit_sessions_list(&self) {
        if let Ok(sessions) = self.store.list_sessions(&self.workspace) {
            let _ = self.ui_tx.send(AgentUpdate::SessionsList(sessions));
        }
    }

    /// Closes dangling tool calls from an interrupted turn, surfacing failures instead of
    /// silently leaving an invalid surface that the backend would reject later.
    fn recover_dangling(&self, session_id: &str) {
        match self.store.recover_dangling_tool_calls(session_id) {
            Ok(n) if n > 0 => {
                warn!("Recovered {n} dangling tool call(s) in session {session_id}");
            }
            Ok(_) => {}
            Err(e) => {
                warn!("Failed to recover dangling tool calls in {session_id}: {e}");
                let _ = self.ui_tx.send(AgentUpdate::Toast {
                    message: format!("Récupération d'appels d'outil interrompus impossible : {e}"),
                    is_error: true,
                });
            }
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

/// Injected as a fresh user message when guard retries are exhausted: the next
/// generation reads it with the failure already in history and restarts the
/// work with a chunked plan instead of repeating the same oversized call.
const RECOVERY_PROMPT: &str = "Your previous attempt failed: one tool call carried more content than fits in a single response, and the identical retries were rejected. Restart that work now with a chunked plan: first `write_file` containing only the first ~150 lines of the target file, then append the remaining sections with `edit_file` calls of ~100 lines each. Never put more than ~150 lines in a single tool call.";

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
///
/// Intercepts `Ctrl+C` (`SIGINT`) and forwards `UiCommand::Shutdown` into the active turn so
/// `robigusd`/`llama-server` is stopped cleanly and partial output is flushed before exiting.
pub async fn run_headless_prompt(
    workspace: PathBuf,
    config: AppConfig,
    prompt: String,
) -> Result<()> {
    run_headless_prompt_with_shutdown(workspace, config, prompt, async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await
}

async fn run_headless_prompt_with_shutdown<F>(
    workspace: PathBuf,
    mut config: AppConfig,
    prompt: String,
    shutdown_signal: F,
) -> Result<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    // Headless execution has no interactive approval UI; auto-approve workspace operations.
    config.approval_mode = ApprovalMode::Yolo;
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();

    let interrupted = Arc::new(AtomicBool::new(false));
    let interrupted_task = Arc::clone(&interrupted);
    let shutdown_tx = cmd_tx.clone();
    let shutdown_watcher = tokio::spawn(async move {
        shutdown_signal.await;
        interrupted_task.store(true, Ordering::SeqCst);
        let _ = shutdown_tx.send(UiCommand::Shutdown);
    });

    // stdout carries the answer only (streamed once); reasoning, errors and logs go to stderr.
    let printer = tokio::spawn(async move {
        let mut mid_line = false;
        while let Some(upd) = ui_rx.recv().await {
            match upd {
                AgentUpdate::Stream(StreamDelta::Reasoning(r)) => eprint!("{r}"),
                AgentUpdate::Stream(StreamDelta::Content(c)) if !c.is_empty() => {
                    print!("{c}");
                    let _ = std::io::stdout().flush();
                    mid_line = !c.ends_with('\n');
                }
                // A new LLM round (after a tool batch) starts on its own line.
                AgentUpdate::Stream(StreamDelta::TurnStarted { .. }) if mid_line => {
                    println!();
                    mid_line = false;
                }
                AgentUpdate::Toast {
                    message,
                    is_error: true,
                } => eprintln!("{message}"),
                // Shown with RUST_LOG=debug.
                AgentUpdate::LlamaLogLine(l) => debug!("[robigusd] {l}"),
                _ => {}
            }
        }
        if mid_line {
            println!();
        }
    });

    let mut engine = AgentEngine::new(workspace, config, ui_tx)?;
    let turn_res = engine.run_single_turn(&prompt, &mut cmd_rx).await;
    shutdown_watcher.abort();
    engine.llama.stop().await;
    // Dropping the engine closes the update channel; wait for the printer so the end of the
    // answer is not lost when the process exits.
    drop(engine);
    drop(cmd_tx);
    let _ = tokio::time::timeout(Duration::from_secs(2), printer).await;
    turn_res?;
    if interrupted.load(Ordering::SeqCst) {
        anyhow::bail!("headless run interrupted by shutdown signal");
    }
    Ok(())
}

/// Reconstructs the latest `session_metadata` todos and criteria from a session's event history.
/// Returns empty vectors for a fresh (`/clear`) session so stale tasks never leak across sessions.
fn extract_latest_session_metadata(
    events: &[harness_protocol::SessionEvent],
) -> (Vec<TodoItem>, Vec<CriterionItem>) {
    for ev in events.iter().rev() {
        if let EventPayload::AssistantMessage { tool_calls, .. } = &ev.payload {
            for tc in tool_calls.iter().rev() {
                if tc.name == "session_metadata" {
                    let todos = tc
                        .arguments
                        .get("todos")
                        .and_then(|v| serde_json::from_value::<Vec<TodoItem>>(v.clone()).ok())
                        .unwrap_or_default();
                    let criteria = tc
                        .arguments
                        .get("criteria")
                        .and_then(|v| serde_json::from_value::<Vec<CriterionItem>>(v.clone()).ok())
                        .unwrap_or_default();
                    return (todos, criteria);
                }
            }
        }
    }
    (Vec::new(), Vec::new())
}

/// Decodes basic XML/HTML entities that local models occasionally emit inside tool call strings
/// (e.g. `Research axum &amp; tokio` -> `Research axum & tokio`).
fn decode_basic_xml_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_owned();
    }
    input
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    /// One scripted answer of the mock inference server to a chat completion.
    #[derive(Clone)]
    enum MockReply {
        /// A complete SSE body; the connection is closed once it has been sent.
        Sse(String),
        /// A single SSE chunk, after which the connection stays open until the client drops it.
        Hang(String),
        /// A plain HTTP error response.
        Error(u16, &'static str, String),
    }

    /// Reads one HTTP request (head plus its `Content-Length` body) and returns its request line.
    async fn read_http_request(sock: &mut TcpStream) -> Option<String> {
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
        String::from_utf8_lossy(&raw)
            .lines()
            .next()
            .map(ToOwned::to_owned)
    }

    async fn write_http_response(
        sock: &mut TcpStream,
        status: u16,
        reason: &str,
        content_type: Option<&str>,
        body: &str,
    ) {
        let content_type = content_type
            .map(|ct| format!("Content-Type: {ct}\r\n"))
            .unwrap_or_default();
        let resp = format!(
            "HTTP/1.1 {status} {reason}\r\n{content_type}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = sock.write_all(resp.as_bytes()).await;
    }

    /// Serves `/health`, `/props` and the scripted chat completions on a random local port.
    /// Past the end of the script the last answer repeats.
    async fn spawn_mock_llama_scripted(responses: Vec<MockReply>) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let mut idx = 0usize;
            while let Ok((mut sock, _)) = listener.accept().await {
                let Some(first_line) = read_http_request(&mut sock).await else {
                    continue;
                };
                if first_line.starts_with("GET /health") {
                    write_http_response(&mut sock, 200, "OK", None, "ok").await;
                } else if first_line.starts_with("GET /v1/models") {
                    write_http_response(
                        &mut sock,
                        200,
                        "OK",
                        Some("application/json"),
                        "{\"object\":\"list\",\"data\":[{\"id\":\"Qwen4-Mock\",\"object\":\"model\",\"owned_by\":\"robigus\",\"robigus\":{\"arch\":\"qwen4exp\",\"engine\":\"native-vulkan\",\"residency\":\"resident\",\"modalities\":[\"text\"],\"max_ctx\":32768}}]}",
                    )
                    .await;
                } else if first_line.starts_with("POST /v1/chat/completions") {
                    let reply = responses.get(idx).or_else(|| responses.last()).cloned();
                    idx += 1;
                    let Some(reply) = reply else {
                        continue;
                    };
                    match reply {
                        MockReply::Sse(body) => {
                            write_http_response(
                                &mut sock,
                                200,
                                "OK",
                                Some("text/event-stream"),
                                &body,
                            )
                            .await;
                        }
                        MockReply::Error(status, reason, body) => {
                            write_http_response(&mut sock, status, reason, None, &body).await;
                        }
                        MockReply::Hang(chunk) => {
                            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
                            let frame = format!("{:X}\r\n{chunk}\r\n", chunk.len());
                            if sock.write_all(head.as_bytes()).await.is_ok()
                                && sock.write_all(frame.as_bytes()).await.is_ok()
                            {
                                // Hold the stream open until the client gives up on it.
                                let mut scratch = [0u8; 64];
                                let _ = sock.read(&mut scratch).await;
                            }
                        }
                    }
                }
            }
        });
        port
    }

    /// Mock server answering each chat completion with a complete SSE body.
    async fn spawn_mock_llama(responses: Vec<String>) -> u16 {
        spawn_mock_llama_scripted(responses.into_iter().map(MockReply::Sse).collect()).await
    }

    fn test_config(port: u16) -> AppConfig {
        let mut cfg = AppConfig::default();
        cfg.llama.port = port;
        cfg.llama.auto_start = false;
        cfg.approval_mode = ApprovalMode::Yolo;
        cfg
    }

    fn temp_workspace(tag: &str) -> PathBuf {
        let ws = std::env::temp_dir().join(format!("rh_{tag}_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).expect("create workspace");
        ws
    }

    /// Drains `rx` until an update matching `pred` arrives, failing the test after 20 s.
    async fn wait_for_update(
        rx: &mut mpsc::UnboundedReceiver<AgentUpdate>,
        mut pred: impl FnMut(&AgentUpdate) -> bool,
    ) -> AgentUpdate {
        tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                let upd = rx.recv().await.expect("update channel closed");
                if pred(&upd) {
                    return upd;
                }
            }
        })
        .await
        .expect("timed out waiting for an agent update")
    }

    fn user_messages(events: &[harness_protocol::SessionEvent]) -> Vec<String> {
        events
            .iter()
            .filter_map(|e| match &e.payload {
                EventPayload::UserMessage { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect()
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

        let overflow = "{\"error\":{\"message\":\"request exceeds the available context size\"}}";
        let port = spawn_mock_llama_scripted(vec![
            // Fail both the initial call AND the LLM summarizer call to verify deterministic fallback!
            MockReply::Error(400, "Bad Request", overflow.to_owned()),
            MockReply::Error(400, "Bad Request", overflow.to_owned()),
            MockReply::Sse(
                "data: {\"choices\":[{\"delta\":{\"content\":\"Recovered after deterministic compaction.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
                    .to_owned(),
            ),
        ])
        .await;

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

    /// Hook refusing every `write_file`, as a project policy would.
    struct DenyWrites;

    impl AgentHook for DenyWrites {
        fn pre_tool_use(&self, tool_name: &str, _args: &Value) -> HookDecision {
            if tool_name == "write_file" {
                HookDecision::Deny("writes are frozen".to_owned())
            } else {
                HookDecision::Allow
            }
        }
    }

    #[tokio::test]
    async fn delegated_search_keeps_raw_results_in_worker_session() {
        let ws = temp_workspace("worker_search");
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gateway = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let request = read_http_request(&mut socket).await.unwrap();
            assert!(request.starts_with("GET /search?q=tokio "));
            write_http_response(
                &mut socket,
                200,
                "OK",
                Some("application/json"),
                r#"{"results":["worker-only-evidence"]}"#,
            )
            .await;
        });
        let call = serde_json::json!({"choices":[{"delta":{"tool_calls":[{
            "index":0,"id":"search1","function":{"name":"web_search",
            "arguments":serde_json::json!({"action":"search","q":"tokio"}).to_string()}
        }]},"finish_reason":"tool_calls"}]});
        let port = spawn_mock_llama(vec![
            DELEGATE_WRITE.replace("create child.txt", "look up tokio"),
            format!("data: {call}\n\ndata: [DONE]\n\n"),
            CHILD_DONE.replace(
                "child done",
                &format!("short finding{}end-marker", "é".repeat(1300)),
            ),
            CHILD_DONE.to_owned(),
        ])
        .await;
        let mut cfg = test_config(port);
        cfg.web_search_port = Some(gateway);
        let (ui_tx, _ui_rx) = mpsc::unbounded_channel();
        let (_cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), cfg, ui_tx).unwrap();
        engine
            .run_single_turn("delegate research", &mut cmd_rx)
            .await
            .unwrap();
        let child = child_session_results(engine.store(), &ws);
        assert!(
            child
                .iter()
                .any(|r| r.ok && r.content.contains("worker-only-evidence"))
        );
        server.await.unwrap();
        let events = engine.store().load_events(&engine.session_id()).unwrap();
        let summary = events
            .iter()
            .find_map(|e| match &e.payload {
                EventPayload::ToolResult(r) if r.tool_name == "delegate_task" => Some(r),
                _ => None,
            })
            .unwrap();
        assert!(summary.content.contains("short finding"));
        assert!(!summary.content.contains("worker-only-evidence"));
        assert!(!summary.content.contains("end-marker"));
        assert!(summary.screenshot_path.is_none());
    }

    const DELEGATE_WRITE: &str = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"d1\",\"function\":{\"name\":\"delegate_task\",\"arguments\":\"{\\\"title\\\":\\\"write\\\",\\\"instructions\\\":\\\"create child.txt\\\",\\\"read_only\\\":false}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    const CHILD_WRITES: &str = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"w1\",\"function\":{\"name\":\"write_file\",\"arguments\":\"{\\\"path\\\":\\\"child.txt\\\",\\\"content\\\":\\\"x\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    const CHILD_DONE: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"child done\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";

    /// Runs one orchestrator turn that delegates a `write_file` to a subagent and returns
    /// every `AgentUpdate` the engine emitted meanwhile.
    async fn run_delegation(ws: &Path, hooks: Vec<Box<dyn AgentHook>>) -> Vec<AgentUpdate> {
        let port = spawn_mock_llama(vec![
            DELEGATE_WRITE.to_owned(),
            CHILD_WRITES.to_owned(),
            CHILD_DONE.to_owned(),
            CHILD_DONE.to_owned(),
        ])
        .await;
        let mut cfg = test_config(port);
        cfg.approval_mode = ApprovalMode::Safe;
        let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
        let (_cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.to_path_buf(), cfg, ui_tx).unwrap();
        engine.hooks.extend(hooks);
        engine
            .run_single_turn("delegate the write", &mut cmd_rx)
            .await
            .unwrap();
        let mut updates = Vec::new();
        while let Ok(upd) = ui_rx.try_recv() {
            updates.push(upd);
        }
        updates
    }

    fn child_session_results(store: &EventStore, ws: &Path) -> Vec<ToolResultRecord> {
        let sessions = store.list_sessions(ws).unwrap();
        let child = sessions
            .iter()
            .find(|s| s.title == "[Tâche] write")
            .expect("child session");
        store
            .load_events(&child.id)
            .unwrap()
            .into_iter()
            .filter_map(|e| match e.payload {
                EventPayload::ToolResult(tr) => Some(tr),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn read_only_delegation_runs_a_child_session() {
        // `delegate_task` with `read_only: true` must still reach the orchestrator: routing it
        // through the parallel phase-1 batch used to execute the registry stub instead.
        let ws = temp_workspace("delegate_readonly");
        let port = spawn_mock_llama(vec![
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"d1\",\"function\":{\"name\":\"delegate_task\",\"arguments\":\"{\\\"title\\\":\\\"write\\\",\\\"instructions\\\":\\\"create child.txt\\\",\\\"read_only\\\":true}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n".to_owned(),
            CHILD_WRITES.to_owned(),
            CHILD_DONE.to_owned(),
            CHILD_DONE.to_owned(),
        ])
        .await;
        let (ui_tx, _ui_rx) = mpsc::unbounded_channel();
        let (_cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), test_config(port), ui_tx).unwrap();
        let called = engine
            .run_single_turn("delegate the audit", &mut cmd_rx)
            .await
            .unwrap();

        assert!(called);
        let sessions = engine.store().list_sessions(&ws).unwrap();
        assert!(
            sessions.iter().any(|s| s.title == "[Tâche] write"),
            "read-only delegation must open a child session"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn model_loads_on_the_first_message_and_stop_aborts_the_load() {
        let ws = temp_workspace("lazy_load");
        // Accepts connections and never answers: every health probe runs into its 2 s timeout,
        // which leaves the load pending long enough to be stopped.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((sock, _)) = listener.accept().await {
                held.push(sock);
            }
        });
        let mut cfg = test_config(port);
        cfg.llama.auto_start = true;
        // Never spawn a real server from a test.
        cfg.llama.executable = ws.join("missing").join("robigusd.exe");

        let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), cfg, ui_tx).unwrap();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let run_task = tokio::spawn(async move { engine.run(cmd_rx).await });

        // Opening the app only reports the model as not loaded.
        let first = wait_for_update(&mut ui_rx, |u| matches!(u, AgentUpdate::Metrics(_))).await;
        let AgentUpdate::Metrics(first) = first else {
            unreachable!()
        };
        assert_eq!(first.server_state, LlamaServerState::Stopped);

        cmd_tx
            .send(UiCommand::SendPrompt {
                text: "hello".to_owned(),
            })
            .unwrap();
        wait_for_update(&mut ui_rx, |u| {
            matches!(u, AgentUpdate::Metrics(m)
                if matches!(m.server_state, LlamaServerState::Starting { .. }))
        })
        .await;
        cmd_tx.send(UiCommand::StopTurn).unwrap();
        wait_for_update(
            &mut ui_rx,
            |u| matches!(u, AgentUpdate::Metrics(m) if m.server_state == LlamaServerState::Stopped),
        )
        .await;
        wait_for_update(&mut ui_rx, |u| {
            matches!(u, AgentUpdate::AgentBusy { busy: false, .. })
        })
        .await;

        cmd_tx.send(UiCommand::Shutdown).unwrap();
        tokio::time::timeout(Duration::from_secs(20), run_task)
            .await
            .expect("engine must shut down promptly")
            .expect("engine task");
        let store = EventStore::open_for_workspace(&ws).unwrap();
        let sid = store.list_sessions(&ws).unwrap()[0].id.clone();
        let events = store.load_events(&sid).unwrap();
        assert_eq!(
            user_messages(&events),
            vec![
                "hello".to_owned(),
                "[Request interrupted by user]".to_owned()
            ]
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e.payload, EventPayload::SystemNote { is_error: true, .. }))
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn shutdown_during_a_stream_stops_the_turn_and_the_engine() {
        let ws = temp_workspace("shutdown");
        let port = spawn_mock_llama_scripted(vec![MockReply::Hang(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking\"}}]}\n\n".to_owned(),
        )])
        .await;

        let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), test_config(port), ui_tx).unwrap();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let run_task = tokio::spawn(async move { engine.run(cmd_rx).await });

        cmd_tx
            .send(UiCommand::SendPrompt {
                text: "hello".to_owned(),
            })
            .unwrap();
        wait_for_update(&mut ui_rx, |u| {
            matches!(u, AgentUpdate::Stream(StreamDelta::Reasoning(_)))
        })
        .await;

        // Closing the app while the model generates: the turn must unwind and the engine stop.
        cmd_tx.send(UiCommand::Shutdown).unwrap();
        tokio::time::timeout(Duration::from_secs(20), run_task)
            .await
            .expect("engine must shut down promptly")
            .expect("engine task");
        drop(cmd_tx);

        // The interrupted session keeps a valid surface.
        let store = EventStore::open_for_workspace(&ws).unwrap();
        let sid = store.list_sessions(&ws).unwrap()[0].id.clone();
        assert_eq!(
            user_messages(&store.load_events(&sid).unwrap()),
            vec![
                "hello".to_owned(),
                "[Request interrupted by user]".to_owned()
            ]
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn identical_tool_calls_in_a_row_stop_the_turn() {
        let ws = temp_workspace("stuck");
        let call = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"session_metadata\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n";
        let port =
            spawn_mock_llama_scripted((0..12).map(|_| MockReply::Sse(call.to_owned())).collect())
                .await;

        let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), test_config(port), ui_tx).unwrap();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let run_task = tokio::spawn(async move { engine.run(cmd_rx).await });

        cmd_tx
            .send(UiCommand::SendPrompt {
                text: "hello".to_owned(),
            })
            .unwrap();
        wait_for_update(
            &mut ui_rx,
            |u| matches!(u, AgentUpdate::Toast { message, .. } if message.contains("anti-boucle")),
        )
        .await;
        cmd_tx.send(UiCommand::Shutdown).unwrap();
        tokio::time::timeout(Duration::from_secs(20), run_task)
            .await
            .expect("engine must shut down promptly")
            .expect("engine task");

        let store = EventStore::open_for_workspace(&ws).unwrap();
        let sid = store.list_sessions(&ws).unwrap()[0].id.clone();
        let results = store
            .load_events(&sid)
            .unwrap()
            .iter()
            .filter(|e| matches!(e.payload, EventPayload::ToolResult(_)))
            .count();
        assert_eq!(results, 8);
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn interrupting_a_stream_keeps_the_text_already_generated() {
        let ws = temp_workspace("partial");
        let port = spawn_mock_llama_scripted(vec![MockReply::Hang(
            "data: {\"choices\":[{\"delta\":{\"content\":\"half an answer\"}}]}\n\n".to_owned(),
        )])
        .await;

        let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), test_config(port), ui_tx).unwrap();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let run_task = tokio::spawn(async move { engine.run(cmd_rx).await });

        cmd_tx
            .send(UiCommand::SendPrompt {
                text: "hello".to_owned(),
            })
            .unwrap();
        wait_for_update(&mut ui_rx, |u| {
            matches!(u, AgentUpdate::Stream(StreamDelta::Content(_)))
        })
        .await;
        cmd_tx.send(UiCommand::Shutdown).unwrap();
        tokio::time::timeout(Duration::from_secs(20), run_task)
            .await
            .expect("engine must shut down promptly")
            .expect("engine task");

        let store = EventStore::open_for_workspace(&ws).unwrap();
        let sid = store.list_sessions(&ws).unwrap()[0].id.clone();
        let events = store.load_events(&sid).unwrap();
        assert!(
            events.iter().any(|e| matches!(
                &e.payload,
                EventPayload::AssistantMessage { content, .. } if content == "half an answer"
            )),
            "the partial answer is lost"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn command_sent_during_a_turn_runs_once_the_turn_unwinds() {
        let ws = temp_workspace("interrupt");
        let port = spawn_mock_llama_scripted(vec![MockReply::Hang(
            "data: {\"choices\":[{\"delta\":{\"content\":\"working\"}}]}\n\n".to_owned(),
        )])
        .await;

        let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), test_config(port), ui_tx).unwrap();
        let other = engine.store().create_session(&ws, "Other", None).unwrap();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let run_task = tokio::spawn(async move { engine.run(cmd_rx).await });

        cmd_tx
            .send(UiCommand::SendPrompt {
                text: "long work".to_owned(),
            })
            .unwrap();
        wait_for_update(&mut ui_rx, |u| {
            matches!(u, AgentUpdate::Stream(StreamDelta::Content(_)))
        })
        .await;

        // Switching sessions used to be silently dropped while a turn was running.
        cmd_tx
            .send(UiCommand::SwitchSession {
                session_id: other.id.clone(),
            })
            .unwrap();
        wait_for_update(
            &mut ui_rx,
            |u| matches!(u, AgentUpdate::SessionLoaded { session, .. } if session.id == other.id),
        )
        .await;

        // The engine is idle again and keeps serving commands.
        cmd_tx.send(UiCommand::Shutdown).unwrap();
        tokio::time::timeout(Duration::from_secs(20), run_task)
            .await
            .expect("engine must shut down promptly")
            .expect("engine task");
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn subagent_asks_for_approval_before_a_mutating_tool() {
        let ws = temp_workspace("subagent_approval");
        let port = spawn_mock_llama(vec![
            DELEGATE_WRITE.to_owned(),
            CHILD_WRITES.to_owned(),
            CHILD_DONE.to_owned(),
            CHILD_DONE.to_owned(),
        ])
        .await;

        let mut cfg = test_config(port);
        cfg.approval_mode = ApprovalMode::Safe;
        let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
        let mut engine = AgentEngine::new(ws.clone(), cfg, ui_tx).unwrap();

        // Answer the subagent's request from the "UI" side while the turn is running.
        let answer_tx = cmd_tx.clone();
        let responder = tokio::spawn(async move {
            let req = wait_for_update(&mut ui_rx, |u| {
                matches!(u, AgentUpdate::ApprovalRequired(_))
            })
            .await;
            let AgentUpdate::ApprovalRequired(req) = req else {
                unreachable!()
            };
            answer_tx
                .send(UiCommand::ResolveApproval {
                    request_id: req.id.clone(),
                    decision: ApprovalDecision::Reject,
                })
                .unwrap();
            req
        });

        assert!(
            engine
                .run_single_turn("delegate the write", &mut cmd_rx)
                .await
                .unwrap()
        );
        let req = responder.await.unwrap();
        assert_eq!(req.tool_name, "write_file");
        assert!(
            !ws.join("child.txt").exists(),
            "a rejected subagent write must not touch the disk"
        );
        let results = child_session_results(engine.store(), &ws);
        assert!(
            results
                .iter()
                .any(|tr| !tr.ok && tr.content.contains("User rejected"))
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn subagent_respects_pre_tool_use_hooks() {
        let ws = temp_workspace("subagent_hooks");
        let updates = run_delegation(&ws, vec![Box::new(DenyWrites)]).await;

        // The project hook speaks first: no approval is asked for a call it already refused.
        assert!(
            !updates
                .iter()
                .any(|u| matches!(u, AgentUpdate::ApprovalRequired(_)))
        );
        assert!(!ws.join("child.txt").exists());
        let store = EventStore::open_for_workspace(&ws).unwrap();
        let results = child_session_results(&store, &ws);
        assert!(
            results
                .iter()
                .any(|tr| !tr.ok && tr.content.contains("Hook denied"))
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn project_override_does_not_follow_into_another_workspace() {
        let ws_a = temp_workspace("override_a");
        let ws_b = temp_workspace("override_b");
        let ws_c = temp_workspace("override_c");
        for (ws, mode) in [(&ws_a, "yolo"), (&ws_c, "plan")] {
            std::fs::create_dir_all(ws.join(".rust-harness")).unwrap();
            std::fs::write(
                ws.join(".rust-harness").join("config.toml"),
                format!("approval_mode = \"{mode}\"\n"),
            )
            .unwrap();
        }

        let (ui_tx, _ui_rx) = mpsc::unbounded_channel();
        let mut global = AppConfig::default();
        global.trusted_project_hashes.insert(
            AppConfig::project_override_fingerprint(&ws_a)
                .unwrap()
                .unwrap(),
        );
        let effective = global.with_trusted_project_override(&ws_a).unwrap();
        assert_eq!(effective.approval_mode, ApprovalMode::Yolo);

        let mut engine = AgentEngine::new(ws_a.clone(), effective, ui_tx).unwrap();
        engine.global_config = global; // what the global config file holds

        // A workspace without an override runs with the user's own values again…
        engine.rebind_workspace_config(&ws_b);
        assert_eq!(engine.config.approval_mode, ApprovalMode::Safe);
        assert!(engine.project_override.is_none());

        // …an untrusted override stays inert…
        engine.rebind_workspace_config(&ws_c);
        assert_eq!(engine.config.approval_mode, ApprovalMode::Safe);

        // …and a trusted one applies.
        engine.config.trusted_project_hashes.insert(
            AppConfig::project_override_fingerprint(&ws_c)
                .unwrap()
                .unwrap(),
        );
        engine.rebind_workspace_config(&ws_c);
        assert_eq!(engine.config.approval_mode, ApprovalMode::Plan);
        assert!(engine.project_override.is_some());

        for ws in [ws_a, ws_b, ws_c] {
            let _ = std::fs::remove_dir_all(ws);
        }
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

    #[tokio::test]
    async fn headless_prompt_handles_shutdown_signal_cleanly() {
        let ws = temp_workspace("headless_shutdown");
        let port = spawn_mock_llama_scripted(vec![MockReply::Hang(
            "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n".to_owned(),
        )])
        .await;

        let (sig_tx, sig_rx) = oneshot::channel::<()>();
        let mut cfg = test_config(port);
        cfg.llama.auto_start = false;
        let ws_run = ws.clone();
        let task = tokio::spawn(async move {
            run_headless_prompt_with_shutdown(ws_run, cfg, "hello".to_owned(), async move {
                let _ = sig_rx.await;
            })
            .await
        });

        // Give the headless turn a moment to open the hanging SSE stream, then signal shutdown.
        tokio::time::sleep(Duration::from_millis(150)).await;
        let _ = sig_tx.send(());

        let outcome = tokio::time::timeout(Duration::from_secs(10), task)
            .await
            .expect("headless run must unwind promptly on shutdown")
            .expect("headless task join");
        let err = outcome.expect_err("interrupted headless run must report non-zero error");
        assert!(
            err.to_string().contains("interrupted"),
            "unexpected error: {err}"
        );

        // Persisted session must remain valid with no dangling tool calls.
        let store = EventStore::open_for_workspace(&ws).unwrap();
        let sessions = store.list_sessions(&ws).unwrap();
        assert_eq!(sessions.len(), 1);
        assert_eq!(
            store.recover_dangling_tool_calls(&sessions[0].id).unwrap(),
            0
        );
        let _ = std::fs::remove_dir_all(&ws);
    }
}
