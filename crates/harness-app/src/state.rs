use crate::theme::SyntaxHighlighter;
use egui_commonmark::CommonMarkCache;
use harness_protocol::{
    AgentUpdate, AppConfig, ApprovalRequest, BackgroundJobInfo, CheckpointInfo, CriterionItem,
    DiffFileSummary, EventPayload, LlamaMetrics, LlamaServerState, SessionEvent, SessionInfo,
    StreamDelta, TodoItem, ToolResultRecord, UiCommand,
};
use similar::ChangeTag;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

pub type CachedSbsDiff = (usize, u64, Vec<(ChangeTag, String)>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftTab {
    Files,
    Sessions,
    Checkpoints,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightTab {
    Diffs,
    Context,
    JobsLogs,
    TasksMemory,
}

#[derive(Debug, Clone)]
pub struct WorkspaceFileEntry {
    pub rel_path: String,
    pub is_dir: bool,
    pub git_status: Option<String>,
}

#[derive(Debug, Clone)]
pub struct LiveToolBuffer {
    #[allow(dead_code)]
    pub id: String,
    pub name: String,
    pub args: String,
}

#[derive(Debug, Clone)]
pub struct ToastItem {
    pub message: String,
    pub is_error: bool,
    pub created_at: Instant,
}

/// Announces a context smaller than configured once per change: metrics arrive every few seconds.
#[derive(Debug, Default)]
pub struct ReducedContextAlert {
    announced: Option<(u32, usize)>,
}

impl ReducedContextAlert {
    fn update(&mut self, requested: u32, metrics: &LlamaMetrics) -> Option<String> {
        let Some(served) = metrics.reduced_context(requested) else {
            // Only a known, sufficient context re-arms the alert, not a passing probe failure.
            if matches!(metrics.server_state, LlamaServerState::Healthy { .. })
                && metrics.context_max_tokens > 0
            {
                self.announced = None;
            }
            return None;
        };
        let current = Some((requested, served));
        if self.announced == current {
            return None;
        }
        self.announced = current;
        Some(reduced_context_message(requested, served))
    }
}

/// User-facing explanation shared by the toast and the context gauge tooltip.
#[must_use]
pub fn reduced_context_message(requested: u32, served: usize) -> String {
    format!(
        "Contexte réduit : {}k au lieu de {}k. La VRAM était sans doute occupée au chargement.\n\
         Libérez-la, puis redémarrez le serveur.",
        served / 1000,
        requested / 1000
    )
}

#[derive(Debug, Clone)]
pub struct CollapsedPaste {
    pub label: String,
    pub full_text: String,
}

/// Complete client UI state rendered at 60-120fps by `eframe::App::ui`.
pub struct UiState {
    pub cmd_tx: mpsc::UnboundedSender<UiCommand>,
    pub update_rx: mpsc::UnboundedReceiver<AgentUpdate>,

    pub workspace: PathBuf,
    pub config: AppConfig,
    pub metrics: LlamaMetrics,

    pub active_session: Option<SessionInfo>,
    pub sessions: Vec<SessionInfo>,
    /// `Arc`-shared events: the chat view clones this Vec every frame, and a deep clone of the
    /// whole conversation at 60-120 fps is a guaranteed stutter on long sessions.
    pub events: Vec<Arc<SessionEvent>>,
    pub checkpoints: Vec<CheckpointInfo>,
    pub diffs: Vec<DiffFileSummary>,
    pub selected_diff_idx: usize,
    pub side_by_side_diff: bool,

    pub todos: Vec<TodoItem>,
    pub criteria: Vec<CriterionItem>,
    pub bg_jobs: Vec<BackgroundJobInfo>,
    pub llama_logs: VecDeque<String>,
    pub memory_draft: String,
    pub memory_dirty: bool,

    // Live streaming state
    pub busy: bool,
    pub paused: bool,
    pub queued_steer: usize,
    /// Message being edited inline: (event seq, current draft).
    pub editing_msg: Option<(i64, String)>,
    pub queued_followup: usize,
    pub live_reasoning: String,
    pub live_content: String,
    pub live_tools: BTreeMap<usize, LiveToolBuffer>,
    pub live_started_at: Option<Instant>,
    pub prefill_progress: Option<(f32, usize, f32)>,
    pub subagent_progress: Option<String>,
    pub expanded_thinking: HashSet<i64>,
    pub expanded_tools: HashSet<String>,
    pub expanded_compactions: HashSet<i64>,
    pub live_thinking_expanded: bool,

    // Approvals & Trust
    pub pending_approvals: Vec<ApprovalRequest>,
    pub trust_prompt: Option<(PathBuf, String)>,

    // Sidebar / layout state
    pub show_left_panel: bool,
    pub show_right_panel: bool,
    pub left_tab: LeftTab,
    pub right_tab: RightTab,
    pub file_filter: String,
    pub workspace_path_input: String,
    pub workspace_files: Vec<WorkspaceFileEntry>,
    pub last_file_scan: Instant,
    file_scan_tx: mpsc::UnboundedSender<(u64, Vec<WorkspaceFileEntry>)>,
    file_scan_rx: mpsc::UnboundedReceiver<(u64, Vec<WorkspaceFileEntry>)>,
    file_scan_gen: u64,
    gguf_pick_tx: mpsc::UnboundedSender<PathBuf>,
    gguf_pick_rx: mpsc::UnboundedReceiver<PathBuf>,
    pub stick_to_bottom: bool,
    pub scroll_to_bottom_requested: bool,

    // Composer & Popups
    pub composer_input: String,
    /// Keyboard input typed behind Enter in the same frame, replayed on the next one.
    pub deferred_input: Vec<egui::Event>,
    pub collapsed_pastes: Vec<CollapsedPaste>,
    pub show_command_palette: bool,
    pub palette_query: String,
    pub palette_selected_idx: usize,
    pub palette_just_opened: bool,
    /// A modal was open on the previous frame: once it closes, the composer takes focus back.
    pub modal_was_open: bool,
    pub show_settings_modal: bool,
    pub settings_draft: AppConfig,
    pub goal_input: String,
    pub show_goal_modal: bool,
    pub preview_screenshot: Option<PathBuf>,
    last_pause_toggle: Option<Instant>,
    /// Session awaiting the second trash click that actually deletes it.
    pub delete_confirm: Option<(String, Instant)>,

    // Caching & Rendering helpers
    pub tool_results_by_id: Arc<HashMap<String, ToolResultRecord>>,
    pub diff_version: u64,
    pub cached_sbs_diff: Option<CachedSbsDiff>,
    pub image_textures: HashMap<PathBuf, Option<egui::TextureHandle>>,
    pub markdown_cache: CommonMarkCache,
    pub highlighter: SyntaxHighlighter,
    /// Cached per-step telemetry series, rebuilt only when the session or its events change.
    usage_chart_cache: Option<(String, usize, i64)>,
    pub usage_chart: crate::widgets::usage_chart::UsageSeries,
    pub toasts: Vec<ToastItem>,
    reduced_context_alert: ReducedContextAlert,
    pub clipboard: Option<arboard::Clipboard>,
}

impl UiState {
    pub fn new(
        workspace: PathBuf,
        config: AppConfig,
        cmd_tx: mpsc::UnboundedSender<UiCommand>,
        update_rx: mpsc::UnboundedReceiver<AgentUpdate>,
    ) -> Self {
        let (file_scan_tx, file_scan_rx) = mpsc::unbounded_channel();
        let (gguf_pick_tx, gguf_pick_rx) = mpsc::unbounded_channel();
        let mut s = Self {
            cmd_tx,
            update_rx,
            workspace_path_input: workspace.to_string_lossy().into_owned(),
            workspace: workspace.clone(),
            settings_draft: config.clone(),
            config,
            metrics: LlamaMetrics::default(),
            active_session: None,
            sessions: Vec::new(),
            events: Vec::new(),
            checkpoints: Vec::new(),
            diffs: Vec::new(),
            selected_diff_idx: 0,
            side_by_side_diff: false,
            todos: Vec::new(),
            criteria: Vec::new(),
            bg_jobs: Vec::new(),
            llama_logs: VecDeque::with_capacity(400),
            memory_draft: String::new(),
            memory_dirty: false,
            busy: false,
            paused: false,
            queued_steer: 0,
            editing_msg: None,
            queued_followup: 0,
            live_reasoning: String::new(),
            live_content: String::new(),
            live_tools: BTreeMap::new(),
            live_started_at: None,
            prefill_progress: None,
            subagent_progress: None,
            expanded_thinking: HashSet::new(),
            expanded_tools: HashSet::new(),
            expanded_compactions: HashSet::new(),
            live_thinking_expanded: true,
            pending_approvals: Vec::new(),
            trust_prompt: None,
            show_left_panel: true,
            show_right_panel: true,
            left_tab: LeftTab::Files,
            right_tab: RightTab::Diffs,
            file_filter: String::new(),
            workspace_files: Vec::new(),
            last_file_scan: Instant::now() - Duration::from_secs(10),
            file_scan_tx,
            file_scan_rx,
            file_scan_gen: 0,
            gguf_pick_tx,
            gguf_pick_rx,
            stick_to_bottom: true,
            scroll_to_bottom_requested: true,
            composer_input: String::new(),
            deferred_input: Vec::new(),
            collapsed_pastes: Vec::new(),
            show_command_palette: false,
            palette_query: String::new(),
            palette_selected_idx: 0,
            palette_just_opened: false,
            modal_was_open: false,
            show_settings_modal: false,
            goal_input: String::new(),
            show_goal_modal: false,
            preview_screenshot: None,
            last_pause_toggle: None,
            delete_confirm: None,
            tool_results_by_id: Arc::new(HashMap::new()),
            diff_version: 0,
            cached_sbs_diff: None,
            image_textures: HashMap::new(),
            markdown_cache: CommonMarkCache::default(),
            highlighter: SyntaxHighlighter::default(),
            usage_chart_cache: None,
            usage_chart: crate::widgets::usage_chart::UsageSeries::default(),
            toasts: Vec::new(),
            reduced_context_alert: ReducedContextAlert::default(),
            clipboard: arboard::Clipboard::new().ok(),
        };
        s.refresh_workspace_files();
        s
    }

    /// Returns the cached per-step telemetry series for the current session, rebuilding it
    /// only when the session or its event tail changed (the projection is O(events)).
    pub fn usage_series_cached(&mut self) -> &crate::widgets::usage_chart::UsageSeries {
        let sid = self
            .active_session
            .as_ref()
            .map_or(String::new(), |s| s.id.clone());
        let len = self.events.len();
        let last_seq = self.events.last().map_or(0, |e| e.seq);
        let stale = !matches!(&self.usage_chart_cache, Some((s, l, seq)) if *s == sid && *l == len && *seq == last_seq);
        if stale {
            self.usage_chart = crate::widgets::usage_chart::usage_series(&self.events);
            self.usage_chart_cache = Some((sid, len, last_seq));
        }
        &self.usage_chart
    }

    pub fn send_cmd(&self, cmd: UiCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    /// Sends `TogglePause` at most once per debounce window: `key_pressed` also fires on
    /// key-repeat, and holding F6 must not machine-gun the pause state.
    pub fn toggle_pause_debounced(&mut self) {
        if self
            .last_pause_toggle
            .is_none_or(|t| t.elapsed() >= Duration::from_millis(400))
        {
            self.last_pause_toggle = Some(Instant::now());
            self.send_cmd(UiCommand::TogglePause);
        }
    }

    /// Reverting overwrites or deletes a file with no undo: it takes a second click.
    pub fn confirm_revert_file(&mut self, path: PathBuf, created_in_session: bool) {
        let key = format!("revert:{}", path.display());
        let armed = self
            .delete_confirm
            .as_ref()
            .is_some_and(|(id, at)| *id == key && at.elapsed() < Duration::from_secs(3));
        if armed {
            self.delete_confirm = None;
            self.send_cmd(UiCommand::RevertFile { path });
        } else {
            self.delete_confirm = Some((key, Instant::now()));
            self.push_toast(
                if created_in_session {
                    "Ce fichier a été créé pendant la session : cliquer à nouveau pour le SUPPRIMER."
                } else {
                    "Cliquer à nouveau pour annuler toutes les modifications de ce fichier."
                },
                created_in_session,
            );
        }
    }

    /// Arms the trash icon for `session_id`; a second click within the window deletes.
    pub fn confirm_delete_session(&mut self, session_id: &str) {
        let armed = self
            .delete_confirm
            .as_ref()
            .is_some_and(|(id, at)| id == session_id && at.elapsed() < Duration::from_secs(3));
        if armed {
            self.delete_confirm = None;
            self.send_cmd(UiCommand::DeleteSession {
                session_id: session_id.to_owned(),
            });
        } else {
            self.delete_confirm = Some((session_id.to_owned(), Instant::now()));
            self.push_toast(
                "Cliquer à nouveau sur la corbeille pour confirmer la suppression.",
                false,
            );
        }
    }

    /// Opens the native Windows folder picker on a background thread so the UI never freezes.
    pub fn pick_workspace_folder_async(&self) {
        let tx = self.cmd_tx.clone();
        let start_dir = self.workspace.clone();
        std::thread::spawn(move || {
            if let Some(folder) = rfd::FileDialog::new()
                .set_title("Ouvrir un répertoire de projet")
                .set_directory(&start_dir)
                .pick_folder()
            {
                let _ = tx.send(UiCommand::OpenWorkspace(folder));
            }
        });
    }

    /// Opens the native GGUF model file picker on a background thread so the UI never freezes.
    pub fn pick_gguf_model_async(&self) {
        let tx = self.gguf_pick_tx.clone();
        let start_dir = self
            .settings_draft
            .llama
            .model_path
            .parent()
            .map(Path::to_path_buf);
        std::thread::spawn(move || {
            let mut dialog = rfd::FileDialog::new()
                .set_title("Sélectionner un modèle GGUF")
                .add_filter("GGUF", &["gguf"]);
            if let Some(dir) = start_dir
                && dir.is_dir()
            {
                dialog = dialog.set_directory(&dir);
            }
            if let Some(file) = dialog.pick_file() {
                let _ = tx.send(file);
            }
        });
    }

    pub fn copy_to_clipboard(&mut self, text: &str) {
        let ok = self
            .clipboard
            .as_mut()
            .is_some_and(|cb| cb.set_text(text.to_owned()).is_ok());
        if ok {
            self.push_toast("Copié dans le presse-papiers", false);
        } else {
            self.push_toast("Impossible d'accéder au presse-papiers", true);
        }
    }

    /// Loads and caches a PNG screenshot as an `egui::TextureHandle` (decoded once per path).
    pub fn get_or_load_texture(
        &mut self,
        ctx: &egui::Context,
        path: &Path,
    ) -> Option<(egui::TextureId, egui::Vec2)> {
        // Evict everything past a sane budget: each decoded screenshot is a full RGBA image.
        if self.image_textures.len() > 24 {
            self.image_textures.clear();
        }
        if !self.image_textures.contains_key(path) {
            let loaded = image::open(path).ok().map(|dyn_img| {
                let rgba = dyn_img.to_rgba8();
                let size = [rgba.width() as usize, rgba.height() as usize];
                let color_image = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
                ctx.load_texture(
                    format!("screenshot:{}", path.display()),
                    color_image,
                    egui::TextureOptions::LINEAR,
                )
            });
            self.image_textures.insert(path.to_path_buf(), loaded);
        }
        self.image_textures
            .get(path)
            .and_then(|opt| opt.as_ref())
            .map(|h| (h.id(), h.resolution_vec2()))
    }

    pub fn push_toast(&mut self, msg: impl Into<String>, is_error: bool) {
        self.toasts.push(ToastItem {
            message: msg.into(),
            is_error,
            created_at: Instant::now(),
        });
        if self.toasts.len() > 5 {
            self.toasts.remove(0);
        }
    }

    pub fn drain_updates(&mut self) {
        self.toasts.retain(|t| t.created_at.elapsed().as_secs() < 5);

        while let Ok((gen_id, entries)) = self.file_scan_rx.try_recv() {
            if gen_id == self.file_scan_gen {
                self.workspace_files = entries;
            }
        }
        while let Ok(model_path) = self.gguf_pick_rx.try_recv() {
            self.settings_draft.llama.model_path = model_path;
        }

        while let Ok(upd) = self.update_rx.try_recv() {
            match upd {
                AgentUpdate::Stream(delta) => match delta {
                    StreamDelta::TurnStarted { .. } => {
                        self.live_reasoning.clear();
                        self.live_content.clear();
                        self.live_tools.clear();
                        self.live_started_at = Some(Instant::now());
                        self.prefill_progress = None;
                        self.busy = true;
                        if self.stick_to_bottom {
                            self.scroll_to_bottom_requested = true;
                        }
                    }
                    StreamDelta::Reasoning(r) => {
                        self.prefill_progress = None;
                        self.live_reasoning.push_str(&r);
                    }
                    StreamDelta::Content(c) => {
                        self.prefill_progress = None;
                        self.live_content.push_str(&c);
                    }
                    StreamDelta::ToolCallStarted { index, id, name } => {
                        self.prefill_progress = None;
                        self.live_tools.insert(
                            index,
                            LiveToolBuffer {
                                id,
                                name,
                                args: String::new(),
                            },
                        );
                    }
                    StreamDelta::ToolCallArgsDelta { index, chunk } => {
                        if let Some(tb) = self.live_tools.get_mut(&index) {
                            tb.args.push_str(&chunk);
                        }
                    }
                    StreamDelta::LiveEditPreview { .. } => {}
                    StreamDelta::StepFinished { .. } => {}
                },
                AgentUpdate::EventAppended(ev) => {
                    // Only the visible session's events belong to the timeline: a delegated
                    // subagent asking for approval appends to its own child session.
                    if self
                        .active_session
                        .as_ref()
                        .is_some_and(|s| s.id != ev.session_id)
                    {
                        continue;
                    }
                    if matches!(ev.payload, EventPayload::AssistantMessage { .. }) {
                        self.live_reasoning.clear();
                        self.live_content.clear();
                        self.live_tools.clear();
                        self.live_started_at = None;
                        self.prefill_progress = None;
                    }
                    if let EventPayload::ToolResult(ref tr) = ev.payload {
                        Arc::make_mut(&mut self.tool_results_by_id)
                            .insert(tr.tool_call_id.clone(), tr.clone());
                        if matches!(
                            tr.tool_name.as_str(),
                            "write_file" | "edit_file" | "apply_patch" | "shell"
                        ) {
                            self.refresh_workspace_files_debounced();
                        }
                    }
                    self.events.push(Arc::new(ev));
                    if self.stick_to_bottom {
                        self.scroll_to_bottom_requested = true;
                    }
                }
                AgentUpdate::SessionLoaded {
                    session,
                    events,
                    checkpoints,
                } => {
                    self.workspace = session.workspace_path.clone();
                    self.workspace_path_input = self.workspace.to_string_lossy().into_owned();
                    self.active_session = Some(session);
                    let mut tr_map = HashMap::new();
                    for ev in &events {
                        if let EventPayload::ToolResult(tr) = &ev.payload {
                            tr_map.insert(tr.tool_call_id.clone(), tr.clone());
                        }
                    }
                    self.tool_results_by_id = Arc::new(tr_map);
                    self.events = events.into_iter().map(Arc::new).collect();
                    self.checkpoints = checkpoints;
                    self.diff_version = self.diff_version.wrapping_add(1);
                    self.cached_sbs_diff = None;
                    self.live_reasoning.clear();
                    self.live_content.clear();
                    self.live_tools.clear();
                    self.live_started_at = None;
                    self.prefill_progress = None;
                    self.subagent_progress = None;
                    self.pending_approvals.clear();
                    self.expanded_thinking.clear();
                    self.expanded_tools.clear();
                    self.expanded_compactions.clear();
                    self.memory_dirty = false;
                    self.preview_screenshot = None;
                    self.image_textures.clear();
                    self.markdown_cache = egui_commonmark::CommonMarkCache::default();
                    self.stick_to_bottom = true;
                    self.scroll_to_bottom_requested = true;
                    self.refresh_workspace_files();
                }
                AgentUpdate::SessionsList(list) => self.sessions = list,
                AgentUpdate::CheckpointsList(list) => self.checkpoints = list,
                AgentUpdate::Metrics(m) => {
                    self.metrics = m;
                    if let Some(message) = self
                        .reduced_context_alert
                        .update(self.config.llama.ctx_size, &self.metrics)
                    {
                        self.push_toast(message, true);
                    }
                }
                AgentUpdate::AgentBusy {
                    busy,
                    paused,
                    queued_steer,
                    queued_followup,
                } => {
                    self.busy = busy;
                    self.paused = paused;
                    self.queued_steer = queued_steer;
                    self.queued_followup = queued_followup;
                    if !busy {
                        self.live_started_at = None;
                        self.prefill_progress = None;
                        self.subagent_progress = None;
                    }
                }
                AgentUpdate::ApprovalRequired(req) => {
                    self.pending_approvals.push(req);
                    self.stick_to_bottom = true;
                    self.scroll_to_bottom_requested = true;
                }
                AgentUpdate::ApprovalCleared { request_id } => {
                    self.pending_approvals.retain(|r| r.id != request_id);
                }
                AgentUpdate::DiffsUpdated(diffs) => {
                    self.diffs = diffs;
                    self.diff_version = self.diff_version.wrapping_add(1);
                    self.cached_sbs_diff = None;
                    if self.selected_diff_idx >= self.diffs.len() {
                        self.selected_diff_idx = 0;
                    }
                }
                AgentUpdate::TodosUpdated { todos, criteria } => {
                    self.todos = todos;
                    self.criteria = criteria;
                }
                AgentUpdate::BackgroundJobs(jobs) => self.bg_jobs = jobs,
                AgentUpdate::LlamaLogLine(line) => {
                    if let Some(p) = parse_llama_prefill_line(&line) {
                        self.prefill_progress = Some(p);
                    }
                    self.llama_logs.push_back(line);
                    while self.llama_logs.len() > 400 {
                        self.llama_logs.pop_front();
                    }
                }
                AgentUpdate::MemoryLoaded(mem) => {
                    if !self.memory_dirty {
                        self.memory_draft = mem;
                    }
                }
                AgentUpdate::ProjectTrustPrompt {
                    workspace,
                    fingerprint,
                } => {
                    self.trust_prompt = Some((workspace, fingerprint));
                }
                AgentUpdate::ConfigSynced(cfg) => {
                    self.config = cfg;
                }
                AgentUpdate::SubagentProgress(p) => {
                    self.subagent_progress = p;
                }
                AgentUpdate::Toast { message, is_error } => {
                    self.push_toast(message, is_error);
                }
            }
        }
    }

    /// Debounced async workspace refresh used after mutating tool bursts.
    pub fn refresh_workspace_files_debounced(&mut self) {
        if self.last_file_scan.elapsed() < Duration::from_millis(600) {
            return;
        }
        self.refresh_workspace_files();
    }

    /// Scans workspace files (respecting `.gitignore`) and Git status markers on a background thread.
    pub fn refresh_workspace_files(&mut self) {
        self.last_file_scan = Instant::now();
        self.file_scan_gen = self.file_scan_gen.wrapping_add(1);
        let gen_id = self.file_scan_gen;
        let ws = self.workspace.clone();
        let tx = self.file_scan_tx.clone();
        std::thread::spawn(move || {
            let entries = scan_workspace_files_blocking(&ws);
            let _ = tx.send((gen_id, entries));
        });
    }

    /// Expands collapsed paste tokens and sends composer text using the right lane.
    pub fn submit_composer(&mut self, force_queue: bool, interrupt: bool) {
        let mut text = self.composer_input.trim().to_owned();
        if text.is_empty() {
            return;
        }
        let pastes = std::mem::take(&mut self.collapsed_pastes);
        for paste in pastes {
            if text.contains(&paste.label) {
                text = text.replace(&paste.label, &paste.full_text);
            } else {
                // The chip was edited: re-sending its literal text would hide the loss.
                self.push_toast(
                    format!(
                        "Marqueur {} modifié — le contenu collé n'a pas été réinséré.",
                        paste.label
                    ),
                    true,
                );
            }
        }
        self.composer_input.clear();

        if self.try_handle_slash_command(&text).is_some() {
            return;
        }

        if interrupt {
            self.send_cmd(UiCommand::InterruptAndSend { text });
        } else if self.busy && force_queue {
            self.send_cmd(UiCommand::QueueFollowUp { text });
        } else if self.busy {
            self.send_cmd(UiCommand::Steer { text });
        } else {
            self.send_cmd(UiCommand::SendPrompt { text });
        }
        self.stick_to_bottom = true;
        self.scroll_to_bottom_requested = true;
    }

    fn try_handle_slash_command(&mut self, raw: &str) -> Option<()> {
        let trimmed = raw.trim();
        if !trimmed.starts_with('/') {
            return None;
        }
        let mut parts = trimmed.splitn(2, ' ');
        let cmd = parts.next().unwrap_or("");
        let arg = parts.next().unwrap_or("").trim();

        match cmd {
            "/open" => {
                if arg.is_empty() {
                    self.pick_workspace_folder_async();
                } else {
                    self.send_cmd(UiCommand::OpenWorkspace(PathBuf::from(arg)));
                }
                Some(())
            }
            "/compact" => {
                self.send_cmd(UiCommand::CompactNow);
                Some(())
            }
            "/microcompact" => {
                self.send_cmd(UiCommand::MicrocompactNow);
                Some(())
            }
            "/clear" | "/new" => {
                self.send_cmd(UiCommand::NewSession);
                Some(())
            }
            "/branch" | "/fork" => {
                let leaf = self.events.last().map_or(0, |e| e.seq);
                let title = (!arg.is_empty()).then(|| arg.to_owned());
                self.send_cmd(UiCommand::ForkSession {
                    from_seq: leaf,
                    title,
                });
                Some(())
            }
            "/context" => {
                self.show_right_panel = true;
                self.right_tab = RightTab::Context;
                Some(())
            }
            "/memory" => {
                self.show_right_panel = true;
                self.right_tab = RightTab::TasksMemory;
                Some(())
            }
            "/llama" => {
                self.settings_draft = self.config.clone();
                self.show_settings_modal = true;
                Some(())
            }
            "/goal" => {
                if arg.is_empty() {
                    self.show_goal_modal = true;
                } else {
                    self.send_cmd(UiCommand::StartGoal {
                        objective: arg.to_owned(),
                        max_rounds: 20,
                    });
                }
                Some(())
            }
            "/review" => {
                let focus = (!arg.is_empty()).then(|| arg.to_owned());
                self.send_cmd(UiCommand::RunCodeReview { focus });
                Some(())
            }
            "/rewind" => {
                // Opening the Checkpoints tab forces a deliberate choice of checkpoint and
                // restore mode instead of a Both-restore fired from one keystroke.
                self.show_left_panel = true;
                self.left_tab = LeftTab::Checkpoints;
                self.push_toast(
                    "Choisissez le checkpoint et le mode de restauration dans l'onglet Checkpoints.",
                    false,
                );
                Some(())
            }
            other => {
                // A typo like `/compac` must not silently become a model prompt.
                self.push_toast(
                    format!("Commande inconnue : {other} (Ctrl+K pour la liste)"),
                    true,
                );
                self.composer_input = raw.to_owned();
                Some(())
            }
        }
    }
}

fn scan_workspace_files_blocking(workspace: &Path) -> Vec<WorkspaceFileEntry> {
    let git_map = read_git_status_map(workspace);
    let mut entries = Vec::new();
    let walker = ignore::WalkBuilder::new(workspace)
        .hidden(true)
        .git_ignore(true)
        .git_global(true)
        .max_depth(Some(6))
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            if e.file_type().is_some_and(|ft| ft.is_dir())
                && let Some(name) = e.file_name().to_str()
            {
                return !matches!(
                    name,
                    "target" | "node_modules" | ".git" | ".rust-harness" | ".venv" | "__pycache__"
                );
            }
            true
        })
        .build();

    for entry in walker.flatten() {
        if entry.depth() == 0 {
            continue;
        }
        let path = entry.path();
        if let Ok(rel) = path.strip_prefix(workspace) {
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            if rel_str.starts_with(".rust-harness/") {
                continue;
            }
            let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
            let git_status = git_map.get(&rel_str).cloned();
            entries.push(WorkspaceFileEntry {
                rel_path: rel_str,
                is_dir,
                git_status,
            });
        }
        if entries.len() >= 1_500 {
            break;
        }
    }
    entries.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    entries
}

/// Upper bound for the `git status` call behind the Files tab badges: a huge repository, a
/// stuck filesystem or a credential prompt must never pin the scanner thread forever.
const GIT_STATUS_TIMEOUT: Duration = Duration::from_secs(10);

fn read_git_status_map(workspace: &Path) -> HashMap<String, String> {
    let mut cmd = Command::new("git");
    // quotePath=false: git would otherwise C-escape every accented file name and the status
    // badges would never match the walker's UTF-8 paths.
    cmd.args(["-c", "core.quotePath=false", "status", "--porcelain"])
        .current_dir(workspace);
    match run_with_timeout(cmd, GIT_STATUS_TIMEOUT) {
        Some(stdout) => parse_git_status_porcelain(&stdout),
        None => HashMap::new(),
    }
}

/// Runs `cmd` and returns its stdout when it exits successfully before `timeout`; the child is
/// killed on timeout. stdout is drained on its own thread so a full pipe cannot block the wait.
fn run_with_timeout(mut cmd: Command, timeout: Duration) -> Option<Vec<u8>> {
    use std::io::Read;
    use std::process::Stdio;
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn().ok()?;
    let mut stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout.read_to_end(&mut buf);
        buf
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };
    let out = reader.join().ok()?;
    status.success().then_some(out)
}

fn parse_git_status_porcelain(stdout: &[u8]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let text = String::from_utf8_lossy(stdout);
    for line in text.lines() {
        if let (Some(st), Some(rest)) = (line.get(..2), line.get(3..)) {
            let status = st.trim().to_owned();
            let raw_path = rest.split(" -> ").last().unwrap_or(rest);
            let path = raw_path.trim().trim_matches('"').replace('\\', "/");
            if !status.is_empty() && !path.is_empty() {
                map.insert(path, status);
            }
        }
    }
    map
}

/// Parses `robigusd` log prefill progress lines (`prompt processing, n_tokens = 4096, progress = 0.67, t = 76.54 s / 63.85 tokens per second`).
pub fn parse_llama_prefill_line(line: &str) -> Option<(f32, usize, f32)> {
    if !line.contains("prompt processing,") {
        return None;
    }
    let n_tokens = line
        .split("n_tokens =")
        .nth(1)?
        .split(',')
        .next()?
        .trim()
        .parse::<usize>()
        .ok()?;
    let progress = line
        .split("progress =")
        .nth(1)?
        .split(',')
        .next()?
        .trim()
        .parse::<f32>()
        .ok()?;
    let tps = line
        .split('/')
        .nth(1)?
        .split_whitespace()
        .next()?
        .trim()
        .parse::<f32>()
        .ok()?;
    Some((progress.clamp(0.0, 1.0), n_tokens, tps))
}

fn software_render_id() -> egui::Id {
    egui::Id::unique("rust_harness_software_render")
}

/// Records, in the egui context, whether the CPU software renderer (WARP) is in use.
pub fn set_software_render(ctx: &egui::Context, on: bool) {
    ctx.data_mut(|d| d.insert_temp(software_render_id(), on));
}

/// True when frames are rendered by the CPU software renderer (WARP): animations are skipped.
#[must_use]
pub fn software_render(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(software_render_id()))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llama_prefill_progress_lines() {
        let line = "25.00.673.697 I slot print_timing: id  0 | task 13542 | prompt processing, n_tokens =  4087, progress = 0.67, t =  76.54 s / 63.85 tokens per second";
        let (prog, tok, tps) = parse_llama_prefill_line(line).expect("parsed prefill");
        assert!((prog - 0.67).abs() < 0.001);
        assert_eq!(tok, 4087);
        assert!((tps - 63.85).abs() < 0.01);
        assert!(parse_llama_prefill_line("normal server log").is_none());
    }

    #[test]
    fn reduced_context_alert_fires_once_and_rearms_after_recovery() {
        let mut metrics = LlamaMetrics {
            server_state: LlamaServerState::Healthy { managed: true },
            context_max_tokens: 6_144,
            ..LlamaMetrics::default()
        };
        let mut alert = ReducedContextAlert::default();
        let message = alert.update(131_072, &metrics).expect("first alert");
        assert!(message.contains("6k au lieu de 131k"), "{message}");
        assert!(alert.update(131_072, &metrics).is_none());

        // A failed probe must not announce the same shortfall again.
        metrics.server_state = LlamaServerState::Error("probe".to_owned());
        assert!(alert.update(131_072, &metrics).is_none());
        metrics.server_state = LlamaServerState::Healthy { managed: true };
        assert!(alert.update(131_072, &metrics).is_none());

        metrics.context_max_tokens = 131_072;
        assert!(alert.update(131_072, &metrics).is_none());
        metrics.context_max_tokens = 6_144;
        assert!(alert.update(131_072, &metrics).is_some());
    }

    #[test]
    fn run_with_timeout_kills_hung_command() {
        #[cfg(windows)]
        let cmd = {
            let mut c = Command::new("powershell.exe");
            c.args(["-NoProfile", "-Command", "Start-Sleep -Seconds 10"]);
            c
        };
        #[cfg(not(windows))]
        let cmd = {
            let mut c = Command::new("sleep");
            c.arg("10");
            c
        };
        let started = Instant::now();
        assert!(run_with_timeout(cmd, Duration::from_millis(150)).is_none());
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "timed-out child took too long to abort: {:?}",
            started.elapsed()
        );
    }
}
