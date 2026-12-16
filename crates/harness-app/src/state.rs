use crate::theme::SyntaxHighlighter;
use egui_commonmark::CommonMarkCache;
use harness_protocol::{
    AgentUpdate, AppConfig, ApprovalRequest, BackgroundJobInfo, CheckpointInfo, CriterionItem,
    DiffFileSummary, EventPayload, LlamaMetrics, SessionEvent, SessionInfo, StreamDelta, TodoItem,
    UiCommand,
};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use tokio::sync::mpsc;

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
    pub events: Vec<SessionEvent>,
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
    pub queued_followup: usize,
    pub live_reasoning: String,
    pub live_content: String,
    pub live_tools: BTreeMap<usize, LiveToolBuffer>,
    pub live_started_at: Option<Instant>,
    pub prefill_progress: Option<(f32, usize, f32)>,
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
    pub stick_to_bottom: bool,
    pub scroll_to_bottom_requested: bool,

    // Composer & Popups
    pub composer_input: String,
    pub collapsed_pastes: Vec<CollapsedPaste>,
    pub show_command_palette: bool,
    pub palette_query: String,
    pub show_settings_modal: bool,
    pub settings_draft: AppConfig,
    pub goal_input: String,
    pub show_goal_modal: bool,

    // Caching & Rendering helpers
    pub markdown_cache: CommonMarkCache,
    pub highlighter: SyntaxHighlighter,
    pub toasts: Vec<ToastItem>,
    pub clipboard: Option<arboard::Clipboard>,
}

impl UiState {
    pub fn new(
        workspace: PathBuf,
        config: AppConfig,
        cmd_tx: mpsc::UnboundedSender<UiCommand>,
        update_rx: mpsc::UnboundedReceiver<AgentUpdate>,
    ) -> Self {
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
            queued_followup: 0,
            live_reasoning: String::new(),
            live_content: String::new(),
            live_tools: BTreeMap::new(),
            live_started_at: None,
            prefill_progress: None,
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
            last_file_scan: Instant::now(),
            stick_to_bottom: true,
            scroll_to_bottom_requested: true,
            composer_input: String::new(),
            collapsed_pastes: Vec::new(),
            show_command_palette: false,
            palette_query: String::new(),
            show_settings_modal: false,
            goal_input: String::new(),
            show_goal_modal: false,
            markdown_cache: CommonMarkCache::default(),
            highlighter: SyntaxHighlighter::default(),
            toasts: Vec::new(),
            clipboard: arboard::Clipboard::new().ok(),
        };
        s.refresh_workspace_files();
        s
    }

    pub fn send_cmd(&self, cmd: UiCommand) {
        let _ = self.cmd_tx.send(cmd);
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

    pub fn copy_to_clipboard(&mut self, text: &str) {
        if let Some(cb) = &mut self.clipboard {
            let _ = cb.set_text(text.to_owned());
        }
        self.push_toast("Copié dans le presse-papiers", false);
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
                        if self.stick_to_bottom {
                            self.scroll_to_bottom_requested = true;
                        }
                    }
                    StreamDelta::Content(c) => {
                        self.prefill_progress = None;
                        self.live_content.push_str(&c);
                        if self.stick_to_bottom {
                            self.scroll_to_bottom_requested = true;
                        }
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
                    if matches!(ev.payload, EventPayload::AssistantMessage { .. }) {
                        self.live_reasoning.clear();
                        self.live_content.clear();
                        self.live_tools.clear();
                        self.live_started_at = None;
                        self.prefill_progress = None;
                    }
                    if let EventPayload::ToolResult(ref tr) = ev.payload
                        && matches!(
                            tr.tool_name.as_str(),
                            "write_file" | "edit_file" | "apply_patch" | "shell"
                        )
                    {
                        self.refresh_workspace_files();
                    }
                    self.events.push(ev);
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
                    self.events = events;
                    self.checkpoints = checkpoints;
                    self.live_reasoning.clear();
                    self.live_content.clear();
                    self.live_tools.clear();
                    self.prefill_progress = None;
                    self.scroll_to_bottom_requested = true;
                    self.refresh_workspace_files();
                }
                AgentUpdate::SessionsList(list) => self.sessions = list,
                AgentUpdate::CheckpointsList(list) => self.checkpoints = list,
                AgentUpdate::Metrics(m) => self.metrics = m,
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
                AgentUpdate::Toast { message, is_error } => {
                    self.push_toast(message, is_error);
                }
            }
        }
    }

    /// Scans workspace files (respecting `.gitignore`) and Git status markers.
    pub fn refresh_workspace_files(&mut self) {
        self.last_file_scan = Instant::now();
        let git_map = read_git_status_map(&self.workspace);
        let mut entries = Vec::new();
        let walker = ignore::WalkBuilder::new(&self.workspace)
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
                        "target"
                            | "node_modules"
                            | ".git"
                            | ".rust-harness"
                            | ".venv"
                            | "__pycache__"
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
            if let Ok(rel) = path.strip_prefix(&self.workspace) {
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
        self.workspace_files = entries;
    }

    /// Expands collapsed paste tokens and sends composer text using the right lane.
    pub fn submit_composer(&mut self, force_queue: bool, interrupt: bool) {
        let mut text = self.composer_input.trim().to_owned();
        if text.is_empty() {
            return;
        }
        for paste in self.collapsed_pastes.drain(..) {
            text = text.replace(&paste.label, &paste.full_text);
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
            "/rewind" => {
                if let Some(cp) = self.checkpoints.first() {
                    self.send_cmd(UiCommand::Rewind {
                        checkpoint_id: cp.id,
                        mode: harness_protocol::RewindMode::Both,
                    });
                } else {
                    self.push_toast("Aucun checkpoint disponible.", true);
                }
                Some(())
            }
            _ => None,
        }
    }
}

fn read_git_status_map(workspace: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut cmd = Command::new("git");
    cmd.args(["status", "--porcelain"]).current_dir(workspace);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let Ok(out) = cmd.output() else {
        return map;
    };
    if !out.status.success() {
        return map;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        if line.len() >= 4 {
            let status = line[..2].trim().to_owned();
            let path = line[3..].trim().trim_matches('"').replace('\\', "/");
            if !status.is_empty() {
                map.insert(path, status);
            }
        }
    }
    map
}

/// Parses `llama-server` stderr prefill progress lines (`prompt processing, n_tokens = 4096, progress = 0.67, t = 76.54 s / 63.85 tokens per second`).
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
}
