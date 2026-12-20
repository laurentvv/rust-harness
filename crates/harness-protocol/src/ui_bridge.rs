use crate::config::{AppConfig, ApprovalMode, ReasoningEffort};
use crate::events::{
    ApprovalDecision, ApprovalRequest, BackgroundJobInfo, CheckpointInfo, CriterionItem,
    DiffFileSummary, RewindMode, SessionEvent, SessionInfo, StreamDelta, TodoItem,
};
use crate::telemetry::LlamaMetrics;
use std::path::PathBuf;

/// Commands sent from the `egui` UI thread to the background `tokio` engine.
#[derive(Debug, Clone)]
pub enum UiCommand {
    SendPrompt {
        text: String,
    },
    Steer {
        text: String,
    },
    /// Edits (Some) or deletes (None) the last real user message: the history
    /// rewinds to just before it (branch model) and, for an edit, the turn
    /// re-runs with the new text. A running turn is preempted first.
    EditLastPrompt {
        text: Option<String>,
    },
    /// Delivers the oldest queued steer immediately (preempts the running turn).
    ForceSteer,
    /// Drops every queued steer and follow-up.
    ClearSteers,
    QueueFollowUp {
        text: String,
    },
    InterruptAndSend {
        text: String,
    },
    TogglePause,
    StopTurn,
    ResolveApproval {
        request_id: String,
        decision: ApprovalDecision,
    },
    CompactNow,
    MicrocompactNow,
    SetAutoCompactEnabled(bool),
    Rewind {
        checkpoint_id: i64,
        mode: RewindMode,
    },
    RevertFile {
        path: PathBuf,
    },
    NewSession,
    SwitchSession {
        session_id: String,
    },
    ForkSession {
        from_seq: i64,
        title: Option<String>,
    },
    DeleteSession {
        session_id: String,
    },
    SetReasoningEffort(ReasoningEffort),
    SetApprovalMode(ApprovalMode),
    LlamaStart,
    LlamaStop,
    LlamaRestart,
    UpdateConfig(Box<AppConfig>),
    TrustProject {
        workspace: PathBuf,
        fingerprint: String,
    },
    StartGoal {
        objective: String,
        max_rounds: u32,
    },
    StopGoal,
    /// Creates a brand-new isolated review session (fresh context/memory) and runs an automated code review.
    RunCodeReview {
        focus: Option<String>,
    },
    KillBackgroundJob {
        job_id: String,
    },
    SaveMemory {
        content: String,
    },
    OpenWorkspace(PathBuf),
    Shutdown,
}

/// Updates pushed from the background `tokio` engine to the `egui` UI.
#[derive(Debug, Clone)]
pub enum AgentUpdate {
    Stream(StreamDelta),
    EventAppended(SessionEvent),
    SessionLoaded {
        session: SessionInfo,
        events: Vec<SessionEvent>,
        checkpoints: Vec<CheckpointInfo>,
    },
    SessionsList(Vec<SessionInfo>),
    CheckpointsList(Vec<CheckpointInfo>),
    Metrics(LlamaMetrics),
    AgentBusy {
        busy: bool,
        paused: bool,
        queued_steer: usize,
        queued_followup: usize,
    },
    ApprovalRequired(ApprovalRequest),
    ApprovalCleared {
        request_id: String,
    },
    DiffsUpdated(Vec<DiffFileSummary>),
    TodosUpdated {
        todos: Vec<TodoItem>,
        criteria: Vec<CriterionItem>,
    },
    BackgroundJobs(Vec<BackgroundJobInfo>),
    LlamaLogLine(String),
    MemoryLoaded(String),
    ProjectTrustPrompt {
        workspace: PathBuf,
        fingerprint: String,
    },
    ConfigSynced(AppConfig),
    /// Live status banner while a delegated child subagent is executing (`None` when idle).
    SubagentProgress(Option<String>),
    Toast {
        message: String,
        is_error: bool,
    },
}
