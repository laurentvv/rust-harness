use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;

/// Structural surface operation used to project the event log into LLM messages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SurfaceOp {
    Append,
    Replace { start_seq: i64, end_seq: i64 },
    MetadataOnly,
}

/// Token & timing usage reported for a single model completion step.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TokenUsage {
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    pub reasoning_tokens: u32,
    pub prompt_tok_s: Option<f32>,
    pub gen_tok_s: Option<f32>,
    pub duration_ms: u64,
}

/// Normalized completion stop reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    #[default]
    Stop,
    ToolCalls,
    Length,
    Cancelled,
    RepetitionAborted,
    PreflightAborted,
    Error,
}

/// A tool invocation emitted by the model.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolCallRecord {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    /// Raw JSON string if parsing failed or arguments were salvaged.
    pub raw_arguments: Option<String>,
}

/// Result of executing a tool call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolResultRecord {
    pub tool_call_id: String,
    pub tool_name: String,
    pub ok: bool,
    /// Canonical deterministic content included in model history (KV-cache safe).
    pub content: String,
    /// Optional structured diff preview for UI display.
    pub diff_preview: Option<String>,
    /// Optional path to full spilled output on disk.
    pub spill_path: Option<PathBuf>,
    /// Optional path to a captured PNG screenshot rendered inline in the chat timeline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot_path: Option<PathBuf>,
    pub duration_ms: u64,
}

/// Approval decision returned by the user or active policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    AllowOnce,
    AllowSession,
    Reject,
}

/// Pending approval request sent from engine to UI.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ApprovalRequest {
    pub id: String,
    pub tool_name: String,
    pub summary: String,
    pub detail: String,
    pub path: Option<PathBuf>,
}

/// Event persisted in the append-only SQLite EventStore.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionEvent {
    pub session_id: String,
    pub seq: i64,
    pub parent_seq: Option<i64>,
    pub timestamp: DateTime<Utc>,
    pub surface_op: SurfaceOp,
    pub payload: EventPayload,
}

/// Typed event payloads forming the single source of truth for sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventPayload {
    // Events are stored for good: every field a later version may add, and every field that
    // has a natural neutral value, defaults on read so rows written by older binaries keep
    // loading instead of failing the whole session.
    UserMessage {
        text: String,
        #[serde(default)]
        hidden: bool,
    },
    AssistantMessage {
        #[serde(default)]
        reasoning: String,
        #[serde(default)]
        content: String,
        #[serde(default)]
        tool_calls: Vec<ToolCallRecord>,
        #[serde(default)]
        finish_reason: FinishReason,
        #[serde(default)]
        usage: TokenUsage,
    },
    ToolResult(ToolResultRecord),
    CompactionPrune {
        #[serde(default)]
        cleared_tool_results: usize,
        #[serde(default)]
        estimated_tokens_saved: usize,
    },
    CompactionSummary {
        summary: String,
        #[serde(default)]
        read_files: Vec<String>,
        #[serde(default)]
        modified_files: Vec<String>,
    },
    CheckpointCreated {
        #[serde(default)]
        checkpoint_id: i64,
        label: String,
        #[serde(default)]
        files: Vec<PathBuf>,
    },
    ApprovalAsked {
        request: ApprovalRequest,
    },
    ApprovalDecided {
        request_id: String,
        decision: ApprovalDecision,
    },
    GuardTriggered {
        guard: String,
        #[serde(default)]
        detail: String,
    },
    GoalStatus {
        active: bool,
        objective: String,
        #[serde(default)]
        round: u32,
        #[serde(default)]
        max_rounds: u32,
        #[serde(default)]
        note: String,
    },
    SystemNote {
        text: String,
        #[serde(default)]
        is_error: bool,
    },
}

/// Incremental deltas streamed during an active generation turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StreamDelta {
    TurnStarted {
        turn_id: String,
    },
    Reasoning(String),
    Content(String),
    ToolCallStarted {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgsDelta {
        index: usize,
        chunk: String,
    },
    LiveEditPreview {
        path: PathBuf,
        diff: String,
    },
    StepFinished {
        finish_reason: FinishReason,
        usage: TokenUsage,
    },
}

/// Metadata summarizing a persisted session for the left sidebar tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionInfo {
    pub id: String,
    pub parent_id: Option<String>,
    pub workspace_path: PathBuf,
    pub title: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub active_leaf_seq: i64,
    pub event_count: i64,
}

/// Metadata summarizing a rewindable workspace/conversation checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointInfo {
    pub id: i64,
    pub session_id: String,
    pub turn_seq: i64,
    pub label: String,
    pub file_paths: Vec<PathBuf>,
    pub created_at: DateTime<Utc>,
}

/// Three-way rewind mode inspired by ZCode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewindMode {
    Conversation,
    Workspace,
    Both,
}

/// Todo item tracked via `session_metadata`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoItem {
    pub id: String,
    pub content: String,
    pub status: TodoStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    #[default]
    Pending,
    InProgress,
    Completed,
}

/// Acceptance criterion tracked via `session_metadata`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CriterionItem {
    pub id: String,
    pub description: String,
    pub met: bool,
}

/// Summary of a file modified during the active session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffFileSummary {
    pub path: PathBuf,
    pub added_lines: usize,
    pub removed_lines: usize,
    pub unified_diff: String,
    pub before_content: Option<String>,
    pub after_content: Option<String>,
}

/// Background shell job status displayed in the right inspector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundJobInfo {
    pub id: String,
    pub command: String,
    pub running: bool,
    pub exit_code: Option<i32>,
    pub tail_output: String,
    pub started_at: DateTime<Utc>,
}
