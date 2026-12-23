use serde::{Deserialize, Serialize};

/// Lifecycle state of the managed or external `llama-server` process.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LlamaServerState {
    #[default]
    Stopped,
    Starting {
        message: String,
    },
    Healthy {
        managed: bool,
    },
    Error(String),
}

/// Capabilities probed from `GET /props` on `llama-server`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlamaProps {
    pub model_alias: String,
    pub n_ctx: u32,
    pub supports_enable_thinking: bool,
    pub reasoning_effort_levels: Vec<String>,
}

/// Breakdown of current prompt tokens for the context inspector.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextBreakdown {
    pub system_tokens: usize,
    pub agents_tokens: usize,
    /// `<project-memory>` section of Node 0 (MEMORY.md) — counted separately but always part
    /// of the prompt, so the compaction thresholds see its full size.
    pub memory_tokens: usize,
    pub skills_tokens: usize,
    pub conversation_tokens: usize,
    pub tool_results_tokens: usize,
}

impl ContextBreakdown {
    #[must_use]
    pub fn total(&self) -> usize {
        self.system_tokens
            + self.agents_tokens
            + self.memory_tokens
            + self.skills_tokens
            + self.conversation_tokens
            + self.tool_results_tokens
    }
}

/// Live telemetry metrics displayed in the top bar and context inspector.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LlamaMetrics {
    pub server_state: LlamaServerState,
    pub props: Option<LlamaProps>,
    pub prompt_tok_s: f32,
    pub gen_tok_s: f32,
    pub kv_cache_hit_ratio: f32,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    pub active_slots: u32,
    pub context_used_tokens: usize,
    pub context_max_tokens: usize,
    pub breakdown: ContextBreakdown,
    pub gen_history_tok_s: Vec<f32>,
    pub compaction_count: u32,
    pub last_compaction_saved_tokens: usize,
    pub microcompacted: bool,
    pub auto_compact_enabled: bool,
    pub microcompact_threshold_pct: u8,
    pub auto_compact_threshold_pct: u8,
    pub using_exact_prompt_tokens: bool,
    /// Cumulative robigusd counter at the previous status poll, used to derive
    /// the per-second generation rate from deltas.
    #[serde(default)]
    pub prev_tokens_generated_total: u64,
    #[serde(default)]
    pub prev_poll_ms: u64,
}
