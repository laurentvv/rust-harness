//! Core agent runtime: SQLite WAL EventStore, KV-cache-safe prompt & compaction,
//! local-LLM streaming guards, hooks, project memory, and 2-phase tool scheduler.

pub mod compaction;
pub mod engine;
pub mod guards;
pub mod hooks;
pub mod memory;
pub mod prompt;
pub mod store;

pub use engine::{AgentEngine, AgentHandle, PendingApprovalMap};
pub use guards::{
    AutoRetryPatterns, MidStreamPreflight, OVERTHINK_MARKERS, OverthinkGuard, RepetitionLoopGuard,
    ResultAnomalyDetector, count_overthink_markers,
};
pub use hooks::{AgentHook, BuiltinHooks, HookDecision};
pub use memory::{MemoryEntry, MemoryStore};
pub use prompt::{PromptAssembly, SectionTracker, assemble_system_prompt};
pub use store::EventStore;
