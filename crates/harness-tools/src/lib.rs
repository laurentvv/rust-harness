//! Native Rust coding tools for `rust-harness`:
//! file read/edit/write/patch, ripgrep-powered grep/glob, PowerShell/cmd runner with
//! background jobs and env scrubbing, git inspection, todos/criteria, and skill loader.

pub mod edit_matchers;
pub mod fsio;
pub mod powershell;
pub mod readonly_shell;
pub mod spill;
pub mod tools;
pub mod tracker;

pub use edit_matchers::{
    AppliedEdits, EditOp, MatchStrategy, apply_edits_bytes, build_unified_diff,
    find_cascading_match,
};
pub use powershell::{secret_env_keys, wrap_shell_command};
pub use readonly_shell::is_readonly_shell_command;
pub use spill::{SpillOutcome, SpillPolicy};
pub use tools::{
    BackgroundJobManager, CheckpointSink, MetadataSink, Tool, ToolContext, ToolOutput,
    ToolRegistry, default_tool_registry, worker_tool_registry,
};
pub use tracker::{FileTracker, canonical_key, resolve_workspace_path, sha256_hex};
