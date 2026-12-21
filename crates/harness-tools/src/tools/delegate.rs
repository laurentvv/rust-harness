use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput};
use anyhow::Result;
use harness_protocol::ApprovalMode;
use serde_json::{Value, json};

/// Orchestrator-to-worker delegation tool schema.
///
/// Executed directly by `AgentEngine` inside a fresh child SQLite session (`parent_id = orchestrator`)
/// so intermediate reads/retries never bloat the parent context window while preserving Node 0 KV-cache.
pub struct DelegateTaskTool;

impl Tool for DelegateTaskTool {
    fn name(&self) -> &'static str {
        "delegate_task"
    }

    fn description(&self) -> &'static str {
        "Delegate a self-contained subtask to an isolated child session with a fresh context window. Always delegate local web testing (worker web_app with dedicated headless Chrome or Edge), screenshots, UI interaction, web_search and Context7 here with read_only=false, even for small tasks. Also use for multi-module work or bulky exploration."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Short task title shown in the Sessions tree (e.g. 'Implement lexer module')."
                },
                "instructions": {
                    "type": "string",
                    "description": "Self-contained brief: exact objective, constraints, and what concise summary to return (the child session has NO parent chat history)."
                },
                "files": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Explicit list of owned or relevant file paths for this subtask."
                },
                "read_only": {
                    "type": "boolean",
                    "description": "If true, restricts the child session to read-only exploration/audit tools (default false)."
                },
                "verify_command": {
                    "type": "string",
                    "description": "Optional verification command the child must run before finishing (e.g. 'cargo test')."
                },
                "max_steps": {
                    "type": "integer",
                    "description": "Maximum tool-loop steps for the child session (default 10, max 20)."
                },
                "effort": {
                    "type": "string",
                    "enum": ["off", "low", "medium", "high"],
                    "description": "Reasoning effort for the child session (default 'low' for fast, accurate execution)."
                }
            },
            "required": ["title", "instructions"]
        })
    }

    fn is_read_only(&self, _args: &Value) -> bool {
        // Serialized as a barrier in Phase 2 so child sessions run sequentially on single-GPU llama-server (-np 1).
        false
    }

    fn requires_approval(&self, _args: &Value, _mode: ApprovalMode) -> bool {
        // Individual mutating tools inside the child session enforce their own approval policy.
        false
    }

    fn execute<'a>(
        &'a self,
        _args: Value,
        _ctx: &'a ToolContext,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async {
            Ok(ToolOutput::err(
                "`delegate_task` must be executed by AgentEngine orchestrator.",
            ))
        })
    }
}
