use harness_tools::ToolOutput;
use serde_json::Value;

/// Decision returned by a `PreToolUse` hook (inspired by `harness2` in-loop hooks).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookDecision {
    Allow,
    Deny(String),
}

/// In-loop middleware hooks executed around tool calls and compaction at zero always-on token cost.
pub trait AgentHook: Send + Sync {
    fn pre_tool_use(&self, _tool_name: &str, _args: &Value) -> HookDecision {
        HookDecision::Allow
    }

    fn post_tool_use(&self, _tool_name: &str, _args: &Value, _output: &mut ToolOutput) {}
}

/// Built-in zero-token-overhead hooks (e.g., recurring cargo error hint injection).
#[derive(Debug, Default)]
pub struct BuiltinHooks;

impl AgentHook for BuiltinHooks {
    fn post_tool_use(&self, tool_name: &str, _args: &Value, output: &mut ToolOutput) {
        if tool_name == "shell" && !output.ok {
            if output.content.contains("E0277") || output.content.contains("trait bound") {
                output.content.push_str(
                    "\n\n[Hook hint: Check Cargo.toml dependency versions or use `read_file` on the failing file's trait impl before retrying.]",
                );
            } else if output.content.contains("cannot find type")
                || output.content.contains("unresolved import")
            {
                output.content.push_str(
                    "\n\n[Hook hint: Verify exact module exports with `grep` before editing imports.]",
                );
            }
        }
    }
}
