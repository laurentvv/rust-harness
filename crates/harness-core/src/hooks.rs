use harness_protocol::{ExternalHookConfig, HookPhase};
use harness_tools::ToolOutput;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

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

/// Builds the active hook chain (built-in hints + project-trusted external hooks).
#[must_use]
pub fn build_hooks(workspace: &Path, external: &[ExternalHookConfig]) -> Vec<Box<dyn AgentHook>> {
    let mut hooks: Vec<Box<dyn AgentHook>> = vec![Box::new(BuiltinHooks)];
    for cfg in external {
        if !cfg.command.trim().is_empty() {
            hooks.push(Box::new(ExternalCommandHook {
                workspace: workspace.to_path_buf(),
                cfg: cfg.clone(),
            }));
        }
    }
    hooks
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
            }
            if output.content.contains("cannot find type")
                || output.content.contains("unresolved import")
            {
                output.content.push_str(
                    "\n\n[Hook hint: Verify exact module exports with `grep` before editing imports.]",
                );
            }
        }
    }
}

/// Project-trusted external PowerShell hook configured in `.rust-harness/config.toml`.
pub struct ExternalCommandHook {
    workspace: PathBuf,
    cfg: ExternalHookConfig,
}

impl ExternalCommandHook {
    fn matches_tool(&self, tool_name: &str) -> bool {
        let pat = self.cfg.tool_pattern.trim();
        if pat.is_empty() || pat == "*" {
            return true;
        }
        pat.split(',').any(|p| p.trim() == tool_name)
    }

    fn run_command(
        &self,
        phase: &str,
        tool_name: &str,
        args: &Value,
        tool_ok: Option<bool>,
    ) -> Result<(bool, String), String> {
        let mut cmd = Command::new("powershell.exe");
        cmd.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            &self.cfg.command,
        ])
        .current_dir(&self.workspace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        for (key, _) in std::env::vars() {
            let upper = key.to_ascii_uppercase();
            if upper.contains("KEY")
                || upper.contains("SECRET")
                || upper.contains("TOKEN")
                || upper.contains("PASSWORD")
                || upper.contains("CREDENTIAL")
            {
                cmd.env_remove(&key);
            }
        }

        let mut args_json = serde_json::to_string(args).unwrap_or_else(|_| "{}".to_owned());
        if args_json.len() > 16_000 {
            let mut end = 16_000;
            while end > 0 && !args_json.is_char_boundary(end) {
                end -= 1;
            }
            args_json.truncate(end);
        }
        cmd.env("HARNESS_HOOK_PHASE", phase)
            .env("HARNESS_HOOK_NAME", &self.cfg.name)
            .env("HARNESS_HOOK_TOOL", tool_name)
            .env("HARNESS_HOOK_ARGS", args_json);
        if let Some(ok) = tool_ok {
            cmd.env("HARNESS_HOOK_OK", if ok { "1" } else { "0" });
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn hook `{}`: {e}", self.cfg.name))?;
        let timeout = Duration::from_secs(self.cfg.timeout_secs.clamp(1, 60));
        let deadline = Instant::now() + timeout;

        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(format!(
                            "hook `{}` timed out after {}s",
                            self.cfg.name,
                            timeout.as_secs()
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(e) => {
                    let _ = child.kill();
                    return Err(format!("hook `{}` wait error: {e}", self.cfg.name));
                }
            }
        }

        let output = child
            .wait_with_output()
            .map_err(|e| format!("hook `{}` output error: {e}", self.cfg.name))?;
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        let mut combined = match (stdout.is_empty(), stderr.is_empty()) {
            (false, false) => format!("{stdout}\n{stderr}"),
            (false, true) => stdout,
            (true, false) => stderr,
            (true, true) => String::new(),
        };
        if combined.len() > 2_000 {
            let mut end = 2_000;
            while end > 0 && !combined.is_char_boundary(end) {
                end -= 1;
            }
            combined.truncate(end);
            combined.push('…');
        }
        Ok((output.status.success(), combined))
    }
}

impl AgentHook for ExternalCommandHook {
    fn pre_tool_use(&self, tool_name: &str, args: &Value) -> HookDecision {
        if self.cfg.phase != HookPhase::PreToolUse || !self.matches_tool(tool_name) {
            return HookDecision::Allow;
        }
        match self.run_command("pre_tool_use", tool_name, args, None) {
            Ok((true, _)) => HookDecision::Allow,
            Ok((false, msg)) => {
                let reason = if msg.is_empty() {
                    format!("Blocked by project hook `{}`", self.cfg.name)
                } else {
                    format!("Blocked by project hook `{}`: {msg}", self.cfg.name)
                };
                HookDecision::Deny(reason)
            }
            Err(err) => HookDecision::Deny(err),
        }
    }

    fn post_tool_use(&self, tool_name: &str, args: &Value, output: &mut ToolOutput) {
        if self.cfg.phase != HookPhase::PostToolUse || !self.matches_tool(tool_name) {
            return;
        }
        match self.run_command("post_tool_use", tool_name, args, Some(output.ok)) {
            Ok((_, msg)) if !msg.is_empty() => {
                output
                    .content
                    .push_str(&format!("\n\n[Hook {}]: {msg}", self.cfg.name));
            }
            Err(err) => {
                output
                    .content
                    .push_str(&format!("\n\n[Hook {} error]: {err}", self.cfg.name));
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn external_hook_blocks_pre_tool_and_annotates_post_tool() {
        let ws = std::env::temp_dir();
        let pre_cfg = ExternalHookConfig {
            name: "deny-shell".to_owned(),
            phase: HookPhase::PreToolUse,
            tool_pattern: "shell".to_owned(),
            command: "Write-Output 'policy blocked'; exit 1".to_owned(),
            timeout_secs: 10,
        };
        let post_cfg = ExternalHookConfig {
            name: "post-check".to_owned(),
            phase: HookPhase::PostToolUse,
            tool_pattern: "edit_file,write_file".to_owned(),
            command: "Write-Output \"checked:$env:HARNESS_HOOK_TOOL\"".to_owned(),
            timeout_secs: 10,
        };
        let hooks = build_hooks(&ws, &[pre_cfg, post_cfg]);

        // Unmatched tool is allowed.
        assert_eq!(
            hooks[1].pre_tool_use("read_file", &json!({})),
            HookDecision::Allow
        );
        // Matched tool is denied with message.
        match hooks[1].pre_tool_use("shell", &json!({"command": "echo hi"})) {
            HookDecision::Deny(reason) => assert!(reason.contains("policy blocked")),
            HookDecision::Allow => panic!("expected Deny"),
        }

        // Post hook appends output on matched tool.
        let mut out = ToolOutput::ok("edited".to_owned());
        hooks[2].post_tool_use("edit_file", &json!({"path": "a.rs"}), &mut out);
        assert!(out.content.contains("[Hook post-check]: checked:edit_file"));
    }
}
