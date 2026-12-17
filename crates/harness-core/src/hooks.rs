use harness_llama::KillOnCloseJob;
use harness_protocol::{ExternalHookConfig, HookPhase};
use harness_tools::ToolOutput;
use harness_tools::powershell::{UTF8_OUTPUT_PREFIX, secret_env_keys};
use serde_json::Value;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Longest prefix of stdout (and of stderr) kept from one hook run; the rest is drained but discarded.
const MAX_HOOK_OUTPUT_BYTES: usize = 8_000;
/// Time allowed for the pipes to reach EOF once the hook process itself has exited.
const DRAIN_GRACE: Duration = Duration::from_secs(1);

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
            &format!("{UTF8_OUTPUT_PREFIX}{}", self.cfg.command),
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

        // Same secret scrubbing as the agent's own shells: hooks are project code too.
        for key in secret_env_keys() {
            cmd.env_remove(key);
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
        // Kill-on-close job: once this call returns (timeout included), nothing the hook spawned
        // outlives it.
        let job = KillOnCloseJob::new().ok();
        if let (Some(job), pid) = (&job, child.id()) {
            let _ = job.assign_pid(pid);
        }
        // Both pipes are drained concurrently on their own threads: a hook that fills a pipe
        // buffer would otherwise block forever on a parent that only reads after exit.
        let stdout = PipeDrain::start(child.stdout.take());
        let stderr = PipeDrain::start(child.stderr.take());

        let timeout = Duration::from_secs(self.cfg.timeout_secs.clamp(1, 60));
        let status = match wait_for_exit(&mut child, Instant::now() + timeout) {
            HookExit::Exited(status) => status,
            HookExit::TimedOut => {
                abort_hook(job, &mut child);
                return Err(format!(
                    "hook `{}` timed out after {}s",
                    self.cfg.name,
                    timeout.as_secs()
                ));
            }
            HookExit::WaitFailed(e) => {
                abort_hook(job, &mut child);
                return Err(format!("hook `{}` wait error: {e}", self.cfg.name));
            }
        };
        // The readers stop at EOF; a grandchild that inherited the pipes must not stall the agent.
        let stdout = stdout.finish();
        let stderr = stderr.finish();

        let stdout = String::from_utf8_lossy(&stdout).trim().to_owned();
        let stderr = String::from_utf8_lossy(&stderr).trim().to_owned();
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
        Ok((status.success(), combined))
    }
}

/// Outcome of waiting for a hook process with a deadline.
enum HookExit {
    Exited(ExitStatus),
    TimedOut,
    WaitFailed(std::io::Error),
}

fn wait_for_exit(child: &mut Child, deadline: Instant) -> HookExit {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return HookExit::Exited(status),
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(25));
            }
            Ok(None) => return HookExit::TimedOut,
            Err(e) => return HookExit::WaitFailed(e),
        }
    }
}

/// Terminates a hook that is past its deadline: dropping the job takes the whole process tree
/// down with it, so grandchildren left behind by the hook cannot keep running either.
fn abort_hook(job: Option<KillOnCloseJob>, child: &mut Child) {
    drop(job);
    let _ = child.kill();
    let _ = child.wait();
}

/// Drains one pipe of a hook process on a dedicated thread, keeping a bounded prefix of it.
struct PipeDrain {
    buffer: Arc<Mutex<Vec<u8>>>,
    thread: Option<JoinHandle<()>>,
}

impl PipeDrain {
    fn start<R: Read + Send + 'static>(pipe: Option<R>) -> Self {
        let buffer = Arc::new(Mutex::new(Vec::new()));
        let thread = pipe.map(|mut pipe| {
            let buffer = Arc::clone(&buffer);
            std::thread::spawn(move || {
                let mut chunk = [0u8; 8_192];
                loop {
                    match pipe.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            let mut kept = buffer.lock().unwrap_or_else(|e| e.into_inner());
                            let room = MAX_HOOK_OUTPUT_BYTES.saturating_sub(kept.len());
                            kept.extend_from_slice(&chunk[..n.min(room)]);
                        }
                    }
                }
            })
        });
        Self { buffer, thread }
    }

    /// Waits up to `DRAIN_GRACE` for EOF, then returns whatever was captured so far.
    fn finish(self) -> Vec<u8> {
        let deadline = Instant::now() + DRAIN_GRACE;
        if let Some(thread) = &self.thread {
            while !thread.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        self.buffer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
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

    fn hook(phase: HookPhase, command: &str, timeout_secs: u64) -> ExternalCommandHook {
        ExternalCommandHook {
            workspace: std::env::temp_dir(),
            cfg: ExternalHookConfig {
                name: "test-hook".to_owned(),
                phase,
                tool_pattern: "*".to_owned(),
                command: command.to_owned(),
                timeout_secs,
            },
        }
    }

    #[test]
    fn hook_with_large_output_does_not_deadlock() {
        // ~1.6 MB on stdout, far beyond any pipe buffer: a parent that only reads after exit
        // would wait forever for a child blocked on a full pipe.
        let hook = hook(
            HookPhase::PreToolUse,
            "16000 | ForEach-Object { 'x' * 100 }",
            30,
        );
        let started = Instant::now();
        assert_eq!(
            hook.pre_tool_use("read_file", &json!({})),
            HookDecision::Allow
        );
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "hook must not stall on a full pipe"
        );
    }

    #[test]
    fn hook_output_is_utf8_and_capped() {
        let hook = hook(HookPhase::PostToolUse, "Write-Output ('éàç' * 3000)", 30);
        let mut out = ToolOutput::ok("done".to_owned());
        hook.post_tool_use("edit_file", &json!({"path": "a.rs"}), &mut out);
        let annotation = out
            .content
            .strip_prefix("done\n\n[Hook test-hook]: ")
            .expect("hook annotation");
        assert!(
            annotation.starts_with('é'),
            "accents must survive the pipe: {annotation:?}"
        );
        assert!(annotation.ends_with('…'));
        assert!(
            annotation.chars().count() <= 2_001,
            "annotation not capped: {}",
            annotation.len()
        );
    }

    #[test]
    fn hook_timeout_fails_closed_promptly() {
        let hook = hook(HookPhase::PreToolUse, "Start-Sleep -Seconds 30", 1);
        let started = Instant::now();
        match hook.pre_tool_use("read_file", &json!({})) {
            HookDecision::Deny(reason) => {
                assert!(reason.contains("timed out after 1s"), "{reason}")
            }
            HookDecision::Allow => panic!("expected the hook to time out"),
        }
        assert!(started.elapsed() < Duration::from_secs(10));
    }
}
