use crate::powershell::{decode_console, secret_env_keys, wrap_shell_command};
use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput, shell_args_are_readonly};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use harness_llama::KillOnCloseJob;
use harness_protocol::BackgroundJobInfo;
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use uuid::Uuid;

const DEFAULT_TIMEOUT_SECS: u64 = 120;
const BG_TAIL_LIMIT: usize = 8_000;
/// Finished background jobs kept in the inspector; older ones are pruned so the map cannot
/// grow without bound over a long session.
const MAX_FINISHED_JOBS: usize = 100;

struct JobEntry {
    info: BackgroundJobInfo,
    cancel_tx: Option<tokio::sync::oneshot::Sender<()>>,
    _job: Option<KillOnCloseJob>,
}

/// Manages background shell commands started with `background: true`.
#[derive(Default)]
pub struct BackgroundJobManager {
    jobs: Arc<Mutex<HashMap<String, JobEntry>>>,
}

impl BackgroundJobManager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Snapshots all tracked background jobs for the UI inspector.
    #[must_use]
    pub fn list(&self) -> Vec<BackgroundJobInfo> {
        let mut items: Vec<BackgroundJobInfo> =
            self.jobs.lock().values().map(|j| j.info.clone()).collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.started_at));
        items
    }

    /// Terminates a running background job by ID.
    pub fn kill(&self, job_id: &str) -> bool {
        let mut guard = self.jobs.lock();
        if let Some(entry) = guard.get_mut(job_id) {
            if let Some(tx) = entry.cancel_tx.take() {
                let _ = tx.send(());
            }
            // Drop the Win32 Job Object immediately to terminate grandchildren as well.
            entry._job = None;
            entry.info.running = false;
            return true;
        }
        false
    }

    fn spawn_job(&self, command: String, workspace: std::path::PathBuf) -> Result<String> {
        let id = format!("bg_{}", &Uuid::new_v4().to_string()[..8]);
        let started_at: DateTime<Utc> = Utc::now();
        let (cancel_tx, mut cancel_rx) = tokio::sync::oneshot::channel::<()>();

        let mut cmd = build_powershell_command(&command, &workspace);
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd.spawn().context("failed to spawn background shell")?;

        let job = KillOnCloseJob::new().ok();
        if let (Some(j), Some(pid)) = (&job, child.id()) {
            let _ = j.assign_pid(pid);
        }

        let entry = JobEntry {
            info: BackgroundJobInfo {
                id: id.clone(),
                command,
                running: true,
                exit_code: None,
                tail_output: String::new(),
                started_at,
            },
            cancel_tx: Some(cancel_tx),
            _job: job,
        };
        self.jobs.lock().insert(id.clone(), entry);

        let jobs_ref = Arc::clone(&self.jobs);
        let id_clone = id.clone();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        tokio::spawn(async move {
            let out_task = stdout.map(|out| spawn_tail_reader(out, &jobs_ref, &id_clone, ""));
            let err_task =
                stderr.map(|err| spawn_tail_reader(err, &jobs_ref, &id_clone, "[stderr] "));

            let exit_code = tokio::select! {
                _ = &mut cancel_rx => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    None
                }
                status = child.wait() => {
                    status.ok().and_then(|s| s.code())
                }
            };

            if let Some(h) = out_task {
                let _ = h.await;
            }
            if let Some(h) = err_task {
                let _ = h.await;
            }

            {
                let mut guard = jobs_ref.lock();
                if let Some(e) = guard.get_mut(&id_clone) {
                    e.info.running = false;
                    e.info.exit_code = exit_code;
                    e.cancel_tx = None;
                    e._job = None;
                }
            }
            Self::prune_finished(&jobs_ref);
        });

        Ok(id)
    }

    /// Drops the oldest finished jobs past `MAX_FINISHED_JOBS` (running jobs are never touched).
    fn prune_finished(jobs: &Arc<Mutex<HashMap<String, JobEntry>>>) {
        let mut guard = jobs.lock();
        let finished_count = guard.values().filter(|e| !e.info.running).count();
        let excess = finished_count.saturating_sub(MAX_FINISHED_JOBS);
        if excess == 0 {
            return;
        }
        let mut finished: Vec<(DateTime<Utc>, String)> = guard
            .values()
            .filter(|e| !e.info.running)
            .map(|e| (e.info.started_at, e.info.id.clone()))
            .collect();
        finished.sort();
        for (_, id) in finished.into_iter().take(excess) {
            guard.remove(&id);
        }
    }
}

/// Appends one output line to a job's rolling tail, keeping only the last `BG_TAIL_LIMIT` bytes.
fn append_tail_line(jobs: &Mutex<HashMap<String, JobEntry>>, id: &str, line: String) {
    let mut guard = jobs.lock();
    if let Some(e) = guard.get_mut(id) {
        e.info.tail_output.push_str(&line);
        e.info.tail_output.push('\n');
        if e.info.tail_output.len() > BG_TAIL_LIMIT {
            let drop_at = e.info.tail_output.len() - BG_TAIL_LIMIT;
            let safe = ceil_char_boundary(&e.info.tail_output, drop_at);
            e.info.tail_output.drain(..safe);
        }
    }
}

/// Streams one pipe of a background job into its rolling tail, line by line.
fn spawn_tail_reader<R>(
    pipe: R,
    jobs: &Arc<Mutex<HashMap<String, JobEntry>>>,
    id: &str,
    prefix: &'static str,
) -> tokio::task::JoinHandle<()>
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    let jobs = Arc::clone(jobs);
    let id = id.to_owned();
    tokio::spawn(async move {
        let mut reader = BufReader::new(pipe);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match reader.read_until(b'\n', &mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let line = decode_console(&buf)
                        .trim_end_matches(['\r', '\n'])
                        .to_owned();
                    append_tail_line(&jobs, &id, format!("{prefix}{line}"));
                }
            }
        }
    })
}

pub struct ShellTool;

impl Tool for ShellTool {
    fn name(&self) -> &'static str {
        "shell"
    }

    fn description(&self) -> &'static str {
        "Execute a Windows PowerShell 5.1 command inside the workspace (stdout and stderr are captured separately — never append `2>&1`; chain with `;` instead of `&&`/`||`; env secrets scrubbed, Job Object protected)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "PowerShell command to execute." },
                "timeout_secs": { "type": "integer", "description": "Timeout in seconds (default 120)." },
                "background": { "type": "boolean", "description": "Run detached in BackgroundJobManager and return job_id immediately." }
            },
            "required": ["command"]
        })
    }

    fn is_read_only(&self, args: &Value) -> bool {
        shell_args_are_readonly(args)
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolContext,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let command = args
                .get("command")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("missing required parameter `command`"))?;
            let background = parse_bool_arg(args.get("background"));

            if background {
                let id = ctx
                    .bg_jobs
                    .spawn_job(command.to_owned(), ctx.workspace.clone())?;
                return Ok(ToolOutput::ok(format!(
                    "Started background job `{id}` for command: {command}"
                )));
            }

            let timeout_secs = args
                .get("timeout_secs")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_TIMEOUT_SECS)
                .clamp(1, 600);

            let mut cmd = build_powershell_command(command, &ctx.workspace);
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

            let job = KillOnCloseJob::new().ok();
            let child = cmd.spawn().context("failed to spawn powershell.exe")?;
            if let (Some(j), Some(pid)) = (&job, child.id()) {
                let _ = j.assign_pid(pid);
            }

            let wait_res =
                tokio::time::timeout(Duration::from_secs(timeout_secs), child.wait_with_output())
                    .await;

            match wait_res {
                Err(_) => {
                    // Dropping `job` terminates any grandchildren when timeout hits.
                    drop(job);
                    Ok(ToolOutput::err(format!(
                        "Command timed out after {timeout_secs}s: {command}"
                    )))
                }
                Ok(Err(e)) => Ok(ToolOutput::err(format!("Shell execution error: {e}"))),
                Ok(Ok(output)) => {
                    let exit_code = output.status.code().unwrap_or(-1);
                    let stdout = decode_console(&output.stdout);
                    let stderr = decode_console(&output.stderr);
                    let mut combined = format!("Exit code: {exit_code}\n");
                    if !stdout.trim().is_empty() {
                        combined.push_str("--- stdout ---\n");
                        combined.push_str(&stdout);
                        if !combined.ends_with('\n') {
                            combined.push('\n');
                        }
                    }
                    if !stderr.trim().is_empty() {
                        combined.push_str("--- stderr ---\n");
                        combined.push_str(&stderr);
                        if !combined.ends_with('\n') {
                            combined.push('\n');
                        }
                    }
                    if exit_code != 0 && stderr.contains("NativeCommandError") {
                        combined.push_str(
                            "[Hint: PowerShell 5.1 treats native stderr redirected with `2>&1` as NativeCommandError; omit `2>&1` — stdout and stderr are already captured separately.]\n",
                        );
                    }
                    let spill = ctx.spill.apply("shell", &combined)?;
                    let mut out = if exit_code == 0 {
                        ToolOutput::ok(spill.inline_text)
                    } else {
                        ToolOutput::err(spill.inline_text)
                    };
                    out.spill_path = spill.spill_path;
                    Ok(out)
                }
            }
        })
    }
}

/// Coerces boolean tool arguments even when a local model emits string booleans (`"True"`, `"true"`, `"1"`).
fn parse_bool_arg(val: Option<&Value>) -> bool {
    match val {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => {
            matches!(s.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes")
        }
        Some(Value::Number(n)) => n.as_u64().is_some_and(|u| u != 0),
        _ => false,
    }
}

/// Builds a PowerShell command with scrubbed secret environment variables (from `deepseek-harness`).
fn build_powershell_command(command: &str, workspace: &std::path::Path) -> Command {
    let mut cmd = Command::new("powershell.exe");
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        &wrap_shell_command(command),
    ])
    .current_dir(workspace)
    .stdin(Stdio::null())
    .kill_on_drop(true);

    // Scrub secret-like environment variables before spawning child shells.
    for key in secret_env_keys() {
        cmd.env_remove(key);
    }

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_bool_arg_from_bool_string_and_number() {
        assert!(parse_bool_arg(Some(&json!(true))));
        assert!(parse_bool_arg(Some(&json!("True"))));
        assert!(parse_bool_arg(Some(&json!(" true "))));
        assert!(parse_bool_arg(Some(&json!("1"))));
        assert!(parse_bool_arg(Some(&json!(1))));
        assert!(!parse_bool_arg(Some(&json!(false))));
        assert!(!parse_bool_arg(Some(&json!("False"))));
        assert!(!parse_bool_arg(Some(&json!("0"))));
        assert!(!parse_bool_arg(None));
    }
}
