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
            let append_line =
                |jobs: &Arc<Mutex<HashMap<String, JobEntry>>>, id: &str, line: String| {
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
                };

            let out_task = stdout.map(|out| {
                let j = Arc::clone(&jobs_ref);
                let i = id_clone.clone();
                tokio::spawn(async move {
                    let mut reader = BufReader::new(out);
                    let mut buf = Vec::new();
                    loop {
                        buf.clear();
                        match reader.read_until(b'\n', &mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(_) => {
                                let line = String::from_utf8_lossy(&buf)
                                    .trim_end_matches(['\r', '\n'])
                                    .to_owned();
                                append_line(&j, &i, line);
                            }
                        }
                    }
                })
            });
            let err_task = stderr.map(|err| {
                let j = Arc::clone(&jobs_ref);
                let i = id_clone.clone();
                tokio::spawn(async move {
                    let mut reader = BufReader::new(err);
                    let mut buf = Vec::new();
                    loop {
                        buf.clear();
                        match reader.read_until(b'\n', &mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(_) => {
                                let line = String::from_utf8_lossy(&buf)
                                    .trim_end_matches(['\r', '\n'])
                                    .to_owned();
                                append_line(&j, &i, format!("[stderr] {line}"));
                            }
                        }
                    }
                })
            });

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

            let mut guard = jobs_ref.lock();
            if let Some(e) = guard.get_mut(&id_clone) {
                e.info.running = false;
                e.info.exit_code = exit_code;
                e.cancel_tx = None;
                e._job = None;
            }
        });

        Ok(id)
    }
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
            let background = args
                .get("background")
                .and_then(Value::as_bool)
                .unwrap_or(false);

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
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    let stderr = String::from_utf8_lossy(&output.stderr);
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

/// Builds a PowerShell command with scrubbed secret environment variables (from `deepseek-harness`).
fn build_powershell_command(command: &str, workspace: &std::path::Path) -> Command {
    let wrapped = format!("$ErrorActionPreference = 'Continue'; {command}");
    let mut cmd = Command::new("powershell.exe");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", &wrapped])
        .current_dir(workspace)
        .stdin(Stdio::null())
        .kill_on_drop(true);

    // Scrub secret-like environment variables before spawning child shells.
    for (key, _) in std::env::vars() {
        let upper = key.to_ascii_uppercase();
        if upper.contains("KEY")
            || upper.contains("SECRET")
            || upper.contains("TOKEN")
            || upper.contains("PASSWORD")
            || upper.contains("PASSWD")
            || upper.contains("CREDENTIAL")
            || upper.contains("AUTH")
            || upper.contains("PRIVATE")
            || upper.contains("BEARER")
            || upper.contains("COOKIE")
            || upper.contains("DATABASE_URL")
            || upper.contains("CONNECTION_STRING")
            || upper.contains("DSN")
        {
            cmd.env_remove(&key);
        }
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
