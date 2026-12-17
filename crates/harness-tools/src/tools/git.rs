use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput};
use crate::tracker::resolve_workspace_path;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

const GIT_TIMEOUT_SECS: u64 = 30;

pub struct GitStatusTool;
pub struct GitDiffTool;

impl Tool for GitStatusTool {
    fn name(&self) -> &'static str {
        "git_status"
    }

    fn description(&self) -> &'static str {
        "Show current git branch, working tree status (`git status -sb`) and the latest commits."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {}
        })
    }

    fn is_read_only(&self, _args: &Value) -> bool {
        true
    }

    fn execute<'a>(
        &'a self,
        _args: Value,
        ctx: &'a ToolContext,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let (ok, output) = status_report(&ctx.workspace).await?;
            let spill = ctx.spill.apply("git_status", &output)?;
            let mut out = if ok {
                ToolOutput::ok(spill.inline_text)
            } else {
                ToolOutput::err(spill.inline_text)
            };
            out.spill_path = spill.spill_path;
            Ok(out)
        })
    }
}

impl Tool for GitDiffTool {
    fn name(&self) -> &'static str {
        "git_diff"
    }

    fn description(&self) -> &'static str {
        "Show unstaged or staged git diff in the workspace."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "staged": { "type": "boolean", "description": "Inspect staged changes (`--cached`)." },
                "path": { "type": "string", "description": "Optional path filter." }
            }
        })
    }

    fn is_read_only(&self, _args: &Value) -> bool {
        true
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolContext,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let staged = args.get("staged").and_then(Value::as_bool).unwrap_or(false);
            let validated_rel: Option<String> = match args.get("path").and_then(Value::as_str) {
                Some(p) if !p.trim().is_empty() => {
                    let resolved = resolve_workspace_path(&ctx.workspace, p)?;
                    let ws_canon = dunce::canonicalize(&ctx.workspace)
                        .unwrap_or_else(|_| ctx.workspace.clone());
                    let rel = resolved
                        .strip_prefix(&ws_canon)
                        .unwrap_or(&resolved)
                        .to_string_lossy()
                        .into_owned();
                    Some(rel)
                }
                _ => None,
            };
            let mut git_args = vec!["diff", "--no-ext-diff", "--no-textconv"];
            if staged {
                git_args.push("--cached");
            }
            if let Some(ref p) = validated_rel {
                git_args.push("--");
                git_args.push(p.as_str());
            }
            let (ok, diff) = run_git(&ctx.workspace, &git_args).await?;
            let text = if ok && diff.trim().is_empty() {
                "(no diff)".to_owned()
            } else {
                diff
            };
            let spill = ctx.spill.apply("git_diff", &text)?;
            let mut out = if ok {
                ToolOutput::ok(spill.inline_text)
            } else {
                ToolOutput::err(spill.inline_text)
            };
            out.spill_path = spill.spill_path;
            Ok(out)
        })
    }
}

/// `git status -sb` says nothing about history, and a model reading only that concluded that a
/// repository with commits had none: state the latest commits explicitly.
async fn status_report(workspace: &std::path::Path) -> Result<(bool, String)> {
    let (ok, status) = run_git(workspace, &["status", "-sb"]).await?;
    if !ok {
        return Ok((false, status));
    }
    let (has_log, log) = run_git(workspace, &["log", "-5", "--oneline", "--no-decorate"]).await?;
    let history = if has_log && !log.trim().is_empty() {
        format!("Latest commits:\n{}", log.trim_end())
    } else {
        "No commits yet.".to_owned()
    };
    Ok((true, format!("{}\n\n{history}", status.trim_end())))
}

async fn run_git(workspace: &std::path::Path, args: &[&str]) -> Result<(bool, String)> {
    let mut cmd = Command::new("git");
    cmd.args(["-c", "core.fsmonitor=false"])
        .args(args)
        .current_dir(workspace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = match tokio::time::timeout(Duration::from_secs(GIT_TIMEOUT_SECS), cmd.output()).await
    {
        Ok(res) => res.context("failed to run git")?,
        Err(_) => bail!("git command timed out after {GIT_TIMEOUT_SECS}s"),
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if out.status.success() {
        Ok((true, stdout.into_owned()))
    } else {
        Ok((false, format!("{stdout}\n{stderr}").trim().to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn status_report_states_whether_commits_exist() {
        let ws = std::env::temp_dir().join(format!("rh-git-status-{}", std::process::id()));
        std::fs::create_dir_all(&ws).expect("temp workspace");
        assert!(run_git(&ws, &["init", "-q"]).await.expect("git init").0);

        let (ok, empty) = status_report(&ws).await.expect("status");
        assert!(ok && empty.contains("No commits yet."), "{empty}");

        let commit = [
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "base commit",
        ];
        assert!(run_git(&ws, &commit).await.expect("git commit").0);

        let (ok, report) = status_report(&ws).await.expect("status");
        assert!(ok && report.contains("Latest commits:"), "{report}");
        assert!(report.contains("base commit"), "{report}");
        let _ = std::fs::remove_dir_all(&ws);
    }
}
