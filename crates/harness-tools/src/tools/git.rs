use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::process::Stdio;
use tokio::process::Command;

pub struct GitStatusTool;
pub struct GitDiffTool;

impl Tool for GitStatusTool {
    fn name(&self) -> &'static str {
        "git_status"
    }

    fn description(&self) -> &'static str {
        "Show current git branch and working tree status (`git status -sb`)."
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
            let output = run_git(&ctx.workspace, &["status", "-sb"]).await?;
            Ok(ToolOutput::ok(output))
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
            let path = args.get("path").and_then(Value::as_str);
            let mut git_args = vec!["diff"];
            if staged {
                git_args.push("--cached");
            }
            if let Some(p) = path {
                git_args.push("--");
                git_args.push(p);
            }
            let diff = run_git(&ctx.workspace, &git_args).await?;
            let text = if diff.trim().is_empty() {
                "(no diff)".to_owned()
            } else {
                diff
            };
            let spill = ctx.spill.apply("git_diff", &text)?;
            let mut out = ToolOutput::ok(spill.inline_text);
            out.spill_path = spill.spill_path;
            Ok(out)
        })
    }
}

async fn run_git(workspace: &std::path::Path, args: &[&str]) -> Result<String> {
    let mut cmd = Command::new("git");
    cmd.args(args)
        .current_dir(workspace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd.output().await.context("failed to run git")?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if out.status.success() {
        Ok(stdout.into_owned())
    } else {
        Ok(format!("{stdout}\n{stderr}").trim().to_owned())
    }
}
