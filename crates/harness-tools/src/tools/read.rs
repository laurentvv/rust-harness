use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput};
use crate::tracker::resolve_workspace_path;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader};

const DEFAULT_LIMIT_LINES: usize = 400;
const MAX_LINE_BYTES: usize = 32 * 1024;

pub struct ReadFileTool;

impl Tool for ReadFileTool {
    fn name(&self) -> &'static str {
        "read_file"
    }

    fn description(&self) -> &'static str {
        "Read a UTF-8 file in the workspace with line numbers. Supports 1-based offset and limit."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Workspace-relative or absolute path inside workspace." },
                "offset": { "type": "integer", "description": "1-based starting line number (default 1)." },
                "limit": { "type": "integer", "description": "Max lines to read (default 400)." }
            },
            "required": ["path"]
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
            let raw_path = args
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("missing required parameter `path`"))?;
            let offset = args
                .get("offset")
                .and_then(Value::as_u64)
                .map_or(1usize, |n| (n as usize).max(1));
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .map_or(DEFAULT_LIMIT_LINES, |n| (n as usize).clamp(1, 2000));

            let resolved = resolve_workspace_path(&ctx.workspace, raw_path)?;
            if !resolved.exists() {
                ctx.tracker.observe_absent(&resolved);
                bail!("File does not exist: {}", resolved.display());
            }
            if resolved.is_dir() {
                bail!("Path is a directory, not a file: {}", resolved.display());
            }

            let bytes = tokio::fs::read(&resolved)
                .await
                .with_context(|| format!("failed to read {}", resolved.display()))?;

            // Binary check (NUL byte in first 8 KiB).
            let probe = &bytes[..bytes.len().min(8192)];
            if probe.contains(&0) {
                bail!(
                    "File '{}' appears to be binary ({} bytes) and cannot be read as UTF-8 text.",
                    resolved.display(),
                    bytes.len()
                );
            }

            ctx.tracker.observe_bytes(&resolved, &bytes);

            let reader = BufReader::new(bytes.as_slice());
            let mut total_lines = 0usize;
            let mut selected = Vec::new();
            let mut bytes_emitted = 0usize;
            let mut hit_byte_cap = false;

            for line_res in reader.lines() {
                let line = line_res.context("file contains invalid UTF-8")?;
                total_lines += 1;
                if total_lines < offset {
                    continue;
                }
                if selected.len() < limit && !hit_byte_cap {
                    let formatted = format!("{total_lines:>4} | {line}");
                    if bytes_emitted + formatted.len() > MAX_LINE_BYTES && !selected.is_empty() {
                        hit_byte_cap = true;
                        continue;
                    }
                    bytes_emitted += formatted.len() + 1;
                    selected.push(formatted);
                }
            }

            let rel = resolved
                .strip_prefix(&ctx.workspace)
                .unwrap_or(&resolved)
                .to_string_lossy();

            let last_shown = offset + selected.len().saturating_sub(1);
            let mut out = format!(
                "File: {} (lines {}-{} of {total_lines})\n",
                rel,
                if selected.is_empty() { 0 } else { offset },
                if selected.is_empty() { 0 } else { last_shown },
            );
            out.push_str(&selected.join("\n"));

            if last_shown < total_lines {
                out.push_str(&format!(
                    "\n\n[Truncated: {} more lines remaining. Call `read_file` with offset={} to continue.]",
                    total_lines - last_shown,
                    last_shown + 1
                ));
            }

            let spill = ctx.spill.apply("read_file", &out)?;
            let mut res = ToolOutput::ok(spill.inline_text);
            res.spill_path = spill.spill_path;
            Ok(res)
        })
    }
}
