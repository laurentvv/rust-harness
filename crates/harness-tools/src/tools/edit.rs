use crate::edit_matchers::{
    EditOp, apply_edits_bytes, build_unified_diff, decode_preserve_format, encode_preserve_format,
};
use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput};
use crate::tracker::resolve_workspace_path;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::path::PathBuf;

pub struct EditFileTool;
pub struct WriteFileTool;
pub struct ApplyPatchTool;

impl Tool for EditFileTool {
    fn name(&self) -> &'static str {
        "edit_file"
    }

    fn description(&self) -> &'static str {
        "Edit an existing file (must be read first). Supports single old_string/new_string or an `edits` array."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Path to existing file in workspace." },
                "old_string": { "type": "string", "description": "Exact or near-exact block to replace." },
                "new_string": { "type": "string", "description": "Replacement text." },
                "edits": {
                    "type": "array",
                    "description": "Optional batch of {old_string, new_string} edits applied atomically.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "old_string": { "type": "string" },
                            "new_string": { "type": "string" }
                        },
                        "required": ["old_string", "new_string"]
                    }
                },
                "replace_all": { "type": "boolean", "description": "Replace all occurrences (default false)." }
            },
            "required": ["path"]
        })
    }

    fn is_read_only(&self, _args: &Value) -> bool {
        false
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
            let replace_all = args
                .get("replace_all")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let ops = parse_edit_ops(&args)?;

            let resolved = resolve_workspace_path(&ctx.workspace, raw_path)?;
            let lock = ctx.tracker.lock_for(&resolved);
            let _guard = lock.lock().await;

            ctx.tracker.validate_for_edit(&resolved)?;
            let original_bytes = tokio::fs::read(&resolved)
                .await
                .with_context(|| format!("failed to read {}", resolved.display()))?;
            let (has_bom, uses_crlf, before_lf) = decode_preserve_format(&original_bytes)?;

            let rel_display = resolved
                .strip_prefix(&ctx.workspace)
                .unwrap_or(&resolved)
                .to_string_lossy()
                .into_owned();

            let applied = apply_edits_bytes(&original_bytes, &ops, replace_all, &rel_display)?;
            let final_lf = maybe_format_rust_source(&resolved, &applied.updated_text_lf).await;
            let final_bytes = encode_preserve_format(has_bom, uses_crlf, &final_lf);
            let (unified_diff, added_lines, removed_lines) =
                build_unified_diff(&before_lf, &final_lf, &rel_display);

            tokio::fs::write(&resolved, &final_bytes)
                .await
                .with_context(|| format!("failed to write {}", resolved.display()))?;
            ctx.tracker.observe_bytes(&resolved, &final_bytes);

            if let Some(sink) = &ctx.checkpoint_sink {
                let _ = sink.record_file_change(
                    &format!("edit_file {rel_display}"),
                    &resolved,
                    true,
                    Some(&before_lf),
                    Some(&final_lf),
                );
            }

            let total_lines = final_lf.lines().count();
            let strats: Vec<&str> = applied.strategies.iter().map(|s| s.as_str()).collect();
            let summary = format!(
                "Edited {} (+{} / -{} lines, {} total lines, match: {})\n\n{}",
                rel_display,
                added_lines,
                removed_lines,
                total_lines,
                strats.join(", "),
                unified_diff
            );
            let spill = ctx.spill.apply("edit_file", &summary)?;
            let mut out = ToolOutput::ok(spill.inline_text);
            out.diff_preview = Some(unified_diff);
            out.spill_path = spill.spill_path;
            out.files_touched.push(resolved);
            Ok(out)
        })
    }
}

/// Compatibility shim handling `edits` arrays, stringified JSON `edits`, single objects,
/// or top-level `old_string`/`new_string` (ported from `pi` `prepareEditArguments`).
/// Formats valid `.rs` files in-memory via `rustfmt --edition 2024` before disk write and `FileTracker`
/// observation so formatting is guaranteed clean, CAS hashes never go stale, and reported line counts
/// reflect the true `rustfmt` layout. Falls back unchanged on syntax errors or missing `rustfmt`.
async fn maybe_format_rust_source(path: &std::path::Path, lf_text: &str) -> String {
    if !path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("rs"))
    {
        return lf_text.to_owned();
    }

    let mut cmd = tokio::process::Command::new("rustfmt");
    cmd.args(["--edition", "2024", "--emit", "stdout", "--color", "never"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let Ok(mut child) = cmd.spawn() else {
        return lf_text.to_owned();
    };
    if let Some(mut stdin) = child.stdin.take() {
        use tokio::io::AsyncWriteExt;
        if stdin.write_all(lf_text.as_bytes()).await.is_err() {
            return lf_text.to_owned();
        }
    }
    let Ok(Ok(out)) =
        tokio::time::timeout(std::time::Duration::from_secs(3), child.wait_with_output()).await
    else {
        return lf_text.to_owned();
    };
    if out.status.success()
        && !out.stdout.is_empty()
        && let Ok(formatted) = String::from_utf8(out.stdout)
    {
        return formatted.replace("\r\n", "\n");
    }
    lf_text.to_owned()
}

fn parse_edit_ops(args: &Value) -> Result<Vec<EditOp>> {
    if let Some(edits_val) = args.get("edits") {
        let parsed_val = if let Some(s) = edits_val.as_str() {
            serde_json::from_str::<Value>(s).context("`edits` string is not valid JSON")?
        } else {
            edits_val.clone()
        };
        if parsed_val.is_array() {
            let ops: Vec<EditOp> =
                serde_json::from_value(parsed_val).context("invalid `edits` array entries")?;
            if ops.is_empty() {
                bail!("`edits` array cannot be empty");
            }
            return Ok(ops);
        }
        if parsed_val.is_object() {
            let op: EditOp =
                serde_json::from_value(parsed_val).context("invalid `edits` object")?;
            return Ok(vec![op]);
        }
    }

    let old = args
        .get("old_string")
        .or_else(|| args.get("oldText"))
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("missing `old_string` (or `edits`)"))?;
    let new = args
        .get("new_string")
        .or_else(|| args.get("newText"))
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("missing `new_string` (or `edits`)"))?;
    Ok(vec![EditOp {
        old_string: old.to_owned(),
        new_string: new.to_owned(),
    }])
}

impl Tool for WriteFileTool {
    fn name(&self) -> &'static str {
        "write_file"
    }

    fn description(&self) -> &'static str {
        "Create a new file or overwrite an existing file (must read existing files first)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Target file path in workspace." },
                "content": { "type": "string", "description": "Full UTF-8 file content to write." }
            },
            "required": ["path", "content"]
        })
    }

    fn is_read_only(&self, _args: &Value) -> bool {
        false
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
            let content = args
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("missing required parameter `content`"))?;

            let resolved = resolve_workspace_path(&ctx.workspace, raw_path)?;
            let lock = ctx.tracker.lock_for(&resolved);
            let _guard = lock.lock().await;

            ctx.tracker.validate_for_write(&resolved)?;
            let existed = resolved.exists();
            let (before_lf, has_bom, uses_crlf) = if existed {
                let bytes = tokio::fs::read(&resolved).await?;
                let (b, c, lf) = decode_preserve_format(&bytes)?;
                (Some(lf), b, c)
            } else {
                (None, false, false)
            };

            if let Some(parent) = resolved.parent() {
                tokio::fs::create_dir_all(parent)
                    .await
                    .with_context(|| format!("failed to create parent dir {}", parent.display()))?;
            }

            let raw_lf = content.replace("\r\n", "\n");
            let new_lf = maybe_format_rust_source(&resolved, &raw_lf).await;
            let bytes = encode_preserve_format(has_bom, uses_crlf, &new_lf);
            tokio::fs::write(&resolved, &bytes)
                .await
                .with_context(|| format!("failed to write {}", resolved.display()))?;
            ctx.tracker.observe_bytes(&resolved, &bytes);

            let rel_display = resolved
                .strip_prefix(&ctx.workspace)
                .unwrap_or(&resolved)
                .to_string_lossy()
                .into_owned();

            let (unified_diff, added, removed) =
                build_unified_diff(before_lf.as_deref().unwrap_or(""), &new_lf, &rel_display);

            if let Some(sink) = &ctx.checkpoint_sink {
                let _ = sink.record_file_change(
                    &format!("write_file {rel_display}"),
                    &resolved,
                    existed,
                    before_lf.as_deref(),
                    Some(&new_lf),
                );
            }

            let total_lines = new_lf.lines().count();
            let mut out = ToolOutput::ok(format!(
                "{} {} (+{} / -{} lines, {} total lines)",
                if existed { "Overwrote" } else { "Created" },
                rel_display,
                added,
                removed,
                total_lines
            ));
            out.diff_preview = Some(unified_diff);
            out.files_touched.push(resolved);
            Ok(out)
        })
    }
}

#[derive(Debug)]
enum PatchAction {
    Add {
        path: String,
        content: String,
    },
    Delete {
        path: String,
    },
    Update {
        path: String,
        hunks: Vec<Vec<String>>,
    },
}

impl Tool for ApplyPatchTool {
    fn name(&self) -> &'static str {
        "apply_patch"
    }

    fn description(&self) -> &'static str {
        "Apply a multi-file structured patch (`*** Begin Patch` ... `*** End Patch`)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "patch": {
                    "type": "string",
                    "description": "Structured patch text starting with `*** Begin Patch` and ending with `*** End Patch`."
                }
            },
            "required": ["patch"]
        })
    }

    fn is_read_only(&self, _args: &Value) -> bool {
        false
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolContext,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let patch_text = args
                .get("patch")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("missing required parameter `patch`"))?;
            let actions = parse_structured_patch(patch_text)?;

            // Phase 0: Resolve all paths and acquire per-file locks in sorted canonical order (deadlock-free).
            let mut resolved_actions: Vec<(PathBuf, PatchAction)> =
                Vec::with_capacity(actions.len());
            let mut unique_keys = std::collections::BTreeMap::<PathBuf, PathBuf>::new();
            for action in actions {
                let raw_path = match &action {
                    PatchAction::Add { path, .. }
                    | PatchAction::Delete { path }
                    | PatchAction::Update { path, .. } => path.as_str(),
                };
                let resolved = resolve_workspace_path(&ctx.workspace, raw_path)?;
                let key = crate::tracker::canonical_key(&resolved);
                if unique_keys.contains_key(&key) {
                    bail!(
                        "Patch contains multiple actions targeting the same file '{raw_path}'; combine them into one block."
                    );
                }
                unique_keys.insert(key, resolved.clone());
                resolved_actions.push((resolved, action));
            }
            let locks: Vec<std::sync::Arc<tokio::sync::Mutex<()>>> = unique_keys
                .values()
                .map(|p| ctx.tracker.lock_for(p))
                .collect();
            let mut _guards = Vec::with_capacity(locks.len());
            for l in &locks {
                _guards.push(l.lock().await);
            }

            // Phase 1: Validate all CAS guards, read originals, and compute all edits in memory.
            // If any file or hunk fails, zero files are mutated on disk.
            enum PreparedPatch {
                Write {
                    resolved: PathBuf,
                    existed_before: bool,
                    before_lf: Option<String>,
                    after_lf: String,
                    encoded: Vec<u8>,
                    diff: String,
                    summary: String,
                    label: String,
                },
                Delete {
                    path: String,
                    resolved: PathBuf,
                    before_lf: String,
                },
            }

            let mut prepared: Vec<PreparedPatch> = Vec::with_capacity(resolved_actions.len());
            for (resolved, action) in resolved_actions {
                match action {
                    PatchAction::Add { path, content } => {
                        let existed_before = resolved.exists();
                        ctx.tracker.validate_for_write(&resolved)?;
                        let (had_bom, had_crlf, before_lf) = if existed_before {
                            let existing = tokio::fs::read(&resolved).await?;
                            let (bom, crlf, text) = decode_preserve_format(&existing)?;
                            (bom, crlf, Some(text))
                        } else {
                            (false, false, None)
                        };
                        let raw_lf = content.replace("\r\n", "\n");
                        let lf = maybe_format_rust_source(&resolved, &raw_lf).await;
                        let total_lines = lf.lines().count();
                        let encoded = encode_preserve_format(had_bom, had_crlf, &lf);
                        let (diff, added, _) =
                            build_unified_diff(before_lf.as_deref().unwrap_or(""), &lf, &path);
                        prepared.push(PreparedPatch::Write {
                            summary: format!("A {path} (+{added}, {total_lines} total lines)"),
                            label: format!("apply_patch add {path}"),
                            resolved,
                            existed_before,
                            before_lf,
                            after_lf: lf,
                            encoded,
                            diff,
                        });
                    }
                    PatchAction::Delete { path } => {
                        ctx.tracker.validate_for_edit(&resolved)?;
                        let bytes = tokio::fs::read(&resolved).await?;
                        let (_, _, before_lf) = decode_preserve_format(&bytes)?;
                        prepared.push(PreparedPatch::Delete {
                            path,
                            resolved,
                            before_lf,
                        });
                    }
                    PatchAction::Update { path, hunks } => {
                        ctx.tracker.validate_for_edit(&resolved)?;
                        let orig_bytes = tokio::fs::read(&resolved).await?;
                        let (had_bom, had_crlf, before_lf) = decode_preserve_format(&orig_bytes)?;
                        let ops = hunks_to_edit_ops(&hunks)?;
                        let applied = apply_edits_bytes(&orig_bytes, &ops, false, &path)?;
                        let final_lf =
                            maybe_format_rust_source(&resolved, &applied.updated_text_lf).await;
                        let final_bytes = encode_preserve_format(had_bom, had_crlf, &final_lf);
                        let (diff, added_lines, removed_lines) =
                            build_unified_diff(&before_lf, &final_lf, &path);
                        let total_lines = final_lf.lines().count();
                        prepared.push(PreparedPatch::Write {
                            summary: format!(
                                "M {path} (+{added_lines} / -{removed_lines}, {total_lines} total lines)"
                            ),
                            label: format!("apply_patch update {path}"),
                            resolved,
                            existed_before: true,
                            before_lf: Some(before_lf),
                            after_lf: final_lf,
                            encoded: final_bytes,
                            diff,
                        });
                    }
                }
            }

            // Phase 2: Commit all validated changes to disk and record checkpoints.
            let mut summary_lines = Vec::with_capacity(prepared.len());
            let mut combined_diff = String::new();
            let mut touched: Vec<PathBuf> = Vec::with_capacity(prepared.len());

            for item in prepared {
                match item {
                    PreparedPatch::Write {
                        resolved,
                        existed_before,
                        before_lf,
                        after_lf,
                        encoded,
                        diff,
                        summary,
                        label,
                    } => {
                        if let Some(parent) = resolved.parent() {
                            tokio::fs::create_dir_all(parent).await?;
                        }
                        tokio::fs::write(&resolved, &encoded).await?;
                        ctx.tracker.observe_bytes(&resolved, &encoded);
                        combined_diff.push_str(&diff);
                        if let Some(sink) = &ctx.checkpoint_sink {
                            let _ = sink.record_file_change(
                                &label,
                                &resolved,
                                existed_before,
                                before_lf.as_deref(),
                                Some(&after_lf),
                            );
                        }
                        summary_lines.push(summary);
                        touched.push(resolved);
                    }
                    PreparedPatch::Delete {
                        path,
                        resolved,
                        before_lf,
                    } => {
                        tokio::fs::remove_file(&resolved).await?;
                        ctx.tracker.observe_absent(&resolved);
                        if let Some(sink) = &ctx.checkpoint_sink {
                            let _ = sink.record_file_change(
                                &format!("apply_patch delete {path}"),
                                &resolved,
                                true,
                                Some(&before_lf),
                                None,
                            );
                        }
                        summary_lines.push(format!("D {path}"));
                        touched.push(resolved);
                    }
                }
            }

            let body = format!(
                "Patch applied:\n{}\n\n{}",
                summary_lines.join("\n"),
                combined_diff
            );
            let spill = ctx.spill.apply("apply_patch", &body)?;
            let mut out = ToolOutput::ok(spill.inline_text);
            out.diff_preview = Some(combined_diff);
            out.spill_path = spill.spill_path;
            out.files_touched = touched;
            Ok(out)
        })
    }
}

fn parse_structured_patch(text: &str) -> Result<Vec<PatchAction>> {
    let lf = text.replace("\r\n", "\n");
    let lines: Vec<&str> = lf.lines().collect();
    let start_idx = lines
        .iter()
        .position(|l| l.trim() == "*** Begin Patch")
        .ok_or_else(|| anyhow::anyhow!("Missing `*** Begin Patch` marker"))?;
    let end_idx = lines
        .iter()
        .rposition(|l| l.trim() == "*** End Patch")
        .ok_or_else(|| anyhow::anyhow!("Missing `*** End Patch` marker"))?;
    if end_idx <= start_idx {
        bail!("Invalid patch boundaries");
    }

    let mut actions = Vec::new();
    let mut i = start_idx + 1;
    while i < end_idx {
        let line = lines[i];
        if let Some(path) = line.strip_prefix("*** Add File: ") {
            i += 1;
            let mut buf = Vec::new();
            while i < end_idx && !lines[i].starts_with("*** ") {
                let l = lines[i];
                buf.push(l.strip_prefix('+').unwrap_or(l));
                i += 1;
            }
            actions.push(PatchAction::Add {
                path: path.trim().to_owned(),
                content: buf.join("\n"),
            });
        } else if let Some(path) = line.strip_prefix("*** Delete File: ") {
            i += 1;
            actions.push(PatchAction::Delete {
                path: path.trim().to_owned(),
            });
        } else if let Some(path) = line.strip_prefix("*** Update File: ") {
            i += 1;
            let mut hunks: Vec<Vec<String>> = Vec::new();
            let mut current_hunk: Vec<String> = Vec::new();
            while i < end_idx && !lines[i].starts_with("*** ") {
                let l = lines[i];
                if l.starts_with("@@") {
                    if !current_hunk.is_empty() {
                        hunks.push(std::mem::take(&mut current_hunk));
                    }
                } else if l.starts_with(' ') || l.starts_with('+') || l.starts_with('-') {
                    current_hunk.push(l.to_owned());
                } else if l.is_empty() && !current_hunk.is_empty() {
                    // Preserve blank context lines whose trailing space was stripped.
                    current_hunk.push(" ".to_owned());
                }
                i += 1;
            }
            if !current_hunk.is_empty() {
                hunks.push(current_hunk);
            }
            if hunks.is_empty() {
                bail!("Update File '{}' contains no hunks", path.trim());
            }
            actions.push(PatchAction::Update {
                path: path.trim().to_owned(),
                hunks,
            });
        } else {
            i += 1;
        }
    }

    if actions.is_empty() {
        bail!("Patch contained no file actions");
    }
    Ok(actions)
}

fn hunks_to_edit_ops(hunks: &[Vec<String>]) -> Result<Vec<EditOp>> {
    let mut ops = Vec::with_capacity(hunks.len());
    for hunk in hunks {
        let mut old_lines = Vec::new();
        let mut new_lines = Vec::new();
        for line in hunk {
            if let Some(rest) = line.strip_prefix(' ') {
                old_lines.push(rest);
                new_lines.push(rest);
            } else if let Some(rest) = line.strip_prefix('-') {
                old_lines.push(rest);
            } else if let Some(rest) = line.strip_prefix('+') {
                new_lines.push(rest);
            }
        }
        ops.push(EditOp {
            old_string: old_lines.join("\n"),
            new_string: new_lines.join("\n"),
        });
    }
    Ok(ops)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_structured_patch_actions() {
        let patch = "*** Begin Patch\n*** Update File: src/lib.rs\n@@\n fn a() {\n-    1\n+    2\n }\n*** Add File: src/new.rs\n+pub fn x() {}\n*** End Patch";
        let actions = parse_structured_patch(patch).expect("parse");
        assert_eq!(actions.len(), 2);
        match &actions[0] {
            PatchAction::Update { path, hunks } => {
                assert_eq!(path, "src/lib.rs");
                let ops = hunks_to_edit_ops(hunks).unwrap();
                assert_eq!(ops[0].old_string, "fn a() {\n    1\n}");
                assert_eq!(ops[0].new_string, "fn a() {\n    2\n}");
            }
            _ => panic!("expected update"),
        }
    }

    #[tokio::test]
    async fn read_then_concurrent_edits_serialize_safely() {
        use crate::spill::SpillPolicy;
        use crate::tools::read::ReadFileTool;
        use crate::tools::{BackgroundJobManager, Tool, ToolContext};
        use crate::tracker::FileTracker;
        use std::sync::Arc;

        let ws = std::env::temp_dir().join(format!("rh_edit_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let file = ws.join("lib.rs");
        std::fs::write(&file, "fn one() {}\nfn two() {}\n").unwrap();

        let ctx = ToolContext {
            workspace: ws.clone(),
            tracker: Arc::new(FileTracker::new()),
            spill: SpillPolicy::new(&ws, 8000),
            bg_jobs: Arc::new(BackgroundJobManager::new()),
            checkpoint_sink: None,
            metadata_sink: None,
        };

        // Unread edit must fail CAS check.
        assert!(
            EditFileTool
                .execute(
                    json!({"path": "lib.rs", "old_string": "fn one() {}", "new_string": "fn one() { 1 }"}),
                    &ctx
                )
                .await
                .is_err()
        );

        // Read first, then run two concurrent edits on the same file.
        ReadFileTool
            .execute(json!({"path": "lib.rs"}), &ctx)
            .await
            .unwrap();

        let (r1, r2) = tokio::join!(
            EditFileTool.execute(
                json!({"path": "lib.rs", "old_string": "fn one() {}", "new_string": "fn one() { 1 }"}),
                &ctx
            ),
            EditFileTool.execute(
                json!({"path": "lib.rs", "old_string": "fn two() {}", "new_string": "fn two() { 2 }"}),
                &ctx
            ),
        );
        r1.unwrap();
        r2.unwrap();
        let final_text = std::fs::read_to_string(&file).unwrap();
        assert!(final_text.contains("fn one()") && final_text.contains('1'));
        assert!(final_text.contains("fn two()") && final_text.contains('2'));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn apply_patch_is_atomic_on_second_file_failure() {
        use crate::spill::SpillPolicy;
        use crate::tools::read::ReadFileTool;
        use crate::tools::shell::BackgroundJobManager;
        use crate::tracker::FileTracker;
        use std::sync::Arc;

        let ws = std::env::temp_dir().join(format!("rh_patch_atomic_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let f1 = ws.join("a.rs");
        let f2 = ws.join("b.rs");
        std::fs::write(&f1, "fn a() { 1 }\n").unwrap();
        std::fs::write(&f2, "fn b() { 2 }\n").unwrap();

        let ctx = ToolContext {
            workspace: ws.clone(),
            tracker: Arc::new(FileTracker::new()),
            spill: SpillPolicy::new(&ws, 16_000),
            bg_jobs: Arc::new(BackgroundJobManager::new()),
            checkpoint_sink: None,
            metadata_sink: None,
        };

        ReadFileTool
            .execute(json!({"path": "a.rs"}), &ctx)
            .await
            .unwrap();
        ReadFileTool
            .execute(json!({"path": "b.rs"}), &ctx)
            .await
            .unwrap();

        // Action #1 is valid, Action #2 has a non-matching hunk -> Action #1 must NOT be written.
        let bad_patch = "*** Begin Patch\n\
*** Update File: a.rs\n\
@@\n\
-fn a() { 1 }\n\
+fn a() { 99 }\n\
*** Update File: b.rs\n\
@@\n\
-fn nonexistent() {}\n\
+fn b() { 88 }\n\
*** End Patch";

        let res = ApplyPatchTool
            .execute(json!({"patch": bad_patch}), &ctx)
            .await;
        assert!(res.is_err());
        assert_eq!(std::fs::read_to_string(&f1).unwrap(), "fn a() { 1 }\n");
        assert_eq!(std::fs::read_to_string(&f2).unwrap(), "fn b() { 2 }\n");

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn write_and_edit_report_total_line_counts() {
        use crate::spill::SpillPolicy;
        use crate::tools::BackgroundJobManager;
        use crate::tracker::FileTracker;
        use std::sync::Arc;

        let ws = std::env::temp_dir().join(format!("rh_line_count_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let ctx = ToolContext {
            workspace: ws.clone(),
            tracker: Arc::new(FileTracker::new()),
            spill: SpillPolicy::new(&ws, 16_000),
            bg_jobs: Arc::new(BackgroundJobManager::new()),
            checkpoint_sink: None,
            metadata_sink: None,
        };

        let w = WriteFileTool
            .execute(json!({"path": "demo.rs", "content": "a\nb\nc\n"}), &ctx)
            .await
            .unwrap();
        assert!(w.ok);
        assert!(w.content.contains("3 total lines"), "got: {}", w.content);

        let e = EditFileTool
            .execute(
                json!({"path": "demo.rs", "old_string": "b\n", "new_string": "b1\nb2\n"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(e.ok);
        assert!(e.content.contains("4 total lines"), "got: {}", e.content);

        let r = WriteFileTool
            .execute(
                json!({"path": "valid.rs", "content": "pub fn add(a:i32,b:i32)->i32{a+b}"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(r.ok);
        assert!(r.content.contains("3 total lines"), "got: {}", r.content);
        let disk = std::fs::read_to_string(ws.join("valid.rs")).unwrap();
        assert_eq!(disk, "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n");

        let _ = std::fs::remove_dir_all(&ws);
    }
}
