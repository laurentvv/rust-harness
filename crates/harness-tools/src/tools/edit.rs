use crate::edit_matchers::{
    EditOp, apply_edits_bytes, build_unified_diff, decode_preserve_format, encode_preserve_format,
};
use crate::fsio::write_atomic;
use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput};
use crate::tracker::resolve_workspace_path;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use tracing::warn;

pub struct EditFileTool;
pub struct WriteFileTool;
pub struct ApplyPatchTool;

const ADD_MARKER: &str = "*** Add File: ";
const DELETE_MARKER: &str = "*** Delete File: ";
const UPDATE_MARKER: &str = "*** Update File: ";
const END_MARKER: &str = "*** End Patch";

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

            let original_bytes = ctx.tracker.validate_for_edit(&resolved)?;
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

            write_atomic(&resolved, &final_bytes).await?;
            ctx.tracker.observe_bytes(&resolved, &final_bytes);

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
            // The change is committed: a spill failure must not turn it into a reported error.
            let spill = ctx.spill.apply_or_inline("edit_file", &summary);
            let mut out = ToolOutput::ok(spill.inline_text);
            out.diff_preview = Some(unified_diff);
            out.spill_path = spill.spill_path;
            out.files_touched.push(resolved.clone());
            record_checkpoint(
                ctx,
                &mut out,
                &format!("edit_file {rel_display}"),
                &resolved,
                true,
                Some(on_disk_text(&original_bytes)?),
                Some(on_disk_text(&final_bytes)?),
            );
            Ok(out)
        })
    }
}

/// The text exactly as it sits on disk (BOM and CRLF included). Checkpoints store this form so
/// that `/rewind` restores a file byte for byte instead of normalizing it.
fn on_disk_text(bytes: &[u8]) -> Result<&str> {
    std::str::from_utf8(bytes).context("file is not valid UTF-8 text")
}

/// Records a checkpoint for a committed change and, if that fails, says so in the tool result:
/// a change `/rewind` cannot cover must not look like any other.
fn record_checkpoint(
    ctx: &ToolContext,
    out: &mut ToolOutput,
    label: &str,
    resolved: &Path,
    existed_before: bool,
    before: Option<&str>,
    after: Option<&str>,
) {
    let Some(sink) = &ctx.checkpoint_sink else {
        return;
    };
    if let Err(e) = sink.record_file_change(label, resolved, existed_before, before, after) {
        warn!("Checkpoint `{label}` was not recorded: {e}");
        out.content.push_str(&format!(
            "\n\n[Warning: this change could not be checkpointed ({e}); `/rewind` will not cover it.]"
        ));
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

            let (before_bytes, before_lf, has_bom, uses_crlf) =
                match ctx.tracker.validate_for_write(&resolved)? {
                    Some(bytes) => {
                        let (bom, crlf, lf) = decode_preserve_format(&bytes)?;
                        (Some(bytes), lf, bom, crlf)
                    }
                    None => (None, String::new(), false, false),
                };
            let existed = before_bytes.is_some();

            let raw_lf = content.replace("\r\n", "\n");
            let new_lf = maybe_format_rust_source(&resolved, &raw_lf).await;
            let bytes = encode_preserve_format(has_bom, uses_crlf, &new_lf);
            write_atomic(&resolved, &bytes).await?;
            ctx.tracker.observe_bytes(&resolved, &bytes);

            let rel_display = resolved
                .strip_prefix(&ctx.workspace)
                .unwrap_or(&resolved)
                .to_string_lossy()
                .into_owned();

            let (unified_diff, added, removed) =
                build_unified_diff(&before_lf, &new_lf, &rel_display);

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
            out.files_touched.push(resolved.clone());
            record_checkpoint(
                ctx,
                &mut out,
                &format!("write_file {rel_display}"),
                &resolved,
                existed,
                before_bytes.as_deref().map(on_disk_text).transpose()?,
                Some(on_disk_text(&bytes)?),
            );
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
            let mut prepared: Vec<PreparedPatch> = Vec::with_capacity(resolved_actions.len());
            for (resolved, action) in resolved_actions {
                match action {
                    PatchAction::Add { path, content } => {
                        let before = ctx.tracker.validate_for_write(&resolved)?;
                        let (had_bom, had_crlf, before_lf) = decode_optional(&before)?;
                        let raw_lf = content.replace("\r\n", "\n");
                        let lf = maybe_format_rust_source(&resolved, &raw_lf).await;
                        let total_lines = lf.lines().count();
                        let encoded = encode_preserve_format(had_bom, had_crlf, &lf);
                        let (diff, added, _) = build_unified_diff(&before_lf, &lf, &path);
                        prepared.push(PreparedPatch {
                            summary: format!("A {path} (+{added}, {total_lines} total lines)"),
                            label: format!("apply_patch add {path}"),
                            resolved,
                            before,
                            after: Some(encoded),
                            diff,
                        });
                    }
                    PatchAction::Delete { path } => {
                        let before = ctx.tracker.validate_for_edit(&resolved)?;
                        prepared.push(PreparedPatch {
                            summary: format!("D {path}"),
                            label: format!("apply_patch delete {path}"),
                            resolved,
                            before: Some(before),
                            after: None,
                            diff: String::new(),
                        });
                    }
                    PatchAction::Update { path, hunks } => {
                        let before = ctx.tracker.validate_for_edit(&resolved)?;
                        let (had_bom, had_crlf, before_lf) = decode_preserve_format(&before)?;
                        let ops = hunks_to_edit_ops(&hunks)?;
                        let applied = apply_edits_bytes(&before, &ops, false, &path)?;
                        let final_lf =
                            maybe_format_rust_source(&resolved, &applied.updated_text_lf).await;
                        let final_bytes = encode_preserve_format(had_bom, had_crlf, &final_lf);
                        let (diff, added_lines, removed_lines) =
                            build_unified_diff(&before_lf, &final_lf, &path);
                        let total_lines = final_lf.lines().count();
                        prepared.push(PreparedPatch {
                            summary: format!(
                                "M {path} (+{added_lines} / -{removed_lines}, {total_lines} total lines)"
                            ),
                            label: format!("apply_patch update {path}"),
                            resolved,
                            before: Some(before),
                            after: Some(final_bytes),
                            diff,
                        });
                    }
                }
            }

            // Phase 2: Commit the validated changes and record their checkpoints. Each file
            // write is atomic on its own; should a later file fail, the ones already written
            // are restored from their pre-images so the patch stays all-or-nothing.
            let total = prepared.len();
            let mut summary_lines = Vec::with_capacity(total);
            let mut combined_diff = String::new();
            let mut touched: Vec<PathBuf> = Vec::with_capacity(total);
            let mut committed: Vec<&PreparedPatch> = Vec::with_capacity(total);
            let mut failure = None;
            for item in &prepared {
                match commit_patch_item(ctx, item).await {
                    Ok((summary, diff)) => {
                        summary_lines.push(summary);
                        combined_diff.push_str(&diff);
                        touched.push(item.resolved.clone());
                        committed.push(item);
                    }
                    Err(e) => {
                        failure = Some((item.label.clone(), e));
                        break;
                    }
                }
            }
            if let Some((label, e)) = failure {
                let unrestorable = rollback_committed(ctx, &committed).await;
                let mut message = format!(
                    "Patch aborted while writing `{label}` ({} of {total} files done); the files already written were restored to their previous content.",
                    committed.len()
                );
                if !unrestorable.is_empty() {
                    message.push_str(&format!(" Could NOT restore: {}.", unrestorable.join(", ")));
                }
                bail!("{message} Cause: {e}");
            }

            let body = format!(
                "Patch applied:\n{}\n\n{}",
                summary_lines.join("\n"),
                combined_diff
            );
            // Every file is committed: a spill failure must not turn the patch into an error.
            let spill = ctx.spill.apply_or_inline("apply_patch", &body);
            let mut out = ToolOutput::ok(spill.inline_text);
            out.diff_preview = Some(combined_diff);
            out.spill_path = spill.spill_path;
            out.files_touched = touched;
            Ok(out)
        })
    }
}

/// One file action of a patch, fully validated and ready to be written.
struct PreparedPatch {
    resolved: PathBuf,
    /// Exact bytes on disk before the patch (`None`: the file did not exist).
    before: Option<Vec<u8>>,
    /// Bytes the patch leaves on disk (`None`: the file is deleted).
    after: Option<Vec<u8>>,
    label: String,
    summary: String,
    diff: String,
}

/// `(BOM, CRLF, LF text)` of a file that may not exist yet.
fn decode_optional(bytes: &Option<Vec<u8>>) -> Result<(bool, bool, String)> {
    Ok(match bytes {
        Some(b) => decode_preserve_format(b)?,
        None => (false, false, String::new()),
    })
}

/// Writes one prepared patch item to disk, observes it and records its checkpoint. Returns the
/// `(summary, diff)` pair of the item for the tool report.
async fn commit_patch_item(ctx: &ToolContext, item: &PreparedPatch) -> Result<(String, String)> {
    match &item.after {
        Some(bytes) => {
            write_atomic(&item.resolved, bytes).await?;
            ctx.tracker.observe_bytes(&item.resolved, bytes);
        }
        None => {
            tokio::fs::remove_file(&item.resolved)
                .await
                .with_context(|| format!("failed to delete {}", item.resolved.display()))?;
            ctx.tracker.observe_absent(&item.resolved);
        }
    }
    let mut out = ToolOutput::ok(String::new());
    record_checkpoint(
        ctx,
        &mut out,
        &item.label,
        &item.resolved,
        item.before.is_some(),
        item.before.as_deref().map(on_disk_text).transpose()?,
        item.after.as_deref().map(on_disk_text).transpose()?,
    );
    Ok((item.summary.clone(), item.diff.clone()))
}

/// Restores the files a patch had already written when a later one failed, newest commit
/// first. Returns the paths that could not be restored.
async fn rollback_committed(ctx: &ToolContext, committed: &[&PreparedPatch]) -> Vec<String> {
    let mut unrestorable = Vec::new();
    for item in committed.iter().rev() {
        let outcome: Result<()> = match &item.before {
            Some(bytes) => write_atomic(&item.resolved, bytes).await.map(|_| {
                ctx.tracker.observe_bytes(&item.resolved, bytes);
            }),
            None => tokio::fs::remove_file(&item.resolved)
                .await
                .map(|_| {
                    ctx.tracker.observe_absent(&item.resolved);
                })
                .map_err(anyhow::Error::from),
        };
        match outcome {
            Ok(()) => {
                // Keep the session's view of the file truthful: it is back to its pre-image.
                let mut out = ToolOutput::ok(String::new());
                record_checkpoint(
                    ctx,
                    &mut out,
                    &format!("{} (rolled back)", item.label),
                    &item.resolved,
                    item.before.is_some(),
                    item.after
                        .as_deref()
                        .map(on_disk_text)
                        .transpose()
                        .ok()
                        .flatten(),
                    item.before
                        .as_deref()
                        .map(on_disk_text)
                        .transpose()
                        .ok()
                        .flatten(),
                );
            }
            Err(e) => unrestorable.push(format!("{} ({e})", item.resolved.display())),
        }
    }
    unrestorable
}

/// True for the lines that open a file block or close the patch. Anything else that happens to
/// start with `*** ` (markdown, a nested marker…) is ordinary content.
fn is_block_boundary(line: &str) -> bool {
    line.starts_with(ADD_MARKER)
        || line.starts_with(DELETE_MARKER)
        || line.starts_with(UPDATE_MARKER)
        || line.trim() == END_MARKER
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
        .rposition(|l| l.trim() == END_MARKER)
        .ok_or_else(|| anyhow::anyhow!("Missing `*** End Patch` marker"))?;
    if end_idx <= start_idx {
        bail!("Invalid patch boundaries");
    }

    let mut actions = Vec::new();
    let mut i = start_idx + 1;
    while i < end_idx {
        let line = lines[i];
        if let Some(path) = line.strip_prefix(ADD_MARKER) {
            i += 1;
            let mut buf = Vec::new();
            while i < end_idx && !is_block_boundary(lines[i]) {
                let l = lines[i];
                buf.push(l.strip_prefix('+').unwrap_or(l));
                i += 1;
            }
            let mut content = buf.join("\n");
            if !content.is_empty() && !content.ends_with('\n') {
                content.push('\n');
            }
            actions.push(PatchAction::Add {
                path: path.trim().to_owned(),
                content,
            });
        } else if let Some(path) = line.strip_prefix(DELETE_MARKER) {
            i += 1;
            actions.push(PatchAction::Delete {
                path: path.trim().to_owned(),
            });
        } else if let Some(path) = line.strip_prefix(UPDATE_MARKER) {
            i += 1;
            let mut hunks: Vec<Vec<String>> = Vec::new();
            let mut current_hunk: Vec<String> = Vec::new();
            while i < end_idx && !is_block_boundary(lines[i]) {
                let l = lines[i];
                if l.starts_with("@@") {
                    if !current_hunk.is_empty() {
                        hunks.push(std::mem::take(&mut current_hunk));
                    }
                } else if l.starts_with([' ', '+', '-']) {
                    current_hunk.push(l.to_owned());
                } else if l.is_empty() {
                    // Preserve blank context lines whose trailing space was stripped; blanks
                    // before the first hunk line are only layout.
                    if !current_hunk.is_empty() {
                        current_hunk.push(" ".to_owned());
                    }
                } else {
                    // Without its prefix the line would silently vanish from the patch (or
                    // narrow the context) while the tool reports success.
                    bail!(
                        "Update File '{}': line {} is missing its ' ', '+' or '-' prefix: {l:?}",
                        path.trim(),
                        i + 1
                    );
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
        } else if line.trim().is_empty() {
            i += 1;
        } else {
            // Unknown directives used to be skipped, quietly applying only part of a patch.
            bail!(
                "Unexpected line in patch (expected `{ADD_MARKER}`, `{DELETE_MARKER}`, `{UPDATE_MARKER}` or `{END_MARKER}`): {line:?}"
            );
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
    use crate::spill::SpillPolicy;
    use crate::tools::{BackgroundJobManager, CheckpointSink, Tool};
    use crate::tracker::FileTracker;
    use parking_lot::Mutex;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    /// Checkpoint sink keeping everything it is asked to record.
    type RecordedChange = (String, bool, Option<String>, Option<String>);

    #[derive(Default)]
    struct RecordingSink(Mutex<Vec<RecordedChange>>);

    impl CheckpointSink for RecordingSink {
        fn record_file_change(
            &self,
            label: &str,
            _path: &Path,
            existed_before: bool,
            before_content: Option<&str>,
            after_content: Option<&str>,
        ) -> Result<()> {
            self.0.lock().push((
                label.to_owned(),
                existed_before,
                before_content.map(ToOwned::to_owned),
                after_content.map(ToOwned::to_owned),
            ));
            Ok(())
        }
    }

    fn temp_workspace(tag: &str) -> PathBuf {
        let ws = std::env::temp_dir().join(format!("rh_{tag}_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&ws).expect("create workspace");
        ws
    }

    fn test_context(ws: &Path, sink: Option<Arc<RecordingSink>>) -> ToolContext {
        ToolContext {
            workspace: ws.to_path_buf(),
            tracker: Arc::new(FileTracker::new()),
            spill: SpillPolicy::new(ws, 16_000),
            bg_jobs: Arc::new(BackgroundJobManager::new()),
            checkpoint_sink: sink.map(|s| s as Arc<dyn CheckpointSink>),
            metadata_sink: None,
        }
    }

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
        use crate::tools::read::ReadFileTool;

        let ws = std::env::temp_dir().join(format!("rh_edit_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let file = ws.join("lib.rs");
        std::fs::write(&file, "fn one() {}\nfn two() {}\n").unwrap();

        let ctx = test_context(&ws, None);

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
        use crate::tools::read::ReadFileTool;

        let ws = std::env::temp_dir().join(format!("rh_patch_atomic_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let f1 = ws.join("a.rs");
        let f2 = ws.join("b.rs");
        std::fs::write(&f1, "fn a() { 1 }\n").unwrap();
        std::fs::write(&f2, "fn b() { 2 }\n").unwrap();

        let ctx = test_context(&ws, None);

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
        let ws = std::env::temp_dir().join(format!("rh_line_count_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let ctx = test_context(&ws, None);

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

    #[tokio::test]
    async fn checkpoints_keep_bom_and_crlf_for_rewind() {
        let ws = temp_workspace("checkpoint_bytes");
        let file = ws.join("notes.txt");
        std::fs::write(&file, b"\xEF\xBB\xBFline one\r\nline two\r\n").unwrap();
        let sink = Arc::new(RecordingSink::default());
        let ctx = test_context(&ws, Some(sink.clone()));
        use crate::tools::read::ReadFileTool;
        ReadFileTool
            .execute(json!({"path": "notes.txt"}), &ctx)
            .await
            .unwrap();
        EditFileTool
            .execute(
                json!({"path": "notes.txt", "old_string": "two", "new_string": "three"}),
                &ctx,
            )
            .await
            .unwrap();

        // The file kept its format on disk…
        assert_eq!(
            std::fs::read(&file).unwrap(),
            b"\xEF\xBB\xBFline one\r\nline three\r\n"
        );
        // …and so must the snapshots a rewind restores from: byte for byte, not LF-normalized.
        let recorded = sink.0.lock();
        assert_eq!(recorded.len(), 1);
        let (label, existed, before, after) = &recorded[0];
        assert!(label.starts_with("edit_file notes.txt") && *existed);
        assert_eq!(before.as_deref(), Some("\u{FEFF}line one\r\nline two\r\n"));
        assert_eq!(after.as_deref(), Some("\u{FEFF}line one\r\nline three\r\n"));
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn patch_parser_refuses_lines_it_would_silently_drop() {
        let unprefixed = "*** Begin Patch\n*** Update File: a.txt\n@@\n keep\n-lost\n+found\noops\n*** End Patch";
        let err = parse_structured_patch(unprefixed).unwrap_err().to_string();
        assert!(err.contains("missing its"), "{err}");

        let unknown = "*** Begin Patch\n*** Move File: a.txt\n*** End Patch";
        let err = parse_structured_patch(unknown).unwrap_err().to_string();
        assert!(err.contains("Unexpected line"), "{err}");
    }

    #[test]
    fn patch_parser_keeps_stars_in_added_content() {
        let patch = "*** Begin Patch\n*** Add File: doc.md\n+# Title\n***bold*** text\n*** Update File: b.txt\n@@\n-a\n+b\n*** End Patch";
        let actions = parse_structured_patch(patch).unwrap();
        match &actions[0] {
            PatchAction::Add { path, content } => {
                assert_eq!(path, "doc.md");
                assert_eq!(content, "# Title\n***bold*** text\n");
            }
            other => panic!("expected an add action, got {other:?}"),
        }
        assert!(matches!(actions[1], PatchAction::Update { .. }));
    }

    #[tokio::test]
    async fn apply_patch_rolls_back_when_a_later_file_cannot_be_written() {
        use crate::tools::read::ReadFileTool;
        let ws = temp_workspace("patch_rollback");
        let first = ws.join("first.txt");
        std::fs::write(&first, "first\n").unwrap();
        // `blocker` is a plain file: nothing can be written "inside" it.
        std::fs::write(ws.join("blocker"), "not a dir\n").unwrap();
        let ctx = test_context(&ws, None);
        ReadFileTool
            .execute(json!({"path": "first.txt"}), &ctx)
            .await
            .unwrap();

        let patch = "*** Begin Patch\n*** Update File: first.txt\n@@\n-first\n+second\n*** Add File: blocker/child.txt\n+boom\n*** End Patch";
        let err = ApplyPatchTool
            .execute(json!({"patch": patch}), &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("restored"), "{err}");
        assert_eq!(std::fs::read_to_string(&first).unwrap(), "first\n");
        assert!(!ws.join("blocker").join("child.txt").exists());
        let _ = std::fs::remove_dir_all(&ws);
    }
}
