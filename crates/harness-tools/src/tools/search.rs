use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput};
use crate::tracker::resolve_workspace_path;
use anyhow::{Context, Result};
use globset::{Glob, GlobSetBuilder};
use grep_regex::RegexMatcherBuilder;
use grep_searcher::sinks::UTF8;
use grep_searcher::{BinaryDetection, SearcherBuilder};
use ignore::WalkBuilder;
use serde_json::{Value, json};
use std::time::SystemTime;

pub struct GrepTool;
pub struct GlobTool;

impl Tool for GrepTool {
    fn name(&self) -> &'static str {
        "grep"
    }

    fn description(&self) -> &'static str {
        "Fast ripgrep-powered regex search across workspace files (respects .gitignore)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Regex pattern to search for." },
                "path": { "type": "string", "description": "Optional subdirectory or file (default workspace root)." },
                "glob": { "type": "string", "description": "Optional filename glob filter, e.g. '*.rs'." },
                "case_insensitive": { "type": "boolean", "description": "Case-insensitive search (default false)." },
                "max_results": { "type": "integer", "description": "Maximum matches to return (default 100)." }
            },
            "required": ["pattern"]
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
            let pattern = args
                .get("pattern")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("missing required parameter `pattern`"))?
                .to_owned();
            let raw_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
            let glob_filter = args
                .get("glob")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let case_insensitive = args
                .get("case_insensitive")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let max_results = args
                .get("max_results")
                .and_then(Value::as_u64)
                .map_or(100usize, |n| (n as usize).clamp(1, 500));

            let root = resolve_workspace_path(&ctx.workspace, raw_path)?;
            let workspace = ctx.workspace.clone();

            let result_text = tokio::task::spawn_blocking(move || -> Result<String> {
                let matcher = RegexMatcherBuilder::new()
                    .case_insensitive(case_insensitive)
                    .build(&pattern)
                    .with_context(|| format!("invalid regex `{pattern}`"))?;

                let glob_matcher = if let Some(g) = &glob_filter {
                    let mut b = GlobSetBuilder::new();
                    b.add(Glob::new(g).with_context(|| format!("invalid glob `{g}`"))?);
                    Some(b.build()?)
                } else {
                    None
                };

                let mut searcher = SearcherBuilder::new()
                    .binary_detection(BinaryDetection::quit(0))
                    .line_number(true)
                    .build();

                let mut hits = Vec::new();
                let mut truncated = false;

                let walker = WalkBuilder::new(&root)
                    .hidden(true)
                    .git_ignore(true)
                    .git_global(true)
                    .require_git(false)
                    .build();

                for entry in walker.flatten() {
                    if !entry.file_type().is_some_and(|ft| ft.is_file()) {
                        continue;
                    }
                    let path = entry.path();
                    if let Some(gs) = &glob_matcher {
                        let name_match = path.file_name().is_some_and(|n| gs.is_match(n));
                        let rel_match = path.strip_prefix(&workspace).is_ok_and(|r| gs.is_match(r));
                        if !name_match && !rel_match {
                            continue;
                        }
                    }

                    let rel = path
                        .strip_prefix(&workspace)
                        .unwrap_or(path)
                        .to_string_lossy()
                        .into_owned();

                    let _ = searcher.search_path(
                        &matcher,
                        path,
                        UTF8(|line_num, line| {
                            if hits.len() >= max_results {
                                truncated = true;
                                return Ok(false);
                            }
                            let clean_line = line.trim_end_matches(['\r', '\n']);
                            let clipped: String = clean_line.chars().take(240).collect();
                            hits.push(format!("{rel}:{line_num}: {clipped}"));
                            Ok(true)
                        }),
                    );
                    if truncated {
                        break;
                    }
                }

                if hits.is_empty() {
                    Ok("No matches found.".to_owned())
                } else {
                    let mut out = hits.join("\n");
                    if truncated {
                        out.push_str(&format!("\n\n[Truncated at {max_results} matches]"));
                    }
                    Ok(out)
                }
            })
            .await??;

            let spill = ctx.spill.apply("grep", &result_text)?;
            let mut out = ToolOutput::ok(spill.inline_text);
            out.spill_path = spill.spill_path;
            Ok(out)
        })
    }
}

impl Tool for GlobTool {
    fn name(&self) -> &'static str {
        "glob"
    }

    fn description(&self) -> &'static str {
        "Find files matching a glob pattern inside the workspace (respects .gitignore, sorted by newest first)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Glob pattern such as '**/*.rs' or 'Cargo.toml'." },
                "path": { "type": "string", "description": "Optional directory root (default workspace root)." },
                "limit": { "type": "integer", "description": "Max files to return (default 200)." }
            },
            "required": ["pattern"]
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
            let pattern = args
                .get("pattern")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("missing required parameter `pattern`"))?
                .to_owned();
            let raw_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .map_or(200usize, |n| (n as usize).clamp(1, 1000));

            let root = resolve_workspace_path(&ctx.workspace, raw_path)?;
            let workspace = ctx.workspace.clone();

            let result_text = tokio::task::spawn_blocking(move || -> Result<String> {
                let mut builder = GlobSetBuilder::new();
                builder
                    .add(Glob::new(&pattern).with_context(|| format!("invalid glob `{pattern}`"))?);
                let set = builder.build()?;

                let mut files: Vec<(SystemTime, String)> = Vec::new();
                let walker = WalkBuilder::new(&root)
                    .hidden(true)
                    .git_ignore(true)
                    .git_global(true)
                    .require_git(false)
                    .build();

                for entry in walker.flatten() {
                    if !entry.file_type().is_some_and(|ft| ft.is_file()) {
                        continue;
                    }
                    let path = entry.path();
                    let rel = path.strip_prefix(&workspace).unwrap_or(path);
                    let rel_slash = rel.to_string_lossy().replace('\\', "/");
                    let name_only = path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    if set.is_match(&rel_slash) || set.is_match(&name_only) {
                        let mtime = entry
                            .metadata()
                            .ok()
                            .and_then(|m| m.modified().ok())
                            .unwrap_or(SystemTime::UNIX_EPOCH);
                        files.push((mtime, rel_slash));
                    }
                }

                files.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let total = files.len();
                let listed: Vec<String> = files.into_iter().take(limit).map(|(_, p)| p).collect();
                if listed.is_empty() {
                    Ok("No matching files found.".to_owned())
                } else {
                    let mut out = listed.join("\n");
                    if total > limit {
                        out.push_str(&format!("\n\n[Showing {limit} of {total} matches]"));
                    }
                    Ok(out)
                }
            })
            .await??;

            Ok(ToolOutput::ok(result_text))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spill::SpillPolicy;
    use crate::tools::BackgroundJobManager;
    use crate::tracker::FileTracker;
    use std::sync::Arc;

    #[tokio::test]
    async fn grep_and_glob_respect_gitignore() {
        let ws = std::env::temp_dir().join(format!("rh_search_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(ws.join("src")).unwrap();
        std::fs::create_dir_all(ws.join("ignored_dir")).unwrap();
        std::fs::write(ws.join(".gitignore"), "ignored_dir/\n").unwrap();
        std::fs::write(ws.join("src/lib.rs"), "pub fn needle_fn() {}\n").unwrap();
        std::fs::write(ws.join("ignored_dir/secret.rs"), "pub fn needle_fn() {}\n").unwrap();

        let ctx = ToolContext {
            workspace: ws.clone(),
            tracker: Arc::new(FileTracker::new()),
            spill: SpillPolicy::new(&ws, 8000),
            bg_jobs: Arc::new(BackgroundJobManager::new()),
            checkpoint_sink: None,
            metadata_sink: None,
        };

        let grep_res = GrepTool
            .execute(json!({"pattern": "needle_fn"}), &ctx)
            .await
            .unwrap();
        assert!(grep_res.content.contains("src"));
        assert!(!grep_res.content.contains("ignored_dir"));

        let glob_res = GlobTool
            .execute(json!({"pattern": "**/*.rs"}), &ctx)
            .await
            .unwrap();
        assert!(glob_res.content.contains("src/lib.rs"));
        assert!(!glob_res.content.contains("ignored_dir"));

        let _ = std::fs::remove_dir_all(&ws);
    }
}
