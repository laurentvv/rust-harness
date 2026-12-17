use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput};
use anyhow::{Context, Result, bail};
use harness_protocol::{CriterionItem, TodoItem};
use serde_json::{Value, json};

pub struct SessionMetadataTool;
pub struct SkillLoadTool;

/// Built-in skills shipped with `rust-harness` (always loadable via `skill_load`,
/// and overridable by placing `.rust-harness/skills/<name>/SKILL.md` in the workspace).
pub const BUILTIN_SKILL_NAMES: &[&str] = &["windows-powershell"];

/// Returns the embedded Markdown content for a built-in skill, if any.
#[must_use]
pub fn builtin_skill_content(name: &str) -> Option<&'static str> {
    match name {
        "windows-powershell" => Some(WINDOWS_POWERSHELL_SKILL),
        _ => None,
    }
}

const WINDOWS_POWERSHELL_SKILL: &str = "\
# Windows PowerShell 5.1 Skill

The `shell` tool runs **Windows PowerShell 5.1** (`powershell.exe -NoProfile -NonInteractive`).

## Essential Rules
- **Command chaining**: `&&` and `||` are syntax errors in PowerShell 5.1. Use `;` and check `$LASTEXITCODE` (for native binaries) or `$?` (for cmdlets):
  - `cargo check; if ($LASTEXITCODE -eq 0) { cargo test }`
- **Never append `2>&1`** (not even when piping like `cargo test 2>&1 | Select-Object -Last 25`): `shell` already captures stdout and stderr separately and truncates large outputs safely. Appending `2>&1` to native tools (`cargo`, `git`, `rustc`, `python`) causes PowerShell 5.1 to wrap stderr lines as `NativeCommandError` and exit with code 1 even when the command succeeded. Use `cargo test -q` directly instead.
- **Line breaks & escapes**: PowerShell uses backtick escapes (`` `n ``, `` `r`n ``, `` `t ``) inside double-quoted strings — NEVER `\n` (which is literal two characters in PowerShell!).
- **Cargo workspaces**: Always use `cargo check` / `cargo test` / `cargo clippy` instead of bare `rustc` (bare `rustc` drops stray `.rlib`/`.pdb`/`.exe` files in the project root).
- **Prefer dedicated tools over shell file I/O**: Use `read_file`, `write_file`, `edit_file`, `glob`, and `grep` instead of `cat`, `sed`, `Out-File`, or `>` (PowerShell 5.1 `>` writes UTF-16LE with BOM).

## POSIX -> PowerShell 5.1 Equivalents
- `ls -la` -> `Get-ChildItem -Force`
- `head -n 20 file` -> `Get-Content file -TotalCount 20`
- `tail -n 20 file` -> `Get-Content file -Tail 20`
- `wc -l file` -> `(Get-Content file).Count`
- `rm -rf dir` -> `Remove-Item -Recurse -Force dir`
- `mkdir -p a/b` -> `New-Item -ItemType Directory -Force -Path a/b`
- `grep -rn pat dir` -> `Select-String -Path dir\\* -Pattern pat` (or prefer the `grep` tool)
- `which cmd` -> `(Get-Command cmd).Source`
- Env var (one command): `$env:RUST_LOG='debug'; cargo test`

## Quoting & Paths
- Quote paths containing spaces: `'C:\\Program Files\\...'` (literal) or `\"...\"` (interpolated).
- Escape `$` inside double quotes as `` `$ `` or use single quotes `'...'`.
";

impl Tool for SessionMetadataTool {
    fn name(&self) -> &'static str {
        "session_metadata"
    }

    fn description(&self) -> &'static str {
        "Update live task todos and acceptance criteria displayed in the UI."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": { "type": "string" },
                            "content": { "type": "string" },
                            "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] }
                        },
                        "required": ["id", "content", "status"]
                    }
                },
                "criteria": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": { "type": "string" },
                            "description": { "type": "string" },
                            "met": { "type": "boolean" }
                        },
                        "required": ["id", "description", "met"]
                    }
                }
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
            let todos: Vec<TodoItem> = match args.get("todos") {
                Some(v) => serde_json::from_value(v.clone()).context("invalid todos")?,
                None => Vec::new(),
            };
            let criteria: Vec<CriterionItem> = match args.get("criteria") {
                Some(v) => serde_json::from_value(v.clone()).context("invalid criteria")?,
                None => Vec::new(),
            };
            let t_count = todos.len();
            let c_count = criteria.len();
            if let Some(sink) = &ctx.metadata_sink {
                sink.update_metadata(todos, criteria);
            }
            Ok(ToolOutput::ok(format!(
                "Updated session metadata ({t_count} todos, {c_count} criteria)."
            )))
        })
    }
}

impl Tool for SkillLoadTool {
    fn name(&self) -> &'static str {
        "skill_load"
    }

    fn description(&self) -> &'static str {
        "Load an on-demand workflow skill from `.rust-harness/skills/<name>/SKILL.md` or built-in skills (e.g. `windows-powershell`)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": { "type": "string", "description": "Skill name (workspace `.rust-harness/skills/<name>/` or built-in such as `windows-powershell`)." }
            },
            "required": ["name"]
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
            let name = args
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("missing required parameter `name`"))?;
            if name.is_empty()
                || !name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
            {
                bail!("Invalid skill name `{name}` (allowed: ASCII letters, digits, '-', '_')");
            }
            let rel = format!(".rust-harness/skills/{name}/SKILL.md");
            let path = crate::tracker::resolve_workspace_path(&ctx.workspace, &rel)?;
            let content = if path.exists() {
                tokio::fs::read_to_string(&path)
                    .await
                    .with_context(|| format!("failed to read skill {}", path.display()))?
            } else if let Some(builtin) = builtin_skill_content(name) {
                builtin.to_owned()
            } else {
                bail!("Skill `{name}` not found at {}", path.display());
            };
            let spill = ctx.spill.apply("skill_load", &content)?;
            let mut out = ToolOutput::ok(spill.inline_text);
            out.spill_path = spill.spill_path;
            Ok(out)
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
    async fn skill_load_returns_builtin_windows_powershell() {
        let dir =
            std::env::temp_dir().join(format!("rust_harness_skill_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ToolContext {
            workspace: dir.clone(),
            tracker: Arc::new(FileTracker::default()),
            spill: SpillPolicy::new(&dir, 12_000),
            bg_jobs: Arc::new(BackgroundJobManager::new()),
            checkpoint_sink: None,
            metadata_sink: None,
        };
        let out = SkillLoadTool
            .execute(json!({"name": "windows-powershell"}), &ctx)
            .await
            .unwrap();
        assert!(out.ok);
        assert!(out.content.contains("Windows PowerShell 5.1"));
        assert!(out.content.contains("2>&1"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
