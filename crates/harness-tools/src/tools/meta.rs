use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput};
use anyhow::{Context, Result, bail};
use harness_protocol::{CriterionItem, TodoItem};
use serde_json::{Value, json};

pub struct SessionMetadataTool;
pub struct SkillLoadTool;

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
        "Load an on-demand workflow skill from `.rust-harness/skills/<name>/SKILL.md`."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": { "type": "string", "description": "Skill directory name under `.rust-harness/skills/`." }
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
            if name.contains('/') || name.contains('\\') || name.contains("..") {
                bail!("Invalid skill name `{name}`");
            }
            let path = ctx
                .workspace
                .join(".rust-harness")
                .join("skills")
                .join(name)
                .join("SKILL.md");
            if !path.exists() {
                bail!("Skill `{name}` not found at {}", path.display());
            }
            let content = tokio::fs::read_to_string(&path)
                .await
                .with_context(|| format!("failed to read skill {}", path.display()))?;
            Ok(ToolOutput::ok(content))
        })
    }
}
