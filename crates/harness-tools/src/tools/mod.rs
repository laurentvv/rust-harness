mod browser;
pub mod control_app;
#[cfg(windows)]
pub mod control_app_win;
pub mod delegate;
pub mod edit;
pub mod git;
mod integrations;
pub mod meta;
pub mod read;
pub mod screenshot;
pub mod search;
pub mod shell;

use crate::readonly_shell::is_readonly_shell_command;
use crate::spill::SpillPolicy;
use crate::tracker::FileTracker;
use anyhow::Result;
use harness_llama::ChatToolDef;
use harness_protocol::{ApprovalMode, CriterionItem, TodoItem};
use serde_json::Value;
use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

pub use shell::BackgroundJobManager;

/// Hook for recording pre/post file snapshots into the checkpoint store.
pub trait CheckpointSink: Send + Sync {
    fn record_file_change(
        &self,
        label: &str,
        path: &std::path::Path,
        existed_before: bool,
        before_content: Option<&str>,
        after_content: Option<&str>,
    ) -> Result<()>;
}

/// Hook for propagating `session_metadata` todo/criteria updates to UI and store.
pub trait MetadataSink: Send + Sync {
    fn update_metadata(&self, todos: Vec<TodoItem>, criteria: Vec<CriterionItem>);
}

/// Shared execution context passed to every tool invocation.
#[derive(Clone)]
pub struct ToolContext {
    pub workspace: PathBuf,
    pub tracker: Arc<FileTracker>,
    pub spill: SpillPolicy,
    pub bg_jobs: Arc<BackgroundJobManager>,
    pub checkpoint_sink: Option<Arc<dyn CheckpointSink>>,
    pub metadata_sink: Option<Arc<dyn MetadataSink>>,
}

/// Standardized result produced by a tool execution.
#[derive(Debug, Clone)]
pub struct ToolOutput {
    pub ok: bool,
    pub content: String,
    pub diff_preview: Option<String>,
    pub spill_path: Option<PathBuf>,
    pub screenshot_path: Option<PathBuf>,
    pub files_touched: Vec<PathBuf>,
}

impl ToolOutput {
    #[must_use]
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            ok: true,
            content: content.into(),
            diff_preview: None,
            spill_path: None,
            screenshot_path: None,
            files_touched: Vec::new(),
        }
    }

    #[must_use]
    pub fn err(content: impl Into<String>) -> Self {
        Self {
            ok: false,
            content: content.into(),
            diff_preview: None,
            spill_path: None,
            screenshot_path: None,
            files_touched: Vec::new(),
        }
    }
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Uniform interface implemented by every native tool.
pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn parameters_schema(&self) -> Value;

    /// Returns `true` if this call can run concurrently in the parallel read-only phase.
    fn is_read_only(&self, args: &Value) -> bool;

    /// Returns `true` if this call requires user approval under `mode`.
    fn requires_approval(&self, args: &Value, mode: ApprovalMode) -> bool {
        if self.is_read_only(args) {
            return false;
        }
        match mode {
            ApprovalMode::Yolo => false,
            ApprovalMode::Plan => true,
            ApprovalMode::AutoEdits => self.name() == "shell",
            ApprovalMode::Safe => true,
        }
    }

    /// Finish outstanding transport cleanup before the worker runtime can exit.
    fn shutdown(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolContext,
    ) -> BoxFuture<'a, Result<ToolOutput>>;
}

/// Registry holding all active tools.
#[derive(Default)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
    order: Vec<String>,
}

impl ToolRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        let name = tool.name().to_owned();
        if !self.tools.contains_key(&name) {
            self.order.push(name.clone());
        }
        self.tools.insert(name, tool);
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.tools.get(name)
    }

    /// Attempt every shutdown even if an earlier transport failed.
    pub async fn shutdown(&self) -> Result<()> {
        let mut result = Ok(());
        for name in &self.order {
            result = result.and(self.tools[name].shutdown().await);
        }
        result
    }

    /// Returns OpenAI/llama.cpp tool definitions in deterministic registration order (KV-cache safe!).
    #[must_use]
    pub fn definitions(&self) -> Vec<ChatToolDef> {
        self.order
            .iter()
            .filter_map(|name| self.tools.get(name))
            .map(|t| ChatToolDef {
                name: t.name().to_owned(),
                description: t.description().to_owned(),
                parameters: t.parameters_schema(),
            })
            .collect()
    }
}

/// Builds the default compact tool registry for local Qwen4-35B-A3B coding sessions.
#[must_use]
pub fn default_tool_registry() -> ToolRegistry {
    let mut reg = common_tools();
    reg.register(Arc::new(delegate::DelegateTaskTool));
    reg
}

/// Each worker owns a fresh MCP session and cannot delegate recursively.
#[must_use]
pub fn worker_tool_registry(config: &harness_protocol::AppConfig) -> ToolRegistry {
    let mut reg = common_tools();
    reg.register(Arc::new(browser::WebApp::default()));
    reg.register(Arc::new(screenshot::TakeScreenshotTool));
    reg.register(Arc::new(control_app::ControlAppTool));
    integrations::register(&mut reg, config);
    reg
}

fn common_tools() -> ToolRegistry {
    let mut reg = ToolRegistry::new();
    reg.register(Arc::new(read::ReadFileTool));
    reg.register(Arc::new(edit::EditFileTool));
    reg.register(Arc::new(edit::WriteFileTool));
    reg.register(Arc::new(edit::ApplyPatchTool));
    reg.register(Arc::new(search::GrepTool));
    reg.register(Arc::new(search::GlobTool));
    reg.register(Arc::new(shell::ShellTool));
    reg.register(Arc::new(git::GitStatusTool));
    reg.register(Arc::new(git::GitDiffTool));
    reg.register(Arc::new(meta::SessionMetadataTool));
    reg.register(Arc::new(meta::SkillLoadTool));

    reg
}

/// Helper used by `shell` to decide read-only status from JSON arguments.
pub(crate) fn shell_args_are_readonly(args: &Value) -> bool {
    let bg = args
        .get("background")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if bg {
        return false;
    }
    args.get("command")
        .and_then(Value::as_str)
        .is_some_and(is_readonly_shell_command)
}
