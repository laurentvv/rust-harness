//! Explicit live smoke check. Sends public Rust queries, never keyboard or mouse input.
use anyhow::{Result, ensure};
use harness_protocol::AppConfig;
use harness_tools::{
    BackgroundJobManager, FileTracker, SpillPolicy, ToolContext, worker_tool_registry,
};
use serde_json::json;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<()> {
    let registry = worker_tool_registry(&AppConfig::load_global()?);
    let workspace = std::env::current_dir()?;
    let ctx = ToolContext {
        spill: SpillPolicy::new(&workspace, 100000),
        workspace,
        tracker: Arc::new(FileTracker::new()),
        bg_jobs: Arc::new(BackgroundJobManager::new()),
        checkpoint_sink: None,
        metadata_sink: None,
    };
    let mut failed = false;
    for (name, args, expected) in [
        (
            "computer_use",
            json!({"action":"semantic_click","describe":true}),
            "ref",
        ),
        (
            "computer_use",
            json!({"action":"get_screen_state","arguments":{"tree_max":5}}),
            "manual",
        ),
        (
            "computer_use",
            json!({"action":"screenshot","arguments":{"region":[0,0,64,64]}}),
            "path",
        ),
        (
            "web_search",
            json!({"action":"search","mode":"crates","q":"tokio","limit":1}),
            "tokio",
        ),
        (
            "web_search",
            json!({"action":"read","url":"https://docs.rs/tokio/","max_chars":1000}),
            "tokio",
        ),
        (
            "context7",
            json!({"action":"resolve-library-id","libraryName":"tokio","query":"Tokio sleep in Rust"}),
            "tokio",
        ),
        (
            "context7",
            json!({"action":"query-docs","libraryId":"/tokio-rs/tokio","query":"Tokio sleep in Rust"}),
            "sleep",
        ),
    ] {
        let Some(tool) = registry.get(name) else {
            anyhow::bail!("{name} disabled")
        };
        let action = args["action"].clone();
        match tool.execute(args, &ctx).await {
            Ok(out)
                if out.ok
                    && out.content.to_lowercase().contains(expected)
                    && (action != "screenshot"
                        || out.screenshot_path.as_ref().is_some_and(|p| p.is_file())) =>
            {
                println!("{name} {action} OK")
            }
            Ok(out) => {
                failed = true;
                eprintln!(
                    "{name} {action} unexpected response ({} bytes)",
                    out.content.len()
                );
            }
            Err(err) => {
                failed = true;
                eprintln!("{name} {action} failed {err:#}");
            }
        }
    }
    registry.shutdown().await?;
    ensure!(!failed, "integration checks failed");
    Ok(())
}
