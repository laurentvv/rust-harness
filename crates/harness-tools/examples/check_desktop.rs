//! Test only the dedicated local probe through the worker MCP connection.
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
    use serde_json::Value;
    let action_check = std::env::args().any(|arg| arg == "--actions");
    let tool = registry
        .get("computer_use")
        .expect("Enable computer_use in global config");
    let call = async |action: &str, arguments: Value| -> Result<Value> {
        let out = tool
            .execute(json!({"action":action,"arguments":arguments}), &ctx)
            .await?;
        ensure!(out.ok, "{action} failed: {}", out.content);
        Ok(serde_json::from_str(&out.content)?)
    };
    let exe = std::env::current_exe()?.with_file_name("rh-uia-probe.exe");
    let mut child = std::process::Command::new(exe).spawn()?;
    let result = async {
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        let windows = call("semantic_windows", json!({})).await?;
        let rows = windows
            .as_array()
            .or_else(|| windows["result"].as_array())
            .ok_or_else(|| anyhow::anyhow!("expected window list"))?;
        let target = rows
            .iter()
            .find(|r| r["pid"] == child.id() && r["title"] == "RH UIA probe")
            .ok_or_else(|| anyhow::anyhow!("probe not in window list"))?;
        ensure!(
            target["is_focused"] == false,
            "probe should stay in background"
        );
        let id = &target["id"];
        let native_tree = registry
            .get("control_app")
            .unwrap()
            .execute(
                json!({"action":"tree","window_title":target["title"]}),
                &ctx,
            )
            .await?;
        ensure!(
            native_tree.ok && native_tree.content.contains("Verify probe"),
            "native UI Automation did not return the checkbox name"
        );
        println!("Worker read the native UI Automation checkbox name");
        let capture = registry
            .get("take_screenshot")
            .unwrap()
            .execute(json!({"pid":child.id()}), &ctx)
            .await?;
        ensure!(
            capture
                .screenshot_path
                .as_ref()
                .is_some_and(|p| p.is_file()),
            "missing window PNG"
        );
        println!("Worker captured background window");
        let tree = call("semantic_snapshot", json!({"window_id":id})).await?;
        ensure!(
            tree.to_string().contains("Verify probe"),
            "missing checkbox"
        );
        println!("Worker found dedicated probe and checkbox");
        let field = call(
            "semantic_find",
            json!({"window_id":id,"role":"textbox","first":true}),
        )
        .await?;
        let field_ref = &field["match"]["ref_id"];
        ensure!(field_ref.is_string(), "missing textbox ref in {field}");
        let _ = call("semantic_get", json!({"ref":field_ref,"prop":"value"})).await?;
        println!("Worker read the text field");
        if !action_check {
            return Ok::<(), anyhow::Error>(());
        }
        call(
            "semantic_set_value",
            json!({"ref":field_ref,"value":"background"}),
        )
        .await?;
        let check = call(
            "semantic_find",
            json!({"window_id":id,"name":"Verify probe","first":true}),
        )
        .await?;
        let check_ref = &check["match"]["ref_id"];
        ensure!(check_ref.is_string(), "missing checkbox ref");
        call("semantic_click", json!({"ref":check_ref})).await?;
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        let after = call("semantic_windows", json!({})).await?;
        let rows = after
            .as_array()
            .or_else(|| after["result"].as_array())
            .unwrap();
        ensure!(
            rows.iter().any(|r| r["pid"] == child.id()
                && r["title"] == "RH UIA probe verified"
                && r["is_focused"] == false),
            "probe did not verify both actions"
        );
        println!("Verified field value and checkbox state through probe title");
        Ok(())
    }
    .await;
    if child.try_wait()?.is_none() {
        child.kill()?;
    }
    child.wait()?;
    registry.shutdown().await?;
    result
}
