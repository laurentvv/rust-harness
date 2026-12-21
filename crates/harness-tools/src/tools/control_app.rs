use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput};
use anyhow::{Context as _, Result, bail};
use serde_json::{Value, json};

/// Native observation only. The worker must never inject global input, even
/// when a model emits an old action name outside the advertised schema.
pub struct ControlAppTool;

impl Tool for ControlAppTool {
    fn name(&self) -> &'static str {
        "control_app"
    }

    fn description(&self) -> &'static str {
        "Inspect a desktop window's UI Automation tree without taking focus. For actions use computer_use semantic tools."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type":"object","required":["action","window_title"],
            "properties":{
                "action":{"type":"string","enum":["tree"]},
                "window_title":{"type":"string"},
                "max_depth":{"type":"integer"},
                "max_nodes":{"type":"integer"}
            }
        })
    }

    fn is_read_only(&self, _args: &Value) -> bool {
        false
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        _ctx: &'a ToolContext,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            if args["action"] != "tree" {
                bail!(
                    "Physical input and focus changes are disabled. Use computer_use semantic actions."
                );
            }
            let window_title = args["window_title"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("tree requires window_title")?
                .to_owned();
            let max_depth = args
                .get("max_depth")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(12)
                .clamp(1, 25);
            let max_nodes = args
                .get("max_nodes")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(300)
                .clamp(1, 2000);

            let summary = tokio::task::spawn_blocking(move || {
                #[cfg(windows)]
                {
                    crate::tools::control_app_win::run(
                        "tree",
                        Some(&window_title),
                        None,
                        None,
                        0,
                        false,
                        "",
                        "",
                        "",
                        max_depth,
                        max_nodes,
                    )
                }
                #[cfg(not(windows))]
                {
                    let _ = (window_title, max_depth, max_nodes);
                    anyhow::bail!("control_app is currently implemented for Windows only")
                }
            })
            .await
            .context("control_app task panicked")??;
            Ok(ToolOutput::ok(summary))
        })
    }
}

#[cfg(test)]
#[test]
fn native_worker_only_advertises_tree_inspection() {
    assert_eq!(
        ControlAppTool.parameters_schema()["properties"]["action"]["enum"],
        json!(["tree"])
    );
}

#[cfg(all(test, windows))]
mod tests {
    #[test]
    fn key_names_map_to_virtual_keys() {
        use crate::tools::control_app_win::vk_for_key_name;
        assert_eq!(vk_for_key_name("enter"), Some(0x0D));
        assert_eq!(vk_for_key_name("ESCAPE"), Some(0x1B));
        assert_eq!(vk_for_key_name("a"), Some(0x41));
        assert_eq!(vk_for_key_name("F12"), Some(0x7B));
        assert_eq!(vk_for_key_name("arrowdown"), Some(0x28));
        assert_eq!(vk_for_key_name("pagedown"), Some(0x22));
        assert_eq!(vk_for_key_name("nope"), None);
    }
}
