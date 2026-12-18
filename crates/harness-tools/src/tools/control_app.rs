use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput};
use anyhow::{Context as _, Result, bail};
use serde_json::{Value, json};

/// Lets the model operate an application window it created: bring it to the
/// foreground, click at coordinates (same space as `take_screenshot` window
/// captures), send keyboard input, and read the UI Automation tree so clicks
/// can target widgets instead of raw pixels. Windows implementation.
pub struct ControlAppTool;

impl Tool for ControlAppTool {
    fn name(&self) -> &'static str {
        "control_app"
    }

    fn description(&self) -> &'static str {
        "Operate an application window (by case-insensitive `window_title` substring): focus it, click at window-relative coordinates (matching take_screenshot captures), send keyboard input, scroll, or read the UI Automation tree (`tree`) to find widgets by name and click them by element id (`click_ref`)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["focus", "click", "double_click", "right_click", "move", "scroll", "type", "key", "tree", "click_ref"],
                    "description": "focus: bring the window to the foreground. click/double_click/right_click: press at window-relative x,y. move: move the pointer. scroll: wheel by amount notches. type: send literal text. key: send key names or combos. tree: dump the UI Automation tree with element ids. click_ref: click the center of an element by id."
                },
                "window_title": {
                    "type": "string",
                    "description": "Case-insensitive substring of the target window title. Focused first when present."
                },
                "x": { "type": "integer", "description": "Window-relative x in screenshot pixels." },
                "y": { "type": "integer", "description": "Window-relative y in screenshot pixels." },
                "amount": { "type": "integer", "description": "Scroll notches (positive = up); signed." },
                "horizontal": { "type": "boolean", "description": "Scroll horizontally (default false)." },
                "text": { "type": "string", "description": "Literal text for `type`." },
                "keys": {
                    "type": "string",
                    "description": "Key name or '+'-separated combo for `key`: enter, tab, space, escape, backspace, delete, up/down/left/right, home, end, pageup, pagedown, F1-F12, a-z, 0-9, ctrl/alt/shift/win as modifiers (e.g. 'ctrl+s', 'alt+F4')."
                },
                "id": { "type": "string", "description": "Element id from a previous `tree` dump for `click_ref`." },
                "max_depth": { "type": "integer", "description": "tree: maximum traversal depth (default 12)." },
                "max_nodes": { "type": "integer", "description": "tree: maximum dumped nodes (default 300)." }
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
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_owned();
            let window_title = args
                .get("window_title")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let x = args.get("x").and_then(Value::as_i64).map(|v| v as i32);
            let y = args.get("y").and_then(Value::as_i64).map(|v| v as i32);
            let amount = args.get("amount").and_then(Value::as_i64).unwrap_or(0);
            let horizontal = args
                .get("horizontal")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let text = args
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let keys = args
                .get("keys")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let id = args
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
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

            if action.is_empty() {
                bail!("control_app requires `action`");
            }

            let summary = tokio::task::spawn_blocking(move || {
                dispatch(
                    &action,
                    window_title.as_deref(),
                    x,
                    y,
                    amount,
                    horizontal,
                    &text,
                    &keys,
                    &id,
                    max_depth,
                    max_nodes,
                )
            })
            .await
            .context("control_app task panicked")??;
            Ok(ToolOutput::ok(summary))
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
    action: &str,
    window_title: Option<&str>,
    x: Option<i32>,
    y: Option<i32>,
    amount: i64,
    horizontal: bool,
    text: &str,
    keys: &str,
    id: &str,
    max_depth: u32,
    max_nodes: u32,
) -> Result<String> {
    #[cfg(windows)]
    {
        crate::tools::control_app_win::run(
            action,
            window_title,
            x,
            y,
            amount,
            horizontal,
            text,
            keys,
            id,
            max_depth,
            max_nodes,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (
            window_title,
            x,
            y,
            amount,
            horizontal,
            text,
            keys,
            id,
            max_depth,
            max_nodes,
        );
        bail!("control_app is currently implemented for Windows only")
    }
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
