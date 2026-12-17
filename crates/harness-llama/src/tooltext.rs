use crate::client::{ChatToolCall, ChatToolDef};
use regex::Regex;
use serde_json::Value;
use std::sync::LazyLock;

/// Opening tag of the harness text protocol. Deliberately NOT one of the tags `llama-server`
/// extracts on its own: with `--jinja`, the server swallows `<tool_call>` blocks straight out
/// of the generated text (even without `tools` in the request, verified on Qwen4 templates)
/// and answers HTTP 500 when the model truncates one. A tag it does not know streams through
/// untouched, so the harness parses it client-side and a truncated call stays visible text.
pub const HARNESS_OPEN_TAG: &str = "<HARNESS_CALL>";
pub const HARNESS_CLOSE_TAG: &str = "</HARNESS_CALL>";

/// `HARNESS_CALL` (our protocol) and `tool_call` (models trained on it anyway), both accepted.
static TOOL_CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<(?:HARNESS_CALL|tool_call)>\s*(\{.*?\})\s*</(?:HARNESS_CALL|tool_call)>")
        .expect("valid tool_call regex")
});

/// Builds the text-protocol instructions for `ToolCallMode::TextFallback`.
#[must_use]
pub fn format_tooltext_instructions(tools: &[ChatToolDef]) -> String {
    let mut out = String::from(
        "To invoke a tool, emit one or more blocks using this exact format:\n\
         <HARNESS_CALL>{\"name\":\"TOOL_NAME\",\"arguments\":{...}}</HARNESS_CALL>\n\n\
         IMPORTANT: use exactly <HARNESS_CALL> as shown. Never emit <tool_call>, <functioncall> or <invoke> tags.\n\n\
         Available tools:\n",
    );
    for t in tools {
        let params = serde_json::to_string(&t.parameters).unwrap_or_else(|_| "{}".to_owned());
        out.push_str(&format!(
            "- {}: {} | schema: {}\n",
            t.name, t.description, params
        ));
    }
    out
}

/// Parses `HARNESS_CALL` (and legacy `<tool_call>`) blocks from assistant text, returning
/// `(visible_text_without_tags, extracted_calls)`.
#[must_use]
pub fn parse_text_tool_calls(text: &str) -> (String, Vec<ChatToolCall>) {
    let mut calls = Vec::new();
    let mut strip_spans: Vec<(usize, usize)> = Vec::new();
    let mut idx = 0usize;
    for caps in TOOL_CALL_RE.captures_iter(text) {
        let (Some(full_match), Some(json_match)) = (caps.get(0), caps.get(1)) else {
            continue;
        };
        if let Ok(val) = serde_json::from_str::<Value>(json_match.as_str()) {
            let name = val
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            if name.is_empty() {
                continue;
            }
            let raw_args = match val.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_owned()),
                None => "{}".to_owned(),
            };
            calls.push(ChatToolCall {
                id: format!("text_call_{idx}"),
                name,
                arguments: raw_args,
            });
            strip_spans.push((full_match.start(), full_match.end()));
            idx += 1;
        }
    }
    let mut cleaned = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for (s, e) in strip_spans {
        cleaned.push_str(&text[cursor..s]);
        cursor = e;
    }
    cleaned.push_str(&text[cursor..]);
    (cleaned.trim().to_owned(), calls)
}

/// Streaming prefix holdback buffer (adapted from `a0lite/extensions/tooltext.py`).
///
/// Holds back partial opening tags and hides complete blocks from UI output while streaming
/// text-mode tool calls. An unterminated block (model stopped mid-call) is flushed as visible
/// text on `finish` so the failed attempt is never silently dropped.
#[derive(Debug)]
pub struct StreamingTagHoldback {
    pending: String,
    inside_tag: bool,
    open_tag: &'static str,
    close_tag: &'static str,
}

impl Default for StreamingTagHoldback {
    fn default() -> Self {
        Self::new(HARNESS_OPEN_TAG, HARNESS_CLOSE_TAG)
    }
}

impl StreamingTagHoldback {
    /// Holdback for a specific tag pair (tests, legacy formats).
    pub fn new(open_tag: &'static str, close_tag: &'static str) -> Self {
        Self {
            pending: String::new(),
            inside_tag: false,
            open_tag,
            close_tag,
        }
    }

    /// Pushes a raw streamed text delta and returns the safe visible chunk to render.
    pub fn push(&mut self, chunk: &str) -> String {
        self.pending.push_str(chunk);
        let mut visible = String::new();

        loop {
            if self.inside_tag {
                if let Some(end_idx) = self.pending.find(self.close_tag) {
                    self.pending.drain(..end_idx + self.close_tag.len());
                    self.inside_tag = false;
                    continue;
                }
                // Keep the whole pending block: on an unterminated call (model stopped
                // mid-JSON) `finish` must be able to hand the raw attempt back. Tool-call
                // blocks are small and bounded by `max_tokens`, so this cannot balloon.
                break;
            } else if let Some(start_idx) = self.pending.find(self.open_tag) {
                visible.push_str(&self.pending[..start_idx]);
                self.pending.drain(..start_idx + self.open_tag.len());
                self.inside_tag = true;
            } else {
                let hold = trailing_prefix_len(&self.pending, self.open_tag);
                let emit_end = self.pending.len() - hold;
                if emit_end > 0 {
                    visible.push_str(&self.pending[..emit_end]);
                    self.pending.drain(..emit_end);
                }
                break;
            }
        }

        visible
    }

    /// Flushes any buffered text when the stream terminates. Inside a block, everything held
    /// back (a truncated tool call) is handed back as visible text so a failed attempt stays
    /// in the conversation instead of being dropped; outside, a partial tag prefix likewise
    /// surfaces as the raw text it is.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

fn trailing_prefix_len(haystack: &str, needle: &str) -> usize {
    let max_len = haystack.len().min(needle.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if needle.is_char_boundary(len)
            && haystack.is_char_boundary(haystack.len() - len)
            && haystack.ends_with(&needle[..len])
        {
            return len;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holdback_hides_split_tool_call_tags() {
        let mut hb = StreamingTagHoldback::new("<tool_call>", "</tool_call>");
        let mut out = String::new();
        for piece in [
            "Checking files.<tool",
            "_call>{\"name\":\"read_file\",",
            "\"arguments\":{\"path\":\"Cargo.toml\"}}</tool_",
            "call>Done.",
        ] {
            out.push_str(&hb.push(piece));
        }
        out.push_str(&hb.finish());
        assert_eq!(out, "Checking files.Done.");
    }

    #[test]
    fn parses_text_tool_calls() {
        let raw = "Hello\n<tool_call>{\"name\":\"glob\",\"arguments\":{\"pattern\":\"*.rs\"}}</tool_call>";
        let (clean, calls) = parse_text_tool_calls(raw);
        assert_eq!(clean, "Hello");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "glob");
    }

    #[test]
    fn parses_harness_call_blocks() {
        let raw = "Je modifie.\n<HARNESS_CALL>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.rs\"}}</HARNESS_CALL>";
        let (clean, calls) = parse_text_tool_calls(raw);
        assert_eq!(clean, "Je modifie.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "edit_file");
    }

    #[test]
    fn instructions_use_the_harness_tag_only() {
        let tools = [ChatToolDef {
            name: "read_file".to_owned(),
            description: "read".to_owned(),
            parameters: serde_json::json!({"type": "object"}),
        }];
        let instructions = format_tooltext_instructions(&tools);
        assert!(instructions.contains("<HARNESS_CALL>"));
        assert!(instructions.contains("Never emit <tool_call>"));
    }

    #[test]
    fn harness_holdback_hides_blocks_while_streaming() {
        let mut hb = StreamingTagHoldback::default();
        let mut out = String::new();
        for piece in [
            "Avant. <HAR",
            "NESS_CALL>{\"name\":\"glob\",\"arguments\":{}}<",
            "/HARNESS_CALL> Apr",
            "\u{e8}s.",
        ] {
            out.push_str(&hb.push(piece));
        }
        out.push_str(&hb.finish());
        assert_eq!(out, "Avant.  Apr\u{e8}s.");
    }

    #[test]
    fn unterminated_block_is_flushed_as_visible_text() {
        // The observed live failure: the model stops mid-call. The raw attempt must survive.
        let mut hb = StreamingTagHoldback::default();
        let mut out = String::new();
        out.push_str(&hb.push("Edit. <HARNESS_CALL>{\"path\": \"src/main.rs\""));
        out.push_str(&hb.finish());
        assert_eq!(out, "Edit. {\"path\": \"src/main.rs\"");
    }
}
