use crate::client::{ChatToolCall, ChatToolDef};
use regex::Regex;
use serde_json::Value;
use std::sync::LazyLock;

static TOOL_CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<tool_call>\s*(\{.*?\})\s*</tool_call>").expect("valid tool_call regex")
});

/// Builds compact `<tool_call>` instructions for `ToolCallMode::TextFallback`.
#[must_use]
pub fn format_tooltext_instructions(tools: &[ChatToolDef]) -> String {
    let mut out = String::from(
        "To invoke a tool, emit one or more blocks using this exact XML format:\n\
         <tool_call>{\"name\":\"TOOL_NAME\",\"arguments\":{...}}</tool_call>\n\n\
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

/// Parses `<tool_call>{...}</tool_call>` blocks from assistant text, returning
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
/// Holds back partial `<tool_call>` opening tags and hides complete `<tool_call>...</tool_call>`
/// spans from UI output while streaming text-mode tool calls.
#[derive(Debug, Default)]
pub struct StreamingTagHoldback {
    pending: String,
    inside_tag: bool,
}

impl StreamingTagHoldback {
    const OPEN_TAG: &'static str = "<tool_call>";
    const CLOSE_TAG: &'static str = "</tool_call>";

    /// Pushes a raw streamed text delta and returns the safe visible chunk to render.
    pub fn push(&mut self, chunk: &str) -> String {
        self.pending.push_str(chunk);
        let mut visible = String::new();

        loop {
            if self.inside_tag {
                if let Some(end_idx) = self.pending.find(Self::CLOSE_TAG) {
                    self.pending.drain(..end_idx + Self::CLOSE_TAG.len());
                    self.inside_tag = false;
                    continue;
                }
                // Keep only enough tail to detect a split closing tag.
                let keep = Self::CLOSE_TAG.len().saturating_sub(1);
                if self.pending.len() > keep {
                    let drop_until = floor_char_boundary(&self.pending, self.pending.len() - keep);
                    self.pending.drain(..drop_until);
                }
                break;
            } else if let Some(start_idx) = self.pending.find(Self::OPEN_TAG) {
                visible.push_str(&self.pending[..start_idx]);
                self.pending.drain(..start_idx + Self::OPEN_TAG.len());
                self.inside_tag = true;
            } else {
                let hold = trailing_prefix_len(&self.pending, Self::OPEN_TAG);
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

    /// Flushes any buffered non-tag text when the stream terminates.
    pub fn finish(&mut self) -> String {
        if self.inside_tag {
            self.pending.clear();
            String::new()
        } else {
            std::mem::take(&mut self.pending)
        }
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

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holdback_hides_split_tool_call_tags() {
        let mut hb = StreamingTagHoldback::default();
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
}
