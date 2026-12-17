use flate2::Compression;
use flate2::write::ZlibEncoder;
use harness_llama::StreamAction;
use harness_protocol::StreamDelta;
use harness_tools::{FileTracker, resolve_workspace_path, sha256_hex};
use regex::Regex;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};

const WINDOW_BYTES: usize = 4_000;
const STEP_BYTES: usize = 256;
const MIN_DEFLATE_RATIO: f64 = 0.08;
const MAX_IDENTICAL_TOOL_CALLS: usize = 5;
const MAX_STUCK_REPEATS: usize = 8;

/// Streaming zlib repetition-loop detector (ported from ZCode `repetition-loop.ts`).
///
/// Monitors `reasoning`, `content`, and each `tool_input` stream independently.
/// Once a buffer reaches 4,000 bytes, every 256 bytes it runs zlib deflate (level 6) on the
/// trailing 4,000 bytes; if `compressed / raw < 0.08` or >= 5 identical tool calls appear,
/// it aborts generation immediately so the caller can retry without wasting local GPU minutes.
#[derive(Debug)]
pub struct RepetitionLoopGuard {
    reasoning_buf: String,
    reasoning_next_check: usize,
    content_buf: String,
    content_next_check: usize,
    tool_bufs: HashMap<usize, (String, String, usize)>,
}

impl Default for RepetitionLoopGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl RepetitionLoopGuard {
    #[must_use]
    pub fn new() -> Self {
        Self {
            reasoning_buf: String::new(),
            reasoning_next_check: WINDOW_BYTES,
            content_buf: String::new(),
            content_next_check: WINDOW_BYTES,
            tool_bufs: HashMap::new(),
        }
    }

    pub fn observe(&mut self, delta: &StreamDelta) -> StreamAction {
        match delta {
            StreamDelta::Reasoning(s) => {
                self.reasoning_buf.push_str(s);
                if self.reasoning_buf.len() >= self.reasoning_next_check {
                    self.reasoning_next_check = self.reasoning_buf.len() + STEP_BYTES;
                    if let Some(ratio) = check_tail_compressibility(&self.reasoning_buf) {
                        return StreamAction::Abort {
                            guard: "repetition_loop".to_owned(),
                            reason: format!(
                                "Reasoning stream hit repetition loop (zlib ratio {ratio:.3} < {MIN_DEFLATE_RATIO})"
                            ),
                        };
                    }
                }
            }
            StreamDelta::Content(s) => {
                self.content_buf.push_str(s);
                if self.content_buf.len() >= self.content_next_check {
                    self.content_next_check = self.content_buf.len() + STEP_BYTES;
                    if let Some(ratio) = check_tail_compressibility(&self.content_buf) {
                        return StreamAction::Abort {
                            guard: "repetition_loop".to_owned(),
                            reason: format!(
                                "Content stream hit repetition loop (zlib ratio {ratio:.3} < {MIN_DEFLATE_RATIO})"
                            ),
                        };
                    }
                }
            }
            StreamDelta::ToolCallStarted { index, name, .. } => {
                self.tool_bufs
                    .entry(*index)
                    .or_insert_with(|| (name.clone(), String::new(), WINDOW_BYTES));
            }
            StreamDelta::ToolCallArgsDelta { index, chunk } => {
                let entry = self
                    .tool_bufs
                    .entry(*index)
                    .or_insert_with(|| (String::new(), String::new(), WINDOW_BYTES));
                entry.1.push_str(chunk);
                if entry.1.len() >= entry.2 {
                    entry.2 = entry.1.len() + STEP_BYTES;
                    if let Some(ratio) = check_tail_compressibility(&entry.1) {
                        return StreamAction::Abort {
                            guard: "repetition_loop".to_owned(),
                            reason: format!(
                                "Tool arguments stream hit repetition loop (zlib ratio {ratio:.3})"
                            ),
                        };
                    }
                }

                // Also guard against >=5 identical completed tool call signatures in one response.
                if self.tool_bufs.len() >= MAX_IDENTICAL_TOOL_CALLS {
                    let mut counts: HashMap<(&str, &str), usize> = HashMap::new();
                    for (name, args, _) in self.tool_bufs.values() {
                        let trimmed = args.trim_end();
                        if !trimmed.is_empty() && trimmed.ends_with('}') {
                            let c = counts.entry((name.as_str(), trimmed)).or_default();
                            *c += 1;
                            if *c >= MAX_IDENTICAL_TOOL_CALLS {
                                return StreamAction::Abort {
                                    guard: "repetition_loop".to_owned(),
                                    reason: format!(
                                        "Detected {MAX_IDENTICAL_TOOL_CALLS} identical `{name}` calls in a single response"
                                    ),
                                };
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        StreamAction::Continue
    }
}

fn check_tail_compressibility(buf: &str) -> Option<f64> {
    if buf.len() < WINDOW_BYTES {
        return None;
    }
    let start = floor_char_boundary(buf, buf.len() - WINDOW_BYTES);
    let tail = &buf.as_bytes()[start..];
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    if encoder.write_all(tail).is_err() {
        return None;
    }
    let compressed = encoder.finish().ok()?;
    let ratio = compressed.len() as f64 / tail.len() as f64;
    (ratio < MIN_DEFLATE_RATIO).then_some(ratio)
}

/// Mid-stream regex retry guard (ported from OpenFox `auto-patterns.ts`).
///
/// Catches malformed tool-call syntax (`<!DSML!>`, `<functioncall>`) before the model
/// finishes wasting hundreds of tokens.
#[derive(Debug, Default)]
pub struct AutoRetryPatterns {
    accumulated: String,
}

static BAD_PATTERN_RE: LazyLock<Vec<(&'static str, Regex)>> = LazyLock::new(|| {
    vec![
        (
            "dsml_artifact",
            Regex::new(r"<!DSML!>|<｜DSML｜").expect("valid regex"),
        ),
        (
            "malformed_functioncall",
            Regex::new(r"<functioncall>|<\s*invoke\s+name=").expect("valid regex"),
        ),
    ]
});

impl AutoRetryPatterns {
    pub fn observe(&mut self, delta: &StreamDelta) -> StreamAction {
        // Reasoning regularly quotes malformed tool syntax while the model thinks about
        // formats; aborting on it kills legitimate turns. Only visible content counts.
        if let StreamDelta::Content(s) = delta {
            self.accumulated.push_str(s);
            for (name, re) in BAD_PATTERN_RE.iter() {
                if re.is_match(&self.accumulated) {
                    return StreamAction::Abort {
                        guard: format!("auto_pattern:{name}"),
                        reason: format!(
                            "Model emitted malformed tool syntax (`{name}`); aborting for clean retry."
                        ),
                    };
                }
            }
            // Keep a bounded rolling tail so regex matching stays O(1) per streamed token.
            const MAX_TAIL_BYTES: usize = 256;
            if self.accumulated.len() > MAX_TAIL_BYTES {
                let keep_from =
                    floor_char_boundary(&self.accumulated, self.accumulated.len() - MAX_TAIL_BYTES);
                self.accumulated.drain(..keep_from);
            }
        }
        StreamAction::Continue
    }
}

/// Mid-stream fast-fail preflight (ported from OpenFox `tool-preflight.ts`).
///
/// Extracts `"path"` from streamed `edit_file`/`write_file` JSON arguments as soon as its closing
/// quote arrives, and aborts early if the target was not read first (allowing sibling `read_file`
/// calls in the same batch).
pub struct MidStreamPreflight {
    workspace: PathBuf,
    tracker: Arc<FileTracker>,
    calls: HashMap<usize, (String, String, bool)>,
    sibling_reads: HashSet<PathBuf>,
}

impl MidStreamPreflight {
    #[must_use]
    pub fn new(workspace: PathBuf, tracker: Arc<FileTracker>) -> Self {
        Self {
            workspace,
            tracker,
            calls: HashMap::new(),
            sibling_reads: HashSet::new(),
        }
    }

    pub fn observe(&mut self, delta: &StreamDelta) -> StreamAction {
        match delta {
            StreamDelta::ToolCallStarted { index, name, .. } => {
                self.calls
                    .insert(*index, (name.clone(), String::new(), false));
            }
            StreamDelta::ToolCallArgsDelta { index, chunk } => {
                if let Some((name, buf, checked)) = self.calls.get_mut(index) {
                    buf.push_str(chunk);
                    if !*checked && let Some(raw_path) = extract_top_level_path_arg(buf) {
                        *checked = true;
                        if let Ok(resolved) = resolve_workspace_path(&self.workspace, &raw_path) {
                            if name == "read_file" {
                                self.sibling_reads.insert(resolved);
                            } else if name == "edit_file"
                                && !self.sibling_reads.contains(&resolved)
                                && let Err(e) = self.tracker.validate_for_edit(&resolved)
                            {
                                return StreamAction::Abort {
                                    guard: "preflight_unread_edit".to_owned(),
                                    reason: format!("{e}"),
                                };
                            } else if name == "write_file"
                                && resolved.exists()
                                && !self.sibling_reads.contains(&resolved)
                                && let Err(e) = self.tracker.validate_for_write(&resolved)
                            {
                                return StreamAction::Abort {
                                    guard: "preflight_unread_write".to_owned(),
                                    reason: format!("{e}"),
                                };
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        StreamAction::Continue
    }
}

/// Extracts top-level `"path":"..."` from partial JSON as soon as the closing unescaped quote arrives.
/// Tracks brace/bracket depth and string state so nested `"path"` text inside `old_string`/`content`
/// never triggers a false positive.
#[must_use]
pub fn extract_top_level_path_arg(partial_json: &str) -> Option<String> {
    let mut chars = partial_json.chars().peekable();
    let mut depth = 0usize;
    let mut expecting_key_or_end = false;

    while let Some(ch) = chars.next() {
        match ch {
            '{' => {
                depth += 1;
                if depth == 1 {
                    expecting_key_or_end = true;
                }
            }
            '}' => {
                depth = depth.saturating_sub(1);
                expecting_key_or_end = false;
            }
            '[' => {
                depth += 1;
            }
            ']' => {
                depth = depth.saturating_sub(1);
            }
            ',' => {
                if depth == 1 {
                    expecting_key_or_end = true;
                }
            }
            '"' => {
                let s = parse_json_string_body(&mut chars)?;
                if depth == 1 && expecting_key_or_end {
                    expecting_key_or_end = false;
                    // Skip whitespace and expect ':'
                    while matches!(chars.peek(), Some(c) if c.is_whitespace()) {
                        chars.next();
                    }
                    if chars.peek() == Some(&':') {
                        chars.next();
                        while matches!(chars.peek(), Some(c) if c.is_whitespace()) {
                            chars.next();
                        }
                        if s == "path" {
                            if chars.next() == Some('"') {
                                return parse_json_string_body(&mut chars);
                            }
                            return None;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_json_string_body(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<String> {
    let mut escaped = false;
    let mut value = String::new();
    for ch in chars.by_ref() {
        if escaped {
            match ch {
                'n' => value.push('\n'),
                't' => value.push('\t'),
                'r' => value.push('\r'),
                other => value.push(other),
            }
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(value);
        } else {
            value.push(ch);
        }
    }
    None
}

/// Tracks repeated identical calls & identical `(tool, canonical_args, sha256(result))` across
/// the last 10 batches (hybrid of `deepseek-harness` `repeat-tool-reminder` & `ZCode` `model-anomaly`).
#[derive(Debug, Default)]
pub struct ResultAnomalyDetector {
    consecutive_sig: Option<String>,
    consecutive_count: usize,
    recent_result_sigs: VecDeque<String>,
    /// How many times in a row the last call returned the very same result.
    stuck_count: usize,
}

impl ResultAnomalyDetector {
    /// Records one completed tool execution and returns an optional `<system-reminder>` nudge.
    pub fn record(
        &mut self,
        tool_name: &str,
        args: &Value,
        result_content: &str,
    ) -> Option<String> {
        let canon_args = canonical_json(args);
        let call_sig = format!("{tool_name}:{canon_args}");
        if self.consecutive_sig.as_deref() == Some(call_sig.as_str()) {
            self.consecutive_count += 1;
        } else {
            self.consecutive_sig = Some(call_sig.clone());
            self.consecutive_count = 1;
        }

        let res_hash = sha256_hex(result_content.as_bytes());
        let full_sig = format!("{call_sig}:{res_hash}");
        let same_result_hits = self
            .recent_result_sigs
            .iter()
            .filter(|s| s.as_str() == full_sig)
            .count();

        if self.recent_result_sigs.back() == Some(&full_sig) {
            self.stuck_count += 1;
        } else {
            self.stuck_count = 1;
        }

        if self.recent_result_sigs.len() >= 10 {
            self.recent_result_sigs.pop_front();
        }
        self.recent_result_sigs.push_back(full_sig);

        // Read-only inspection commands are *expected* to repeat: the system prompt itself
        // asks for a final `git_status` before concluding, and re-running unchanged tests is
        // the documented verification workflow. Only flag genuinely suspicious repetition.
        const EXPECTED_REPEAT_TOOLS: [&str; 2] = ["git_status", "git_diff"];
        if EXPECTED_REPEAT_TOOLS.contains(&tool_name) {
            return None;
        }

        if same_result_hits >= 1 {
            return Some(format!(
                "<system-reminder>Tool `{tool_name}` returned the exact same output as an earlier identical call. Change your parameters or strategy instead of repeating it.</system-reminder>"
            ));
        }

        if matches!(self.consecutive_count, 3 | 5 | 8) {
            return Some(format!(
                "<system-reminder>You have called `{tool_name}` with identical arguments {} times in a row. Inspect existing context or try a different approach.</system-reminder>",
                self.consecutive_count
            ));
        }
        None
    }

    /// Resets consecutive and recent-result counters on human interjection.
    /// The model ignored the nudges: same call, same result, over and over. The turn must end.
    #[must_use]
    pub fn is_stuck(&self) -> bool {
        self.stuck_count >= MAX_STUCK_REPEATS
    }

    pub fn reset_on_user_input(&mut self) {
        self.stuck_count = 0;
        self.consecutive_sig = None;
        self.consecutive_count = 0;
        self.recent_result_sigs.clear();
    }
}

/// Deep-key-sorted canonical JSON serialization (`{b:1,a:2} == {a:2,b:1}`).
#[must_use]
pub fn canonical_json(val: &Value) -> String {
    fn sort_val(v: &Value) -> Value {
        match v {
            Value::Object(map) => {
                let mut sorted = BTreeMap::new();
                for (k, val) in map {
                    sorted.insert(k.clone(), sort_val(val));
                }
                let mut out = serde_json::Map::new();
                for (k, val) in sorted {
                    out.insert(k, val);
                }
                Value::Object(out)
            }
            Value::Array(arr) => Value::Array(arr.iter().map(sort_val).collect()),
            other => other.clone(),
        }
    }
    serde_json::to_string(&sort_val(val)).unwrap_or_default()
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
    use serde_json::json;

    #[test]
    fn preflight_ignores_nested_path_inside_string_value() {
        let partial = r#"{"old_string": "let \"path\": \"fake.rs\"", "path": "real.rs""#;
        assert_eq!(
            extract_top_level_path_arg(partial).as_deref(),
            Some("real.rs")
        );
    }

    #[test]
    fn zlib_guard_catches_degenerate_repetition_loop() {
        let mut guard = RepetitionLoopGuard::new();
        let spam = "repeating token loop ".repeat(300);
        let action = guard.observe(&StreamDelta::Content(spam));
        assert!(matches!(action, StreamAction::Abort { .. }));

        let mut prose_guard = RepetitionLoopGuard::new();
        let varied = (0..300)
            .map(|i| format!("unique_symbol_{i}: usize = {i} * 7 + {}; ", i ^ 0x55))
            .collect::<String>();
        let ok_action = prose_guard.observe(&StreamDelta::Content(varied));
        assert_eq!(ok_action, StreamAction::Continue);
    }

    #[test]
    fn preflight_extracts_path_mid_stream_and_aborts_unread_edit() {
        let ws = std::env::temp_dir().join(format!("rh_pre_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let file = ws.join("foo.rs");
        std::fs::write(&file, "fn main() {}\n").unwrap();

        let tracker = Arc::new(FileTracker::new());
        let mut pre = MidStreamPreflight::new(ws.clone(), tracker);

        assert_eq!(
            pre.observe(&StreamDelta::ToolCallStarted {
                index: 0,
                id: "c1".to_owned(),
                name: "edit_file".to_owned(),
            }),
            StreamAction::Continue
        );
        assert_eq!(
            pre.observe(&StreamDelta::ToolCallArgsDelta {
                index: 0,
                chunk: "{\"path\":\"foo.".to_owned(),
            }),
            StreamAction::Continue
        );
        let abort = pre.observe(&StreamDelta::ToolCallArgsDelta {
            index: 0,
            chunk: "rs\",\"old_string\":".to_owned(),
        });
        assert!(matches!(abort, StreamAction::Abort { .. }));
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn anomaly_detector_canonicalizes_json_keys() {
        let mut det = ResultAnomalyDetector::default();
        assert!(
            det.record("grep", &json!({"a": 1, "b": 2}), "hit")
                .is_none()
        );
        let nudge = det.record("grep", &json!({"b": 2, "a": 1}), "hit");
        assert!(nudge.is_some());
    }
}
