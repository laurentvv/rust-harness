use crate::schema_sanitizer::sanitize_schema;
use crate::tooltext::{StreamingTagHoldback, format_tooltext_instructions, parse_text_tool_calls};
use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use harness_protocol::{
    FinishReason, LlamaProps, ReasoningEffort, StreamDelta, TokenUsage, ToolCallMode,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// Default maximum wait for HTTP response headers (covers cold prefill on large local contexts).
pub const DEFAULT_HEADER_TIMEOUT: Duration = Duration::from_secs(600);
/// Default maximum wait for the first SSE chunk after headers (covers cold prefill).
pub const DEFAULT_FIRST_CHUNK_TIMEOUT: Duration = Duration::from_secs(600);
/// Default maximum idle silence between consecutive SSE chunks once streaming has started.
pub const DEFAULT_CHUNK_IDLE_TIMEOUT: Duration = Duration::from_secs(120);

/// Chat message sent to `llama-server` `/v1/chat/completions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OpenAiFunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiFunctionCall {
    pub name: String,
    pub arguments: String,
}

/// Tool schema definition passed to the model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatToolDef {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Parsed tool call produced by a completion step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Action returned by the caller's stream observer to support mid-stream fast-fail aborts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamAction {
    Continue,
    Abort { reason: String, guard: String },
}

/// Request tuning options per step.
#[derive(Debug, Clone)]
pub struct ChatRequestOptions {
    pub model_name: String,
    pub reasoning_effort: ReasoningEffort,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub seed: Option<u64>,
    pub tool_call_mode: ToolCallMode,
}

/// Completed generation result from `llama-server`.
#[derive(Debug, Clone)]
pub struct CompletionResult {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ChatToolCall>,
    pub finish_reason: FinishReason,
    pub abort_guard: Option<(String, String)>,
    pub usage: TokenUsage,
    pub used_text_fallback: bool,
}

/// Streaming OpenAI-compatible client tailored for `llama.cpp` `llama-server`.
#[derive(Clone)]
pub struct LlamaClient {
    http: Client,
    base_url: String,
    header_timeout: Duration,
    first_chunk_timeout: Duration,
    chunk_idle_timeout: Duration,
}

impl LlamaClient {
    #[must_use]
    pub fn new(http: Client, base_url: impl Into<String>) -> Self {
        Self {
            http,
            base_url: base_url.into(),
            header_timeout: DEFAULT_HEADER_TIMEOUT,
            first_chunk_timeout: DEFAULT_FIRST_CHUNK_TIMEOUT,
            chunk_idle_timeout: DEFAULT_CHUNK_IDLE_TIMEOUT,
        }
    }

    /// Overrides the response-header, first-chunk, and inter-chunk idle timeouts.
    #[must_use]
    pub fn with_timeouts(
        mut self,
        header_timeout: Duration,
        first_chunk_timeout: Duration,
        chunk_idle_timeout: Duration,
    ) -> Self {
        self.header_timeout = header_timeout;
        self.first_chunk_timeout = first_chunk_timeout;
        self.chunk_idle_timeout = chunk_idle_timeout;
        self
    }

    /// Streams a chat completion from `/v1/chat/completions`, forwarding incremental deltas
    /// and checking `observer` after every chunk for repetition/preflight fast-fail.
    pub async fn stream_chat<F>(
        &self,
        messages: &[ChatMessage],
        tools: &[ChatToolDef],
        props: Option<&LlamaProps>,
        opts: &ChatRequestOptions,
        cancel: CancellationToken,
        mut observer: F,
    ) -> Result<CompletionResult>
    where
        F: FnMut(&StreamDelta) -> StreamAction,
    {
        let use_text_fallback = matches!(opts.tool_call_mode, ToolCallMode::TextFallback);
        let res = self
            .stream_chat_once(
                messages,
                tools,
                props,
                opts,
                use_text_fallback,
                true,
                cancel.clone(),
                &mut observer,
            )
            .await;

        match res {
            Err(err) if is_reasoning_effort_rejection(&err) => {
                self.stream_chat_once(
                    messages,
                    tools,
                    props,
                    opts,
                    use_text_fallback,
                    false,
                    cancel,
                    &mut observer,
                )
                .await
            }
            Err(err)
                if matches!(opts.tool_call_mode, ToolCallMode::Auto)
                    && !tools.is_empty()
                    && is_template_tool_rejection(&err) =>
            {
                self.stream_chat_once(
                    messages,
                    tools,
                    props,
                    opts,
                    true,
                    true,
                    cancel,
                    &mut observer,
                )
                .await
            }
            other => other,
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn stream_chat_once<F>(
        &self,
        messages: &[ChatMessage],
        tools: &[ChatToolDef],
        props: Option<&LlamaProps>,
        opts: &ChatRequestOptions,
        text_fallback: bool,
        send_reasoning_effort: bool,
        cancel: CancellationToken,
        observer: &mut F,
    ) -> Result<CompletionResult>
    where
        F: FnMut(&StreamDelta) -> StreamAction,
    {
        let started = Instant::now();
        let url = format!("{}/v1/chat/completions", self.base_url);

        let mut wire_messages: Vec<ChatMessage> = messages.to_vec();
        if text_fallback && !tools.is_empty() {
            let note = format_tooltext_instructions(tools);
            // Append tooltext instructions to a user-side trailing reminder to preserve node 0 prefix.
            wire_messages.push(ChatMessage {
                role: "user".to_owned(),
                content: Some(format!("<system-reminder>\n{note}\n</system-reminder>")),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            });
        }

        let mut body = Map::new();
        body.insert("model".to_owned(), Value::String(opts.model_name.clone()));
        body.insert(
            "messages".to_owned(),
            serde_json::to_value(&wire_messages).context("serialize messages")?,
        );
        body.insert("stream".to_owned(), Value::Bool(true));
        body.insert(
            "stream_options".to_owned(),
            json!({ "include_usage": true }),
        );
        body.insert(
            "max_tokens".to_owned(),
            Value::Number(opts.max_tokens.max(1).into()),
        );
        body.insert("temperature".to_owned(), json!(opts.temperature));
        body.insert("top_p".to_owned(), json!(opts.top_p));
        body.insert("top_k".to_owned(), json!(opts.top_k));
        if opts.min_p > 0.0 {
            body.insert("min_p".to_owned(), json!(opts.min_p));
        }
        if let Some(seed) = opts.seed {
            body.insert("seed".to_owned(), json!(seed));
        }

        // Route reasoning effort via `chat_template_kwargs` for llama.cpp Jinja templates.
        let mut template_kwargs = Map::new();
        let enable_thinking = !matches!(opts.reasoning_effort, ReasoningEffort::Off);
        if props.is_none_or(|p| p.supports_enable_thinking) {
            template_kwargs.insert("enable_thinking".to_owned(), Value::Bool(enable_thinking));
        }
        if enable_thinking
            && send_reasoning_effort
            && let Some(mapped_effort) = resolve_reasoning_effort(opts.reasoning_effort, props)
        {
            template_kwargs.insert("reasoning_effort".to_owned(), Value::String(mapped_effort));
        }
        if !template_kwargs.is_empty() {
            body.insert(
                "chat_template_kwargs".to_owned(),
                Value::Object(template_kwargs),
            );
        }

        if !text_fallback && !tools.is_empty() {
            let tool_values: Vec<Value> = tools
                .iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": sanitize_schema(&t.parameters),
                        }
                    })
                })
                .collect();
            body.insert("tools".to_owned(), Value::Array(tool_values));
            body.insert("tool_choice".to_owned(), Value::String("auto".to_owned()));
        }

        let resp = tokio::select! {
            _ = cancel.cancelled() => {
                return Ok(CompletionResult {
                    reasoning: String::new(),
                    content: String::new(),
                    tool_calls: Vec::new(),
                    finish_reason: FinishReason::Cancelled,
                    abort_guard: None,
                    usage: TokenUsage::default(),
                    used_text_fallback: text_fallback,
                });
            }
            r = tokio::time::timeout(
                self.header_timeout,
                self.http.post(&url).json(&Value::Object(body)).send(),
            ) => {
                match r {
                    Ok(res) => res.with_context(|| format!("POST {url} failed"))?,
                    Err(_) => bail!(
                        "Timed out after {}s waiting for HTTP headers from {url}",
                        self.header_timeout.as_secs()
                    ),
                }
            }
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            bail!("HTTP {status} from llama-server: {err_body}");
        }

        let mut stream = resp.bytes_stream();
        let mut line_buf = Vec::<u8>::new();

        let mut reasoning = String::new();
        let mut raw_content = String::new();
        let mut visible_content = String::new();
        let mut holdback = StreamingTagHoldback::default();
        let mut tool_acc: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut finish_reason = FinishReason::Stop;
        let mut usage = TokenUsage::default();
        let mut abort_guard: Option<(String, String)> = None;

        let mut received_any_chunk = false;

        'outer: loop {
            let chunk_timeout = if received_any_chunk {
                self.chunk_idle_timeout
            } else {
                self.first_chunk_timeout
            };
            let next_chunk = tokio::select! {
                _ = cancel.cancelled() => {
                    finish_reason = FinishReason::Cancelled;
                    break 'outer;
                }
                item = tokio::time::timeout(chunk_timeout, stream.next()) => {
                    match item {
                        Ok(chunk) => chunk,
                        Err(_) => {
                            let phase = if received_any_chunk {
                                "SSE chunk"
                            } else {
                                "first SSE chunk"
                            };
                            bail!(
                                "Timed out after {}s waiting for {phase} from {url}",
                                chunk_timeout.as_secs()
                            );
                        }
                    }
                }
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };
            received_any_chunk = true;
            let bytes = chunk_res.context("SSE stream read error")?;
            const MAX_SSE_LINE_BYTES: usize = 8 * 1024 * 1024;
            line_buf.extend_from_slice(&bytes);
            if line_buf.len() > MAX_SSE_LINE_BYTES {
                bail!("SSE line buffer exceeded {MAX_SSE_LINE_BYTES} bytes without newline");
            }

            while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                let mut line_bytes: Vec<u8> = line_buf.drain(..=pos).collect();
                if line_bytes.ends_with(b"\n") {
                    line_bytes.pop();
                }
                if line_bytes.ends_with(b"\r") {
                    line_bytes.pop();
                }
                let line = String::from_utf8_lossy(&line_bytes);
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with(':') {
                    continue;
                }
                let Some(data) = trimmed.strip_prefix("data:") else {
                    continue;
                };
                let payload = data.trim();
                if payload == "[DONE]" {
                    break 'outer;
                }

                let Ok(val) = serde_json::from_str::<Value>(payload) else {
                    continue;
                };

                if let Some(err) = val.get("error") {
                    bail!("SSE error from llama-server: {err}");
                }

                if let Some(u) = val.get("usage") {
                    apply_usage_json(u, &mut usage);
                }
                if let Some(t) = val.get("timings") {
                    apply_timings_json(t, &mut usage);
                }

                if let Some(choices) = val.get("choices").and_then(Value::as_array)
                    && let Some(choice) = choices.first()
                {
                    if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                        finish_reason = match fr {
                            "stop" => FinishReason::Stop,
                            "tool_calls" => FinishReason::ToolCalls,
                            "length" => FinishReason::Length,
                            _ => FinishReason::Stop,
                        };
                    }

                    if let Some(delta) = choice.get("delta") {
                        if let Some(rc) = delta.get("reasoning_content").and_then(Value::as_str)
                            && !rc.is_empty()
                        {
                            reasoning.push_str(rc);
                            if let StreamAction::Abort { reason, guard } =
                                observer(&StreamDelta::Reasoning(rc.to_owned()))
                            {
                                abort_guard = Some((guard, reason));
                                finish_reason = FinishReason::RepetitionAborted;
                                break 'outer;
                            }
                        }

                        if let Some(c) = delta.get("content").and_then(Value::as_str)
                            && !c.is_empty()
                        {
                            raw_content.push_str(c);
                            let emit = if text_fallback {
                                holdback.push(c)
                            } else {
                                c.to_owned()
                            };
                            if !emit.is_empty() {
                                visible_content.push_str(&emit);
                                if let StreamAction::Abort { reason, guard } =
                                    observer(&StreamDelta::Content(emit))
                                {
                                    abort_guard = Some((guard, reason));
                                    finish_reason = FinishReason::RepetitionAborted;
                                    break 'outer;
                                }
                            }
                        }

                        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                            for (pos, tc) in tcs.iter().enumerate() {
                                let index = tc
                                    .get("index")
                                    .and_then(Value::as_u64)
                                    .map_or(pos, |v| v as usize);
                                let entry = tool_acc.entry(index).or_insert_with(|| {
                                    (format!("call_{index}"), String::new(), String::new())
                                });

                                if let Some(id) = tc
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                {
                                    entry.0 = id.to_owned();
                                }
                                if let Some(fn_obj) = tc.get("function") {
                                    let newly_named = if let Some(name) = fn_obj
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.is_empty())
                                    {
                                        let was_empty = entry.1.is_empty();
                                        entry.1.push_str(name);
                                        was_empty
                                    } else {
                                        false
                                    };
                                    if newly_named
                                        && let StreamAction::Abort { reason, guard } =
                                            observer(&StreamDelta::ToolCallStarted {
                                                index,
                                                id: entry.0.clone(),
                                                name: entry.1.clone(),
                                            })
                                    {
                                        finish_reason = if guard == "repetition_loop"
                                            || guard.starts_with("auto_pattern:")
                                        {
                                            FinishReason::RepetitionAborted
                                        } else {
                                            FinishReason::PreflightAborted
                                        };
                                        abort_guard = Some((guard, reason));
                                        break 'outer;
                                    }
                                    if let Some(args) = fn_obj
                                        .get("arguments")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.is_empty())
                                    {
                                        entry.2.push_str(args);
                                        if let StreamAction::Abort { reason, guard } =
                                            observer(&StreamDelta::ToolCallArgsDelta {
                                                index,
                                                chunk: args.to_owned(),
                                            })
                                        {
                                            finish_reason = if guard == "repetition_loop"
                                                || guard.starts_with("auto_pattern:")
                                            {
                                                FinishReason::RepetitionAborted
                                            } else {
                                                FinishReason::PreflightAborted
                                            };
                                            abort_guard = Some((guard, reason));
                                            break 'outer;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Drain any final SSE frame sent without a trailing newline on normal EOF.
        if !line_buf.is_empty() && abort_guard.is_none() && finish_reason != FinishReason::Cancelled
        {
            let line = String::from_utf8_lossy(&line_buf);
            let trimmed = line.trim();
            if let Some(data) = trimmed.strip_prefix("data:") {
                let payload = data.trim();
                if payload != "[DONE]"
                    && let Ok(val) = serde_json::from_str::<Value>(payload)
                {
                    if let Some(u) = val.get("usage") {
                        apply_usage_json(u, &mut usage);
                    }
                    if let Some(t) = val.get("timings") {
                        apply_timings_json(t, &mut usage);
                    }
                }
            }
        }

        if text_fallback && abort_guard.is_none() && finish_reason != FinishReason::Cancelled {
            let tail = holdback.finish();
            if !tail.is_empty() {
                visible_content.push_str(&tail);
                let _ = observer(&StreamDelta::Content(tail));
            }
        }

        let mut tool_calls: Vec<ChatToolCall> = tool_acc
            .into_values()
            .filter(|(_, name, _)| !name.is_empty())
            .map(|(id, name, arguments)| ChatToolCall {
                id,
                name,
                arguments,
            })
            .collect();

        let final_content = if text_fallback && tool_calls.is_empty() {
            let (cleaned, parsed) = parse_text_tool_calls(&raw_content);
            if !parsed.is_empty() {
                tool_calls = parsed;
                if finish_reason == FinishReason::Stop {
                    finish_reason = FinishReason::ToolCalls;
                }
            }
            cleaned
        } else if text_fallback {
            visible_content
        } else {
            raw_content
        };

        if !tool_calls.is_empty() && finish_reason == FinishReason::Stop {
            finish_reason = FinishReason::ToolCalls;
        }

        usage.duration_ms = started.elapsed().as_millis() as u64;

        Ok(CompletionResult {
            reasoning,
            content: final_content,
            tool_calls,
            finish_reason,
            abort_guard,
            usage,
            used_text_fallback: text_fallback,
        })
    }
}

fn is_template_tool_rejection(err: &anyhow::Error) -> bool {
    let s = err.to_string().to_lowercase();
    s.contains("400") && (s.contains("tool") || s.contains("jinja") || s.contains("template"))
}

fn is_reasoning_effort_rejection(err: &anyhow::Error) -> bool {
    err.to_string()
        .to_lowercase()
        .contains("unexpected reasoning effort")
}

fn resolve_reasoning_effort(effort: ReasoningEffort, props: Option<&LlamaProps>) -> Option<String> {
    let desired = effort.as_str();
    let Some(p) = props else {
        return Some(desired.to_owned());
    };
    if !p.supports_enable_thinking && p.reasoning_effort_levels.is_empty() {
        return None;
    }
    if p.reasoning_effort_levels.is_empty() {
        return Some(desired.to_owned());
    }
    if p.reasoning_effort_levels.iter().any(|l| l == desired) {
        return Some(desired.to_owned());
    }
    // Qwen4 supports ["xhigh", "high", "low", "off"] without "medium".
    match effort {
        ReasoningEffort::Medium => ["low", "high"]
            .into_iter()
            .find(|cand| p.reasoning_effort_levels.iter().any(|l| l == cand))
            .map(ToOwned::to_owned),
        ReasoningEffort::High => ["xhigh", "medium", "low"]
            .into_iter()
            .find(|cand| p.reasoning_effort_levels.iter().any(|l| l == cand))
            .map(ToOwned::to_owned),
        ReasoningEffort::Low => ["medium", "high"]
            .into_iter()
            .find(|cand| p.reasoning_effort_levels.iter().any(|l| l == cand))
            .map(ToOwned::to_owned),
        ReasoningEffort::Off => None,
    }
}

fn apply_usage_json(u: &Value, usage: &mut TokenUsage) {
    if let Some(p) = u.get("prompt_tokens").and_then(Value::as_u64) {
        usage.prompt_tokens = p as u32;
    }
    if let Some(c) = u.get("completion_tokens").and_then(Value::as_u64) {
        usage.completion_tokens = c as u32;
    }
    if let Some(cached) = u
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
    {
        usage.cached_tokens = cached as u32;
    }
    if let Some(r) = u
        .pointer("/completion_tokens_details/reasoning_tokens")
        .and_then(Value::as_u64)
    {
        usage.reasoning_tokens = r as u32;
    }
}

fn apply_timings_json(t: &Value, usage: &mut TokenUsage) {
    if let Some(ps) = t.get("prompt_per_second").and_then(Value::as_f64) {
        usage.prompt_tok_s = Some(ps as f32);
    }
    if let Some(gs) = t.get("predicted_per_second").and_then(Value::as_f64) {
        usage.gen_tok_s = Some(gs as f32);
    }
    if let Some(cache_n) = t.get("cache_n").and_then(Value::as_u64) {
        usage.cached_tokens = usage.cached_tokens.max(cache_n as u32);
    }
    if let Some(prompt_n) = t.get("prompt_n").and_then(Value::as_u64) {
        usage.prompt_tokens = usage.prompt_tokens.max(prompt_n as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn streams_reasoning_content_and_tool_calls_from_sse() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();

        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut req_buf = vec![0u8; 4096];
            let _ = sock.read(&mut req_buf).await;

            let body = concat!(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Thinking...\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"Reading file\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Cargo.toml\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":25},\"timings\":{\"prompt_per_second\":400.0,\"predicted_per_second\":45.5,\"cache_n\":100}}\n\n",
                "data: [DONE]\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        });

        let client = LlamaClient::new(Client::new(), format!("http://127.0.0.1:{port}"));
        let opts = ChatRequestOptions {
            model_name: "Qwen4".to_owned(),
            reasoning_effort: ReasoningEffort::Medium,
            max_tokens: 1024,
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            seed: None,
            tool_call_mode: ToolCallMode::Native,
        };
        let messages = vec![ChatMessage {
            role: "user".to_owned(),
            content: Some("hi".to_owned()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let res = client
            .stream_chat(
                &messages,
                &[],
                None,
                &opts,
                CancellationToken::new(),
                |_| StreamAction::Continue,
            )
            .await
            .expect("stream");

        assert_eq!(res.reasoning, "Thinking...");
        assert_eq!(res.content, "Reading file");
        assert_eq!(res.finish_reason, FinishReason::ToolCalls);
        assert_eq!(res.tool_calls.len(), 1);
        assert_eq!(res.tool_calls[0].name, "read_file");
        assert_eq!(res.tool_calls[0].arguments, "{\"path\":\"Cargo.toml\"}");
        assert_eq!(res.usage.cached_tokens, 100);
        assert_eq!(res.usage.gen_tok_s, Some(45.5));
    }

    #[test]
    fn maps_medium_effort_for_qwen4_xhigh_templates() {
        let props = LlamaProps {
            model_alias: "Qwen4".to_owned(),
            n_ctx: 32768,
            supports_enable_thinking: true,
            reasoning_effort_levels: vec![
                "xhigh".to_owned(),
                "high".to_owned(),
                "low".to_owned(),
                "off".to_owned(),
            ],
        };
        assert_eq!(
            resolve_reasoning_effort(ReasoningEffort::Medium, Some(&props)).as_deref(),
            Some("low")
        );
        assert_eq!(
            resolve_reasoning_effort(ReasoningEffort::High, Some(&props)).as_deref(),
            Some("high")
        );
    }

    fn test_opts() -> ChatRequestOptions {
        ChatRequestOptions {
            model_name: "Qwen4".to_owned(),
            reasoning_effort: ReasoningEffort::Medium,
            max_tokens: 1024,
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            seed: None,
            tool_call_mode: ToolCallMode::Native,
        }
    }

    #[tokio::test]
    async fn times_out_when_server_hangs_before_headers() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let _server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut req_buf = vec![0u8; 4096];
                let _ = sock.read(&mut req_buf).await;
                tokio::time::sleep(Duration::from_secs(10)).await;
            }
        });

        let client = LlamaClient::new(Client::new(), format!("http://127.0.0.1:{port}"))
            .with_timeouts(
                Duration::from_millis(80),
                Duration::from_millis(80),
                Duration::from_millis(80),
            );
        let messages = vec![ChatMessage {
            role: "user".to_owned(),
            content: Some("hi".to_owned()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let err = client
            .stream_chat(
                &messages,
                &[],
                None,
                &test_opts(),
                CancellationToken::new(),
                |_| StreamAction::Continue,
            )
            .await
            .expect_err("hung headers must time out");
        assert!(
            err.to_string().contains("HTTP headers"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn times_out_when_sse_stream_stalls_mid_response() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let _server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut req_buf = vec![0u8; 4096];
                let _ = sock.read(&mut req_buf).await;
                let head = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Transfer-Encoding: chunked\r\n\r\n",
                );
                let chunk = "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n";
                let frame = format!("{:x}\r\n{}\r\n", chunk.len(), chunk);
                let _ = sock.write_all(head.as_bytes()).await;
                let _ = sock.write_all(frame.as_bytes()).await;
                let _ = sock.flush().await;
                tokio::time::sleep(Duration::from_secs(10)).await;
            }
        });

        let client = LlamaClient::new(Client::new(), format!("http://127.0.0.1:{port}"))
            .with_timeouts(
                Duration::from_secs(5),
                Duration::from_secs(5),
                Duration::from_millis(80),
            );
        let messages = vec![ChatMessage {
            role: "user".to_owned(),
            content: Some("hi".to_owned()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let err = client
            .stream_chat(
                &messages,
                &[],
                None,
                &test_opts(),
                CancellationToken::new(),
                |_| StreamAction::Continue,
            )
            .await
            .expect_err("stalled SSE stream must time out");
        assert!(
            err.to_string().contains("SSE chunk"),
            "unexpected error: {err}"
        );
    }
}
