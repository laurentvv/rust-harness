use anyhow::{Context, Result};
use harness_protocol::{LlamaMetrics, LlamaProps};
use reqwest::Client;
use serde_json::Value;
use std::time::Duration;

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Queries `GET /props` on `llama-server` and extracts Qwen4 thinking capabilities.
pub async fn fetch_props(http: &Client, base_url: &str) -> Result<LlamaProps> {
    let url = format!("{base_url}/props");
    let resp = http
        .get(&url)
        .timeout(PROBE_TIMEOUT)
        .send()
        .await
        .with_context(|| format!("GET {url} failed"))?;
    let val: Value = resp
        .error_for_status()
        .context("GET /props returned error status")?
        .json()
        .await
        .context("invalid JSON from /props")?;
    Ok(parse_props_json(&val))
}

/// Extracts a clean display name from `model_alias` or full `.gguf` file paths.
fn clean_model_alias(raw: &str) -> String {
    let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw).trim();
    let no_ext =
        if base.len() > 5 && base.as_bytes()[base.len() - 5..].eq_ignore_ascii_case(b".gguf") {
            &base[..base.len() - 5]
        } else {
            base
        };
    let cleaned = if let Some((prefix, total)) = no_ext.rsplit_once("-of-")
        && !total.is_empty()
        && total.bytes().all(|b| b.is_ascii_digit())
        && let Some((stem, part)) = prefix.rsplit_once('-')
        && !part.is_empty()
        && part.bytes().all(|b| b.is_ascii_digit())
    {
        stem
    } else {
        no_ext
    };
    if cleaned.is_empty() {
        "Qwen4-35B-A3B".to_owned()
    } else {
        cleaned.to_owned()
    }
}

/// Parses `GET /props` JSON into `LlamaProps` (ported from `pi`'s `thinkingFromProps`).
#[must_use]
pub fn parse_props_json(val: &Value) -> LlamaProps {
    let raw_alias = val
        .get("model_alias")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            val.get("model_path")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or("Qwen4-35B-A3B");
    let model_alias = clean_model_alias(raw_alias);

    let n_ctx = val
        .pointer("/default_generation_settings/n_ctx")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(32_768);

    let mut reasoning_effort_levels: Vec<String> = val
        .pointer("/chat_template_caps/reasoning_effort_levels")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();

    let chat_template = val
        .get("chat_template")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let caps_enable_thinking = val
        .pointer("/chat_template_caps/supports_enable_thinking")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let supports_enable_thinking =
        caps_enable_thinking || chat_template.contains("enable_thinking");

    if reasoning_effort_levels.is_empty() && supports_enable_thinking {
        let mut inferred = vec!["off".to_owned(), "low".to_owned()];
        if chat_template.contains("medium") {
            inferred.push("medium".to_owned());
        }
        inferred.push("high".to_owned());
        if chat_template.contains("xhigh") {
            inferred.push("xhigh".to_owned());
        }
        reasoning_effort_levels = inferred;
    }

    LlamaProps {
        model_alias,
        n_ctx,
        supports_enable_thinking,
        reasoning_effort_levels,
    }
}

/// Polls `/slots` and `/metrics` (if enabled) and updates telemetry fields.
pub async fn poll_runtime_metrics(http: &Client, base_url: &str, metrics: &mut LlamaMetrics) {
    if let Ok(resp) = http
        .get(format!("{base_url}/slots"))
        .timeout(PROBE_TIMEOUT)
        .send()
        .await
        && resp.status().is_success()
        && let Ok(val) = resp.json::<Value>().await
    {
        let (active_slots, ctx) = parse_slots_json(&val);
        metrics.active_slots = active_slots;
        if ctx > 0 {
            metrics.context_max_tokens = ctx;
        }
    }

    if let Ok(resp) = http
        .get(format!("{base_url}/metrics"))
        .timeout(PROBE_TIMEOUT)
        .send()
        .await
        && resp.status().is_success()
        && let Ok(text) = resp.text().await
    {
        let (prompt_tps, gen_tps) = parse_prometheus_metrics(&text);
        if prompt_tps.is_finite() && prompt_tps > 0.0 {
            metrics.prompt_tok_s = prompt_tps;
        }
        if gen_tps.is_finite() && gen_tps > 0.0 {
            metrics.gen_tok_s = gen_tps;
        }
    }
}

/// Parses `GET /slots` response returning `(active_slots_count, max_n_ctx)`.
#[must_use]
pub fn parse_slots_json(val: &Value) -> (u32, usize) {
    let Some(arr) = val.as_array() else {
        return (0, 0);
    };
    let mut active = 0u32;
    let mut n_ctx = 0usize;
    for slot in arr {
        if slot
            .get("is_processing")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || slot.get("state").and_then(Value::as_u64).unwrap_or(0) != 0
        {
            active += 1;
        }
        if let Some(c) = slot.get("n_ctx").and_then(Value::as_u64) {
            n_ctx = n_ctx.max(c as usize);
        }
    }
    (active, n_ctx)
}

/// Parses Prometheus text format from `llama-server /metrics` for prompt/generation tok/s.
#[must_use]
pub fn parse_prometheus_metrics(text: &str) -> (f32, f32) {
    let mut prompt_tps = 0.0f32;
    let mut gen_tps = 0.0f32;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(val_str) = trimmed.strip_prefix("llamacpp:prompt_tokens_seconds ") {
            if let Ok(v) = val_str.trim().parse::<f32>() {
                prompt_tps = v;
            }
        } else if let Some(val_str) = trimmed.strip_prefix("llamacpp:predicted_tokens_seconds ")
            && let Ok(v) = val_str.trim().parse::<f32>()
        {
            gen_tps = v;
        }
    }
    (prompt_tps, gen_tps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_qwen4_props_and_slots() {
        let props_json = json!({
            "model_alias": "Qwen4-35B-A3B",
            "default_generation_settings": { "n_ctx": 32768 },
            "chat_template": "{% if enable_thinking %}<think>{% endif %}",
            "chat_template_caps": {
                "reasoning_effort_levels": ["off", "low", "medium", "high"]
            }
        });
        let props = parse_props_json(&props_json);
        assert_eq!(props.model_alias, "Qwen4-35B-A3B");
        assert_eq!(props.n_ctx, 32768);
        assert!(props.supports_enable_thinking);
        assert_eq!(props.reasoning_effort_levels.len(), 4);

        let slots = json!([{ "id": 0, "is_processing": true, "n_ctx": 32768 }]);
        assert_eq!(parse_slots_json(&slots), (1, 32768));

        let prom = "# HELP ...\nllamacpp:prompt_tokens_seconds 412.5\nllamacpp:predicted_tokens_seconds 43.2\n";
        assert_eq!(parse_prometheus_metrics(prom), (412.5, 43.2));
    }

    #[test]
    fn cleans_gguf_path_and_shard_suffix() {
        let props_json = json!({
            "model_alias": "D:\\Modeles_LLM\\Qwen4-35B-A3B-Uncensored\\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf"
        });
        assert_eq!(
            parse_props_json(&props_json).model_alias,
            "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS"
        );
        assert_eq!(
            parse_props_json(&json!({ "model_alias": "Qwen4-Mock" })).model_alias,
            "Qwen4-Mock"
        );
        assert_eq!(
            parse_props_json(&json!({ "model_alias": "" })).model_alias,
            "Qwen4-35B-A3B"
        );
        // Empty model_alias must fall back to model_path, and multi-byte UTF-8 must not panic.
        assert_eq!(
            parse_props_json(&json!({ "model_alias": "", "model_path": "ééé.gguf" })).model_alias,
            "ééé"
        );
        assert_eq!(
            parse_props_json(&json!({ "model_alias": "ééé" })).model_alias,
            "ééé"
        );
    }
}
