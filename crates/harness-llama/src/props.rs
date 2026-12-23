use anyhow::{Context, Result};
use harness_protocol::{LlamaMetrics, LlamaProps};
use reqwest::Client;
use serde_json::Value;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Reasoning effort levels exposed for Qwen4-style templates through robigusd's
/// `chat_template_kwargs`.
pub const REASONING_EFFORT_LEVELS: [&str; 4] = ["off", "low", "medium", "high"];

/// Queries `GET /props` on `llama-server` and extracts model & thinking capabilities.
pub async fn fetch_llama_props(http: &Client, base_url: &str) -> Result<LlamaProps> {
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

/// Parses `GET /props` JSON from `llama-server` into [`LlamaProps`].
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

/// Probes either `robigusd` (`GET /v1/models`) or `llama-server` (`GET /props`) depending on
/// `is_robigusd`, falling back automatically if an external server of the other backend is attached.
pub async fn fetch_backend_props(
    http: &Client,
    base_url: &str,
    expected_id: Option<&str>,
    is_robigusd: bool,
) -> Result<LlamaProps> {
    if is_robigusd {
        fetch_props(http, base_url, expected_id).await
    } else {
        fetch_llama_props(http, base_url).await
    }
}

/// Probes the `robigusd` model catalog (`GET /v1/models`) and builds [`LlamaProps`]
/// for the requested model.
///
/// `expected_id` selects a catalog entry by id (the models folder may hold
/// several GGUFs, e.g. a drafter file); `None` picks the first native
/// (`native-vulkan`) entry. `n_ctx` comes from `robigus.max_ctx`, which is only
/// populated once the model is resident — callers must load the model first
/// (see [`crate::manager`]) or accept `n_ctx == 0` for cold entries.
pub async fn fetch_props(
    http: &Client,
    base_url: &str,
    expected_id: Option<&str>,
) -> Result<LlamaProps> {
    let url = format!("{base_url}/v1/models");
    let resp = http
        .get(&url)
        .timeout(PROBE_TIMEOUT)
        .send()
        .await
        .with_context(|| format!("GET {url} failed"))?;
    let val: Value = resp
        .error_for_status()
        .context("GET /v1/models returned error status")?
        .json()
        .await
        .context("invalid JSON from /v1/models")?;
    parse_models_json(&val, expected_id)
        .with_context(|| format!("no usable robigusd model in {url}"))
}

/// Builds [`LlamaProps`] from an `robigusd` `/v1/models` response.
pub fn parse_models_json(val: &Value, expected_id: Option<&str>) -> Result<LlamaProps> {
    let entries = val
        .get("data")
        .and_then(Value::as_array)
        .context("missing 'data' array in /v1/models payload")?;

    fn from_entry(entry: &Value) -> Option<LlamaProps> {
        let id = entry.get("id")?.as_str()?;
        let robigus = entry.get("robigus")?;
        if robigus.get("engine").and_then(Value::as_str) != Some("native-vulkan") {
            return None;
        }
        let n_ctx = robigus
            .get("max_ctx")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(u32::MAX as u64) as u32;
        Some(LlamaProps {
            model_alias: id.to_owned(),
            n_ctx,
            // The native engine routes `chat_template_kwargs` through the
            // model's own template; bridge backends are not managed here.
            supports_enable_thinking: true,
            reasoning_effort_levels: REASONING_EFFORT_LEVELS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        })
    }

    let props = match expected_id {
        // Per-entry id filter: the catalog may hold several native entries and
        // the configured model is not guaranteed to come first.
        Some(id) => entries
            .iter()
            .find_map(|e| from_entry(e).filter(|p| p.model_alias == id)),
        None => entries.iter().find_map(from_entry),
    };
    props.with_context(|| "no native-vulkan model matching the request in /v1/models")
}

/// Polls runtime telemetry for either `robigusd` (`GET /v1/robigus/status`) or `llama-server`
/// (`GET /slots` + `GET /metrics`).
pub async fn poll_runtime_metrics(
    http: &Client,
    base_url: &str,
    is_robigusd: bool,
    metrics: &mut LlamaMetrics,
) {
    if is_robigusd {
        let Ok(resp) = http
            .get(format!("{base_url}/v1/robigus/status"))
            .timeout(PROBE_TIMEOUT)
            .send()
            .await
        else {
            return;
        };
        if !resp.status().is_success() {
            return;
        }
        let Ok(val) = resp.json::<Value>().await else {
            return;
        };
        apply_status_metrics(&val, metrics);
        return;
    }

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

/// Parses `GET /slots` response from `llama-server`, returning `(active_slots_count, max_n_ctx)`.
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

/// Applies an `robigusd` status payload to the telemetry metrics.
pub fn apply_status_metrics(val: &Value, metrics: &mut LlamaMetrics) {
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let generated = val
        .get("tokens_generated_total")
        .and_then(Value::as_u64)
        .unwrap_or(metrics.prev_tokens_generated_total);

    if metrics.prev_poll_ms > 0 && now_ms > metrics.prev_poll_ms {
        let dt_s = (now_ms - metrics.prev_poll_ms) as f32 / 1000.0;
        let dtok = generated.saturating_sub(metrics.prev_tokens_generated_total) as f32;
        let tps = dtok / dt_s;
        if tps.is_finite() && tps > 0.0 {
            metrics.gen_tok_s = tps;
            metrics.gen_history_tok_s.push(tps);
            let keep = 120usize;
            if metrics.gen_history_tok_s.len() > keep {
                let drop = metrics.gen_history_tok_s.len() - keep;
                metrics.gen_history_tok_s.drain(0..drop);
            }
        }
    }
    metrics.prev_tokens_generated_total = generated;
    metrics.prev_poll_ms = now_ms;

    let requests = val
        .get("requests_total")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let hits = val
        .get("kv_radix_hits_total")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if requests > 0 {
        metrics.kv_cache_hit_ratio = hits as f32 / requests as f32;
    }

    // Resident model descriptor (`active.max_ctx`); `models[]` only lists the
    // cold catalog without a served context.
    if let Some(ctx) = val.pointer("/active/max_ctx").and_then(Value::as_u64) {
        metrics.context_max_tokens = ctx as usize;
    }
    // Robigusd has no slot table: "active" means a model is resident.
    metrics.active_slots = u32::from(val.get("active").is_some_and(Value::is_object));
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn catalog() -> Value {
        json!({
            "object": "list",
            "data": [
                {"id": "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS", "object": "model", "owned_by": "robigus",
                 "robigus": {"arch": "qwen4exp", "engine": "native-vulkan", "residency": "cold_catalog",
                          "modalities": ["text"], "max_ctx": null}},
                {"id": "dflash-Qwen4-35B-A3B-Q8_0", "object": "model", "owned_by": "robigus",
                 "robigus": {"arch": "dflash", "engine": "bridge-llama", "residency": "cold_catalog",
                          "modalities": ["text"], "max_ctx": null}}
            ]
        })
    }

    #[test]
    fn parses_catalog_by_id_and_skips_bridge_entries() {
        let props = parse_models_json(&catalog(), Some("Qwen4-35B-A3B-Uncensored-AD-IQ4_XS"))
            .expect("props");
        assert_eq!(props.model_alias, "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS");
        assert_eq!(props.n_ctx, 0, "cold catalog entry has no served ctx yet");
        assert!(props.supports_enable_thinking);
        assert_eq!(
            props.reasoning_effort_levels,
            vec!["off", "low", "medium", "high"]
        );

        let props = parse_models_json(&catalog(), None).expect("props");
        assert_eq!(props.model_alias, "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS");

        assert!(parse_models_json(&catalog(), Some("dflash-Qwen4-35B-A3B-Q8_0")).is_err());
    }

    #[test]
    fn picks_native_entry_by_id_among_several() {
        // Regression: the id filter must scan every native entry, not only the
        // first one (a models folder can hold several native-vulkan GGUFs).
        let mut val = catalog();
        val["data"].as_array_mut().expect("data").insert(
            0,
            json!({"id": "Other-Qwen4-Native", "object": "model", "owned_by": "robigus",
                       "robigus": {"arch": "qwen4exp", "engine": "native-vulkan",
                                "residency": "cold_catalog", "max_ctx": null}}),
        );
        let props =
            parse_models_json(&val, Some("Qwen4-35B-A3B-Uncensored-AD-IQ4_XS")).expect("props");
        assert_eq!(props.model_alias, "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS");
    }

    #[test]
    fn parses_resident_ctx_from_models() {
        let mut val = catalog();
        val["data"][0]["robigus"]["max_ctx"] = json!(32768u64);
        let props = parse_models_json(&val, None).expect("props");
        assert_eq!(props.n_ctx, 32768);
    }

    #[test]
    fn derives_gen_tok_s_from_status_deltas() {
        let mut metrics = LlamaMetrics::default();
        let status = json!({
            "tokens_generated_total": 100u64,
            "kv_radix_hits_total": 3u64,
            "requests_total": 10u64,
            "active": {"id": "m", "backend": "Vulkan (qwen4exp)", "kv_format": "f16", "max_ctx": 16384u64, "generating": true}
        });
        apply_status_metrics(&status, &mut metrics);
        assert_eq!(metrics.prev_tokens_generated_total, 100);
        assert_eq!(metrics.context_max_tokens, 16384);

        // Second poll 10 s later with 400 more tokens -> 40 tok/s.
        let mut status2 = status.clone();
        status2["tokens_generated_total"] = json!(500u64);
        metrics.prev_poll_ms -= 10_000;
        apply_status_metrics(&status2, &mut metrics);
        assert!(
            (metrics.gen_tok_s - 40.0).abs() < 0.5,
            "got {}",
            metrics.gen_tok_s
        );
        assert!((metrics.kv_cache_hit_ratio - 0.3).abs() < 1e-6);
        assert_eq!(metrics.active_slots, 1);
    }
}
