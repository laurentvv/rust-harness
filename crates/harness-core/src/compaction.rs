use crate::prompt::estimate_tokens;
use crate::store::{EventStore, active_surface_events};
use anyhow::{Context, Result, bail};
use harness_llama::{ChatMessage, ChatRequestOptions, ChatToolDef, LlamaClient, StreamAction};
use harness_protocol::{
    ContextBreakdown, ContextConfig, EventPayload, LlamaProps, LlamaServerConfig, SessionEvent,
    SurfaceOp,
};
use regex::Regex;
use std::collections::BTreeSet;
use std::sync::LazyLock;
use tokio_util::sync::CancellationToken;

static SUMMARY_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<summary>\s*(.*?)\s*</summary>").expect("valid summary regex")
});

/// Computes token breakdown across system prompt, AGENTS.md, skills, conversation, and tool outputs.
#[must_use]
pub fn compute_context_breakdown(
    events: &[SessionEvent],
    system_tokens: usize,
    agents_tokens: usize,
    memory_tokens: usize,
    skills_tokens: usize,
    microcompacted: bool,
    ctx_cfg: &ContextConfig,
) -> ContextBreakdown {
    let active = active_surface_events(events);

    let mut conv_tokens = 0usize;
    let mut tool_tokens = 0usize;
    let mut tool_positions = Vec::new();
    let mut assistant_reasoning_tokens = Vec::new();

    for (idx, ev) in active.iter().enumerate() {
        match &ev.payload {
            EventPayload::UserMessage { text, .. } => conv_tokens += estimate_tokens(text),
            EventPayload::CompactionSummary {
                summary,
                read_files,
                modified_files,
            } => {
                conv_tokens += estimate_tokens(summary)
                    + estimate_tokens(&read_files.join(", "))
                    + estimate_tokens(&modified_files.join(", "));
            }
            EventPayload::AssistantMessage {
                reasoning,
                content,
                tool_calls,
                ..
            } => {
                let r_tok = estimate_tokens(reasoning);
                assistant_reasoning_tokens.push(r_tok);
                conv_tokens += r_tok + estimate_tokens(content);
                for tc in tool_calls {
                    conv_tokens += estimate_tokens(&tc.name)
                        + estimate_tokens(tc.raw_arguments.as_deref().unwrap_or("{}"));
                }
            }
            EventPayload::ToolResult(tr) => {
                tool_positions.push((idx, estimate_tokens(&tr.content)));
            }
            _ => {}
        }
    }

    if microcompacted {
        let reasoning_cutoff = assistant_reasoning_tokens
            .len()
            .saturating_sub(ctx_cfg.prune_old_reasoning_turns);
        let pruned_reasoning: usize = assistant_reasoning_tokens[..reasoning_cutoff].iter().sum();
        conv_tokens = conv_tokens.saturating_sub(pruned_reasoning);
    }

    let cutoff = if microcompacted {
        tool_positions
            .len()
            .saturating_sub(ctx_cfg.keep_recent_tool_results)
    } else {
        0
    };
    for (i, (_, tok)) in tool_positions.iter().enumerate() {
        if i < cutoff {
            tool_tokens += 8; // "[Old tool result content cleared]"
        } else {
            tool_tokens += *tok;
        }
    }

    ContextBreakdown {
        system_tokens,
        agents_tokens,
        memory_tokens,
        skills_tokens,
        conversation_tokens: conv_tokens,
        tool_results_tokens: tool_tokens,
    }
}

/// Estimates total prompt tokens, grounding in the latest `llama-server` `usage.prompt_tokens`
/// when available and valid (no compaction/microcompact invalidated it), plus heuristic tokens
/// for trailing events emitted since that turn. Returns `(estimated_tokens, using_exact_usage)`.
#[must_use]
pub fn estimate_projected_context_tokens(
    events: &[SessionEvent],
    breakdown: &ContextBreakdown,
    tool_schema_tokens: usize,
    microcompacted: bool,
) -> (usize, bool) {
    let active = active_surface_events(events);
    let summary_seq = active
        .first()
        .filter(|ev| matches!(ev.payload, EventPayload::CompactionSummary { .. }))
        .map_or(0, |ev| ev.seq);
    if !microcompacted
        && let Some((idx, exact_prompt, exact_completion)) =
            active.iter().enumerate().rev().find_map(|(i, ev)| {
                if ev.seq > summary_seq
                    && let EventPayload::AssistantMessage { usage, .. } = &ev.payload
                    && usage.prompt_tokens > 0
                {
                    return Some((
                        i,
                        usage.prompt_tokens as usize,
                        usage.completion_tokens as usize,
                    ));
                }
                None
            })
    {
        let mut trailing = 0usize;
        for ev in &active[idx + 1..] {
            trailing += event_heuristic_tokens(ev);
        }
        return (exact_prompt + exact_completion + trailing, true);
    }

    (breakdown.total() + tool_schema_tokens, false)
}

fn event_heuristic_tokens(ev: &SessionEvent) -> usize {
    match &ev.payload {
        EventPayload::UserMessage { text, .. } => estimate_tokens(text),
        EventPayload::AssistantMessage {
            reasoning,
            content,
            tool_calls,
            ..
        } => {
            let tc_tok: usize = tool_calls
                .iter()
                .map(|tc| {
                    estimate_tokens(&tc.name)
                        + estimate_tokens(tc.raw_arguments.as_deref().unwrap_or("{}"))
                })
                .sum();
            estimate_tokens(reasoning) + estimate_tokens(content) + tc_tok
        }
        EventPayload::ToolResult(tr) => estimate_tokens(&tr.content),
        EventPayload::CompactionSummary { summary, .. } => estimate_tokens(summary),
        _ => 0,
    }
}

/// Checks whether Tier-1 Microcompact should run (`>= threshold_pct%` context window).
#[must_use]
pub fn should_microcompact(used_tokens: usize, ctx_size: usize, threshold_pct: u8) -> bool {
    ctx_size > 0 && used_tokens * 100 >= ctx_size * usize::from(threshold_pct.clamp(10, 98))
}

/// Checks whether Tier-2 LLM Compaction should run (`>= threshold_pct%` context window).
#[must_use]
pub fn should_full_compact(used_tokens: usize, ctx_size: usize, threshold_pct: u8) -> bool {
    ctx_size > 0 && used_tokens * 100 >= ctx_size * usize::from(threshold_pct.clamp(20, 99))
}

/// Counts active tool results in the current surface window.
#[must_use]
pub fn count_active_tool_results(events: &[SessionEvent]) -> usize {
    active_surface_events(events)
        .into_iter()
        .filter(|e| matches!(e.payload, EventPayload::ToolResult(_)))
        .count()
}

/// Finds a safe compaction cut index in `events` that keeps at least `keep_recent_tokens`
/// at the tail and NEVER splits an `AssistantMessage(tool_calls)` from its `ToolResult`s (`pi` rule).
#[must_use]
pub fn find_safe_cut_index(events: &[SessionEvent], keep_recent_tokens: usize) -> usize {
    if events.len() <= 2 || keep_recent_tokens == 0 {
        return events.len();
    }
    let mut tail_tokens = 0usize;
    let mut candidate = events.len();
    for (idx, ev) in events.iter().enumerate().rev() {
        tail_tokens += event_heuristic_tokens(ev);
        candidate = idx;
        if tail_tokens >= keep_recent_tokens {
            break;
        }
    }

    // Never leave an orphaned ToolResult or Assistant(tool_calls) split across the cut boundary,
    // even when MetadataOnly events sit between AssistantMessage and its ToolResults.
    let mut prefix_call_ids: BTreeSet<&str> = BTreeSet::new();
    for ev in &events[..candidate] {
        if let EventPayload::AssistantMessage { tool_calls, .. } = &ev.payload {
            for tc in tool_calls {
                prefix_call_ids.insert(tc.id.as_str());
            }
        }
    }
    let mut last_orphan_idx: Option<usize> = None;
    for (offset, ev) in events[candidate..].iter().enumerate() {
        if let EventPayload::ToolResult(tr) = &ev.payload
            && prefix_call_ids.contains(tr.tool_call_id.as_str())
        {
            last_orphan_idx = Some(candidate + offset);
        }
    }
    if let Some(last_idx) = last_orphan_idx {
        candidate = last_idx + 1;
    }
    while candidate < events.len()
        && matches!(events[candidate].payload, EventPayload::ToolResult(_))
    {
        candidate += 1;
    }
    candidate
}

/// Collects cumulative `read_files` and `modified_files` from events before compaction.
#[must_use]
pub fn collect_touched_files(events: &[SessionEvent]) -> (Vec<String>, Vec<String>) {
    let mut read_files = BTreeSet::new();
    let mut modified_files = BTreeSet::new();
    for ev in events {
        if let EventPayload::AssistantMessage { tool_calls, .. } = &ev.payload {
            for tc in tool_calls {
                if let Some(p) = tc.arguments.get("path").and_then(|v| v.as_str()) {
                    match tc.name.as_str() {
                        "read_file" => {
                            read_files.insert(p.to_owned());
                        }
                        "edit_file" | "write_file" => {
                            modified_files.insert(p.to_owned());
                        }
                        _ => {}
                    }
                }
            }
        } else if let EventPayload::CompactionSummary {
            read_files: prev_r,
            modified_files: prev_m,
            ..
        } = &ev.payload
        {
            for r in prev_r {
                read_files.insert(r.clone());
            }
            for m in prev_m {
                modified_files.insert(m.clone());
            }
        }
    }
    (
        read_files.into_iter().collect(),
        modified_files.into_iter().collect(),
    )
}

/// Extracts `<summary>...</summary>` from the summarizer response and rejects tagless preambles
/// (ported from ZCode `compact/README.md`).
pub fn extract_summary_tag(raw: &str) -> Result<String> {
    let caps = SUMMARY_TAG_RE.captures(raw).ok_or_else(|| {
        anyhow::anyhow!("Compaction response missing required <summary>...</summary> tags")
    })?;
    let body = caps.get(1).map(|m| m.as_str().trim()).unwrap_or_default();
    if body.is_empty() {
        bail!("Compaction <summary> tag was empty");
    }
    Ok(body.to_owned())
}

/// Deterministic fallback summary when LLM summarization fails during an emergency overflow.
#[must_use]
pub fn build_deterministic_fallback_summary(
    events: &[SessionEvent],
    read_files: &[String],
    modified_files: &[String],
) -> String {
    let mut user_goals = Vec::new();
    let mut last_assistant = String::new();
    for ev in events {
        match &ev.payload {
            EventPayload::UserMessage { text, hidden } if !hidden => {
                let clipped: String = text.chars().take(240).collect();
                user_goals.push(format!("- {clipped}"));
            }
            EventPayload::CompactionSummary { summary, .. } => {
                let clipped: String = summary.chars().take(600).collect();
                user_goals.push(format!("Prior summary: {clipped}"));
            }
            EventPayload::AssistantMessage { content, .. } if !content.trim().is_empty() => {
                last_assistant = content.chars().take(400).collect();
            }
            _ => {}
        }
    }
    if user_goals.len() > 6 {
        let skip = user_goals.len() - 6;
        user_goals.drain(..skip);
    }
    format!(
        "## Goal & Context (Deterministic Fallback)\n{}\n\n## Files & Progress\n- Read: {}\n- Modified: {}\n- Last assistant note: {}",
        user_goals.join("\n"),
        if read_files.is_empty() {
            "none".to_owned()
        } else {
            read_files.join(", ")
        },
        if modified_files.is_empty() {
            "none".to_owned()
        } else {
            modified_files.join(", ")
        },
        if last_assistant.is_empty() {
            "(in progress)".to_owned()
        } else {
            last_assistant
        }
    )
}

/// Runs KV-cache-safe Tier-2 compaction by replaying the exact active prefix + tools
/// (preserving `keep_recent_tokens` tail when `keep_recent_tokens > 0`) and appending the
/// compaction prompt as the final `user` message.
#[allow(clippy::too_many_arguments)]
pub async fn run_kv_safe_compaction(
    store: &EventStore,
    session_id: &str,
    client: &LlamaClient,
    cfg: &LlamaServerConfig,
    ctx_cfg: &ContextConfig,
    props: Option<&LlamaProps>,
    system_prompt: &str,
    tools: &[ChatToolDef],
    microcompacted: bool,
    keep_recent_tokens: usize,
    cancel: CancellationToken,
) -> Result<(String, usize)> {
    let all_events = store.load_events(session_id)?;
    let active_owned: Vec<SessionEvent> = active_surface_events(&all_events)
        .into_iter()
        .cloned()
        .collect();
    if active_owned.is_empty() {
        bail!("Nothing to compact yet.");
    }

    let cut_idx = find_safe_cut_index(&active_owned, keep_recent_tokens);
    let prefix: &[SessionEvent] = if cut_idx >= 2 && cut_idx < active_owned.len() {
        &active_owned[..cut_idx]
    } else {
        &active_owned[..]
    };

    let has_prior_summary = prefix
        .iter()
        .any(|e| matches!(e.payload, EventPayload::CompactionSummary { .. }));

    // Match the live message projection flags exactly so llama.cpp reuses the warm KV-cache prefix!
    let mut messages = EventStore::derive_messages(
        prefix,
        system_prompt,
        microcompacted.then_some(ctx_cfg.keep_recent_tool_results),
        microcompacted.then_some(ctx_cfg.prune_old_reasoning_turns),
    );

    let instruction = if has_prior_summary {
        "Update the previous <compaction-summary> with all new progress from the conversation above, wrapped strictly in <summary>...</summary> tags. \
         Do NOT call any tools. Preserve prior key facts and include sections: Goal, Progress (Done / Remaining), Key Decisions, Files & Symbols, Critical Context."
    } else {
        "Summarize the conversation above into a concise technical handoff wrapped strictly in <summary>...</summary> tags. \
         Do NOT call any tools. Include exact sections: Goal, Progress (Done / Remaining), Key Decisions, Files & Symbols, Critical Context."
    };

    messages.push(ChatMessage {
        role: "user".to_owned(),
        content: Some(instruction.to_owned()),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
    });

    let opts = ChatRequestOptions {
        model_name: cfg.display_model_name(),
        reasoning_effort: harness_protocol::ReasoningEffort::Low,
        max_tokens: 2_048,
        temperature: 0.2,
        top_p: cfg.top_p,
        top_k: cfg.top_k,
        min_p: cfg.min_p,
        seed: None,
        tool_call_mode: cfg.tool_call_mode,
    };

    let res = client
        .stream_chat(&messages, tools, props, &opts, cancel, |_| {
            StreamAction::Continue
        })
        .await
        .context("compaction LLM call failed")?;

    if !res.tool_calls.is_empty() {
        bail!("Compaction model tried to invoke tools instead of summarizing");
    }

    let summary = extract_summary_tag(&res.content)?;
    let (read_files, modified_files) = collect_touched_files(prefix);
    let (start_seq, end_seq) = prefix_seq_bounds(prefix);

    store.append_event(
        session_id,
        SurfaceOp::Replace { start_seq, end_seq },
        EventPayload::CompactionSummary {
            summary: summary.clone(),
            read_files,
            modified_files,
        },
    )?;

    let saved_tokens = prefix.iter().map(event_heuristic_tokens).sum();
    Ok((summary, saved_tokens))
}

/// Applies deterministic compaction without calling the LLM (used when context overflow blocks even summarization).
pub fn run_deterministic_emergency_compaction(
    store: &EventStore,
    session_id: &str,
    keep_recent_tokens: usize,
) -> Result<(String, usize)> {
    let all_events = store.load_events(session_id)?;
    let active_owned: Vec<SessionEvent> = active_surface_events(&all_events)
        .into_iter()
        .cloned()
        .collect();
    if active_owned.is_empty() {
        bail!("Nothing to compact.");
    }
    let cut_idx = find_safe_cut_index(&active_owned, keep_recent_tokens);
    let prefix: &[SessionEvent] = if cut_idx >= 2 && cut_idx < active_owned.len() {
        &active_owned[..cut_idx]
    } else {
        &active_owned[..]
    };
    let (read_files, modified_files) = collect_touched_files(prefix);
    let summary = build_deterministic_fallback_summary(prefix, &read_files, &modified_files);
    let (start_seq, end_seq) = prefix_seq_bounds(prefix);
    store.append_event(
        session_id,
        SurfaceOp::Replace { start_seq, end_seq },
        EventPayload::CompactionSummary {
            summary: summary.clone(),
            read_files,
            modified_files,
        },
    )?;
    let saved_tokens = prefix.iter().map(event_heuristic_tokens).sum();
    Ok((summary, saved_tokens))
}

/// Computes `(start_seq, end_seq)` for a compaction prefix, handling prior `SurfaceOp::Replace`
/// events whose own `seq` may be higher than retained tail events.
fn prefix_seq_bounds(prefix: &[SessionEvent]) -> (i64, i64) {
    let mut min_seq: Option<i64> = None;
    let mut max_seq: Option<i64> = None;
    for ev in prefix {
        if let SurfaceOp::Replace { start_seq, end_seq } = ev.surface_op {
            min_seq = Some(min_seq.map_or(start_seq, |m| m.min(start_seq)));
            max_seq = Some(max_seq.map_or(end_seq, |m| m.max(end_seq)));
        } else {
            min_seq = Some(min_seq.map_or(ev.seq, |m| m.min(ev.seq)));
            max_seq = Some(max_seq.map_or(ev.seq, |m| m.max(ev.seq)));
        }
    }
    (min_seq.unwrap_or(1), max_seq.unwrap_or(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use harness_protocol::{FinishReason, TokenUsage, ToolCallRecord, ToolResultRecord};

    #[test]
    fn cut_index_never_splits_tool_call_from_result() {
        let now = chrono::Utc::now();
        let events = vec![
            SessionEvent {
                session_id: "s".into(),
                seq: 1,
                parent_seq: None,
                timestamp: now,
                surface_op: SurfaceOp::Append,
                payload: EventPayload::UserMessage {
                    text: "a".repeat(400),
                    hidden: false,
                },
            },
            SessionEvent {
                session_id: "s".into(),
                seq: 2,
                parent_seq: Some(1),
                timestamp: now,
                surface_op: SurfaceOp::Append,
                payload: EventPayload::AssistantMessage {
                    reasoning: String::new(),
                    content: String::new(),
                    tool_calls: vec![ToolCallRecord {
                        id: "c1".into(),
                        name: "read_file".into(),
                        arguments: serde_json::json!({"path":"a.rs"}),
                        raw_arguments: None,
                    }],
                    finish_reason: FinishReason::ToolCalls,
                    usage: TokenUsage::default(),
                },
            },
            SessionEvent {
                session_id: "s".into(),
                seq: 3,
                parent_seq: Some(2),
                timestamp: now,
                surface_op: SurfaceOp::Append,
                payload: EventPayload::ToolResult(ToolResultRecord {
                    tool_call_id: "c1".into(),
                    tool_name: "read_file".into(),
                    ok: true,
                    content: "z".repeat(400),
                    diff_preview: None,
                    spill_path: None,
                    screenshot_path: None,
                    duration_ms: 1,
                }),
            },
        ];

        let cut = find_safe_cut_index(&events, 50);
        assert!(!matches!(
            events.get(cut).map(|e| &e.payload),
            Some(EventPayload::ToolResult(_))
        ));
    }

    #[test]
    fn extracts_summary_and_rejects_tagless_preamble() {
        assert!(extract_summary_tag("Let me read the file first...").is_err());
        let ok =
            extract_summary_tag("<analysis>noise</analysis>\n<summary>Goal: build app</summary>")
                .unwrap();
        assert_eq!(ok, "Goal: build app");
    }

    #[test]
    fn partial_replace_keeps_recent_tail_and_prunes_old_reasoning() {
        let now = chrono::Utc::now();
        let events = vec![
            SessionEvent {
                session_id: "s".into(),
                seq: 1,
                parent_seq: None,
                timestamp: now,
                surface_op: SurfaceOp::Append,
                payload: EventPayload::UserMessage {
                    text: "old prompt".into(),
                    hidden: false,
                },
            },
            SessionEvent {
                session_id: "s".into(),
                seq: 2,
                parent_seq: Some(1),
                timestamp: now,
                surface_op: SurfaceOp::Append,
                payload: EventPayload::AssistantMessage {
                    reasoning: "old thought".into(),
                    content: "old reply".into(),
                    tool_calls: vec![],
                    finish_reason: FinishReason::Stop,
                    usage: TokenUsage::default(),
                },
            },
            SessionEvent {
                session_id: "s".into(),
                seq: 3,
                parent_seq: Some(2),
                timestamp: now,
                surface_op: SurfaceOp::Append,
                payload: EventPayload::UserMessage {
                    text: "recent prompt".into(),
                    hidden: false,
                },
            },
            SessionEvent {
                session_id: "s".into(),
                seq: 4,
                parent_seq: Some(3),
                timestamp: now,
                surface_op: SurfaceOp::Append,
                payload: EventPayload::AssistantMessage {
                    reasoning: "recent thought".into(),
                    content: "recent reply".into(),
                    tool_calls: vec![],
                    finish_reason: FinishReason::Stop,
                    usage: TokenUsage {
                        prompt_tokens: 1200,
                        completion_tokens: 80,
                        ..Default::default()
                    },
                },
            },
            // Partial compaction replacing seq 1..=2 while keeping seq 3..=4
            SessionEvent {
                session_id: "s".into(),
                seq: 5,
                parent_seq: Some(4),
                timestamp: now,
                surface_op: SurfaceOp::Replace {
                    start_seq: 1,
                    end_seq: 2,
                },
                payload: EventPayload::CompactionSummary {
                    summary: "compacted prefix".into(),
                    read_files: vec![],
                    modified_files: vec![],
                },
            },
        ];

        let msgs = EventStore::derive_messages(&events, "sys", Some(5), Some(1));
        assert_eq!(msgs[0].role, "system");
        assert!(
            msgs[1]
                .content
                .as_deref()
                .unwrap()
                .contains("compacted prefix")
        );
        assert_eq!(msgs[2].content.as_deref(), Some("recent prompt"));
        assert_eq!(msgs[3].content.as_deref(), Some("recent reply"));
        assert_eq!(msgs[3].reasoning_content.as_deref(), Some("recent thought"));

        // Immediately after partial compaction (seq 5), pre-compaction usage on seq 4 is stale
        // and must NOT be trusted (otherwise auto-compact loops back-to-back).
        let bd = compute_context_breakdown(&events, 100, 0, 0, 0, false, &ContextConfig::default());
        let (proj, is_exact) = estimate_projected_context_tokens(&events, &bd, 200, false);
        assert!(!is_exact);
        assert!(proj < 1200);

        // Once a post-compaction AssistantMessage arrives (seq 6 > summary seq 5), exact usage resumes.
        let mut with_post = events.clone();
        with_post.push(SessionEvent {
            session_id: "s".into(),
            seq: 6,
            parent_seq: Some(5),
            timestamp: now,
            surface_op: SurfaceOp::Append,
            payload: EventPayload::AssistantMessage {
                reasoning: String::new(),
                content: "post-compact reply".into(),
                tool_calls: vec![],
                finish_reason: FinishReason::Stop,
                usage: TokenUsage {
                    prompt_tokens: 400,
                    completion_tokens: 50,
                    ..Default::default()
                },
            },
        });
        let bd2 =
            compute_context_breakdown(&with_post, 100, 0, 0, 0, false, &ContextConfig::default());
        let (proj2, is_exact2) = estimate_projected_context_tokens(&with_post, &bd2, 200, false);
        assert!(is_exact2);
        assert_eq!(proj2, 450);

        // Second partial compaction must never resurrect the first CompactionSummary (seq 5).
        let (s2, e2) = prefix_seq_bounds(&[with_post[4].clone(), with_post[2].clone()]);
        assert_eq!((s2, e2), (1, 3));
        with_post.push(SessionEvent {
            session_id: "s".into(),
            seq: 7,
            parent_seq: Some(6),
            timestamp: now,
            surface_op: SurfaceOp::Replace {
                start_seq: s2,
                end_seq: e2,
            },
            payload: EventPayload::CompactionSummary {
                summary: "second summary".into(),
                read_files: vec![],
                modified_files: vec![],
            },
        });
        let active2 = active_surface_events(&with_post);
        let summary_count = active2
            .iter()
            .filter(|ev| matches!(ev.payload, EventPayload::CompactionSummary { .. }))
            .count();
        assert_eq!(summary_count, 1);
        assert_eq!(active2[0].seq, 7);
    }
}
