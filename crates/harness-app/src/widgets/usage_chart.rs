//! Per-turn telemetry chart ("context over time") for the right inspector.
//!
//! Derives everything from the session's own events — `AssistantMessage.usage` plus compaction
//! markers — so the chart is identical after a reload or a fork (same projection the model saw).

use crate::theme::Palette;
use egui::{Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use harness_protocol::{EventPayload, FinishReason, SessionEvent};
use std::sync::Arc;

/// One model step plotted on the chart.
#[derive(Clone, Copy, Debug)]
pub struct UsagePoint {
    pub seq: i64,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    pub gen_tok_s: f32,
    pub prompt_tok_s: f32,
    pub duration_ms: u64,
    pub aborted: bool,
}

/// Per-step usage series plus the compaction events to mark on the timeline.
#[derive(Default, Clone, Debug)]
pub struct UsageSeries {
    pub points: Vec<UsagePoint>,
    pub compaction_seqs: Vec<i64>,
}

/// Projects the event log into the plotted series. Cheap enough to run when the event count
/// changes (see [`crate::state::UiState::usage_series_cached`]), not per frame.
#[must_use]
pub fn usage_series(events: &[Arc<SessionEvent>]) -> UsageSeries {
    let mut series = UsageSeries::default();
    for ev in events {
        match &ev.payload {
            EventPayload::AssistantMessage {
                usage,
                finish_reason,
                ..
            } => {
                if usage.prompt_tokens == 0 && usage.completion_tokens == 0 {
                    continue;
                }
                series.points.push(UsagePoint {
                    seq: ev.seq,
                    prompt_tokens: usage.prompt_tokens,
                    cached_tokens: usage.cached_tokens,
                    completion_tokens: usage.completion_tokens,
                    gen_tok_s: usage.gen_tok_s.unwrap_or(0.0),
                    prompt_tok_s: usage.prompt_tok_s.unwrap_or(0.0),
                    duration_ms: usage.duration_ms,
                    aborted: matches!(
                        finish_reason,
                        FinishReason::Cancelled
                            | FinishReason::RepetitionAborted
                            | FinishReason::PreflightAborted
                            | FinishReason::Error
                    ),
                });
            }
            EventPayload::CompactionSummary { .. } | EventPayload::CompactionPrune { .. } => {
                series.compaction_seqs.push(ev.seq);
            }
            _ => {}
        }
    }
    series
}

/// Sequences spanned by the chart (events and compaction markers together).
fn seq_bounds(series: &UsageSeries) -> (i64, i64) {
    let min = series
        .points
        .iter()
        .map(|p| p.seq)
        .chain(series.compaction_seqs.iter().copied())
        .min()
        .unwrap_or(0);
    let max = series
        .points
        .iter()
        .map(|p| p.seq)
        .chain(series.compaction_seqs.iter().copied())
        .max()
        .unwrap_or(0);
    (min, max.max(min + 1))
}

/// Renders the "context over time" card: one line per token budget (prompt / cached /
/// completion), a marker at every compaction, and per-step details on hover.
pub fn show_usage_chart(ui: &mut egui::Ui, series: &UsageSeries) {
    ui.label(RichText::new("Contexte au fil des tours").strong());
    ui.add_space(4.0);

    if series.points.is_empty() {
        ui.label(
            RichText::new(
                "Aucune étape encore — le graphique apparaît après le premier tour du modèle.",
            )
            .size(11.5)
            .color(Palette::TEXT_MUTED),
        );
        return;
    }

    // Legend.
    ui.horizontal(|ui| {
        legend_item(ui, Palette::ACCENT, "Prompt");
        legend_item(ui, Palette::SUCCESS, "Caché (KV)");
        legend_item(ui, Palette::THINKING, "Généré");
        legend_item(ui, Palette::WARNING, "Compaction");
    });
    ui.add_space(4.0);

    let width = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 150.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, Palette::CANVAS);

    const PAD: f32 = 8.0;
    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + PAD, rect.top() + PAD),
        Pos2::new(rect.right() - PAD, rect.bottom() - PAD),
    );

    let (min_seq, max_seq) = seq_bounds(series);
    let max_tokens = series
        .points
        .iter()
        .map(|p| p.prompt_tokens.max(p.completion_tokens))
        .max()
        .unwrap_or(1)
        .max(1);
    let x =
        |seq: i64| plot.left() + (seq - min_seq) as f32 / (max_seq - min_seq) as f32 * plot.width();
    let y = |tokens: u32| plot.bottom() - (tokens as f32 / max_tokens as f32) * plot.height();

    // Horizontal grid at 25/50/75% with token labels.
    for frac in [0.25, 0.5, 0.75] {
        let gy = plot.bottom() - plot.height() * frac;
        painter.line_segment(
            [Pos2::new(plot.left(), gy), Pos2::new(plot.right(), gy)],
            Stroke::new(1.0, Palette::BORDER),
        );
        painter.text(
            Pos2::new(plot.left() + 2.0, gy - 12.0),
            egui::Align2::LEFT_TOP,
            format!(
                "{} t",
                ((max_tokens as f32 * frac) / 100.0).round() as i64 * 100
            ),
            egui::FontId::monospace(9.0),
            Palette::TEXT_DIM,
        );
    }

    // Compaction markers behind the data lines.
    for seq in &series.compaction_seqs {
        let mx = x(*seq);
        painter.line_segment(
            [Pos2::new(mx, plot.top()), Pos2::new(mx, plot.bottom())],
            Stroke::new(1.4, Palette::WARNING.gamma_multiply(0.8)),
        );
    }

    let line = |tokens: fn(&UsagePoint) -> u32| -> Vec<Pos2> {
        series
            .points
            .iter()
            .map(|p| Pos2::new(x(p.seq), y(tokens(p))))
            .collect()
    };
    let draw_line = |values: Vec<Pos2>, color: Color32| {
        if values.len() > 1 {
            painter.add(egui::Shape::line(values.clone(), Stroke::new(1.6, color)));
        }
        for v in &values {
            painter.circle_filled(*v, 2.2, color);
        }
    };
    draw_line(line(|p| p.prompt_tokens), Palette::ACCENT);
    draw_line(line(|p| p.cached_tokens), Palette::SUCCESS);
    draw_line(line(|p| p.completion_tokens), Palette::THINKING);

    // Hover: nearest step, full details.
    if let Some(pos) = resp.hover_pos()
        && plot.contains(pos)
        && let Some(nearest) = series
            .points
            .iter()
            .min_by_key(|p| (x(p.seq) - pos.x).abs() as i64)
    {
        let px = x(nearest.seq);
        painter.circle_filled(
            Pos2::new(px, y(nearest.prompt_tokens)),
            4.0,
            Palette::ACCENT,
        );
        let kv_pct = if nearest.prompt_tokens > 0 {
            nearest.cached_tokens as f32 / nearest.prompt_tokens as f32 * 100.0
        } else {
            0.0
        };
        resp.on_hover_text(format!(
            "Étape (seq {}) — {:.1} s\nPrompt: {} tok ({:.1} t/s)\nKV caché: {} tok ({kv_pct:.0}%)\nGénéré: {} tok ({:.1} t/s){}",
            nearest.seq,
            nearest.duration_ms as f32 / 1000.0,
            nearest.prompt_tokens,
            nearest.prompt_tok_s,
            nearest.cached_tokens,
            nearest.completion_tokens,
            nearest.gen_tok_s,
            if nearest.aborted { "\n⚠ étape interrompue par un garde-fou" } else { "" }
        ));
    }

    ui.add_space(2.0);
    ui.label(
        RichText::new(format!(
            "{} étapes · pic prompt {} tok · marqueurs verticaux = compactions (survoler pour le détail)",
            series.points.len(),
            max_tokens
        ))
        .size(10.5)
        .color(Palette::TEXT_MUTED),
    );
}

fn legend_item(ui: &mut egui::Ui, color: Color32, label: &str) {
    let (dot, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
    ui.painter().circle_filled(dot.center(), 3.5, color);
    ui.label(RichText::new(label).size(10.5).color(Palette::TEXT_MUTED));
}
