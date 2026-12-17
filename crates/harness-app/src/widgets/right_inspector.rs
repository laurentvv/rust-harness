use crate::state::{RightTab, UiState};
use crate::theme::{Palette, card_frame, pill_badge};
use egui::{Color32, Frame, Margin, Pos2, Rect, RichText, ScrollArea, Stroke, Vec2};
use egui_phosphor::regular;
use harness_protocol::{TodoStatus, UiCommand};
use similar::{ChangeTag, TextDiff};

pub fn show_right_inspector(ui: &mut egui::Ui, state: &mut UiState) {
    if !state.show_right_panel {
        return;
    }

    let frame = Frame::new()
        .fill(Palette::SURFACE)
        .stroke(Stroke::new(1.0, Palette::BORDER))
        .inner_margin(Margin::same(10));

    // Leave the chat column usable in a narrow window.
    let max_width = (ui.ctx().content_rect().width() * 0.34).clamp(270.0, 680.0);

    egui::Panel::right("right_inspector")
        .resizable(true)
        .default_size(390.0)
        .min_size(270.0)
        .max_size(max_width)
        .frame(frame)
        .show_separator_line(false)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(
                    &mut state.right_tab,
                    RightTab::Diffs,
                    format!("{} Diffs ({})", regular::CODE, state.diffs.len()),
                );
                ui.selectable_value(
                    &mut state.right_tab,
                    RightTab::Context,
                    format!("{} Contexte", regular::DATABASE),
                );
                ui.selectable_value(
                    &mut state.right_tab,
                    RightTab::JobsLogs,
                    format!("{} Logs", regular::TERMINAL),
                );
                ui.selectable_value(
                    &mut state.right_tab,
                    RightTab::TasksMemory,
                    format!("{} Tâches", regular::LIST_CHECKS),
                );
            });
            ui.separator();

            match state.right_tab {
                RightTab::Diffs => show_diffs_tab(ui, state),
                RightTab::Context => show_context_tab(ui, state),
                RightTab::JobsLogs => show_jobs_logs_tab(ui, state),
                RightTab::TasksMemory => show_tasks_memory_tab(ui, state),
            }
        });
}

fn show_diffs_tab(ui: &mut egui::Ui, state: &mut UiState) {
    if state.diffs.is_empty() {
        ui.add_space(16.0);
        ui.label(
            RichText::new("Aucun fichier modifié dans cette session.")
                .size(12.5)
                .color(Palette::TEXT_MUTED),
        );
        return;
    }

    ui.horizontal(|ui| {
        ui.checkbox(&mut state.side_by_side_diff, "Côte-à-côte");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let revert_path = state
                .diffs
                .get(state.selected_diff_idx)
                .map(|d| (d.path.clone(), d.before_content.is_none()));
            if let Some((path, created)) = revert_path
                && ui
                    .small_button(format!("{} Revert fichier", regular::ARROW_U_UP_LEFT))
                    .clicked()
            {
                state.confirm_revert_file(path, created);
            }
        });
    });

    // File selector list
    for (idx, d) in state.diffs.iter().enumerate() {
        let rel = d
            .path
            .strip_prefix(&state.workspace)
            .unwrap_or(&d.path)
            .to_string_lossy();
        let selected = idx == state.selected_diff_idx;
        if ui
            .selectable_label(
                selected,
                format!("{rel}  (+{} / -{})", d.added_lines, d.removed_lines),
            )
            .clicked()
        {
            state.selected_diff_idx = idx;
        }
    }
    ui.separator();

    let Some(diff_item) = state.diffs.get(state.selected_diff_idx).cloned() else {
        return;
    };
    let ext = diff_item
        .path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("txt");

    // Populate cached side-by-side diff rows only when selection or diff_version changes.
    if state.side_by_side_diff
        && let (Some(before), Some(after)) = (&diff_item.before_content, &diff_item.after_content)
    {
        let cache_hit = state.cached_sbs_diff.as_ref().is_some_and(|(idx, ver, _)| {
            *idx == state.selected_diff_idx && *ver == state.diff_version
        });
        if !cache_hit {
            let diff = TextDiff::from_lines(before, after);
            let rows: Vec<(ChangeTag, String)> = diff
                .iter_all_changes()
                .map(|c| (c.tag(), c.value().trim_end_matches(['\r', '\n']).to_owned()))
                .collect();
            state.cached_sbs_diff = Some((state.selected_diff_idx, state.diff_version, rows));
        }
    }

    ScrollArea::both()
        .id_salt("right_diff_scroll")
        .auto_shrink(false)
        .show(ui, |ui| {
            if state.side_by_side_diff
                && let Some((_, _, rows)) = &state.cached_sbs_diff
            {
                render_side_by_side_diff(ui, &state.highlighter, rows, ext);
            } else {
                for line in diff_item.unified_diff.lines() {
                    let bg = if line.starts_with('+') && !line.starts_with("+++") {
                        Some(Palette::SUCCESS_BG)
                    } else if line.starts_with('-') && !line.starts_with("---") {
                        Some(Palette::DANGER_BG)
                    } else {
                        None
                    };
                    let job = state.highlighter.highlight_line_job(line, ext, bg);
                    ui.add(egui::Label::new(job).extend());
                }
            }
        });
}

fn render_side_by_side_diff(
    ui: &mut egui::Ui,
    highlighter: &crate::theme::SyntaxHighlighter,
    rows: &[(ChangeTag, String)],
    ext: &str,
) {
    let half_w = ((ui.available_width() - 12.0) / 2.0).max(120.0);

    for (tag, line) in rows {
        match tag {
            ChangeTag::Equal => {
                ui.horizontal(|ui| {
                    ui.allocate_ui_with_layout(
                        Vec2::new(half_w, 16.0),
                        egui::Layout::left_to_right(egui::Align::Min),
                        |ui| {
                            ui.set_max_width(half_w);
                            ui.add(
                                egui::Label::new(highlighter.highlight_line_job(line, ext, None))
                                    .truncate(),
                            );
                        },
                    );
                    ui.allocate_ui_with_layout(
                        Vec2::new(half_w, 16.0),
                        egui::Layout::left_to_right(egui::Align::Min),
                        |ui| {
                            ui.set_max_width(half_w);
                            ui.add(
                                egui::Label::new(highlighter.highlight_line_job(line, ext, None))
                                    .truncate(),
                            );
                        },
                    );
                });
            }
            ChangeTag::Delete => {
                ui.horizontal(|ui| {
                    ui.allocate_ui_with_layout(
                        Vec2::new(half_w, 16.0),
                        egui::Layout::left_to_right(egui::Align::Min),
                        |ui| {
                            ui.set_max_width(half_w);
                            ui.add(
                                egui::Label::new(highlighter.highlight_line_job(
                                    line,
                                    ext,
                                    Some(Palette::DANGER_BG),
                                ))
                                .truncate(),
                            );
                        },
                    );
                    ui.add_space(half_w);
                });
            }
            ChangeTag::Insert => {
                ui.horizontal(|ui| {
                    ui.add_space(half_w + 8.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(half_w, 16.0),
                        egui::Layout::left_to_right(egui::Align::Min),
                        |ui| {
                            ui.set_max_width(half_w);
                            ui.add(
                                egui::Label::new(highlighter.highlight_line_job(
                                    line,
                                    ext,
                                    Some(Palette::SUCCESS_BG),
                                ))
                                .truncate(),
                            );
                        },
                    );
                });
            }
        }
    }
}

fn show_context_tab(ui: &mut egui::Ui, state: &mut UiState) {
    let bd = &state.metrics.breakdown;
    let total_bd = bd.total().max(1);
    let projected = state.metrics.context_used_tokens.max(total_bd);
    let max_ctx = state.metrics.context_max_tokens.max(1);

    card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Répartition des tokens").strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if state.metrics.using_exact_prompt_tokens {
                    let _ =
                        pill_badge(ui, "exact llama.cpp", Palette::SUCCESS, Palette::SUCCESS_BG);
                } else {
                    let _ = pill_badge(ui, "estimé", Palette::TEXT_MUTED, Palette::SURFACE);
                }
                if state.metrics.microcompacted {
                    let _ = pill_badge(ui, "microcompact", Palette::WARNING, Palette::WARNING_BG);
                }
            });
        });
        ui.add_space(6.0);

        // Stacked horizontal bar with vertical auto-compact threshold markers
        let bar_w = ui.available_width();
        let (rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 16.0), egui::Sense::hover());
        let p = ui.painter();
        p.rect_filled(rect, 4.0, Palette::CANVAS);

        let segments = [
            ("System", bd.system_tokens, Palette::ACCENT),
            ("AGENTS.md", bd.agents_tokens, Palette::THINKING),
            ("Skills", bd.skills_tokens, Color32::from_rgb(56, 189, 248)),
            ("Conversation", bd.conversation_tokens, Palette::SUCCESS),
            ("Outils", bd.tool_results_tokens, Palette::WARNING),
        ];

        let mut cursor_x = rect.left();
        for (_, toks, col) in segments {
            let w = (toks as f32 / max_ctx as f32) * bar_w;
            if w > 0.5 {
                let seg_rect = Rect::from_min_max(
                    Pos2::new(cursor_x, rect.top() + 1.0),
                    Pos2::new((cursor_x + w).min(rect.right()), rect.bottom() - 1.0),
                );
                p.rect_filled(seg_rect, 2.0, col);
                cursor_x += w;
            }
        }

        if state.config.context.auto_compact_enabled {
            let micro_x = rect.left()
                + (f32::from(state.config.context.microcompact_threshold_pct) / 100.0) * bar_w;
            let full_x = rect.left()
                + (f32::from(state.config.context.auto_compact_threshold_pct) / 100.0) * bar_w;
            p.line_segment(
                [
                    Pos2::new(micro_x, rect.top()),
                    Pos2::new(micro_x, rect.bottom()),
                ],
                Stroke::new(1.5, Palette::WARNING),
            );
            p.line_segment(
                [
                    Pos2::new(full_x, rect.top()),
                    Pos2::new(full_x, rect.bottom()),
                ],
                Stroke::new(1.8, Palette::DANGER),
            );
        }

        ui.add_space(8.0);
        for (label, toks, col) in segments {
            let pct = (toks as f32 / total_bd as f32) * 100.0;
            ui.horizontal(|ui| {
                let (dot, _) = ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                ui.painter().circle_filled(dot.center(), 4.0, col);
                ui.label(format!("{label}: {toks} tok ({pct:.0}%)"));
            });
        }

        ui.add_space(6.0);
        let pct_used = (projected as f32 / max_ctx as f32) * 100.0;
        ui.label(
            RichText::new(format!(
                "Contexte actif : {projected} / {max_ctx} tokens ({pct_used:.1}%)"
            ))
            .size(12.0)
            .color(Palette::TEXT_MUTED),
        );
    });

    ui.add_space(8.0);
    card_frame().show(ui, |ui| {
        ui.label(RichText::new("Auto-Compact & KV-Cache").strong());
        ui.add_space(6.0);

        let mut changed = false;
        let mut enabled = state.config.context.auto_compact_enabled;
        if ui
            .checkbox(&mut enabled, "Activer l'auto-compact (2 niveaux)")
            .changed()
        {
            state.config.context.auto_compact_enabled = enabled;
            state.send_cmd(UiCommand::SetAutoCompactEnabled(enabled));
        }

        if state.config.context.auto_compact_enabled {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Microcompact :").size(11.5).color(Palette::WARNING));
                let mut m_pct = state.config.context.microcompact_threshold_pct;
                let resp = ui.add(egui::Slider::new(&mut m_pct, 40..=90).suffix("%"));
                if resp.changed() {
                    state.config.context.microcompact_threshold_pct = m_pct;
                    if state.config.context.auto_compact_threshold_pct <= m_pct {
                        state.config.context.auto_compact_threshold_pct = (m_pct + 5).min(96);
                    }
                }
                if resp.drag_stopped() || resp.lost_focus() {
                    changed = true;
                }
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Auto-Compact :").size(11.5).color(Palette::DANGER));
                let mut a_pct = state.config.context.auto_compact_threshold_pct;
                let resp = ui.add(egui::Slider::new(&mut a_pct, 50..=96).suffix("%"));
                if resp.changed() {
                    state.config.context.auto_compact_threshold_pct = a_pct;
                    if state.config.context.microcompact_threshold_pct >= a_pct {
                        state.config.context.microcompact_threshold_pct = a_pct.saturating_sub(5);
                    }
                }
                if resp.drag_stopped() || resp.lost_focus() {
                    changed = true;
                }
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Garder récent :").size(11.5).color(Palette::TEXT_MUTED));
                let mut keep_tok = state.config.context.keep_recent_tokens as u32;
                let resp = ui.add(egui::Slider::new(&mut keep_tok, 1_000..=16_000).suffix(" tok"));
                if resp.changed() {
                    state.config.context.keep_recent_tokens = keep_tok as usize;
                }
                if resp.drag_stopped() || resp.lost_focus() {
                    changed = true;
                }
            });
        }
        if changed {
            state.send_cmd(UiCommand::UpdateConfig(Box::new(state.config.clone())));
        }

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.button("Microcompact").clicked() {
                state.send_cmd(UiCommand::MicrocompactNow);
            }
            if ui.button("Compacter maintenant").clicked() {
                state.send_cmd(UiCommand::CompactNow);
            }
        });
        ui.add_space(4.0);
        ui.label(
            RichText::new(format!(
                "Compactions: {} (dernier gain: {} tok)\nPrefill: {:.1} t/s · Gen: {:.1} t/s · KV Hit: {:.0}%",
                state.metrics.compaction_count,
                state.metrics.last_compaction_saved_tokens,
                state.metrics.prompt_tok_s,
                state.metrics.gen_tok_s,
                state.metrics.kv_cache_hit_ratio * 100.0
            ))
            .size(11.5)
            .color(Palette::TEXT_MUTED),
        );
    });

    // Per-turn telemetry: token budgets and compaction markers over the session's lifetime.
    ui.add_space(8.0);
    card_frame().show(ui, |ui| {
        let series = state.usage_series_cached();
        super::usage_chart::show_usage_chart(ui, series);
    });
}

fn show_jobs_logs_tab(ui: &mut egui::Ui, state: &mut UiState) {
    ui.label(RichText::new("Jobs Background").strong());
    if state.bg_jobs.is_empty() {
        ui.label(
            RichText::new("Aucun job en arrière-plan.")
                .size(11.5)
                .color(Palette::TEXT_MUTED),
        );
    } else {
        for job in state.bg_jobs.clone() {
            card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    let (fg, bg, lbl) = if job.running {
                        (Palette::ACCENT, Palette::ACCENT_SOFT, "ACTIF")
                    } else {
                        (Palette::TEXT_MUTED, Palette::SURFACE, "FINI")
                    };
                    let _ = pill_badge(ui, lbl, fg, bg);
                    ui.label(RichText::new(&job.command).monospace().size(11.5));
                    if job.running && ui.small_button("Kill").clicked() {
                        state.send_cmd(UiCommand::KillBackgroundJob { job_id: job.id });
                    }
                });
                if !job.tail_output.is_empty() {
                    ui.label(
                        RichText::new(&job.tail_output)
                            .monospace()
                            .size(10.5)
                            .color(Palette::TEXT_MUTED),
                    );
                }
            });
            ui.add_space(4.0);
        }
    }

    ui.separator();
    ui.label(RichText::new("Console llama-server").strong());
    ScrollArea::vertical()
        .id_salt("llama_logs_scroll")
        .stick_to_bottom(true)
        .auto_shrink(false)
        .show(ui, |ui| {
            for line in &state.llama_logs {
                ui.label(
                    RichText::new(line)
                        .monospace()
                        .size(11.0)
                        .color(Palette::TEXT_MUTED),
                );
            }
        });
}

fn show_tasks_memory_tab(ui: &mut egui::Ui, state: &mut UiState) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Tâches de session").strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button(format!("{} /goal", regular::SPARKLE))
                .clicked()
            {
                state.show_goal_modal = true;
            }
        });
    });

    if state.todos.is_empty() {
        ui.label(
            RichText::new("L'agent mettra à jour ses tâches ici via `session_metadata`.")
                .size(11.5)
                .color(Palette::TEXT_MUTED),
        );
    } else {
        for t in &state.todos {
            let (icon, col) = match t.status {
                TodoStatus::Completed => (regular::CHECK, Palette::SUCCESS),
                TodoStatus::InProgress => (regular::PLAY, Palette::ACCENT),
                TodoStatus::Pending => ("○", Palette::TEXT_MUTED),
            };
            ui.label(RichText::new(format!("{icon} {}", t.content)).color(col));
        }
    }

    if !state.criteria.is_empty() {
        ui.add_space(6.0);
        ui.label(RichText::new("Critères d'acceptation").strong());
        for c in &state.criteria {
            let col = if c.met {
                Palette::SUCCESS
            } else {
                Palette::TEXT_MUTED
            };
            ui.label(
                RichText::new(format!(
                    "{} {}",
                    if c.met { "☑" } else { "☐" },
                    c.description
                ))
                .color(col),
            );
        }
    }

    ui.separator();
    ui.horizontal(|ui| {
        ui.label(RichText::new("MEMORY.md du projet").strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .button(format!("{} Sauvegarder", regular::FLOPPY_DISK))
                .clicked()
            {
                state.memory_dirty = false;
                state.send_cmd(UiCommand::SaveMemory {
                    content: state.memory_draft.clone(),
                });
            }
        });
    });

    ScrollArea::vertical()
        .id_salt("memory_editor_scroll")
        .auto_shrink(false)
        .show(ui, |ui| {
            let resp = ui.add(
                egui::TextEdit::multiline(&mut state.memory_draft)
                    .code_editor()
                    .desired_width(ui.available_width())
                    .desired_rows(16),
            );
            if resp.changed() {
                state.memory_dirty = true;
            }
        });
}
