use crate::state::{UiState, reduced_context_message};
use crate::theme::{Palette, pill_badge};
use egui::{Align, Color32, Frame, Layout, Margin, RichText, Stroke, Vec2, pos2};
use egui_phosphor::regular;
use harness_protocol::{ApprovalMode, LlamaServerState, ReasoningEffort, UiCommand};
use std::f32::consts::TAU;

pub fn show_top_bar(ui: &mut egui::Ui, state: &mut UiState) {
    let frame = Frame::new()
        .fill(Palette::SURFACE)
        .stroke(Stroke::new(1.0, Palette::BORDER))
        .inner_margin(Margin::symmetric(12, 7));

    egui::Panel::top("top_telemetry_bar")
        .frame(frame)
        .show_separator_line(false)
        .show(ui, |ui| {
            // Below this width the full labels overlap: keep icons and the essential gauges.
            let compact = ui.available_width() < 1200.0;
            ui.horizontal(|ui| {
                // Brand & Workspace Picker
                ui.label(
                    RichText::new(format!("{} rust-harness", regular::LIGHTNING))
                        .size(14.5)
                        .strong()
                        .color(Palette::ACCENT),
                );
                ui.separator();

                let ws_name = state
                    .workspace
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("workspace");
                let short_ws = if ws_name.chars().count() > 16 {
                    let prefix: String = ws_name.chars().take(15).collect();
                    format!("{prefix}…")
                } else {
                    ws_name.to_owned()
                };
                let ws_btn = ui
                    .button(format!(
                        "{} {} {}",
                        regular::FOLDER,
                        short_ws,
                        regular::CARET_DOWN
                    ))
                    .on_hover_text(format!(
                        "Changer de répertoire (Ctrl+O ou /open)\nActuel : {}",
                        state.workspace.display()
                    ));
                let popup_frame = Frame::new()
                    .fill(Palette::CARD)
                    .stroke(Stroke::new(1.0, Palette::BORDER_ACTIVE))
                    .corner_radius(8)
                    .inner_margin(Margin::same(10));
                egui::Popup::from_toggle_button_response(&ws_btn)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .frame(popup_frame)
                    .show(|ui| {
                        ui.set_min_width(350.0);
                        ui.label(
                            RichText::new(format!("Actuel : {}", state.workspace.display()))
                                .size(11.0)
                                .color(Palette::TEXT_MUTED),
                        );
                        ui.add_space(4.0);
                        if ui
                            .button(format!("{} Ouvrir un dossier… (Ctrl+O)", regular::FOLDER))
                            .clicked()
                        {
                            state.pick_workspace_folder_async();
                            egui::Popup::close_all(ui.ctx());
                        }
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let te = ui.add(
                                egui::TextEdit::singleline(&mut state.workspace_path_input)
                                    .hint_text("Chemin du dossier (ex: D:\\GIT\\projet)")
                                    .desired_width(265.0),
                            );
                            let enter =
                                te.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                            if (ui.button("Ouvrir").clicked() || enter)
                                && !state.workspace_path_input.trim().is_empty()
                            {
                                let p = std::path::PathBuf::from(state.workspace_path_input.trim());
                                state.send_cmd(UiCommand::OpenWorkspace(p));
                                egui::Popup::close_all(ui.ctx());
                            }
                        });
                        if !state.config.recent_workspaces.is_empty() {
                            ui.separator();
                            ui.label(
                                RichText::new("Répertoires récents")
                                    .size(11.0)
                                    .color(Palette::TEXT_MUTED),
                            );
                            for recent in state.config.recent_workspaces.clone() {
                                let label = recent.to_string_lossy().into_owned();
                                if ui
                                    .selectable_label(recent == state.workspace, label)
                                    .clicked()
                                {
                                    state.send_cmd(UiCommand::OpenWorkspace(recent));
                                    egui::Popup::close_all(ui.ctx());
                                }
                            }
                        }
                    });

                ui.separator();

                // llama-server live status & controls
                let port = state.config.llama.port;
                let (dot_color, status_text, mode_note, is_pulsing) =
                    match &state.metrics.server_state {
                        LlamaServerState::Healthy { managed } => (
                            Palette::SUCCESS,
                            format!(":{port}"),
                            if *managed { "géré" } else { "externe" },
                            state.busy,
                        ),
                        LlamaServerState::Starting { .. } => (
                            Palette::WARNING,
                            "Chargement...".to_owned(),
                            "démarrage",
                            true,
                        ),
                        LlamaServerState::Stopped => {
                            (Palette::TEXT_DIM, "Non chargé".to_owned(), "non chargé", false)
                        }
                        LlamaServerState::Error(_) => {
                            (Palette::DANGER, "Erreur".to_owned(), "erreur", false)
                        }
                    };

                draw_status_dot(ui, dot_color, is_pulsing);
                let model_label = state
                    .metrics
                    .props
                    .as_ref()
                    .map(|p| p.model_alias.clone())
                    .unwrap_or_else(|| state.config.llama.display_model_name());
                let short_model = if model_label.chars().count() > 18 {
                    let prefix: String = model_label.chars().take(17).collect();
                    format!("{prefix}…")
                } else {
                    model_label.clone()
                };
                ui.label(
                    RichText::new(if compact {
                        status_text.clone()
                    } else {
                        format!("{short_model} · {status_text}")
                    })
                    .size(12.0)
                    .color(Palette::TEXT_PRIMARY),
                )
                .on_hover_text(match &state.metrics.server_state {
                    LlamaServerState::Error(e) => e.clone(),
                    LlamaServerState::Starting { message } => message.clone(),
                    LlamaServerState::Stopped if state.config.llama.auto_start => format!(
                        "{model_label} n'est pas chargé.\nIl se chargera à votre premier message, ou avec « Charger »."
                    ),
                    LlamaServerState::Stopped => {
                        format!("{model_label} n'est pas chargé.\nCliquez sur « Charger ».")
                    }
                    _ => format!(
                        "{model_label} · {} ({mode_note})",
                        state.config.llama.base_url()
                    ),
                });

                match state.metrics.server_state {
                    LlamaServerState::Stopped | LlamaServerState::Error(_) => {
                        if ui
                            .small_button(format!("{} Charger", regular::PLAY))
                            .clicked()
                        {
                            state.send_cmd(UiCommand::LlamaStart);
                        }
                    }
                    _ => {
                        let backend = if state.config.llama.is_robigusd() {
                            "robigusd"
                        } else {
                            "llama.cpp"
                        };
                        if ui
                            .small_button(regular::ARROW_COUNTER_CLOCKWISE)
                            .on_hover_text(format!("Redémarrer {backend}"))
                            .clicked()
                        {
                            state.send_cmd(UiCommand::LlamaRestart);
                        }
                        if ui
                            .small_button(regular::STOP)
                            .on_hover_text(format!("Arrêter {backend}"))
                            .clicked()
                        {
                            state.send_cmd(UiCommand::LlamaStop);
                        }
                    }
                }

                let cfg_backend = if state.config.llama.is_robigusd() {
                    "robigusd"
                } else {
                    "llama.cpp"
                };
                if ui
                    .small_button(regular::GEAR)
                    .on_hover_text(format!("Configuration {cfg_backend} / Qwen4"))
                    .clicked()
                {
                    state.settings_draft = state.config.clone();
                    state.show_settings_modal = true;
                }

                // Right-aligned telemetry gauges & controls
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    // Panel toggles & Command Palette
                    if ui
                        .selectable_label(state.show_right_panel, regular::SIDEBAR)
                        .on_hover_text("Afficher/masquer l'inspecteur droit")
                        .clicked()
                    {
                        state.show_right_panel = !state.show_right_panel;
                    }
                    if ui
                        .selectable_label(state.show_left_panel, regular::FOLDER)
                        .on_hover_text("Afficher/masquer l'explorateur gauche")
                        .clicked()
                    {
                        state.show_left_panel = !state.show_left_panel;
                    }
                    if ui
                        .small_button(if compact {
                            regular::COMMAND.to_owned()
                        } else {
                            format!("{} Ctrl+K", regular::COMMAND)
                        })
                        .on_hover_text("Palette de commandes")
                        .clicked()
                    {
                        state.show_command_palette = true;
                        state.palette_query.clear();
                        state.palette_just_opened = true;
                    }

                    ui.separator();

                    // Active Pause / Stop buttons when busy
                    if state.busy {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(if compact {
                                        regular::STOP.to_owned()
                                    } else {
                                        format!("{} Stop", regular::STOP)
                                    })
                                    .color(Palette::DANGER),
                                )
                                .fill(Palette::DANGER_BG),
                            )
                            .on_hover_text("Interrompre (Esc)")
                            .clicked()
                        {
                            state.send_cmd(UiCommand::StopTurn);
                        }
                        let pause_lbl = if compact {
                            if state.paused {
                                regular::PLAY.to_owned()
                            } else {
                                regular::PAUSE.to_owned()
                            }
                        } else if state.paused {
                            format!("{} Reprendre", regular::PLAY)
                        } else {
                            format!("{} Pause", regular::PAUSE)
                        };
                        if ui
                            .button(pause_lbl)
                            .on_hover_text("Pause propre entre étapes (F6)")
                            .clicked()
                        {
                            state.send_cmd(UiCommand::TogglePause);
                        }
                    }

                    // Approval mode combo
                    let mut ap_mode = state.config.approval_mode;
                    egui::ComboBox::from_id_salt("approval_mode_combo")
                        .width(88.0)
                        .selected_text(format!("Mode: {}", ap_mode.label()))
                        .show_ui(ui, |ui| {
                            for m in [
                                ApprovalMode::Safe,
                                ApprovalMode::AutoEdits,
                                ApprovalMode::Plan,
                                ApprovalMode::Yolo,
                            ] {
                                ui.selectable_value(&mut ap_mode, m, m.label());
                            }
                        });
                    if ap_mode != state.config.approval_mode {
                        state.config.approval_mode = ap_mode;
                        state.send_cmd(UiCommand::SetApprovalMode(ap_mode));
                    }

                    // Reasoning effort combo
                    let mut effort = state.config.llama.reasoning_effort;
                    egui::ComboBox::from_id_salt("reasoning_effort_combo")
                        .width(92.0)
                        .selected_text(format!("{} {}", regular::BRAIN, effort.label()))
                        .show_ui(ui, |ui| {
                            for e in [
                                ReasoningEffort::Off,
                                ReasoningEffort::Low,
                                ReasoningEffort::Medium,
                                ReasoningEffort::High,
                            ] {
                                ui.selectable_value(&mut effort, e, e.label());
                            }
                        });
                    if effort != state.config.llama.reasoning_effort {
                        state.config.llama.reasoning_effort = effort;
                        state.send_cmd(UiCommand::SetReasoningEffort(effort));
                    }

                    ui.separator();

                    // Live tok/s + Sparkline + KV Cache Hit % + Circular Context Gauge
                    if !compact {
                        draw_tps_sparkline(
                            ui,
                            &state.metrics.gen_history_tok_s,
                            state.metrics.gen_tok_s,
                        );
                    }

                    let kv_ratio = if state.metrics.kv_cache_hit_ratio.is_finite() {
                        state.metrics.kv_cache_hit_ratio.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let kv_pct = (kv_ratio * 100.0).round() as u32;
                    let (kv_fg, kv_bg) = if kv_pct >= 75 {
                        (Palette::SUCCESS, Palette::SUCCESS_BG)
                    } else if kv_pct >= 35 {
                        (Palette::WARNING, Palette::WARNING_BG)
                    } else {
                        (Palette::TEXT_MUTED, Palette::CARD)
                    };
                    pill_badge(ui, &format!("KV {kv_pct}%"), kv_fg, kv_bg).on_hover_text(format!(
                        "Tokens prompt: {} | Cache réutilisé: {}",
                        state.metrics.prompt_tokens, state.metrics.cached_tokens
                    ));

                    if state.metrics.server_state == LlamaServerState::Stopped {
                        // Nothing is served: a gauge would show the configured context as if
                        // it had been granted.
                        pill_badge(ui, "non chargé", Palette::TEXT_MUTED, Palette::CARD)
                            .on_hover_text(
                                "Modèle non chargé — contexte connu une fois le modèle chargé",
                            );
                    } else if state.metrics.context_max_tokens == 0 {
                        // Model still loading (robigusd reports the served context
                        // only once resident): nothing to gauge yet — a 0-max
                        // gauge would clamp to a full red ring.
                        pill_badge(ui, "chargement…", Palette::TEXT_MUTED, Palette::CARD)
                            .on_hover_text(
                                "Modèle en cours de chargement — contexte servi pas encore connu",
                            );
                    } else {
                        draw_context_gauge(
                            ui,
                            state.metrics.context_used_tokens,
                            state.metrics.context_max_tokens,
                            state.config.context.auto_compact_enabled,
                            state.config.context.auto_compact_threshold_pct,
                            state.metrics.using_exact_prompt_tokens,
                            state
                                .metrics
                                .reduced_context(state.config.llama.ctx_size)
                                .map(|served| {
                                    reduced_context_message(state.config.llama.ctx_size, served)
                                }),
                        );
                    }
                });
            });
        });
}

fn draw_status_dot(ui: &mut egui::Ui, color: Color32, pulsing: bool) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(12.0), egui::Sense::hover());
    let center = rect.center();
    let painter = ui.painter();
    if pulsing && !crate::state::software_render(ui.ctx()) {
        let t = ui.input(|i| i.time) as f32;
        let alpha = ((t * 4.0).sin() * 0.5 + 0.5) * 0.45 + 0.15;
        painter.circle_filled(center, 6.0, color.gamma_multiply(alpha));
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(80));
    }
    painter.circle_filled(center, 3.8, color);
}

fn draw_context_gauge(
    ui: &mut egui::Ui,
    used: usize,
    max: usize,
    auto_compact_enabled: bool,
    auto_compact_pct: u8,
    using_exact: bool,
    reduced: Option<String>,
) {
    let ratio = (used as f32 / max as f32).clamp(0.0, 1.0);
    let color = if ratio >= f32::from(auto_compact_pct) / 100.0 {
        Palette::DANGER
    } else if ratio >= 0.70 {
        Palette::WARNING
    } else {
        Palette::ACCENT
    };

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let (rect, resp) = ui.allocate_exact_size(Vec2::splat(18.0), egui::Sense::hover());
        let p = ui.painter();
        let c = rect.center();
        let r = 7.0;
        p.circle_stroke(c, r, Stroke::new(2.2, Palette::BORDER));
        if ratio > 0.01 {
            let steps = ((ratio * 24.0).ceil() as usize).max(2);
            let start_angle = -TAU / 4.0;
            let pts: Vec<egui::Pos2> = (0..=steps)
                .map(|i| {
                    let frac = i as f32 / steps as f32;
                    let ang = start_angle + frac * ratio * TAU;
                    pos2(c.x + ang.cos() * r, c.y + ang.sin() * r)
                })
                .collect();
            p.line(pts, Stroke::new(2.3, color));
        }
        let ac_tag = if auto_compact_enabled { " AC" } else { "" };
        let label = format!("{:.1}k/{}k{ac_tag}", used as f32 / 1000.0, max / 1000);
        let mut tip = format!(
            "Contexte ({}): {used} / {max} tokens\nAuto-compact: {}",
            if using_exact {
                "exact backend"
            } else {
                "estimé"
            },
            if auto_compact_enabled {
                format!("actif à {auto_compact_pct}%")
            } else {
                "désactivé".to_owned()
            }
        );
        // The toast fades after a few seconds: keep the reduced context visible here.
        let (label, label_color) = if let Some(message) = reduced {
            tip = format!("{message}\n\n{tip}");
            (format!("{} {label}", regular::WARNING), Palette::WARNING)
        } else {
            (label, Palette::TEXT_MUTED)
        };
        ui.label(RichText::new(label).size(11.5).color(label_color))
            .on_hover_text(&tip);
        resp.on_hover_text(tip);
    });
}

fn draw_tps_sparkline(ui: &mut egui::Ui, history: &[f32], current_tps: f32) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(44.0, 16.0), egui::Sense::hover());
        let p = ui.painter();
        p.rect_filled(rect, 3.0, Palette::CANVAS);
        if history.len() >= 2 {
            let max_v = history
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .fold(10.0f32, f32::max);
            let pts: Vec<egui::Pos2> = history
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let safe_v = if v.is_finite() {
                        v.clamp(0.0, max_v)
                    } else {
                        0.0
                    };
                    let x = rect.left()
                        + 2.0
                        + (i as f32 / (history.len() - 1) as f32) * (rect.width() - 4.0);
                    let y = rect.bottom() - 2.0 - (safe_v / max_v) * (rect.height() - 4.0);
                    pos2(x, y)
                })
                .collect();
            p.line(pts, Stroke::new(1.4, Palette::ACCENT));
        }
        let txt = if current_tps > 0.0 {
            format!("{current_tps:.1} t/s")
        } else {
            "— t/s".to_owned()
        };
        ui.label(RichText::new(txt).size(11.5).color(Palette::TEXT_PRIMARY));
    });
}
