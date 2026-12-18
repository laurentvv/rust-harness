use crate::state::{CollapsedPaste, UiState};
use crate::theme::{Palette, card_frame, pill_badge};
use egui::{Align, CornerRadius, Frame, Key, Layout, Margin, RichText, ScrollArea, Stroke};
use egui_commonmark::CommonMarkViewer;
use egui_phosphor::regular;
use harness_core::prompt::estimate_tokens;
use harness_protocol::{ApprovalDecision, EventPayload, ToolResultRecord, UiCommand};

const SLASH_COMMANDS: &[(&str, &str)] = &[
    ("/open", "Ouvrir un répertoire de projet (/open <chemin>)"),
    (
        "/compact",
        "Compacter la fenêtre avec préservation du KV-cache",
    ),
    (
        "/microcompact",
        "Masquer les anciens résultats d'outils dans le prompt",
    ),
    (
        "/rewind",
        "Revenir au dernier checkpoint (fichiers + conversation)",
    ),
    (
        "/branch",
        "Forker la session courante sur une nouvelle branche",
    ),
    ("/goal", "Démarrer une boucle autonome /goal <objectif>"),
    (
        "/review",
        "Revue de code auto dans une nouvelle session isolée (mémoire vierge)",
    ),
    ("/clear", "Ouvrir une nouvelle session vierge"),
    (
        "/context",
        "Afficher la répartition des tokens dans l'inspecteur",
    ),
    ("/memory", "Ouvrir l'éditeur MEMORY.md du projet"),
    ("/llama", "Configurer llama-server / profil VRAM"),
];

/// `ui.spinner()` asks for a new frame on every frame. With the CPU software renderer each frame
/// costs seconds of CPU, so a static hourglass stands in for it there.
fn busy_indicator(ui: &mut egui::Ui) {
    if crate::state::software_render(ui.ctx()) {
        ui.label(RichText::new(regular::HOURGLASS_MEDIUM).color(Palette::TEXT_MUTED));
    } else {
        ui.spinner();
    }
}

pub fn show_chat_view(ui: &mut egui::Ui, state: &mut UiState) {
    let central_frame = Frame::new()
        .fill(Palette::CANVAS)
        .inner_margin(Margin::symmetric(14, 10));

    egui::CentralPanel::default()
        .frame(central_frame)
        .show(ui, |ui| {
            // Dock Composer at the bottom first so the timeline fills remaining height cleanly.
            egui::Panel::bottom("composer_panel")
                .frame(Frame::new().fill(Palette::CANVAS).inner_margin(Margin {
                    left: 0,
                    right: 0,
                    top: 8,
                    bottom: 2,
                }))
                .show_separator_line(false)
                .show(ui, |ui| {
                    show_composer(ui, state);
                });

            egui::CentralPanel::default()
                .frame(Frame::new().fill(Palette::CANVAS))
                .show(ui, |ui| {
                    show_timeline(ui, state);
                });
        });
}

fn show_timeline(ui: &mut egui::Ui, state: &mut UiState) {
    // O(1) Arc handle to incrementally maintained tool results cache.
    let tool_results = std::sync::Arc::clone(&state.tool_results_by_id);

    let events_snapshot = state.events.clone();
    let approvals_snapshot = state.pending_approvals.clone();
    let mut copy_text: Option<String> = None;
    let mut starter_prompt: Option<String> = None;

    let scroll_output = ScrollArea::vertical()
        .id_salt("chat_timeline_scroll")
        .auto_shrink([false, false])
        .stick_to_bottom(state.stick_to_bottom)
        .show(ui, |ui| {
            if events_snapshot.is_empty() && !state.busy {
                state.scroll_to_bottom_requested = false;
                let (chosen, open_dir) = show_welcome_hero(ui, state);
                starter_prompt = chosen;
                if open_dir {
                    state.pick_workspace_folder_async();
                }
                return;
            }

            ui.add_space(4.0);

            // The last real user message carries the edit/delete/retry controls.
            let last_user_seq = events_snapshot
                .iter()
                .rev()
                .find(|e| {
                    matches!(
                        &e.payload,
                        EventPayload::UserMessage { hidden: false, text }
                            if text != "[Request interrupted by user]"
                    )
                })
                .map(|e| e.seq);

            for ev in &events_snapshot {
                ui.push_id(ev.seq, |ui| {
                match &ev.payload {
                    EventPayload::UserMessage { text, hidden } => {
                        if *hidden {
                            return;
                        }
                        if text == "[Request interrupted by user]" {
                            ui.label(
                                RichText::new(format!("{} Réponse interrompue", regular::STOP))
                                    .size(11.5)
                                    .color(Palette::TEXT_MUTED),
                            );
                        } else {
                            let can_edit = last_user_seq == Some(ev.seq);
                            show_user_card(ui, state, ev.seq, text, can_edit);
                        }
                        ui.add_space(10.0);
                    }
                    EventPayload::AssistantMessage {
                        reasoning,
                        content,
                        tool_calls,
                        usage,
                        ..
                    } => {
                        if !reasoning.trim().is_empty() {
                            let expanded = state.expanded_thinking.contains(&ev.seq);
                            let toks = estimate_tokens(reasoning);
                            if show_thinking_card(
                                ui,
                                format!("Réflexion ({toks} tok)"),
                                reasoning,
                                expanded,
                                false,
                            ) {
                                if expanded {
                                    state.expanded_thinking.remove(&ev.seq);
                                } else {
                                    state.expanded_thinking.insert(ev.seq);
                                }
                            }
                            ui.add_space(6.0);
                        }

                        if !content.trim().is_empty() {
                            if let Some(copied) = show_assistant_markdown_card(
                                ui,
                                &mut state.markdown_cache,
                                content,
                                Some(usage),
                            ) {
                                copy_text = Some(copied);
                            }
                            ui.add_space(6.0);
                        }

                        for tc in tool_calls {
                            let res = tool_results.get(&tc.id);
                            let expanded = state.expanded_tools.contains(&tc.id);
                            if show_tool_card(ui, tc, res, expanded) {
                                if expanded {
                                    state.expanded_tools.remove(&tc.id);
                                } else {
                                    state.expanded_tools.insert(tc.id.clone());
                                }
                            }
                            if let Some(shot_path) =
                                res.and_then(|r| r.screenshot_path.as_ref())
                            {
                                ui.add_space(4.0);
                                show_inline_screenshot(ui, state, shot_path);
                            }
                            ui.add_space(4.0);
                        }
                        ui.add_space(6.0);
                    }
                    EventPayload::ToolResult(_) => {
                        // Rendered inside the owning AssistantMessage tool card.
                    }
                    EventPayload::CompactionSummary {
                        summary,
                        read_files,
                        modified_files,
                    } => {
                        let expanded = state.expanded_compactions.contains(&ev.seq);
                        Frame::new()
                            .fill(Palette::ACCENT_SOFT)
                            .stroke(Stroke::new(1.0, Palette::ACCENT.gamma_multiply(0.5)))
                            .corner_radius(6)
                            .inner_margin(Margin::symmetric(10, 6))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                let caret = if expanded {
                                    regular::CARET_DOWN
                                } else {
                                    regular::CARET_RIGHT
                                };
                                let preview: String = summary.chars().take(110).collect();
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(format!(
                                                "{caret} {} Fenêtre compactée (KV-cache préservé) — {preview}…",
                                                regular::DATABASE
                                            ))
                                            .size(11.5)
                                            .color(Palette::ACCENT),
                                        )
                                        .frame(false),
                                    )
                                    .clicked()
                                {
                                    if expanded {
                                        state.expanded_compactions.remove(&ev.seq);
                                    } else {
                                        state.expanded_compactions.insert(ev.seq);
                                    }
                                }
                                if expanded {
                                    ui.add_space(4.0);
                                    ui.label(
                                        RichText::new(summary)
                                            .size(12.0)
                                            .color(Palette::TEXT_PRIMARY),
                                    );
                                    if !read_files.is_empty() || !modified_files.is_empty() {
                                        ui.add_space(4.0);
                                        ui.label(
                                            RichText::new(format!(
                                                "Lus: {} | Modifiés: {}",
                                                read_files.join(", "),
                                                modified_files.join(", ")
                                            ))
                                            .size(11.0)
                                            .color(Palette::TEXT_MUTED),
                                        );
                                    }
                                }
                            });
                        ui.add_space(6.0);
                    }
                    EventPayload::GuardTriggered { guard, detail } => {
                        Frame::new()
                            .fill(Palette::WARNING_BG)
                            .stroke(Stroke::new(1.0, Palette::WARNING.gamma_multiply(0.5)))
                            .corner_radius(6)
                            .inner_margin(Margin::symmetric(10, 5))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "{} Garde [{guard}]: {detail}",
                                        regular::WARNING
                                    ))
                                    .size(11.5)
                                    .color(Palette::WARNING),
                                );
                            });
                        ui.add_space(4.0);
                    }
                    EventPayload::GoalStatus {
                        active,
                        objective,
                        round,
                        max_rounds,
                        note,
                    } => {
                        let col = if *active {
                            Palette::ACCENT
                        } else {
                            Palette::SUCCESS
                        };
                        Frame::new()
                            .fill(Palette::CARD)
                            .stroke(Stroke::new(1.0, col.gamma_multiply(0.5)))
                            .corner_radius(6)
                            .inner_margin(Margin::symmetric(10, 5))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "{} /goal [{round}/{max_rounds}] — {objective} ({note})",
                                        regular::SPARKLE
                                    ))
                                    .size(11.5)
                                    .color(col),
                                );
                            });
                        ui.add_space(4.0);
                    }
                    EventPayload::SystemNote { text, is_error } => {
                        let col = if *is_error {
                            Palette::DANGER
                        } else {
                            Palette::TEXT_MUTED
                        };
                        // Raw server payloads can embed entire tool-call arguments; never
                        // flood the chat with a wall of escaped JSON.
                        const MAX_NOTE_CHARS: usize = 700;
                        let shown = if text.chars().count() <= MAX_NOTE_CHARS {
                            text.clone()
                        } else {
                            let head: String = text.chars().take(MAX_NOTE_CHARS).collect();
                            format!(
                                "{head}\n… (note tronquée, {} caractères au total)",
                                text.chars().count()
                            )
                        };
                        ui.label(RichText::new(shown).size(12.0).color(col));
                        ui.add_space(4.0);
                    }
                    _ => {}
                }
                });
            }

            // Live streaming block
            if state.busy {
                if !state.live_reasoning.is_empty() {
                    let elapsed = state
                        .live_started_at
                        .map_or(0.0, |t| t.elapsed().as_secs_f32());
                    let toks = estimate_tokens(&state.live_reasoning);
                    if show_thinking_card(
                        ui,
                        format!("Réflexion en cours ({elapsed:.1}s · ~{toks} tok)"),
                        &state.live_reasoning,
                        state.live_thinking_expanded,
                        true,
                    ) {
                        state.live_thinking_expanded = !state.live_thinking_expanded;
                    }
                    ui.add_space(6.0);
                }

                if !state.live_content.is_empty() {
                    let _ = show_assistant_markdown_card(
                        ui,
                        &mut state.markdown_cache,
                        &state.live_content,
                        None,
                    );
                    ui.add_space(6.0);
                }

                for tb in state.live_tools.values() {
                    Frame::new()
                        .fill(Palette::CARD)
                        .stroke(Stroke::new(1.0, Palette::ACCENT.gamma_multiply(0.4)))
                        .corner_radius(8)
                        .inner_margin(Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                busy_indicator(ui);
                                ui.label(
                                    RichText::new(format!("{} {}", regular::WRENCH, tb.name))
                                        .strong()
                                        .color(Palette::ACCENT),
                                );
                                let preview: String = tb.args.chars().take(80).collect();
                                ui.label(
                                    RichText::new(preview)
                                        .monospace()
                                        .size(11.0)
                                        .color(Palette::TEXT_MUTED),
                                );
                            });
                        });
                    ui.add_space(4.0);
                }

                if state.live_reasoning.is_empty()
                    && state.live_content.is_empty()
                    && state.live_tools.is_empty()
                    && state.pending_approvals.is_empty()
                {
                    ui.horizontal(|ui| {
                        busy_indicator(ui);
                        if let Some((progress, tokens, tps)) = state.prefill_progress {
                            ui.add(
                                egui::ProgressBar::new(progress.clamp(0.0, 1.0))
                                    .desired_width(340.0)
                                    .text(format!(
                                        "Préfill KV-cache : {:.0}% ({tokens} tok · {tps:.1} t/s)",
                                        progress * 100.0
                                    )),
                            );
                        } else {
                            ui.label(
                                RichText::new(if state.paused {
                                    "Pause demandée : arrêt avant l'étape suivante (F6 pour reprendre)"
                                } else {
                                    "Préfill / génération locale en cours..."
                                })
                                    .size(12.0)
                                    .color(Palette::TEXT_MUTED),
                            );
                        }
                    });
                }
            }

            // Inline Approval Cards
            for req in &approvals_snapshot {
                ui.add_space(6.0);
                Frame::new()
                    .fill(Palette::WARNING_BG)
                    .stroke(Stroke::new(1.3, Palette::WARNING))
                    .corner_radius(8)
                    .inner_margin(Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{} Approbation requise : {}",
                                    regular::WARNING,
                                    req.summary
                                ))
                                .strong()
                                .color(Palette::WARNING),
                            );
                        });
                        if !req.detail.is_empty() {
                            ui.add_space(4.0);
                            Frame::new()
                                .fill(Palette::CANVAS)
                                .corner_radius(6)
                                .inner_margin(Margin::same(8))
                                .show(ui, |ui| {
                                    egui::ScrollArea::vertical()
                                        .id_salt(format!("approval_detail_{}", req.id))
                                        .max_height(180.0)
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new(&req.detail)
                                                    .monospace()
                                                    .size(11.5)
                                                    .color(Palette::TEXT_PRIMARY),
                                            );
                                        });
                                });
                        }
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            if ui
                                .button(format!("{} Autoriser 1×", regular::CHECK))
                                .clicked()
                            {
                                state.send_cmd(UiCommand::ResolveApproval {
                                    request_id: req.id.clone(),
                                    decision: ApprovalDecision::AllowOnce,
                                });
                            }
                            if ui.button("Autoriser pour cette session").clicked() {
                                state.send_cmd(UiCommand::ResolveApproval {
                                    request_id: req.id.clone(),
                                    decision: ApprovalDecision::AllowSession,
                                });
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(format!("{} Refuser", regular::X))
                                            .color(Palette::DANGER),
                                    )
                                    .fill(Palette::DANGER_BG),
                                )
                                .clicked()
                            {
                                state.send_cmd(UiCommand::ResolveApproval {
                                    request_id: req.id.clone(),
                                    decision: ApprovalDecision::Reject,
                                });
                            }
                        });
                    });
            }

            ui.add_space(16.0);
            // Re-issued every frame until the bottom is actually reached (see below): a single
            // request targets the bottom of the current layout, which is stale whenever the
            // content or the viewport still changes size on the next frames (session load,
            // composer growth, markdown laid out late, the reply arriving after the request).
            if state.scroll_to_bottom_requested {
                ui.scroll_to_cursor(Some(Align::BOTTOM));
            }
        });

    // Track whether the user scrolled away from the bottom. Runs on every frame: skipping it
    // on programmatic-scroll frames is what let the scroll lock fight the user's wheel during
    // streaming. A pending scroll-to-bottom request is cancelled as soon as the user scrolls,
    // and otherwise kept until the bottom is reached.
    let max_scroll = (scroll_output.content_size.y - scroll_output.inner_rect.height()).max(0.0);
    let offset = scroll_output.state.clamped_offset().y;
    let user_scrolled = ui.rect_contains_pointer(scroll_output.inner_rect)
        && ui.input(|i| {
            i.raw
                .events
                .iter()
                .any(|e| matches!(e, egui::Event::MouseWheel { .. }))
        });
    if user_scrolled {
        state.scroll_to_bottom_requested = false;
    }
    if state.scroll_to_bottom_requested {
        if offset >= max_scroll - 1.0 {
            state.scroll_to_bottom_requested = false;
        }
        state.stick_to_bottom = true;
    } else {
        state.stick_to_bottom = max_scroll <= 20.0 || offset >= max_scroll - 28.0;
    }

    if !state.stick_to_bottom {
        // Laid over the bottom-right corner of the timeline: placed after the scroll area it
        // would land below the composer, out of sight.
        let size = egui::vec2(132.0, 24.0);
        let rect = egui::Rect::from_min_size(
            scroll_output.inner_rect.right_bottom() - size - egui::vec2(18.0, 10.0),
            size,
        );
        if ui
            .put(
                rect,
                egui::Button::new(
                    RichText::new(format!("{} Revenir en bas", regular::ARROW_DOWN)).size(12.0),
                )
                .fill(Palette::CARD),
            )
            .clicked()
        {
            state.stick_to_bottom = true;
            state.scroll_to_bottom_requested = true;
        }
    }

    if let Some(txt) = copy_text {
        state.copy_to_clipboard(&txt);
    }
    if let Some(prompt) = starter_prompt {
        state.send_cmd(UiCommand::SendPrompt { text: prompt });
    }
}

fn show_inline_screenshot(ui: &mut egui::Ui, state: &mut UiState, path: &std::path::Path) {
    let ctx = ui.ctx().clone();
    let Some((tex_id, orig_size)) = state.get_or_load_texture(&ctx, path) else {
        return;
    };
    let max_w = ui.available_width().clamp(160.0, 520.0);
    let max_h = 320.0f32;
    let scale = (max_w / orig_size.x.max(1.0))
        .min(max_h / orig_size.y.max(1.0))
        .min(1.0);
    let disp = egui::vec2(orig_size.x * scale, orig_size.y * scale);
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("screenshot.png");

    Frame::new()
        .fill(Palette::SURFACE)
        .stroke(Stroke::new(1.0, Palette::BORDER_ACTIVE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            let img_resp = ui
                .add(
                    egui::Image::new(egui::load::SizedTexture::new(tex_id, disp))
                        .corner_radius(4.0)
                        .sense(egui::Sense::click()),
                )
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text("Cliquer pour agrandir la capture");
            if img_resp.clicked() {
                state.preview_screenshot = Some(path.to_path_buf());
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!(
                        "{} {file_name} ({}×{})",
                        regular::IMAGE,
                        orig_size.x as u32,
                        orig_size.y as u32
                    ))
                    .size(11.0)
                    .color(Palette::TEXT_MUTED),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button("Agrandir").clicked() {
                        state.preview_screenshot = Some(path.to_path_buf());
                    }
                });
            });
        });
}

fn show_welcome_hero(ui: &mut egui::Ui, state: &UiState) -> (Option<String>, bool) {
    let mut chosen = None;
    let mut open_dir = false;
    ui.add_space(36.0);
    ui.vertical_centered(|ui| {
        ui.label(
            RichText::new(format!("{} rust-harness", regular::LIGHTNING))
                .size(26.0)
                .strong()
                .color(Palette::ACCENT),
        );
        ui.add_space(4.0);
        ui.label(
            RichText::new(format!(
                "Agent de codage IA 100 % local · {} · RX 6950 XT Vulkan",
                state.config.llama.display_model_name()
            ))
            .size(13.5)
            .color(Palette::TEXT_MUTED),
        );
        ui.add_space(6.0);
        ui.label(
            RichText::new(format!("Dossier actif : {}", state.workspace.display()))
                .size(12.0)
                .color(Palette::TEXT_DIM),
        );
        ui.add_space(12.0);
        if ui
            .add(
                egui::Button::new(
                    RichText::new(format!("{} Ouvrir un dossier (Ctrl+O)", regular::FOLDER))
                        .size(12.5)
                        .color(Palette::ACCENT),
                )
                .fill(Palette::ACCENT_SOFT)
                .stroke(Stroke::new(1.0, Palette::ACCENT.gamma_multiply(0.6))),
            )
            .clicked()
        {
            open_dir = true;
        }
        ui.add_space(16.0);

        ui.horizontal_wrapped(|ui| {
            ui.add_space((ui.available_width() - 560.0).max(0.0) / 2.0);
            for (title, prompt) in [
                (
                    "Explorer l'architecture",
                    "Explore ce workspace avec `glob` et `read_file` et résume l'architecture.",
                ),
                (
                    "Vérifier compilation & tests",
                    "Lance `cargo check` via `shell` et analyse d'éventuels avertissements.",
                ),
                (
                    "Revue git locale",
                    "Inspecte `git_status` et `git_diff` puis propose les prochaines améliorations.",
                ),
            ] {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(format!("{} {title}", regular::SPARKLE)).size(12.5),
                        )
                        .fill(Palette::CARD)
                        .stroke(Stroke::new(1.0, Palette::BORDER)),
                    )
                    .clicked()
                {
                    chosen = Some(prompt.to_owned());
                }
            }
        });
    });
    (chosen, open_dir)
}

fn show_user_card(ui: &mut egui::Ui, state: &mut UiState, seq: i64, text: &str, can_edit: bool) {
    let editing = state.editing_msg.as_ref().is_some_and(|(s, _)| *s == seq);
    Frame::new()
        .fill(Palette::ACCENT_SOFT)
        .stroke(Stroke::new(
            1.0,
            if editing {
                Palette::ACCENT
            } else {
                Palette::ACCENT.gamma_multiply(0.55)
            },
        ))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("VOUS")
                        .size(10.5)
                        .strong()
                        .color(Palette::ACCENT),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if can_edit {
                        if ui
                            .small_button(RichText::new(regular::TRASH).size(11.0))
                            .on_hover_text("Supprimer ce message et tout ce qui suit")
                            .clicked()
                        {
                            let _ = state.cmd_tx.send(UiCommand::EditLastPrompt { text: None });
                            state.editing_msg = None;
                        }
                        if ui
                            .small_button(RichText::new(regular::ARROW_CLOCKWISE).size(11.0))
                            .on_hover_text("Relancer tel quel (retry)")
                            .clicked()
                        {
                            let _ = state.cmd_tx.send(UiCommand::EditLastPrompt {
                                text: Some(text.to_owned()),
                            });
                            state.editing_msg = None;
                        }
                        if ui
                            .small_button(RichText::new(regular::PENCIL_SIMPLE).size(11.0))
                            .on_hover_text("Editer et relancer (le tour en cours sera interrompu)")
                            .clicked()
                        {
                            state.editing_msg = Some((seq, text.to_owned()));
                        }
                    }
                });
            });
            ui.add_space(2.0);
            if editing {
                let mut draft = state
                    .editing_msg
                    .as_ref()
                    .map(|(_, t)| t.clone())
                    .unwrap_or_default();
                let response = ui.add(
                    egui::TextEdit::singleline(&mut draft)
                        .desired_rows(2)
                        .desired_width(ui.available_width())
                        .font(egui::TextStyle::Body),
                );
                response.request_focus();
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let enter =
                        response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    if ui
                        .button(RichText::new(format!("{} Relancer", regular::PAPER_PLANE)))
                        .clicked()
                        || enter
                    {
                        let new_text = draft.trim().to_owned();
                        if !new_text.is_empty() {
                            let _ = state.cmd_tx.send(UiCommand::EditLastPrompt {
                                text: Some(new_text),
                            });
                        }
                        state.editing_msg = None;
                    }
                    if ui.button("Supprimer").clicked() {
                        let _ = state.cmd_tx.send(UiCommand::EditLastPrompt { text: None });
                        state.editing_msg = None;
                    }
                    if ui.button("Annuler").clicked() {
                        state.editing_msg = None;
                    }
                });
            } else {
                ui.label(RichText::new(text).size(13.5).color(Palette::TEXT_PRIMARY));
            }
        });
}

fn show_thinking_card(
    ui: &mut egui::Ui,
    header: String,
    body: &str,
    expanded: bool,
    streaming: bool,
) -> bool {
    let mut toggled = false;
    Frame::new()
        .fill(Palette::THINKING_BG)
        .stroke(Stroke::new(1.0, Palette::THINKING.gamma_multiply(0.45)))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                if streaming {
                    busy_indicator(ui);
                }
                let caret = if expanded {
                    regular::CARET_DOWN
                } else {
                    regular::CARET_RIGHT
                };
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(format!("{caret} {} {header}", regular::BRAIN))
                                .size(12.0)
                                .color(Palette::THINKING)
                                .strong(),
                        )
                        .frame(false),
                    )
                    .clicked()
                {
                    toggled = true;
                }
            });
            if expanded {
                ui.add_space(4.0);
                ui.label(RichText::new(body).size(12.0).color(Palette::TEXT_MUTED));
            }
        });
    toggled
}

fn show_assistant_markdown_card(
    ui: &mut egui::Ui,
    cache: &mut egui_commonmark::CommonMarkCache,
    content: &str,
    usage: Option<&harness_protocol::TokenUsage>,
) -> Option<String> {
    let mut copy_out = None;
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("{} ASSISTANT", regular::SPARKLE))
                    .size(10.5)
                    .strong()
                    .color(Palette::SUCCESS),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .small_button(format!("{} Copier", regular::COPY))
                    .clicked()
                {
                    copy_out = Some(content.to_owned());
                }
                if let Some(u) = usage
                    && u.completion_tokens > 0
                {
                    let tps = u
                        .gen_tok_s
                        .map(|g| format!(" · {g:.1} t/s"))
                        .unwrap_or_default();
                    ui.label(
                        RichText::new(format!("{} tok{tps}", u.completion_tokens))
                            .size(10.5)
                            .color(Palette::TEXT_DIM),
                    );
                }
            });
        });
        ui.add_space(4.0);
        CommonMarkViewer::new().show(ui, cache, content);
    });
    copy_out
}

fn show_tool_card(
    ui: &mut egui::Ui,
    tc: &harness_protocol::ToolCallRecord,
    result: Option<&ToolResultRecord>,
    expanded: bool,
) -> bool {
    let mut toggled = false;
    let (status_col, status_bg, badge_txt) = match result {
        Some(r) if r.ok => (
            Palette::SUCCESS,
            Palette::SUCCESS_BG,
            format!("{} {}ms", regular::CHECK, r.duration_ms),
        ),
        Some(r) => (
            Palette::DANGER,
            Palette::DANGER_BG,
            format!("{} err {}ms", regular::X, r.duration_ms),
        ),
        None => (Palette::ACCENT, Palette::ACCENT_SOFT, "en cours".to_owned()),
    };

    let arg_preview = tc
        .arguments
        .get("path")
        .or_else(|| tc.arguments.get("command"))
        .or_else(|| tc.arguments.get("pattern"))
        .and_then(|v| v.as_str())
        .unwrap_or("");

    Frame::new()
        .fill(Palette::CARD)
        .stroke(Stroke::new(1.0, Palette::BORDER))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let caret = if expanded {
                    regular::CARET_DOWN
                } else {
                    regular::CARET_RIGHT
                };
                let icon = match tc.name.as_str() {
                    "shell" => regular::TERMINAL,
                    "read_file" | "edit_file" | "write_file" | "apply_patch" => regular::FILE_CODE,
                    "grep" | "glob" => regular::MAGNIFYING_GLASS,
                    _ => regular::WRENCH,
                };
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(format!("{caret} {icon} {}", tc.name))
                                .size(12.5)
                                .strong()
                                .color(Palette::TEXT_PRIMARY),
                        )
                        .frame(false),
                    )
                    .clicked()
                {
                    toggled = true;
                }
                if !arg_preview.is_empty() {
                    let clipped: String = arg_preview.chars().take(65).collect();
                    ui.label(
                        RichText::new(clipped)
                            .monospace()
                            .size(11.5)
                            .color(Palette::TEXT_MUTED),
                    );
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let _ = pill_badge(ui, &badge_txt, status_col, status_bg);
                });
            });

            if expanded {
                ui.add_space(4.0);
                if let Some(res) = result {
                    if let Some(diff) = &res.diff_preview {
                        render_compact_diff(ui, diff);
                    } else {
                        let clipped: String = res.content.chars().take(3_000).collect();
                        Frame::new()
                            .fill(Palette::CANVAS)
                            .corner_radius(5)
                            .inner_margin(Margin::same(8))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(clipped)
                                        .monospace()
                                        .size(11.5)
                                        .color(Palette::TEXT_PRIMARY),
                                );
                            });
                    }
                    if let Some(sp) = &res.spill_path {
                        ui.label(
                            RichText::new(format!("Sortie complète: {}", sp.display()))
                                .size(11.0)
                                .color(Palette::TEXT_DIM),
                        );
                    }
                }
            }
        });
    toggled
}

pub fn render_compact_diff(ui: &mut egui::Ui, unified_diff: &str) {
    Frame::new()
        .fill(Palette::CANVAS)
        .corner_radius(5)
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            for line in unified_diff.lines().take(60) {
                let (fg, bg) = if line.starts_with('+') && !line.starts_with("+++") {
                    (Palette::SUCCESS, Some(Palette::SUCCESS_BG))
                } else if line.starts_with('-') && !line.starts_with("---") {
                    (Palette::DANGER, Some(Palette::DANGER_BG))
                } else if line.starts_with("@@") {
                    (Palette::ACCENT, None)
                } else {
                    (Palette::TEXT_MUTED, None)
                };
                let mut rt = RichText::new(line).monospace().size(11.5).color(fg);
                if let Some(b) = bg {
                    rt = rt.background_color(b);
                }
                ui.label(rt);
            }
        });
}

fn composer_id() -> egui::Id {
    egui::Id::unique("main_composer_input")
}

/// Cuts this frame's input after the first key that submits the message (plain Enter, or Tab
/// while the agent works) and keeps the rest for the next frame, so that text typed behind it is
/// not sent with the message. Returns the submitting key.
fn split_input_at_submit(
    ui: &egui::Ui,
    busy: bool,
    deferred: &mut Vec<egui::Event>,
) -> Option<Key> {
    ui.input_mut(|i| {
        let (index, key) = i
            .events
            .iter()
            .enumerate()
            .find_map(|(index, event)| match event {
                egui::Event::Key {
                    key,
                    pressed: true,
                    modifiers,
                    ..
                } if !modifiers.shift && (*key == Key::Enter || (busy && *key == Key::Tab)) => {
                    Some((index, *key))
                }
                _ => None,
            })?;
        deferred.extend(i.events.split_off(index + 1));
        if key == Key::Tab {
            // Otherwise the locked TextEdit would insert a tab character.
            i.events.truncate(index);
        }
        Some(key)
    })
}

fn show_composer(ui: &mut egui::Ui, state: &mut UiState) {
    // Active `@` file autocomplete or `/` slash command popup above the composer
    let trimmed_end = state.composer_input.trim_end();
    if let Some(at_pos) = state.composer_input.rfind('@')
        && (at_pos == 0 || state.composer_input[..at_pos].ends_with(char::is_whitespace))
    {
        let token = &state.composer_input[at_pos + 1..];
        if !token.contains(' ') && !token.contains('\n') {
            let needle = token.to_lowercase();
            let matches: Vec<String> = state
                .workspace_files
                .iter()
                .filter(|f| !f.is_dir && f.rel_path.to_lowercase().contains(&needle))
                .take(8)
                .map(|f| f.rel_path.clone())
                .collect();
            if !matches.is_empty() {
                Frame::new()
                    .fill(Palette::CARD)
                    .stroke(Stroke::new(1.0, Palette::BORDER_ACTIVE))
                    .corner_radius(6)
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        for m in matches {
                            if ui
                                .selectable_label(false, format!("{} {m}", regular::FILE_CODE))
                                .clicked()
                            {
                                state.composer_input.truncate(at_pos + 1);
                                state.composer_input.push_str(&m);
                                state.composer_input.push(' ');
                            }
                        }
                    });
                ui.add_space(4.0);
            }
        }
    } else if trimmed_end.starts_with('/') && !trimmed_end.contains(' ') {
        let needle = trimmed_end.to_lowercase();
        let matches: Vec<(&str, &str)> = SLASH_COMMANDS
            .iter()
            .copied()
            .filter(|(c, _)| c.starts_with(&needle))
            .collect();
        if !matches.is_empty() {
            Frame::new()
                .fill(Palette::CARD)
                .stroke(Stroke::new(1.0, Palette::BORDER_ACTIVE))
                .corner_radius(6)
                .inner_margin(Margin::same(6))
                .show(ui, |ui| {
                    for (cmd, desc) in matches {
                        if ui
                            .selectable_label(false, format!("{cmd}  —  {desc}"))
                            .clicked()
                        {
                            state.composer_input = format!("{cmd} ");
                        }
                    }
                });
            ui.add_space(4.0);
        }
    }

    // Sticky alert if an approval card is pending while scrolled up
    if !state.pending_approvals.is_empty() && !state.stick_to_bottom {
        if ui
            .add(
                egui::Button::new(
                    RichText::new(format!(
                        "{} Approbation requise — aller en bas",
                        regular::WARNING
                    ))
                    .size(12.0)
                    .strong()
                    .color(Palette::WARNING),
                )
                .fill(Palette::WARNING_BG)
                .stroke(Stroke::new(1.0, Palette::WARNING)),
            )
            .clicked()
        {
            state.stick_to_bottom = true;
            state.scroll_to_bottom_requested = true;
        }
        ui.add_space(4.0);
    }

    // Queued steer / followup / live subagent status pills
    if state.queued_steer > 0
        || state.queued_followup > 0
        || state.paused
        || state.subagent_progress.is_some()
    {
        ui.horizontal(|ui| {
            if let Some(ref prog) = state.subagent_progress {
                let _ = pill_badge(
                    ui,
                    &format!("{} {prog}", regular::LIGHTNING),
                    Palette::ACCENT,
                    Palette::ACCENT_SOFT,
                );
            }
            if state.paused {
                let _ = pill_badge(ui, "PAUSE (F6)", Palette::WARNING, Palette::WARNING_BG);
            }
            if state.queued_steer > 0 {
                if ui
                    .small_button(
                        RichText::new(format!(
                            "{} Forcer le steer ({})",
                            regular::LIGHTNING,
                            state.queued_steer
                        ))
                        .size(11.0),
                    )
                    .on_hover_text("Interrompt le tour en cours et delivre le steer en attente")
                    .clicked()
                {
                    let _ = state.cmd_tx.send(UiCommand::ForceSteer);
                }
                if ui
                    .small_button(RichText::new(format!("{} Oublier", regular::X)).size(11.0))
                    .on_hover_text("Abandonne les steers et follow-ups en attente")
                    .clicked()
                {
                    let _ = state.cmd_tx.send(UiCommand::ClearSteers);
                }
            }
            if state.queued_followup > 0 {
                let _ = pill_badge(
                    ui,
                    &format!("File d'attente: {}", state.queued_followup),
                    Palette::TEXT_MUTED,
                    Palette::CARD,
                );
            }
        });
        ui.add_space(4.0);
    }

    Frame::new()
        .fill(Palette::CARD)
        .stroke(Stroke::new(1.0, Palette::BORDER_ACTIVE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            // Input held back by `split_input_at_enter` on the previous frame goes first.
            if !state.deferred_input.is_empty() {
                let mut events = std::mem::take(&mut state.deferred_input);
                ui.input_mut(|i| {
                    events.append(&mut i.events);
                    i.events = events;
                });
            }
            let submit_key = if ui.memory(|m| m.has_focus(composer_id())) {
                split_input_at_submit(ui, state.busy, &mut state.deferred_input)
            } else {
                None
            };
            if !state.deferred_input.is_empty() {
                ui.ctx().request_repaint();
            }

            let prev_text = state.composer_input.clone();
            let prev_len = prev_text.len();
            let had_paste_event =
                ui.input(|i| i.events.iter().any(|e| matches!(e, egui::Event::Paste(_))));
            let resp = ui.add(
                egui::TextEdit::multiline(&mut state.composer_input)
                    .id(composer_id())
                    .desired_width(ui.available_width())
                    .desired_rows(3)
                    // While the agent works Tab queues a follow-up: keep egui from using it to
                    // move the focus to the next widget.
                    .lock_focus(state.busy)
                    // Plain Enter sends; only Shift+Enter inserts a newline.
                    .return_key(egui::KeyboardShortcut::new(
                        egui::Modifiers::SHIFT,
                        Key::Enter,
                    ))
                    .frame(Frame::new())
                    .hint_text(
                        "Demander une modification, @fichier, /compact, /goal <objectif>…",
                    ),
            );

            // Give the keyboard back once the palette, settings or goal window has closed.
            if state.modal_was_open
                && !(state.show_command_palette
                    || state.show_settings_modal
                    || state.show_goal_modal)
            {
                resp.request_focus();
                ui.ctx().request_repaint();
            }

            // Reliable Windows Ctrl+V fallback when winit/egui did not emit Event::Paste
            let ctrl_v =
                resp.has_focus() && ui.input(|i| i.modifiers.command && i.key_pressed(Key::V));
            if ctrl_v
                && !had_paste_event
                && state.composer_input.len() == prev_len
                && let Some(pasted) = state
                    .clipboard
                    .as_mut()
                    .and_then(|cb| cb.get_text().ok())
                && !pasted.is_empty()
            {
                state.composer_input.push_str(&pasted);
            }

            // Collapse huge pastes (> 1000 bytes) into `[Collé X Ko]` chips safely on UTF-8 char boundaries.
            let delta = state.composer_input.len().saturating_sub(prev_len);
            if delta > 1_000 {
                let prefix_len = prev_text
                    .char_indices()
                    .zip(state.composer_input.char_indices())
                    .take_while(|((_, a), (_, b))| a == b)
                    .last()
                    .map_or(0, |((idx, ch), _)| idx + ch.len_utf8());
                let prev_rem = &prev_text[prefix_len..];
                let new_rem = &state.composer_input[prefix_len..];
                let suffix_len = prev_rem
                    .chars()
                    .rev()
                    .zip(new_rem.chars().rev())
                    .take_while(|(a, b)| a == b)
                    .map(|(a, _)| a.len_utf8())
                    .sum::<usize>();
                let ins_end = state.composer_input.len().saturating_sub(suffix_len);
                if ins_end > prefix_len
                    && state.composer_input.is_char_boundary(prefix_len)
                    && state.composer_input.is_char_boundary(ins_end)
                {
                    let pasted = state.composer_input[prefix_len..ins_end].to_owned();
                    if pasted.len() > 1_000 {
                        let kb = (pasted.len() as f32 / 1024.0).max(1.0);
                        let chip =
                            format!("[Collé {kb:.1} Ko #{}]", state.collapsed_pastes.len() + 1);
                        state
                            .composer_input
                            .replace_range(prefix_len..ins_end, &chip);
                        state.collapsed_pastes.push(CollapsedPaste {
                            label: chip,
                            full_text: pasted,
                        });
                    }
                }
            }

            // Keyboard handling when composer has focus
            if resp.has_focus() {
                let f2 = ui.input(|i| i.key_pressed(Key::F2));

                if submit_key == Some(Key::Enter) {
                    state.submit_composer(false, false);
                } else if submit_key == Some(Key::Tab) {
                    state.submit_composer(true, false);
                } else if f2 {
                    state.submit_composer(false, true);
                }
            }

            ui.add_space(4.0);
            // The button is placed first so a narrow window truncates the hint, never the button.
            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let send_lbl = if state.busy {
                        format!("{} Steer", regular::PAPER_PLANE_RIGHT)
                    } else {
                        format!("{} Envoyer", regular::PAPER_PLANE_RIGHT)
                    };
                    if ui
                        .add(
                            egui::Button::new(RichText::new(send_lbl).color(Palette::CANVAS).strong())
                                .fill(Palette::ACCENT),
                        )
                        .clicked()
                    {
                        state.submit_composer(false, false);
                    }
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(
                                    "Entrée: Envoyer/Steer · Shift+Entrée: Ligne · Tab: File · F2: Interrompre · F6: Pause · Ctrl+K: Palette",
                                )
                                .size(10.5)
                                .color(Palette::TEXT_DIM),
                            )
                            .truncate(),
                        );
                    });
                });
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use harness_protocol::{AppConfig, UiCommand};
    use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

    fn test_state() -> (UiState, UnboundedReceiver<UiCommand>) {
        let (cmd_tx, cmd_rx) = unbounded_channel();
        let (_update_tx, update_rx) = unbounded_channel();
        let workspace = std::env::temp_dir().join("rust-harness-ui-test-missing");
        let state = UiState::new(workspace, AppConfig::default(), cmd_tx, update_rx);
        (state, cmd_rx)
    }

    fn frame(ctx: &egui::Context, state: &mut UiState, events: Vec<egui::Event>) {
        let mut pending = Vec::new();
        run(ctx, state, &mut pending, events);
        while !pending.is_empty() {
            run(ctx, state, &mut pending, Vec::new());
        }
    }

    fn run(
        ctx: &egui::Context,
        state: &mut UiState,
        pending: &mut Vec<egui::Event>,
        events: Vec<egui::Event>,
    ) {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(900.0, 600.0),
            )),
            events,
            focused: true,
            ..Default::default()
        };
        crate::input::hold_typing_behind_click(pending, &mut input);
        ctx.run_ui(input, |ui| show_composer(ui, state))
            .textures_delta
            .clear();
    }

    fn key(key: Key, modifiers: egui::Modifiers) -> egui::Event {
        egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        }
    }

    fn click(pos: egui::Pos2) -> Vec<egui::Event> {
        let button = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        vec![egui::Event::PointerMoved(pos), button(true), button(false)]
    }

    fn text(value: &str) -> egui::Event {
        egui::Event::Text(value.to_owned())
    }

    /// Lays the composer out once and returns the centre of its text field.
    fn composer_pos(ctx: &egui::Context, state: &mut UiState) -> egui::Pos2 {
        frame(ctx, state, Vec::new());
        ctx.read_response(composer_id())
            .expect("composer drawn")
            .rect
            .center()
    }

    #[test]
    fn keeps_text_batched_with_the_click_that_focuses_the_composer() {
        let ctx = egui::Context::default();
        let (mut state, _cmd_rx) = test_state();
        let pos = composer_pos(&ctx, &mut state);

        let mut events = click(pos);
        events.push(text("Crée"));
        frame(&ctx, &mut state, events);

        assert_eq!(state.composer_input, "Crée");
    }

    #[test]
    fn keys_typed_after_enter_stay_in_the_composer() {
        let ctx = egui::Context::default();
        let (mut state, mut cmd_rx) = test_state();
        let pos = composer_pos(&ctx, &mut state);
        frame(&ctx, &mut state, click(pos));

        frame(
            &ctx,
            &mut state,
            vec![
                text("premier"),
                key(Key::Enter, egui::Modifiers::NONE),
                text("suite"),
            ],
        );
        frame(&ctx, &mut state, Vec::new());

        assert!(
            matches!(cmd_rx.try_recv(), Ok(UiCommand::SendPrompt { text }) if text == "premier")
        );
        assert_eq!(state.composer_input, "suite");
    }

    #[test]
    fn shift_enter_inserts_a_newline_without_sending() {
        let ctx = egui::Context::default();
        let (mut state, mut cmd_rx) = test_state();
        let pos = composer_pos(&ctx, &mut state);
        frame(&ctx, &mut state, click(pos));

        frame(
            &ctx,
            &mut state,
            vec![
                text("a"),
                key(Key::Enter, egui::Modifiers::SHIFT),
                text("b"),
            ],
        );

        assert_eq!(state.composer_input, "a\nb");
        assert!(cmd_rx.try_recv().is_err());
    }

    #[test]
    fn tab_queues_a_follow_up_while_busy() {
        let ctx = egui::Context::default();
        let (mut state, mut cmd_rx) = test_state();
        let pos = composer_pos(&ctx, &mut state);
        frame(&ctx, &mut state, click(pos));
        state.busy = true;

        frame(&ctx, &mut state, vec![text("ensuite")]);
        frame(&ctx, &mut state, vec![key(Key::Tab, egui::Modifiers::NONE)]);

        assert!(
            matches!(cmd_rx.try_recv(), Ok(UiCommand::QueueFollowUp { text }) if text == "ensuite")
        );
    }
}
