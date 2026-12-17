use crate::state::UiState;
use crate::theme::Palette;
use egui::{Align2, Color32, CornerRadius, Frame, Margin, RichText, Stroke};
use egui_phosphor::regular;
use harness_protocol::{ToolCallMode, UiCommand, VramProfile};
use std::path::PathBuf;

pub fn show_modals_and_toasts(ui: &mut egui::Ui, state: &mut UiState) {
    let ctx = ui.ctx().clone();

    if state.show_command_palette {
        show_command_palette(&ctx, state);
    }
    if state.show_settings_modal {
        show_llama_settings_modal(&ctx, state);
    }
    if state.show_goal_modal {
        show_goal_modal(&ctx, state);
    }
    if let Some((ws, fp)) = state.trust_prompt.clone() {
        show_trust_modal(&ctx, state, ws, fp);
    }
    if let Some(shot_path) = state.preview_screenshot.clone() {
        show_screenshot_modal(&ctx, state, shot_path);
    }

    state.modal_was_open =
        state.show_command_palette || state.show_settings_modal || state.show_goal_modal;

    // Floating Toasts top-right
    if !state.toasts.is_empty() {
        ctx.request_repaint_after(std::time::Duration::from_millis(500));
        egui::Area::new(egui::Id::unique("toast_overlay"))
            .anchor(Align2::RIGHT_TOP, [-16.0, 52.0])
            .show(&ctx, |ui| {
                for t in &state.toasts {
                    let (fg, bg) = if t.is_error {
                        (Palette::DANGER, Palette::DANGER_BG)
                    } else {
                        (Palette::SUCCESS, Palette::SUCCESS_BG)
                    };
                    Frame::new()
                        .fill(bg)
                        .stroke(Stroke::new(1.0, fg))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(12, 7))
                        .show(ui, |ui| {
                            ui.label(RichText::new(&t.message).size(12.0).color(fg));
                        });
                    ui.add_space(4.0);
                }
            });
    }
}

fn show_command_palette(ctx: &egui::Context, state: &mut UiState) {
    enum PaletteAction {
        Command(UiCommand),
        OpenFolder,
        OpenSettings,
        OpenGoal,
    }

    struct PaletteItem {
        label: String,
        action: PaletteAction,
    }

    let mut open = state.show_command_palette;
    let mut chosen: Option<PaletteAction> = None;

    egui::Window::new(format!(
        "{} Palette de commandes (Ctrl+K)",
        regular::COMMAND
    ))
    .open(&mut open)
    .collapsible(false)
    .resizable(false)
    .anchor(Align2::CENTER_TOP, [0.0, 80.0])
    .fixed_size([480.0, 360.0])
    .show(ctx, |ui| {
        let te = ui.add(
            egui::TextEdit::singleline(&mut state.palette_query)
                .hint_text("Taper une action ou un nom de session...")
                .desired_width(ui.available_width()),
        );
        if state.palette_just_opened {
            te.request_focus();
            state.palette_just_opened = false;
        }
        if te.changed() {
            state.palette_selected_idx = 0;
        }
        ui.separator();

        let q = state.palette_query.trim().to_lowercase();
        let mut items: Vec<PaletteItem> = Vec::new();

        let builtin: Vec<(&str, PaletteAction)> = vec![
            (
                "Démarrer llama-server",
                PaletteAction::Command(UiCommand::LlamaStart),
            ),
            (
                "Redémarrer llama-server",
                PaletteAction::Command(UiCommand::LlamaRestart),
            ),
            (
                "Arrêter llama-server",
                PaletteAction::Command(UiCommand::LlamaStop),
            ),
            (
                "Nouvelle session",
                PaletteAction::Command(UiCommand::NewSession),
            ),
            (
                "Revue de code auto (nouvelle session isolée)",
                PaletteAction::Command(UiCommand::RunCodeReview { focus: None }),
            ),
            (
                "Microcompact (masquer anciens résultats)",
                PaletteAction::Command(UiCommand::MicrocompactNow),
            ),
            (
                "Compacter la fenêtre (KV-safe)",
                PaletteAction::Command(UiCommand::CompactNow),
            ),
            (
                "Pause / Reprendre (F6)",
                PaletteAction::Command(UiCommand::TogglePause),
            ),
            (
                "Interrompre le tour actif",
                PaletteAction::Command(UiCommand::StopTurn),
            ),
            ("Ouvrir un répertoire… (Ctrl+O)", PaletteAction::OpenFolder),
            (
                "Ouvrir Configuration llama.cpp / Qwen4",
                PaletteAction::OpenSettings,
            ),
            ("Lancer boucle autonome /goal...", PaletteAction::OpenGoal),
        ];

        for (label, action) in builtin {
            if q.is_empty() || label.to_lowercase().contains(&q) {
                items.push(PaletteItem {
                    label: label.to_owned(),
                    action,
                });
            }
        }

        // Include matching sessions so the user can jump directly from Ctrl+K.
        let active_id = state.active_session.as_ref().map(|s| s.id.as_str());
        for sess in &state.sessions {
            let matches_query =
                q.is_empty() || sess.title.to_lowercase().contains(&q) || "session".contains(&q);
            if matches_query {
                let marker = if active_id == Some(sess.id.as_str()) {
                    "● "
                } else {
                    ""
                };
                items.push(PaletteItem {
                    label: format!(
                        "{} {marker}{} ({} évts)",
                        regular::CHAT_CIRCLE_TEXT,
                        sess.title,
                        sess.event_count
                    ),
                    action: PaletteAction::Command(UiCommand::SwitchSession {
                        session_id: sess.id.clone(),
                    }),
                });
            }
        }

        if !items.is_empty() {
            state.palette_selected_idx = state.palette_selected_idx.min(items.len() - 1);
            if ui.input(|i| i.key_pressed(egui::Key::ArrowDown)) {
                state.palette_selected_idx = (state.palette_selected_idx + 1) % items.len();
            }
            if ui.input(|i| i.key_pressed(egui::Key::ArrowUp)) {
                state.palette_selected_idx = if state.palette_selected_idx == 0 {
                    items.len() - 1
                } else {
                    state.palette_selected_idx - 1
                };
            }
            if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                chosen = Some(items.swap_remove(state.palette_selected_idx).action);
                return;
            }
        }

        egui::ScrollArea::vertical().show(ui, |ui| {
            if items.is_empty() {
                ui.label(
                    RichText::new("Aucune action ou session correspondante.")
                        .size(12.0)
                        .color(Color32::GRAY),
                );
                return;
            }
            for (idx, item) in items.into_iter().enumerate() {
                let selected = idx == state.palette_selected_idx;
                let resp = ui.selectable_label(selected, item.label);
                if selected {
                    resp.scroll_to_me(None);
                }
                if resp.clicked() {
                    chosen = Some(item.action);
                    break;
                }
            }
        });
    });

    if let Some(action) = chosen {
        match action {
            PaletteAction::Command(cmd) => state.send_cmd(cmd),
            PaletteAction::OpenFolder => state.pick_workspace_folder_async(),
            PaletteAction::OpenSettings => {
                state.settings_draft = state.config.clone();
                state.show_settings_modal = true;
            }
            PaletteAction::OpenGoal => {
                state.show_goal_modal = true;
            }
        }
        state.show_command_palette = false;
    } else if !open || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        state.show_command_palette = false;
    }
}

fn show_llama_settings_modal(ctx: &egui::Context, state: &mut UiState) {
    let mut open = state.show_settings_modal;
    let mut save_and_close = false;
    let mut save_and_restart = false;

    egui::Window::new(format!(
        "{} Configuration C:\\llama.cpp & Qwen4",
        regular::GEAR
    ))
    .open(&mut open)
    .collapsible(false)
    .resizable(true)
    .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
    .default_size([560.0, 570.0])
    .show(ctx, |ui| {
        egui::Grid::new("llama_cfg_grid")
            .num_columns(2)
            .spacing([12.0, 8.0])
            .show(ui, |ui| {
                ui.label("Binaire llama-server.exe :");
                let mut exe_str = state
                    .settings_draft
                    .llama
                    .executable
                    .to_string_lossy()
                    .into_owned();
                if ui.text_edit_singleline(&mut exe_str).changed() {
                    state.settings_draft.llama.executable = PathBuf::from(exe_str);
                }
                ui.end_row();

                ui.label("Modèle GGUF :");
                ui.horizontal(|ui| {
                    let mut model_str = state
                        .settings_draft
                        .llama
                        .model_path
                        .to_string_lossy()
                        .into_owned();
                    if ui
                        .add(egui::TextEdit::singleline(&mut model_str).desired_width(300.0))
                        .changed()
                    {
                        state.settings_draft.llama.model_path = PathBuf::from(model_str);
                    }
                    if ui.button("...").clicked() {
                        state.pick_gguf_model_async();
                    }
                });
                ui.end_row();

                ui.label("Draft GGUF (opt.) :");
                let mut draft_str = state
                    .settings_draft
                    .llama
                    .draft_model_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut draft_str)
                            .desired_width(330.0)
                            .hint_text("Optionnel (--model-draft speculative decoding)"),
                    )
                    .changed()
                {
                    let trimmed = draft_str.trim();
                    state.settings_draft.llama.draft_model_path = if trimmed.is_empty() {
                        None
                    } else {
                        Some(PathBuf::from(trimmed))
                    };
                }
                ui.end_row();

                ui.label("Hôte / Port :");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut state.settings_draft.llama.host)
                            .desired_width(120.0),
                    );
                    ui.add(egui::DragValue::new(&mut state.settings_draft.llama.port));
                });
                ui.end_row();

                ui.label("Profil VRAM (RX 6950 XT 16 Go) :");
                ui.vertical(|ui| {
                    let is_fit = matches!(
                        state.settings_draft.llama.vram_profile,
                        VramProfile::FitAuto
                    );
                    let is_cpu_moe =
                        matches!(state.settings_draft.llama.vram_profile, VramProfile::CpuMoe);
                    let is_partial = matches!(
                        state.settings_draft.llama.vram_profile,
                        VramProfile::PartialCpuMoe { .. }
                    );
                    if ui.radio(is_fit, "--fit on (Auto équilibré)").clicked() {
                        state.settings_draft.llama.vram_profile = VramProfile::FitAuto;
                    }
                    if ui
                        .radio(is_cpu_moe, "--cpu-moe (Tous experts MoE en RAM)")
                        .clicked()
                    {
                        state.settings_draft.llama.vram_profile = VramProfile::CpuMoe;
                    }
                    if ui
                        .radio(is_partial, "--n-cpu-moe + --moe-cache-mib")
                        .clicked()
                    {
                        state.settings_draft.llama.vram_profile = VramProfile::PartialCpuMoe {
                            n_cpu_moe: 24,
                            moe_cache_mib: 4096,
                        };
                    }
                    if let VramProfile::PartialCpuMoe {
                        n_cpu_moe,
                        moe_cache_mib,
                    } = &mut state.settings_draft.llama.vram_profile
                    {
                        ui.horizontal(|ui| {
                            ui.label("n-cpu-moe:");
                            ui.add(egui::Slider::new(n_cpu_moe, 1..=64));
                        });
                        ui.horizontal(|ui| {
                            ui.label("moe-cache MiB:");
                            ui.add(egui::Slider::new(moe_cache_mib, 0..=12288));
                        });
                    }
                });
                ui.end_row();

                ui.label("Contexte (-c) :");
                ui.add(egui::Slider::new(
                    &mut state.settings_draft.llama.ctx_size,
                    4096..=131_072,
                ));
                ui.end_row();

                ui.label("KV Cache K / V :");
                ui.horizontal(|ui| {
                    for q in ["f16", "q8_0", "q4_0"] {
                        let selected = state.settings_draft.llama.cache_type_k == q;
                        if ui.selectable_label(selected, q).clicked() {
                            state.settings_draft.llama.cache_type_k = q.to_owned();
                            state.settings_draft.llama.cache_type_v = q.to_owned();
                        }
                    }
                });
                ui.end_row();

                ui.label("Flash Attention (-fa) :");
                ui.checkbox(&mut state.settings_draft.llama.flash_attn, "Activé");
                ui.end_row();

                ui.label("Démarrage auto :");
                ui.checkbox(
                    &mut state.settings_draft.llama.auto_start,
                    "Lancer llama-server au démarrage",
                );
                ui.end_row();

                ui.label("Sampling (Temp / Top-P / Top-K) :");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::DragValue::new(&mut state.settings_draft.llama.temperature)
                            .speed(0.02)
                            .range(0.0..=2.0),
                    );
                    ui.add(
                        egui::DragValue::new(&mut state.settings_draft.llama.top_p)
                            .speed(0.01)
                            .range(0.05..=1.0),
                    );
                    ui.add(
                        egui::DragValue::new(&mut state.settings_draft.llama.top_k).range(0..=200),
                    );
                });
                ui.end_row();

                ui.label("Mode Tool Calls :");
                egui::ComboBox::from_id_salt("tool_call_mode_cfg")
                    .selected_text(format!("{:?}", state.settings_draft.llama.tool_call_mode))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.settings_draft.llama.tool_call_mode,
                            ToolCallMode::Auto,
                            "Auto (Native + fallback XML)",
                        );
                        ui.selectable_value(
                            &mut state.settings_draft.llama.tool_call_mode,
                            ToolCallMode::Native,
                            "Native OpenAI JSON",
                        );
                        ui.selectable_value(
                            &mut state.settings_draft.llama.tool_call_mode,
                            ToolCallMode::TextFallback,
                            "TextFallback (<tool_call>)",
                        );
                    });
                ui.end_row();

                ui.label("Revue auto /goal :");
                ui.checkbox(
                    &mut state.settings_draft.auto_review_after_goal,
                    "Lancer /review (session vierge) en fin de /goal",
                );
                ui.end_row();
            });

        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Sauvegarder").clicked() {
                save_and_close = true;
            }
            if ui.button("Sauvegarder & Redémarrer llama-server").clicked() {
                save_and_restart = true;
            }
            if ui.button("Annuler").clicked() {
                state.show_settings_modal = false;
            }
        });
    });

    if save_and_close || save_and_restart {
        // Merge only the edited settings so concurrent updates to recent_workspaces / trusted hashes are preserved.
        state.config.llama = state.settings_draft.llama.clone();
        state.config.auto_review_after_goal = state.settings_draft.auto_review_after_goal;
        state.config.sanitize();
        state.send_cmd(UiCommand::UpdateConfig(Box::new(state.config.clone())));
        if save_and_restart {
            state.send_cmd(UiCommand::LlamaRestart);
        }
        state.show_settings_modal = false;
    } else if !open {
        state.show_settings_modal = false;
    }
}

fn show_goal_modal(ctx: &egui::Context, state: &mut UiState) {
    let mut open = state.show_goal_modal;
    egui::Window::new(format!("{} Mode autonome /goal", regular::SPARKLE))
        .open(&mut open)
        .collapsible(false)
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .fixed_size([460.0, 215.0])
        .show(ctx, |ui| {
            ui.label("Décrivez l'objectif à atteindre en boucle autonome (max 20 tours, pause auto si bloqué) :");
            ui.add_space(6.0);
            let goal = ui.add(
                egui::TextEdit::multiline(&mut state.goal_input)
                    .desired_width(ui.available_width())
                    .desired_rows(3),
            );
            if !state.modal_was_open {
                goal.request_focus();
            }
            ui.add_space(4.0);
            if ui
                .checkbox(
                    &mut state.config.auto_review_after_goal,
                    "Enchaîner avec /review (session vierge) à la fin du /goal",
                )
                .changed()
            {
                state.send_cmd(UiCommand::UpdateConfig(Box::new(state.config.clone())));
            }
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if ui.button("Lancer /goal").clicked() && !state.goal_input.trim().is_empty() {
                    let obj = state.goal_input.trim().to_owned();
                    state.goal_input.clear();
                    state.send_cmd(UiCommand::StartGoal {
                        objective: obj,
                        max_rounds: 20,
                    });
                    state.show_goal_modal = false;
                }
                if ui.button("Annuler").clicked() {
                    state.show_goal_modal = false;
                }
            });
        });
    if !open {
        state.show_goal_modal = false;
    }
}

fn show_trust_modal(
    ctx: &egui::Context,
    state: &mut UiState,
    workspace: PathBuf,
    fingerprint: String,
) {
    egui::Window::new(format!("{} Approbation de configuration locale", regular::WARNING))
        .collapsible(false)
        .resizable(false)
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .fixed_size([440.0, 170.0])
        .show(ctx, |ui| {
            ui.label(format!(
                "Ce workspace contient un fichier `.rust-harness/config.toml` non encore approuvé :\n{}",
                workspace.display()
            ));
            ui.add_space(6.0);
            let fp_preview: String = fingerprint.chars().take(16).collect();
            ui.label(
                RichText::new(format!("Empreinte SHA-256 : {fp_preview}..."))
                    .monospace()
                    .size(11.0)
                    .color(Color32::GRAY),
            );
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if ui.button("Faire confiance à ce projet").clicked() {
                    state.send_cmd(UiCommand::TrustProject {
                        workspace: workspace.clone(),
                        fingerprint: fingerprint.clone(),
                    });
                    state.trust_prompt = None;
                }
                if ui.button("Ignorer l'override").clicked() {
                    state.trust_prompt = None;
                }
            });
        });
}

fn show_screenshot_modal(ctx: &egui::Context, state: &mut UiState, path: PathBuf) {
    let mut open = true;
    let title = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Capture")
        .to_owned();

    egui::Window::new(format!("{} {title}", regular::IMAGE))
        .open(&mut open)
        .collapsible(false)
        .resizable(true)
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .default_size([920.0, 620.0])
        .show(ctx, |ui| {
            if let Some((tex_id, orig_size)) = state.get_or_load_texture(ctx, &path) {
                let avail = ui.available_size() - egui::vec2(0.0, 34.0);
                let scale = (avail.x / orig_size.x.max(1.0))
                    .min(avail.y / orig_size.y.max(1.0))
                    .clamp(0.1, 1.0);
                let disp = egui::vec2(orig_size.x * scale, orig_size.y * scale);
                egui::ScrollArea::both().show(ui, |ui| {
                    ui.add(egui::Image::new(egui::load::SizedTexture::new(
                        tex_id, disp,
                    )));
                });
            } else {
                ui.label(
                    RichText::new(format!("Impossible de charger {}", path.display()))
                        .color(Palette::DANGER),
                );
            }
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(path.to_string_lossy().into_owned())
                        .size(11.0)
                        .color(Palette::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Fermer").clicked() {
                        state.preview_screenshot = None;
                    }
                    if ui.button("Copier le chemin").clicked() {
                        state.copy_to_clipboard(&path.to_string_lossy());
                    }
                });
            });
        });

    if !open {
        state.preview_screenshot = None;
    }
}
