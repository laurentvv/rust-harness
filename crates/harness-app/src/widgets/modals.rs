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

    // Floating Toasts bottom-right
    if !state.toasts.is_empty() {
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
    let mut open = state.show_command_palette;
    egui::Window::new(format!(
        "{} Palette de commandes (Ctrl+K)",
        regular::COMMAND
    ))
    .open(&mut open)
    .collapsible(false)
    .resizable(false)
    .anchor(Align2::CENTER_TOP, [0.0, 80.0])
    .fixed_size([480.0, 340.0])
    .show(ctx, |ui| {
        let te = ui.add(
            egui::TextEdit::singleline(&mut state.palette_query)
                .hint_text("Taper une action ou un nom de session...")
                .desired_width(ui.available_width()),
        );
        te.request_focus();
        ui.separator();

        let q = state.palette_query.to_lowercase();
        let actions: Vec<(&str, UiCommand)> = vec![
            ("Démarrer llama-server", UiCommand::LlamaStart),
            ("Redémarrer llama-server", UiCommand::LlamaRestart),
            ("Arrêter llama-server", UiCommand::LlamaStop),
            ("Nouvelle session", UiCommand::NewSession),
            (
                "Microcompact (masquer anciens résultats)",
                UiCommand::MicrocompactNow,
            ),
            ("Compacter la fenêtre (KV-safe)", UiCommand::CompactNow),
            ("Pause / Reprendre (F6)", UiCommand::TogglePause),
            ("Interrompre le tour actif", UiCommand::StopTurn),
        ];

        egui::ScrollArea::vertical().show(ui, |ui| {
            for (label, cmd) in actions {
                if (q.is_empty() || label.to_lowercase().contains(&q))
                    && ui.selectable_label(false, label).clicked()
                {
                    state.send_cmd(cmd);
                    state.show_command_palette = false;
                }
            }
            if (q.is_empty()
                || "ouvrir".contains(&q)
                || "dossier".contains(&q)
                || "repertoire".contains(&q))
                && ui
                    .selectable_label(false, "Ouvrir un répertoire… (Ctrl+O)")
                    .clicked()
            {
                state.pick_workspace_folder_async();
                state.show_command_palette = false;
            }
            if (q.is_empty() || "configuration".contains(&q) || "llama".contains(&q))
                && ui
                    .selectable_label(false, "Ouvrir Configuration llama.cpp / Qwen4")
                    .clicked()
            {
                state.settings_draft = state.config.clone();
                state.show_settings_modal = true;
                state.show_command_palette = false;
            }
            if (q.is_empty() || "goal".contains(&q))
                && ui
                    .selectable_label(false, "Lancer boucle autonome /goal...")
                    .clicked()
            {
                state.show_goal_modal = true;
                state.show_command_palette = false;
            }
        });
    });
    if !open || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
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
    .default_size([560.0, 520.0])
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
                    if ui.button("...").clicked()
                        && let Some(file) = rfd::FileDialog::new()
                            .add_filter("GGUF", &["gguf"])
                            .pick_file()
                    {
                        state.settings_draft.llama.model_path = file;
                    }
                });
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
        state.config = state.settings_draft.clone();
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
        .fixed_size([460.0, 180.0])
        .show(ctx, |ui| {
            ui.label("Décrivez l'objectif à atteindre en boucle autonome (max 20 tours, pause auto si bloqué) :");
            ui.add_space(6.0);
            ui.add(
                egui::TextEdit::multiline(&mut state.goal_input)
                    .desired_width(ui.available_width())
                    .desired_rows(3),
            );
            ui.add_space(8.0);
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
            ui.label(
                RichText::new(format!("Empreinte SHA-256 : {}...", &fingerprint[..16]))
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
