use crate::state::{LeftTab, UiState};
use crate::theme::Palette;
use egui::{Color32, Frame, Margin, RichText, ScrollArea, Stroke};
use egui_phosphor::regular;
use harness_protocol::UiCommand;

pub fn show_left_sidebar(ui: &mut egui::Ui, state: &mut UiState) {
    if !state.show_left_panel {
        return;
    }

    let frame = Frame::new()
        .fill(Palette::SURFACE)
        .stroke(Stroke::new(1.0, Palette::BORDER))
        .inner_margin(Margin::same(10));

    // Leave the chat column usable in a narrow window.
    let max_width = (ui.ctx().content_rect().width() * 0.24).clamp(250.0, 420.0);

    egui::Panel::left("left_sidebar")
        .resizable(true)
        .default_size(250.0)
        .min_size(190.0)
        .max_size(max_width)
        .frame(frame)
        .show_separator_line(false)
        .show(ui, |ui| {
            // Segmented tabs
            ui.horizontal(|ui| {
                ui.selectable_value(
                    &mut state.left_tab,
                    LeftTab::Files,
                    format!("{} Fichiers", regular::FOLDER),
                );
                ui.selectable_value(
                    &mut state.left_tab,
                    LeftTab::Sessions,
                    format!("{} Sessions", regular::CHATS),
                );
                ui.selectable_value(
                    &mut state.left_tab,
                    LeftTab::Checkpoints,
                    format!("{} Pts", regular::CLOCK_COUNTER_CLOCKWISE),
                );
            });
            ui.separator();

            match state.left_tab {
                LeftTab::Files => show_files_tab(ui, state),
                LeftTab::Sessions => show_sessions_tab(ui, state),
                LeftTab::Checkpoints => show_checkpoints_tab(ui, state),
            }
        });
}

fn show_files_tab(ui: &mut egui::Ui, state: &mut UiState) {
    let ws_name = state
        .workspace
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("workspace")
        .to_owned();
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("{} {ws_name}", regular::FOLDER))
                .size(12.0)
                .strong()
                .color(Palette::TEXT_PRIMARY),
        )
        .on_hover_text(state.workspace.display().to_string());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button("Changer")
                .on_hover_text("Ouvrir un autre répertoire (Ctrl+O)")
                .clicked()
            {
                state.pick_workspace_folder_async();
            }
        });
    });
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.file_filter)
                .hint_text(format!("{} Filtrer...", regular::MAGNIFYING_GLASS))
                .desired_width(ui.available_width() - 32.0),
        );
        if ui
            .small_button(regular::ARROW_COUNTER_CLOCKWISE)
            .on_hover_text("Rafraîchir l'arbre")
            .clicked()
        {
            state.refresh_workspace_files();
        }
    });
    ui.add_space(4.0);

    let filter = state.file_filter.to_lowercase();
    let mut insert_path: Option<String> = None;

    ScrollArea::vertical()
        .id_salt("files_scroll")
        .auto_shrink(false)
        .show(ui, |ui| {
            for entry in &state.workspace_files {
                if !filter.is_empty() && !entry.rel_path.to_lowercase().contains(&filter) {
                    continue;
                }
                let depth = entry.rel_path.matches('/').count();
                let name = entry.rel_path.rsplit('/').next().unwrap_or(&entry.rel_path);
                let icon = if entry.is_dir {
                    regular::FOLDER
                } else if name.ends_with(".rs") || name.ends_with(".toml") {
                    regular::FILE_CODE
                } else {
                    regular::FILE
                };

                ui.horizontal(|ui| {
                    ui.add_space((depth as f32) * 10.0);
                    let resp = ui.selectable_label(false, format!("{icon} {name}"));
                    if let Some(st) = &entry.git_status {
                        let col = match st.as_str() {
                            "M" => Palette::WARNING,
                            "A" | "??" => Palette::SUCCESS,
                            "D" => Palette::DANGER,
                            _ => Palette::ACCENT,
                        };
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new(st).size(10.5).color(col).strong());
                        });
                    }
                    if !entry.is_dir
                        && resp
                            .on_hover_text(format!(
                                "Cliquer pour insérer @{}\n{}",
                                entry.rel_path, entry.rel_path
                            ))
                            .clicked()
                    {
                        insert_path = Some(entry.rel_path.clone());
                    }
                });
            }
        });

    if let Some(rel) = insert_path {
        if !state.composer_input.is_empty() && !state.composer_input.ends_with(' ') {
            state.composer_input.push(' ');
        }
        state.composer_input.push('@');
        state.composer_input.push_str(&rel);
        state.composer_input.push(' ');
    }
}

fn show_sessions_tab(ui: &mut egui::Ui, state: &mut UiState) {
    ui.horizontal(|ui| {
        if ui
            .button(format!("{} Nouvelle session", regular::PLUS))
            .clicked()
        {
            state.send_cmd(UiCommand::NewSession);
        }
        if ui
            .button(format!("{} Fork", regular::GIT_BRANCH))
            .on_hover_text("Créer une branche à partir du dernier message")
            .clicked()
        {
            let leaf = state.events.last().map_or(0, |e| e.seq);
            state.send_cmd(UiCommand::ForkSession {
                from_seq: leaf,
                title: None,
            });
        }
    });
    ui.add_space(6.0);

    let active_id = state
        .active_session
        .as_ref()
        .map(|s| s.id.clone())
        .unwrap_or_default();
    let sessions = state.sessions.clone();

    ScrollArea::vertical()
        .id_salt("sessions_scroll")
        .auto_shrink(false)
        .show(ui, |ui| {
            for sess in sessions {
                ui.push_id(&sess.id, |ui| {
                    let is_active = sess.id == active_id;
                    let prefix = if sess.parent_id.is_some() { "↳ " } else { "" };
                    let card = Frame::new()
                        .fill(if is_active {
                            Palette::ACCENT_SOFT
                        } else {
                            Palette::CARD
                        })
                        .stroke(Stroke::new(
                            1.0,
                            if is_active {
                                Palette::ACCENT
                            } else {
                                Palette::BORDER
                            },
                        ))
                        .corner_radius(6)
                        .inner_margin(Margin::symmetric(8, 6));

                    card.show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let title_btn = ui.add(
                                egui::Button::new(
                                    RichText::new(format!("{prefix}{}", sess.title))
                                        .size(12.5)
                                        .color(Palette::TEXT_PRIMARY),
                                )
                                .frame(false),
                            );
                            if title_btn.clicked() && !is_active {
                                state.send_cmd(UiCommand::SwitchSession {
                                    session_id: sess.id.clone(),
                                });
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .small_button(regular::TRASH)
                                        .on_hover_text("Supprimer la session (2 clics)")
                                        .clicked()
                                    {
                                        // One misclick must not destroy a session forever.
                                        state.confirm_delete_session(&sess.id);
                                    }
                                },
                            );
                        });
                        ui.label(
                            RichText::new(format!(
                                "{} évts · {}",
                                sess.event_count,
                                sess.updated_at
                                    .with_timezone(&chrono::Local)
                                    .format("%d/%m %H:%M")
                            ))
                            .size(10.5)
                            .color(Palette::TEXT_MUTED),
                        );
                    });
                    ui.add_space(4.0);
                });
            }
        });
}

fn show_checkpoints_tab(ui: &mut egui::Ui, state: &mut UiState) {
    ui.label(
        RichText::new("Snapshots automatiques avant modification :")
            .size(11.5)
            .color(Palette::TEXT_MUTED),
    );
    ui.add_space(4.0);

    let cps = state.checkpoints.clone();
    ScrollArea::vertical()
        .id_salt("checkpoints_scroll")
        .auto_shrink(false)
        .show(ui, |ui| {
            if cps.is_empty() {
                ui.label(
                    RichText::new("Aucun checkpoint pour le moment.")
                        .size(12.0)
                        .color(Color32::GRAY),
                );
                return;
            }
            for cp in cps {
                ui.push_id(cp.id, |ui| {
                    Frame::new()
                        .fill(Palette::CARD)
                        .stroke(Stroke::new(1.0, Palette::BORDER))
                        .corner_radius(6)
                        .inner_margin(Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!("#{} · {}", cp.id, cp.label))
                                    .size(12.0)
                                    .strong(),
                            );
                            ui.label(
                                RichText::new(
                                    cp.created_at
                                        .with_timezone(&chrono::Local)
                                        .format("%H:%M:%S")
                                        .to_string(),
                                )
                                .size(10.5)
                                .color(Palette::TEXT_MUTED),
                            );
                            ui.horizontal(|ui| {
                                if ui.small_button("↺ Fichiers").clicked() {
                                    state.send_cmd(UiCommand::Rewind {
                                        checkpoint_id: cp.id,
                                        mode: harness_protocol::RewindMode::Workspace,
                                    });
                                }
                                if ui.small_button("↺ Conv").clicked() {
                                    state.send_cmd(UiCommand::Rewind {
                                        checkpoint_id: cp.id,
                                        mode: harness_protocol::RewindMode::Conversation,
                                    });
                                }
                                if ui.small_button("↺ Tout").clicked() {
                                    state.send_cmd(UiCommand::Rewind {
                                        checkpoint_id: cp.id,
                                        mode: harness_protocol::RewindMode::Both,
                                    });
                                }
                            });
                        });
                    ui.add_space(4.0);
                });
            }
        });
}
