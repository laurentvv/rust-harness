mod state;
mod theme;
mod widgets;

use anyhow::Result;
use clap::Parser;
use eframe::egui;
use harness_core::AgentEngine;
use harness_core::engine::run_headless_prompt;
use harness_protocol::{AppConfig, UiCommand};
use state::UiState;
use std::path::PathBuf;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(
    name = "rust-harness",
    version,
    about = "100% Rust local AI coding agent powered by llama.cpp"
)]
struct Cli {
    /// Target workspace directory (defaults to current working directory).
    workspace: Option<PathBuf>,
    /// Run a single prompt headlessly in the terminal without opening the GUI window.
    #[arg(long)]
    headless: Option<String>,
    /// Override llama-server TCP port (default 9931).
    #[arg(long)]
    port: Option<u16>,
    /// Do not automatically spawn llama-server.exe on startup.
    #[arg(long)]
    no_autostart: bool,
}

struct RustHarnessApp {
    state: UiState,
    _runtime: tokio::runtime::Runtime,
}

impl eframe::App for RustHarnessApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.state.drain_updates();

        // Global keyboard shortcuts (consume before TextEdit steals Ctrl+K / Escape)
        let ctx = ui.ctx().clone();
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::K)) {
            self.state.show_command_palette = !self.state.show_command_palette;
            self.state.palette_query.clear();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::O)) {
            self.state.pick_workspace_folder_async();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::F6)) {
            self.state.send_cmd(UiCommand::TogglePause);
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            if self.state.show_command_palette {
                self.state.show_command_palette = false;
            } else if self.state.show_settings_modal {
                self.state.show_settings_modal = false;
            } else if self.state.show_goal_modal {
                self.state.show_goal_modal = false;
            } else if self.state.busy {
                self.state.send_cmd(UiCommand::StopTurn);
            }
        }

        widgets::top_bar::show_top_bar(ui, &mut self.state);
        widgets::left_sidebar::show_left_sidebar(ui, &mut self.state);
        widgets::right_inspector::show_right_inspector(ui, &mut self.state);
        widgets::chat_view::show_chat_view(ui, &mut self.state);
        widgets::modals::show_modals_and_toasts(ui, &mut self.state);
    }

    fn on_exit(&mut self) {
        self.state.send_cmd(UiCommand::Shutdown);
        std::thread::sleep(std::time::Duration::from_millis(120));
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let workspace = cli
        .workspace
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let workspace = dunce::canonicalize(&workspace).unwrap_or(workspace);

    let mut config = AppConfig::load_global().unwrap_or_default();
    if let Ok(merged) = config.with_trusted_project_override(&workspace) {
        config = merged;
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    if let Some(prompt) = cli.headless {
        if let Some(p) = cli.port {
            config.llama.port = p;
        }
        if cli.no_autostart {
            config.llama.auto_start = false;
        }
        let output = runtime.block_on(run_headless_prompt(workspace, config, prompt))?;
        if !output.is_empty() {
            println!("\n{output}");
        }
        return Ok(());
    }

    // Persist recent workspace BEFORE applying ephemeral CLI flags (`--port`, `--no-autostart`).
    config.record_recent_workspace(&workspace);
    let _ = config.save_global();

    if let Some(p) = cli.port {
        config.llama.port = p;
    }
    if cli.no_autostart {
        config.llama.auto_start = false;
    }

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("rust-harness — Local AI Coding Agent (Qwen4-35B-A3B)")
            .with_inner_size([1480.0, 920.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "rust-harness",
        native_options,
        Box::new(move |cc| {
            theme::configure_fonts(&cc.egui_ctx);
            theme::apply_obsidian_theme(&cc.egui_ctx);

            let egui_ctx = cc.egui_ctx.clone();
            let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
                egui_ctx.request_repaint();
            });

            let handle = runtime.block_on(async {
                AgentEngine::spawn(workspace.clone(), config.clone(), Some(wake))
            })?;

            let state = UiState::new(workspace, config, handle.cmd_tx, handle.update_rx);
            Ok(Box::new(RustHarnessApp {
                state,
                _runtime: runtime,
            }))
        }),
    )
    .map_err(|e| anyhow::anyhow!("eframe failed: {e}"))?;

    Ok(())
}
