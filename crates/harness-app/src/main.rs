mod input;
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
    /// Override llama-server / robigusd TCP port (default 9931).
    #[arg(long)]
    port: Option<u16>,
    /// Do not automatically spawn llama-server / robigusd on the first message.
    #[arg(long)]
    no_autostart: bool,
    /// Use the hardware GPU for UI rendering instead of the default CPU software renderer (WARP).
    #[arg(long)]
    gpu: bool,
}

struct RustHarnessApp {
    state: UiState,
    engine_handle: Option<tokio::task::JoinHandle<()>>,
    runtime: tokio::runtime::Runtime,
    /// Keyboard events held back for one frame by `input::hold_typing_behind_click`.
    pending_input: Vec<egui::Event>,
}

impl eframe::App for RustHarnessApp {
    fn raw_input_hook(&mut self, ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        input::hold_typing_behind_click(&mut self.pending_input, raw_input);
        if !self.pending_input.is_empty() {
            ctx.request_repaint();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.state.drain_updates();

        // Global keyboard shortcuts (consume before TextEdit steals Ctrl+K / Escape)
        let ctx = ui.ctx().clone();
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::K)) {
            self.state.show_command_palette = !self.state.show_command_palette;
            self.state.palette_query.clear();
            self.state.palette_selected_idx = 0;
            self.state.palette_just_opened = self.state.show_command_palette;
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::O)) {
            self.state.pick_workspace_folder_async();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::F6)) {
            self.state.toggle_pause_debounced();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            if self.state.show_command_palette {
                self.state.show_command_palette = false;
            } else if self.state.show_settings_modal {
                self.state.show_settings_modal = false;
            } else if self.state.show_goal_modal {
                self.state.show_goal_modal = false;
            } else if self.state.preview_screenshot.is_some() {
                self.state.preview_screenshot = None;
            } else if !egui::Popup::is_any_open(&ctx) && self.state.busy {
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
        if let Some(handle) = self.engine_handle.take() {
            // `tokio::time::timeout` builds its Sleep eagerly and needs the
            // timer context, which only exists INSIDE `block_on` — passing it
            // as an argument evaluated on the eframe thread panicked with
            // "no reactor running" on every close with a live engine.
            let _ = self.runtime.block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(3), handle).await
            });
        }
    }
}

/// The binary keeps the console subsystem so `--headless` can print to the terminal it was
/// started from. In GUI mode, a console that exists only for this process (launched from
/// Explorer, a shortcut or `Start-Process`) is an empty stray window: detach from it. A console
/// shared with a parent shell is kept, so logs still reach the terminal during development.
#[cfg(windows)]
fn detach_private_console() {
    use windows_sys::Win32::System::Console::{FreeConsole, GetConsoleProcessList};
    let mut pids = [0u32; 2];
    // SAFETY: the buffer is valid for `pids.len()` u32 writes; both calls have no other preconditions.
    unsafe {
        if GetConsoleProcessList(pids.as_mut_ptr(), pids.len() as u32) == 1 {
            FreeConsole();
        }
    }
}

#[cfg(not(windows))]
fn detach_private_console() {}

/// Decodes the embedded 256px PNG into an egui window icon. Falls back to an
/// empty icon (eframe's default) if the asset is ever malformed, rather than
/// blocking app startup over cosmetics.
/// Applies real window/class icons from the embedded multi-image `.ico`.
///
/// eframe 0.38 builds its `WM_SETICON` HICONs through `CreateIconFromResourceEx`
/// on a re-encoded in-memory PNG; on some Windows builds those icons render
/// fully transparent (verified: a `WM_GETICON` handle that `DrawIconEx` paints
/// as blank pixels). The documented in-memory `.ico` recipe
/// (`LookupIconIdFromDirectoryExW` + per-entry `CreateIconFromResourceEx`)
/// produces working icons, so we set both the window icons (`WM_SETICON`) and
/// the class icons (`SetClassLongPtrW`) ourselves once the HWND exists.
#[cfg(windows)]
mod win_icon {
    use std::time::Duration;

    const ICON_ICO: &[u8] = include_bytes!("../assets/app_icon.ico");
    pub const WINDOW_TITLE: &str = "rust-harness — Local AI Coding Agent (Qwen4-35B-A3B)";

    /// Picks the directory entry whose width best matches `cx`
    /// (simplified `LookupIconIdFromDirectoryExW`; entries are 16 bytes at offset 6).
    fn pick_entry(cx: i32) -> Result<usize, String> {
        if ICON_ICO.len() < 6 || u16::from(ICON_ICO[0]) != 0 || u16::from(ICON_ICO[2]) != 1 {
            return Err("not an .ico container".to_owned());
        }
        let count = u16::from(ICON_ICO[4]) | (u16::from(ICON_ICO[5]) << 8);
        if count == 0 || 6 + count as usize * 16 > ICON_ICO.len() {
            return Err("icon directory out of range".to_owned());
        }
        let mut best = 0usize;
        let mut best_diff = i32::MAX;
        for i in 0..count as usize {
            let w = usize::from(ICON_ICO[6 + i * 16]);
            let w = if w == 0 { 256 } else { w } as i32;
            let diff = (w - cx).abs();
            if diff < best_diff {
                best_diff = diff;
                best = i;
            }
        }
        Ok(best)
    }

    /// Builds an `HICON` of the requested size from the embedded `.ico` bytes.
    fn hicon_from_ico(cx: i32, cy: i32) -> Result<isize, String> {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            CreateIconFromResourceEx, LR_DEFAULTCOLOR,
        };

        let entry = 6 + pick_entry(cx)? * 16;
        if entry + 16 > ICON_ICO.len() {
            return Err("icon entry out of range".to_owned());
        }
        let bytes = u32::from_le_bytes([
            ICON_ICO[entry + 8],
            ICON_ICO[entry + 9],
            ICON_ICO[entry + 10],
            ICON_ICO[entry + 11],
        ]);
        let offset = u32::from_le_bytes([
            ICON_ICO[entry + 12],
            ICON_ICO[entry + 13],
            ICON_ICO[entry + 14],
            ICON_ICO[entry + 15],
        ]) as usize;
        let end = offset
            .checked_add(bytes as usize)
            .ok_or("icon image overflow")?;
        if end > ICON_ICO.len() {
            return Err("icon image out of range".to_owned());
        }
        // SAFETY: reads the entry's image blob (BMP or PNG) as documented.
        let hicon = unsafe {
            CreateIconFromResourceEx(
                ICON_ICO[offset..end].as_ptr(),
                bytes,
                1,
                0x0003_0000,
                cx,
                cy,
                LR_DEFAULTCOLOR,
            )
        };
        if hicon.is_null() {
            Err("CreateIconFromResourceEx failed".to_owned())
        } else {
            Ok(hicon as isize)
        }
    }

    /// Registers an explicit AppUserModelID for this process so the taskbar
    /// pill keys on it and reads its icon from the exe resource instead of
    /// snapshotting the icon-less window class at creation time. Cosmetic:
    /// a shell32 failure just leaves the default grouping behavior.
    pub fn set_process_aumid() {
        const AUMID: &[u16] = &[
            b'r' as u16,
            b'u' as u16,
            b's' as u16,
            b't' as u16,
            b'-' as u16,
            b'h' as u16,
            b'a' as u16,
            b'r' as u16,
            b'n' as u16,
            b'e' as u16,
            b's' as u16,
            b's' as u16,
            b'.' as u16,
            b'a' as u16,
            b'p' as u16,
            b'p' as u16,
            0,
        ];
        #[link(name = "shell32")]
        unsafe extern "system" {
            fn SetCurrentProcessExplicitAppUserModelID(app_id: *const u16) -> i32;
        }
        // SAFETY: AUMID is NUL-terminated and the call only mutates process state.
        unsafe {
            SetCurrentProcessExplicitAppUserModelID(AUMID.as_ptr());
        }
    }

    /// Polls for the main window by exact title and installs the icons
    /// (window + class). Purely cosmetic: any failure just gives up.
    pub fn install_window_icons() {
        std::thread::spawn(move || {
            use windows_sys::Win32::UI::WindowsAndMessaging::{
                FindWindowW, GCLP_HICON, GCLP_HICONSM, GetSystemMetrics, ICON_BIG, ICON_SMALL,
                SM_CXICON, SM_CXSMICON, SendMessageW, SetClassLongPtrW, SetWindowTextW, WM_SETICON,
            };

            let mut wide: Vec<u16> = WINDOW_TITLE.encode_utf16().collect();
            wide.push(0);

            let hwnd = (0..100).find_map(|_| {
                // SAFETY: wide title is NUL-terminated; we do not keep the handle beyond the call.
                let h = unsafe { FindWindowW(std::ptr::null(), wide.as_ptr()) };
                if h.is_null() {
                    std::thread::sleep(Duration::from_millis(100));
                    None
                } else {
                    Some(h)
                }
            });
            let Some(hwnd) = hwnd else {
                return;
            };

            let big_cx = unsafe { GetSystemMetrics(SM_CXICON) };
            let small_cx = unsafe { GetSystemMetrics(SM_CXSMICON) };
            let big = match hicon_from_ico(big_cx, big_cx) {
                Ok(h) => h,
                Err(_) => return,
            };
            let small = hicon_from_ico(small_cx, small_cx).unwrap_or(big);

            // SAFETY: hwnd is our own window; handles stay alive for the window's lifetime
            // (Windows copies the icon data, and leaking a couple of HICONs at exit is fine).
            unsafe {
                SendMessageW(hwnd, WM_SETICON, ICON_BIG as usize, big);
                SendMessageW(hwnd, WM_SETICON, ICON_SMALL as usize, small);
                SetClassLongPtrW(hwnd, GCLP_HICON, big);
                SetClassLongPtrW(hwnd, GCLP_HICONSM, small);
            }

            // The Windows 11 taskbar pill snapshots the icon when the window is
            // created (winit registers the class with a null icon) and ignores
            // later WM_SETICON updates: nudge it with a same-value WM_SETTEXT,
            // then re-assert the icons once more in case of first-shot caching.
            unsafe {
                SetWindowTextW(hwnd, wide.as_ptr());
            }
            std::thread::sleep(Duration::from_millis(1200));
            unsafe {
                SendMessageW(hwnd, WM_SETICON, ICON_BIG as usize, big);
                SendMessageW(hwnd, WM_SETICON, ICON_SMALL as usize, small);
                SetClassLongPtrW(hwnd, GCLP_HICON, big);
                SetClassLongPtrW(hwnd, GCLP_HICONSM, small);
                SetWindowTextW(hwnd, wide.as_ptr());
            }
        });
    }
}

fn main() -> Result<()> {
    // Logs go to stderr so that `--headless` keeps stdout for the answer alone.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let workspace = cli
        .workspace
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    // A mistyped path must not be silently created by the engine's first write.
    anyhow::ensure!(
        workspace.is_dir(),
        "workspace introuvable (dossier inexistant) : {}",
        workspace.display()
    );
    anyhow::ensure!(
        cli.headless.as_ref().is_none_or(|p| !p.trim().is_empty()),
        "--headless : prompt vide"
    );
    let workspace = dunce::canonicalize(&workspace).unwrap_or(workspace);

    // Give the process an explicit AppUserModelID before any window exists: the
    // Windows 11 taskbar pill then keys on the AUMID and takes its icon from
    // the exe resource. Without it the pill snapshots the icon of a freshly
    // created winit window (class registered with a null icon) and can stay
    // stuck on the generic default even after later WM_SETICON calls.
    #[cfg(windows)]
    win_icon::set_process_aumid();

    let mut base_config = AppConfig::load_global().unwrap_or_default();
    if cli.headless.is_none() {
        // Persist recent workspace to global config BEFORE merging project-scoped overrides or CLI flags.
        base_config.record_recent_workspace(&workspace);
        let _ = base_config.save_global();
    }

    let mut config = base_config
        .with_trusted_project_override(&workspace)
        .unwrap_or(base_config);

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
        runtime.block_on(run_headless_prompt(workspace, config, prompt))?;
        return Ok(());
    }

    if let Some(p) = cli.port {
        config.llama.port = p;
    }
    if cli.no_autostart {
        config.llama.auto_start = false;
    }

    detach_private_console();

    let software_render = !cli.gpu;
    let mut wgpu_options = eframe::egui_wgpu::WgpuConfiguration::default();
    if !cli.gpu {
        let mut setup = eframe::egui_wgpu::WgpuSetupCreateNew::without_display_handle();
        #[cfg(windows)]
        {
            // Use DX12 so Windows' built-in CPU software rasterizer (Microsoft Basic Render Driver / WARP)
            // is enumerated without touching the Vulkan driver used by llama-server.
            setup.instance_descriptor.backends =
                eframe::wgpu::Backends::from_env().unwrap_or(eframe::wgpu::Backends::DX12);
        }
        setup.native_adapter_selector = Some(Arc::new(|adapters, surface| {
            let compatible =
                |a: &eframe::wgpu::Adapter| surface.is_none_or(|s| a.is_surface_supported(s));
            if let Some(cpu) = adapters.iter().find(|a| {
                a.get_info().device_type == eframe::wgpu::DeviceType::Cpu && compatible(a)
            }) {
                let info = cpu.get_info();
                tracing::info!(
                    "UI renderer using CPU software adapter: {} ({:?})",
                    info.name,
                    info.backend
                );
                return Ok(cpu.clone());
            }
            if let Some(igpu) = adapters.iter().find(|a| {
                a.get_info().device_type == eframe::wgpu::DeviceType::IntegratedGpu && compatible(a)
            }) {
                let info = igpu.get_info();
                tracing::info!(
                    "UI renderer falling back to integrated GPU: {} ({:?})",
                    info.name,
                    info.backend
                );
                return Ok(igpu.clone());
            }
            adapters
                .iter()
                .find(|a| compatible(a))
                .cloned()
                .ok_or_else(|| "No compatible wgpu adapter found".to_owned())
        }));
        wgpu_options.wgpu_setup = eframe::egui_wgpu::WgpuSetup::CreateNew(setup);
    }

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("rust-harness — Local AI Coding Agent (Qwen4-35B-A3B)")
            .with_inner_size([1480.0, 920.0])
            .with_min_inner_size([960.0, 620.0]),
        // No `.with_icon()`: eframe's runtime WM_SETICON path paints blank HICONs on
        // some Windows builds and would overwrite the real icons installed by
        // `win_icon::install_window_icons()` below (see that module's docs).
        wgpu_options,
        ..Default::default()
    };

    // eframe's own WM_SETICON path produces blank icons on some Windows builds:
    // install real ones from the embedded .ico once the window exists.
    #[cfg(windows)]
    win_icon::install_window_icons();

    eframe::run_native(
        "rust-harness",
        native_options,
        Box::new(move |cc| {
            theme::configure_fonts(&cc.egui_ctx);
            theme::apply_obsidian_theme(&cc.egui_ctx);
            state::set_software_render(&cc.egui_ctx, software_render);

            let egui_ctx = cc.egui_ctx.clone();
            let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
                if software_render {
                    // Streaming wakes the UI once per token: under WARP that would saturate
                    // every core (and slow llama-server's CPU-offloaded experts). egui keeps the
                    // earliest pending deadline, so this caps repaints at ~4 per second.
                    egui_ctx.request_repaint_after(std::time::Duration::from_millis(250));
                } else {
                    egui_ctx.request_repaint();
                }
            });

            let handle = runtime.block_on(async {
                AgentEngine::spawn(workspace.clone(), config.clone(), Some(wake))
            })?;

            let state = UiState::new(workspace, config, handle.cmd_tx, handle.update_rx);
            Ok(Box::new(RustHarnessApp {
                state,
                engine_handle: Some(handle.join_handle),
                runtime,
                pending_input: Vec::new(),
            }))
        }),
    )
    .map_err(|e| anyhow::anyhow!("eframe failed: {e}"))?;

    Ok(())
}
