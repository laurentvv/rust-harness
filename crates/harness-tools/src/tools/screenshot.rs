use crate::tools::{BoxFuture, Tool, ToolContext, ToolOutput};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use serde_json::{Value, json};
use std::path::PathBuf;

pub struct TakeScreenshotTool;

impl Tool for TakeScreenshotTool {
    fn name(&self) -> &'static str {
        "take_screenshot"
    }

    fn description(&self) -> &'static str {
        "Capture a PNG screenshot of a running application window (by `window_title` substring or `pid`) or the primary screen, saving it under `.rust-harness/screenshots/` so it renders inline in the chat."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "window_title": {
                    "type": "string",
                    "description": "Case-insensitive substring of the target application's window title (recommended when capturing an app you created)."
                },
                "pid": {
                    "type": "integer",
                    "description": "Optional process ID of the target window."
                },
                "full_screen": {
                    "type": "boolean",
                    "description": "Capture the full primary screen instead of a single window (default false)."
                },
                "label": {
                    "type": "string",
                    "description": "Optional short label included in the PNG filename."
                }
            }
        })
    }

    fn is_read_only(&self, _args: &Value) -> bool {
        true
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: &'a ToolContext,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let window_title = args
                .get("window_title")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let pid = args
                .get("pid")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok());
            let full_screen = args
                .get("full_screen")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let label = args
                .get("label")
                .and_then(Value::as_str)
                .map(sanitize_label)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "capture".to_owned());

            let out_dir = ctx.workspace.join(".rust-harness").join("screenshots");
            tokio::fs::create_dir_all(&out_dir)
                .await
                .with_context(|| format!("failed to create {}", out_dir.display()))?;
            let filename = format!("{}_{label}.png", Utc::now().format("%Y%m%d_%H%M%S_%3f"));
            let out_path = out_dir.join(&filename);

            let out_path_bg = out_path.clone();
            let captured = tokio::task::spawn_blocking(move || {
                capture_png(window_title.as_deref(), pid, full_screen, &out_path_bg)
            })
            .await
            .context("screenshot task panicked")??;

            let rel = out_path
                .strip_prefix(&ctx.workspace)
                .unwrap_or(&out_path)
                .to_string_lossy()
                .replace('\\', "/");

            let mut out = ToolOutput::ok(format!(
                "Captured screenshot of {} ({}x{}) -> {rel}",
                captured.target_label, captured.width, captured.height
            ));
            out.screenshot_path = Some(out_path);
            Ok(out)
        })
    }
}

struct CaptureInfo {
    target_label: String,
    width: u32,
    height: u32,
}

fn sanitize_label(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(32)
        .collect::<String>()
        .trim_matches('_')
        .to_owned()
}

#[cfg(windows)]
fn capture_png(
    window_title: Option<&str>,
    pid: Option<u32>,
    full_screen: bool,
    out_path: &PathBuf,
) -> Result<CaptureInfo> {
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, RECT};
    use windows_sys::Win32::Graphics::Gdi::{
        BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CreateCompatibleBitmap, CreateCompatibleDC,
        DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, GetDIBits, ReleaseDC, SRCCOPY, SelectObject,
    };
    use windows_sys::Win32::Storage::Xps::PrintWindow;
    use windows_sys::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetSystemMetrics, GetWindowRect, GetWindowTextLengthW, GetWindowTextW,
        GetWindowThreadProcessId, IsIconic, IsWindowVisible, SM_CXSCREEN, SM_CYSCREEN,
    };

    const PW_RENDERFULLCONTENT: u32 = 2;

    // In `--headless` nothing makes this process DPI-aware: on a scaled display every
    // `GetSystemMetrics`/`GetWindowRect` value comes back virtualized and the capture lands
    // blurry or cropped. Declaring per-monitor-v2 awareness is process-wide and idempotent.
    unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }

    struct FoundWindow {
        hwnd: HWND,
        title: String,
        rect: RECT,
    }

    struct EnumState {
        title_needle: Option<String>,
        target_pid: Option<u32>,
        matches: Vec<FoundWindow>,
    }

    unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> i32 {
        // SAFETY: lparam points to a live EnumState on the caller's stack for the duration of EnumWindows.
        let state = unsafe { &mut *(lparam as *mut EnumState) };
        unsafe {
            if IsWindowVisible(hwnd) == 0 || IsIconic(hwnd) != 0 {
                return 1;
            }
            let mut win_pid: u32 = 0;
            GetWindowThreadProcessId(hwnd, &mut win_pid);
            if let Some(expected_pid) = state.target_pid
                && win_pid != expected_pid
            {
                return 1;
            }
            let len = GetWindowTextLengthW(hwnd);
            let title = if len > 0 {
                let mut buf = vec![0u16; (len as usize) + 1];
                let copied = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
                String::from_utf16_lossy(&buf[..copied.max(0) as usize])
            } else {
                String::new()
            };
            if let Some(needle) = &state.title_needle {
                if !title.to_lowercase().contains(needle) {
                    return 1;
                }
            } else if state.target_pid.is_none() {
                return 1;
            }
            let mut rect = RECT {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            if GetWindowRect(hwnd, &mut rect) == 0 {
                return 1;
            }
            if rect.right - rect.left < 16 || rect.bottom - rect.top < 16 {
                return 1;
            }
            state.matches.push(FoundWindow { hwnd, title, rect });
        }
        1
    }

    let use_window = !full_screen && (window_title.is_some() || pid.is_some());
    let (target_hwnd, target_label, src_x, src_y, width, height) = if use_window {
        let mut state = EnumState {
            title_needle: window_title.map(str::to_lowercase),
            target_pid: pid,
            matches: Vec::new(),
        };
        unsafe {
            EnumWindows(Some(enum_cb), (&mut state as *mut EnumState) as LPARAM);
        }
        // Prefer a window whose title isn't rust-harness itself unless the user explicitly
        // asked for it; among candidates the largest one is the app's main window
        // (browsers spawn small helper surfaces under the same title).
        let asks_self = window_title.is_some_and(|t| t.to_lowercase().contains("rust-harness"));
        let chosen = state
            .matches
            .iter()
            .filter(|w| asks_self || !w.title.to_lowercase().contains("rust-harness"))
            .max_by_key(|w| (w.rect.right - w.rect.left) * (w.rect.bottom - w.rect.top))
            .or_else(|| state.matches.first())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "No visible window matched (window_title={window_title:?}, pid={pid:?}). Make sure the app is running and not minimized."
                )
            })?;
        let w = (chosen.rect.right - chosen.rect.left) as u32;
        let h = (chosen.rect.bottom - chosen.rect.top) as u32;
        let label = if chosen.title.is_empty() {
            format!("window (pid={pid:?})")
        } else {
            format!("window '{}'", chosen.title)
        };
        (
            Some(chosen.hwnd),
            label,
            chosen.rect.left,
            chosen.rect.top,
            w,
            h,
        )
    } else {
        let w = unsafe { GetSystemMetrics(SM_CXSCREEN) };
        let h = unsafe { GetSystemMetrics(SM_CYSCREEN) };
        if w <= 0 || h <= 0 {
            bail!("Failed to query primary screen dimensions");
        }
        (None, "primary screen".to_owned(), 0, 0, w as u32, h as u32)
    };

    let rgba = unsafe {
        let screen_dc = GetDC(null_mut());
        if screen_dc.is_null() {
            bail!("GetDC(NULL) failed");
        }
        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc.is_null() {
            ReleaseDC(null_mut(), screen_dc);
            bail!("CreateCompatibleDC failed");
        }
        let bmp = CreateCompatibleBitmap(screen_dc, width as i32, height as i32);
        if bmp.is_null() {
            DeleteDC(mem_dc);
            ReleaseDC(null_mut(), screen_dc);
            bail!("CreateCompatibleBitmap failed");
        }
        let old_obj = SelectObject(mem_dc, bmp);

        let mut captured_ok = false;
        if let Some(hwnd) = target_hwnd {
            // Foreground the app first: PrintWindow reads stubborn windows correctly
            // only while they are actually presented, and it matches what the user sees.
            let _ = crate::tools::control_app_win::focus_hwnd(hwnd as isize);
            std::thread::sleep(std::time::Duration::from_millis(120));
            captured_ok = PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT) != 0;
        }
        if !captured_ok {
            captured_ok = BitBlt(
                mem_dc,
                0,
                0,
                width as i32,
                height as i32,
                screen_dc,
                src_x,
                src_y,
                SRCCOPY,
            ) != 0;
        }

        let mut bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width as i32,
                biHeight: -(height as i32), // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [std::mem::zeroed()],
        };
        let mut pixels = vec![0u8; (width as usize) * (height as usize) * 4];
        let dib_ok = if captured_ok {
            GetDIBits(
                mem_dc,
                bmp,
                0,
                height,
                pixels.as_mut_ptr() as *mut c_void,
                &mut bmi,
                DIB_RGB_COLORS,
            ) != 0
        } else {
            false
        };

        SelectObject(mem_dc, old_obj);
        DeleteObject(bmp);
        DeleteDC(mem_dc);
        ReleaseDC(null_mut(), screen_dc);

        if !captured_ok || !dib_ok {
            bail!("Win32 GDI capture failed for {target_label}");
        }

        // Convert BGRA -> RGBA with opaque alpha.
        for chunk in pixels.as_chunks_mut::<4>().0 {
            chunk.swap(0, 2);
            chunk[3] = 255;
        }
        pixels
    };

    let img = image::RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| anyhow::anyhow!("failed to build RGBA image buffer"))?;
    img.save(out_path)
        .with_context(|| format!("failed to write PNG {}", out_path.display()))?;

    Ok(CaptureInfo {
        target_label,
        width,
        height,
    })
}

#[cfg(not(windows))]
fn capture_png(
    _window_title: Option<&str>,
    _pid: Option<u32>,
    _full_screen: bool,
    _out_path: &PathBuf,
) -> Result<CaptureInfo> {
    bail!("take_screenshot is currently implemented for Windows only")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_screenshot_labels() {
        assert_eq!(sanitize_label("My App v1.0!"), "My_App_v1_0");
        assert_eq!(sanitize_label("___demo-1___"), "demo-1");
        assert_eq!(sanitize_label(""), "");
    }
}
