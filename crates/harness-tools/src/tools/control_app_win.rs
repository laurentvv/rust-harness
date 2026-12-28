//! Windows backend for `control_app`: window discovery, reliable foreground
//! activation, SendInput mouse/keyboard dispatch, and a UI Automation tree
//! reader. Coordinate space matches `take_screenshot` window captures
//! (GetWindowRect offsets), so clicks computed from an inline screenshot land
//! on the right spot.

use anyhow::{Context as _, Result, bail};
use windows::Win32::Foundation::HWND;
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
};
use windows::Win32::System::Ole::{SafeArrayGetElement, SafeArrayGetLBound, SafeArrayGetUBound};
use windows::Win32::System::Threading::{AttachThreadInput, GetCurrentThreadId};
use windows::Win32::UI::Accessibility::{CUIAutomation, IUIAutomation, IUIAutomationElement};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
    MOUSEEVENTF_HWHEEL, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_WHEEL, MOUSEINPUT, SendInput, SetFocus,
};
use windows::Win32::UI::WindowsAndMessaging::{
    BringWindowToTop, GetForegroundWindow, GetWindowThreadProcessId, IsIconic, SW_RESTORE, SW_SHOW,
    SetCursorPos, SetForegroundWindow, ShowWindow,
};

const WHEEL_DELTA: i32 = 120;

const UIA_MAX_DEPTH: u32 = 25;
const UIA_MAX_NODES: u32 = 2000;

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    action: &str,
    window_title: Option<&str>,
    x: Option<i32>,
    y: Option<i32>,
    amount: i64,
    horizontal: bool,
    text: &str,
    keys: &str,
    id: &str,
    max_depth: u32,
    max_nodes: u32,
) -> Result<String> {
    let max_depth = max_depth.min(UIA_MAX_DEPTH);
    let max_nodes = max_nodes.min(UIA_MAX_NODES);
    match action {
        "focus" => {
            let title =
                window_title.ok_or_else(|| anyhow::anyhow!("focus requires `window_title`"))?;
            let target = find_window(Some(title))?;
            focus_hwnd(target.hwnd)?;
            Ok(format!(
                "Focused window '{}' ({}x{})",
                target.title, target.width, target.height
            ))
        }
        "click" | "double_click" | "right_click" => {
            let (ax, ay) = resolve_point(window_title, x, y)?;
            let button = if action == "right_click" {
                Button::Right
            } else {
                Button::Left
            };
            mouse_move_click(ax, ay, button)?;
            if action == "double_click" {
                std::thread::sleep(std::time::Duration::from_millis(40));
                mouse_move_click(ax, ay, button)?;
            }
            Ok(format!(
                "{action} at screen ({ax},{ay}){}",
                window_title
                    .map(|t| format!(" in '{t}'"))
                    .unwrap_or_default()
            ))
        }
        "move" => {
            let (ax, ay) = resolve_point(window_title, x, y)?;
            move_pointer(ax, ay)?;
            Ok(format!("Pointer at screen ({ax},{ay})"))
        }
        "scroll" => {
            if amount == 0 {
                bail!("scroll requires a non-zero `amount` (positive = up)");
            }
            let (ax, ay) = resolve_point(window_title, x, y)?;
            move_pointer(ax, ay)?;
            scroll_wheel(amount, horizontal)?;
            Ok(format!(
                "Scrolled {amount} notches{} at ({ax},{ay})",
                if horizontal { " horizontally" } else { "" }
            ))
        }
        "type" => {
            if text.is_empty() {
                bail!("type requires non-empty `text`");
            }
            if let Some(title) = window_title {
                let target = find_window(Some(title))?;
                focus_hwnd(target.hwnd)?;
            }
            let chars = type_text(text)?;
            Ok(format!(
                "Typed {chars} characters{}",
                window_title
                    .map(|t| format!(" in '{t}'"))
                    .unwrap_or_default()
            ))
        }
        "key" => {
            if keys.is_empty() {
                bail!("key requires `keys` (e.g. 'enter', 'ctrl+s')");
            }
            if let Some(title) = window_title {
                let target = find_window(Some(title))?;
                focus_hwnd(target.hwnd)?;
            }
            send_combo(keys)?;
            Ok(format!(
                "Sent keys '{keys}'{}",
                window_title
                    .map(|t| format!(" to '{t}'"))
                    .unwrap_or_default()
            ))
        }
        "tree" => {
            let title =
                window_title.ok_or_else(|| anyhow::anyhow!("tree requires `window_title`"))?;
            let target = find_window(Some(title))?;
            uia_tree(target.hwnd, max_depth, max_nodes)
        }
        "click_ref" => {
            let title =
                window_title.ok_or_else(|| anyhow::anyhow!("click_ref requires `window_title`"))?;
            if id.is_empty() {
                bail!("click_ref requires `id` (element id from a previous `tree` dump)");
            }
            let target = find_window(Some(title))?;
            let (ax, ay, label) = uia_click_point(target.hwnd, id)?;
            focus_hwnd(target.hwnd)?;
            mouse_move_click(ax, ay, Button::Left)?;
            Ok(format!(
                "Clicked element '{label}' (id {id}) at screen ({ax},{ay})"
            ))
        }
        other => bail!("unknown control_app action '{other}'"),
    }
}

pub(crate) struct TargetWindow {
    pub(crate) hwnd: isize,
    pub(crate) title: String,
    pub(crate) width: i32,
    pub(crate) height: i32,
    pub(crate) left: i32,
    pub(crate) top: i32,
}

#[derive(Clone, Copy, PartialEq)]
enum Button {
    Left,
    Right,
}

/// Finds a visible top-level window whose title contains `needle`
/// (case-insensitive). Prefers windows that are not rust-harness itself.
pub(crate) fn find_window(needle: Option<&str>) -> Result<TargetWindow> {
    use windows_sys::Win32::Foundation::{HWND, LPARAM, RECT};
    use windows_sys::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindowRect, GetWindowTextLengthW, GetWindowTextW, IsIconic, IsWindowVisible,
    };

    unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }

    struct Found {
        hwnd: HWND,
        title: String,
        rect: RECT,
    }
    struct State {
        needle: Option<String>,
        matches: Vec<Found>,
    }
    unsafe extern "system" fn cb(hwnd: HWND, lparam: LPARAM) -> i32 {
        let state = unsafe { &mut *(lparam as *mut State) };
        unsafe {
            if IsWindowVisible(hwnd) == 0 || IsIconic(hwnd) != 0 {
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
            if let Some(needle) = &state.needle
                && !title.to_lowercase().contains(needle)
            {
                return 1;
            }
            let mut rect = RECT {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            if GetWindowRect(hwnd, &mut rect) == 0 || rect.right - rect.left < 16 {
                return 1;
            }
            state.matches.push(Found { hwnd, title, rect });
        }
        1
    }

    let mut state = State {
        needle: needle.map(str::to_lowercase),
        matches: Vec::new(),
    };
    unsafe {
        EnumWindows(Some(cb), (&mut state as *mut State) as LPARAM);
    }
    let asks_self = needle.is_some_and(|t| t.to_lowercase().contains("rust-harness"));
    let found = state
        .matches
        .iter()
        .find(|w| asks_self || !w.title.to_lowercase().contains("rust-harness"))
        .or_else(|| state.matches.first())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "No visible window matched {needle:?}. Launch the app first or use take_screenshot to check its title."
            )
        })?;
    Ok(TargetWindow {
        hwnd: found.hwnd as isize,
        title: found.title.clone(),
        width: found.rect.right - found.rect.left,
        height: found.rect.bottom - found.rect.top,
        left: found.rect.left,
        top: found.rect.top,
    })
}

/// Brings `hwnd` to the foreground. `SetForegroundWindow` alone is refused by
/// the foreground lock when the caller is not the foreground process, so the
/// classic attach-to-foreground-thread trick is applied first.
pub(crate) fn focus_hwnd(hwnd: isize) -> Result<()> {
    unsafe {
        let hwnd = HWND(hwnd as *mut core::ffi::c_void);
        if IsIconic(hwnd).as_bool() {
            let _ = ShowWindow(hwnd, SW_RESTORE);
        } else {
            let _ = ShowWindow(hwnd, SW_SHOW);
        }
        let mut pid = 0u32;
        let target_thread = GetWindowThreadProcessId(hwnd, Some(&mut pid));
        let fore = GetForegroundWindow();
        let fore_thread = if fore.0.is_null() {
            0
        } else {
            GetWindowThreadProcessId(fore, None)
        };
        let cur_thread = GetCurrentThreadId();
        let attached_fore = !fore.0.is_null() && fore_thread != 0 && fore_thread != cur_thread;
        let attached_target = target_thread != 0 && target_thread != cur_thread;
        if attached_fore {
            let _ = AttachThreadInput(cur_thread, fore_thread, true);
        }
        if attached_target && target_thread != fore_thread {
            let _ = AttachThreadInput(cur_thread, target_thread, true);
        }
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);
        let _ = SetFocus(Some(hwnd));
        if attached_fore {
            let _ = AttachThreadInput(cur_thread, fore_thread, false);
        }
        if attached_target && target_thread != fore_thread {
            let _ = AttachThreadInput(cur_thread, target_thread, false);
        }
        if GetForegroundWindow() != hwnd {
            // The foreground lock refused the switch; a second direct attempt after
            // the attach cycle usually succeeds.
            let _ = SetForegroundWindow(hwnd);
        }
    }
    Ok(())
}

fn resolve_point(window_title: Option<&str>, x: Option<i32>, y: Option<i32>) -> Result<(i32, i32)> {
    let (Some(x), Some(y)) = (x, y) else {
        bail!("this action requires `x` and `y`");
    };
    match window_title {
        Some(title) => {
            let target = find_window(Some(title))?;
            Ok((target.left + x, target.top + y))
        }
        None => Ok((x, y)),
    }
}

fn move_pointer(ax: i32, ay: i32) -> Result<()> {
    unsafe {
        SetCursorPos(ax, ay).context("SetCursorPos failed")?;
    }
    Ok(())
}

fn mouse_move_click(ax: i32, ay: i32, button: Button) -> Result<()> {
    let (down, up) = match button {
        Button::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        Button::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
    };
    move_pointer(ax, ay)?;
    std::thread::sleep(std::time::Duration::from_millis(15));
    unsafe {
        for flags in [down, up] {
            let inp = INPUT {
                r#type: INPUT_MOUSE,
                Anonymous: INPUT_0 {
                    mi: MOUSEINPUT {
                        dwFlags: flags,
                        ..Default::default()
                    },
                },
            };
            let sent = SendInput(&[inp], std::mem::size_of::<INPUT>() as i32);
            if sent != 1 {
                bail!("SendInput(mouse) failed");
            }
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
    }
    Ok(())
}

fn scroll_wheel(amount: i64, horizontal: bool) -> Result<()> {
    let delta = (amount.clamp(-50, 50) as i32).wrapping_mul(WHEEL_DELTA);
    let flags = if horizontal {
        MOUSEEVENTF_HWHEEL
    } else {
        MOUSEEVENTF_WHEEL
    };
    unsafe {
        let inp = INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dwFlags: flags,
                    mouseData: delta as u32,
                    ..Default::default()
                },
            },
        };
        let sent = SendInput(&[inp], std::mem::size_of::<INPUT>() as i32);
        if sent != 1 {
            bail!("SendInput(wheel) failed");
        }
    }
    Ok(())
}

/// Sends `text` as Unicode keystrokes; `\n` becomes Enter.
fn type_text(text: &str) -> Result<usize> {
    let mut count = 0usize;
    unsafe {
        for ch in text.chars() {
            if ch == '\n' {
                send_combo("enter")?;
                count += 1;
                continue;
            }
            // Astral characters (emoji…) encode as UTF-16 surrogate pairs:
            // casting to u16 would truncate them to lone garbage surrogates.
            let mut units = [0u16; 2];
            let n = ch.encode_utf16(&mut units).len();
            for &c in &units[..n] {
                for flags in [KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP] {
                    let inp = INPUT {
                        r#type: INPUT_KEYBOARD,
                        Anonymous: INPUT_0 {
                            ki: KEYBDINPUT {
                                wVk: Default::default(),
                                wScan: c,
                                dwFlags: flags,
                                time: 0,
                                dwExtraInfo: Default::default(),
                            },
                        },
                    };
                    let sent = SendInput(&[inp], std::mem::size_of::<INPUT>() as i32);
                    if sent != 1 {
                        bail!("SendInput(unicode) failed");
                    }
                }
            }
            count += 1;
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    Ok(count)
}

/// Maps a key name to its virtual-key code.
pub(crate) fn vk_for_key_name(name: &str) -> Option<u16> {
    let n = name.to_lowercase();
    let vk = match n.as_str() {
        "enter" | "return" => 0x0D,
        "escape" | "esc" => 0x1B,
        "tab" => 0x09,
        "space" => 0x20,
        "backspace" => 0x08,
        "delete" | "del" => 0x2E,
        "insert" | "ins" => 0x2D,
        "left" | "arrowleft" => 0x25,
        "up" | "arrowup" => 0x26,
        "right" | "arrowright" => 0x27,
        "down" | "arrowdown" => 0x28,
        "home" => 0x24,
        "end" => 0x23,
        "pageup" => 0x21,
        "pagedown" => 0x22,
        "ctrl" | "control" => 0x11,
        "alt" => 0x12,
        "shift" => 0x10,
        "win" | "meta" => 0x5B,
        "capslock" => 0x14,
        other => {
            if let Some(rest) = other.strip_prefix('f')
                && let Ok(n) = rest.parse::<u16>()
                && (1..=12).contains(&n)
            {
                return Some(0x6F + n); // VK_F1 = 0x70
            }
            let mut chars = other.chars();
            let (Some(c), None) = (chars.next(), chars.next()) else {
                return None;
            };
            match c {
                'a'..='z' => c.to_ascii_uppercase() as u16,
                '0'..='9' => c as u16,
                _ => return None,
            }
        }
    };
    Some(vk)
}

/// Sends a '+'-separated key combo: modifiers are held, the last key taps.
fn send_combo(spec: &str) -> Result<()> {
    let names: Vec<&str> = spec
        .split('+')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if names.is_empty() {
        bail!("empty key combo");
    }
    let vks: Vec<u16> = names
        .iter()
        .map(|n| vk_for_key_name(n).ok_or_else(|| anyhow::anyhow!("unknown key '{n}'")))
        .collect::<Result<_>>()?;
    let make = |vk: u16, up: bool| INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: windows::Win32::UI::Input::KeyboardAndMouse::VIRTUAL_KEY(vk),
                wScan: 0,
                dwFlags: if up {
                    KEYEVENTF_KEYUP
                } else {
                    Default::default()
                },
                time: 0,
                dwExtraInfo: Default::default(),
            },
        },
    };
    unsafe {
        // SendInput failures must surface: a swallowed failure makes the agent
        // believe a key/combo was delivered when the OS dropped it.
        let send = |vk: u16, up: bool| -> Result<()> {
            let sent = SendInput(&[make(vk, up)], std::mem::size_of::<INPUT>() as i32);
            if sent != 1 {
                bail!(
                    "SendInput failed for vk 0x{vk:04X} ({})",
                    if up { "up" } else { "down" }
                );
            }
            Ok(())
        };
        for &vk in &vks[..vks.len() - 1] {
            send(vk, false)?;
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let last = *vks.last().expect("non-empty");
        send(last, false)?;
        std::thread::sleep(std::time::Duration::from_millis(15));
        send(last, true)?;
        for &vk in vks[..vks.len() - 1].iter().rev() {
            send(vk, true)?;
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- UIA tree

fn control_type_name(id: i32) -> &'static str {
    match id {
        50000 => "Button",
        50001 => "Calendar",
        50002 => "CheckBox",
        50003 => "ComboBox",
        50004 => "Edit",
        50005 => "Hyperlink",
        50006 => "Image",
        50007 => "ListItem",
        50008 => "List",
        50009 => "Menu",
        50010 => "MenuBar",
        50011 => "MenuItem",
        50012 => "ProgressBar",
        50013 => "RadioButton",
        50014 => "ScrollBar",
        50015 => "Slider",
        50016 => "Spinner",
        50017 => "StatusBar",
        50018 => "Tab",
        50019 => "TabItem",
        50020 => "Text",
        50021 => "ToolBar",
        50022 => "ToolTip",
        50023 => "Tree",
        50024 => "TreeItem",
        50025 => "Custom",
        50026 => "Group",
        50027 => "Thumb",
        50028 => "DataGrid",
        50029 => "DataItem",
        50030 => "Document",
        50031 => "SplitButton",
        50032 => "Window",
        50033 => "Pane",
        50034 => "Header",
        50035 => "HeaderItem",
        50036 => "Table",
        50037 => "TitleBar",
        _ => "Control",
    }
}

fn indent_escape(s: &str) -> String {
    s.replace(['\n', '\r'], " ")
}

/// Reads the UI Automation tree of the window and returns indented rows:
/// `[seq|runtime-id] Type 'Name' (x,y w x h)` with truncation markers.
fn uia_tree(hwnd: isize, max_depth: u32, max_nodes: u32) -> Result<String> {
    unsafe {
        let init = CoInitializeEx(None, COINIT_MULTITHREADED);
        let dump = uia_tree_inner(hwnd, max_depth, max_nodes);
        if init.is_ok() {
            CoUninitialize();
        }
        dump
    }
}

unsafe fn uia_tree_inner(hwnd: isize, max_depth: u32, max_nodes: u32) -> Result<String> {
    unsafe {
        let automation: IUIAutomation =
            CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
                .context("CoCreateInstance(CUIAutomation) failed")?;

        let root: IUIAutomationElement = automation
            .ElementFromHandle(HWND(hwnd as *mut core::ffi::c_void))
            .context("ElementFromHandle failed (window gone?)")?;

        let mut lines = Vec::new();
        let mut seq = 0u32;
        let mut truncated = false;
        walk(
            &automation,
            &root,
            0,
            max_depth,
            max_nodes,
            &mut lines,
            &mut seq,
            &mut truncated,
        );
        if truncated {
            lines.push("[Child list incomplete: node or depth limit reached.]".to_owned());
        }
        Ok(lines.join("\n"))
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn walk(
    automation: &IUIAutomation,
    element: &IUIAutomationElement,
    depth: u32,
    max_depth: u32,
    max_nodes: u32,
    lines: &mut Vec<String>,
    seq: &mut u32,
    truncated: &mut bool,
) {
    if *seq >= max_nodes || *truncated {
        *truncated = true;
        return;
    }
    unsafe {
        let name = String::from_utf16_lossy(&element.CurrentName().unwrap_or_default());
        let ctype = control_type_name(element.CurrentControlType().unwrap_or_default().0);
        let autoid = String::from_utf16_lossy(&element.CurrentAutomationId().unwrap_or_default());
        let enabled = element.CurrentIsEnabled().unwrap_or_default().as_bool();
        let rect = element.CurrentBoundingRectangle().unwrap_or_default();
        let rid = runtime_id(element);

        *seq += 1;
        let mut row = format!(
            "[{}|{}] {ctype} '{}' ({},{}) {}x{}{}",
            *seq,
            rid,
            indent_escape(&name),
            rect.left,
            rect.top,
            rect.right - rect.left,
            rect.bottom - rect.top,
            if enabled { "" } else { " [disabled]" },
        );
        if !autoid.is_empty() {
            row.push_str(&format!(" autoid='{autoid}'"));
        }
        lines.push(format!("{}{}", "  ".repeat(depth as usize), row));

        if depth >= max_depth {
            return;
        }

        let Ok(walker) = automation.ControlViewWalker() else {
            return;
        };
        let mut child = walker.GetFirstChildElement(element).ok();
        while let Some(c) = child {
            walk(
                automation,
                &c,
                depth + 1,
                max_depth,
                max_nodes,
                lines,
                seq,
                truncated,
            );
            if *truncated {
                return;
            }
            child = walker.GetNextSiblingElement(&c).ok();
        }
    }
}

/// Runtime id as a dash-joined decimal string (stable within one observation).
fn runtime_id(element: &IUIAutomationElement) -> String {
    unsafe {
        match element.GetRuntimeId() {
            Ok(sa) => read_safearray_ints(sa)
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join("-"),
            Err(_) => String::new(),
        }
    }
}

fn read_safearray_ints(sa: *mut windows::Win32::System::Com::SAFEARRAY) -> Vec<i32> {
    unsafe {
        let Ok(lo) = SafeArrayGetLBound(sa, 1) else {
            return Vec::new();
        };
        let Ok(hi) = SafeArrayGetUBound(sa, 1) else {
            return Vec::new();
        };
        if hi < lo {
            return Vec::new();
        }
        let mut out = Vec::with_capacity((hi - lo + 1) as usize);
        for i in lo..=hi {
            let mut v: i32 = 0;
            if SafeArrayGetElement(sa, &i, (&mut v as *mut i32).cast()).is_err() {
                return out;
            }
            out.push(v);
        }
        out
    }
}

/// Re-walks the tree to find the element with `id` (runtime id, dash-joined)
/// and returns its center + label for a click.
fn uia_click_point(hwnd: isize, id: &str) -> Result<(i32, i32, String)> {
    unsafe {
        let init = CoInitializeEx(None, COINIT_MULTITHREADED);
        let result = uia_click_point_inner(hwnd, id);
        if init.is_ok() {
            CoUninitialize();
        }
        result
    }
}

unsafe fn uia_click_point_inner(hwnd: isize, id: &str) -> Result<(i32, i32, String)> {
    unsafe {
        let automation: IUIAutomation =
            CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
                .context("CoCreateInstance(CUIAutomation) failed")?;
        let root: IUIAutomationElement = automation
            .ElementFromHandle(HWND(hwnd as *mut core::ffi::c_void))
            .context("ElementFromHandle failed (window gone?)")?;

        let mut visited = 0u32;
        if let Some(found) = find_by_rid(&automation, &root, id, &mut visited) {
            let rect = found
                .CurrentBoundingRectangle()
                .context("CurrentBoundingRectangle failed")?;
            let (w, h) = (rect.right - rect.left, rect.bottom - rect.top);
            if w <= 0 || h <= 0 {
                bail!("element '{id}' has an empty bounding rectangle");
            }
            let name = String::from_utf16_lossy(&found.CurrentName().unwrap_or_default());
            return Ok((rect.left + w / 2, rect.top + h / 2, name));
        }
        bail!(
            "element id '{id}' not found in the current tree — re-read `tree` (ids belong to one observation)"
        )
    }
}

unsafe fn find_by_rid(
    automation: &IUIAutomation,
    element: &IUIAutomationElement,
    id: &str,
    visited: &mut u32,
) -> Option<IUIAutomationElement> {
    if *visited >= UIA_MAX_NODES {
        return None;
    }
    *visited += 1;
    unsafe {
        if runtime_id(element) == id {
            return Some(element.clone());
        }
        let walker = automation.ControlViewWalker().ok()?;
        let mut child = walker.GetFirstChildElement(element).ok();
        while let Some(c) = child {
            if let Some(found) = find_by_rid(automation, &c, id, visited) {
                return Some(found);
            }
            child = walker.GetNextSiblingElement(&c).ok();
        }
    }
    None
}
