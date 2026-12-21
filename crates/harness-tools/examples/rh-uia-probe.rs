//! Local UI Automation fixture. Never activates itself and exits after 45 seconds.
#![cfg_attr(windows, windows_subsystem = "windows")]
#[cfg(windows)]
fn main() {
    use std::{
        ptr::{null, null_mut},
        time::{Duration, Instant},
    };
    use windows_sys::{Win32::UI::WindowsAndMessaging::*, core::w};
    // SAFETY: all controls are owned by this thread, and the message pump lives
    // until the window closes or the timeout expires.
    unsafe {
        let window = CreateWindowExW(
            WS_EX_NOACTIVATE,
            w!("STATIC"),
            w!("RH UIA probe"),
            WS_OVERLAPPEDWINDOW,
            20,
            20,
            310,
            160,
            null_mut(),
            null_mut(),
            null_mut(),
            null(),
        );
        assert!(!window.is_null());
        let field = CreateWindowExW(
            0,
            w!("EDIT"),
            w!(""),
            WS_CHILD | WS_VISIBLE | WS_BORDER,
            10,
            40,
            230,
            25,
            window,
            null_mut(),
            null_mut(),
            null(),
        );
        let button = CreateWindowExW(
            0,
            w!("BUTTON"),
            w!("Verify probe"),
            WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX as u32,
            10,
            80,
            230,
            25,
            window,
            null_mut(),
            null_mut(),
            null(),
        );
        assert!(!field.is_null() && !button.is_null());
        SetWindowPos(
            window,
            HWND_BOTTOM,
            0,
            0,
            0,
            0,
            SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_NOMOVE | SWP_NOSIZE,
        );
        let start = Instant::now();
        let mut msg = std::mem::zeroed();
        let mut done = false;
        while IsWindow(window) != 0 && start.elapsed() < Duration::from_secs(45) {
            while PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) != 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if !done && SendMessageW(button, BM_GETCHECK, 0, 0) == 1 {
                let mut buf = [0u16; 64];
                let len = GetWindowTextW(field, buf.as_mut_ptr(), 64);
                if String::from_utf16_lossy(&buf[..len as usize]) == "background" {
                    SetWindowTextW(window, w!("RH UIA probe verified"));
                    done = true;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        DestroyWindow(window);
    }
}
#[cfg(not(windows))]
fn main() {}
