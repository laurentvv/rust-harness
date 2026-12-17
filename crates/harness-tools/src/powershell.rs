//! Shared pieces for every PowerShell 5.1 child process spawned by the harness (`shell` tool,
//! background jobs, project hooks): output encoding and secret-environment scrubbing.

use std::ffi::OsString;

/// Switches PowerShell 5.1 to UTF-8 before running `command`.
///
/// Left alone, PowerShell writes pipes in the console OEM code page (cp850 on a French Windows)
/// while the harness decodes everything as UTF-8, so every accented character reaching the model
/// is replaced by U+FFFD. It also makes PowerShell decode native command output (git, cargo…)
/// as UTF-8 instead of mangling it through the OEM code page.
pub const UTF8_OUTPUT_PREFIX: &str = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; ";

/// Builds the `-Command` payload for an agent-issued PowerShell command.
#[must_use]
pub fn wrap_shell_command(command: &str) -> String {
    format!("{UTF8_OUTPUT_PREFIX}$ErrorActionPreference = 'Continue'; {command}")
}

/// Environment variable name markers (matched as upper-cased substrings) whose values are never
/// inherited by agent shells or project hooks.
const SECRET_ENV_MARKERS: &[&str] = &[
    "KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "AUTH",
    "PRIVATE",
    "BEARER",
    "COOKIE",
    "DATABASE_URL",
    "CONNECTION_STRING",
    "DSN",
];

/// Decodes captured console bytes line by line: UTF-8 when valid, else the OEM code page that
/// native tools (`ping`, `ipconfig`…) write to a pipe whatever `PowerShell` is configured to.
#[must_use]
pub fn decode_console(bytes: &[u8]) -> String {
    bytes
        .split_inclusive(|b| *b == b'\n')
        .map(|line| match std::str::from_utf8(line) {
            Ok(text) => text.to_owned(),
            Err(_) => decode_oem(line),
        })
        .collect()
}

#[cfg(windows)]
fn decode_oem(bytes: &[u8]) -> String {
    use windows_sys::Win32::Globalization::{CP_OEMCP, MultiByteToWideChar};

    let Ok(len) = i32::try_from(bytes.len()) else {
        return String::from_utf8_lossy(bytes).into_owned();
    };
    let mut wide = vec![0u16; bytes.len()];
    // SAFETY: both pointers come from live buffers of exactly the lengths passed; a code page
    // never yields more UTF-16 units than it has input bytes.
    let written =
        unsafe { MultiByteToWideChar(CP_OEMCP, 0, bytes.as_ptr(), len, wide.as_mut_ptr(), len) };
    match usize::try_from(written) {
        Ok(n) if n > 0 => String::from_utf16_lossy(&wide[..n]),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

#[cfg(not(windows))]
fn decode_oem(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn looks_secret(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    SECRET_ENV_MARKERS.iter().any(|m| upper.contains(m))
}

/// Names of the current environment variables that look like secrets; pass each to
/// `Command::env_remove` before spawning. Walked with `vars_os` so a non-Unicode variable
/// can never panic the caller.
#[must_use]
pub fn secret_env_keys() -> Vec<OsString> {
    std::env::vars_os()
        .filter(|(key, _)| looks_secret(&key.to_string_lossy()))
        .map(|(key, _)| key)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_markers_match_names_case_insensitively() {
        for name in [
            "OPENAI_API_KEY",
            "github_token",
            "HF_Token",
            "DB_PASSWD",
            "AWS_SECRET_ACCESS_KEY",
            "NODE_AUTH_TOKEN",
            "DATABASE_URL",
            "PG_CONNECTION_STRING",
            "MY_DSN",
            "SESSION_COOKIE",
            "SSH_PRIVATE_KEY",
        ] {
            assert!(looks_secret(name), "{name} should be scrubbed");
        }
        for name in [
            "PATH",
            "HOME",
            "CARGO_HOME",
            "RUSTUP_HOME",
            "TEMP",
            "USERPROFILE",
            "APPDATA",
        ] {
            assert!(!looks_secret(name), "{name} should be kept");
        }
    }

    #[cfg(windows)]
    #[test]
    fn console_output_falls_back_to_the_oem_code_page() {
        // 0x88 is "e circumflex" in code pages 437 and 850; the second line is already UTF-8.
        let mut bytes = b"requ\x88te\r\n".to_vec();
        bytes.extend_from_slice("déjà\n".as_bytes());
        assert_eq!(decode_console(&bytes), "requête\r\ndéjà\n");
    }

    #[test]
    fn shell_wrapper_sets_encoding_before_user_command() {
        let wrapped = wrap_shell_command("Get-ChildItem");
        assert!(wrapped.starts_with(UTF8_OUTPUT_PREFIX));
        assert!(wrapped.ends_with("$ErrorActionPreference = 'Continue'; Get-ChildItem"));
    }
}
