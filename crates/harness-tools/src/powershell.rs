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

#[must_use]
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

    #[test]
    fn shell_wrapper_sets_encoding_before_user_command() {
        let wrapped = wrap_shell_command("Get-ChildItem");
        assert!(wrapped.starts_with(UTF8_OUTPUT_PREFIX));
        assert!(wrapped.ends_with("$ErrorActionPreference = 'Continue'; Get-ChildItem"));
    }
}
