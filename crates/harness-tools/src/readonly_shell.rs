/// Conservative PowerShell/cmd command classifier (adapted from ZCode's `bash-readonly-policy`).
///
/// Only strictly read-only inspection commands return `true` so they can execute without
/// mutating approval prompts in `AutoEdits` mode or run concurrently.
#[must_use]
pub fn is_readonly_shell_command(command: &str) -> bool {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return false;
    }

    // Reject shell chaining/redirection/subshells/mutating operators conservatively.
    if contains_unsafe_shell_operator(trimmed) {
        return false;
    }

    let lower = trimmed.to_ascii_lowercase();
    let tokens: Vec<&str> = lower.split_whitespace().collect();
    let Some(&cmd) = tokens.first() else {
        return false;
    };

    // Strip path/extension if any (`git.exe` -> `git`).
    let base = cmd
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(cmd)
        .trim_end_matches(".exe");

    match base {
        "ls" | "dir" | "pwd" | "get-location" | "get-childitem" | "test-path" | "cat" | "type"
        | "get-content" | "head" | "tail" | "wc" | "which" | "where" | "where.exe" | "findstr"
        | "select-string" | "rustc" => !tokens.iter().any(|t| *t == "-i" || *t == "--in-place"),
        "node" => tokens.get(1).copied() == Some("--check") && tokens.len() >= 3,
        "cargo" => {
            matches!(
                tokens.get(1).copied(),
                Some("check" | "test" | "clippy" | "tree" | "metadata" | "version" | "--version")
            )
        }
        "git" => match tokens.get(1).copied() {
            Some("status" | "diff" | "log" | "show" | "rev-parse" | "ls-files" | "blame") => {
                !tokens
                    .iter()
                    .any(|t| *t == "-c" || *t == "--exec" || *t == "--upload-pack")
            }
            Some("branch") => {
                tokens.len() == 2
                    || tokens.iter().skip(2).all(|t| {
                        matches!(
                            *t,
                            "-a" | "--all" | "-r" | "-v" | "--list" | "--show-current"
                        )
                    })
            }
            _ => false,
        },
        _ => false,
    }
}

fn contains_unsafe_shell_operator(cmd: &str) -> bool {
    let mut in_single = false;
    let mut in_double = false;
    let bytes = cmd.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' && !in_double {
            in_single = !in_single;
        } else if b == b'"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            if matches!(b, b'>' | b'<' | b';' | b'`' | b'\n' | b'\r') {
                return true;
            }
            if b == b'&' {
                return true;
            }
            if b == b'|' {
                return true;
            }
            if b == b'$' && bytes.get(i + 1) == Some(&b'(') {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_readonly_vs_mutating_commands() {
        assert!(is_readonly_shell_command("git status"));
        assert!(is_readonly_shell_command("git diff HEAD~1"));
        assert!(is_readonly_shell_command("cargo test --workspace"));
        assert!(is_readonly_shell_command("Get-ChildItem src"));
        assert!(is_readonly_shell_command("Test-Path index.html"));
        assert!(is_readonly_shell_command("node --check app.js"));
        assert!(!is_readonly_shell_command("node -e \"evil()\""));
        assert!(!is_readonly_shell_command("git checkout -b foo"));
        assert!(!is_readonly_shell_command("cargo fmt"));
        assert!(!is_readonly_shell_command("echo hi > out.txt"));
        assert!(!is_readonly_shell_command("ls; rm -rf tmp"));
    }
}
