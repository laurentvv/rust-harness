use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

/// Assembled system prompt + breakdown token estimates (always-on budget disciplined).
#[derive(Debug, Clone)]
pub struct PromptAssembly {
    pub system_prompt: String,
    pub sections: BTreeMap<String, String>,
    pub system_tokens: usize,
    pub agents_tokens: usize,
    pub memory_tokens: usize,
    pub skills_tokens: usize,
}

/// Tracks SHA-256 section checksums so Node 0 system prompt stays 100% immutable across turns
/// (preserving `llama.cpp` KV-cache prefix) while workspace changes emit `<system-reminder>` deltas.
#[derive(Debug, Default, Clone)]
pub struct SectionTracker {
    checksums: BTreeMap<String, String>,
}

impl SectionTracker {
    pub fn record_initial(&mut self, sections: &BTreeMap<String, String>) {
        self.checksums = sections
            .iter()
            .map(|(k, v)| (k.clone(), hash_short(v)))
            .collect();
    }

    /// Computes delta reminders for any changed/removed sections since turn 0.
    pub fn diff_and_update(&mut self, latest: &BTreeMap<String, String>) -> Option<String> {
        if self.checksums.is_empty() {
            self.record_initial(latest);
            return None;
        }
        let mut diffs = Vec::new();
        for (k, v) in latest {
            let h = hash_short(v);
            match self.checksums.get(k) {
                Some(prev) if prev == &h => {}
                Some(_) => {
                    diffs.push(format!("[Section `{k}` changed on disk]\n{v}"));
                    self.checksums.insert(k.clone(), h);
                }
                None => {
                    diffs.push(format!("[Section `{k}` added]\n{v}"));
                    self.checksums.insert(k.clone(), h);
                }
            }
        }
        let removed: Vec<String> = self
            .checksums
            .keys()
            .filter(|k| !latest.contains_key(*k))
            .cloned()
            .collect();
        for k in removed {
            diffs.push(format!("[Section `{k}` removed]"));
            self.checksums.remove(&k);
        }

        if diffs.is_empty() {
            None
        } else {
            Some(format!(
                "<system-reminder>\n{}\n</system-reminder>",
                diffs.join("\n\n")
            ))
        }
    }
}

/// Builds the compact (<1 000 tokens core) system prompt tailored for Qwen4-35B-A3B.
///
/// Key pépites applied:
/// - Explicit `<model>` identity (Pi: Qwen4 reasons noticeably less without being named)
/// - Terse execution discipline (`a0lite` style)
/// - Always-on character cap on `AGENTS.md` + `MEMORY.md` + advertised skill names (`harness2`)
#[must_use]
pub fn assemble_system_prompt(
    workspace: &Path,
    model_name: &str,
    always_on_max_chars: usize,
) -> PromptAssembly {
    let core = format!(
        "<model>You are powered by the local model `{model_name}` running via llama.cpp.</model>\n\
         <role>You are rust-harness, a precise local software engineering agent operating inside `{}` on Windows. Choose the implementation language and stack that best fit the user's request — do not default to Rust; the Rust-specific guidance below applies only when the project actually is Rust.</role>\n\
         <rules>\n\
         1. Read files with `read_file` before calling `edit_file`, `write_file`, or `apply_patch`.\n\
         2. Prefer targeted `grep` / `glob` / `read_file` over blind shell dumps; batch independent read-only calls together.\n\
         3. Keep edits minimal and idiomatic (in Rust projects, `write_file`/`edit_file` auto-format `.rs` files with `rustfmt` and report exact post-format `total lines`; filter `f64::is_finite()` when parsing floats; support intuitive CLI args such as column header name or 1-based index). Verify with the project's own toolchain — for Rust/Cargo projects: `cargo test` and `cargo clippy --all-targets -- -D warnings` (never run bare `rustc` inside a Cargo project). Before concluding, ensure no temporary test files remain (`git_status`). Note: `shell` runs Windows PowerShell 5.1 (use `;`, never `&&`/`||`, never append `2>&1`, use `` `n `` not `\n`; call `skill_load(name=\"windows-powershell\")` when needed).\n\
         4. Never fabricate file paths, symbol names, or command outputs; report only directly observed results.\n\
         5. When solving multi-step work, call `session_metadata` at the start AND update it live at every step transition (marking each finished step `completed` and the next `in_progress`, never waiting until the end), and give concise, technical replies.\n\
         6. As orchestrator, ALWAYS use delegate_task for any screenshot, desktop or browser operation, web search or documentation lookup (Context7), even for a single file. Never use shell for those tasks. For visual apps delegate launch, interaction and screenshot verification together. Specify read_only=false, target and success criteria. Workers perform their assigned actions directly and report concise findings only.\n\
         7. Task decomposition (`One-Shot` vs `delegate_task`): Except for rule 6, handle 1-2 file fixes, small scripts, or tightly coupled edits directly in one shot (never over-decompose). Use `delegate_task` (isolated fresh-context child session) for rule 6, >=3-file multi-module features (distinct file ownership per task), bulky read-only exploration (`read_only: true`), or isolated verification; pass self-contained briefs with explicit `files` and `verify_command`. For multi-module projects, scaffold the project skeleton first so every subagent verifies cleanly with its own toolchain (e.g. in Rust: `Cargo.toml` + `src/lib.rs` with module stubs, verified with `cargo test`). In `<think>`, plan architecture, module boundaries, and API contracts concisely — never draft full file bodies verbatim inside `<think>` before writing them in tool arguments.\n\
         </rules>",
        workspace.display()
    );

    let mut sections = BTreeMap::new();
    sections.insert("core".to_owned(), core.clone());

    let mut budget_left = always_on_max_chars;

    // 1. Optional AGENTS.md (workspace guidance)
    let agents_path = workspace.join("AGENTS.md");
    let mut agents_text = String::new();
    if agents_path.exists() {
        match std::fs::read_to_string(&agents_path) {
            Ok(raw) => {
                let clipped = clip_chars(&raw, budget_left / 2);
                budget_left = budget_left.saturating_sub(clipped.chars().count());
                if !clipped.is_empty() {
                    agents_text = format!("<workspace-agents>\n{clipped}\n</workspace-agents>");
                    sections.insert("agents".to_owned(), agents_text.clone());
                }
            }
            // Node 0 silently diverging from disk would be invisible: say so.
            Err(e) => tracing::warn!(
                "AGENTS.md exists but could not be read ({}): {e}",
                agents_path.display()
            ),
        }
    }

    // 2. Optional .rust-harness/memory/MEMORY.md
    let mem_path = workspace
        .join(".rust-harness")
        .join("memory")
        .join("MEMORY.md");
    if mem_path.exists()
        && budget_left > 200
        && let Ok(raw) = std::fs::read_to_string(&mem_path)
    {
        let clipped = clip_chars(&raw, budget_left * 70 / 100);
        budget_left = budget_left.saturating_sub(clipped.chars().count());
        if !clipped.is_empty() {
            sections.insert(
                "memory".to_owned(),
                format!("<project-memory>\n{clipped}\n</project-memory>"),
            );
        }
    }

    // 3. Advertise on-demand skills by name only (harness2 budget rule: built-in + workspace)
    let mut names: Vec<String> = harness_tools::tools::meta::BUILTIN_SKILL_NAMES
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    let skills_dir = workspace.join(".rust-harness").join("skills");
    if skills_dir.is_dir()
        && let Ok(entries) = std::fs::read_dir(&skills_dir)
    {
        for entry in entries.flatten() {
            if entry.path().join("SKILL.md").exists() {
                names.push(entry.file_name().to_string_lossy().into_owned());
            }
        }
    }
    names.sort();
    names.dedup();
    let mut skills_text = String::new();
    if !names.is_empty() && budget_left > 40 {
        skills_text = format!(
            "<skills-available>Load on demand via `skill_load`: {}</skills-available>",
            clip_chars(&names.join(", "), budget_left)
        );
        sections.insert("skills".to_owned(), skills_text.clone());
    }

    let mut full = String::new();
    for key in ["core", "agents", "memory", "skills"] {
        if let Some(v) = sections.get(key) {
            if !full.is_empty() {
                full.push_str("\n\n");
            }
            full.push_str(v);
        }
    }

    let memory_tokens = sections
        .get("memory")
        .map_or(0, |text| estimate_tokens(text));
    PromptAssembly {
        system_prompt: full,
        sections,
        system_tokens: estimate_tokens(&core),
        agents_tokens: estimate_tokens(&agents_text),
        memory_tokens,
        skills_tokens: estimate_tokens(&skills_text),
    }
}

/// Fast local token heuristic (`ceil(chars / 3.5)` — conservative for code/Qwen4 BPE).
#[must_use]
pub fn estimate_tokens(text: &str) -> usize {
    let chars = text.chars().count();
    (chars * 10).div_ceil(35)
}

fn clip_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.trim().to_owned();
    }
    let truncated: String = s.chars().take(max_chars).collect();
    format!(
        "{}\n[... truncated for always-on budget ...]",
        truncated.trim_end()
    )
}

fn hash_short(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    h.finalize()[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
