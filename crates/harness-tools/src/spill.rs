use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use uuid::Uuid;

/// Result of applying `SpillPolicy` to a tool output string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpillOutcome {
    pub inline_text: String,
    pub spill_path: Option<PathBuf>,
    pub was_spilled: bool,
}

/// Keeps inline tool output bounded on UTF-8 char boundaries while persisting full output on disk.
#[derive(Debug, Clone)]
pub struct SpillPolicy {
    pub max_inline_chars: usize,
    pub spill_dir: PathBuf,
}

impl SpillPolicy {
    #[must_use]
    pub fn new(workspace: &Path, max_inline_chars: usize) -> Self {
        Self {
            max_inline_chars: max_inline_chars.max(1_000),
            spill_dir: workspace.join(".rust-harness").join("spills"),
        }
    }

    /// Truncates `text` cleanly (head + tail) if it exceeds `max_inline_chars` and saves the full
    /// output to `.rust-harness/spills/<uuid>.txt`.
    pub fn apply(&self, tool_name: &str, text: &str) -> Result<SpillOutcome> {
        let total_chars = text.chars().count();
        if total_chars <= self.max_inline_chars {
            return Ok(SpillOutcome {
                inline_text: text.to_owned(),
                spill_path: None,
                was_spilled: false,
            });
        }

        std::fs::create_dir_all(&self.spill_dir)
            .with_context(|| format!("failed to create spill dir {}", self.spill_dir.display()))?;
        prune_artifacts_once(&self.spill_dir);
        let filename = format!("{}-{}.txt", sanitize_name(tool_name), Uuid::new_v4());
        let spill_path = self.spill_dir.join(filename);
        std::fs::write(&spill_path, text)
            .with_context(|| format!("failed to write spill file {}", spill_path.display()))?;

        let head_budget = self.max_inline_chars * 45 / 100;
        let tail_budget = self.max_inline_chars * 45 / 100;

        let head_end_byte = nth_char_byte_idx(text, head_budget);
        let tail_start_byte = rnth_char_byte_idx(text, tail_budget);

        let (head, tail, omitted) = if tail_start_byte <= head_end_byte {
            (text, "", 0)
        } else {
            let omitted_chars = text[head_end_byte..tail_start_byte].chars().count();
            (
                &text[..head_end_byte],
                &text[tail_start_byte..],
                omitted_chars,
            )
        };

        let inline_text = format!(
            "{head}\n\n[... truncated {omitted} chars ({total_chars} total); full output saved to `{}` — use `read_file` with offset/limit or `grep` to inspect ...]\n\n{tail}",
            spill_path.display()
        );

        Ok(SpillOutcome {
            inline_text,
            spill_path: Some(spill_path),
            was_spilled: true,
        })
    }

    /// [`Self::apply`] for an output built after a change has already been committed: if the
    /// full output cannot be saved, the inline excerpt is returned instead of an error, so a
    /// successful edit is never reported as failed over a log file.
    #[must_use]
    pub fn apply_or_inline(&self, tool_name: &str, text: &str) -> SpillOutcome {
        self.apply(tool_name, text).unwrap_or(SpillOutcome {
            inline_text: text.to_owned(),
            spill_path: None,
            was_spilled: false,
        })
    }
}

/// Age at which spilled outputs and screenshots are deleted.
const ARTIFACT_RETENTION: std::time::Duration = std::time::Duration::from_secs(7 * 24 * 60 * 60);

/// Deletes the artifacts older than `ARTIFACT_RETENTION` in `dir`, once per process and
/// directory. Spills and screenshots are only ever added to otherwise.
pub fn prune_artifacts_once(dir: &Path) {
    static PRUNED: std::sync::Mutex<Option<std::collections::HashSet<PathBuf>>> =
        std::sync::Mutex::new(None);
    if !PRUNED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(dir.to_path_buf())
    {
        return;
    }
    let cutoff = std::time::SystemTime::now()
        .checked_sub(ARTIFACT_RETENTION)
        .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let expired = entry
            .metadata()
            .and_then(|m| m.modified())
            .is_ok_and(|modified| modified < cutoff);
        if expired {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn sanitize_name(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn nth_char_byte_idx(s: &str, n: usize) -> usize {
    s.char_indices().nth(n).map_or(s.len(), |(idx, _)| idx)
}

fn rnth_char_byte_idx(s: &str, n: usize) -> usize {
    if n == 0 {
        return s.len();
    }
    s.char_indices().rev().nth(n - 1).map_or(0, |(idx, _)| idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_utf8_boundaries_and_spills_to_disk() {
        let ws = std::env::temp_dir().join(format!("rh_spill_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).expect("mkdir");
        let policy = SpillPolicy::new(&ws, 1_000);
        let text = "é".repeat(1_500);
        let res = policy.apply("shell", &text).expect("spill");
        assert!(res.was_spilled);
        let path = res.spill_path.expect("spill path");
        assert!(path.exists());
        assert_eq!(std::fs::read_to_string(&path).expect("read"), text);
        assert!(res.inline_text.contains("truncated"));
        let _ = std::fs::remove_dir_all(&ws);
    }
}
