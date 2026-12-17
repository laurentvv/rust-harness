use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Typed lesson entry stored in `.rust-harness/memory/lessons.json` (adapted from `harness2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub cue: String,
    pub lesson: String,
    pub evidence: String,
}

/// Manages `.rust-harness/memory/MEMORY.md` and structured lessons.
pub struct MemoryStore {
    dir: PathBuf,
}

impl MemoryStore {
    #[must_use]
    pub fn new(workspace: &Path) -> Self {
        Self {
            dir: workspace.join(".rust-harness").join("memory"),
        }
    }

    #[must_use]
    pub fn memory_md_path(&self) -> PathBuf {
        self.dir.join("MEMORY.md")
    }

    pub fn load_memory_md(&self) -> String {
        let path = self.memory_md_path();
        std::fs::read_to_string(path).unwrap_or_else(|_| {
            "# Project Memory\n\nRecord durable workspace facts, build commands, and lessons learned here.\n".to_owned()
        })
    }

    pub fn save_memory_md(&self, content: &str) -> Result<()> {
        std::fs::create_dir_all(&self.dir)
            .with_context(|| format!("failed to create {}", self.dir.display()))?;
        atomic_write(&self.memory_md_path(), content.as_bytes())
            .with_context(|| format!("failed to write {}", self.memory_md_path().display()))
    }

    pub fn append_lesson(&self, entry: MemoryEntry) -> Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let json_path = self.dir.join("lessons.json");
        let mut entries: Vec<MemoryEntry> = if json_path.exists() {
            let raw = std::fs::read_to_string(&json_path)?;
            if raw.trim().is_empty() {
                Vec::new()
            } else {
                serde_json::from_str(&raw).with_context(|| {
                    format!(
                        "failed to parse {} (refusing to overwrite corrupted lessons)",
                        json_path.display()
                    )
                })?
            }
        } else {
            Vec::new()
        };
        if !entries
            .iter()
            .any(|e| e.cue == entry.cue && e.lesson == entry.lesson)
        {
            entries.push(entry.clone());
            let json = serde_json::to_string_pretty(&entries)?;
            atomic_write(&json_path, json.as_bytes())?;
            let mut md = self.load_memory_md();
            if !md.ends_with('\n') {
                md.push('\n');
            }
            md.push_str(&format!(
                "- **{}**: {} ({})\n",
                entry.cue, entry.lesson, entry.evidence
            ));
            self.save_memory_md(&md)?;
        }
        Ok(())
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!("tmp.{}", uuid::Uuid::new_v4()));
    std::fs::write(&tmp, bytes)?;
    if let Err(e) = std::fs::rename(&tmp, path) {
        // On Windows, rename fails if target exists; remove-and-rename fallback.
        if path.exists() {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp, path)?;
        } else {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
    }
    Ok(())
}
