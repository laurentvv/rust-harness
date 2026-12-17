use anyhow::{Context, Result, bail};
use parking_lot::RwLock;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;
use tokio::sync::Mutex;

/// Recorded file state used for CAS read-before-edit and stale-file guards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileObservation {
    pub sha256: String,
    pub mtime: Option<SystemTime>,
    pub existed: bool,
}

/// Canonicalizes a path cleanly on Windows (case-insensitive lowercase key, stripping `\\?\`).
#[must_use]
pub fn canonical_key(path: &Path) -> PathBuf {
    let resolved = dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    #[cfg(windows)]
    {
        PathBuf::from(resolved.to_string_lossy().to_lowercase())
    }
    #[cfg(not(windows))]
    {
        resolved
    }
}

/// Resolves a user/model-supplied path relative to `workspace`, rejecting path traversal
/// and symlink/dangling-symlink escapes outside `workspace`.
pub fn resolve_workspace_path(workspace: &Path, raw: &str) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Path cannot be empty");
    }
    let ws_canon = dunce::canonicalize(workspace).unwrap_or_else(|_| normalize_lexical(workspace));
    let candidate = Path::new(trimmed);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        ws_canon.join(candidate)
    };

    let target_canon = resolve_with_symlinks(&joined, 0)?;

    let ws_cmp = canonical_key(&ws_canon);
    let target_cmp = canonical_key(&target_canon);
    if !target_cmp.starts_with(&ws_cmp) {
        bail!("Path '{}' escapes workspace '{}'", raw, workspace.display());
    }

    Ok(target_canon)
}

/// Walks path components resolving symlinks (including dangling symlinks) up to 16 hops.
fn resolve_with_symlinks(path: &Path, depth: u8) -> Result<PathBuf> {
    use std::path::Component;
    if depth > 16 {
        bail!("Too many symlink hops while resolving '{}'", path.display());
    }
    let normalized = normalize_lexical(path);
    let mut current = PathBuf::new();
    let comps: Vec<Component<'_>> = normalized.components().collect();
    for (idx, comp) in comps.iter().enumerate() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                current.pop();
            }
            c => current.push(c.as_os_str()),
        }
        if let Ok(meta) = std::fs::symlink_metadata(&current)
            && meta.file_type().is_symlink()
        {
            let link_target = std::fs::read_link(&current)
                .with_context(|| format!("failed to read symlink '{}'", current.display()))?;
            let resolved_link = if link_target.is_absolute() {
                link_target
            } else {
                current
                    .parent()
                    .map(|p| p.join(&link_target))
                    .unwrap_or(link_target)
            };
            let mut remainder = resolved_link;
            for rest in &comps[idx + 1..] {
                remainder.push(rest.as_os_str());
            }
            return resolve_with_symlinks(&remainder, depth + 1);
        }
    }

    if current.exists() {
        Ok(dunce::canonicalize(&current).unwrap_or(current))
    } else {
        let mut ancestor = current.as_path();
        while !ancestor.exists() {
            match ancestor.parent() {
                Some(p) if !p.as_os_str().is_empty() => ancestor = p,
                _ => break,
            }
        }
        if ancestor.exists()
            && let Ok(anc_canon) = dunce::canonicalize(ancestor)
            && let Ok(rel) = current.strip_prefix(ancestor)
        {
            return Ok(anc_canon.join(rel));
        }
        Ok(current)
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            c => out.push(c.as_os_str()),
        }
    }
    out
}

/// Computes SHA-256 hex digest of bytes.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Tracks observed file versions and provides per-canonical-path async mutexes.
#[derive(Debug, Default)]
pub struct FileTracker {
    observations: RwLock<HashMap<PathBuf, FileObservation>>,
    locks: RwLock<HashMap<PathBuf, Arc<Mutex<()>>>>,
}

impl FileTracker {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a per-canonical-path async mutex so parallel edits to different files run concurrently
    /// while edits to the same file serialize safely.
    pub fn lock_for(&self, path: &Path) -> Arc<Mutex<()>> {
        let key = canonical_key(path);
        if let Some(m) = self.locks.read().get(&key) {
            return Arc::clone(m);
        }
        let mut map = self.locks.write();
        Arc::clone(map.entry(key).or_insert_with(|| Arc::new(Mutex::new(()))))
    }

    /// Records the current file bytes/mtime after a `read_file`, `edit_file`, or `write_file`.
    pub fn observe_bytes(&self, path: &Path, bytes: &[u8]) {
        let key = canonical_key(path);
        let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        self.observations.write().insert(
            key,
            FileObservation {
                sha256: sha256_hex(bytes),
                mtime,
                existed: true,
            },
        );
    }

    /// Records that a file was checked and did not exist.
    pub fn observe_absent(&self, path: &Path) {
        let key = canonical_key(path);
        self.observations.write().insert(
            key,
            FileObservation {
                sha256: String::new(),
                mtime: None,
                existed: false,
            },
        );
    }

    /// Returns true if the file has already been read/observed in this session.
    #[must_use]
    pub fn is_observed(&self, path: &Path) -> bool {
        let key = canonical_key(path);
        self.observations.read().contains_key(&key)
    }

    /// Checks whether `edit_file` can safely mutate `path` (CAS read-before-edit & stale-file check).
    pub fn validate_for_edit(&self, path: &Path) -> Result<()> {
        let key = canonical_key(path);
        let obs = self.observations.read().get(&key).cloned().ok_or_else(|| {
            anyhow::anyhow!(
                "FS_NOT_OBSERVED: Read '{}' with `read_file` before editing it.",
                path.display()
            )
        })?;
        if !path.exists() {
            bail!("File '{}' no longer exists on disk.", path.display());
        }
        if !obs.existed {
            bail!(
                "FS_STALE: '{}' was created externally since it was last checked. Call `read_file` first.",
                path.display()
            );
        }
        let current_bytes =
            std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
        let current_hash = sha256_hex(&current_bytes);
        if obs.sha256 != current_hash {
            bail!(
                "FS_STALE: '{}' was modified externally since last read. Call `read_file` again before editing.",
                path.display()
            );
        }
        Ok(())
    }

    /// Checks whether `write_file` can safely create or overwrite `path`.
    pub fn validate_for_write(&self, path: &Path) -> Result<()> {
        if !path.exists() {
            return Ok(());
        }
        let key = canonical_key(path);
        let obs = self
            .observations
            .read()
            .get(&key)
            .cloned()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "FS_NOT_OBSERVED: Existing file '{}' must be read with `read_file` before overwriting.",
                    path.display()
                )
            })?;
        if !obs.existed {
            bail!(
                "FS_STALE: '{}' was created externally since it was last checked.",
                path.display()
            );
        }
        let current_bytes =
            std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
        if sha256_hex(&current_bytes) != obs.sha256 {
            bail!(
                "FS_STALE: '{}' changed on disk since last read. Read it again before overwriting.",
                path.display()
            );
        }
        Ok(())
    }

    /// Clears all recorded observations and per-path locks (e.g., on session switch).
    pub fn clear(&self) {
        self.observations.write().clear();
        self.locks.write().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cas_rejects_unread_and_externally_modified_files() {
        let dir = std::env::temp_dir().join(format!("rh_tracker_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let file = dir.join("test.rs");
        std::fs::write(&file, b"fn a() {}\n").expect("write");

        let tracker = FileTracker::new();
        assert!(tracker.validate_for_edit(&file).is_err());

        tracker.observe_bytes(&file, b"fn a() {}\n");
        assert!(tracker.validate_for_edit(&file).is_ok());

        // External edit invalidates observation.
        std::fs::write(&file, b"fn b() {}\n").expect("overwrite");
        let err = tracker.validate_for_edit(&file).unwrap_err().to_string();
        assert!(err.contains("FS_STALE"));

        // File observed absent then created externally must also be rejected.
        let created = dir.join("late.rs");
        tracker.observe_absent(&created);
        std::fs::write(&created, b"fn late() {}\n").expect("write");
        let err = tracker.validate_for_edit(&created).unwrap_err().to_string();
        assert!(err.contains("FS_STALE"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prevents_workspace_escape() {
        let dir = std::env::temp_dir().join(format!("rh_ws_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        assert!(resolve_workspace_path(&dir, "../outside.txt").is_err());
        assert!(resolve_workspace_path(&dir, "sub/ok.rs").is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
