//! Filesystem helpers shared by every crate that writes user files (config, memory,
//! checkpoints, source edits).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Attempts made to move the temporary file over its destination before giving up.
const REPLACE_ATTEMPTS: usize = 5;
const REPLACE_RETRY_DELAY: Duration = Duration::from_millis(25);
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Writes `bytes` to `path` so that the file is never left truncated or half-written: the
/// content goes to a temporary file next to it, is flushed, and then replaces `path` in one
/// step. Missing parent directories are created.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = parent_dir(path);
    std::fs::create_dir_all(&dir)?;
    let tmp = temp_path(&dir, path);
    let written = write_flushed(&tmp, bytes);
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    replace_file(&tmp, path)
}

fn write_flushed(tmp: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = std::fs::File::create(tmp)?;
    file.write_all(bytes)?;
    file.sync_all()
}

/// Moves `source` over `destination` in one step. Windows refuses the replacement while
/// another process holds `destination` open (antivirus, editor, indexer), hence the short
/// retries. The destination is never deleted first: a failure right after that would lose the
/// previous content, which is far worse than failing to save.
pub fn replace_file(source: &Path, destination: &Path) -> std::io::Result<()> {
    let mut last_err = None;
    for attempt in 1..=REPLACE_ATTEMPTS {
        match std::fs::rename(source, destination) {
            Ok(()) => return Ok(()),
            Err(e) if attempt < REPLACE_ATTEMPTS => {
                last_err = Some(e);
                std::thread::sleep(REPLACE_RETRY_DELAY);
            }
            Err(e) => {
                let _ = std::fs::remove_file(source);
                return Err(e);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| std::io::Error::other("replacement failed")))
}

fn parent_dir(path: &Path) -> PathBuf {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf()
}

/// `<dir>/.<name>.rust-harness-<pid>-<counter>.tmp`: same directory as the destination (so the
/// final rename cannot cross volumes), unique per call, hidden from indexers and `git status`
/// noise as much as a stray temporary file can be.
fn temp_path(dir: &Path, destination: &Path) -> PathBuf {
    let name = destination
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(
        ".{name}.rust-harness-{}-{seq}.tmp",
        std::process::id()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_new_and_replaces_existing_file_completely() {
        let dir = std::env::temp_dir().join("rh_fsutil_write_atomic");
        let _ = std::fs::remove_dir_all(&dir);
        let nested = dir.join("a").join("b").join("file.txt");
        write_atomic(&nested, b"first\n").expect("create nested file");
        assert_eq!(std::fs::read(&nested).unwrap(), b"first\n");

        write_atomic(&nested, b"second, longer content\n").expect("replace file");
        assert_eq!(std::fs::read(&nested).unwrap(), b"second, longer content\n");

        // No temporary file is left behind next to the destination.
        let leftovers: Vec<_> = std::fs::read_dir(nested.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".rust-harness-"))
            .collect();
        assert!(leftovers.is_empty(), "stray temp files: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn failure_keeps_the_previous_content() {
        let dir = std::env::temp_dir().join("rh_fsutil_failure");
        let _ = std::fs::remove_dir_all(&dir);
        let target = dir.join("keep.txt");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&target, b"precious\n").unwrap();

        // A destination that is a directory cannot be replaced by a file: the previous
        // content must survive untouched and the temporary file must be cleaned up.
        let dir_target = dir.join("sub");
        std::fs::create_dir_all(&dir_target).unwrap();
        assert!(write_atomic(&dir_target, b"x").is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"precious\n");
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".rust-harness-"))
            .collect();
        assert!(leftovers.is_empty(), "stray temp files: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
