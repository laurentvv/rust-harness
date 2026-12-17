//! File writes used by the mutating tools.

use anyhow::{Context, Result};
use std::path::Path;

/// Atomically creates or replaces `path` with `bytes` off the async runtime.
///
/// The write goes to a temporary file next to the destination and replaces it in one step, so a
/// crash, a full disk or a killed process can never leave a user file truncated or half-written.
pub(crate) async fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let target = path.to_path_buf();
    let payload = bytes.to_vec();
    tokio::task::spawn_blocking(move || harness_protocol::fsutil::write_atomic(&target, &payload))
        .await
        .context("atomic write task panicked")?
        .with_context(|| format!("failed to write {}", path.display()))
}
