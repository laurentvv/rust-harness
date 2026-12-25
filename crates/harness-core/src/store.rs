use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use harness_llama::{ChatMessage, OpenAiFunctionCall, OpenAiToolCall};
use harness_protocol::{
    CheckpointInfo, DiffFileSummary, EventPayload, RewindMode, SessionEvent, SessionInfo, SurfaceOp,
};
use harness_tools::build_unified_diff;
use parking_lot::Mutex;
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use uuid::Uuid;

/// Current SQLite schema version tracked via `PRAGMA user_version`.
const CURRENT_SCHEMA_VERSION: i32 = 2;
/// Maximum sessions returned by [`EventStore::list_sessions`].
const MAX_LIST_SESSIONS: i64 = 200;
/// Maximum checkpoints returned by [`EventStore::list_checkpoints`].
const MAX_LIST_CHECKPOINTS: i64 = 500;

/// SQLite WAL-backed append-only EventStore with surface projection, branching, and 3-way rewind.
pub struct EventStore {
    conn: Mutex<Connection>,
}

impl EventStore {
    /// Opens or creates the SQLite EventStore under `<workspace>/.rust-harness/sessions.db`.
    pub fn open_for_workspace(workspace: &Path) -> Result<Self> {
        let dir = workspace.join(".rust-harness");
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create {}", dir.display()))?;
        // Keep the local database and spill files out of the project's `git status`;
        // `config.toml`, memory and skills stay versionable. Never overwrite a user's file.
        let ignore = dir.join(".gitignore");
        if !ignore.exists() {
            let _ = std::fs::write(&ignore, "/.gitignore\n/sessions.db*\n/spills/\n");
        }
        Self::open_path(&dir.join("sessions.db"))
    }

    /// Opens or creates an EventStore at an explicit path (or `:memory:` in tests).
    pub fn open_path(db_path: &Path) -> Result<Self> {
        let mut conn = Connection::open(db_path)
            .with_context(|| format!("failed to open sqlite {}", db_path.display()))?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;
            PRAGMA busy_timeout = 5000;
            ",
        )
        .context("failed to configure sqlite pragmas")?;
        migrate_schema(&mut conn, db_path)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// Returns the active SQLite `PRAGMA user_version` schema version.
    pub fn schema_version(&self) -> Result<i32> {
        let conn = self.conn.lock();
        Ok(conn.query_row("PRAGMA user_version", [], |r| r.get(0))?)
    }

    /// Creates a new root or branched session.
    pub fn create_session(
        &self,
        workspace: &Path,
        title: &str,
        parent_id: Option<&str>,
    ) -> Result<SessionInfo> {
        let now = Utc::now();
        let id = Uuid::new_v4().to_string();
        let ws = workspace.to_string_lossy().into_owned();
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO sessions (id, parent_id, workspace_path, title, created_at, updated_at, active_leaf_seq)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0)",
            params![id, parent_id, ws, title, now.to_rfc3339(), now.to_rfc3339()],
        )?;
        Ok(SessionInfo {
            id,
            parent_id: parent_id.map(ToOwned::to_owned),
            workspace_path: workspace.to_path_buf(),
            title: title.to_owned(),
            created_at: now,
            updated_at: now,
            active_leaf_seq: 0,
            event_count: 0,
        })
    }

    /// Lists recent sessions for a workspace ordered by newest activity (bounded to [`MAX_LIST_SESSIONS`]).
    pub fn list_sessions(&self, workspace: &Path) -> Result<Vec<SessionInfo>> {
        let ws = workspace.to_string_lossy().into_owned();
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT s.id, s.parent_id, s.workspace_path, s.title, s.created_at, s.updated_at,
                    s.active_leaf_seq, COUNT(e.seq) AS cnt
             FROM sessions s
             LEFT JOIN events e ON e.session_id = s.id
             WHERE s.workspace_path = ?1
             GROUP BY s.id
             ORDER BY s.updated_at DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![ws, MAX_LIST_SESSIONS], |row| {
            let created_str: String = row.get(4)?;
            let updated_str: String = row.get(5)?;
            Ok(SessionInfo {
                id: row.get(0)?,
                parent_id: row.get(1)?,
                workspace_path: PathBuf::from(row.get::<_, String>(2)?),
                title: row.get(3)?,
                created_at: DateTime::parse_from_rfc3339(&created_str)
                    .map(|dt| dt.with_timezone(&Utc))
                    .unwrap_or_else(|_| Utc::now()),
                updated_at: DateTime::parse_from_rfc3339(&updated_str)
                    .map(|dt| dt.with_timezone(&Utc))
                    .unwrap_or_else(|_| Utc::now()),
                active_leaf_seq: row.get(6)?,
                event_count: row.get(7)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    /// Deletes a session by ID.
    pub fn delete_session(&self, session_id: &str) -> Result<()> {
        let conn = self.conn.lock();
        conn.execute("DELETE FROM sessions WHERE id = ?1", params![session_id])?;
        Ok(())
    }

    /// Updates session title.
    pub fn rename_session(&self, session_id: &str, title: &str) -> Result<()> {
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE sessions SET title = ?1, updated_at = ?2 WHERE id = ?3",
            params![title, Utc::now().to_rfc3339(), session_id],
        )?;
        Ok(())
    }

    /// Appends a new event to `session_id` and advances `active_leaf_seq`.
    pub fn append_event(
        &self,
        session_id: &str,
        surface_op: SurfaceOp,
        payload: EventPayload,
    ) -> Result<SessionEvent> {
        let now = Utc::now();
        let conn = self.conn.lock();
        let tx = conn.unchecked_transaction()?;
        let max_seq: Option<i64> = tx
            .query_row(
                "SELECT MAX(seq) FROM events WHERE session_id = ?1",
                params![session_id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        let seq = max_seq.map_or(1, |s| s + 1);
        let leaf: i64 = tx
            .query_row(
                "SELECT active_leaf_seq FROM sessions WHERE id = ?1",
                params![session_id],
                |r| r.get(0),
            )
            .optional()?
            .with_context(|| format!("session {session_id} not found"))?;
        // Tree model: the new event's parent is the current active leaf, not MAX(seq),
        // so a rewind (leaf moved back) starts a fresh branch instead of gluing onto a
        // dead one. Linear histories keep working: their leaf is the max.
        let parent_seq: Option<i64> = if seq == 1 { None } else { Some(leaf) };
        let event_type = payload_kind(&payload);
        let surface_op_json = serde_json::to_string(&surface_op)?;
        let payload_json = serde_json::to_string(&payload)?;

        tx.execute(
            "INSERT INTO events (session_id, seq, parent_seq, timestamp, event_type, surface_op_json, payload_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                session_id,
                seq,
                parent_seq,
                now.to_rfc3339(),
                event_type,
                surface_op_json,
                payload_json
            ],
        )?;
        tx.execute(
            "UPDATE sessions SET active_leaf_seq = ?1, updated_at = ?2 WHERE id = ?3",
            params![seq, now.to_rfc3339(), session_id],
        )?;

        if let EventPayload::AssistantMessage { usage, .. } = &payload {
            let _ = tx.execute(
                "INSERT INTO usage_metrics (session_id, seq, prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens, prompt_tok_s, gen_tok_s, duration_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    session_id,
                    seq,
                    usage.prompt_tokens,
                    usage.cached_tokens,
                    usage.completion_tokens,
                    usage.reasoning_tokens,
                    usage.prompt_tok_s,
                    usage.gen_tok_s,
                    usage.duration_ms as i64
                ],
            );
        }
        tx.commit()?;

        Ok(SessionEvent {
            session_id: session_id.to_owned(),
            seq,
            parent_seq,
            timestamp: now,
            surface_op,
            payload,
        })
    }

    /// Loads all events for `session_id` up to `active_leaf_seq` in sequence order.
    pub fn load_events(&self, session_id: &str) -> Result<Vec<SessionEvent>> {
        let conn = self.conn.lock();
        // A missing session is an error, not "every event ever written": the old fallback
        // returned the whole log past a rewind point whenever this lookup failed.
        let leaf: i64 = conn
            .query_row(
                "SELECT active_leaf_seq FROM sessions WHERE id = ?1",
                params![session_id],
                |r| r.get(0),
            )
            .optional()?
            .with_context(|| format!("session {session_id} not found"))?;

        if leaf <= 0 {
            return Ok(Vec::new());
        }

        // Walk the parent chain in a single recursive CTE (replaces the old 2*N per-row queries):
        // events abandoned by a rewind (leaf moved back) are excluded even though their rows stay.
        let mut stmt = conn.prepare(
            "WITH RECURSIVE chain(seq, parent_seq, timestamp, surface_op_json, payload_json, depth) AS (
                 SELECT seq, parent_seq, timestamp, surface_op_json, payload_json, 0
                 FROM events
                 WHERE session_id = ?1 AND seq = ?2
                 UNION ALL
                 SELECT e.seq, e.parent_seq, e.timestamp, e.surface_op_json, e.payload_json, c.depth + 1
                 FROM events e
                 JOIN chain c ON e.session_id = ?1 AND e.seq = c.parent_seq
                 WHERE c.parent_seq IS NOT NULL AND c.parent_seq > 0 AND e.seq < c.seq
             )
             SELECT seq, parent_seq, timestamp, surface_op_json, payload_json
             FROM chain
             ORDER BY depth DESC",
        )?;

        let rows = stmt.query_map(params![session_id, leaf], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, Option<i64>>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
            ))
        })?;

        let raw_rows = rows.collect::<std::result::Result<Vec<_>, _>>()?;
        if raw_rows.is_empty() {
            bail!("broken parent chain: event {leaf} of session {session_id} missing");
        }
        // If the oldest returned event still points to a positive parent_seq, that ancestor is missing.
        if let Some((_, Some(missing_parent), _, _, _)) = raw_rows.first()
            && *missing_parent > 0
        {
            bail!("broken parent chain: event {missing_parent} of session {session_id} missing");
        }

        let mut out = Vec::with_capacity(raw_rows.len());
        for (seq, parent_seq, ts, op_json, pl_json) in raw_rows {
            let surface_op: SurfaceOp = serde_json::from_str(&op_json).with_context(|| {
                format!("corrupt surface_op for event {seq} of session {session_id}")
            })?;
            let payload: EventPayload = serde_json::from_str(&pl_json).with_context(|| {
                format!("corrupt payload for event {seq} of session {session_id}")
            })?;
            let timestamp = DateTime::parse_from_rfc3339(&ts)
                .map(|dt| dt.with_timezone(&Utc))
                // Deterministic fallback: replay must not depend on the wall clock.
                .unwrap_or_else(|_| DateTime::<Utc>::UNIX_EPOCH);
            out.push(SessionEvent {
                session_id: session_id.to_owned(),
                seq,
                parent_seq,
                timestamp,
                surface_op,
                payload,
            });
        }
        Ok(out)
    }

    /// Moves the active leaf to `seq` (0 = empty history). Later events keep their
    /// rows but fall off the parent chain, so the next `load_events` and the next
    /// append start a fresh branch from `seq` - the storage half of "edit / delete
    /// my message".
    pub fn rewind_to(&self, session_id: &str, seq: i64) -> Result<()> {
        let conn = self.conn.lock();
        if seq != 0 {
            let exists: Option<i64> = conn
                .query_row(
                    "SELECT seq FROM events WHERE session_id = ?1 AND seq = ?2",
                    params![session_id, seq],
                    |r| r.get(0),
                )
                .optional()?;
            if exists.is_none() {
                bail!("event {seq} does not exist in session {session_id}");
            }
        }
        conn.execute(
            "UPDATE sessions SET active_leaf_seq = ?1, updated_at = ?2 WHERE id = ?3",
            params![seq, Utc::now().to_rfc3339(), session_id],
        )?;
        Ok(())
    }

    /// Seq of the current active leaf.
    pub fn active_leaf(&self, session_id: &str) -> Result<i64> {
        let conn = self.conn.lock();
        let leaf: i64 = conn
            .query_row(
                "SELECT active_leaf_seq FROM sessions WHERE id = ?1",
                params![session_id],
                |r| r.get(0),
            )
            .optional()?
            .with_context(|| format!("session {session_id} not found"))?;
        Ok(leaf)
    }

    /// Crash recovery (`ToolCallRecovery` from `deepseek-harness` / `ZCode`):
    /// if a session stopped mid-tool-batch leaving dangling `tool_calls` without matching `ToolResult`s,
    /// appends synthetic interrupted results so history stays valid on cold resume.
    pub fn recover_dangling_tool_calls(&self, session_id: &str) -> Result<usize> {
        let events = self.load_events(session_id)?;
        let active = active_surface_events(&events);
        let mut pending: Vec<(String, String)> = Vec::new();
        let mut resolved = HashSet::new();

        for ev in active {
            match &ev.payload {
                EventPayload::AssistantMessage { tool_calls, .. } => {
                    for tc in tool_calls {
                        pending.push((tc.id.clone(), tc.name.clone()));
                    }
                }
                EventPayload::ToolResult(tr) => {
                    resolved.insert(tr.tool_call_id.clone());
                }
                _ => {}
            }
        }

        let mut recovered = 0usize;
        for (id, name) in pending {
            if !resolved.contains(&id) {
                self.append_event(
                    session_id,
                    SurfaceOp::Append,
                    EventPayload::ToolResult(harness_protocol::ToolResultRecord {
                        tool_call_id: id,
                        tool_name: name,
                        ok: false,
                        content: render_tool_result_content(
                            false,
                            "[TOOL_OUTCOME_UNKNOWN: Previous run was interrupted before this tool completed.]",
                        ),
                        diff_preview: None,
                        spill_path: None,
                        screenshot_path: None,
                        duration_ms: 0,
                    }),
                )?;
                recovered += 1;
            }
        }
        Ok(recovered)
    }

    /// Forks a session from `from_seq` into a brand-new branch session, copying events & checkpoints up to `from_seq`.
    pub fn fork_session(
        &self,
        source_session_id: &str,
        from_seq: i64,
        title: Option<&str>,
    ) -> Result<SessionInfo> {
        let source_events = self.load_events(source_session_id)?;
        let conn = self.conn.lock();
        let tx = conn.unchecked_transaction()?;
        let (ws_path, src_title): (String, String) = tx.query_row(
            "SELECT workspace_path, title FROM sessions WHERE id = ?1",
            params![source_session_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let new_id = Uuid::new_v4().to_string();
        let now = Utc::now();
        let branch_title = title
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("{src_title} (branch @{from_seq})"));

        let mut leaf = 0i64;
        let mut copied_count = 0i64;
        tx.execute(
            "INSERT INTO sessions (id, parent_id, workspace_path, title, created_at, updated_at, active_leaf_seq)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0)",
            params![
                new_id,
                source_session_id,
                ws_path,
                branch_title,
                now.to_rfc3339(),
                now.to_rfc3339()
            ],
        )?;

        // Checkpoint rows are copied first, in `id` order, so the n-th copied row received the
        // n-th new id: that lets the copied `CheckpointCreated` events point at ids that exist
        // in the branch instead of at the source session's rows.
        let copied_ids: Vec<i64> = {
            let mut stmt = tx.prepare(
                "SELECT id FROM checkpoints WHERE session_id = ?1 AND turn_seq <= ?2 ORDER BY id ASC",
            )?;
            let ids = stmt.query_map(params![source_session_id, from_seq], |r| r.get(0))?;
            ids.collect::<std::result::Result<Vec<_>, _>>()?
        };
        let max_id_before: i64 =
            tx.query_row("SELECT COALESCE(MAX(id), 0) FROM checkpoints", [], |r| {
                r.get(0)
            })?;
        tx.execute(
            "INSERT INTO checkpoints (session_id, turn_seq, label, file_path, existed_before, before_content, after_content, created_at)
             SELECT ?1, turn_seq, label, file_path, existed_before, before_content, after_content, created_at
             FROM checkpoints
             WHERE session_id = ?2 AND turn_seq <= ?3
             ORDER BY id ASC",
            params![new_id, source_session_id, from_seq],
        )?;
        let new_ids: Vec<i64> = {
            let mut stmt = tx.prepare(
                "SELECT id FROM checkpoints WHERE session_id = ?1 AND id > ?2 ORDER BY id ASC",
            )?;
            let ids = stmt.query_map(params![new_id, max_id_before], |r| r.get(0))?;
            ids.collect::<std::result::Result<Vec<_>, _>>()?
        };
        let checkpoint_ids: HashMap<i64, i64> = copied_ids.into_iter().zip(new_ids).collect();

        for ev in source_events.into_iter().filter(|e| e.seq <= from_seq) {
            leaf = leaf.max(ev.seq);
            copied_count += 1;
            let payload = match ev.payload {
                EventPayload::CheckpointCreated {
                    checkpoint_id,
                    label,
                    files,
                } => EventPayload::CheckpointCreated {
                    checkpoint_id: checkpoint_ids
                        .get(&checkpoint_id)
                        .copied()
                        .unwrap_or(checkpoint_id),
                    label,
                    files,
                },
                other => other,
            };
            tx.execute(
                "INSERT INTO events (session_id, seq, parent_seq, timestamp, event_type, surface_op_json, payload_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    new_id,
                    ev.seq,
                    ev.parent_seq,
                    ev.timestamp.to_rfc3339(),
                    payload_kind(&payload),
                    serde_json::to_string(&ev.surface_op)?,
                    serde_json::to_string(&payload)?
                ],
            )?;
        }
        tx.execute(
            "UPDATE sessions SET active_leaf_seq = ?1 WHERE id = ?2",
            params![leaf, new_id],
        )?;
        tx.commit()?;

        Ok(SessionInfo {
            id: new_id,
            parent_id: Some(source_session_id.to_owned()),
            workspace_path: PathBuf::from(ws_path),
            title: branch_title,
            created_at: now,
            updated_at: now,
            active_leaf_seq: leaf,
            event_count: copied_count,
        })
    }

    /// Records a file checkpoint snapshot before/after a file-mutating tool.
    #[allow(clippy::too_many_arguments)]
    pub fn record_checkpoint(
        &self,
        session_id: &str,
        turn_seq: i64,
        label: &str,
        file_path: &Path,
        existed_before: bool,
        before_content: Option<&str>,
        after_content: Option<&str>,
    ) -> Result<i64> {
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO checkpoints (session_id, turn_seq, label, file_path, existed_before, before_content, after_content, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                session_id,
                turn_seq,
                label,
                file_path.to_string_lossy().into_owned(),
                i64::from(existed_before),
                before_content,
                after_content,
                now
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// Lists recent checkpoints for a session ordered newest first (bounded to [`MAX_LIST_CHECKPOINTS`]).
    pub fn list_checkpoints(&self, session_id: &str) -> Result<Vec<CheckpointInfo>> {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT id, session_id, turn_seq, label, file_path, created_at
             FROM checkpoints
             WHERE session_id = ?1
             ORDER BY id DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![session_id, MAX_LIST_CHECKPOINTS], |row| {
            let ts: String = row.get(5)?;
            Ok(CheckpointInfo {
                id: row.get(0)?,
                session_id: row.get(1)?,
                turn_seq: row.get(2)?,
                label: row.get(3)?,
                file_paths: vec![PathBuf::from(row.get::<_, String>(4)?)],
                created_at: DateTime::parse_from_rfc3339(&ts)
                    .map(|dt| dt.with_timezone(&Utc))
                    .unwrap_or_else(|_| Utc::now()),
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    /// Computes live per-file diff summaries across the session's checkpoints (first before -> latest after).
    pub fn session_diffs(
        &self,
        session_id: &str,
        workspace: &Path,
    ) -> Result<Vec<DiffFileSummary>> {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT file_path, existed_before, before_content, after_content
             FROM checkpoints
             WHERE session_id = ?1
             ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![session_id], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)? != 0,
                row.get::<_, Option<String>>(2)?,
                row.get::<_, Option<String>>(3)?,
            ))
        })?;

        let mut by_file: BTreeMap<PathBuf, (Option<String>, Option<String>)> = BTreeMap::new();
        for r in rows {
            let (path_str, _existed, before, after) = r?;
            let path = PathBuf::from(path_str);
            by_file
                .entry(path)
                .and_modify(|entry| {
                    entry.1 = after.clone();
                })
                .or_insert((before, after));
        }

        let mut out = Vec::new();
        for (path, (before, recorded_after)) in by_file {
            // Diff against what is on disk now: a revert, a shell command or an external edit
            // changes the file without recording a checkpoint.
            let after = match std::fs::read_to_string(&path) {
                Ok(text) => Some(text),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(_) => recorded_after,
            };
            // Checkpoints hold the exact on-disk text (BOM, CRLF). Diffs are about changed
            // lines, so they are computed and displayed on the LF-normalized form.
            let before = before.as_deref().map(display_text);
            let after = after.as_deref().map(display_text);
            let before_str = before.as_deref().unwrap_or("");
            let after_str = after.as_deref().unwrap_or("");
            if before_str == after_str {
                continue;
            }
            let rel = path
                .strip_prefix(workspace)
                .unwrap_or(&path)
                .to_string_lossy()
                .into_owned();
            let (unified, added, removed) = build_unified_diff(before_str, after_str, &rel);
            out.push(DiffFileSummary {
                path,
                added_lines: added,
                removed_lines: removed,
                unified_diff: unified,
                before_content: before,
                after_content: after,
            });
        }
        Ok(out)
    }

    /// Reverts a single file back to its earliest recorded `before_content` in this session.
    /// Returns `true` when the file was deleted because it did not exist at session start.
    pub fn revert_file_to_session_start(&self, session_id: &str, file_path: &Path) -> Result<bool> {
        let target_str = file_path.to_string_lossy().into_owned();
        let row: Option<(i64, Option<String>)> = {
            let conn = self.conn.lock();
            conn.query_row(
                "SELECT existed_before, before_content FROM checkpoints
                 WHERE session_id = ?1 AND file_path = ?2
                 ORDER BY id ASC LIMIT 1",
                params![session_id, target_str],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?
        };
        let Some((existed_before, before_content)) = row else {
            bail!("No checkpoint found for {}", file_path.display());
        };
        if existed_before != 0 {
            let Some(text) = before_content else {
                bail!(
                    "Checkpoint for '{}' has no before_content snapshot; refusing to restore an empty file over it.",
                    file_path.display()
                );
            };
            harness_protocol::fsutil::write_atomic(file_path, text.as_bytes())?;
            return Ok(false);
        }
        if file_path.exists() {
            std::fs::remove_file(file_path)?;
        }
        Ok(true)
    }

    /// Three-way rewind (ported from ZCode `workspace-checkpoints.ts`):
    /// restores workspace files for all checkpoints >= `checkpoint_id` (newest to oldest)
    /// BEFORE truncating conversation events, so a filesystem error aborts cleanly.
    pub fn rewind(&self, session_id: &str, checkpoint_id: i64, mode: RewindMode) -> Result<i64> {
        let (target_turn_seq, to_restore) = {
            let conn = self.conn.lock();
            let turn_seq: i64 = conn
                .query_row(
                    "SELECT turn_seq FROM checkpoints WHERE id = ?1 AND session_id = ?2",
                    params![checkpoint_id, session_id],
                    |r| r.get(0),
                )
                .context("checkpoint not found")?;
            let mut stmt = conn.prepare(
                "SELECT file_path, existed_before, before_content
                 FROM checkpoints
                 WHERE session_id = ?1 AND id >= ?2
                 ORDER BY id DESC",
            )?;
            let rows = stmt.query_map(params![session_id, checkpoint_id], |r| {
                Ok((
                    PathBuf::from(r.get::<_, String>(0)?),
                    r.get::<_, i64>(1)? != 0,
                    r.get::<_, Option<String>>(2)?,
                ))
            })?;
            let collected = rows.collect::<std::result::Result<Vec<_>, _>>()?;
            (turn_seq, collected)
        };

        if matches!(mode, RewindMode::Workspace | RewindMode::Both) {
            // Each file is restored atomically. The set as a whole cannot be: when a file
            // cannot be written, say exactly which ones were already restored and which were
            // left untouched instead of failing with the workspace in an unexplained mix.
            let mut restored: Vec<String> = Vec::new();
            let mut skipped = Vec::new();
            let mut outcome = Ok(());
            for (path, existed_before, before_content) in &to_restore {
                let step =
                    restore_checkpoint_file(path, *existed_before, before_content.as_deref());
                match step {
                    Ok(()) => restored.push(path.display().to_string()),
                    Err(e) => {
                        skipped.extend(
                            to_restore
                                .iter()
                                .skip(restored.len())
                                .map(|(p, _, _)| p.display().to_string()),
                        );
                        outcome = Err(e);
                        break;
                    }
                }
            }
            if let Err(e) = outcome {
                bail!(
                    "Rewind aborted, nothing was truncated in the conversation. Already restored: [{}]. Left untouched: [{}]. Cause: {e}",
                    restored.join(", "),
                    skipped.join(", ")
                );
            }
        }

        let conn = self.conn.lock();
        let tx = conn.unchecked_transaction()?;
        if matches!(mode, RewindMode::Workspace | RewindMode::Both) {
            tx.execute(
                "DELETE FROM checkpoints WHERE session_id = ?1 AND id >= ?2",
                params![session_id, checkpoint_id],
            )?;
        }

        if matches!(mode, RewindMode::Conversation | RewindMode::Both) {
            let rewind_seq = (target_turn_seq - 1).max(0);
            tx.execute(
                "DELETE FROM events WHERE session_id = ?1 AND seq > ?2",
                params![session_id, rewind_seq],
            )?;
            tx.execute(
                "DELETE FROM checkpoints WHERE session_id = ?1 AND turn_seq > ?2",
                params![session_id, rewind_seq],
            )?;
            tx.execute(
                "UPDATE sessions SET active_leaf_seq = ?1, updated_at = ?2 WHERE id = ?3",
                params![rewind_seq, Utc::now().to_rfc3339(), session_id],
            )?;
            tx.commit()?;
            return Ok(rewind_seq);
        }

        tx.commit()?;
        Ok(target_turn_seq)
    }

    /// Projects the append-only event log into deterministic `ChatMessage` history for `llama-server`.
    ///
    /// Guarantees byte-identical rendering across turns so the `llama.cpp` KV-cache prefix stays warm.
    #[must_use]
    pub fn derive_messages(
        events: &[SessionEvent],
        system_prompt: &str,
        clear_tool_results_before_idx: Option<usize>,
        prune_old_reasoning_turns: Option<usize>,
    ) -> Vec<ChatMessage> {
        let active_events = active_surface_events(events);

        let mut msgs = Vec::with_capacity(active_events.len() + 1);
        msgs.push(ChatMessage {
            role: "system".to_owned(),
            content: Some(system_prompt.to_owned()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        });

        let mut tool_result_positions = Vec::new();
        let mut assistant_positions = Vec::new();
        let mut emitted_tool_call_ids: HashSet<String> = HashSet::new();

        for ev in active_events {
            match &ev.payload {
                EventPayload::UserMessage { text, .. } => {
                    msgs.push(ChatMessage {
                        role: "user".to_owned(),
                        content: Some(text.clone()),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                }
                EventPayload::CompactionSummary {
                    summary,
                    read_files,
                    modified_files,
                } => {
                    let mut body =
                        format!("<compaction-summary>\n{summary}\n</compaction-summary>");
                    if !read_files.is_empty() || !modified_files.is_empty() {
                        body.push_str(&format!(
                            "\nRead files: {}\nModified files: {}",
                            read_files.join(", "),
                            modified_files.join(", ")
                        ));
                    }
                    msgs.push(ChatMessage {
                        role: "user".to_owned(),
                        content: Some(body),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                }
                EventPayload::AssistantMessage {
                    reasoning,
                    content,
                    tool_calls,
                    ..
                } => {
                    let tc_wire = if tool_calls.is_empty() {
                        None
                    } else {
                        for tc in tool_calls {
                            emitted_tool_call_ids.insert(tc.id.clone());
                        }
                        Some(
                            tool_calls
                                .iter()
                                .map(|tc| OpenAiToolCall {
                                    id: tc.id.clone(),
                                    kind: "function".to_owned(),
                                    function: OpenAiFunctionCall {
                                        name: tc.name.clone(),
                                        arguments: tc.raw_arguments.clone().unwrap_or_else(|| {
                                            serde_json::to_string(&tc.arguments)
                                                .unwrap_or_else(|_| "{}".to_owned())
                                        }),
                                    },
                                })
                                .collect(),
                        )
                    };
                    assistant_positions.push(msgs.len());
                    msgs.push(ChatMessage {
                        role: "assistant".to_owned(),
                        content: if content.is_empty() && !tool_calls.is_empty() {
                            None
                        } else {
                            Some(content.clone())
                        },
                        reasoning_content: if reasoning.is_empty() {
                            None
                        } else {
                            Some(reasoning.clone())
                        },
                        tool_calls: tc_wire,
                        tool_call_id: None,
                    });
                }
                EventPayload::ToolResult(tr) => {
                    if !emitted_tool_call_ids.contains(&tr.tool_call_id) {
                        continue;
                    }
                    tool_result_positions.push(msgs.len());
                    msgs.push(ChatMessage {
                        role: "tool".to_owned(),
                        content: Some(tr.content.clone()),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: Some(tr.tool_call_id.clone()),
                    });
                }
                EventPayload::GuardTriggered { .. }
                | EventPayload::CompactionPrune { .. }
                | EventPayload::CheckpointCreated { .. }
                | EventPayload::ApprovalAsked { .. }
                | EventPayload::ApprovalDecided { .. }
                | EventPayload::GoalStatus { .. }
                | EventPayload::SystemNote { .. } => {}
            }
        }

        // Apply Tier-1 Microcompact in projection only (keeps full tool outputs intact in SQLite).
        if let Some(keep_recent_groups) = clear_tool_results_before_idx {
            let cutoff = tool_result_positions
                .len()
                .saturating_sub(keep_recent_groups);
            for &pos in &tool_result_positions[..cutoff] {
                if let Some(msg) = msgs.get_mut(pos) {
                    msg.content = Some("[Old tool result content cleared]".to_owned());
                }
            }
        }

        if let Some(keep_reasoning_turns) = prune_old_reasoning_turns {
            let cutoff = assistant_positions
                .len()
                .saturating_sub(keep_reasoning_turns);
            for &pos in &assistant_positions[..cutoff] {
                if let Some(msg) = msgs.get_mut(pos) {
                    msg.reasoning_content = None;
                }
            }
        }

        msgs
    }
}

/// Applies forward-only transactional SQLite schema migrations tracked by `PRAGMA user_version`.
///
/// Before upgrading an already-populated on-disk database, writes a WAL-consistent snapshot
/// (`<db>.bak-v<from>`) via `VACUUM INTO` so recovery is possible if a migration ever fails.
fn migrate_schema(conn: &mut Connection, db_path: &Path) -> Result<()> {
    let current: i32 = conn
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .context("failed to read sqlite user_version")?;
    if current > CURRENT_SCHEMA_VERSION {
        bail!(
            "sessions database schema version {current} is newer than supported version {CURRENT_SCHEMA_VERSION}; upgrade rust-harness before opening {}",
            db_path.display()
        );
    }
    if current == CURRENT_SCHEMA_VERSION {
        return Ok(());
    }

    let existing_tables: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
        [],
        |r| r.get(0),
    )?;
    if existing_tables > 0 && db_path != Path::new(":memory:") {
        backup_before_migration(conn, db_path, current)?;
    }

    let tx = conn
        .transaction()
        .context("failed to start schema migration transaction")?;

    if current < 1 {
        tx.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                parent_id TEXT,
                workspace_path TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                active_leaf_seq INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS events (
                session_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                parent_seq INTEGER,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                surface_op_json TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (session_id, seq),
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS checkpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                turn_seq INTEGER NOT NULL,
                label TEXT NOT NULL,
                file_path TEXT NOT NULL,
                existed_before INTEGER NOT NULL,
                before_content TEXT,
                after_content TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS usage_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                cached_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                reasoning_tokens INTEGER NOT NULL,
                prompt_tok_s REAL,
                gen_tok_s REAL,
                duration_ms INTEGER NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );
            ",
        )
        .context("failed to apply sqlite schema v1")?;
    }

    if current < 2 {
        tx.execute_batch(
            "
            CREATE INDEX IF NOT EXISTS idx_sessions_workspace_updated
                ON sessions (workspace_path, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_checkpoints_session_id
                ON checkpoints (session_id, id);
            ",
        )
        .context("failed to apply sqlite schema v2")?;
    }

    tx.pragma_update(None, "user_version", CURRENT_SCHEMA_VERSION)
        .context("failed to update sqlite user_version")?;
    tx.commit()
        .context("failed to commit sqlite schema migration")?;
    Ok(())
}

/// Writes a consistent snapshot of `conn` (including WAL frames) next to `db_path` before a
/// schema migration runs. Keeps any existing backup for the same source version intact.
fn backup_before_migration(conn: &Connection, db_path: &Path, from_version: i32) -> Result<()> {
    let mut name = db_path
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("sessions.db"))
        .to_os_string();
    name.push(format!(".bak-v{from_version}"));
    let backup_path = db_path.with_file_name(name);
    if backup_path.exists() {
        return Ok(());
    }
    conn.execute("VACUUM INTO ?1", params![backup_path.to_string_lossy()])
        .with_context(|| {
            format!(
                "failed to create pre-migration sqlite backup at {}",
                backup_path.display()
            )
        })?;
    Ok(())
}

/// Returns the active event slice after applying the latest partial-prefix or full `SurfaceOp::Replace`.
#[must_use]
pub fn active_surface_events(events: &[SessionEvent]) -> Vec<&SessionEvent> {
    let Some((rep_idx, end_seq)) = events.iter().enumerate().rev().find_map(|(idx, e)| {
        if let SurfaceOp::Replace { end_seq, .. } = e.surface_op {
            Some((idx, end_seq))
        } else {
            None
        }
    }) else {
        return events.iter().collect();
    };

    let mut out = Vec::with_capacity(events.len());
    out.push(&events[rep_idx]);
    for (idx, ev) in events.iter().enumerate() {
        if idx != rep_idx && !matches!(ev.surface_op, SurfaceOp::Replace { .. }) && ev.seq > end_seq
        {
            out.push(ev);
        }
    }
    out
}

/// Checkpoint text as shown in diff views: BOM stripped, every line ending turned into `\n`.
/// A byte-order mark or a `\r` in a line would otherwise show up as noise in every line.
fn display_text(on_disk: &str) -> String {
    let (_, _, lf) = harness_tools::edit_matchers::decode_preserve_format(on_disk.as_bytes())
        .unwrap_or((false, false, on_disk.to_owned()));
    lf
}

/// Puts one file back to its checkpointed state (`existed_before == false`: it did not exist
/// and must be removed). The write is atomic, so a failure never leaves a half-restored file.
fn restore_checkpoint_file(
    path: &Path,
    existed_before: bool,
    before_content: Option<&str>,
) -> Result<()> {
    if existed_before {
        let Some(content) = before_content else {
            bail!(
                "checkpoint for '{}' is missing before_content snapshot; aborting rewind to prevent data loss",
                path.display()
            );
        };
        harness_protocol::fsutil::write_atomic(path, content.as_bytes())
            .with_context(|| format!("failed to restore {}", path.display()))
    } else if path.exists() {
        std::fs::remove_file(path).with_context(|| format!("failed to remove {}", path.display()))
    } else {
        Ok(())
    }
}

/// Canonical deterministic tool-result serializer shared between live runs and replay
/// (OpenFox KV-cache preservation invariant).
#[must_use]
pub fn render_tool_result_content(ok: bool, raw_output: &str) -> String {
    let cleaned = strip_ansi(raw_output);
    if ok || cleaned.starts_with("ERROR:") {
        cleaned
    } else {
        format!("ERROR: {cleaned}")
    }
}

fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for nc in chars.by_ref() {
                        if ('@'..='~').contains(&nc) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    // OSC sequence (e.g. rustc/cargo hyperlinks): terminated by BEL (\x07) or ST (\x1b\\).
                    chars.next();
                    while let Some(nc) = chars.next() {
                        if nc == '\x07' {
                            break;
                        }
                        if nc == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                _ => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn payload_kind(p: &EventPayload) -> &'static str {
    match p {
        EventPayload::UserMessage { .. } => "user_message",
        EventPayload::AssistantMessage { .. } => "assistant_message",
        EventPayload::ToolResult(_) => "tool_result",
        EventPayload::CompactionPrune { .. } => "compaction_prune",
        EventPayload::CompactionSummary { .. } => "compaction_summary",
        EventPayload::CheckpointCreated { .. } => "checkpoint_created",
        EventPayload::ApprovalAsked { .. } => "approval_asked",
        EventPayload::ApprovalDecided { .. } => "approval_decided",
        EventPayload::GuardTriggered { .. } => "guard_triggered",
        EventPayload::GoalStatus { .. } => "goal_status",
        EventPayload::SystemNote { .. } => "system_note",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use harness_protocol::{FinishReason, TokenUsage};

    #[test]
    fn revert_of_a_created_file_deletes_it_and_clears_its_diff() {
        let ws = std::env::temp_dir().join(format!("rh_store_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let file = ws.join("new.rs");
        std::fs::write(&file, "fn a() {}\n").unwrap();

        let store = EventStore::open_for_workspace(&ws).unwrap();
        let sess = store.create_session(&ws, "Main", None).unwrap();
        store
            .record_checkpoint(
                &sess.id,
                1,
                "write new.rs",
                &file,
                false,
                None,
                Some("fn a() {}\n"),
            )
            .unwrap();
        assert_eq!(store.session_diffs(&sess.id, &ws).unwrap().len(), 1);

        assert!(store.revert_file_to_session_start(&sess.id, &file).unwrap());
        assert!(!file.exists());
        assert!(store.session_diffs(&sess.id, &ws).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn event_store_roundtrip_fork_and_3way_rewind() {
        let ws = std::env::temp_dir().join(format!("rh_store_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let file = ws.join("app.rs");
        std::fs::write(&file, "v1").unwrap();

        let store = EventStore::open_for_workspace(&ws).unwrap();
        let sess = store.create_session(&ws, "Main", None).unwrap();

        let e1 = store
            .append_event(
                &sess.id,
                SurfaceOp::Append,
                EventPayload::UserMessage {
                    text: "change to v2".to_owned(),
                    hidden: false,
                },
            )
            .unwrap();
        let cp1 = store
            .record_checkpoint(
                &sess.id,
                e1.seq,
                "edit app.rs",
                &file,
                true,
                Some("v1"),
                Some("v2"),
            )
            .unwrap();
        std::fs::write(&file, "v2").unwrap();

        store
            .append_event(
                &sess.id,
                SurfaceOp::Append,
                EventPayload::AssistantMessage {
                    reasoning: String::new(),
                    content: "done".to_owned(),
                    tool_calls: Vec::new(),
                    finish_reason: FinishReason::Stop,
                    usage: TokenUsage::default(),
                },
            )
            .unwrap();

        // Fork at e1.seq
        let branch = store
            .fork_session(&sess.id, e1.seq, Some("Branch 1"))
            .unwrap();
        assert_eq!(store.load_events(&branch.id).unwrap().len(), 1);

        // Rewind Both -> restores "v1" on disk and truncates conversation back before e1
        store.rewind(&sess.id, cp1, RewindMode::Both).unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "v1");
        assert!(store.load_events(&sess.id).unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn rewind_to_and_append_starts_a_fresh_branch() {
        let ws = std::env::temp_dir().join(format!("rh_store_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let store = EventStore::open_for_workspace(&ws).unwrap();
        let sess = store.create_session(&ws, "Edit test", None).unwrap();

        let mk_user = |t: &str| EventPayload::UserMessage {
            text: t.to_owned(),
            hidden: false,
        };
        let mk_asst = || EventPayload::AssistantMessage {
            reasoning: String::new(),
            content: "ok".to_owned(),
            tool_calls: Vec::new(),
            finish_reason: FinishReason::Stop,
            usage: TokenUsage::default(),
        };
        let e1 = store
            .append_event(&sess.id, SurfaceOp::Append, mk_user("v1 request"))
            .unwrap();
        store
            .append_event(&sess.id, SurfaceOp::Append, mk_asst())
            .unwrap();

        // Edit the last user message: rewind to its parent, append the edited text.
        store
            .rewind_to(&sess.id, e1.parent_seq.unwrap_or(0))
            .unwrap();
        store
            .append_event(&sess.id, SurfaceOp::Append, mk_user("v1 request EDITED"))
            .unwrap();

        let events = store.load_events(&sess.id).unwrap();
        let texts: Vec<&str> = events
            .iter()
            .filter_map(|e| match &e.payload {
                EventPayload::UserMessage { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(texts, ["v1 request EDITED"]);
        // The dead branch (old assistant answer) must not leak back in.
        assert_eq!(events.len(), 1);

        // Delete variant: rewind to the parent and stop - empty history.
        let leaf = store.active_leaf(&sess.id).unwrap();
        let parent = store
            .load_events(&sess.id)
            .unwrap()
            .pop()
            .and_then(|e| e.parent_seq)
            .unwrap_or(0);
        store.rewind_to(&sess.id, parent).unwrap();
        assert!(store.load_events(&sess.id).unwrap().is_empty());
        assert_eq!(store.active_leaf(&sess.id).unwrap(), parent - leaf + leaf);
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn crash_recovery_closes_dangling_tool_calls() {
        let ws = std::env::temp_dir().join(format!("rh_rec_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let store = EventStore::open_for_workspace(&ws).unwrap();
        let sess = store.create_session(&ws, "Crash", None).unwrap();
        store
            .append_event(
                &sess.id,
                SurfaceOp::Append,
                EventPayload::AssistantMessage {
                    reasoning: String::new(),
                    content: String::new(),
                    tool_calls: vec![harness_protocol::ToolCallRecord {
                        id: "tc_1".to_owned(),
                        name: "shell".to_owned(),
                        arguments: serde_json::json!({"command":"cargo test"}),
                        raw_arguments: None,
                    }],
                    finish_reason: FinishReason::ToolCalls,
                    usage: TokenUsage::default(),
                },
            )
            .unwrap();

        let fixed = store.recover_dangling_tool_calls(&sess.id).unwrap();
        assert_eq!(fixed, 1);
        assert_eq!(store.recover_dangling_tool_calls(&sess.id).unwrap(), 0);
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn rewind_restores_files_byte_for_byte() {
        let ws = std::env::temp_dir().join(format!("rh_store_bytes_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let file = ws.join("windows.txt");
        let original = "\u{FEFF}first\r\nsecond\r\n";
        std::fs::write(&file, original).unwrap();

        let store = EventStore::open_for_workspace(&ws).unwrap();
        let sess = store.create_session(&ws, "Main", None).unwrap();
        let ev = store
            .append_event(
                &sess.id,
                SurfaceOp::Append,
                EventPayload::UserMessage {
                    text: "edit".to_owned(),
                    hidden: false,
                },
            )
            .unwrap();
        let cp = store
            .record_checkpoint(
                &sess.id,
                ev.seq,
                "edit windows.txt",
                &file,
                true,
                Some(original),
                Some("\u{FEFF}first\r\nSECOND\r\n"),
            )
            .unwrap();
        std::fs::write(&file, "\u{FEFF}first\r\nSECOND\r\n").unwrap();

        // Diff views work on normalized text and never show the BOM or the `\r`.
        let diffs = store.session_diffs(&sess.id, &ws).unwrap();
        assert_eq!(diffs.len(), 1);
        assert!(
            !diffs[0].unified_diff.contains('\r'),
            "{:.?}",
            diffs[0].unified_diff
        );
        assert!(!diffs[0].unified_diff.contains('\u{FEFF}'));
        assert_eq!(diffs[0].removed_lines, 1);
        assert_eq!(diffs[0].added_lines, 1);

        store.rewind(&sess.id, cp, RewindMode::Workspace).unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), original);
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn forked_checkpoint_events_point_at_the_branch_checkpoints() {
        let ws = std::env::temp_dir().join(format!("rh_store_fork_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let store = EventStore::open_for_workspace(&ws).unwrap();
        let sess = store.create_session(&ws, "Main", None).unwrap();
        let ev = store
            .append_event(
                &sess.id,
                SurfaceOp::Append,
                EventPayload::UserMessage {
                    text: "edit".to_owned(),
                    hidden: false,
                },
            )
            .unwrap();
        let cp = store
            .record_checkpoint(
                &sess.id,
                ev.seq,
                "edit a.txt",
                &ws.join("a.txt"),
                true,
                Some("a"),
                Some("b"),
            )
            .unwrap();
        store
            .append_event(
                &sess.id,
                SurfaceOp::MetadataOnly,
                EventPayload::CheckpointCreated {
                    checkpoint_id: cp,
                    label: "edit a.txt".to_owned(),
                    files: vec![ws.join("a.txt")],
                },
            )
            .unwrap();

        let branch = store.fork_session(&sess.id, 2, Some("Branch")).unwrap();
        let branch_checkpoints: Vec<i64> = store
            .list_checkpoints(&branch.id)
            .unwrap()
            .into_iter()
            .map(|c| c.id)
            .collect();
        let referenced = store
            .load_events(&branch.id)
            .unwrap()
            .into_iter()
            .filter_map(|e| match e.payload {
                EventPayload::CheckpointCreated { checkpoint_id, .. } => Some(checkpoint_id),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(referenced, branch_checkpoints);
        assert_ne!(referenced, vec![cp]);
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn loading_an_unknown_session_is_an_error() {
        let ws = std::env::temp_dir().join(format!("rh_store_missing_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let store = EventStore::open_for_workspace(&ws).unwrap();
        assert!(store.load_events("does-not-exist").is_err());
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn schema_migration_backs_up_legacy_db_and_rejects_future_version() {
        let ws = std::env::temp_dir().join(format!("rh_store_mig_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let db_path = ws.join("sessions.db");

        // Create a legacy v0 database with one session and one event.
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "
                CREATE TABLE sessions (
                    id TEXT PRIMARY KEY,
                    parent_id TEXT,
                    workspace_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    active_leaf_seq INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE events (
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    parent_seq INTEGER,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    surface_op_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (session_id, seq)
                );
                CREATE TABLE checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn_seq INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    existed_before INTEGER NOT NULL,
                    before_content TEXT,
                    after_content TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE usage_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    cached_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    reasoning_tokens INTEGER NOT NULL,
                    prompt_tok_s REAL,
                    gen_tok_s REAL,
                    duration_ms INTEGER NOT NULL
                );
                ",
            )
            .unwrap();
            let now = Utc::now().to_rfc3339();
            conn.execute(
                "INSERT INTO sessions VALUES ('s1', NULL, ?1, 'Legacy', ?2, ?2, 1)",
                params![ws.to_string_lossy().into_owned(), now],
            )
            .unwrap();
            let op_json = serde_json::to_string(&SurfaceOp::Append).unwrap();
            let pl_json = serde_json::to_string(&EventPayload::UserMessage {
                text: "hello legacy".to_owned(),
                hidden: false,
            })
            .unwrap();
            conn.execute(
                "INSERT INTO events VALUES ('s1', 1, NULL, ?1, 'user_message', ?2, ?3)",
                params![now, op_json, pl_json],
            )
            .unwrap();
        }

        // Opening upgrades to CURRENT_SCHEMA_VERSION, preserves data, and leaves a v0 backup.
        let store = EventStore::open_path(&db_path).unwrap();
        assert_eq!(store.schema_version().unwrap(), CURRENT_SCHEMA_VERSION);
        let events = store.load_events("s1").unwrap();
        assert_eq!(events.len(), 1);
        let backup = ws.join("sessions.db.bak-v0");
        assert!(
            backup.exists(),
            "expected pre-migration backup at {backup:?}"
        );
        drop(store);

        // A database written by a newer schema version must fail fast instead of corrupting data.
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.pragma_update(None, "user_version", CURRENT_SCHEMA_VERSION + 10)
                .unwrap();
        }
        let err = EventStore::open_path(&db_path)
            .err()
            .expect("future schema must be rejected");
        assert!(
            err.to_string().contains("newer than supported"),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn load_events_detects_broken_parent_chain() {
        let ws = std::env::temp_dir().join(format!("rh_store_broken_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&ws).unwrap();
        let db_path = ws.join("sessions.db");
        let store = EventStore::open_path(&db_path).unwrap();
        let sess = store.create_session(&ws, "Broken", None).unwrap();
        store
            .append_event(
                &sess.id,
                SurfaceOp::Append,
                EventPayload::UserMessage {
                    text: "first".to_owned(),
                    hidden: false,
                },
            )
            .unwrap();
        store
            .append_event(
                &sess.id,
                SurfaceOp::Append,
                EventPayload::UserMessage {
                    text: "second".to_owned(),
                    hidden: false,
                },
            )
            .unwrap();
        // Delete event 1 so event 2's parent_seq points at a missing row.
        {
            let conn = store.conn.lock();
            conn.execute(
                "DELETE FROM events WHERE session_id = ?1 AND seq = 1",
                params![sess.id],
            )
            .unwrap();
        }
        let err = store
            .load_events(&sess.id)
            .expect_err("broken parent chain must error");
        assert!(
            err.to_string().contains("broken parent chain"),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }
}
