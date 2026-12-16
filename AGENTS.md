# AGENTS.md — `rust-harness`

## Workspace Rules
- **100% Rust** (edition 2024, `rustc 1.100+`). No Node.js, Electron, or GitHub Actions (`.github/workflows/*` is strictly forbidden).
- **Local Verification**: Always run `.\scripts\check.ps1` (`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`) after code edits.
- **egui 0.38 APIs**: `eframe::App` uses `fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame)`. Panels use `egui::Panel::top/bottom/left/right` and `egui::CentralPanel::default()`.
- **KV-Cache Discipline**: Never mutate Node 0's system prompt mid-session; emit dynamic workspace/section changes as trailing `<system-reminder>` user messages. Keep `render_tool_result_content()` deterministic between live execution and replay.
- **Safety & Checkpoints**: Never bypass `FileTracker` CAS read-before-edit checks in `harness-tools`; always record pre/post file snapshots via `CheckpointSink` so 3-way `/rewind` remains atomic.
