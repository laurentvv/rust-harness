<p align="center">
  <img src="assets/banner.png" alt="rust-harness banner" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-Edition_2024_(1.100+)-orange?logo=rust" alt="Rust Edition 2024" />
  <img src="https://img.shields.io/badge/UI-egui_0.38_wgpu-58A6FF" alt="egui 0.38 wgpu" />
  <img src="https://img.shields.io/badge/Inference-llama.cpp_Local--Only-3FB950" alt="llama.cpp Local-Only" />
  <img src="https://img.shields.io/badge/Runtime-Zero_Node.js_/_Electron-A371F7" alt="Zero Node.js or Electron" />
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" />
</p>

# rust-harness

A **100% Rust, native** desktop and CLI local AI coding agent (`eframe` / `egui` 0.38, defaulting to CPU software rendering via DX12 WARP so 100% of GPU VRAM stays dedicated to inference and the UI is immune to Vulkan TDRs; pass `--gpu` to enable hardware UI rendering; under WARP every frame costs CPU across the whole thread pool, so the UI only repaints on real changes, caps engine-driven repaints at ~4/s and replaces spinners/pulses with static indicators), purpose-built for **local-only inference** with **`llama-server`** (`llama.cpp`) and **`Qwen4-35B-A3B-Uncensored`** (GGUF MoE).

No cloud API keys, no telemetry, no Node.js, no Electron, no Python runtime, and no GitHub Actions — the entire IDE experience, agent loop, toolset, SQLite WAL store, and `llama-server` lifecycle compile into a single native binary (`rust-harness.exe`).

<p align="center">
  <img src="assets/ui-screenshot.png" alt="rust-harness Desktop UI" width="100%" />
</p>

---

## Key Features

- **KV-Cache-First Architecture (`f_keep` ≈ 100%)**:
  - Immutable Node 0 system prompt verified by checksums (`AGENTS.md`, skills, and dynamic state changes append cleanly as trailing `<system-reminder>` messages).
  - Deterministic `render_tool_result_content()` between live execution and SQLite replay.
  - **2-Tier KV-Safe Auto-Compaction**: idle-time Tier-1 Microcompact (`idle_microcompact_mins`) keeps hot sessions at 98–100% prefix reuse (llama.cpp prompt caching; `--cache-reuse 256` is also passed, but llama-server disables it with a warning on contexts that cannot shift KV, such as the default Qwen model), while Tier-2 Full Auto-Compact triggers at 86% context with `SurfaceOp::Replace` range preservation, `keep_recent_tokens` recent-tail retention, circuit breaker, and deterministic overflow recovery.
  - Real-time KV prefill progress bar parsed straight from `llama-server` timing logs (`prompt processing` tokens/s & %).
- **Obsidian GPU-Native IDE (`egui` 0.38 `wgpu`)**:
  - Multi-turn streaming timeline with collapsible `<think>` reasoning blocks, live diff cards, capped scrollable approval cards, sticky approval alert, `Ctrl+K` command & session palette (`↑`/`↓`/`Enter`), `@file` autocomplete, and `/` slash commands.
  - Left sidebar (async non-blocking `Files` indexer excluding build folders, branchable `Sessions`, 3-way `Checkpoints` — restore Files / Conversation / Both).
  - Right inspector (`Diffs` with cached `syntect` unified & side-by-side views, exact `llama.cpp` `Context` token breakdown with 75%/86% markers & compaction controls, live `Logs`, `/goal` `Tasks & Memory` editor).
- **Native Rust Toolset (Zero External Dependencies)**:
  - `read_file` (line numbers, offset/limit, binary detection, SHA-256 tracking)
  - `edit_file` (`FileTracker` CAS read-before-edit guard, canonical path locking, BOM/CRLF preservation, 8-strategy cascading matcher including Levenshtein `block_anchor`, in-memory `rustfmt --edition 2024` auto-formatting on `.rs` files, exact post-format total line count reporting)
  - `write_file` & `apply_patch` (`*** Begin Patch` / `*** End Patch`, atomic multi-file pre-validation & sorted locks, atomic checkpoints, in-memory `rustfmt` auto-formatting, exact total line count reporting)
  - `grep` & `glob` (native ripgrep stack: `ignore` + `grep-searcher` + `grep-regex` + `globset`)
  - `shell` (Windows PowerShell 5.1 hardened with `$ErrorActionPreference = 'Continue'`, separate stdout/stderr capture, `NativeCommandError` diagnostics, secret-env sanitization, Win32 Job Objects, `background: true`, UTF-8 `SpillPolicy`, hardened read-only allowlist)
  - `git_status`, `git_diff`, `session_metadata` (todos & acceptance criteria), `skill_load` (workspace `.rust-harness/skills/` + built-in skills such as `windows-powershell`), `delegate_task` (orchestrator-to-worker sequential delegation into isolated fresh-context child sessions with one-shot vs. decomposition discipline)
  - **Project-Trusted External Hooks**: configurable `pre_tool_use` / `post_tool_use` hooks in `.rust-harness/config.toml` (gated by SHA-256 project trust, with strict timeouts and secret-env scrubbing).
- **Local Reliability & Safety Guards**:
  - Streaming `flate2` zlib repetition-loop detector
  - Mid-stream preflight abort on unread `edit_file` / `write_file`
  - Auto-retry on malformed XML/DSML tool calls (`<!DSML!>`, `<functioncall>`), `llama-server` HTTP 500 malformed tool-call JSON exceptions, + holdback `<tool_call>` tag parser
  - Repeated `(tool, canonical_args, sha256(result))` anomaly breaker: `<system-reminder>` nudges, then a hard stop after 8 identical repeats
  - Rejection of truncated `finish_reason == length` tool calls & empty-response recovery
- **Managed `llama.cpp` Lifecycle**:
  - Win32 `Job Object` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) ensures zero orphan `llama-server` processes.
  - Automatic `/health`, `/props`, `/slots`, and Prometheus `/metrics` telemetry + selectable VRAM profiles (`--fit on`, `--cpu-moe`, `--n-cpu-moe N --moe-cache-mib M`).

---

## Worker tools for UI testing and research

The orchestrator uses `delegate_task` even for a single screenshot or lookup. Only workers receive `take_screenshot`, `control_app` and the optional tools below. Each delegation has its own conversation and MCP connections. Keep related actions in one task so element IDs remain valid. Screenshots appear in the child session. The parent receives a status header and up to 1,200 characters of the worker's final answer. The general-purpose shell remains available for development. Tool separation is not an OS sandbox.

For a local website the worker starts the development server and uses `web_app` to launch installed Chrome (Edge fallback) headlessly. It drives the rendered page with browser input events while the host mouse and keyboard remain free. Open a loopback HTTP(S) URL, inspect controls, click by CSS selector or viewport coordinates, type, press keys, wait for a selector, capture a PNG and close. A change of origin requires a new `open`. The browser can still load external resources. Each workspace has a dedicated persistent profile in `browser-profiles/<workspace-hash>` next to the global configuration. Use test accounts only. No personal browser profile is attached. Run `cargo run -p harness-tools --example check_web_app` to test a local fixture, PNG pixels and persisted browser storage.

Set the following top-level keys **before any TOML tables** in the global `%APPDATA%/rust-harness/rust-harness/config/config.toml` and restart the app. Omit a key to disable its integration. Project overrides cannot choose a server.

```toml
computer_use_executable = '<absolute path to the computer-use checkout>/.venv/Scripts/computer-use.exe'
web_search_port = 8788
context7_enabled = true
```

- **computer_use** starts the installed Windows server with `serve` over stdio in manual approval mode. Run `uv sync` in its checkout first. For background interaction, build [agent-desktop 1.4.1](https://github.com/vercel-labs/agent-desktop/blob/433a9ca3624e44ebdd56827e9b5017fb19803a32/docs/install.md#from-source) with `cargo build --locked --release -p agent-desktop`. Point the server setting `semantic_bin` or `COMPUTER_USE_SEMANTIC_BIN` at the absolute executable path. Verify with `uv run computer-use doctor`. Approve only intended executables with `uv run computer-use apps allow <exe>`.
  - The worker selects a `window_id` from `semantic_windows`, calls `semantic_find` or `semantic_snapshot` with that ID, then passes the returned `ref_id` as `ref` to `semantic_click`, `semantic_set_value` or `semantic_get`. Use `describe=true` for action schemas. Re-read the UI to confirm the effect. The worker cannot request global input or focus through this tool. Native `control_app` only exposes `tree`. Window captures use PrintWindow without bringing the window forward. Unsupported custom controls, stale captures and access denials must be reported. No physical input fallback.
  - For a live Windows check, run `cargo build -p harness-tools --examples` then `cargo run -p harness-tools --example check_desktop`. This launches the non-activating `rh-uia-probe.exe` fixture and verifies native UI Automation labels, a background PNG and MCP accessibility reads. For an explicit action check, authorize only that fixture in computer-use, run the same command with `-- --actions`, then revoke the temporary approval. The check validates text entry and checkbox state through the target window title.
- **web_search** calls the separately running Search Gateway on loopback. Start it with `cargo run --release --locked` in the web-search checkout. Use `search` with `q` and `mode` (web, github or crates), then `read` with a public URL. Queries can reach external providers.
- **context7** connects to [Context7](https://github.com/upstash/context7) over HTTPS using `resolve-library-id` then `query-docs`. Set `CONTEXT7_API_KEY` in the environment if needed. Send only public library questions.

Use `read_only=false` for these integrations. Safe and Auto-Edits request approval, Plan blocks them. The computer-use server keeps its own approval checks even in YOLO. Run `cargo run -p harness-tools --example check_integrations` for a live worker registry check with all three enabled. It reads UI state, captures a small screen region and sends public Rust queries.

## Workspace Architecture

| Crate | Purpose |
|---|---|
| [`crates/harness-protocol`](crates/harness-protocol) | TOML config (`AppConfig`, `LlamaServerConfig`, `VramProfile`, `ContextConfig`), event types, `llama.cpp` telemetry, UI bridge (`UiCommand` / `AgentUpdate`). |
| [`crates/harness-llama`](crates/harness-llama) | Managed `robigusd.exe` / `llama-server.exe` supervisor (Win32 Job Object), `/props` & `/metrics` parsers, incremental SSE client, `chat_template_kwargs` (`enable_thinking` / `reasoning_effort`), JSON schema sanitizer, XML `<tool_call>` fallback. |
| [`crates/harness-tools`](crates/harness-tools) | Native file, search, patch, Git, PowerShell, and session metadata tools with CAS read-before-edit safety & read-only command classifier. |
| [`crates/harness-core`](crates/harness-core) | Agent loop, SQLite WAL `EventStore` (branchable sessions, 3-way `/rewind`, crash recovery), KV-safe 2-tier compaction, 2-phase tool scheduler, `/goal` loop, project memory, and streaming guards. |
| [`crates/harness-app`](crates/harness-app) | Native `rust-harness.exe` desktop UI (`egui` 0.38 `wgpu`) & CLI (`--headless`, `--port`, `--no-autostart`). |

---

## Selecting & Switching Workspaces

Open or switch target repositories at any time using any of these methods:

- **Keyboard Shortcut**: `Ctrl + O` opens the native Windows folder picker asynchronously.
- **Top-Bar Workspace Menu (`📁 <folder> ▾`)**: Use the native picker (*Ouvrir un dossier… (Ctrl+O)*), paste/type a directory path and click `Ouvrir`, or pick from recent workspaces.
- **Left Sidebar / Welcome Screen**: Click `Changer` in the `Fichiers` tab or `Ouvrir un dossier (Ctrl+O)` on the welcome hero.
- **Slash Command & Palette**: Run `/open` or `/open C:\path\to\project` in the composer, or press `Ctrl + K` → *Ouvrir un répertoire…*.
- **CLI Argument**: `.\target\release\rust-harness.exe C:\path\to\project`.

---

## Keyboard Shortcuts & Slash Commands

- `Enter` — Send prompt (or *Steer* mid-generation)
- `Shift + Enter` — Insert newline
- `Tab` — Queue follow-up prompt for the next turn while busy
- `F2` — Interrupt active turn and send immediately
- `F6` — Clean pause / resume between steps
- `Esc` — Close open modal, or interrupt active turn
- `Ctrl + O` — Open / switch workspace directory
- `Ctrl + K` — Open Command Palette
- `/` commands: `/open [path]`, `/compact`, `/microcompact`, `/rewind`, `/branch [title]`, `/goal <objective>`, `/review [focus]`, `/clear`, `/context`, `/memory`, `/llama`
- **Revert** in the Diffs tab restores a file to its state at session start and needs a second click to confirm; a file created during the session is deleted. The workspace `.rust-harness/` folder gets a `.gitignore` that keeps the session database and spills out of git.

---

## Default Robigus Configuration

- **Binary**: `C:\robigus\robigusd.exe` ([Robigus](https://github.com/laurentvv/robigus)); point `executable` at a `llama-server.exe` to use llama.cpp instead
- **Model**: `C:\Modeles_LLM\Qwen4-35B-A3B-Uncensored\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf`
- **Default Arguments**:
  ```text
  --models-dir <model folder> --host 127.0.0.1 --port 9931 --max-ctx 32768
  --sleep-idle-seconds 999999999
  ```
- **Model loading**: opening the app loads nothing and shows the model as not loaded (*Non chargé*). It loads with *Charger* or on the first message (`auto_start`, toggle in `⚙`); Stop aborts a load in progress.
- **Reduced context alert**: Robigus shrinks `--max-ctx` to the VRAM free when the model loads. When the served context is more than 10% below the configured one, the app shows a toast and a ⚠ on the context gauge: free the VRAM, then restart the server.
- **Optional speculative decoding**: set a small *Draft GGUF* in `⚙` (adds `--model-draft`).
- **Auto-review**: optional `/review` fresh-memory session chained at the end of a `/goal` loop (`auto_review_after_goal`, toggle in `⚙` or the `/goal` dialog).
- **UI Settings (`⚙`)**: Adjust binary/model paths, host/port, context size, KV quantization (`f16` / `q8_0` / `q4_0`), Flash Attention, VRAM profile (`--fit on`, `--cpu-moe`, `--n-cpu-moe + --moe-cache-mib`), sampling, and auto-start.

---

## Dependency reviews

Review Rust, Cargo packages and the external desktop backend together. Run `rustup check` and `cargo update --dry-run --verbose` from the workspace. Check the configured `agent-desktop.exe --version` against [stable releases](https://github.com/vercel-labs/agent-desktop/releases/latest). Cargo does not track this external executable. The tested build reports 1.4.1 and was compiled from [433a9ca](https://github.com/vercel-labs/agent-desktop/commit/433a9ca3624e44ebdd56827e9b5017fb19803a32), a different revision from the v1.4.1 tag.

Keep monitoring read-only. For approved upgrades run the workspace checks below. For desktop changes also run the computer-use doctor and the worker probe above, keeping the real pointer free. Record the tested version and commit after validation.

## Build, Run & Local Verification

Requires Rust toolchain **1.100+** (Edition 2024) on Windows.

```powershell
# Format check, strict clippy (-D warnings), and full workspace test suite (41 tests)
.\scripts\check.ps1

# Build optimized release binary
cargo build --release

# Launch Desktop IDE on a project directory
.\target\release\rust-harness.exe C:\path\to\project

# Or run headless CLI mode against an existing or managed llama-server
.\target\release\rust-harness.exe C:\path\to\project --headless "Inspect Cargo.toml and summarize the workspace."
# stdout = the answer only; reasoning, errors and logs go to stderr (llama-server lines: $env:RUST_LOG="debug").
# --no-autostart never spawns llama-server: the turn fails if none is reachable.
```

---

## License

Released under the [MIT License](LICENSE).
