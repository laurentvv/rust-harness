use anyhow::{Context, Result};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Thinking/reasoning effort level forwarded to Jinja templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    Off,
    Low,
    #[default]
    Medium,
    High,
}

impl ReasoningEffort {
    /// Returns the string representation expected by `chat_template_kwargs.reasoning_effort`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    /// Returns a human-friendly short label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Low => "Low",
            Self::Medium => "Med",
            Self::High => "High",
        }
    }
}

/// How tool calls are serialized and parsed with `llama-server`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallMode {
    /// Use native OpenAI `tools` when supported by template; automatically fall back to `<tool_call>` if rejected.
    #[default]
    Auto,
    /// Always use native OpenAI `tools` JSON schema.
    Native,
    /// Always inject `<tool_call>` instructions and parse XML blocks with streaming holdback.
    TextFallback,
}

/// Tool approval policy controlling what requires explicit user confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalMode {
    /// Prompt before file edits, writes, patches, or mutating shell commands.
    #[default]
    Safe,
    /// Auto-approve file edits/writes inside the workspace; prompt for mutating shell commands.
    AutoEdits,
    /// Read-only exploration and planning mode: block all mutating tools.
    Plan,
    /// Auto-approve all workspace operations without prompting.
    Yolo,
}

impl ApprovalMode {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Safe => "Safe",
            Self::AutoEdits => "Auto-Edits",
            Self::Plan => "Plan",
            Self::Yolo => "YOLO",
        }
    }
}

/// Configuration for the local `ocakd` inference server process and sampling parameters.
///
/// Ocak (https://github.com/Mechres/ocak) serves the same GGUF models over an
/// OpenAI-compatible API with native Vulkan kernels and automatic lossless MTP
/// speculative decoding (measured ~2x decode vs llama.cpp on Qwen4-35B-A3B).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaServerConfig {
    pub executable: PathBuf,
    /// Reference GGUF of the model to serve. Split models (`-00001-of-000NN`)
    /// are addressed through the first part; `ocakd` reads every part of the
    /// split from the folder that contains it.
    pub model_path: PathBuf,
    pub host: String,
    pub port: u16,
    pub ctx_size: u32,
    /// Seconds of idle before `ocakd` unloads the model and frees the GPU.
    /// Note: `0` makes ocakd fall back to its own default (120 s), so the app
    /// passes a very large value to mean "never unload".
    pub sleep_idle_seconds: u64,
    pub reasoning_effort: ReasoningEffort,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub max_output_tokens: u32,
    pub auto_start: bool,
    pub tool_call_mode: ToolCallMode,
}

impl Default for LlamaServerConfig {
    fn default() -> Self {
        Self {
            executable: PathBuf::from(r"C:\llama.cpp\llama-server.exe"),
            model_path: PathBuf::from(
                r"D:\Modeles_LLM\Qwen4-35B-A3B-Uncensored\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf",
            ),
            host: "127.0.0.1".to_owned(),
            port: 9931,
            ctx_size: 32_768,
            sleep_idle_seconds: 0,
            reasoning_effort: ReasoningEffort::Medium,
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            max_output_tokens: 16_384,
            auto_start: true,
            tool_call_mode: ToolCallMode::Auto,
        }
    }
}

impl LlamaServerConfig {
    /// Base HTTP URL without trailing slash. IPv6 literals are bracketed, otherwise reqwest
    /// rejects `http://::1:9931` outright.
    #[must_use]
    pub fn base_url(&self) -> String {
        let host = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        format!("http://{host}:{}", self.port)
    }

    /// Friendly model display name derived from the GGUF file name.
    #[must_use]
    pub fn display_model_name(&self) -> String {
        self.model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.split("-00001-of-").next().unwrap_or(s).to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Qwen4-35B-A3B".to_owned())
    }

    /// Returns `true` when `executable` points to `ocakd` rather than `llama-server`.
    #[must_use]
    pub fn is_ocakd(&self) -> bool {
        self.executable
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("ocakd"))
    }
}

/// Context management and two-tier auto-compaction thresholds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextConfig {
    pub auto_compact_enabled: bool,
    pub microcompact_threshold_pct: u8,
    pub auto_compact_threshold_pct: u8,
    pub keep_recent_tokens: usize,
    pub keep_recent_tool_results: usize,
    pub prune_old_reasoning_turns: usize,
    pub idle_microcompact_mins: u64,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            auto_compact_enabled: true,
            microcompact_threshold_pct: 75,
            auto_compact_threshold_pct: 86,
            keep_recent_tokens: 6_000,
            keep_recent_tool_results: 5,
            prune_old_reasoning_turns: 2,
            idle_microcompact_mins: 45,
        }
    }
}

/// Execution phase for a project-trusted external hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookPhase {
    PreToolUse,
    PostToolUse,
}

fn default_hook_tool_pattern() -> String {
    "*".to_owned()
}

const fn default_hook_timeout_secs() -> u64 {
    15
}

/// External command hook configured in a trusted `<workspace>/.rust-harness/config.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalHookConfig {
    pub name: String,
    pub phase: HookPhase,
    #[serde(default = "default_hook_tool_pattern")]
    pub tool_pattern: String,
    pub command: String,
    #[serde(default = "default_hook_timeout_secs")]
    pub timeout_secs: u64,
}

/// Top-level application configuration persisted in `%APPDATA%\rust-harness\rust-harness\config\config.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    /// Optional integrations are global only. Workspaces cannot supply an executable.
    pub computer_use_executable: Option<PathBuf>,
    pub web_search_port: Option<u16>,
    pub context7_enabled: bool,
    pub llama: LlamaServerConfig,
    pub context: ContextConfig,
    pub approval_mode: ApprovalMode,
    pub always_on_max_chars: usize,
    pub inline_spill_max_chars: usize,
    pub trusted_project_hashes: BTreeSet<String>,
    pub recent_workspaces: Vec<PathBuf>,
    /// Automatically open a fresh-memory `/review` session when an autonomous `/goal` loop finishes.
    pub auto_review_after_goal: bool,
    /// Project-scoped external hooks loaded only from a SHA-256-trusted `.rust-harness/config.toml`.
    #[serde(skip)]
    pub external_hooks: Vec<ExternalHookConfig>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            llama: LlamaServerConfig::default(),
            computer_use_executable: None,
            web_search_port: None,
            context7_enabled: false,
            context: ContextConfig::default(),
            approval_mode: ApprovalMode::Safe,
            always_on_max_chars: 12_000,
            inline_spill_max_chars: 16_000,
            trusted_project_hashes: BTreeSet::new(),
            recent_workspaces: Vec::new(),
            auto_review_after_goal: false,
            external_hooks: Vec::new(),
        }
    }
}

/// Partial project-level override read from `<workspace>/.rust-harness/config.toml`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ProjectConfigOverride {
    pub approval_mode: Option<ApprovalMode>,
    pub always_on_max_chars: Option<usize>,
    pub inline_spill_max_chars: Option<usize>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub ctx_size: Option<u32>,
    pub tool_call_mode: Option<ToolCallMode>,
    pub hooks: Option<Vec<ExternalHookConfig>>,
}

impl ProjectConfigOverride {
    /// Merges this override into `cfg` (values, then hooks) and sanitizes the result.
    pub fn apply(&self, cfg: &mut AppConfig) {
        if let Some(m) = self.approval_mode {
            cfg.approval_mode = m;
        }
        if let Some(c) = self.always_on_max_chars {
            cfg.always_on_max_chars = c;
        }
        if let Some(s) = self.inline_spill_max_chars {
            cfg.inline_spill_max_chars = s;
        }
        if let Some(r) = self.reasoning_effort {
            cfg.llama.reasoning_effort = r;
        }
        if let Some(ctx) = self.ctx_size {
            cfg.llama.ctx_size = ctx;
        }
        if let Some(tc) = self.tool_call_mode {
            cfg.llama.tool_call_mode = tc;
        }
        if let Some(hooks) = &self.hooks {
            cfg.external_hooks = hooks
                .iter()
                .cloned()
                .map(|mut h| {
                    h.timeout_secs = h.timeout_secs.clamp(1, 60);
                    h
                })
                .collect();
        }
        cfg.sanitize();
    }

    /// Restores in `cfg` the fields this override replaces to their `global` values. The values
    /// of a project config are project-scoped: they must neither be written into the global
    /// config file nor follow the user into another workspace.
    pub fn unapply(&self, cfg: &mut AppConfig, global: &AppConfig) {
        if self.approval_mode.is_some() {
            cfg.approval_mode = global.approval_mode;
        }
        if self.always_on_max_chars.is_some() {
            cfg.always_on_max_chars = global.always_on_max_chars;
        }
        if self.inline_spill_max_chars.is_some() {
            cfg.inline_spill_max_chars = global.inline_spill_max_chars;
        }
        if self.reasoning_effort.is_some() {
            cfg.llama.reasoning_effort = global.llama.reasoning_effort;
        }
        if self.ctx_size.is_some() {
            cfg.llama.ctx_size = global.llama.ctx_size;
        }
        if self.tool_call_mode.is_some() {
            cfg.llama.tool_call_mode = global.llama.tool_call_mode;
        }
        cfg.external_hooks.clear();
    }
}

impl AppConfig {
    /// Returns the platform-standard global config path (`%APPDATA%\rust-harness\rust-harness\config\config.toml`).
    #[must_use]
    pub fn global_config_path() -> Option<PathBuf> {
        ProjectDirs::from("dev", "rust-harness", "rust-harness")
            .map(|dirs| dirs.config_dir().join("config.toml"))
    }

    /// Loads global configuration, returning defaults if the file does not exist yet.
    pub fn load_global() -> Result<Self> {
        let Some(path) = Self::global_config_path() else {
            return Ok(Self::default());
        };
        Self::load_from_path(&path)
    }

    /// Loads configuration from an explicit TOML file, or returns default if absent.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read config {}", path.display()))?;
        let mut cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML {}", path.display()))?;
        cfg.normalize_recent_workspaces();
        cfg.sanitize();
        Ok(cfg)
    }

    /// Clamps/sanitizes invalid or out-of-range configuration values loaded from disk or overrides.
    pub fn sanitize(&mut self) {
        // One-time migration: configs persisted before the ocakd switch point at
        // `llama-server.exe`, which cannot run with ocakd's arguments. Only
        // rewrite when the default ocakd binary actually exists on this
        // machine — otherwise keep the stored path so the startup error stays
        // accurate instead of silently pointing at a missing file.
        let exe_name = self
            .llama
            .executable
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let default_exe = LlamaServerConfig::default().executable;
        if exe_name.contains("llama-server") && default_exe.exists() {
            self.llama.executable = default_exe;
        }
        if self.llama.host.trim().is_empty() {
            self.llama.host = "127.0.0.1".to_owned();
        } else {
            self.llama.host = self.llama.host.trim().to_owned();
        }
        if self.llama.port == 0 {
            self.llama.port = 9931;
        }
        if self.llama.ctx_size == 0 {
            self.llama.ctx_size = 32_768;
        }
        if self.llama.max_output_tokens == 0 {
            self.llama.max_output_tokens = 4_096;
        }
        if !self.llama.temperature.is_finite() {
            self.llama.temperature = 0.6;
        } else {
            self.llama.temperature = self.llama.temperature.clamp(0.0, 2.0);
        }
        if !self.llama.top_p.is_finite() {
            self.llama.top_p = 0.95;
        } else {
            self.llama.top_p = self.llama.top_p.clamp(0.0, 1.0);
        }
        if !self.llama.min_p.is_finite() {
            self.llama.min_p = 0.0;
        } else {
            self.llama.min_p = self.llama.min_p.clamp(0.0, 1.0);
        }
        self.context.microcompact_threshold_pct =
            self.context.microcompact_threshold_pct.clamp(40, 95);
        self.context.auto_compact_threshold_pct =
            self.context.auto_compact_threshold_pct.clamp(50, 98);
        if self.context.microcompact_threshold_pct >= self.context.auto_compact_threshold_pct {
            self.context.microcompact_threshold_pct =
                self.context.auto_compact_threshold_pct.saturating_sub(5);
        }
    }

    /// Saves global configuration atomically.
    pub fn save_global(&self) -> Result<()> {
        let Some(path) = Self::global_config_path() else {
            return Ok(());
        };
        self.save_to_path(&path)
    }

    /// Saves configuration atomically to a specific TOML file (temp file + rename).
    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        let content = toml::to_string_pretty(self).context("failed to serialize config")?;
        crate::fsutil::write_atomic(path, content.as_bytes())
            .with_context(|| format!("failed to write config {}", path.display()))
    }

    /// Computes the trust fingerprint for a workspace `.rust-harness/config.toml` file.
    pub fn project_override_fingerprint(workspace: &Path) -> Result<Option<String>> {
        Ok(read_override_bytes(workspace)?.map(|bytes| fingerprint_override(workspace, &bytes)))
    }

    /// Checks whether a workspace override exists and has NOT yet been trusted by the user.
    pub fn needs_project_trust(&self, workspace: &Path) -> Result<Option<String>> {
        match Self::project_override_fingerprint(workspace)? {
            Some(fp) if !self.trusted_project_hashes.contains(&fp) => Ok(Some(fp)),
            _ => Ok(None),
        }
    }

    /// Returns the override of `workspace` when it exists and its exact content is trusted.
    pub fn trusted_project_override(
        &self,
        workspace: &Path,
    ) -> Result<Option<ProjectConfigOverride>> {
        // The file is read exactly once: the bytes that were fingerprinted are the bytes that get
        // parsed, so the content can no longer be swapped between the trust check and the parse.
        let Some(bytes) = read_override_bytes(workspace)? else {
            return Ok(None);
        };
        if !self
            .trusted_project_hashes
            .contains(&fingerprint_override(workspace, &bytes))
        {
            return Ok(None);
        }
        let override_path = workspace.join(".rust-harness").join("config.toml");
        let raw = String::from_utf8(bytes)
            .with_context(|| format!("{} is not valid UTF-8", override_path.display()))?;
        let ov: ProjectConfigOverride = toml::from_str(&raw)
            .with_context(|| format!("failed to parse {}", override_path.display()))?;
        Ok(Some(ov))
    }

    /// Applies a workspace override only if its fingerprint is trusted.
    pub fn with_trusted_project_override(&self, workspace: &Path) -> Result<Self> {
        let mut merged = self.clone();
        if let Some(ov) = self.trusted_project_override(workspace)? {
            ov.apply(&mut merged);
        }
        Ok(merged)
    }

    /// Pushes a workspace path to the front of recent workspaces (max 10).
    pub fn record_recent_workspace(&mut self, workspace: &Path) {
        let clean = strip_unc_prefix(workspace);
        self.recent_workspaces
            .retain(|p| strip_unc_prefix(p) != clean);
        self.recent_workspaces.insert(0, clean);
        self.recent_workspaces.truncate(10);
    }

    fn normalize_recent_workspaces(&mut self) {
        let mut deduped = Vec::with_capacity(self.recent_workspaces.len());
        for p in &self.recent_workspaces {
            let clean = strip_unc_prefix(p);
            if !deduped.contains(&clean) {
                deduped.push(clean);
            }
        }
        deduped.truncate(10);
        self.recent_workspaces = deduped;
    }
}

/// Reads `<workspace>/.rust-harness/config.toml`, or `None` when the file does not exist.
fn read_override_bytes(workspace: &Path) -> Result<Option<Vec<u8>>> {
    let override_path = workspace.join(".rust-harness").join("config.toml");
    match std::fs::read(&override_path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("failed to read {}", override_path.display())),
    }
}

/// SHA-256 of the workspace path and the override bytes, binding a trusted hash to one project
/// and to the exact content the user reviewed.
fn fingerprint_override(workspace: &Path, bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(workspace.to_string_lossy().as_bytes());
    hasher.update(b":");
    hasher.update(bytes);
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn strip_unc_prefix(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        p.to_path_buf()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_roundtrip() {
        let cfg = AppConfig::default();
        let encoded = toml::to_string_pretty(&cfg).expect("serialize");
        let decoded: AppConfig = toml::from_str(&encoded).expect("deserialize");
        assert_eq!(cfg, decoded);
        assert_eq!(decoded.llama.port, 9931);
        assert_eq!(decoded.llama.ctx_size, 32_768);
        assert_eq!(
            decoded.llama.display_model_name(),
            "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS"
        );
    }

    #[test]
    fn project_override_applies_only_when_trusted() {
        let ws = std::env::temp_dir().join("rh_cfg_project_override");
        let _ = std::fs::remove_dir_all(&ws);
        let dir = ws.join(".rust-harness");
        std::fs::create_dir_all(&dir).expect("mkdir");
        let toml_src = "approval_mode = \"yolo\"\nctx_size = 8192\n\n[[hooks]]\nname = \"guard\"\nphase = \"pre_tool_use\"\ncommand = \"Write-Output no\"\n";
        std::fs::write(dir.join("config.toml"), toml_src).expect("write override");

        let cfg = AppConfig::default();
        let fp = AppConfig::project_override_fingerprint(&ws)
            .unwrap()
            .expect("override present");
        assert_eq!(cfg.needs_project_trust(&ws).unwrap(), Some(fp.clone()));

        // Untrusted: the override, including its hooks, must be ignored entirely.
        let untrusted = cfg.with_trusted_project_override(&ws).unwrap();
        assert_eq!(untrusted.approval_mode, ApprovalMode::Safe);
        assert!(untrusted.external_hooks.is_empty());

        // Trusted: scalar values merge and the project hooks become active.
        let mut trusted_cfg = cfg.clone();
        trusted_cfg.trusted_project_hashes.insert(fp);
        assert_eq!(trusted_cfg.needs_project_trust(&ws).unwrap(), None);
        let trusted = trusted_cfg.with_trusted_project_override(&ws).unwrap();
        assert_eq!(trusted.approval_mode, ApprovalMode::Yolo);
        assert_eq!(trusted.llama.ctx_size, 8192);
        assert_eq!(trusted.external_hooks.len(), 1);

        // Trust is bound to the content: editing the file asks for trust again.
        std::fs::write(dir.join("config.toml"), format!("{toml_src}# edited\n"))
            .expect("rewrite override");
        assert!(trusted_cfg.needs_project_trust(&ws).unwrap().is_some());

        // The global config file never carries project hooks over to other workspaces.
        let encoded = toml::to_string_pretty(&trusted).expect("serialize");
        assert!(!encoded.contains("hooks"));

        let _ = std::fs::remove_dir_all(&ws);
    }
}
