use anyhow::{Context, Result};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// VRAM offloading preset for MoE models (such as Qwen4-35B-A3B on 16 GB VRAM).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum VramProfile {
    /// Let llama-server automatically fit layers/KV cache into device memory (`--fit on`).
    #[default]
    FitAuto,
    /// Keep all Mixture of Experts weights on CPU (`--cpu-moe`), attention/KV on GPU.
    CpuMoe,
    /// Keep MoE weights of the first `n_cpu_moe` layers on CPU + optional GPU MoE cache.
    PartialCpuMoe { n_cpu_moe: u32, moe_cache_mib: u32 },
}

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

/// Configuration for the local `llama-server.exe` process and inference parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaServerConfig {
    pub executable: PathBuf,
    pub model_path: PathBuf,
    pub host: String,
    pub port: u16,
    pub vram_profile: VramProfile,
    pub ctx_size: u32,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub flash_attn: bool,
    pub cache_ram_mib: u32,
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
            vram_profile: VramProfile::FitAuto,
            ctx_size: 32_768,
            cache_type_k: "q8_0".to_owned(),
            cache_type_v: "q8_0".to_owned(),
            flash_attn: true,
            cache_ram_mib: 4_096,
            reasoning_effort: ReasoningEffort::Medium,
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            max_output_tokens: 8_192,
            auto_start: true,
            tool_call_mode: ToolCallMode::Auto,
        }
    }
}

impl LlamaServerConfig {
    /// Base HTTP URL without trailing slash.
    #[must_use]
    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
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

/// Top-level application configuration persisted in `%APPDATA%\rust-harness\config.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub llama: LlamaServerConfig,
    pub context: ContextConfig,
    pub approval_mode: ApprovalMode,
    pub always_on_max_chars: usize,
    pub inline_spill_max_chars: usize,
    pub trusted_project_hashes: BTreeSet<String>,
    pub recent_workspaces: Vec<PathBuf>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            llama: LlamaServerConfig::default(),
            context: ContextConfig::default(),
            approval_mode: ApprovalMode::Safe,
            always_on_max_chars: 12_000,
            inline_spill_max_chars: 16_000,
            trusted_project_hashes: BTreeSet::new(),
            recent_workspaces: Vec::new(),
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
}

impl AppConfig {
    /// Returns the platform-standard global config path (`%APPDATA%\rust-harness\config.toml`).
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
        Ok(cfg)
    }

    /// Saves global configuration atomically.
    pub fn save_global(&self) -> Result<()> {
        let Some(path) = Self::global_config_path() else {
            return Ok(());
        };
        self.save_to_path(&path)
    }

    /// Saves configuration to a specific TOML file.
    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create config dir {}", parent.display()))?;
        }
        let content = toml::to_string_pretty(self).context("failed to serialize config")?;
        std::fs::write(path, content)
            .with_context(|| format!("failed to write config {}", path.display()))
    }

    /// Computes the trust fingerprint for a workspace `.rust-harness/config.toml` file.
    pub fn project_override_fingerprint(workspace: &Path) -> Result<Option<String>> {
        let override_path = workspace.join(".rust-harness").join("config.toml");
        if !override_path.exists() {
            return Ok(None);
        }
        let bytes = std::fs::read(&override_path)
            .with_context(|| format!("failed to read {}", override_path.display()))?;
        let mut hasher = Sha256::new();
        hasher.update(workspace.to_string_lossy().as_bytes());
        hasher.update(b":");
        hasher.update(&bytes);
        let digest = hasher.finalize();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        Ok(Some(hex))
    }

    /// Checks whether a workspace override exists and has NOT yet been trusted by the user.
    pub fn needs_project_trust(&self, workspace: &Path) -> Result<Option<String>> {
        match Self::project_override_fingerprint(workspace)? {
            Some(fp) if !self.trusted_project_hashes.contains(&fp) => Ok(Some(fp)),
            _ => Ok(None),
        }
    }

    /// Applies a workspace override only if its fingerprint is trusted.
    pub fn with_trusted_project_override(&self, workspace: &Path) -> Result<Self> {
        let mut merged = self.clone();
        let override_path = workspace.join(".rust-harness").join("config.toml");
        let Some(fp) = Self::project_override_fingerprint(workspace)? else {
            return Ok(merged);
        };
        if !self.trusted_project_hashes.contains(&fp) {
            return Ok(merged);
        }
        let raw = std::fs::read_to_string(&override_path)
            .with_context(|| format!("failed to read {}", override_path.display()))?;
        let ov: ProjectConfigOverride = toml::from_str(&raw)
            .with_context(|| format!("failed to parse {}", override_path.display()))?;
        if let Some(m) = ov.approval_mode {
            merged.approval_mode = m;
        }
        if let Some(c) = ov.always_on_max_chars {
            merged.always_on_max_chars = c;
        }
        if let Some(s) = ov.inline_spill_max_chars {
            merged.inline_spill_max_chars = s;
        }
        if let Some(r) = ov.reasoning_effort {
            merged.llama.reasoning_effort = r;
        }
        if let Some(ctx) = ov.ctx_size {
            merged.llama.ctx_size = ctx;
        }
        if let Some(tc) = ov.tool_call_mode {
            merged.llama.tool_call_mode = tc;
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
        self.recent_workspaces = deduped;
    }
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
}
