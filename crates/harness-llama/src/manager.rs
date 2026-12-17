use crate::job::KillOnCloseJob;
use crate::props::fetch_props;
use anyhow::{Context, Result, bail};
use harness_protocol::{LlamaProps, LlamaServerConfig, LlamaServerState, VramProfile};
use parking_lot::Mutex;
use reqwest::Client;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::mpsc;
use tracing::{info, warn};

/// Builds exact `llama-server.exe` CLI arguments from `LlamaServerConfig`.
#[must_use]
pub fn build_server_args(cfg: &LlamaServerConfig) -> Vec<String> {
    let mut args = vec![
        "-m".to_owned(),
        cfg.model_path.to_string_lossy().into_owned(),
        "--host".to_owned(),
        cfg.host.clone(),
        "--port".to_owned(),
        cfg.port.to_string(),
        "-c".to_owned(),
        cfg.ctx_size.to_string(),
        "-np".to_owned(),
        "1".to_owned(),
        "-ctk".to_owned(),
        cfg.cache_type_k.clone(),
        "-ctv".to_owned(),
        cfg.cache_type_v.clone(),
        "-cram".to_owned(),
        cfg.cache_ram_mib.to_string(),
        "--cache-idle-slots".to_owned(),
        "--jinja".to_owned(),
        "--reasoning-format".to_owned(),
        "deepseek".to_owned(),
        "--reasoning".to_owned(),
        "auto".to_owned(),
        "--reasoning-preserve".to_owned(),
        "--slots".to_owned(),
        "--metrics".to_owned(),
        "--cache-reuse".to_owned(),
        "256".to_owned(),
    ];

    if let Some(draft) = &cfg.draft_model_path
        && !draft.as_os_str().is_empty()
    {
        args.push("--model-draft".to_owned());
        args.push(draft.to_string_lossy().into_owned());
    }

    if cfg.flash_attn {
        args.push("-fa".to_owned());
        args.push("on".to_owned());
    } else {
        args.push("-fa".to_owned());
        args.push("off".to_owned());
    }

    match &cfg.vram_profile {
        VramProfile::FitAuto => {
            args.push("--fit".to_owned());
            args.push("on".to_owned());
        }
        VramProfile::CpuMoe => {
            args.push("--cpu-moe".to_owned());
        }
        VramProfile::PartialCpuMoe {
            n_cpu_moe,
            moe_cache_mib,
        } => {
            args.push("--n-cpu-moe".to_owned());
            args.push(n_cpu_moe.to_string());
            if *moe_cache_mib > 0 {
                args.push("--moe-cache-mib".to_owned());
                args.push(moe_cache_mib.to_string());
            }
        }
    }

    args
}

struct ManagedChild {
    child: Child,
    _job: KillOnCloseJob,
}

/// Manages the lifecycle of `C:\llama.cpp\llama-server.exe` (or attaches to an existing instance).
pub struct LlamaManager {
    http: Client,
    child: Arc<Mutex<Option<ManagedChild>>>,
    state: Arc<Mutex<LlamaServerState>>,
    props: Arc<Mutex<Option<LlamaProps>>>,
}

impl LlamaManager {
    /// Creates a new manager with a dedicated local HTTP client.
    pub fn new() -> Result<Self> {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .build()
            .context("failed to build reqwest client")?;
        Ok(Self {
            http,
            child: Arc::new(Mutex::new(None)),
            state: Arc::new(Mutex::new(LlamaServerState::Stopped)),
            props: Arc::new(Mutex::new(None)),
        })
    }

    #[must_use]
    pub fn http(&self) -> &Client {
        &self.http
    }

    #[must_use]
    pub fn state(&self) -> LlamaServerState {
        self.state.lock().clone()
    }

    #[must_use]
    pub fn props(&self) -> Option<LlamaProps> {
        self.props.lock().clone()
    }

    /// Probes `GET /health`. Returns `Ok(true)` if status is 200 OK.
    pub async fn probe_health(&self, base_url: &str) -> bool {
        let Ok(resp) = self
            .http
            .get(format!("{base_url}/health"))
            .timeout(Duration::from_secs(2))
            .send()
            .await
        else {
            return false;
        };
        resp.status().is_success()
    }

    /// Ensures `llama-server` is running and healthy. Attaches if already live on `host:port`,
    /// otherwise spawns `cfg.executable` bound to a Win32 Job Object.
    pub async fn ensure_started(
        &self,
        cfg: &LlamaServerConfig,
        log_tx: Option<mpsc::UnboundedSender<String>>,
    ) -> Result<LlamaProps> {
        let base_url = cfg.base_url();

        if self.probe_health(&base_url).await {
            let props = fetch_props(&self.http, &base_url).await.unwrap_or_default();
            *self.props.lock() = Some(props.clone());
            let managed = self.child.lock().is_some();
            *self.state.lock() = LlamaServerState::Healthy { managed };
            if let Some(tx) = &log_tx {
                let _ = tx.send(format!(
                    "[llama] Attached to running llama-server at {base_url} (model: {})",
                    props.model_alias
                ));
            }
            return Ok(props);
        }

        if !cfg.executable.exists() {
            let msg = format!(
                "llama-server executable not found: {}",
                cfg.executable.display()
            );
            *self.state.lock() = LlamaServerState::Error(msg.clone());
            bail!(msg);
        }
        if !cfg.model_path.exists() {
            let msg = format!("GGUF model not found: {}", cfg.model_path.display());
            *self.state.lock() = LlamaServerState::Error(msg.clone());
            bail!(msg);
        }

        // Clean up any stale child before spawning a fresh one.
        self.stop().await;

        *self.state.lock() = LlamaServerState::Starting {
            message: format!("Loading {}...", cfg.display_model_name()),
        };

        let args = build_server_args(cfg);
        if let Some(tx) = &log_tx {
            let _ = tx.send(format!(
                "[llama] Spawning: {} {}",
                cfg.executable.display(),
                args.join(" ")
            ));
        }
        info!("Spawning llama-server with {} args", args.len());

        let mut cmd = Command::new(&cfg.executable);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(parent) = cfg.executable.parent()
            && !parent.as_os_str().is_empty()
        {
            cmd.current_dir(parent);
        }
        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        // Create Job Object before spawning so a failure cannot leak an unmanaged child.
        let job = match KillOnCloseJob::new() {
            Ok(j) => j,
            Err(e) => {
                let msg = format!("Failed to create Win32 Job Object: {e}");
                *self.state.lock() = LlamaServerState::Error(msg.clone());
                return Err(e);
            }
        };

        let mut child = match cmd
            .spawn()
            .with_context(|| format!("failed to spawn {}", cfg.executable.display()))
        {
            Ok(c) => c,
            Err(e) => {
                *self.state.lock() = LlamaServerState::Error(e.to_string());
                return Err(e);
            }
        };

        if let Some(pid) = child.id()
            && let Err(e) = job.assign_pid(pid)
        {
            warn!("Failed to assign llama-server PID {pid} to Job Object: {e}");
        }

        if let Some(stdout) = child.stdout.take() {
            let tx_out = log_tx.clone();
            tokio::spawn(async move {
                let mut reader = BufReader::new(stdout);
                let mut buf = Vec::new();
                loop {
                    buf.clear();
                    match reader.read_until(b'\n', &mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            if let Some(tx) = &tx_out {
                                let line = String::from_utf8_lossy(&buf)
                                    .trim_end_matches(['\r', '\n'])
                                    .to_owned();
                                let _ = tx.send(line);
                            }
                        }
                    }
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            let tx_err = log_tx.clone();
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr);
                let mut buf = Vec::new();
                loop {
                    buf.clear();
                    match reader.read_until(b'\n', &mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            if let Some(tx) = &tx_err {
                                let line = String::from_utf8_lossy(&buf)
                                    .trim_end_matches(['\r', '\n'])
                                    .to_owned();
                                let _ = tx.send(line);
                            }
                        }
                    }
                }
            });
        }

        *self.child.lock() = Some(ManagedChild { child, _job: job });

        // Poll /health up to 180s (33 GB split MoE model load).
        let deadline = tokio::time::Instant::now() + Duration::from_secs(180);
        loop {
            if self.probe_health(&base_url).await {
                let props = fetch_props(&self.http, &base_url).await.unwrap_or_default();
                *self.props.lock() = Some(props.clone());
                *self.state.lock() = LlamaServerState::Healthy { managed: true };
                if let Some(tx) = &log_tx {
                    let _ = tx.send(format!(
                        "[llama] Ready at {base_url} (ctx={}, thinking={})",
                        props.n_ctx, props.supports_enable_thinking
                    ));
                }
                return Ok(props);
            }

            let (stopped_externally, exited) = {
                let mut guard = self.child.lock();
                if let Some(managed) = guard.as_mut() {
                    (false, managed.child.try_wait().ok().flatten())
                } else {
                    (true, None)
                }
            };
            if stopped_externally {
                bail!("llama-server startup cancelled (stopped externally)");
            }
            if let Some(status) = exited {
                *self.child.lock() = None;
                let msg = format!("llama-server exited early with status {status}");
                *self.state.lock() = LlamaServerState::Error(msg.clone());
                bail!(msg);
            }

            if tokio::time::Instant::now() >= deadline {
                self.stop().await;
                let msg = "Timed out waiting 180s for llama-server /health".to_owned();
                *self.state.lock() = LlamaServerState::Error(msg.clone());
                bail!(msg);
            }

            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }

    /// Stops any managed `llama-server.exe` child process cleanly.
    pub async fn stop(&self) {
        let managed = self.child.lock().take();
        if let Some(mut m) = managed {
            let _ = m.child.kill().await;
            let _ = m.child.wait().await;
        }
        *self.props.lock() = None;
        *self.state.lock() = LlamaServerState::Stopped;
    }

    /// Restarts `llama-server.exe` with potentially updated configuration.
    pub async fn restart(
        &self,
        cfg: &LlamaServerConfig,
        log_tx: Option<mpsc::UnboundedSender<String>>,
    ) -> Result<LlamaProps> {
        self.stop().await;
        self.ensure_started(cfg, log_tx).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_args_for_all_vram_profiles() {
        let mut cfg = LlamaServerConfig::default();
        let fit_args = build_server_args(&cfg);
        assert!(fit_args.windows(2).any(|w| w == ["--fit", "on"]));
        assert!(fit_args.windows(2).any(|w| w == ["-ctk", "q8_0"]));
        assert!(fit_args.windows(2).any(|w| w == ["--cache-reuse", "256"]));
        assert!(fit_args.contains(&"--jinja".to_owned()));

        cfg.vram_profile = VramProfile::CpuMoe;
        let cpu_args = build_server_args(&cfg);
        assert!(cpu_args.contains(&"--cpu-moe".to_owned()));
        assert!(!cpu_args.contains(&"--fit".to_owned()));

        cfg.vram_profile = VramProfile::PartialCpuMoe {
            n_cpu_moe: 24,
            moe_cache_mib: 4096,
        };
        let partial_args = build_server_args(&cfg);
        assert!(partial_args.windows(2).any(|w| w == ["--n-cpu-moe", "24"]));
        assert!(
            partial_args
                .windows(2)
                .any(|w| w == ["--moe-cache-mib", "4096"])
        );
        assert!(!partial_args.contains(&"--model-draft".to_owned()));

        cfg.draft_model_path = Some(std::path::PathBuf::from(r"D:\Models\draft.gguf"));
        let draft_args = build_server_args(&cfg);
        assert!(
            draft_args
                .windows(2)
                .any(|w| w == ["--model-draft", r"D:\Models\draft.gguf"])
        );
    }
}
