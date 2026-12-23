use crate::job::KillOnCloseJob;
use crate::props::{fetch_backend_props, fetch_props};
use anyhow::{Context, Result, bail};
use harness_protocol::{LlamaProps, LlamaServerConfig, LlamaServerState};
use parking_lot::Mutex;
use reqwest::Client;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::mpsc;
use tracing::{info, warn};

/// Builds CLI arguments for either `robigusd` or `llama-server` depending on `cfg.is_robigusd()`.
#[must_use]
pub fn build_server_args(cfg: &LlamaServerConfig) -> Vec<String> {
    if cfg.is_robigusd() {
        let models_dir = cfg
            .model_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| ".".to_owned());
        // `--sleep-idle-seconds 0` makes robigusd fall back to its own 120 s default,
        // which would unload the model mid-session: map 0 ("never") to a huge value.
        let idle = if cfg.sleep_idle_seconds == 0 {
            999_999_999
        } else {
            cfg.sleep_idle_seconds
        };
        return vec![
            "--models-dir".to_owned(),
            models_dir,
            "--host".to_owned(),
            cfg.host.clone(),
            "--port".to_owned(),
            cfg.port.to_string(),
            "--max-ctx".to_owned(),
            cfg.ctx_size.to_string(),
            "--sleep-idle-seconds".to_owned(),
            idle.to_string(),
        ];
    }

    vec![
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
        "q8_0".to_owned(),
        "-ctv".to_owned(),
        "q8_0".to_owned(),
        "-cram".to_owned(),
        "4096".to_owned(),
        "--cache-idle-slots".to_owned(),
        "--jinja".to_owned(),
        "--reasoning-format".to_owned(),
        "deepseek".to_owned(),
        "--reasoning".to_owned(),
        "auto".to_owned(),
        "--reasoning-preserve".to_owned(),
        "--slots".to_owned(),
        "--metrics".to_owned(),
        "-fa".to_owned(),
        "on".to_owned(),
        "--fit".to_owned(),
        "on".to_owned(),
        "--cache-reuse".to_owned(),
        "256".to_owned(),
    ]
}

/// Timeout for `POST /v1/robigus/models/{id}/load`: the route blocks until the
/// model is fully resident (33 GB split MoE load).
const LOAD_TIMEOUT: Duration = Duration::from_secs(300);

impl LlamaManager {
    /// Makes sure the configured model is resident and returns its props.
    ///
    /// Robigusd loads models on demand: the catalog is available as soon as the
    /// server listens, but `robigus.max_ctx` (and hence a trustworthy `n_ctx`) is
    /// only populated once the model is loaded. A cold model is loaded through
    /// the blocking admin route before props are read again.
    async fn prepare_model(
        &self,
        cfg: &LlamaServerConfig,
        base_url: &str,
        log_tx: Option<&mpsc::UnboundedSender<String>>,
    ) -> Result<LlamaProps> {
        if !cfg.is_robigusd() {
            return self.fetch_props_with_retry(base_url, None, false).await;
        }
        let model_id = cfg.display_model_name();
        let mut props = self
            .fetch_props_with_retry(base_url, Some(&model_id), true)
            .await?;

        if props.n_ctx == 0 {
            if let Some(tx) = log_tx {
                let _ = tx.send(format!(
                    "[robigus] Loading model {model_id} (cold catalog)..."
                ));
            }
            let url = format!("{base_url}/v1/robigus/models/{model_id}/load");
            // The route blocks until the model is fully resident.
            let outcome = tokio::time::timeout(LOAD_TIMEOUT, self.http.post(&url).send()).await;
            match outcome {
                Ok(Ok(resp)) if resp.status().is_success() => {}
                Ok(Ok(resp)) => {
                    let status = resp.status();
                    let msg = if status == reqwest::StatusCode::NOT_FOUND {
                        format!(
                            "robigusd has no model '{model_id}' in its catalog (check models folder vs model_path)"
                        )
                    } else {
                        // The body holds the reason (memory, unreadable file…).
                        let body = resp.text().await.unwrap_or_default();
                        format!("model load failed: HTTP {status} {}", body.trim())
                    };
                    if let Some(tx) = log_tx {
                        let _ = tx.send(format!("[robigus] {msg}"));
                    }
                    *self.state.lock() = LlamaServerState::Error(msg.clone());
                    bail!(msg);
                }
                Ok(Err(e)) => {
                    let msg = format!("POST {url} failed during load: {e}");
                    *self.state.lock() = LlamaServerState::Error(msg.clone());
                    bail!(msg);
                }
                Err(_) => {
                    let msg = format!(
                        "Timed out after {}s loading model {model_id}",
                        LOAD_TIMEOUT.as_secs()
                    );
                    *self.state.lock() = LlamaServerState::Error(msg.clone());
                    bail!(msg);
                }
            }
            props = self
                .fetch_props_with_retry(base_url, Some(&model_id), true)
                .await?;
            if let Some(tx) = log_tx {
                let _ = tx.send(format!(
                    "[robigus] Model ready (ctx={}, thinking={})",
                    props.n_ctx, props.supports_enable_thinking
                ));
            }
        }

        Ok(props)
    }
}

struct ManagedChild {
    child: Child,
    _job: KillOnCloseJob,
}

/// Manages the lifecycle of an `robigusd` inference server (or attaches to an existing instance).
pub struct LlamaManager {
    http: Client,
    child: Arc<Mutex<Option<ManagedChild>>>,
    state: Arc<Mutex<LlamaServerState>>,
    props: Arc<Mutex<Option<LlamaProps>>>,
    /// Serializes `ensure_started`/`restart`: the auto-start task, the per-turn fallback and a
    /// `LlamaRestart` click can otherwise race, one killing the other's loading server.
    start_lock: tokio::sync::Mutex<()>,
    /// Bumped on every stop/spawn so stale crash watchers exit instead of watching the new child.
    start_generation: Arc<AtomicU64>,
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
            start_lock: tokio::sync::Mutex::new(()),
            start_generation: Arc::new(AtomicU64::new(0)),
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

    /// Ensures `robigusd` is running and healthy. Attaches if already live on `host:port`,
    /// otherwise spawns `cfg.executable` bound to a Win32 Job Object. Calls made while another
    /// startup is in progress wait for it instead of killing the loading server.
    pub async fn ensure_started(
        &self,
        cfg: &LlamaServerConfig,
        log_tx: Option<mpsc::UnboundedSender<String>>,
    ) -> Result<LlamaProps> {
        let _guard = self.start_lock.lock().await;
        self.ensure_started_unlocked(cfg, log_tx).await
    }

    /// Fetches robigusd props, tolerating a few transient failures right after the server starts
    /// listening. A poisoned `LlamaProps::default()` (empty capabilities, wrong `n_ctx`) would
    /// silently disable the reasoning controls and skew every compaction threshold.
    async fn fetch_props_with_retry(
        &self,
        base_url: &str,
        expected_id: Option<&str>,
        is_robigusd: bool,
    ) -> Result<LlamaProps> {
        let mut last_err = None;
        for attempt in 0..4 {
            let res = if is_robigusd {
                fetch_props(&self.http, base_url, expected_id).await
            } else {
                fetch_backend_props(&self.http, base_url, expected_id, false).await
            };
            match res {
                Ok(props) => return Ok(props),
                Err(e) => {
                    last_err = Some(e);
                    if attempt < 3 {
                        tokio::time::sleep(Duration::from_millis(300)).await;
                    }
                }
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("server props unreachable")))
    }

    async fn ensure_started_unlocked(
        &self,
        cfg: &LlamaServerConfig,
        log_tx: Option<mpsc::UnboundedSender<String>>,
    ) -> Result<LlamaProps> {
        let base_url = cfg.base_url();

        if self.probe_health(&base_url).await {
            let props = self.prepare_model(cfg, &base_url, log_tx.as_ref()).await?;
            *self.props.lock() = Some(props.clone());
            let managed = self.child.lock().is_some();
            *self.state.lock() = LlamaServerState::Healthy { managed };
            if let Some(tx) = &log_tx {
                let _ = tx.send(format!(
                    "[robigus] Attached to running robigusd at {base_url} (model: {})",
                    props.model_alias
                ));
            }
            return Ok(props);
        }

        if !cfg.executable.exists() {
            let msg = format!(
                "robigusd executable not found: {}",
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
        let backend_tag = if cfg.is_robigusd() {
            "robigus"
        } else {
            "llama"
        };
        if let Some(tx) = &log_tx {
            let _ = tx.send(format!(
                "[{backend_tag}] Spawning: {} {}",
                cfg.executable.display(),
                args.join(" ")
            ));
        }
        info!("Spawning {backend_tag} server with {} args", args.len());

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
            warn!("Failed to assign robigusd PID {pid} to Job Object: {e}");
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

        self.start_generation.fetch_add(1, Ordering::SeqCst);
        *self.child.lock() = Some(ManagedChild { child, _job: job });
        self.spawn_exit_watcher();

        // Poll /health up to 180s (robigusd itself is quick to listen; the model
        // load happens afterwards through the admin route).
        let deadline = tokio::time::Instant::now() + Duration::from_secs(180);
        loop {
            if self.probe_health(&base_url).await {
                // A load failure must not leave the freshly-spawned child
                // running while the manager reports Error (the /health
                // deadline path below stops it, so mirror that here).
                let props = match self.prepare_model(cfg, &base_url, log_tx.as_ref()).await {
                    Ok(props) => props,
                    Err(e) => {
                        self.stop().await;
                        // `stop()` reports `Stopped`: keep the failure visible.
                        *self.state.lock() = LlamaServerState::Error(e.to_string());
                        bail!(e);
                    }
                };
                *self.props.lock() = Some(props.clone());
                *self.state.lock() = LlamaServerState::Healthy { managed: true };
                if let Some(tx) = &log_tx {
                    let _ = tx.send(format!(
                        "[robigus] Ready at {base_url} (ctx={}, thinking={})",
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
                bail!("robigusd startup cancelled (stopped externally)");
            }
            if let Some(status) = exited {
                *self.child.lock() = None;
                let msg = format!("robigusd exited early with status {status}");
                *self.state.lock() = LlamaServerState::Error(msg.clone());
                bail!(msg);
            }

            if tokio::time::Instant::now() >= deadline {
                self.stop().await;
                let msg = "Timed out waiting 180s for robigusd /health".to_owned();
                *self.state.lock() = LlamaServerState::Error(msg.clone());
                bail!(msg);
            }

            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }

    /// Stops any managed `robigusd` child process cleanly.
    pub async fn stop(&self) {
        self.start_generation.fetch_add(1, Ordering::SeqCst);
        let managed = self.child.lock().take();
        if let Some(mut m) = managed {
            let _ = m.child.kill().await;
            let _ = m.child.wait().await;
        }
        *self.props.lock() = None;
        *self.state.lock() = LlamaServerState::Stopped;
    }

    /// Watches the managed child so a crash mid-session surfaces immediately as an `Error`
    /// state instead of a `Healthy` badge frozen on stale telemetry forever.
    fn spawn_exit_watcher(&self) {
        let child = Arc::clone(&self.child);
        let state = Arc::clone(&self.state);
        let props = Arc::clone(&self.props);
        let generation = Arc::clone(&self.start_generation);
        let watch_generation = generation.load(Ordering::SeqCst);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(2)).await;
                if generation.load(Ordering::SeqCst) != watch_generation {
                    return; // stopped or replaced by a newer spawn
                }
                // Probe the child under the lock, then release it BEFORE any
                // mutation: parking_lot is non-reentrant and re-locking
                // `child` while `guard` lives would deadlock this task (and
                // freeze every later stop/restart).
                let exited = {
                    let mut guard = child.lock();
                    match guard.as_mut() {
                        Some(managed) => managed.child.try_wait().ok().flatten(),
                        None => return,
                    }
                };
                if let Some(status) = exited {
                    *child.lock() = None;
                    *props.lock() = None;
                    *state.lock() = LlamaServerState::Error(format!("robigusd exited: {status}"));
                    warn!("managed robigusd exited unexpectedly: {status}");
                    return;
                }
            }
        });
    }

    /// Restarts `robigusd` with potentially updated configuration.
    pub async fn restart(
        &self,
        cfg: &LlamaServerConfig,
        log_tx: Option<mpsc::UnboundedSender<String>>,
    ) -> Result<LlamaProps> {
        let _guard = self.start_lock.lock().await;
        let was_managed = self.child.lock().is_some();
        self.stop().await;
        let base_url = cfg.base_url();
        if !was_managed && self.probe_health(&base_url).await {
            // `stop()` has no external process to kill: a plain re-attach would pretend to
            // restart while nothing (new context size, new model…) actually changed.
            bail!(
                "robigusd at {base_url} is external (not managed by rust-harness); stop it manually or change the configured port before restarting"
            );
        }
        self.ensure_started_unlocked(cfg, log_tx).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_llama_server_args() {
        let cfg = LlamaServerConfig {
            executable: std::path::PathBuf::from(r"C:\llama.cpp\llama-server.exe"),
            ..LlamaServerConfig::default()
        };
        assert!(!cfg.is_robigusd());
        let args = build_server_args(&cfg);
        assert!(args.windows(2).any(|w| w == ["--port", "9931"]));
        assert!(args.windows(2).any(|w| w == ["-c", "32768"]));
        assert!(args.windows(2).any(|w| w == ["-ctk", "q8_0"]));
        assert!(args.windows(2).any(|w| w == ["-ctv", "q8_0"]));
        assert!(args.windows(2).any(|w| w == ["--fit", "on"]));
        assert!(args.iter().any(|a| a == "--jinja"));
    }

    #[test]
    fn builds_robigusd_args_from_config() {
        let mut cfg = LlamaServerConfig::default();
        assert!(cfg.is_robigusd());
        let args = build_server_args(&cfg);
        let models_dir = cfg
            .model_path
            .parent()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert!(args.windows(2).any(|w| w == ["--models-dir", &models_dir]));
        assert!(args.windows(2).any(|w| w == ["--port", "9931"]));
        assert!(args.windows(2).any(|w| w == ["--max-ctx", "32768"]));
        // sleep_idle_seconds == 0 means "never unload": robigusd would fall back to
        // its 120 s default on a literal 0, so the args must carry a huge value.
        assert!(
            args.windows(2)
                .any(|w| w == ["--sleep-idle-seconds", "999999999"])
        );

        cfg.sleep_idle_seconds = 600;
        let args = build_server_args(&cfg);
        assert!(
            args.windows(2)
                .any(|w| w == ["--sleep-idle-seconds", "600"])
        );
    }
}
