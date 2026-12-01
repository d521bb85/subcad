//! Warm per-project JSON-RPC 2.0 daemon host, endpoint hashing, lockfile
//! synchronization, and cross-platform socket / named-pipe transport.

use crate::protocol::{
    decode_response_line, encode_request_line, read_frame_line, BuildParams, BuildResult,
    JsonRpcId, PingParams, PingResult, ProtocolError, ShutdownParams, ShutdownResult, WorkerError,
    MAX_RPC_FRAME_BYTES, METHOD_BUILD, METHOD_PING, METHOD_SHUTDOWN,
};
use crate::provision::venv_python_path;
use crate::sha256::sha256_hex;
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use subcad_core::{CadConfig, SandboxConfig};
use thiserror::Error;

pub const ENDPOINT_HASH_PREFIX_LEN: usize = 16;
pub const UNIX_SUN_PATH_MAX_BYTES: usize = 103; // macOS sockaddr_un.sun_path[104] minus NUL
pub const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 900;
pub const DEFAULT_STARTUP_TIMEOUT_SECS: u64 = 30;
pub const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 60;
const MAX_CRASH_STDERR_BYTES: usize = 64 * 1024;

static NEXT_RPC_ID: AtomicI64 = AtomicI64::new(1);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerEndpoint {
    pub project_dir: PathBuf,
    pub hash_full: String,
    pub hash_prefix: String,
    pub socket_path: PathBuf,
    pub pipe_name: Option<String>,
    pub lock_path: PathBuf,
    pub stderr_log_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct WorkerLaunchContext {
    pub project_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub python_sdk_dir: Option<PathBuf>,
    pub python_bin: PathBuf,
    pub python_real_bin: Option<PathBuf>,
    pub endpoint: WorkerEndpoint,
    pub sandbox_config: SandboxConfig,
}

#[derive(Debug, Error)]
#[error("sandbox hook failed: {0}")]
pub struct WorkerHookError(pub String);

/// Extension seam for M2 (`subcad-sandbox`) to wrap worker spawning and attach
/// OS-level sandboxing/watchdogs without changing `subcad-worker-host` APIs.
pub trait SandboxHook: Send + Sync {
    fn prepare_command(
        &self,
        cmd: &mut Command,
        ctx: &WorkerLaunchContext,
    ) -> Result<(), WorkerHookError>;

    fn on_spawned(&self, _child: &Child, _ctx: &WorkerLaunchContext) -> Result<(), WorkerHookError> {
        Ok(())
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NoopSandboxHook;

impl SandboxHook for NoopSandboxHook {
    fn prepare_command(
        &self,
        _cmd: &mut Command,
        _ctx: &WorkerLaunchContext,
    ) -> Result<(), WorkerHookError> {
        Ok(())
    }
}

#[derive(Clone)]
pub struct WorkerHostConfig {
    pub project_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub python_sdk_dir: Option<PathBuf>,
    pub python_bin: Option<PathBuf>,
    pub idle_timeout: Duration,
    pub startup_timeout: Duration,
    pub request_timeout: Duration,
    pub retry_on_transport_drop: bool,
    pub socket_dir: Option<PathBuf>,
    pub endpoint_hash_override: Option<String>,
    pub sandbox_config: SandboxConfig,
    pub sandbox_hook: Arc<dyn SandboxHook>,
}

impl std::fmt::Debug for WorkerHostConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerHostConfig")
            .field("project_dir", &self.project_dir)
            .field("runtime_dir", &self.runtime_dir)
            .field("python_sdk_dir", &self.python_sdk_dir)
            .field("python_bin", &self.python_bin)
            .field("idle_timeout", &self.idle_timeout)
            .field("startup_timeout", &self.startup_timeout)
            .field("request_timeout", &self.request_timeout)
            .field("retry_on_transport_drop", &self.retry_on_transport_drop)
            .field("socket_dir", &self.socket_dir)
            .field("endpoint_hash_override", &self.endpoint_hash_override)
            .field("sandbox_config", &self.sandbox_config)
            .finish()
    }
}

impl WorkerHostConfig {
    pub fn new(project_dir: impl Into<PathBuf>, runtime_dir: impl Into<PathBuf>) -> Self {
        Self {
            project_dir: project_dir.into(),
            runtime_dir: runtime_dir.into(),
            python_sdk_dir: None,
            python_bin: None,
            idle_timeout: Duration::from_secs(DEFAULT_IDLE_TIMEOUT_SECS),
            startup_timeout: Duration::from_secs(DEFAULT_STARTUP_TIMEOUT_SECS),
            request_timeout: Duration::from_secs(DEFAULT_REQUEST_TIMEOUT_SECS),
            retry_on_transport_drop: true,
            socket_dir: None,
            endpoint_hash_override: None,
            sandbox_config: SandboxConfig::default(),
            sandbox_hook: Arc::new(NoopSandboxHook),
        }
    }

    pub fn with_cad_config(mut self, cfg: &CadConfig) -> Self {
        self.sandbox_config = cfg.sandbox.clone();
        let min_req = Duration::from_secs(cfg.sandbox.cpu_timeout_secs.saturating_add(15));
        if self.request_timeout < min_req {
            self.request_timeout = min_req;
        }
        self
    }
}

#[derive(Debug, Error)]
pub enum WorkerHostError {
    #[error("invalid project directory '{path}': {reason}")]
    InvalidProjectDir { path: PathBuf, reason: String },
    #[error("invalid endpoint hash override '{0}': must be 1..=32 ASCII [A-Za-z0-9_-] characters")]
    InvalidEndpointOverride(String),
    #[error("Unix socket path '{path}' is {len} bytes, exceeding SUN_LEN limit of {max} bytes")]
    EndpointPathTooLong {
        path: PathBuf,
        len: usize,
        max: usize,
    },
    #[error("worker Python executable not found at '{0}' (run runtime provisioning first)")]
    PythonNotFound(PathBuf),
    #[error("timed out waiting for worker startup lock '{path}' after {timeout:?}")]
    LockTimeout { path: PathBuf, timeout: Duration },
    #[error("worker crashed during startup (exit code {exit_code:?}):\n{stderr}")]
    WorkerCrashedOnStartup {
        exit_code: Option<i32>,
        stderr: String,
    },
    #[error("timed out waiting {timeout:?} for worker readiness:\n{stderr}")]
    StartupTimeout { timeout: Duration, stderr: String },
    #[error(transparent)]
    SandboxHook(#[from] WorkerHookError),
    #[error(transparent)]
    Protocol(#[from] ProtocolError),
    #[error(transparent)]
    Rpc(#[from] WorkerError),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// Canonicalizes a project directory so symlinks (e.g. `/var` vs `/private/var` on macOS)
/// and Windows verbatim prefixes produce a deterministic SHA-256 endpoint hash.
pub fn canonicalize_project_dir(project_dir: &Path) -> Result<PathBuf, WorkerHostError> {
    if !project_dir.exists() {
        return Err(WorkerHostError::InvalidProjectDir {
            path: project_dir.to_path_buf(),
            reason: "directory does not exist".to_string(),
        });
    }
    if !project_dir.is_dir() {
        return Err(WorkerHostError::InvalidProjectDir {
            path: project_dir.to_path_buf(),
            reason: "path is not a directory".to_string(),
        });
    }
    let canon = fs::canonicalize(project_dir).map_err(|source| WorkerHostError::Io {
        path: project_dir.to_path_buf(),
        source,
    })?;

    #[cfg(windows)]
    {
        return Ok(normalize_windows_canonical_path(&canon));
    }
    #[cfg(not(windows))]
    {
        Ok(canon)
    }
}

#[cfg(any(windows, test))]
fn normalize_windows_canonical_path(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    let stripped = if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        s.into_owned()
    };

    let mut chars = stripped.chars();
    if let (Some(drive), Some(':')) = (chars.next(), chars.next()) {
        if drive.is_ascii_alphabetic() {
            let rest: String = chars.collect();
            return PathBuf::from(format!("{}:{rest}", drive.to_ascii_uppercase()));
        }
    }
    PathBuf::from(stripped)
}

fn validate_endpoint_override(raw: &str) -> Result<String, WorkerHostError> {
    if raw.is_empty()
        || raw.len() > 32
        || !raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(WorkerHostError::InvalidEndpointOverride(raw.to_string()));
    }
    Ok(raw.to_string())
}

impl WorkerEndpoint {
    pub fn for_project(
        project_dir: &Path,
        socket_dir: Option<&Path>,
        endpoint_hash_override: Option<&str>,
    ) -> Result<Self, WorkerHostError> {
        let canon = canonicalize_project_dir(project_dir)?;
        let hash_full = sha256_hex(canon.to_string_lossy().as_bytes());
        let hash_prefix = match endpoint_hash_override {
            Some(ov) => validate_endpoint_override(ov)?,
            None => hash_full[..ENDPOINT_HASH_PREFIX_LEN].to_string(),
        };

        #[cfg(unix)]
        {
            let base = socket_dir
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("/tmp"));
            let socket_path = base.join(format!("subcad-worker-{hash_prefix}.sock"));
            let byte_len = socket_path.as_os_str().as_encoded_bytes().len();
            if byte_len > UNIX_SUN_PATH_MAX_BYTES {
                return Err(WorkerHostError::EndpointPathTooLong {
                    path: socket_path,
                    len: byte_len,
                    max: UNIX_SUN_PATH_MAX_BYTES,
                });
            }
            let lock_path = base.join(format!("subcad-worker-{hash_prefix}.lock"));
            let stderr_log_path = base.join(format!("subcad-worker-{hash_prefix}.log"));
            Ok(Self {
                project_dir: canon,
                hash_full,
                hash_prefix,
                socket_path,
                pipe_name: None,
                lock_path,
                stderr_log_path,
            })
        }

        #[cfg(windows)]
        {
            let base = socket_dir
                .map(Path::to_path_buf)
                .unwrap_or_else(std::env::temp_dir);
            let pipe_suffix = if let (Some(dir), None) = (socket_dir, endpoint_hash_override) {
                let dir_hash = sha256_hex(dir.to_string_lossy().as_bytes());
                format!("{hash_prefix}-{}", &dir_hash[..8])
            } else {
                hash_prefix.clone()
            };
            let pipe_name = Some(format!(r"\\.\pipe\subcad-worker-{pipe_suffix}"));
            let socket_path = base.join(format!("subcad-worker-{hash_prefix}.sock"));
            let lock_path = base.join(format!("subcad-worker-{hash_prefix}.lock"));
            let stderr_log_path = base.join(format!("subcad-worker-{hash_prefix}.log"));
            Ok(Self {
                project_dir: canon,
                hash_full,
                hash_prefix,
                socket_path,
                pipe_name,
                lock_path,
                stderr_log_path,
            })
        }
    }
}

pub struct WorkerClient {
    config: WorkerHostConfig,
    endpoint: WorkerEndpoint,
}

impl WorkerClient {
    pub fn new(config: WorkerHostConfig) -> Result<Self, WorkerHostError> {
        let endpoint = WorkerEndpoint::for_project(
            &config.project_dir,
            config.socket_dir.as_deref(),
            config.endpoint_hash_override.as_deref(),
        )?;
        Ok(Self { config, endpoint })
    }

    pub fn endpoint(&self) -> &WorkerEndpoint {
        &self.endpoint
    }

    pub fn config(&self) -> &WorkerHostConfig {
        &self.config
    }

    /// Probes the warm worker without spawning one if absent.
    pub fn try_ping(&self) -> Result<Option<PingResult>, WorkerHostError> {
        self.try_ping_with_timeout(Duration::from_secs(2))
    }

    fn try_ping_with_timeout(&self, timeout: Duration) -> Result<Option<PingResult>, WorkerHostError> {
        match connect_endpoint(&self.endpoint, timeout) {
            Ok(mut stream) => {
                match execute_rpc::<PingParams, PingResult>(&mut stream, METHOD_PING, Some(&PingParams {})) {
                    Ok(Ok(ping)) => Ok(Some(ping)),
                    Ok(Err(rpc_err)) => Err(WorkerHostError::Rpc(rpc_err)),
                    Err(ProtocolError::ConnectionClosed) => Ok(None),
                    Err(ProtocolError::Io(e)) if is_dead_transport_io(&e) => Ok(None),
                    Err(other) => Err(WorkerHostError::Protocol(other)),
                }
            }
            Err(e) if is_not_running_connect_err(&e) => Ok(None),
            Err(e) => Err(WorkerHostError::Io {
                path: self.endpoint.socket_path.clone(),
                source: e,
            }),
        }
    }

    fn probe_running_worker_until(&self, deadline: Instant) -> Result<Option<PingResult>, WorkerHostError> {
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let attempt_timeout = remaining
                .min(Duration::from_secs(5))
                .max(Duration::from_millis(100));
            match self.try_ping_with_timeout(attempt_timeout) {
                Ok(opt) => return Ok(opt),
                Err(err) if is_busy_worker_err(&err) && Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Ensures the warm project worker is running, spawning one under the startup lock if needed.
    pub fn ensure_worker_running(&self) -> Result<PingResult, WorkerHostError> {
        let busy_deadline =
            Instant::now() + self.config.startup_timeout.max(self.config.request_timeout);
        // Fast path without lock (waits cleanly if an active worker is busy serving a request)
        if let Some(ping) = self.probe_running_worker_until(busy_deadline)? {
            return Ok(ping);
        }

        let _lock = StartupLockGuard::acquire(&self.endpoint.lock_path, self.config.startup_timeout)?;

        // Re-check inside lock in case another process just spawned the worker
        let lock_busy_deadline =
            Instant::now() + self.config.startup_timeout.max(self.config.request_timeout);
        if let Some(ping) = self.probe_running_worker_until(lock_busy_deadline)? {
            return Ok(ping);
        }

        #[cfg(unix)]
        if self.endpoint.socket_path.exists() {
            let _ = fs::remove_file(&self.endpoint.socket_path);
        }

        self.spawn_and_wait_ready()
    }

    pub fn ping(&self) -> Result<PingResult, WorkerHostError> {
        self.ensure_worker_running()
    }

    pub fn build(&self, params: &BuildParams) -> Result<BuildResult, WorkerHostError> {
        self.ensure_worker_running()?;

        match self.send_rpc_once::<BuildParams, BuildResult>(METHOD_BUILD, Some(params)) {
            Ok(res) => Ok(res),
            Err(err)
                if self.config.retry_on_transport_drop && is_retryable_transport_failure(&err) =>
            {
                // Worker may have exited due to idle timeout or crash just before request;
                // ensure_worker_running safely cleans stale sockets under StartupLockGuard.
                self.ensure_worker_running()?;
                self.send_rpc_once::<BuildParams, BuildResult>(METHOD_BUILD, Some(params))
            }
            Err(err) => Err(err),
        }
    }

    pub fn build_project(
        &self,
        cad_config: &CadConfig,
        config_name: Option<&str>,
    ) -> Result<BuildResult, WorkerHostError> {
        let params = BuildParams::from_cad_config(
            self.endpoint.project_dir.to_string_lossy().into_owned(),
            config_name.map(str::to_string),
            cad_config,
        )?;
        self.build(&params)
    }

    /// Gracefully shuts down the warm worker if running and guarantees socket cleanup on POSIX.
    pub fn shutdown(&self) -> Result<Option<ShutdownResult>, WorkerHostError> {
        let _lock = StartupLockGuard::acquire(&self.endpoint.lock_path, self.config.startup_timeout)?;

        let stream_res = connect_endpoint(&self.endpoint, Duration::from_secs(2));
        let mut stream = match stream_res {
            Ok(s) => s,
            Err(e) if is_not_running_connect_err(&e) => {
                #[cfg(unix)]
                {
                    let _ = fs::remove_file(&self.endpoint.socket_path);
                }
                return Ok(None);
            }
            Err(e) => {
                return Err(WorkerHostError::Io {
                    path: self.endpoint.socket_path.clone(),
                    source: e,
                });
            }
        };

        let shutdown_res =
            execute_rpc::<ShutdownParams, ShutdownResult>(&mut stream, METHOD_SHUTDOWN, Some(&ShutdownParams {}));
        drop(stream);

        let result = match shutdown_res {
            Ok(Ok(sd)) => Some(sd),
            Ok(Err(rpc_err)) => return Err(WorkerHostError::Rpc(rpc_err)),
            Err(ProtocolError::ConnectionClosed) => None,
            Err(ProtocolError::Io(e)) if is_dead_transport_io(&e) => None,
            Err(other) => return Err(WorkerHostError::Protocol(other)),
        };

        // Wait briefly for worker process to unlink socket cleanly, then enforce cleanup.
        #[cfg(unix)]
        {
            let deadline = Instant::now() + Duration::from_secs(2);
            while self.endpoint.socket_path.exists() && Instant::now() < deadline {
                if connect_endpoint(&self.endpoint, Duration::from_millis(100)).is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            if self.endpoint.socket_path.exists() {
                match fs::remove_file(&self.endpoint.socket_path) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => {
                        return Err(WorkerHostError::Io {
                            path: self.endpoint.socket_path.clone(),
                            source: e,
                        });
                    }
                }
            }
        }

        Ok(result)
    }

    fn send_rpc_once<P: Serialize, R: DeserializeOwned>(
        &self,
        method: &str,
        params: Option<&P>,
    ) -> Result<R, WorkerHostError> {
        let mut stream = connect_endpoint(&self.endpoint, self.config.request_timeout).map_err(|e| {
            if is_not_running_connect_err(&e) {
                WorkerHostError::Protocol(ProtocolError::ConnectionClosed)
            } else {
                WorkerHostError::Io {
                    path: self.endpoint.socket_path.clone(),
                    source: e,
                }
            }
        })?;
        match execute_rpc::<P, R>(&mut stream, method, params) {
            Ok(Ok(res)) => Ok(res),
            Ok(Err(worker_err)) => Err(WorkerHostError::Rpc(worker_err)),
            Err(proto_err) => Err(WorkerHostError::Protocol(proto_err)),
        }
    }

    fn resolve_python_bin(&self) -> Result<PathBuf, WorkerHostError> {
        let py = self
            .config
            .python_bin
            .clone()
            .unwrap_or_else(|| venv_python_path(&self.config.runtime_dir.join("venv")));
        if !py.is_file() {
            return Err(WorkerHostError::PythonNotFound(py));
        }
        Ok(py)
    }

    fn spawn_and_wait_ready(&self) -> Result<PingResult, WorkerHostError> {
        let python_bin = self.resolve_python_bin()?;
        let python_real_bin = fs::canonicalize(&python_bin).ok();

        let mut cmd = Command::new(&python_bin);
        cmd.arg("-m").arg("subcad_worker.server");
        #[cfg(unix)]
        {
            cmd.arg("--socket").arg(&self.endpoint.socket_path);
        }
        #[cfg(windows)]
        {
            let pipe = self
                .endpoint
                .pipe_name
                .as_deref()
                .expect("Windows endpoint must have pipe_name");
            cmd.arg("--pipe").arg(pipe);
        }
        cmd.arg("--project-dir").arg(&self.endpoint.project_dir);
        let idle_arg = format_idle_timeout_arg(self.config.idle_timeout);
        cmd.arg("--idle-timeout").arg(idle_arg);

        cmd.current_dir(&self.endpoint.project_dir);
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("PYTHONDONTWRITEBYTECODE", "1");
        if let Some(sdk_dir) = &self.config.python_sdk_dir {
            let mut paths = vec![sdk_dir.clone()];
            if let Some(existing) = std::env::var_os("PYTHONPATH") {
                paths.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(paths) {
                cmd.env("PYTHONPATH", joined);
            }
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x00000200;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            cmd.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
        }

        let launch_ctx = WorkerLaunchContext {
            project_dir: self.endpoint.project_dir.clone(),
            runtime_dir: self.config.runtime_dir.clone(),
            python_sdk_dir: self.config.python_sdk_dir.clone(),
            python_bin: python_bin.clone(),
            python_real_bin,
            endpoint: self.endpoint.clone(),
            sandbox_config: self.config.sandbox_config.clone(),
        };
        self.config.sandbox_hook.prepare_command(&mut cmd, &launch_ctx)?;

        if let Some(parent) = self.endpoint.stderr_log_path.parent() {
            fs::create_dir_all(parent).map_err(|source| WorkerHostError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let stderr_file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.endpoint.stderr_log_path)
            .map_err(|source| WorkerHostError::Io {
                path: self.endpoint.stderr_log_path.clone(),
                source,
            })?;

        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::null());
        cmd.stderr(Stdio::from(stderr_file));

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            unsafe {
                cmd.pre_exec(|| {
                    if libc::setsid() == -1 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }

        let spawn_program = PathBuf::from(cmd.get_program());
        let mut child = cmd.spawn().map_err(|source| WorkerHostError::Io {
            path: spawn_program,
            source,
        })?;
        self.config.sandbox_hook.on_spawned(&child, &launch_ctx)?;

        let deadline = Instant::now() + self.config.startup_timeout;
        loop {
            if let Some(status) = child.try_wait().map_err(|source| WorkerHostError::Io {
                path: self.endpoint.stderr_log_path.clone(),
                source,
            })? {
                let stderr = read_capped_stderr(&self.endpoint.stderr_log_path);
                return Err(WorkerHostError::WorkerCrashedOnStartup {
                    exit_code: status.code(),
                    stderr,
                });
            }

            let remaining = deadline.saturating_duration_since(Instant::now());
            let ping_timeout = remaining
                .min(Duration::from_secs(5))
                .max(Duration::from_millis(50));
            if let Ok(Some(ping)) = self.try_ping_with_timeout(ping_timeout) {
                // Reap child in background thread so long-lived hosts (desktop/tests) leave no zombies.
                std::thread::spawn(move || {
                    let _ = child.wait();
                });
                return Ok(ping);
            }

            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                let stderr = read_capped_stderr(&self.endpoint.stderr_log_path);
                return Err(WorkerHostError::StartupTimeout {
                    timeout: self.config.startup_timeout,
                    stderr,
                });
            }

            std::thread::sleep(Duration::from_millis(25));
        }
    }
}

fn format_idle_timeout_arg(idle_timeout: Duration) -> String {
    if idle_timeout.is_zero() {
        "0".to_string()
    } else {
        format!("{:.3}", idle_timeout.as_secs_f64().max(0.001))
    }
}

fn read_capped_stderr(path: &Path) -> String {
    let Ok(mut f) = File::open(path) else {
        return String::new();
    };
    let mut buf = Vec::new();
    let _ = Read::by_ref(&mut f)
        .take(MAX_CRASH_STDERR_BYTES as u64)
        .read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).trim().to_string()
}

fn is_not_running_connect_err(err: &io::Error) -> bool {
    if matches!(
        err.kind(),
        io::ErrorKind::NotFound
            | io::ErrorKind::ConnectionRefused
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
    ) {
        return true;
    }
    #[cfg(unix)]
    if err.raw_os_error() == Some(libc::ENOTSOCK) {
        return true;
    }
    false
}

fn is_dead_transport_io(err: &io::Error) -> bool {
    if matches!(
        err.kind(),
        io::ErrorKind::BrokenPipe
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::UnexpectedEof
            | io::ErrorKind::ConnectionRefused
            | io::ErrorKind::NotFound
    ) {
        return true;
    }
    #[cfg(unix)]
    if err.raw_os_error() == Some(libc::ENOTSOCK) {
        return true;
    }
    false
}

fn is_busy_transport_io(err: &io::Error) -> bool {
    if matches!(
        err.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    ) {
        return true;
    }
    #[cfg(windows)]
    if err.raw_os_error() == Some(windows_sys::Win32::Foundation::ERROR_PIPE_BUSY as i32) {
        return true;
    }
    false
}

fn is_busy_worker_err(err: &WorkerHostError) -> bool {
    match err {
        WorkerHostError::Protocol(ProtocolError::Io(io_err)) => is_busy_transport_io(io_err),
        WorkerHostError::Io { source, .. } => is_busy_transport_io(source),
        _ => false,
    }
}

fn is_retryable_transport_failure(err: &WorkerHostError) -> bool {
    match err {
        WorkerHostError::Protocol(ProtocolError::ConnectionClosed) => true,
        WorkerHostError::Protocol(ProtocolError::Io(io_err)) => is_dead_transport_io(io_err),
        _ => false,
    }
}

pub(crate) fn execute_rpc<P: Serialize, R: DeserializeOwned>(
    stream: &mut (impl Read + Write),
    method: &str,
    params: Option<&P>,
) -> Result<Result<R, WorkerError>, ProtocolError> {
    let req_id = JsonRpcId::Number(NEXT_RPC_ID.fetch_add(1, Ordering::Relaxed));
    let frame = encode_request_line(&req_id, method, params)?;
    stream.write_all(frame.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let resp_line = read_frame_line(&mut reader, MAX_RPC_FRAME_BYTES)?;
    decode_response_line(&resp_line, &req_id)
}

trait RpcStream: Read + Write {}
impl<T: Read + Write> RpcStream for T {}

#[cfg(unix)]
fn connect_endpoint(endpoint: &WorkerEndpoint, timeout: Duration) -> io::Result<Box<dyn RpcStream>> {
    use std::os::unix::net::UnixStream;
    let stream = UnixStream::connect(&endpoint.socket_path)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    Ok(Box::new(stream))
}

#[cfg(windows)]
fn connect_endpoint(endpoint: &WorkerEndpoint, timeout: Duration) -> io::Result<Box<dyn RpcStream>> {
    let pipe_name = endpoint
        .pipe_name
        .as_deref()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing pipe_name"))?;
    let pipe = WindowsNamedPipeStream::connect(pipe_name, timeout)?;
    Ok(Box::new(pipe))
}

#[cfg(windows)]
struct WindowsNamedPipeStream {
    handle: windows_sys::Win32::Foundation::HANDLE,
    timeout_ms: u32,
}

#[cfg(windows)]
impl WindowsNamedPipeStream {
    fn connect(pipe_name: &str, timeout: Duration) -> io::Result<Self> {
        use std::ffi::OsString;
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Foundation::{
            ERROR_FILE_NOT_FOUND, ERROR_PIPE_BUSY, GENERIC_READ, GENERIC_WRITE, INVALID_HANDLE_VALUE,
        };
        use windows_sys::Win32::Storage::FileSystem::{
            CreateFileW, FILE_FLAG_OVERLAPPED, OPEN_EXISTING,
        };
        use windows_sys::Win32::System::Pipes::WaitNamedPipeW;

        let wide: Vec<u16> = OsString::from(pipe_name)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let timeout_ms = timeout.as_millis().min(u32::MAX as u128) as u32;
        let deadline = Instant::now() + timeout;

        loop {
            let handle = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    0,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED,
                    std::ptr::null_mut(),
                )
            };
            if handle != INVALID_HANDLE_VALUE {
                return Ok(Self { handle, timeout_ms });
            }
            let err = io::Error::last_os_error();
            let raw_err = err.raw_os_error().unwrap_or(0) as u32;
            if raw_err == ERROR_FILE_NOT_FOUND {
                return Err(io::Error::new(io::ErrorKind::NotFound, err));
            }
            if raw_err == ERROR_PIPE_BUSY && Instant::now() < deadline {
                let rem = deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis()
                    .clamp(1, 500) as u32;
                unsafe {
                    WaitNamedPipeW(wide.as_ptr(), rem);
                }
                continue;
            }
            return Err(err);
        }
    }

    fn overlapped_io(&self, is_write: bool, buf_ptr: *mut u8, len: usize) -> io::Result<usize> {
        use windows_sys::Win32::Foundation::{
            CloseHandle, GetLastError, ERROR_BROKEN_PIPE, ERROR_IO_PENDING, WAIT_OBJECT_0,
            WAIT_TIMEOUT,
        };
        use windows_sys::Win32::Storage::FileSystem::{ReadFile, WriteFile};
        use windows_sys::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        if event.is_null() {
            return Err(io::Error::last_os_error());
        }
        let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
        ov.hEvent = event;
        let mut transferred: u32 = 0;
        let req_len = len.min(u32::MAX as usize) as u32;

        let ok = unsafe {
            if is_write {
                WriteFile(
                    self.handle,
                    buf_ptr as *const u8,
                    req_len,
                    &mut transferred,
                    &mut ov,
                )
            } else {
                ReadFile(self.handle, buf_ptr, req_len, &mut transferred, &mut ov)
            }
        };

        if ok == 0 {
            let err_code = unsafe { GetLastError() };
            if err_code == ERROR_IO_PENDING {
                let wait_rc = unsafe { WaitForSingleObject(event, self.timeout_ms) };
                if wait_rc == WAIT_OBJECT_0 {
                    let res_ok = unsafe {
                        GetOverlappedResult(self.handle, &ov, &mut transferred, 0)
                    };
                    if res_ok == 0 {
                        let res_err = io::Error::last_os_error();
                        unsafe { CloseHandle(event) };
                        if res_err.raw_os_error() == Some(ERROR_BROKEN_PIPE as i32) && !is_write {
                            return Ok(0);
                        }
                        return Err(res_err);
                    }
                } else {
                    // Capture wait status / GetLastError() BEFORE CancelIoEx or CloseHandle overwrites it.
                    let wait_err = if wait_rc == WAIT_TIMEOUT {
                        io::Error::new(io::ErrorKind::TimedOut, "named pipe I/O timed out")
                    } else {
                        io::Error::last_os_error()
                    };
                    // Initiate cancellation and synchronously drain the IRP with bWait=TRUE
                    // before closing the event or dropping stack-allocated `ov` / buffers.
                    unsafe {
                        CancelIoEx(self.handle, &ov);
                    }
                    let drain_ok = unsafe {
                        GetOverlappedResult(self.handle, &ov, &mut transferred, 1)
                    };
                    let drain_err = if drain_ok == 0 {
                        Some(io::Error::last_os_error())
                    } else {
                        None
                    };
                    unsafe {
                        CloseHandle(event);
                    }
                    if drain_ok != 0 {
                        return Ok(transferred as usize);
                    }
                    if let Some(ref derr) = drain_err {
                        if derr.raw_os_error() == Some(ERROR_BROKEN_PIPE as i32) && !is_write {
                            return Ok(0);
                        }
                    }
                    return Err(wait_err);
                }
            } else {
                let os_err = io::Error::from_raw_os_error(err_code as i32);
                unsafe { CloseHandle(event) };
                if err_code == ERROR_BROKEN_PIPE && !is_write {
                    return Ok(0);
                }
                return Err(os_err);
            }
        }

        unsafe { CloseHandle(event) };
        Ok(transferred as usize)
    }
}

#[cfg(windows)]
impl Read for WindowsNamedPipeStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        self.overlapped_io(false, buf.as_mut_ptr(), buf.len())
    }
}

#[cfg(windows)]
impl Write for WindowsNamedPipeStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        self.overlapped_io(true, buf.as_ptr() as *mut u8, buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(windows)]
impl Drop for WindowsNamedPipeStream {
    fn drop(&mut self) {
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.handle);
        }
    }
}

struct StartupLockGuard {
    file: File,
}

impl StartupLockGuard {
    fn acquire(lock_path: &Path, timeout: Duration) -> Result<Self, WorkerHostError> {
        if let Some(parent) = lock_path.parent() {
            fs::create_dir_all(parent).map_err(|source| WorkerHostError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }

        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(lock_path)
            .map_err(|source| WorkerHostError::Io {
                path: lock_path.to_path_buf(),
                source,
            })?;

        let deadline = Instant::now() + timeout;

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let fd = file.as_raw_fd();
            loop {
                let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
                if rc == 0 {
                    break;
                }
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                if err.kind() == io::ErrorKind::WouldBlock {
                    if Instant::now() >= deadline {
                        return Err(WorkerHostError::LockTimeout {
                            path: lock_path.to_path_buf(),
                            timeout,
                        });
                    }
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
                return Err(WorkerHostError::Io {
                    path: lock_path.to_path_buf(),
                    source: err,
                });
            }
        }

        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::{ERROR_LOCK_VIOLATION, HANDLE};
            use windows_sys::Win32::Storage::FileSystem::{
                LockFileEx, LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY,
            };

            let handle = file.as_raw_handle() as HANDLE;
            loop {
                let mut overlapped: windows_sys::Win32::System::IO::OVERLAPPED =
                    unsafe { std::mem::zeroed() };
                let ok = unsafe {
                    LockFileEx(
                        handle,
                        LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                        0,
                        1,
                        0,
                        &mut overlapped,
                    )
                };
                if ok != 0 {
                    break;
                }
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(ERROR_LOCK_VIOLATION as i32) {
                    if Instant::now() >= deadline {
                        return Err(WorkerHostError::LockTimeout {
                            path: lock_path.to_path_buf(),
                            timeout,
                        });
                    }
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
                return Err(WorkerHostError::Io {
                    path: lock_path.to_path_buf(),
                    source: err,
                });
            }
        }

        let _ = file.set_len(0);
        let _ = file.seek(SeekFrom::Start(0));
        let _ = writeln!(file, "pid={}", std::process::id());
        Ok(Self { file })
    }
}

impl Drop for StartupLockGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::HANDLE;
            use windows_sys::Win32::Storage::FileSystem::UnlockFileEx;
            let handle = self.file.as_raw_handle() as HANDLE;
            let mut overlapped: windows_sys::Win32::System::IO::OVERLAPPED =
                unsafe { std::mem::zeroed() };
            unsafe {
                UnlockFileEx(handle, 0, 1, 0, &mut overlapped);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use tempfile::TempDir;

    fn short_tmp_dir(prefix: &str) -> TempDir {
        tempfile::Builder::new()
            .prefix(prefix)
            .tempdir_in("/tmp")
            .unwrap()
    }

    #[test]
    fn windows_verbatim_path_normalization_matches() {
        let p1 = normalize_windows_canonical_path(Path::new(r"\\?\c:\work\subcad"));
        let p2 = normalize_windows_canonical_path(Path::new(r"C:\work\subcad"));
        assert_eq!(p1, p2);
    }

    #[cfg(unix)]
    #[test]
    fn macos_var_symlink_canonicalizes_to_identical_endpoint_hash() {
        let tmp = TempDir::new().unwrap();
        let proj = tmp.path().join("proj");
        fs::create_dir_all(&proj).unwrap();

        let ep1 = WorkerEndpoint::for_project(&proj, Some(Path::new("/tmp")), None).unwrap();
        let canon = fs::canonicalize(&proj).unwrap();
        let ep2 = WorkerEndpoint::for_project(&canon, Some(Path::new("/tmp")), None).unwrap();

        assert_eq!(ep1.hash_full, ep2.hash_full);
        assert_eq!(ep1.socket_path, ep2.socket_path);
        assert!(ep1.socket_path.as_os_str().as_encoded_bytes().len() <= UNIX_SUN_PATH_MAX_BYTES);

        // If /var exists as symlink to /private/var on macOS, verify explicitly
        let link_dir = tmp.path().join("symlink_proj");
        std::os::unix::fs::symlink(&proj, &link_dir).unwrap();
        let ep3 = WorkerEndpoint::for_project(&link_dir, Some(Path::new("/tmp")), None).unwrap();
        assert_eq!(ep1.hash_full, ep3.hash_full);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_socket_path_exceeding_sun_len() {
        let tmp = TempDir::new().unwrap();
        let long_sock_dir = tmp.path().join("a".repeat(90));
        fs::create_dir_all(&long_sock_dir).unwrap();
        let err = WorkerEndpoint::for_project(tmp.path(), Some(&long_sock_dir), None).unwrap_err();
        assert!(matches!(err, WorkerHostError::EndpointPathTooLong { .. }));
    }

    #[cfg(unix)]
    fn write_mock_python_driver(dir: &Path, behavior_py: &str) -> PathBuf {
        let py_exe = ["python3", "/usr/bin/python3"]
            .into_iter()
            .find_map(|cand| {
                let p = Path::new(cand);
                if p.is_absolute() {
                    p.is_file().then(|| p.to_path_buf())
                } else {
                    std::env::var_os("PATH").and_then(|paths| {
                        std::env::split_paths(&paths)
                            .map(|d| d.join(cand))
                            .find(|f| f.is_file())
                    })
                }
            })
            .expect("system python3 needed for mock daemon test");

        let driver = dir.join("mock_python.sh");
        let server_py = dir.join("mock_server.py");
        fs::write(&server_py, behavior_py).unwrap();
        let wrapper = format!(
            "#!/bin/sh\nshift\nshift\nexec \"{}\" \"{}\" \"$@\"\n",
            py_exe.display(),
            server_py.display()
        );
        fs::write(&driver, wrapper).unwrap();
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&driver).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&driver, perms).unwrap();
        driver
    }

    #[cfg(unix)]
    const MOCK_WORKER_PY: &str = r#"
import argparse, json, os, socket, sys

p = argparse.ArgumentParser()
p.add_argument("--socket")
p.add_argument("--pipe")
p.add_argument("--project-dir")
p.add_argument("--idle-timeout")
args = p.parse_args()

sock_path = args.socket
if os.path.exists(sock_path):
    os.unlink(sock_path)

srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(sock_path)
srv.listen(8)

stop = False
try:
    while not stop:
        conn, _ = srv.accept()
        with conn:
            buf = b""
            while not stop:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    req = json.loads(line.decode("utf-8"))
                    m = req["method"]
                    rid = req["id"]
                    if m == "ping":
                        resp = {"jsonrpc": "2.0", "id": rid, "result": {
                            "status": "ok",
                            "pid": os.getpid(),
                            "python": "3.12.11",
                            "build123d_version": "0.13.0",
                        }}
                    elif m == "build":
                        resp = {"jsonrpc": "2.0", "id": rid, "error": {
                            "code": -32601,
                            "message": "not implemented",
                            "data": {"code": "NOT_IMPLEMENTED", "message": "not implemented", "file": None, "line": None, "traceback": None},
                        }}
                    elif m == "shutdown":
                        resp = {"jsonrpc": "2.0", "id": rid, "result": {"status": "shutting_down"}}
                        stop = True
                    else:
                        resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown"}}
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
finally:
    srv.close()
    if os.path.exists(sock_path):
        os.unlink(sock_path)
"#;

    #[cfg(unix)]
    #[test]
    fn mock_daemon_warm_reuse_concurrency_stale_socket_respawn_and_shutdown() {
        let tmp = short_tmp_dir("scw");
        let proj = tmp.path().join("proj");
        let rt_dir = tmp.path().join("rt");
        let sock_dir = tmp.path().join("s");
        fs::create_dir_all(&proj).unwrap();
        fs::create_dir_all(&rt_dir).unwrap();
        fs::create_dir_all(&sock_dir).unwrap();

        let mock_py = write_mock_python_driver(tmp.path(), MOCK_WORKER_PY);
        let mut cfg = WorkerHostConfig::new(&proj, &rt_dir);
        cfg.python_bin = Some(mock_py);
        cfg.socket_dir = Some(sock_dir.clone());
        cfg.startup_timeout = Duration::from_secs(10);

        let client = WorkerClient::new(cfg.clone()).unwrap();

        // 1a. Leave a real stale unconnected UDS socket on disk; try_ping returns None and ensure_worker_running unlinks it
        {
            let _stale_listener =
                std::os::unix::net::UnixListener::bind(&client.endpoint().socket_path).unwrap();
        }
        assert!(client.endpoint().socket_path.exists());
        assert!(client.try_ping().unwrap().is_none());

        // 1b. Also verify a non-socket stale file at .sock path is safely unlinked
        let _ = fs::remove_file(&client.endpoint().socket_path);
        fs::write(&client.endpoint().socket_path, b"stale").unwrap();
        assert!(client.try_ping().unwrap().is_none());

        // 2. Cold spawn + warm PID reuse across consecutive calls
        let p1 = client.ensure_worker_running().unwrap();
        let p2 = client.ping().unwrap();
        assert_eq!(p1.pid, p2.pid);

        // 3. Shutdown cleans up socket
        let sd = client.shutdown().unwrap().expect("shutdown result");
        assert_eq!(sd.status, "shutting_down");
        assert!(!client.endpoint().socket_path.exists());
        assert!(client.try_ping().unwrap().is_none());

        // 4. Concurrent ensure_worker_running spawns only ONE PID
        let shared = Arc::new(WorkerClient::new(cfg.clone()).unwrap());
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let c = Arc::clone(&shared);
                std::thread::spawn(move || c.ensure_worker_running().unwrap().pid)
            })
            .collect();
        let pids: Vec<u32> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(pids.iter().all(|&pid| pid == pids[0]));

        // 5. Kill worker externally, verify build() respawns once and returns structured Rpc error
        let old_pid = pids[0];
        unsafe {
            libc::kill(old_pid as libc::pid_t, libc::SIGKILL);
        }
        // Wait briefly for kernel to close killed socket
        std::thread::sleep(Duration::from_millis(100));

        let cad_cfg = CadConfig::default_for_project("demo");
        let build_err = shared.build_project(&cad_cfg, None).unwrap_err();
        match build_err {
            WorkerHostError::Rpc(werr) => assert_eq!(werr.code, "NOT_IMPLEMENTED"),
            other => panic!("expected WorkerHostError::Rpc(NOT_IMPLEMENTED), got {other:?}"),
        }
        let new_pid = shared.ping().unwrap().pid;
        assert_ne!(new_pid, old_pid);

        let _ = shared.shutdown();
    }

    #[cfg(unix)]
    #[test]
    fn early_startup_crash_captures_stderr_and_sandbox_hook_runs() {
        let tmp = short_tmp_dir("scc");
        let proj = tmp.path().join("proj");
        let rt_dir = tmp.path().join("rt");
        let sock_dir = tmp.path().join("s");
        fs::create_dir_all(&proj).unwrap();
        fs::create_dir_all(&rt_dir).unwrap();
        fs::create_dir_all(&sock_dir).unwrap();

        #[derive(Default)]
        struct RecordingHook {
            prepared: Mutex<Vec<PathBuf>>,
            spawned: Mutex<Vec<u32>>,
        }
        impl SandboxHook for RecordingHook {
            fn prepare_command(
                &self,
                _cmd: &mut Command,
                ctx: &WorkerLaunchContext,
            ) -> Result<(), WorkerHookError> {
                self.prepared
                    .lock()
                    .unwrap()
                    .push(ctx.endpoint.socket_path.clone());
                Ok(())
            }
            fn on_spawned(
                &self,
                child: &Child,
                _ctx: &WorkerLaunchContext,
            ) -> Result<(), WorkerHookError> {
                self.spawned.lock().unwrap().push(child.id());
                Ok(())
            }
        }

        let hook = Arc::new(RecordingHook::default());
        let crash_py = write_mock_python_driver(
            tmp.path(),
            "import sys\nsys.stderr.write('SimulatedImportError: boom\\n')\nsys.exit(2)\n",
        );

        let mut cfg = WorkerHostConfig::new(&proj, &rt_dir);
        cfg.python_bin = Some(crash_py);
        cfg.socket_dir = Some(sock_dir);
        cfg.startup_timeout = Duration::from_secs(10);
        cfg.sandbox_hook = hook.clone();

        let client = WorkerClient::new(cfg).unwrap();
        let started = Instant::now();
        let err = client.ensure_worker_running().unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(5));

        match err {
            WorkerHostError::WorkerCrashedOnStartup { exit_code, stderr } => {
                assert_eq!(exit_code, Some(2));
                assert!(stderr.contains("SimulatedImportError: boom"));
            }
            other => panic!("expected WorkerCrashedOnStartup, got {other:?}"),
        }
        assert_eq!(hook.prepared.lock().unwrap().len(), 1);
        assert_eq!(hook.spawned.lock().unwrap().len(), 1);
    }

    #[test]
    fn sub_ms_idle_timeout_never_formats_as_zero() {
        assert_eq!(format_idle_timeout_arg(Duration::ZERO), "0");
        assert_eq!(format_idle_timeout_arg(Duration::from_nanos(1)), "0.001");
        assert_eq!(format_idle_timeout_arg(Duration::from_micros(100)), "0.001");
        assert_eq!(format_idle_timeout_arg(Duration::from_millis(250)), "0.250");
        assert_eq!(format_idle_timeout_arg(Duration::from_secs(900)), "900.000");
    }

    #[cfg(unix)]
    #[test]
    fn sandbox_hook_command_replacement_preserves_stderr_and_python_paths() {
        let tmp = short_tmp_dir("scw");
        let proj = tmp.path().join("proj");
        let rt_dir = tmp.path().join("rt");
        let sock_dir = tmp.path().join("s");
        fs::create_dir_all(&proj).unwrap();
        fs::create_dir_all(&rt_dir).unwrap();
        fs::create_dir_all(&sock_dir).unwrap();

        let real_py = write_mock_python_driver(tmp.path(), "import sys\nsys.exit(0)\n");
        let symlink_py = tmp.path().join("symlink_python");
        std::os::unix::fs::symlink(&real_py, &symlink_py).unwrap();

        struct ReplacingHook {
            expected_python_bin: PathBuf,
            expected_real_bin: PathBuf,
            observed: Mutex<bool>,
        }
        impl SandboxHook for ReplacingHook {
            fn prepare_command(
                &self,
                cmd: &mut Command,
                ctx: &WorkerLaunchContext,
            ) -> Result<(), WorkerHookError> {
                assert_eq!(ctx.python_bin, self.expected_python_bin);
                assert_eq!(
                    ctx.python_real_bin.as_deref(),
                    Some(self.expected_real_bin.as_path())
                );
                *self.observed.lock().unwrap() = true;

                // Replace *cmd with a completely new Command (simulating sandbox-exec wrapper in M2).
                let mut wrapped = Command::new("/bin/sh");
                wrapped
                    .arg("-c")
                    .arg("printf 'WRAPPED_CRASH_STDERR\\n' >&2; exit 9");
                if let Some(dir) = cmd.get_current_dir() {
                    wrapped.current_dir(dir);
                }
                *cmd = wrapped;
                Ok(())
            }
        }

        let hook = Arc::new(ReplacingHook {
            expected_python_bin: symlink_py.clone(),
            expected_real_bin: fs::canonicalize(&real_py).unwrap(),
            observed: Mutex::new(false),
        });

        let mut cfg = WorkerHostConfig::new(&proj, &rt_dir);
        cfg.python_bin = Some(symlink_py);
        cfg.socket_dir = Some(sock_dir);
        cfg.startup_timeout = Duration::from_secs(10);
        cfg.sandbox_hook = hook.clone();

        let client = WorkerClient::new(cfg).unwrap();
        let err = client.ensure_worker_running().unwrap_err();
        assert!(*hook.observed.lock().unwrap());
        match err {
            WorkerHostError::WorkerCrashedOnStartup { exit_code, stderr } => {
                assert_eq!(exit_code, Some(9));
                assert!(
                    stderr.contains("WRAPPED_CRASH_STDERR"),
                    "expected captured stderr after Command replacement, got: {stderr:?}"
                );
            }
            other => panic!("expected WorkerCrashedOnStartup, got {other:?}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn slow_cold_import_and_busy_worker_succeed_beyond_two_seconds() {
        let tmp = short_tmp_dir("scb");
        let proj = tmp.path().join("proj");
        let rt_dir = tmp.path().join("rt");
        let sock_dir = tmp.path().join("s");
        fs::create_dir_all(&proj).unwrap();
        fs::create_dir_all(&rt_dir).unwrap();
        fs::create_dir_all(&sock_dir).unwrap();

        let slow_worker_py = r#"
import argparse, json, os, socket, time

p = argparse.ArgumentParser()
p.add_argument("--socket")
p.add_argument("--pipe")
p.add_argument("--project-dir")
p.add_argument("--idle-timeout")
args = p.parse_args()

sock_path = args.socket
if os.path.exists(sock_path):
    os.unlink(sock_path)

srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(sock_path)
srv.listen(8)

cold_imported = False
stop = False
try:
    while not stop:
        conn, _ = srv.accept()
        with conn:
            buf = b""
            while not stop:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    req = json.loads(line.decode("utf-8"))
                    m = req["method"]
                    rid = req["id"]
                    if m == "ping":
                        if not cold_imported:
                            time.sleep(2.4)
                            cold_imported = True
                        resp = {"jsonrpc": "2.0", "id": rid, "result": {
                            "status": "ok",
                            "pid": os.getpid(),
                            "python": "3.12.16",
                            "build123d_version": "0.13.0",
                        }}
                    elif m == "build":
                        time.sleep(2.4)
                        resp = {"jsonrpc": "2.0", "id": rid, "result": {
                            "scene": {
                                "schema_version": 1,
                                "project_name": "demo",
                                "active_config": "default",
                                "configs": ["default"],
                                "printer": {"name": "default", "bed": [256.0, 256.0, 256.0], "nozzle": 0.4, "min_wall": 0.8},
                                "parts": [],
                                "joints": [],
                                "dfm_summary": {"passed": True, "issues": []},
                                "collisions": [],
                            },
                            "duration_ms": 2400.0,
                            "part_count": 0,
                            "configs": ["default"],
                        }}
                    elif m == "shutdown":
                        resp = {"jsonrpc": "2.0", "id": rid, "result": {"status": "shutting_down"}}
                        stop = True
                    else:
                        resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown"}}
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
finally:
    srv.close()
    if os.path.exists(sock_path):
        os.unlink(sock_path)
"#;

        let mock_py = write_mock_python_driver(tmp.path(), slow_worker_py);
        let mut cfg = WorkerHostConfig::new(&proj, &rt_dir);
        cfg.python_bin = Some(mock_py);
        cfg.socket_dir = Some(sock_dir);
        cfg.startup_timeout = Duration::from_secs(15);
        cfg.request_timeout = Duration::from_secs(15);

        let client_a = Arc::new(WorkerClient::new(cfg.clone()).unwrap());
        let client_b = Arc::new(WorkerClient::new(cfg).unwrap());

        // 1. Slow (~2.4s) cold-import ping must succeed
        let p1 = client_a.ensure_worker_running().unwrap();

        // 2. Client A runs a 2.4s build while Client B concurrently calls ensure_worker_running().
        //    Client B must wait cleanly and receive PingResult rather than failing with WouldBlock at 2.0s.
        let cad_cfg = CadConfig::default_for_project("demo");
        let a_handle = {
            let a = Arc::clone(&client_a);
            std::thread::spawn(move || a.build_project(&cad_cfg, None).unwrap())
        };
        std::thread::sleep(Duration::from_millis(150));
        let p2 = client_b.ensure_worker_running().unwrap();
        assert_eq!(p1.pid, p2.pid);

        let build_res = a_handle.join().unwrap();
        assert_eq!(build_res.part_count, 0);

        let _ = client_a.shutdown();
    }

    #[cfg(unix)]
    #[test]
    fn retry_on_transport_drop_false_disables_respawn() {
        let tmp = short_tmp_dir("scnr");
        let proj = tmp.path().join("proj");
        let rt_dir = tmp.path().join("rt");
        let sock_dir = tmp.path().join("s");
        fs::create_dir_all(&proj).unwrap();
        fs::create_dir_all(&rt_dir).unwrap();
        fs::create_dir_all(&sock_dir).unwrap();

        let self_kill_on_build_py = r#"
import argparse, json, os, signal, socket

p = argparse.ArgumentParser()
p.add_argument("--socket")
p.add_argument("--pipe")
p.add_argument("--project-dir")
p.add_argument("--idle-timeout")
args = p.parse_args()

sock_path = args.socket
if os.path.exists(sock_path):
    os.unlink(sock_path)

srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(sock_path)
srv.listen(8)

try:
    while True:
        conn, _ = srv.accept()
        with conn:
            buf = b""
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    req = json.loads(line.decode("utf-8"))
                    m = req["method"]
                    rid = req["id"]
                    if m == "ping":
                        resp = {"jsonrpc": "2.0", "id": rid, "result": {
                            "status": "ok",
                            "pid": os.getpid(),
                            "python": "3.12.16",
                            "build123d_version": "0.13.0",
                        }}
                        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                    elif m == "build":
                        os.kill(os.getpid(), signal.SIGKILL)
finally:
    srv.close()
    if os.path.exists(sock_path):
        os.unlink(sock_path)
"#;

        let mock_py = write_mock_python_driver(tmp.path(), self_kill_on_build_py);
        let mut cfg = WorkerHostConfig::new(&proj, &rt_dir);
        cfg.python_bin = Some(mock_py);
        cfg.socket_dir = Some(sock_dir);
        cfg.startup_timeout = Duration::from_secs(10);
        cfg.retry_on_transport_drop = false;

        let client = WorkerClient::new(cfg).unwrap();
        let _ping = client.ensure_worker_running().unwrap();

        let cad_cfg = CadConfig::default_for_project("demo");
        let err = client.build_project(&cad_cfg, None).unwrap_err();
        assert!(
            is_retryable_transport_failure(&err),
            "expected raw transport error without respawn, got {err:?}"
        );
        assert!(
            client.try_ping().unwrap().is_none(),
            "worker must not be respawned when retry_on_transport_drop is false"
        );
    }
}
