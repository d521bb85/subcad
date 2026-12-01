//! Embedded/bootstrapped `uv` discovery and isolated Python 3.12 runtime provisioning.

use crate::sha256::sha256_hex;
use chrono::Utc;
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use tar::Archive;
use thiserror::Error;
use zip::ZipArchive;

pub const REQUIRED_PYTHON_SPEC: &str = ">=3.12,<3.14";
pub const UV_PYTHON_INSTALL_SPEC: &str = "3.12";
pub const DEFAULT_UV_VERSION: &str = "0.13.10";
pub const RUNTIME_STAMP_SCHEMA_VERSION: u32 = 1;
pub const RUNTIME_PACKAGES: &[&str] = &[
    "build123d",
    "bd_warehouse",
    "trimesh",
    "numpy",
    "pytest",
];

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UvSource {
    EnvOverride,
    ExeSidecar,
    ManagedBin,
    SystemPath,
    Bootstrapped,
}

#[derive(Debug, Clone)]
pub struct ProvisionConfig {
    /// Overrides `<data_dir>` (defaults to `SUBCAD_DATA_DIR`, then `dirs::data_local_dir()`).
    /// Managed `uv` is stored at `<data_dir>/subcad/bin/uv[.exe]` and default runtime at `<data_dir>/subcad/runtime`.
    pub data_dir_override: Option<PathBuf>,
    /// Overrides `<runtime_dir>` directly (defaults to `SUBCAD_RUNTIME_DIR`, then `<data_dir>/subcad/runtime`).
    pub runtime_dir_override: Option<PathBuf>,
    /// Overrides `uv` executable path (defaults to `SUBCAD_UV_BIN`). Strict: invalid path fails without fallback.
    pub uv_bin_override: Option<PathBuf>,
    /// Overrides `python/` (`subcad-sdk`) directory (defaults to `SUBCAD_SDK_DIR`, then exe/cwd/manifest discovery).
    pub sdk_source_dir: Option<PathBuf>,
    /// Whether editable install of `python/` (`subcad-sdk`) is required. Defaults to `true`.
    pub require_sdk: bool,
    /// Whether step 5 (self-bootstrap download of Astral `uv`) is allowed. Defaults to `true`.
    pub allow_bootstrap_download: bool,
    /// Optional Astral `uv` GitHub release tag (defaults to `DEFAULT_UV_VERSION`).
    pub uv_release_tag: Option<String>,
    /// Python spec passed to `uv` (defaults to `"3.12"`).
    pub python_spec: String,
    /// Optional additional pip requirements.
    pub extra_packages: Vec<String>,
}

impl Default for ProvisionConfig {
    fn default() -> Self {
        Self {
            data_dir_override: None,
            runtime_dir_override: None,
            uv_bin_override: None,
            sdk_source_dir: None,
            require_sdk: true,
            allow_bootstrap_download: true,
            uv_release_tag: None,
            python_spec: UV_PYTHON_INSTALL_SPEC.to_string(),
            extra_packages: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProvisionedRuntime {
    pub uv_bin: PathBuf,
    pub uv_source: UvSource,
    pub uv_version: String,
    pub data_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub venv_dir: PathBuf,
    pub python_bin: PathBuf,
    pub python_version: String,
    pub sdk_source_dir: Option<PathBuf>,
    pub stamp_path: PathBuf,
    pub cache_hit: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeStamp {
    pub schema_version: u32,
    pub python_spec: String,
    pub python_version: String,
    pub uv_version: String,
    pub packages: Vec<String>,
    pub packages_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sdk_source_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sdk_pyproject_hash: Option<String>,
    pub provisioned_at: String,
}

#[derive(Debug, Error)]
pub enum ProvisionError {
    #[error("invalid python_spec '{spec}': expected '3.12', '3.13', '3.12.<patch>', '3.13.<patch>', or '>=3.12,<3.14'")]
    InvalidPythonSpec { spec: String },
    #[error("could not determine OS local data directory; set SUBCAD_DATA_DIR")]
    NoDataDir,
    #[error("SUBCAD_UV_BIN is set to an invalid path '{path}': {reason}")]
    InvalidUvEnv { path: PathBuf, reason: String },
    #[error("uv executable not found and offline bootstrap is disabled.\n{instructions}")]
    UvNotFoundOffline { instructions: String },
    #[error("failed to bootstrap uv from '{url}': {reason}\n{help}")]
    BootstrapFailed {
        url: String,
        reason: String,
        help: String,
    },
    #[error("uv archive checksum mismatch: expected {expected}, got {actual}")]
    ChecksumMismatch { expected: String, actual: String },
    #[error("unsupported platform for uv self-bootstrap: {os}/{arch}")]
    UnsupportedPlatform { os: &'static str, arch: &'static str },
    #[error("could not locate subcad Python SDK (python/pyproject.toml); searched: {searched:?}")]
    SdkNotFound { searched: Vec<PathBuf> },
    #[error("uv command failed (`uv {args}` exit {exit_code:?}): {stderr}")]
    UvCommandFailed {
        args: String,
        exit_code: Option<i32>,
        stderr: String,
    },
    #[error("provisioned Python 3.12 runtime verification failed: {reason}")]
    VenvVerificationFailed { reason: String },
    #[error("failed to acquire runtime lock {path}: {source}")]
    LockError {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// Returns the platform executable filename for `uv`.
pub const fn uv_exe_name() -> &'static str {
    if cfg!(windows) {
        "uv.exe"
    } else {
        "uv"
    }
}

/// Returns the platform Python executable path inside a virtualenv directory.
pub fn venv_python_path(venv_dir: &Path) -> PathBuf {
    if cfg!(windows) {
        venv_dir.join("Scripts").join("python.exe")
    } else {
        venv_dir.join("bin").join("python")
    }
}

/// Resolves the base `<data_dir>` (`SUBCAD_DATA_DIR` override or OS local data directory).
pub fn resolve_base_data_dir(config: &ProvisionConfig) -> Result<PathBuf, ProvisionError> {
    if let Some(dir) = &config.data_dir_override {
        if dir.as_os_str().is_empty() {
            return Err(ProvisionError::NoDataDir);
        }
        return Ok(dir.clone());
    }
    if let Some(env_dir) = std::env::var_os("SUBCAD_DATA_DIR") {
        if !env_dir.is_empty() {
            return Ok(PathBuf::from(env_dir));
        }
    }
    dirs::data_local_dir().ok_or(ProvisionError::NoDataDir)
}

/// Resolves `<data_dir>/subcad`.
pub fn resolve_subcad_data_dir(config: &ProvisionConfig) -> Result<PathBuf, ProvisionError> {
    Ok(resolve_base_data_dir(config)?.join("subcad"))
}

/// Resolves `<runtime_dir>` (`runtime_dir_override` -> `SUBCAD_RUNTIME_DIR` -> `<data_dir>/subcad/runtime`).
pub fn resolve_runtime_dir(
    config: &ProvisionConfig,
    subcad_data_dir: &Path,
) -> PathBuf {
    if let Some(dir) = &config.runtime_dir_override {
        if !dir.as_os_str().is_empty() {
            return dir.clone();
        }
    }
    if let Some(env_dir) = std::env::var_os("SUBCAD_RUNTIME_DIR") {
        if !env_dir.is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    subcad_data_dir.join("runtime")
}

/// Resolves the `python/` directory containing `pyproject.toml` for editable `subcad-sdk` install.
pub fn resolve_sdk_source_dir(config: &ProvisionConfig) -> Result<Option<PathBuf>, ProvisionError> {
    let mut searched = Vec::new();

    if let Some(explicit) = &config.sdk_source_dir {
        searched.push(explicit.clone());
        if explicit.join("pyproject.toml").is_file() {
            return Ok(Some(canonical_or_raw(explicit)));
        }
        if config.require_sdk {
            return Err(ProvisionError::SdkNotFound { searched });
        }
        return Ok(None);
    }

    if let Some(env_sdk) = std::env::var_os("SUBCAD_SDK_DIR") {
        if !env_sdk.is_empty() {
            let p = PathBuf::from(env_sdk);
            searched.push(p.clone());
            if p.join("pyproject.toml").is_file() {
                return Ok(Some(canonical_or_raw(&p)));
            }
            if config.require_sdk {
                return Err(ProvisionError::SdkNotFound { searched });
            }
            return Ok(None);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        for base in [Some(exe.clone()), fs::canonicalize(&exe).ok()]
            .into_iter()
            .flatten()
        {
            for ancestor in base.ancestors().skip(1) {
                let candidate = ancestor.join("python");
                searched.push(candidate.clone());
                if candidate.join("pyproject.toml").is_file() {
                    return Ok(Some(canonical_or_raw(&candidate)));
                }
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            let candidate = ancestor.join("python");
            searched.push(candidate.clone());
            if candidate.join("pyproject.toml").is_file() {
                return Ok(Some(canonical_or_raw(&candidate)));
            }
        }
    }

    let manifest_fallback = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python");
    searched.push(manifest_fallback.clone());
    if manifest_fallback.join("pyproject.toml").is_file() {
        return Ok(Some(canonical_or_raw(&manifest_fallback)));
    }

    if config.require_sdk {
        Err(ProvisionError::SdkNotFound { searched })
    } else {
        Ok(None)
    }
}

fn canonical_or_raw(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Checks if a Python version string (e.g. `"3.12.11"` or `"3.12"`) satisfies `>=3.12,<3.14`.
pub fn is_supported_python_version(version: &str) -> bool {
    let trimmed = version.trim();
    if trimmed.is_empty() {
        return false;
    }
    let parts: Vec<&str> = trimmed.split('.').collect();
    if !(2..=3).contains(&parts.len()) {
        return false;
    }
    if !parts
        .iter()
        .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    {
        return false;
    }
    let Ok(major) = parts[0].parse::<u32>() else {
        return false;
    };
    let Ok(minor) = parts[1].parse::<u32>() else {
        return false;
    };
    if let Some(patch) = parts.get(2) {
        if patch.parse::<u32>().is_err() {
            return false;
        }
    }
    major == 3 && (12..14).contains(&minor)
}

/// Validates and normalizes `ProvisionConfig::python_spec`.
///
/// Supports `"3.12"`, `"3.13"`, `"3.12.<patch>"`, `"3.13.<patch>"`, and `">=3.12,<3.14"`.
pub fn normalize_python_spec(spec: &str) -> Result<String, ProvisionError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(ProvisionError::InvalidPythonSpec {
            spec: spec.to_string(),
        });
    }
    let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    if compact == REQUIRED_PYTHON_SPEC {
        return Ok(REQUIRED_PYTHON_SPEC.to_string());
    }
    if is_supported_python_version(trimmed) {
        return Ok(trimmed.to_string());
    }
    Err(ProvisionError::InvalidPythonSpec {
        spec: spec.to_string(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArchiveKind {
    TarGz,
    Zip,
}

trait ArchiveFetcher {
    fn fetch_bytes(&self, url: &str) -> Result<Vec<u8>, String>;
}

struct SystemArchiveFetcher;

impl ArchiveFetcher for SystemArchiveFetcher {
    fn fetch_bytes(&self, url: &str) -> Result<Vec<u8>, String> {
        let tmp_file = tempfile::Builder::new()
            .prefix("subcad-dl-")
            .suffix(".tmp")
            .tempfile()
            .map_err(|e| format!("failed creating temp download file: {e}"))?;
        let tmp_path = tmp_file.into_temp_path();

        let res = run_curl_download(url, &tmp_path);
        #[cfg(windows)]
        let res = res.or_else(|curl_err| {
            run_powershell_download(url, &tmp_path)
                .map_err(|ps_err| format!("{curl_err}; PowerShell fallback failed: {ps_err}"))
        });

        match res {
            Ok(()) => fs::read(&tmp_path).map_err(|e| format!("failed reading temp download: {e}")),
            Err(err) => Err(err),
        }
    }
}

fn run_curl_download(url: &str, dest: &Path) -> Result<(), String> {
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "--retry",
            "2",
            "--connect-timeout",
            "15",
            "--max-time",
            "180",
            "-o",
        ])
        .arg(dest)
        .arg(url)
        .output()
        .map_err(|e| format!("failed to invoke curl: {e}"))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(format!(
            "curl exited with {:?}{}",
            out.status.code(),
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    Ok(())
}

#[cfg(windows)]
fn run_powershell_download(url: &str, dest: &Path) -> Result<(), String> {
    let script = format!(
        "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri '{}' -OutFile '{}'",
        url.replace('\'', "''"),
        dest.display().to_string().replace('\'', "''")
    );
    let out = Command::new("powershell")
        .args(["-NoProfile", "-ExecutionPolicy", "ByPass", "-Command", &script])
        .output()
        .map_err(|e| format!("failed to invoke powershell: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(())
}

fn bootstrap_help_text() -> String {
    if cfg!(target_os = "macos") {
        "Install uv manually via `brew install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`, or set `SUBCAD_UV_BIN=/path/to/uv`.".to_string()
    } else if cfg!(windows) {
        "Install uv manually via `powershell -ExecutionPolicy ByPass -c \"irm https://astral.sh/uv/install.ps1 | iex\"`, or set `SUBCAD_UV_BIN=C:\\path\\to\\uv.exe`.".to_string()
    } else {
        "Install uv manually via `curl -LsSf https://astral.sh/uv/install.sh | sh`, or set `SUBCAD_UV_BIN=/path/to/uv`.".to_string()
    }
}

fn uv_release_asset_for(
    os: &'static str,
    arch: &'static str,
    is_musl: bool,
) -> Result<(&'static str, ArchiveKind), ProvisionError> {
    match (os, arch) {
        ("macos", "aarch64") => Ok(("uv-aarch64-apple-darwin.tar.gz", ArchiveKind::TarGz)),
        ("macos", "x86_64") => Ok(("uv-x86_64-apple-darwin.tar.gz", ArchiveKind::TarGz)),
        ("linux", "x86_64") => {
            if is_musl {
                Ok(("uv-x86_64-unknown-linux-musl.tar.gz", ArchiveKind::TarGz))
            } else {
                Ok(("uv-x86_64-unknown-linux-gnu.tar.gz", ArchiveKind::TarGz))
            }
        }
        ("linux", "aarch64") => {
            if is_musl {
                Ok(("uv-aarch64-unknown-linux-musl.tar.gz", ArchiveKind::TarGz))
            } else {
                Ok(("uv-aarch64-unknown-linux-gnu.tar.gz", ArchiveKind::TarGz))
            }
        }
        ("windows", "x86_64") => Ok(("uv-x86_64-pc-windows-msvc.zip", ArchiveKind::Zip)),
        ("windows", "aarch64") => Ok(("uv-aarch64-pc-windows-msvc.zip", ArchiveKind::Zip)),
        _ => Err(ProvisionError::UnsupportedPlatform { os, arch }),
    }
}

fn host_is_musl() -> bool {
    if cfg!(target_env = "musl") {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        if Path::new("/etc/alpine-release").exists() {
            return true;
        }
    }
    false
}

fn uv_archive_urls(tag: Option<&str>, asset_name: &str) -> (String, String) {
    let tag = tag.unwrap_or(DEFAULT_UV_VERSION);
    let archive_url = if tag.eq_ignore_ascii_case("latest") {
        format!("https://github.com/astral-sh/uv/releases/latest/download/{asset_name}")
    } else {
        format!("https://github.com/astral-sh/uv/releases/download/{tag}/{asset_name}")
    };
    let sha_url = format!("{archive_url}.sha256");
    (archive_url, sha_url)
}

fn parse_sha256_sidecar(text: &str) -> Option<String> {
    let token = text.split_whitespace().next()?;
    if token.len() == 64 && token.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(token.to_ascii_lowercase())
    } else {
        None
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn probe_uv_version(uv_bin: &Path) -> Result<String, String> {
    let out = Command::new(uv_bin)
        .arg("--version")
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to execute '{}': {e}", uv_bin.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(format!(
            "`--version` exited with {:?}{}",
            out.status.code(),
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if stdout.is_empty() {
        return Err("`--version` produced empty output".to_string());
    }
    Ok(stdout)
}

fn set_executable_permissions(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(path)?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms)?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

fn write_executable_atomic(dest: &Path, bytes: &[u8]) -> Result<(), ProvisionError> {
    let parent = dest.parent().ok_or_else(|| ProvisionError::Io {
        path: dest.to_path_buf(),
        source: io::Error::new(io::ErrorKind::InvalidInput, "missing parent directory"),
    })?;
    fs::create_dir_all(parent).map_err(|source| ProvisionError::Io {
        path: parent.to_path_buf(),
        source,
    })?;

    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".uv.tmp.{}.{seq}", std::process::id()));
    let write_res = (|| -> io::Result<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        set_executable_permissions(&tmp_path)?;
        fs::rename(&tmp_path, dest)?;
        Ok(())
    })();

    if let Err(source) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(ProvisionError::Io {
            path: dest.to_path_buf(),
            source,
        });
    }
    Ok(())
}

fn extract_uv_from_tar_gz(archive_bytes: &[u8], target_names: &[&str]) -> Result<Vec<u8>, String> {
    let gz = GzDecoder::new(io::Cursor::new(archive_bytes));
    let mut archive = Archive::new(gz);
    let entries = archive
        .entries()
        .map_err(|e| format!("failed to read tar.gz entries: {e}"))?;
    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| format!("corrupt tar.gz entry: {e}"))?;
        let is_file = entry.header().entry_type().is_file();
        let matched_name = {
            let path = entry
                .path()
                .map_err(|e| format!("invalid tar.gz entry path: {e}"))?;
            if path.components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            }) {
                return Err(format!(
                    "unsafe tar.gz entry path '{}': traversal/absolute components are not allowed",
                    path.display()
                ));
            }
            if !is_file {
                None
            } else {
                path.file_name()
                    .and_then(OsStr::to_str)
                    .filter(|name| target_names.contains(name))
                    .map(str::to_string)
            }
        };
        if let Some(name) = matched_name {
            let mut out = Vec::new();
            entry
                .read_to_end(&mut out)
                .map_err(|e| format!("failed reading '{name}' from tar.gz: {e}"))?;
            return Ok(out);
        }
    }
    Err(format!(
        "uv binary ({}) not found inside tar.gz archive",
        target_names.join("/")
    ))
}

fn extract_uv_from_zip(archive_bytes: &[u8], target_names: &[&str]) -> Result<Vec<u8>, String> {
    let reader = io::Cursor::new(archive_bytes);
    let mut archive = ZipArchive::new(reader).map_err(|e| format!("failed to open zip: {e}"))?;
    for idx in 0..archive.len() {
        let mut entry = archive
            .by_index(idx)
            .map_err(|e| format!("failed reading zip entry {idx}: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let Some(enclosed) = entry.enclosed_name() else {
            continue;
        };
        let Some(name) = enclosed.file_name().and_then(OsStr::to_str) else {
            continue;
        };
        if target_names.contains(&name) {
            let mut out = Vec::new();
            entry
                .read_to_end(&mut out)
                .map_err(|e| format!("failed reading '{name}' from zip: {e}"))?;
            return Ok(out);
        }
    }
    Err(format!(
        "uv binary ({}) not found inside zip archive",
        target_names.join("/")
    ))
}

/// Discovers or bootstraps the `uv` executable following the 5-tier priority chain.
pub fn discover_or_bootstrap_uv(
    config: &ProvisionConfig,
    subcad_data_dir: &Path,
) -> Result<(PathBuf, UvSource, String), ProvisionError> {
    discover_or_bootstrap_uv_internal(
        config,
        subcad_data_dir,
        std::env::var_os("PATH"),
        &SystemArchiveFetcher,
    )
}

fn discover_or_bootstrap_uv_internal(
    config: &ProvisionConfig,
    subcad_data_dir: &Path,
    path_env: Option<OsString>,
    fetcher: &dyn ArchiveFetcher,
) -> Result<(PathBuf, UvSource, String), ProvisionError> {
    let exe_name = uv_exe_name();

    // 1. Explicit override / SUBCAD_UV_BIN (strict fail if set to invalid path)
    let explicit_uv = config
        .uv_bin_override
        .clone()
        .or_else(|| std::env::var_os("SUBCAD_UV_BIN").map(PathBuf::from));
    if let Some(uv_path) = explicit_uv {
        if uv_path.as_os_str().is_empty() {
            return Err(ProvisionError::InvalidUvEnv {
                path: uv_path,
                reason: "environment variable is empty".to_string(),
            });
        }
        if !uv_path.exists() {
            return Err(ProvisionError::InvalidUvEnv {
                path: uv_path,
                reason: "path does not exist".to_string(),
            });
        }
        if !is_executable_file(&uv_path) {
            return Err(ProvisionError::InvalidUvEnv {
                path: uv_path,
                reason: "path is not an executable file".to_string(),
            });
        }
        let version = probe_uv_version(&uv_path).map_err(|reason| ProvisionError::InvalidUvEnv {
            path: uv_path.clone(),
            reason,
        })?;
        return Ok((uv_path, UvSource::EnvOverride, version));
    }

    // 2. Sidecar next to current executable (and canonical exe dir)
    if let Ok(exe) = std::env::current_exe() {
        let mut dirs_to_check = Vec::new();
        if let Some(p) = exe.parent() {
            dirs_to_check.push(p.to_path_buf());
        }
        if let Ok(canon) = fs::canonicalize(&exe) {
            if let Some(p) = canon.parent() {
                if !dirs_to_check.iter().any(|existing| existing == p) {
                    dirs_to_check.push(p.to_path_buf());
                }
            }
        }
        for dir in dirs_to_check {
            let candidate = dir.join(exe_name);
            if is_executable_file(&candidate) {
                if let Ok(version) = probe_uv_version(&candidate) {
                    return Ok((candidate, UvSource::ExeSidecar, version));
                }
            }
        }
    }

    // 3. Managed binary under <data_dir>/subcad/bin/uv[.exe]
    let managed_bin = subcad_data_dir.join("bin").join(exe_name);
    if is_executable_file(&managed_bin) {
        if let Ok(version) = probe_uv_version(&managed_bin) {
            return Ok((managed_bin, UvSource::ManagedBin, version));
        }
    }

    // 4. System PATH `uv` (copy/dereference into <data_dir>/subcad/bin/uv[.exe], or use directly)
    if let Some(path_os) = path_env {
        for dir in std::env::split_paths(&path_os) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let candidate = dir.join(exe_name);
            if is_executable_file(&candidate) {
                if let Ok(version) = probe_uv_version(&candidate) {
                    if let Ok(bytes) = fs::read(&candidate) {
                        if write_executable_atomic(&managed_bin, &bytes).is_ok() {
                            if let Ok(copied_ver) = probe_uv_version(&managed_bin) {
                                return Ok((managed_bin, UvSource::SystemPath, copied_ver));
                            }
                        }
                    }
                    return Ok((candidate, UvSource::SystemPath, version));
                }
            }
        }
    }

    // 5. Self-bootstrap from official Astral standalone archive
    if !config.allow_bootstrap_download {
        return Err(ProvisionError::UvNotFoundOffline {
            instructions: bootstrap_help_text(),
        });
    }

    let (asset_name, kind) = uv_release_asset_for(
        std::env::consts::OS,
        std::env::consts::ARCH,
        host_is_musl(),
    )?;
    let (archive_url, sha_url) = uv_archive_urls(config.uv_release_tag.as_deref(), asset_name);

    let archive_bytes =
        fetcher
            .fetch_bytes(&archive_url)
            .map_err(|reason| ProvisionError::BootstrapFailed {
                url: archive_url.clone(),
                reason,
                help: bootstrap_help_text(),
            })?;

    let sha_bytes =
        fetcher
            .fetch_bytes(&sha_url)
            .map_err(|reason| ProvisionError::BootstrapFailed {
                url: sha_url.clone(),
                reason: format!("failed fetching SHA-256 checksum sidecar: {reason}"),
                help: bootstrap_help_text(),
            })?;
    let sha_text = String::from_utf8_lossy(&sha_bytes);
    let expected_sha =
        parse_sha256_sidecar(&sha_text).ok_or_else(|| ProvisionError::BootstrapFailed {
            url: sha_url,
            reason: "malformed .sha256 sidecar file".to_string(),
            help: bootstrap_help_text(),
        })?;
    let actual_sha = sha256_hex(&archive_bytes);
    if actual_sha != expected_sha {
        return Err(ProvisionError::ChecksumMismatch {
            expected: expected_sha,
            actual: actual_sha,
        });
    }

    let extracted = match kind {
        ArchiveKind::TarGz => extract_uv_from_tar_gz(&archive_bytes, &[exe_name, "uv"]),
        ArchiveKind::Zip => extract_uv_from_zip(&archive_bytes, &[exe_name, "uv.exe", "uv"]),
    }
    .map_err(|reason| ProvisionError::BootstrapFailed {
        url: archive_url.clone(),
        reason,
        help: bootstrap_help_text(),
    })?;

    write_executable_atomic(&managed_bin, &extracted)?;
    let version = probe_uv_version(&managed_bin).map_err(|reason| {
        ProvisionError::BootstrapFailed {
            url: archive_url,
            reason: format!("bootstrapped uv failed `--version` check: {reason}"),
            help: bootstrap_help_text(),
        }
    })?;

    Ok((managed_bin, UvSource::Bootstrapped, version))
}

fn canonical_packages(extra: &[String]) -> (Vec<String>, String) {
    let mut pkgs: Vec<String> = RUNTIME_PACKAGES.iter().map(|s| (*s).to_string()).collect();
    pkgs.extend(extra.iter().cloned());
    pkgs.sort();
    pkgs.dedup();
    let joined = pkgs.join("\n");
    let hash = sha256_hex(joined.as_bytes());
    (pkgs, hash)
}

fn sdk_fingerprint(sdk_dir: Option<&Path>) -> Result<(Option<String>, Option<String>), ProvisionError> {
    let Some(dir) = sdk_dir else {
        return Ok((None, None));
    };
    let pyproject_path = dir.join("pyproject.toml");
    let bytes = fs::read(&pyproject_path).map_err(|source| ProvisionError::Io {
        path: pyproject_path,
        source,
    })?;
    Ok((
        Some(dir.to_string_lossy().into_owned()),
        Some(sha256_hex(&bytes)),
    ))
}

fn stamp_matches(
    stamp_path: &Path,
    venv_dir: &Path,
    python_bin: &Path,
    expected_python_spec: &str,
    expected_packages_hash: &str,
    expected_sdk_dir: Option<&str>,
    expected_pyproject_hash: Option<&str>,
) -> Option<RuntimeStamp> {
    if !stamp_path.is_file()
        || !venv_dir.join("pyvenv.cfg").is_file()
        || !is_executable_file(python_bin)
    {
        return None;
    }
    let raw = fs::read_to_string(stamp_path).ok()?;
    let stamp: RuntimeStamp = serde_json::from_str(&raw).ok()?;
    if stamp.schema_version != RUNTIME_STAMP_SCHEMA_VERSION {
        return None;
    }
    if stamp.python_spec != expected_python_spec {
        return None;
    }
    if !is_supported_python_version(&stamp.python_version) {
        return None;
    }
    if stamp.packages_hash != expected_packages_hash {
        return None;
    }
    if stamp.sdk_source_dir.as_deref() != expected_sdk_dir {
        return None;
    }
    if stamp.sdk_pyproject_hash.as_deref() != expected_pyproject_hash {
        return None;
    }
    Some(stamp)
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), ProvisionError> {
    let parent = path.parent().ok_or_else(|| ProvisionError::Io {
        path: path.to_path_buf(),
        source: io::Error::new(io::ErrorKind::InvalidInput, "missing parent directory"),
    })?;
    fs::create_dir_all(parent).map_err(|source| ProvisionError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".stamp.tmp.{}.{seq}", std::process::id()));
    let payload = serde_json::to_vec_pretty(value).map_err(|e| ProvisionError::Io {
        path: path.to_path_buf(),
        source: io::Error::new(io::ErrorKind::InvalidData, e),
    })?;

    let res = (|| -> io::Result<()> {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        f.write_all(&payload)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if let Err(source) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(ProvisionError::Io {
            path: path.to_path_buf(),
            source,
        });
    }
    Ok(())
}

fn run_uv_command(uv_bin: &Path, args: &[OsString]) -> Result<String, ProvisionError> {
    let display_args: Vec<String> = args
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let out = Command::new(uv_bin)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|source| ProvisionError::Io {
            path: uv_bin.to_path_buf(),
            source,
        })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let combined = if stderr.is_empty() { stdout } else { stderr };
        return Err(ProvisionError::UvCommandFailed {
            args: display_args.join(" "),
            exit_code: out.status.code(),
            stderr: combined,
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn query_python_version_and_verify(
    python_bin: &Path,
    require_sdk: bool,
) -> Result<String, ProvisionError> {
    let ver_out = Command::new(python_bin)
        .args([
            "-c",
            "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')",
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| ProvisionError::VenvVerificationFailed {
            reason: format!("failed executing {}: {e}", python_bin.display()),
        })?;
    if !ver_out.status.success() {
        return Err(ProvisionError::VenvVerificationFailed {
            reason: format!(
                "python version query failed: {}",
                String::from_utf8_lossy(&ver_out.stderr).trim()
            ),
        });
    }
    let py_ver = String::from_utf8_lossy(&ver_out.stdout).trim().to_string();
    if !is_supported_python_version(&py_ver) {
        return Err(ProvisionError::VenvVerificationFailed {
            reason: format!("python version '{py_ver}' does not satisfy {REQUIRED_PYTHON_SPEC}"),
        });
    }

    let import_stmt = if require_sdk {
        "import build123d, bd_warehouse, trimesh, numpy, pytest, subcad, subcad_worker"
    } else {
        "import build123d, bd_warehouse, trimesh, numpy, pytest"
    };
    let imp_out = Command::new(python_bin)
        .args(["-c", import_stmt])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| ProvisionError::VenvVerificationFailed {
            reason: format!("failed executing import verification: {e}"),
        })?;
    if !imp_out.status.success() {
        return Err(ProvisionError::VenvVerificationFailed {
            reason: format!(
                "package import verification failed (`{import_stmt}`): {}",
                String::from_utf8_lossy(&imp_out.stderr).trim()
            ),
        });
    }

    Ok(py_ver)
}

/// Ensures an isolated Python 3.12 runtime venv with `build123d`, `bd_warehouse`,
/// `trimesh`, `numpy`, `pytest`, and editable `subcad-sdk` is provisioned and valid.
pub fn ensure_runtime(config: &ProvisionConfig) -> Result<ProvisionedRuntime, ProvisionError> {
    let normalized_spec = normalize_python_spec(&config.python_spec)?;

    let subcad_data_dir = resolve_subcad_data_dir(config)?;
    let runtime_dir = resolve_runtime_dir(config, &subcad_data_dir);
    let venv_dir = runtime_dir.join("venv");
    let python_bin = venv_python_path(&venv_dir);
    let stamp_path = venv_dir.join(".subcad-runtime-stamp.json");

    let (uv_bin, uv_source, uv_version) = discover_or_bootstrap_uv(config, &subcad_data_dir)?;
    let sdk_dir = resolve_sdk_source_dir(config)?;
    let (sdk_dir_str, sdk_pyproject_hash) = sdk_fingerprint(sdk_dir.as_deref())?;
    let (packages, packages_hash) = canonical_packages(&config.extra_packages);

    // 1. Lockless optimistic fast path
    if let Some(stamp) = stamp_matches(
        &stamp_path,
        &venv_dir,
        &python_bin,
        &normalized_spec,
        &packages_hash,
        sdk_dir_str.as_deref(),
        sdk_pyproject_hash.as_deref(),
    ) {
        return Ok(ProvisionedRuntime {
            uv_bin,
            uv_source,
            uv_version,
            data_dir: subcad_data_dir,
            runtime_dir,
            venv_dir,
            python_bin,
            python_version: stamp.python_version,
            sdk_source_dir: sdk_dir,
            stamp_path,
            cache_hit: true,
        });
    }

    // 2. Exclusive file-locked provisioning path
    fs::create_dir_all(&runtime_dir).map_err(|source| ProvisionError::Io {
        path: runtime_dir.clone(),
        source,
    })?;
    let lock_path = runtime_dir.join(".provision.lock");
    let _lock = AdvisoryFileLock::acquire_blocking(&lock_path)?;

    // Re-check stamp after acquiring lock in case another process just provisioned it.
    if let Some(stamp) = stamp_matches(
        &stamp_path,
        &venv_dir,
        &python_bin,
        &normalized_spec,
        &packages_hash,
        sdk_dir_str.as_deref(),
        sdk_pyproject_hash.as_deref(),
    ) {
        return Ok(ProvisionedRuntime {
            uv_bin,
            uv_source,
            uv_version,
            data_dir: subcad_data_dir,
            runtime_dir,
            venv_dir,
            python_bin,
            python_version: stamp.python_version,
            sdk_source_dir: sdk_dir,
            stamp_path,
            cache_hit: true,
        });
    }

    // Remove stale stamp before mutating venv so partial runs never appear valid.
    let _ = fs::remove_file(&stamp_path);

    // Ensure Python 3.12/3.13 is available without hitting network if already installed locally.
    if run_uv_command(
        &uv_bin,
        &[
            OsString::from("python"),
            OsString::from("find"),
            OsString::from(&normalized_spec),
        ],
    )
    .is_err()
    {
        run_uv_command(
            &uv_bin,
            &[
                OsString::from("python"),
                OsString::from("install"),
                OsString::from(&normalized_spec),
            ],
        )?;
    }

    run_uv_command(
        &uv_bin,
        &[
            OsString::from("venv"),
            OsString::from("--python"),
            OsString::from(&normalized_spec),
            OsString::from("--clear"),
            venv_dir.as_os_str().to_os_string(),
        ],
    )?;

    let mut pip_args = vec![
        OsString::from("pip"),
        OsString::from("install"),
        OsString::from("--python"),
        python_bin.as_os_str().to_os_string(),
    ];
    for pkg in RUNTIME_PACKAGES {
        pip_args.push(OsString::from(*pkg));
    }
    for extra in &config.extra_packages {
        pip_args.push(OsString::from(extra));
    }
    if let Some(sdk) = &sdk_dir {
        pip_args.push(OsString::from("-e"));
        pip_args.push(sdk.as_os_str().to_os_string());
    }
    run_uv_command(&uv_bin, &pip_args)?;

    let python_version = query_python_version_and_verify(&python_bin, sdk_dir.is_some())?;

    let stamp = RuntimeStamp {
        schema_version: RUNTIME_STAMP_SCHEMA_VERSION,
        python_spec: normalized_spec,
        python_version: python_version.clone(),
        uv_version: uv_version.clone(),
        packages,
        packages_hash,
        sdk_source_dir: sdk_dir_str,
        sdk_pyproject_hash,
        provisioned_at: Utc::now().to_rfc3339(),
    };
    write_json_atomic(&stamp_path, &stamp)?;

    Ok(ProvisionedRuntime {
        uv_bin,
        uv_source,
        uv_version,
        data_dir: subcad_data_dir,
        runtime_dir,
        venv_dir,
        python_bin,
        python_version,
        sdk_source_dir: sdk_dir,
        stamp_path,
        cache_hit: false,
    })
}

/// Cross-platform advisory exclusive file lock (`flock` on Unix, `LockFileEx` on Windows).
struct AdvisoryFileLock {
    file: File,
}

impl AdvisoryFileLock {
    fn acquire_blocking(path: &Path) -> Result<Self, ProvisionError> {
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)
            .map_err(|source| ProvisionError::LockError {
                path: path.to_path_buf(),
                source,
            })?;

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let fd = file.as_raw_fd();
            loop {
                let rc = unsafe { libc::flock(fd, libc::LOCK_EX) };
                if rc == 0 {
                    break;
                }
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(ProvisionError::LockError {
                    path: path.to_path_buf(),
                    source: err,
                });
            }
        }

        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::HANDLE;
            use windows_sys::Win32::Storage::FileSystem::{LockFileEx, LOCKFILE_EXCLUSIVE_LOCK};

            let handle = file.as_raw_handle() as HANDLE;
            let mut overlapped: windows_sys::Win32::System::IO::OVERLAPPED =
                unsafe { std::mem::zeroed() };
            let ok = unsafe {
                LockFileEx(
                    handle,
                    LOCKFILE_EXCLUSIVE_LOCK,
                    0,
                    1,
                    0,
                    &mut overlapped,
                )
            };
            if ok == 0 {
                return Err(ProvisionError::LockError {
                    path: path.to_path_buf(),
                    source: io::Error::last_os_error(),
                });
            }
        }

        let _ = file.set_len(0);
        let _ = file.seek(SeekFrom::Start(0));
        let _ = writeln!(file, "pid={}", std::process::id());
        Ok(Self { file })
    }
}

impl Drop for AdvisoryFileLock {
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
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use tempfile::TempDir;
    use zip::write::SimpleFileOptions;
    use zip::ZipWriter;

    static ENV_TEST_MUTEX: Mutex<()> = Mutex::new(());

    struct MockFetcher {
        responses: HashMap<String, Result<Vec<u8>, String>>,
    }

    impl ArchiveFetcher for MockFetcher {
        fn fetch_bytes(&self, url: &str) -> Result<Vec<u8>, String> {
            self.responses
                .get(url)
                .cloned()
                .unwrap_or_else(|| Err(format!("unexpected mock URL: {url}")))
        }
    }

    fn write_mock_script(path: &Path, content: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, content).unwrap();
        set_executable_permissions(path).unwrap();
    }

    fn build_fake_tar_gz(entry_path: &str, payload: &[u8]) -> Vec<u8> {
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        {
            let mut builder = tar::Builder::new(&mut gz);
            let mut header = tar::Header::new_gnu();
            header.set_size(payload.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            builder.append_data(&mut header, entry_path, payload).unwrap();
            builder.finish().unwrap();
        }
        gz.finish().unwrap()
    }

    fn build_fake_zip(entry_path: &str, payload: &[u8]) -> Vec<u8> {
        let cursor = io::Cursor::new(Vec::new());
        let mut writer = ZipWriter::new(cursor);
        writer
            .start_file(entry_path, SimpleFileOptions::default())
            .unwrap();
        writer.write_all(payload).unwrap();
        writer.finish().unwrap().into_inner()
    }

    fn build_fake_tar_gz_raw(entry_path: &str, payload: &[u8]) -> Vec<u8> {
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        {
            let mut builder = tar::Builder::new(&mut gz);
            let mut header = tar::Header::new_gnu();
            let name_bytes = entry_path.as_bytes();
            let old = header.as_old_mut();
            let copy_len = name_bytes.len().min(old.name.len());
            old.name[..copy_len].copy_from_slice(&name_bytes[..copy_len]);
            header.set_size(payload.len() as u64);
            header.set_mode(0o755);
            header.set_entry_type(tar::EntryType::Regular);
            header.set_cksum();
            builder.append(&header, payload).unwrap();
            builder.finish().unwrap();
        }
        gz.finish().unwrap()
    }

    #[test]
    fn python_version_spec_validation() {
        assert!(is_supported_python_version("3.12"));
        assert!(is_supported_python_version("3.13"));
        assert!(is_supported_python_version("3.12.0"));
        assert!(is_supported_python_version("3.12.11"));
        assert!(is_supported_python_version("3.13.4"));
        assert!(!is_supported_python_version("3.12.abc"));
        assert!(!is_supported_python_version("3.12."));
        assert!(!is_supported_python_version("+3.12"));
        assert!(!is_supported_python_version("3.12.0.1"));
        assert!(!is_supported_python_version("3.11.9"));
        assert!(!is_supported_python_version("3.14.0"));
        assert!(!is_supported_python_version("3.9.6"));
        assert!(!is_supported_python_version(""));
        assert!(!is_supported_python_version("invalid"));

        assert_eq!(normalize_python_spec("3.12").unwrap(), "3.12");
        assert_eq!(normalize_python_spec(" 3.13.2 ").unwrap(), "3.13.2");
        assert_eq!(
            normalize_python_spec(">=3.12, <3.14").unwrap(),
            ">=3.12,<3.14"
        );
        for bad in ["3.9", "3.11", "3.14", "3.12.abc", ""] {
            assert!(matches!(
                normalize_python_spec(bad),
                Err(ProvisionError::InvalidPythonSpec { .. })
            ));
        }
    }

    #[test]
    fn archive_extraction_handles_nested_tar_gz_and_flat_zip() {
        let tar_bytes = build_fake_tar_gz("uv-aarch64-apple-darwin/uv", b"#!/bin/sh\necho uv\n");
        let extracted = extract_uv_from_tar_gz(&tar_bytes, &["uv"]).unwrap();
        assert_eq!(extracted, b"#!/bin/sh\necho uv\n");

        let zip_bytes = build_fake_zip("uv.exe", b"MZ-fake-uv-exe");
        let extracted_zip = extract_uv_from_zip(&zip_bytes, &["uv.exe"]).unwrap();
        assert_eq!(extracted_zip, b"MZ-fake-uv-exe");
    }

    #[test]
    fn archive_extraction_rejects_tar_traversal_and_absolute_paths() {
        let traversal_tar = build_fake_tar_gz_raw("../../evil/uv", b"evil");
        let err = extract_uv_from_tar_gz(&traversal_tar, &["uv"]).unwrap_err();
        assert!(err.contains("unsafe tar.gz entry path"));

        let abs_tar = build_fake_tar_gz_raw("/usr/local/bin/uv", b"evil");
        let err_abs = extract_uv_from_tar_gz(&abs_tar, &["uv"]).unwrap_err();
        assert!(err_abs.contains("unsafe tar.gz entry path"));
    }

    #[test]
    fn subcad_uv_bin_strict_failure_without_fallback() {
        let _guard = ENV_TEST_MUTEX.lock().unwrap();
        let tmp = TempDir::new().unwrap();
        let missing = tmp.path().join("does-not-exist-uv");

        let cfg = ProvisionConfig {
            data_dir_override: Some(tmp.path().to_path_buf()),
            uv_bin_override: Some(missing.clone()),
            allow_bootstrap_download: false,
            ..Default::default()
        };
        let err = discover_or_bootstrap_uv_internal(
            &cfg,
            &tmp.path().join("subcad"),
            None,
            &MockFetcher {
                responses: HashMap::new(),
            },
        )
        .unwrap_err();
        assert!(matches!(err, ProvisionError::InvalidUvEnv { path, .. } if path == missing));

        // Env var SUBCAD_UV_BIN also fails strictly when invalid
        std::env::set_var("SUBCAD_UV_BIN", &missing);
        let cfg_env = ProvisionConfig {
            data_dir_override: Some(tmp.path().to_path_buf()),
            allow_bootstrap_download: false,
            ..Default::default()
        };
        let err_env = discover_or_bootstrap_uv_internal(
            &cfg_env,
            &tmp.path().join("subcad"),
            std::env::var_os("PATH"),
            &MockFetcher {
                responses: HashMap::new(),
            },
        )
        .unwrap_err();
        std::env::remove_var("SUBCAD_UV_BIN");
        assert!(matches!(err_env, ProvisionError::InvalidUvEnv { .. }));
    }

    #[test]
    fn offline_error_contains_diagnostic_instructions() {
        let _guard = ENV_TEST_MUTEX.lock().unwrap();
        std::env::remove_var("SUBCAD_UV_BIN");
        let tmp = TempDir::new().unwrap();
        let cfg = ProvisionConfig {
            data_dir_override: Some(tmp.path().to_path_buf()),
            allow_bootstrap_download: false,
            ..Default::default()
        };
        let err = discover_or_bootstrap_uv_internal(
            &cfg,
            &tmp.path().join("subcad"),
            Some(OsString::from("")),
            &MockFetcher {
                responses: HashMap::new(),
            },
        )
        .unwrap_err();
        match err {
            ProvisionError::UvNotFoundOffline { instructions } => {
                assert!(instructions.contains("SUBCAD_UV_BIN"));
            }
            other => panic!("expected UvNotFoundOffline, got {other:?}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn mock_bootstrap_checksum_verification_and_managed_bin_reuse() {
        let _guard = ENV_TEST_MUTEX.lock().unwrap();
        std::env::remove_var("SUBCAD_UV_BIN");
        let tmp = TempDir::new().unwrap();
        let subcad_data_dir = tmp.path().join("subcad");
        let cfg = ProvisionConfig {
            data_dir_override: Some(tmp.path().to_path_buf()),
            allow_bootstrap_download: true,
            ..Default::default()
        };

        let (asset_name, kind) = uv_release_asset_for(
            std::env::consts::OS,
            std::env::consts::ARCH,
            host_is_musl(),
        )
        .unwrap();
        let (archive_url, sha_url) = uv_archive_urls(None, asset_name);

        let fake_uv_script = b"#!/bin/sh\necho \"uv 0.13.10 (mock)\"\n";
        let archive_bytes = match kind {
            ArchiveKind::TarGz => {
                build_fake_tar_gz("uv-aarch64-apple-darwin/uv", fake_uv_script)
            }
            ArchiveKind::Zip => build_fake_zip("uv.exe", fake_uv_script),
        };
        let digest = sha256_hex(&archive_bytes);

        // 1. Checksum mismatch rejected
        let mut bad_responses = HashMap::new();
        bad_responses.insert(archive_url.clone(), Ok(archive_bytes.clone()));
        bad_responses.insert(
            sha_url.clone(),
            Ok(format!("{}  {asset_name}\n", "0".repeat(64)).into_bytes()),
        );
        let err = discover_or_bootstrap_uv_internal(
            &cfg,
            &subcad_data_dir,
            Some(OsString::from("")),
            &MockFetcher {
                responses: bad_responses,
            },
        )
        .unwrap_err();
        assert!(matches!(err, ProvisionError::ChecksumMismatch { .. }));

        // 2. Valid checksum extracts and verifies uv
        let mut good_responses = HashMap::new();
        good_responses.insert(archive_url, Ok(archive_bytes));
        good_responses.insert(sha_url, Ok(format!("{digest}  {asset_name}\n").into_bytes()));
        let (uv_bin, source, version) = discover_or_bootstrap_uv_internal(
            &cfg,
            &subcad_data_dir,
            Some(OsString::from("")),
            &MockFetcher {
                responses: good_responses,
            },
        )
        .unwrap();
        assert_eq!(source, UvSource::Bootstrapped);
        assert_eq!(version, "uv 0.13.10 (mock)");
        assert_eq!(uv_bin, subcad_data_dir.join("bin").join("uv"));

        // 3. Subsequent discovery hits ManagedBin without downloader
        let (uv_bin2, source2, _) = discover_or_bootstrap_uv_internal(
            &cfg,
            &subcad_data_dir,
            Some(OsString::from("")),
            &MockFetcher {
                responses: HashMap::new(),
            },
        )
        .unwrap();
        assert_eq!(source2, UvSource::ManagedBin);
        assert_eq!(uv_bin2, uv_bin);
    }

    #[cfg(unix)]
    #[test]
    fn ensure_runtime_stamp_cache_hit_invalidation_and_lock_contention() {
        let _guard = ENV_TEST_MUTEX.lock().unwrap();
        let tmp = TempDir::new().unwrap();
        let data_dir = tmp.path().join("data");
        let sdk_dir = tmp.path().join("python");
        fs::create_dir_all(&sdk_dir).unwrap();
        fs::write(sdk_dir.join("pyproject.toml"), "[project]\nname = \"subcad-sdk\"\nversion = \"0.1.0\"\n").unwrap();

        let count_file = tmp.path().join("uv_invocations.log");
        let mock_uv = tmp.path().join("mock-uv");
        let script = format!(
            r#"#!/bin/sh
set -e
if [ "$1" = "--version" ]; then
  echo "uv 0.13.10 (mock)"
  exit 0
fi
echo "$*" >> "{count_file}"
if [ "$1" = "python" ] && [ "$2" = "find" ]; then
  echo "/mock/python3.12"
  exit 0
fi
if [ "$1" = "venv" ]; then
  VENV_DIR="$5"
  mkdir -p "$VENV_DIR/bin"
  printf 'home = /mock\n' > "$VENV_DIR/pyvenv.cfg"
  cat > "$VENV_DIR/bin/python" << 'PYEOF'
#!/bin/sh
if [ "$1" = "-c" ] && echo "$2" | grep -q "version_info"; then
  echo "3.12.11"
  exit 0
fi
exit 0
PYEOF
  chmod +x "$VENV_DIR/bin/python"
  exit 0
fi
if [ "$1" = "pip" ] && [ "$2" = "install" ]; then
  exit 0
fi
exit 1
"#,
            count_file = count_file.display()
        );
        write_mock_script(&mock_uv, &script);

        let cfg = ProvisionConfig {
            data_dir_override: Some(data_dir.clone()),
            uv_bin_override: Some(mock_uv),
            sdk_source_dir: Some(sdk_dir.clone()),
            require_sdk: true,
            allow_bootstrap_download: false,
            ..Default::default()
        };

        // First call provisions and writes stamp
        let rt1 = ensure_runtime(&cfg).unwrap();
        assert!(!rt1.cache_hit);
        assert_eq!(rt1.python_version, "3.12.11");
        assert!(rt1.stamp_path.is_file());

        let runs_after_1 = fs::read_to_string(&count_file).unwrap().lines().count();
        assert!(runs_after_1 >= 3);

        // Second call hits fast-path stamp with zero extra uv pip/venv invocations
        let rt2 = ensure_runtime(&cfg).unwrap();
        assert!(rt2.cache_hit);
        let runs_after_2 = fs::read_to_string(&count_file).unwrap().lines().count();
        assert_eq!(runs_after_2, runs_after_1);

        // Concurrent calls: wipe stamp and spawn 4 threads; only 1 should actually provision
        fs::remove_file(&rt1.stamp_path).unwrap();
        fs::write(&count_file, "").unwrap();
        let shared_cfg = Arc::new(cfg.clone());
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let c = Arc::clone(&shared_cfg);
                std::thread::spawn(move || ensure_runtime(&c).unwrap())
            })
            .collect();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let misses = results.iter().filter(|r| !r.cache_hit).count();
        let hits = results.iter().filter(|r| r.cache_hit).count();
        assert_eq!(misses, 1);
        assert_eq!(hits, 3);

        // Modifying pyproject.toml invalidates the stamp
        fs::write(
            sdk_dir.join("pyproject.toml"),
            "[project]\nname = \"subcad-sdk\"\nversion = \"0.1.1\"\n",
        )
        .unwrap();
        let rt3 = ensure_runtime(&cfg).unwrap();
        assert!(!rt3.cache_hit);
    }

    #[cfg(unix)]
    #[test]
    fn ensure_runtime_prevalidates_python_spec_and_tracks_spec_in_stamp() {
        let _guard = ENV_TEST_MUTEX.lock().unwrap();
        let tmp = TempDir::new().unwrap();
        let data_dir = tmp.path().join("data");
        let sdk_dir = tmp.path().join("python");
        fs::create_dir_all(&sdk_dir).unwrap();
        fs::write(
            sdk_dir.join("pyproject.toml"),
            "[project]\nname = \"subcad-sdk\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();

        let mock_uv = tmp.path().join("mock-uv");
        let script = r#"#!/bin/sh
set -e
if [ "$1" = "--version" ]; then
  echo "uv 0.13.10 (mock)"
  exit 0
fi
if [ "$1" = "python" ] && [ "$2" = "find" ]; then
  echo "/mock/python$3"
  exit 0
fi
if [ "$1" = "venv" ]; then
  SPEC="$3"
  VENV_DIR="$5"
  mkdir -p "$VENV_DIR/bin"
  printf 'home = /mock\n' > "$VENV_DIR/pyvenv.cfg"
  case "$SPEC" in
    3.13*) PY_VER="3.13.2" ;;
    *) PY_VER="3.12.16" ;;
  esac
  cat > "$VENV_DIR/bin/python" << PYEOF
#!/bin/sh
if [ "\$1" = "-c" ] && echo "\$2" | grep -q "version_info"; then
  echo "$PY_VER"
  exit 0
fi
exit 0
PYEOF
  chmod +x "$VENV_DIR/bin/python"
  exit 0
fi
if [ "$1" = "pip" ] && [ "$2" = "install" ]; then
  exit 0
fi
exit 1
"#;
        write_mock_script(&mock_uv, script);

        let cfg_312 = ProvisionConfig {
            data_dir_override: Some(data_dir.clone()),
            uv_bin_override: Some(mock_uv),
            sdk_source_dir: Some(sdk_dir),
            require_sdk: true,
            allow_bootstrap_download: false,
            python_spec: "3.12".to_string(),
            ..Default::default()
        };

        // 1. Provision 3.12 runtime
        let rt_312 = ensure_runtime(&cfg_312).unwrap();
        assert!(!rt_312.cache_hit);
        assert_eq!(rt_312.python_version, "3.12.16");
        let stamp_before = fs::read_to_string(&rt_312.stamp_path).unwrap();

        // 2. Invalid python_spec ("3.9", "3.11", "3.14", "3.12.abc", "") must fail BEFORE
        //    touching the cached 3.12 venv or stamp!
        for bad_spec in ["3.9", "3.11", "3.14", "3.12.abc", ""] {
            let mut bad_cfg = cfg_312.clone();
            bad_cfg.python_spec = bad_spec.to_string();
            let err = ensure_runtime(&bad_cfg).unwrap_err();
            assert!(
                matches!(err, ProvisionError::InvalidPythonSpec { .. }),
                "expected InvalidPythonSpec for '{bad_spec}', got {err:?}"
            );
            assert!(rt_312.venv_dir.join("pyvenv.cfg").is_file());
            assert!(rt_312.python_bin.is_file());
            assert_eq!(fs::read_to_string(&rt_312.stamp_path).unwrap(), stamp_before);
        }

        // Cached 3.12 runtime must still hit cache cleanly
        let rt_312_hit = ensure_runtime(&cfg_312).unwrap();
        assert!(rt_312_hit.cache_hit);
        assert_eq!(rt_312_hit.python_version, "3.12.16");

        // 3. Switching python_spec from "3.12" -> "3.13" invalidates stamp and provisions 3.13
        let mut cfg_313 = cfg_312.clone();
        cfg_313.python_spec = "3.13".to_string();
        let rt_313 = ensure_runtime(&cfg_313).unwrap();
        assert!(!rt_313.cache_hit);
        assert_eq!(rt_313.python_version, "3.13.2");

        let rt_313_hit = ensure_runtime(&cfg_313).unwrap();
        assert!(rt_313_hit.cache_hit);
    }
}
