//! Warm Python/OCCT worker host and embedded `uv` runtime provisioning.

pub mod daemon;
pub mod protocol;
pub mod provision;
pub mod sha256;

pub use daemon::{
    canonicalize_project_dir, NoopSandboxHook, SandboxHook, WorkerClient, WorkerEndpoint,
    WorkerHookError, WorkerHostConfig, WorkerHostError, WorkerLaunchContext,
    DEFAULT_IDLE_TIMEOUT_SECS, DEFAULT_REQUEST_TIMEOUT_SECS, DEFAULT_STARTUP_TIMEOUT_SECS,
    ENDPOINT_HASH_PREFIX_LEN, UNIX_SUN_PATH_MAX_BYTES,
};
pub use protocol::{
    decode_response_line, encode_request_line, read_frame_line, rpc_error_codes, BuildParams,
    BuildResult, JsonRpcErrorObject, JsonRpcId, JsonRpcRequest, JsonRpcResponse, PingParams,
    PingResult, ProtocolError, ShutdownParams, ShutdownResult, WorkerError, JSONRPC_VERSION,
    MAX_RPC_FRAME_BYTES, METHOD_BUILD, METHOD_PING, METHOD_SHUTDOWN,
};
pub use provision::{
    discover_or_bootstrap_uv, ensure_runtime, is_supported_python_version, normalize_python_spec,
    resolve_base_data_dir, resolve_runtime_dir, resolve_sdk_source_dir, resolve_subcad_data_dir,
    uv_exe_name, venv_python_path, ProvisionConfig, ProvisionError, ProvisionedRuntime,
    RuntimeStamp, UvSource, DEFAULT_UV_VERSION, REQUIRED_PYTHON_SPEC, RUNTIME_PACKAGES,
    RUNTIME_STAMP_SCHEMA_VERSION, UV_PYTHON_INSTALL_SPEC,
};

/// Returns whether the worker host runtime is implemented.
pub fn is_implemented() -> bool {
    true
}

/// Returns the implementation status summary for this crate.
pub fn status() -> &'static str {
    "subcad-worker-host: ready (embedded uv provisioning & warm JSON-RPC 2.0 daemon)"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_implemented() {
        assert!(is_implemented());
        assert!(status().contains("ready"));
    }
}
