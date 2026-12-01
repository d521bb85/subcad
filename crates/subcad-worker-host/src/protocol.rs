//! Newline-delimited JSON-RPC 2.0 protocol types and framing codec
//! for communication between `subcad-worker-host` and `subcad_worker.server`.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead};
use thiserror::Error;

pub const JSONRPC_VERSION: &str = "2.0";
pub const MAX_RPC_FRAME_BYTES: usize = 32 * 1024 * 1024; // 32 MiB guard

pub const METHOD_PING: &str = "ping";
pub const METHOD_BUILD: &str = "build";
pub const METHOD_SHUTDOWN: &str = "shutdown";

pub mod rpc_error_codes {
    // Standard JSON-RPC 2.0 error codes
    pub const PARSE_ERROR: i64 = -32700;
    pub const INVALID_REQUEST: i64 = -32600;
    pub const METHOD_NOT_FOUND: i64 = -32601;
    pub const INVALID_PARAMS: i64 = -32602;
    pub const INTERNAL_ERROR: i64 = -32603;

    // subcad server error codes (-32000..-32099)
    pub const BUILD_FAILED: i64 = -32001;
    pub const SANDBOX_VIOLATION: i64 = -32002;
    pub const WORKER_SHUTTING_DOWN: i64 = -32003;
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum JsonRpcId {
    Number(i64),
    String(String),
}

fn default_none<T>() -> Option<T> {
    None
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcRequest<P = serde_json::Value> {
    pub jsonrpc: String,
    pub id: JsonRpcId,
    pub method: String,
    #[serde(default = "default_none", skip_serializing_if = "Option::is_none")]
    pub params: Option<P>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse<R = serde_json::Value> {
    pub jsonrpc: String,
    #[serde(default)]
    pub id: Option<JsonRpcId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<R>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcErrorObject>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcErrorObject {
    pub code: i64,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PingParams {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PingResult {
    pub status: String,
    pub pid: u32,
    pub python: String,
    pub build123d_version: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildParams {
    pub project_dir: String,
    #[serde(default)]
    pub config: Option<String>,
    pub cad_toml: serde_json::Value,
}

impl BuildParams {
    pub fn from_cad_config(
        project_dir: impl Into<String>,
        config: Option<String>,
        cad_toml: &subcad_core::CadConfig,
    ) -> Result<Self, serde_json::Error> {
        Ok(Self {
            project_dir: project_dir.into(),
            config,
            cad_toml: serde_json::to_value(cad_toml)?,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildResult {
    pub scene: serde_json::Value,
    pub duration_ms: f64,
    pub part_count: usize,
    #[serde(default)]
    pub configs: Vec<String>,
}

impl BuildResult {
    /// Parses `scene` into typed `subcad_core::SceneManifest` and validates `schema_version`.
    pub fn parse_scene(&self) -> Result<subcad_core::SceneManifest, subcad_core::SceneError> {
        let manifest: subcad_core::SceneManifest = serde_json::from_value(self.scene.clone())?;
        if manifest.schema_version != subcad_core::SCENE_SCHEMA_VERSION {
            return Err(subcad_core::SceneError::UnsupportedSceneVersion(
                manifest.schema_version,
            ));
        }
        Ok(manifest)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShutdownParams {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShutdownResult {
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[error("[{code}] {message}")]
pub struct WorkerError {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub file: Option<String>,
    #[serde(default)]
    pub line: Option<u32>,
    #[serde(default)]
    pub traceback: Option<String>,
}

impl WorkerError {
    /// Converts a JSON-RPC error object into a structured `WorkerError`,
    /// extracting `CliError`-compatible metadata from `err.data` when present.
    pub fn from_rpc_error(err: &JsonRpcErrorObject) -> Self {
        let fallback_code = match err.code {
            rpc_error_codes::PARSE_ERROR => "PARSE_ERROR",
            rpc_error_codes::INVALID_REQUEST => "INVALID_REQUEST",
            rpc_error_codes::METHOD_NOT_FOUND => "METHOD_NOT_FOUND",
            rpc_error_codes::INVALID_PARAMS => "INVALID_PARAMS",
            rpc_error_codes::BUILD_FAILED => subcad_core::error_codes::BUILD_ERROR,
            rpc_error_codes::SANDBOX_VIOLATION => subcad_core::error_codes::SANDBOX_VIOLATION,
            _ => subcad_core::error_codes::WORKER_ERROR,
        };

        let mut code = fallback_code.to_string();
        let mut message = err.message.clone();
        let mut file = None;
        let mut line = None;
        let mut traceback = None;

        if let Some(serde_json::Value::Object(map)) = &err.data {
            if let Some(c) = map.get("code").and_then(|v| v.as_str()) {
                if !c.is_empty() {
                    code = c.to_string();
                }
            }
            if let Some(m) = map.get("message").and_then(|v| v.as_str()) {
                if !m.is_empty() {
                    message = m.to_string();
                }
            }
            if let Some(f) = map.get("file").and_then(|v| v.as_str()) {
                if !f.is_empty() {
                    file = Some(f.to_string());
                }
            }
            if let Some(l) = map.get("line").and_then(|v| v.as_u64()) {
                if let Ok(line_u32) = u32::try_from(l) {
                    line = Some(line_u32);
                }
            }
            if let Some(tb) = map.get("traceback").and_then(|v| v.as_str()) {
                if !tb.is_empty() {
                    traceback = Some(tb.to_string());
                }
            }
        }

        Self {
            code,
            message,
            file,
            line,
            traceback,
        }
    }

    pub fn suggested_exit_code(&self) -> subcad_core::ExitCode {
        match self.code.as_str() {
            subcad_core::error_codes::SANDBOX_VIOLATION
            | subcad_core::error_codes::SANDBOX_TIMEOUT
            | subcad_core::error_codes::SANDBOX_OOM => subcad_core::ExitCode::SandboxViolation,
            _ => subcad_core::ExitCode::RuntimeError,
        }
    }
}

impl From<WorkerError> for subcad_core::CliError {
    fn from(value: WorkerError) -> Self {
        Self {
            code: value.code,
            message: value.message,
            file: value.file,
            line: value.line,
            traceback: value.traceback,
        }
    }
}

impl From<&WorkerError> for subcad_core::CliError {
    fn from(value: &WorkerError) -> Self {
        Self {
            code: value.code.clone(),
            message: value.message.clone(),
            file: value.file.clone(),
            line: value.line,
            traceback: value.traceback.clone(),
        }
    }
}

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("JSON codec error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("worker closed connection before sending a complete response")]
    ConnectionClosed,
    #[error("RPC frame size {actual} bytes exceeds maximum allowed {limit} bytes")]
    FrameTooLarge { limit: usize, actual: usize },
    #[error("invalid JSON-RPC version '{0}' (expected '2.0')")]
    InvalidVersion(String),
    #[error("JSON-RPC response id mismatch: expected {expected:?}, got {actual:?}")]
    IdMismatch {
        expected: JsonRpcId,
        actual: Option<JsonRpcId>,
    },
    #[error("malformed JSON-RPC response: {0}")]
    MalformedResponse(&'static str),
    #[error("invalid JSON-RPC request frame: {0}")]
    InvalidRequestFrame(&'static str),
}

/// Encodes a JSON-RPC 2.0 request as a single newline-delimited JSON frame.
pub fn encode_request_line<P: Serialize>(
    id: &JsonRpcId,
    method: &str,
    params: Option<&P>,
) -> Result<String, ProtocolError> {
    if method.is_empty() || method.contains('\n') || method.contains('\r') {
        return Err(ProtocolError::InvalidRequestFrame(
            "method must be non-empty and must not contain newlines",
        ));
    }
    let req = JsonRpcRequest {
        jsonrpc: JSONRPC_VERSION.to_string(),
        id: id.clone(),
        method: method.to_string(),
        params,
    };
    let mut encoded = serde_json::to_string(&req)?;
    if encoded.contains('\n') || encoded.contains('\r') {
        return Err(ProtocolError::InvalidRequestFrame(
            "encoded JSON request contains raw newline",
        ));
    }
    if encoded.len() + 1 > MAX_RPC_FRAME_BYTES {
        return Err(ProtocolError::FrameTooLarge {
            limit: MAX_RPC_FRAME_BYTES,
            actual: encoded.len() + 1,
        });
    }
    encoded.push('\n');
    Ok(encoded)
}

/// Reads one newline-delimited RPC frame up to `max_bytes` without unbounded buffering.
pub fn read_frame_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<String, ProtocolError> {
    let mut buf = Vec::new();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Err(ProtocolError::ConnectionClosed);
        }

        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let chunk_len = nl_pos + 1;
            let new_total = buf.len().saturating_add(chunk_len);
            if new_total > max_bytes {
                reader.consume(chunk_len);
                return Err(ProtocolError::FrameTooLarge {
                    limit: max_bytes,
                    actual: new_total,
                });
            }
            buf.extend_from_slice(&available[..nl_pos]);
            reader.consume(chunk_len);
            break;
        } else {
            let chunk_len = available.len();
            let new_total = buf.len().saturating_add(chunk_len);
            if new_total > max_bytes {
                reader.consume(chunk_len);
                return Err(ProtocolError::FrameTooLarge {
                    limit: max_bytes,
                    actual: new_total,
                });
            }
            buf.extend_from_slice(available);
            reader.consume(chunk_len);
        }
    }

    if buf.last() == Some(&b'\r') {
        buf.pop();
    }

    String::from_utf8(buf)
        .map_err(|_| ProtocolError::MalformedResponse("response frame is not valid UTF-8"))
}

/// Decodes and validates a JSON-RPC 2.0 response line against `expected_id`.
pub fn decode_response_line<R: DeserializeOwned>(
    line: &str,
    expected_id: &JsonRpcId,
) -> Result<Result<R, WorkerError>, ProtocolError> {
    let val: serde_json::Value = serde_json::from_str(line.trim_end_matches(['\r', '\n']))?;
    let serde_json::Value::Object(mut map) = val else {
        return Err(ProtocolError::MalformedResponse(
            "expected JSON object response",
        ));
    };

    let version = map
        .get("jsonrpc")
        .and_then(|v| v.as_str())
        .ok_or(ProtocolError::MalformedResponse("missing 'jsonrpc' string"))?;
    if version != JSONRPC_VERSION {
        return Err(ProtocolError::InvalidVersion(version.to_string()));
    }

    let has_result = map.contains_key("result");
    let has_error = map.contains_key("error");
    if has_result && has_error {
        return Err(ProtocolError::MalformedResponse(
            "response contains both 'result' and 'error'",
        ));
    }
    if !has_result && !has_error {
        return Err(ProtocolError::MalformedResponse(
            "response contains neither 'result' nor 'error'",
        ));
    }

    let actual_id = match map.get("id") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => {
            let id: JsonRpcId = serde_json::from_value(v.clone())
                .map_err(|_| ProtocolError::MalformedResponse("invalid 'id' field type"))?;
            Some(id)
        }
    };

    if actual_id.as_ref() != Some(expected_id) {
        return Err(ProtocolError::IdMismatch {
            expected: expected_id.clone(),
            actual: actual_id,
        });
    }

    if has_error {
        let err_val = map.remove("error").unwrap();
        let err_obj: JsonRpcErrorObject = serde_json::from_value(err_val)?;
        return Ok(Err(WorkerError::from_rpc_error(&err_obj)));
    }

    let res_val = map.remove("result").unwrap();
    let parsed: R = serde_json::from_value(res_val)?;
    Ok(Ok(parsed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::BufReader;
    use subcad_core::{CadConfig, CliError, ExitCode};

    #[test]
    fn round_trip_ping_build_and_shutdown() {
        let req_line = encode_request_line(&JsonRpcId::Number(1), METHOD_PING, Some(&PingParams {}))
            .expect("encode ping");
        assert!(req_line.ends_with('\n'));
        assert_eq!(req_line.matches('\n').count(), 1);
        let parsed_req: JsonRpcRequest<PingParams> = serde_json::from_str(req_line.trim()).unwrap();
        assert_eq!(parsed_req.method, "ping");
        assert_eq!(parsed_req.id, JsonRpcId::Number(1));

        let ping_resp = r#"{"jsonrpc":"2.0","id":1,"result":{"status":"ok","pid":4242,"python":"3.12.11","build123d_version":"0.13.0"}}"#;
        let decoded: PingResult = decode_response_line(ping_resp, &JsonRpcId::Number(1))
            .unwrap()
            .unwrap();
        assert_eq!(decoded.pid, 4242);
        assert_eq!(decoded.python, "3.12.11");
        assert_eq!(decoded.build123d_version, "0.13.0");

        let cad_cfg = CadConfig::default_for_project("demo");
        let build_params =
            BuildParams::from_cad_config("/tmp/demo", Some("open".into()), &cad_cfg).unwrap();
        let build_line = encode_request_line(
            &JsonRpcId::String("req-2".into()),
            METHOD_BUILD,
            Some(&build_params),
        )
        .unwrap();
        let parsed_build: JsonRpcRequest<BuildParams> =
            serde_json::from_str(build_line.trim()).unwrap();
        assert_eq!(parsed_build.params.unwrap().config.as_deref(), Some("open"));

        let build_resp = json!({
            "jsonrpc": "2.0",
            "id": "req-2",
            "result": {
                "scene": {
                    "schema_version": 1,
                    "project_name": "demo",
                    "active_config": "open",
                    "configs": ["default", "open"],
                    "printer": { "name": "default", "bed": [256.0, 256.0, 256.0], "nozzle": 0.4, "min_wall": 0.8 },
                    "parts": [],
                    "joints": []
                },
                "duration_ms": 12.5,
                "part_count": 0,
                "configs": ["default", "open"]
            }
        });
        let build_res: BuildResult =
            decode_response_line(&build_resp.to_string(), &JsonRpcId::String("req-2".into()))
                .unwrap()
                .unwrap();
        let manifest = build_res.parse_scene().unwrap();
        assert_eq!(manifest.project_name, "demo");
        assert_eq!(manifest.active_config, "open");

        let shutdown_resp = r#"{"jsonrpc":"2.0","id":3,"result":{"status":"shutting_down"}}"#;
        let sd: ShutdownResult = decode_response_line(shutdown_resp, &JsonRpcId::Number(3))
            .unwrap()
            .unwrap();
        assert_eq!(sd.status, "shutting_down");
    }

    #[test]
    fn worker_error_extracts_location_and_maps_to_cli_error() {
        let err_line = json!({
            "jsonrpc": "2.0",
            "id": 9,
            "error": {
                "code": rpc_error_codes::BUILD_FAILED,
                "message": "SyntaxError in main.py",
                "data": {
                    "code": "BUILD_ERROR",
                    "message": "unexpected EOF while parsing",
                    "file": "main.py",
                    "line": 17,
                    "traceback": "Traceback (most recent call last): ..."
                }
            }
        })
        .to_string();

        let worker_err = decode_response_line::<BuildResult>(&err_line, &JsonRpcId::Number(9))
            .unwrap()
            .unwrap_err();
        assert_eq!(worker_err.code, "BUILD_ERROR");
        assert_eq!(worker_err.message, "unexpected EOF while parsing");
        assert_eq!(worker_err.file.as_deref(), Some("main.py"));
        assert_eq!(worker_err.line, Some(17));
        assert!(worker_err.traceback.as_deref().unwrap().contains("Traceback"));
        assert_eq!(worker_err.suggested_exit_code(), ExitCode::RuntimeError);

        let cli_err: CliError = worker_err.into();
        assert_eq!(cli_err.code, "BUILD_ERROR");
        assert_eq!(cli_err.file.as_deref(), Some("main.py"));
        assert_eq!(cli_err.line, Some(17));

        let sandbox_err = WorkerError {
            code: "SANDBOX_TIMEOUT".into(),
            message: "timed out".into(),
            file: None,
            line: None,
            traceback: None,
        };
        assert_eq!(
            sandbox_err.suggested_exit_code(),
            ExitCode::SandboxViolation
        );
    }

    #[test]
    fn rejects_malformed_jsonrpc_responses_and_frame_limits() {
        let id = JsonRpcId::Number(1);

        // Wrong version
        let bad_ver = r#"{"jsonrpc":"1.0","id":1,"result":{"status":"ok"}}"#;
        assert!(matches!(
            decode_response_line::<ShutdownResult>(bad_ver, &id),
            Err(ProtocolError::InvalidVersion(_))
        ));

        // Neither result nor error
        let neither = r#"{"jsonrpc":"2.0","id":1}"#;
        assert!(matches!(
            decode_response_line::<ShutdownResult>(neither, &id),
            Err(ProtocolError::MalformedResponse(_))
        ));

        // Both result and error
        let both =
            r#"{"jsonrpc":"2.0","id":1,"result":{"status":"ok"},"error":{"code":-1,"message":"x"}}"#;
        assert!(matches!(
            decode_response_line::<ShutdownResult>(both, &id),
            Err(ProtocolError::MalformedResponse(_))
        ));

        // ID mismatch
        let wrong_id = r#"{"jsonrpc":"2.0","id":2,"result":{"status":"ok"}}"#;
        assert!(matches!(
            decode_response_line::<ShutdownResult>(wrong_id, &id),
            Err(ProtocolError::IdMismatch { .. })
        ));

        // Frame exceeding max_bytes
        let oversized = b"{\"jsonrpc\":\"2.0\",\"id\":1}\n";
        let mut reader = BufReader::new(&oversized[..]);
        assert!(matches!(
            read_frame_line(&mut reader, 8),
            Err(ProtocolError::FrameTooLarge { limit: 8, .. })
        ));

        // Immediate EOF -> ConnectionClosed
        let empty: &[u8] = b"";
        let mut eof_reader = BufReader::new(empty);
        assert!(matches!(
            read_frame_line(&mut eof_reader, 1024),
            Err(ProtocolError::ConnectionClosed)
        ));

        // CRLF frame succeeds
        let crlf = b"{\"status\":\"ok\"}\r\n";
        let mut crlf_reader = BufReader::new(&crlf[..]);
        assert_eq!(
            read_frame_line(&mut crlf_reader, 1024).unwrap(),
            "{\"status\":\"ok\"}"
        );

        // Empty method rejected
        assert!(matches!(
            encode_request_line(&id, "", Some(&PingParams {})),
            Err(ProtocolError::InvalidRequestFrame(_))
        ));
    }
}
