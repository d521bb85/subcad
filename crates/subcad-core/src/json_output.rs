//! Structured CLI JSON envelope, exit codes, TTY auto-detection, and human formatting helpers.

use serde::Serialize;
use std::io::{self, IsTerminal, Write};

pub mod error_codes {
    pub const CLI_USAGE_ERROR: &str = "CLI_USAGE_ERROR";
    pub const CONFIG_ERROR: &str = "CONFIG_ERROR";
    pub const INIT_CONFLICT: &str = "INIT_CONFLICT";
    pub const INVALID_PROJECT_NAME: &str = "INVALID_PROJECT_NAME";
    pub const INVALID_TARGET: &str = "INVALID_TARGET";
    pub const INIT_ERROR: &str = "INIT_ERROR";
    pub const UNKNOWN_TOPIC: &str = "UNKNOWN_TOPIC";
    pub const BUILD_ERROR: &str = "BUILD_ERROR";
    pub const CHECK_FAILED: &str = "CHECK_FAILED";
    pub const INSPECT_ERROR: &str = "INSPECT_ERROR";
    pub const RENDER_ERROR: &str = "RENDER_ERROR";
    pub const DIFF_ERROR: &str = "DIFF_ERROR";
    pub const EXPORT_ERROR: &str = "EXPORT_ERROR";
    pub const SANDBOX_VIOLATION: &str = "SANDBOX_VIOLATION";
    pub const SANDBOX_TIMEOUT: &str = "SANDBOX_TIMEOUT";
    pub const SANDBOX_OOM: &str = "SANDBOX_OOM";
    pub const WORKER_ERROR: &str = "WORKER_ERROR";
    pub const NOT_FOUND: &str = "NOT_FOUND";
    pub const IO_ERROR: &str = "IO_ERROR";
    pub const NOT_IMPLEMENTED: &str = "NOT_IMPLEMENTED";
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitCode {
    Success = 0,
    RuntimeError = 1,
    UsageError = 2,
    SandboxViolation = 3,
}

impl ExitCode {
    pub const fn code(self) -> i32 {
        self as i32
    }
}

impl From<ExitCode> for i32 {
    fn from(value: ExitCode) -> Self {
        value as i32
    }
}

impl From<ExitCode> for std::process::ExitCode {
    fn from(value: ExitCode) -> Self {
        std::process::ExitCode::from(value as u8)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    Json,
    Human,
}

impl OutputMode {
    pub fn detect(json_flag: bool) -> Self {
        Self::resolve(json_flag, io::stdout().is_terminal())
    }

    pub const fn resolve(json_flag: bool, stdout_is_terminal: bool) -> Self {
        if json_flag || !stdout_is_terminal {
            Self::Json
        } else {
            Self::Human
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CliError {
    pub code: String,
    pub message: String,
    pub file: Option<String>,
    pub line: Option<u32>,
    pub traceback: Option<String>,
}

impl CliError {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            file: None,
            line: None,
            traceback: None,
        }
    }

    pub fn with_location(mut self, file: impl Into<String>, line: u32) -> Self {
        self.file = Some(file.into());
        self.line = Some(line);
        self
    }

    pub fn with_file(mut self, file: impl Into<String>) -> Self {
        self.file = Some(file.into());
        self
    }

    pub fn with_traceback(mut self, traceback: impl Into<String>) -> Self {
        self.traceback = Some(traceback.into());
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CliEnvelope<T: Serialize> {
    pub ok: bool,
    pub command: String,
    pub data: Option<T>,
    pub error: Option<CliError>,
}

impl<T: Serialize> CliEnvelope<T> {
    pub fn ok(command: impl Into<String>, data: T) -> Self {
        Self {
            ok: true,
            command: command.into(),
            data: Some(data),
            error: None,
        }
    }
}

impl CliEnvelope<serde_json::Value> {
    pub fn err(command: impl Into<String>, error: CliError) -> Self {
        Self {
            ok: false,
            command: command.into(),
            data: None,
            error: Some(error),
        }
    }
}

pub fn write_json_envelope<W: Write, T: Serialize>(
    w: &mut W,
    envelope: &CliEnvelope<T>,
) -> io::Result<()> {
    let json = serde_json::to_string(envelope)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    writeln!(w, "{json}")
}

pub fn emit_success<T: Serialize>(
    mode: OutputMode,
    command: &str,
    data: &T,
    human_render: impl FnOnce(&T, &mut dyn Write) -> io::Result<()>,
) -> io::Result<()> {
    let mut out = io::stdout().lock();
    match mode {
        OutputMode::Json => {
            let env = CliEnvelope::ok(command, data);
            write_json_envelope(&mut out, &env)
        }
        OutputMode::Human => human_render(data, &mut out),
    }
}

pub fn emit_error(mode: OutputMode, command: &str, error: &CliError) -> io::Result<()> {
    match mode {
        OutputMode::Json => {
            let mut out = io::stdout().lock();
            let env = CliEnvelope::err(command, error.clone());
            write_json_envelope(&mut out, &env)
        }
        OutputMode::Human => {
            let mut err = io::stderr().lock();
            let color = use_color(io::stderr().is_terminal());
            write_human_error(&mut err, command, error, color)
        }
    }
}

pub fn use_color(is_tty: bool) -> bool {
    is_tty && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
}

pub fn write_human_error(
    w: &mut dyn Write,
    command: &str,
    error: &CliError,
    color: bool,
) -> io::Result<()> {
    if color {
        writeln!(
            w,
            "\x1b[1;31merror[{}]\x1b[0m ({command}): {}",
            error.code, error.message
        )?;
    } else {
        writeln!(w, "error[{}] ({command}): {}", error.code, error.message)?;
    }
    match (&error.file, error.line) {
        (Some(file), Some(line)) => writeln!(w, "  --> {file}:{line}")?,
        (Some(file), None) => writeln!(w, "  --> {file}")?,
        _ => {}
    }
    if let Some(tb) = &error.traceback {
        writeln!(w, "{tb}")?;
    }
    Ok(())
}

/// Helper for concise `key: value` lines in TTY mode.
pub fn write_kv(w: &mut dyn Write, key: &str, val: &str) -> io::Result<()> {
    writeln!(w, "  {key:<16} {val}")
}

pub fn write_section_header(w: &mut dyn Write, title: &str, color: bool) -> io::Result<()> {
    if color {
        writeln!(w, "\x1b[1;36m{title}\x1b[0m")
    } else {
        writeln!(w, "{title}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn success_and_error_envelopes_serialize_canonically() {
        let ok_env = CliEnvelope::ok("init", json!({"dir": "."}));
        let mut buf = Vec::new();
        write_json_envelope(&mut buf, &ok_env).unwrap();
        let line = String::from_utf8(buf).unwrap();
        assert_eq!(line.matches('\n').count(), 1);
        let parsed: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["command"], "init");
        assert_eq!(parsed["data"]["dir"], ".");
        assert!(parsed.get("error").unwrap().is_null());

        let err = CliError::new(error_codes::BUILD_ERROR, "boom")
            .with_location("main.py", 12)
            .with_traceback("tb");
        let err_env = CliEnvelope::err("build", err);
        let mut err_buf = Vec::new();
        write_json_envelope(&mut err_buf, &err_env).unwrap();
        let err_parsed: serde_json::Value =
            serde_json::from_str(std::str::from_utf8(&err_buf).unwrap().trim()).unwrap();
        assert_eq!(err_parsed["ok"], false);
        assert_eq!(err_parsed["command"], "build");
        assert!(err_parsed.get("data").unwrap().is_null());
        assert_eq!(err_parsed["error"]["code"], "BUILD_ERROR");
        assert_eq!(err_parsed["error"]["file"], "main.py");
        assert_eq!(err_parsed["error"]["line"], 12);
        assert_eq!(err_parsed["error"]["traceback"], "tb");

        // None fields must still emit explicit null keys.
        let bare_err = CliEnvelope::err("cli", CliError::new(error_codes::CLI_USAGE_ERROR, "bad"));
        let raw_bare = serde_json::to_string(&bare_err).unwrap();
        assert!(raw_bare.contains("\"file\":null"));
        assert!(raw_bare.contains("\"line\":null"));
        assert!(raw_bare.contains("\"traceback\":null"));
    }

    #[test]
    fn exit_codes_match_contract() {
        assert_eq!(ExitCode::Success.code(), 0);
        assert_eq!(ExitCode::RuntimeError.code(), 1);
        assert_eq!(ExitCode::UsageError.code(), 2);
        assert_eq!(ExitCode::SandboxViolation.code(), 3);
        assert_eq!(i32::from(ExitCode::UsageError), 2);
        assert_eq!(
            std::process::ExitCode::from(ExitCode::SandboxViolation),
            std::process::ExitCode::from(3u8)
        );
    }

    #[test]
    fn tty_auto_detection_logic() {
        assert_eq!(OutputMode::resolve(false, true), OutputMode::Human);
        assert_eq!(OutputMode::resolve(true, true), OutputMode::Json);
        assert_eq!(OutputMode::resolve(false, false), OutputMode::Json);
        assert_eq!(OutputMode::resolve(true, false), OutputMode::Json);
    }

    #[test]
    fn human_error_formatting_respects_color_flag() {
        let err = CliError::new(error_codes::BUILD_ERROR, "boom").with_location("main.py", 12);

        let mut plain = Vec::new();
        write_human_error(&mut plain, "build", &err, false).unwrap();
        let plain_s = String::from_utf8(plain).unwrap();
        assert_eq!(plain_s, "error[BUILD_ERROR] (build): boom\n  --> main.py:12\n");

        let mut colored = Vec::new();
        write_human_error(&mut colored, "build", &err, true).unwrap();
        let colored_s = String::from_utf8(colored).unwrap();
        assert!(colored_s.contains("\x1b[1;31merror[BUILD_ERROR]\x1b[0m"));
    }
}
