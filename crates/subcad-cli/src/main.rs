mod cmd_build;
mod cmd_check;
mod cmd_comments;
mod cmd_diff;
mod cmd_export;
mod cmd_guide;
mod cmd_init;
mod cmd_inspect;
mod cmd_open;
mod cmd_render;

use clap::error::ErrorKind;
use clap::{Parser, Subcommand};
use std::io::{self, IsTerminal};
use subcad_core::json_output::{
    emit_error, emit_success, error_codes, write_json_envelope, CliEnvelope, CliError, ExitCode,
    OutputMode,
};

#[derive(Debug, Parser)]
#[command(
    name = "subcad",
    version,
    about = "Agent-first cross-platform CAD CLI for FDM 3D printing"
)]
pub struct Cli {
    /// Emit compact structured JSON on stdout (auto-enabled when stdout is non-TTY)
    #[arg(long, global = true)]
    pub json: bool,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Scaffold a new Git-native subcad project
    Init(cmd_init::InitArgs),
    /// Build CAD project in warm sandboxed OCCT worker
    Build(cmd_build::BuildArgs),
    /// Offline compact SDK and FDM cheat-sheet
    Guide(cmd_guide::GuideArgs),
    /// Output JSON geometry introspection for models or external STEP/STL/3MF assets
    Inspect(cmd_inspect::InspectArgs),
    /// Run collision, kinematic sweep, clearance, and FDM DFM checks
    Check(cmd_check::CheckArgs),
    /// Render headless offscreen PNGs (multi-view, zoom, section, X-ray, overlays)
    Render(cmd_render::RenderArgs),
    /// Diff dimension, volume, DFM, collision, and visual deltas across snapshots or Git refs
    Diff(cmd_diff::DiffArgs),
    /// Export printable parts to STEP, STL, or dual-schema 3MF
    Export(cmd_export::ExportArgs),
    /// Launch or focus the desktop inspection viewer for a project
    Open(cmd_open::OpenArgs),
    /// List or resolve 3D spatial comments in .cad/comments.json
    Comments(cmd_comments::CommentsArgs),
}

pub(crate) struct CommandSuccess {
    pub command: &'static str,
    pub data: serde_json::Value,
    pub human: String,
}

pub(crate) struct CommandFailure {
    pub command: &'static str,
    pub exit_code: ExitCode,
    pub error: Box<CliError>,
}

impl CommandFailure {
    pub fn new(command: &'static str, exit_code: ExitCode, error: CliError) -> Self {
        Self {
            command,
            exit_code,
            error: Box::new(error),
        }
    }
}

pub(crate) fn not_implemented(command: &'static str, milestone: &'static str) -> CommandFailure {
    CommandFailure::new(
        command,
        ExitCode::RuntimeError,
        CliError::new(
            error_codes::NOT_IMPLEMENTED,
            format!("'subcad {command}' is not implemented yet (planned for {milestone})"),
        ),
    )
}

fn args_has_json_flag() -> bool {
    for arg in std::env::args_os().skip(1) {
        if arg == "--" {
            break;
        }
        if arg == "--json" || arg == "--json=true" {
            return true;
        }
    }
    false
}

fn first_non_flag_arg() -> String {
    const KNOWN: &[&str] = &[
        "init", "build", "guide", "inspect", "check", "render", "diff", "export", "open",
        "comments",
    ];
    for arg in std::env::args().skip(1) {
        if arg == "--" {
            break;
        }
        if arg.starts_with('-') {
            continue;
        }
        if KNOWN.contains(&arg.as_str()) {
            return arg;
        }
        return "subcad".to_string();
    }
    "subcad".to_string()
}

fn clean_clap_error(err: &clap::Error) -> String {
    let raw = err.to_string();
    let trimmed = raw.trim();
    let without_prefix = trimmed.strip_prefix("error: ").unwrap_or(trimmed);
    if let Some((first_part, _)) = without_prefix.split_once("\n\nUsage:") {
        first_part.trim().to_string()
    } else if let Some((first_part, _)) = without_prefix.split_once("\n\nFor more information") {
        first_part.trim().to_string()
    } else {
        without_prefix.to_string()
    }
}

fn main() {
    let raw_json_mode = args_has_json_flag() || !io::stdout().is_terminal();

    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err) => {
            if matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) {
                let _ = err.print();
                std::process::exit(ExitCode::Success.code());
            }

            let cmd_label = first_non_flag_arg();
            if raw_json_mode {
                let cli_err = CliError::new(error_codes::CLI_USAGE_ERROR, clean_clap_error(&err));
                let env = CliEnvelope::err(cmd_label, cli_err);
                let mut out = io::stdout().lock();
                let _ = write_json_envelope(&mut out, &env);
            } else {
                let _ = err.print();
            }
            std::process::exit(ExitCode::UsageError.code());
        }
    };

    let mode = OutputMode::detect(cli.json);

    let result = match cli.command {
        Commands::Init(args) => cmd_init::execute(args),
        Commands::Build(args) => cmd_build::execute(args),
        Commands::Guide(args) => cmd_guide::execute(args),
        Commands::Inspect(args) => cmd_inspect::execute(args),
        Commands::Check(args) => cmd_check::execute(args),
        Commands::Render(args) => cmd_render::execute(args),
        Commands::Diff(args) => cmd_diff::execute(args),
        Commands::Export(args) => cmd_export::execute(args),
        Commands::Open(args) => cmd_open::execute(args),
        Commands::Comments(args) => cmd_comments::execute(args),
    };

    match result {
        Ok(success) => {
            if let Err(e) = emit_success(mode, success.command, &success.data, |_, out| {
                if success.human.ends_with('\n') {
                    write!(out, "{}", success.human)
                } else {
                    writeln!(out, "{}", success.human)
                }
            }) {
                eprintln!("failed to write output: {e}");
                std::process::exit(ExitCode::RuntimeError.code());
            }
            std::process::exit(ExitCode::Success.code());
        }
        Err(failure) => {
            let _ = emit_error(mode, failure.command, &failure.error);
            std::process::exit(failure.exit_code.code());
        }
    }
}
