use crate::{CommandFailure, CommandSuccess};
use clap::Args;
use std::path::PathBuf;
use subcad_core::init::{init_project, InitError, InitOptions};
use subcad_core::json_output::{error_codes, CliError, ExitCode};

#[derive(Debug, Args)]
pub struct InitArgs {
    /// Target directory to initialize
    #[arg(default_value = ".")]
    pub dir: PathBuf,

    /// Explicit project name (defaults to directory name)
    #[arg(long)]
    pub name: Option<String>,

    /// Overwrite existing managed files (cad.toml, main.py, AGENTS.md, CLAUDE.md, .gitignore, .cad/comments.json)
    #[arg(long)]
    pub force: bool,
}

pub(crate) fn execute(args: InitArgs) -> Result<CommandSuccess, CommandFailure> {
    let opts = InitOptions {
        target_dir: args.dir,
        name: args.name,
        force: args.force,
    };

    match init_project(&opts) {
        Ok(report) => {
            let data = serde_json::to_value(&report).map_err(|e| {
                CommandFailure::new(
                    "init",
                    ExitCode::RuntimeError,
                    CliError::new(error_codes::INIT_ERROR, e.to_string()),
                )
            })?;
            let human = format!(
                "Initialized subcad project '{}' in {}\n  created files: {}\n",
                report.project_name,
                report.project_dir,
                report.created_files.join(", ")
            );
            Ok(CommandSuccess {
                command: "init",
                data,
                human,
            })
        }
        Err(err) => {
            let (exit_code, code) = match &err {
                InitError::InvalidName(_) => (ExitCode::UsageError, error_codes::INVALID_PROJECT_NAME),
                InitError::InvalidTarget(_) => (ExitCode::UsageError, error_codes::INVALID_TARGET),
                InitError::Conflict { .. } => (ExitCode::RuntimeError, error_codes::INIT_CONFLICT),
                InitError::PathTypeConflict { .. } | InitError::Serialize(_) => {
                    (ExitCode::RuntimeError, error_codes::INIT_ERROR)
                }
                InitError::Io { .. } => (ExitCode::RuntimeError, error_codes::IO_ERROR),
            };
            Err(CommandFailure::new(
                "init",
                exit_code,
                CliError::new(code, err.to_string()),
            ))
        }
    }
}
