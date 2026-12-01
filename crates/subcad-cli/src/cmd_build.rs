use crate::{CommandFailure, CommandSuccess};
use clap::Args;
use std::path::PathBuf;
use subcad_core::config::{CadConfig, ConfigError};
use subcad_core::json_output::{error_codes, CliError, ExitCode};
use subcad_worker_host::{
    canonicalize_project_dir, ensure_runtime, ProvisionConfig, WorkerClient, WorkerHostConfig,
    WorkerHostError,
};

#[derive(Debug, Args)]
pub struct BuildArgs {
    /// Named @config configuration to evaluate
    #[arg(long)]
    pub config: Option<String>,

    /// Project directory (defaults to current directory)
    #[arg(long, default_value = ".")]
    pub dir: PathBuf,
}

pub(crate) fn execute(args: BuildArgs) -> Result<CommandSuccess, CommandFailure> {
    if !args.dir.exists() {
        return Err(CommandFailure::new(
            "build",
            ExitCode::UsageError,
            CliError::new(
                error_codes::NOT_FOUND,
                format!("project directory '{}' does not exist", args.dir.display()),
            )
            .with_file(args.dir.display().to_string()),
        ));
    }
    if !args.dir.is_dir() {
        return Err(CommandFailure::new(
            "build",
            ExitCode::UsageError,
            CliError::new(
                error_codes::INVALID_TARGET,
                format!("project path '{}' is not a directory", args.dir.display()),
            )
            .with_file(args.dir.display().to_string()),
        ));
    }

    let canon_dir = canonicalize_project_dir(&args.dir).map_err(|err| {
        CommandFailure::new(
            "build",
            ExitCode::RuntimeError,
            CliError::new(error_codes::IO_ERROR, err.to_string()),
        )
    })?;

    let cad_cfg = CadConfig::from_project_dir(&canon_dir).map_err(|err| match &err {
        ConfigError::Io { path, source } => CommandFailure::new(
            "build",
            ExitCode::RuntimeError,
            CliError::new(
                error_codes::CONFIG_ERROR,
                format!("failed to read {}: {source}", path.display()),
            )
            .with_file("cad.toml"),
        ),
        ConfigError::Parse { line, .. } | ConfigError::Validation { line, .. } => {
            let mut cli_err = CliError::new(error_codes::CONFIG_ERROR, err.to_string());
            if let Some(l) = line.and_then(|v| u32::try_from(v).ok()) {
                cli_err = cli_err.with_location("cad.toml", l);
            } else {
                cli_err = cli_err.with_file("cad.toml");
            }
            CommandFailure::new("build", ExitCode::UsageError, cli_err)
        }
    })?;

    let entry_path = canon_dir.join(&cad_cfg.project.entry);
    if !entry_path.is_file() {
        return Err(CommandFailure::new(
            "build",
            ExitCode::RuntimeError,
            CliError::new(
                error_codes::NOT_FOUND,
                format!("project entry '{}' not found", cad_cfg.project.entry),
            )
            .with_file(&cad_cfg.project.entry),
        ));
    }

    let runtime = ensure_runtime(&ProvisionConfig::default()).map_err(|err| {
        CommandFailure::new(
            "build",
            ExitCode::RuntimeError,
            CliError::new(error_codes::WORKER_ERROR, err.to_string()),
        )
    })?;

    let mut host_cfg =
        WorkerHostConfig::new(&canon_dir, &runtime.runtime_dir).with_cad_config(&cad_cfg);
    host_cfg.python_bin = Some(runtime.python_bin);
    host_cfg.python_sdk_dir = runtime.sdk_source_dir;

    let client = WorkerClient::new(host_cfg).map_err(|err| {
        CommandFailure::new(
            "build",
            ExitCode::RuntimeError,
            CliError::new(error_codes::WORKER_ERROR, err.to_string()),
        )
    })?;

    let build_res = client
        .build_project(&cad_cfg, args.config.as_deref())
        .map_err(|err| match err {
            WorkerHostError::Rpc(werr) => {
                CommandFailure::new("build", werr.suggested_exit_code(), CliError::from(werr))
            }
            other => CommandFailure::new(
                "build",
                ExitCode::RuntimeError,
                CliError::new(error_codes::WORKER_ERROR, other.to_string()),
            ),
        })?;

    let manifest = build_res.parse_scene().map_err(|err| {
        CommandFailure::new(
            "build",
            ExitCode::RuntimeError,
            CliError::new(error_codes::BUILD_ERROR, err.to_string()),
        )
    })?;

    let joint_count = manifest.joints.len();
    let project_name = manifest.project_name;
    let active_config = manifest.active_config;

    let data = serde_json::json!({
        "project_dir": canon_dir.display().to_string(),
        "project_name": project_name,
        "active_config": active_config,
        "configs": build_res.configs,
        "part_count": build_res.part_count,
        "joint_count": joint_count,
        "duration_ms": build_res.duration_ms,
        "scene_path": ".cad/build_cache/scene.json",
        "scene": build_res.scene,
    });

    let human = format!(
        "Built '{}' [config: {}] — {} parts, {} joints in {:.1} ms (.cad/build_cache/scene.json)",
        project_name, active_config, build_res.part_count, joint_count, build_res.duration_ms
    );

    Ok(CommandSuccess {
        command: "build",
        data,
        human,
    })
}
