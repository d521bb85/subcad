use crate::{CommandFailure, CommandSuccess};
use clap::Args;
use subcad_core::guide::get_guide;
use subcad_core::json_output::{error_codes, CliError, ExitCode};

#[derive(Debug, Args)]
pub struct GuideArgs {
    /// Optional guide topic (sdk, fdm, cli, joints, tags, profiles, workflow, overview)
    pub topic: Option<String>,
}

pub(crate) fn execute(args: GuideArgs) -> Result<CommandSuccess, CommandFailure> {
    match get_guide(args.topic.as_deref()) {
        Ok(entry) => {
            let human = entry.content.clone();
            let data = serde_json::to_value(&entry).map_err(|e| {
                CommandFailure::new(
                    "guide",
                    ExitCode::RuntimeError,
                    CliError::new(error_codes::IO_ERROR, e.to_string()),
                )
            })?;
            Ok(CommandSuccess {
                command: "guide",
                data,
                human,
            })
        }
        Err(err) => Err(CommandFailure::new(
            "guide",
            ExitCode::UsageError,
            CliError::new(error_codes::UNKNOWN_TOPIC, err.to_string()),
        )),
    }
}
