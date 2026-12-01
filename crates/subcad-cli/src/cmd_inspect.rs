use crate::{not_implemented, CommandFailure, CommandSuccess};
use clap::Args;
use std::path::PathBuf;

#[derive(Debug, Args)]
pub struct InspectArgs {
    /// Optional part name or external STEP/STL/3MF file path
    pub target: Option<String>,

    /// Named @config configuration to evaluate
    #[arg(long)]
    pub config: Option<String>,

    /// Project directory (defaults to current directory)
    #[arg(long, default_value = ".")]
    pub dir: PathBuf,
}

pub(crate) fn execute(_args: InspectArgs) -> Result<CommandSuccess, CommandFailure> {
    Err(not_implemented("inspect", "M2"))
}
