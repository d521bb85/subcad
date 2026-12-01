use crate::{not_implemented, CommandFailure, CommandSuccess};
use clap::Args;
use std::path::PathBuf;

#[derive(Debug, Args)]
pub struct OpenArgs {
    /// Project directory to open in desktop viewer
    #[arg(default_value = ".")]
    pub dir: PathBuf,

    /// Named @config configuration to open
    #[arg(long)]
    pub config: Option<String>,
}

pub(crate) fn execute(_args: OpenArgs) -> Result<CommandSuccess, CommandFailure> {
    Err(not_implemented("open", "M5"))
}
