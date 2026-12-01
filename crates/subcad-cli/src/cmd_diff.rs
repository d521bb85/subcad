use crate::{not_implemented, CommandFailure, CommandSuccess};
use clap::Args;
use std::path::PathBuf;

#[derive(Debug, Args)]
pub struct DiffArgs {
    /// Snapshot ID or Git ref to compare against (defaults to latest snapshot)
    #[arg(value_name = "REF")]
    pub target_ref: Option<String>,

    /// Generate visual diff PNG render
    #[arg(long)]
    pub visual: bool,

    /// Output path for visual diff PNG
    #[arg(long, visible_alias = "output")]
    pub out: Option<PathBuf>,

    /// Named @config configuration
    #[arg(long)]
    pub config: Option<String>,

    /// Project directory (defaults to current directory)
    #[arg(long, default_value = ".")]
    pub dir: PathBuf,
}

pub(crate) fn execute(_args: DiffArgs) -> Result<CommandSuccess, CommandFailure> {
    Err(not_implemented("diff", "M3"))
}
