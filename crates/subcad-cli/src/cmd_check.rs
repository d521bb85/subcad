use crate::{not_implemented, CommandFailure, CommandSuccess};
use clap::Args;
use std::path::PathBuf;

#[derive(Debug, Args)]
pub struct CheckArgs {
    /// Sweep all non-rigid kinematic joints across their ranges
    #[arg(long)]
    pub sweep_joints: bool,

    /// Number of evenly spaced sweep samples per joint
    #[arg(long, default_value_t = 12)]
    pub sweep_steps: u32,

    /// Named @config configuration to evaluate
    #[arg(long)]
    pub config: Option<String>,

    /// Project directory (defaults to current directory)
    #[arg(long, default_value = ".")]
    pub dir: PathBuf,
}

pub(crate) fn execute(_args: CheckArgs) -> Result<CommandSuccess, CommandFailure> {
    Err(not_implemented("check", "M2"))
}
