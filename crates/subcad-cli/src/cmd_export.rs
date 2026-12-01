use crate::{not_implemented, CommandFailure, CommandSuccess};
use clap::{Args, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ExportFormat {
    Step,
    #[value(name = "3mf")]
    ThreeMf,
    Stl,
}

#[derive(Debug, Args)]
pub struct ExportArgs {
    /// Export format (step, 3mf, stl)
    #[arg(long, value_enum)]
    pub format: Option<ExportFormat>,

    /// Output file path
    #[arg(long, visible_alias = "output")]
    pub out: Option<PathBuf>,

    /// Named @config configuration
    #[arg(long)]
    pub config: Option<String>,

    /// Optional single part name to export
    #[arg(long)]
    pub part: Option<String>,

    /// Project directory (defaults to current directory)
    #[arg(long, default_value = ".")]
    pub dir: PathBuf,
}

pub(crate) fn execute(_args: ExportArgs) -> Result<CommandSuccess, CommandFailure> {
    Err(not_implemented("export", "M4"))
}
