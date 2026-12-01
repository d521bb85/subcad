use crate::{not_implemented, CommandFailure, CommandSuccess};
use clap::{Args, Subcommand, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Args)]
pub struct CommentsArgs {
    #[command(subcommand)]
    pub action: CommentsCommand,
}

#[derive(Debug, Subcommand)]
pub enum CommentsCommand {
    /// List spatial comments in .cad/comments.json
    List(CommentsListArgs),
    /// Mark a spatial comment as resolved
    Resolve(CommentsResolveArgs),
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CommentStatusFilter {
    Open,
    Resolved,
    All,
}

#[derive(Debug, Args)]
pub struct CommentsListArgs {
    /// Filter comments by status
    #[arg(long, value_enum, default_value_t = CommentStatusFilter::Open)]
    pub status: CommentStatusFilter,

    /// Filter comments by part name
    #[arg(long)]
    pub part: Option<String>,

    /// Project directory (defaults to current directory)
    #[arg(long, default_value = ".")]
    pub dir: PathBuf,
}

#[derive(Debug, Args)]
pub struct CommentsResolveArgs {
    /// Comment ID to resolve
    pub id: u64,

    /// Optional resolution note
    #[arg(long)]
    pub note: Option<String>,

    /// Project directory (defaults to current directory)
    #[arg(long, default_value = ".")]
    pub dir: PathBuf,
}

pub(crate) fn execute(args: CommentsArgs) -> Result<CommandSuccess, CommandFailure> {
    match args.action {
        CommentsCommand::List(_) => Err(not_implemented("comments list", "M5")),
        CommentsCommand::Resolve(_) => Err(not_implemented("comments resolve", "M5")),
    }
}
