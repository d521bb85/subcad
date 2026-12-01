use crate::{not_implemented, CommandFailure, CommandSuccess};
use clap::{Args, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum RenderOverlay {
    Dfm,
    Collision,
    None,
}

#[derive(Debug, Args)]
pub struct RenderArgs {
    /// Comma-separated views (iso, front, back, left, right, top, bottom)
    #[arg(long, default_value = "iso")]
    pub views: String,

    /// Camera eye coordinates X,Y,Z
    #[arg(long)]
    pub camera: Option<String>,

    /// Camera target coordinates X,Y,Z
    #[arg(long)]
    pub target: Option<String>,

    /// Focus/zoom on a specific part name
    #[arg(long)]
    pub part: Option<String>,

    /// Focus/zoom on a 3D point X,Y,Z
    #[arg(long)]
    pub point: Option<String>,

    /// Zoom factor when focusing on --part or --point
    #[arg(long)]
    pub zoom: Option<f64>,

    /// Section plane specification (e.g. z=10, x=0, y=5)
    #[arg(long)]
    pub section: Option<String>,

    /// Enable X-ray transparency mode
    #[arg(long)]
    pub xray: bool,

    /// Overlay visualization mode
    #[arg(long, value_enum)]
    pub overlay: Option<RenderOverlay>,

    /// Named @config configuration
    #[arg(long)]
    pub config: Option<String>,

    /// Output image width in pixels
    #[arg(long, default_value_t = 1280)]
    pub width: u32,

    /// Output image height in pixels
    #[arg(long, default_value_t = 960)]
    pub height: u32,

    /// Output PNG path or prefix
    #[arg(long, visible_alias = "output")]
    pub out: Option<PathBuf>,

    /// Project directory (defaults to current directory)
    #[arg(long, default_value = ".")]
    pub dir: PathBuf,
}

pub(crate) fn execute(_args: RenderArgs) -> Result<CommandSuccess, CommandFailure> {
    Err(not_implemented("render", "M3"))
}
