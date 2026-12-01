//! Core schemas, configuration parser, binary mesh codec, project scaffolder,
//! offline guide, and CLI JSON envelope types for `subcad`.

pub mod config;
pub mod diff;
pub mod export_3mf;
pub mod guide;
pub mod init;
pub mod json_output;
pub mod scene;
pub mod snapshot;

pub use config::{
    builtin_material_profiles, CadConfig, ConfigError, ConfigsSection, ExportConfig,
    MaterialProfile, MaterialSettings, PrinterConfig, ProjectConfig, ResolvedTolerances,
    SandboxConfig, ToleranceOverrides,
};
pub use guide::{get_guide, GuideEntry, GuideSection, GuideTopicInfo, UnknownTopicError, AVAILABLE_TOPICS};
pub use init::{agents_md_content, init_project, InitError, InitOptions, InitReport};
pub use json_output::{
    emit_error, emit_success, error_codes, CliEnvelope, CliError, ExitCode, OutputMode,
};
pub use scene::{
    BBox, CameraState, CollisionEntry, CommentStatus, CommentsFile, DetectedHole, DfmIssue,
    DfmIssueKind, DfmSummary, JointKind, JointMeta, PartMeta, PrinterInfo, SceneError,
    SceneManifest, ScmbError, ScmbHeader, ScmbMesh, SemanticTag, SemanticTagKind, Severity,
    SpatialComment, COMMENTS_SCHEMA_VERSION, DFM_FLAG_COLLISION, DFM_FLAG_FLOATING,
    DFM_FLAG_KNOWN_MASK, DFM_FLAG_OVERHANG, DFM_FLAG_THIN_WALL, SCENE_SCHEMA_VERSION,
    SCMB_HEADER_BYTES, SCMB_MAGIC, SCMB_VERSION,
};
