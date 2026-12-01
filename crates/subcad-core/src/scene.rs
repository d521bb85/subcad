//! `scene.json` manifest, `.cad/comments.json` spatial comment store,
//! and `SCMB` little-endian binary mesh codec.

use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

pub const SCENE_SCHEMA_VERSION: u32 = 1;
pub const COMMENTS_SCHEMA_VERSION: u32 = 1;

pub const SCMB_MAGIC: [u8; 4] = *b"SCMB";
pub const SCMB_VERSION: u32 = 1;
pub const SCMB_HEADER_BYTES: usize = 24;

// DFM per-triangle bitflags in SCMB
pub const DFM_FLAG_OVERHANG: u32 = 1 << 0; // >45 deg overhang
pub const DFM_FLAG_THIN_WALL: u32 = 1 << 1; // < printer.min_wall
pub const DFM_FLAG_FLOATING: u32 = 1 << 2; // unsupported floating shell
pub const DFM_FLAG_COLLISION: u32 = 1 << 3; // static or sweep interference
pub const DFM_FLAG_KNOWN_MASK: u32 =
    DFM_FLAG_OVERHANG | DFM_FLAG_THIN_WALL | DFM_FLAG_FLOATING | DFM_FLAG_COLLISION;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn default_true() -> bool {
    true
}

fn default_schema_version() -> u32 {
    SCENE_SCHEMA_VERSION
}

fn default_comments_schema_version() -> u32 {
    COMMENTS_SCHEMA_VERSION
}

fn default_identity_matrix() -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn default_z_axis() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported scene.json schema_version {0} (expected {SCENE_SCHEMA_VERSION})")]
    UnsupportedSceneVersion(u32),
    #[error("unsupported comments.json schema_version {0} (expected {COMMENTS_SCHEMA_VERSION})")]
    UnsupportedCommentsVersion(u32),
    #[error("comment id {0} not found")]
    CommentNotFound(u64),
    #[error(transparent)]
    Scmb(#[from] ScmbError),
}

// ============================================================================
// 1. scene.json Manifest Types
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneManifest {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub project_name: String,
    pub active_config: String,
    #[serde(default)]
    pub configs: Vec<String>,
    pub printer: PrinterInfo,
    #[serde(default)]
    pub parts: Vec<PartMeta>,
    #[serde(default)]
    pub joints: Vec<JointMeta>,
    #[serde(default)]
    pub dfm_summary: DfmSummary,
    #[serde(default)]
    pub collisions: Vec<CollisionEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_id: Option<String>,
}

impl SceneManifest {
    pub fn load(path: &Path) -> Result<Self, SceneError> {
        let raw = fs::read_to_string(path)?;
        let manifest: Self = serde_json::from_str(&raw)?;
        if manifest.schema_version != SCENE_SCHEMA_VERSION {
            return Err(SceneError::UnsupportedSceneVersion(manifest.schema_version));
        }
        Ok(manifest)
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), SceneError> {
        write_json_atomic(path, self)
    }

    pub fn printable_parts(&self) -> impl Iterator<Item = &PartMeta> {
        self.parts.iter().filter(|p| p.printable)
    }

    pub fn find_part(&self, id_or_name: &str) -> Option<&PartMeta> {
        self.parts
            .iter()
            .find(|p| p.id == id_or_name || p.name == id_or_name)
    }

    pub fn overall_bbox(&self) -> Option<BBox> {
        let mut iter = self.parts.iter().map(|p| p.bbox);
        let first = iter.next()?;
        Some(iter.fold(first, |acc, b| acc.union(&b)))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrinterInfo {
    pub name: String,
    pub bed: [f64; 3],
    pub nozzle: f64,
    pub min_wall: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_height: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartMeta {
    pub id: String,
    pub name: String,
    pub material: String,
    pub color: String,
    #[serde(default = "default_true")]
    pub printable: bool,
    #[serde(default)]
    pub print_orientation: [f64; 3],
    /// Row-major 4x4 homogeneous transform matrix.
    #[serde(default = "default_identity_matrix")]
    pub transform: [f64; 16],
    pub bbox: BBox,
    pub volume_mm3: f64,
    pub mesh_bin: String,
    #[serde(default)]
    pub semantic_tags: Vec<SemanticTag>,

    // Optional M2–M5 enrichment fields (omitted when absent)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_area_mm2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_watertight: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_manifold: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_valid: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub holes: Vec<DetectedHole>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plate_index: Option<u32>,
}

impl PartMeta {
    /// Converts row-major `transform` into column-major order for `glam`/`wgpu`.
    pub fn transform_col_major(&self) -> [f64; 16] {
        let m = &self.transform;
        [
            m[0], m[4], m[8], m[12], //
            m[1], m[5], m[9], m[13], //
            m[2], m[6], m[10], m[14], //
            m[3], m[7], m[11], m[15],
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl BBox {
    pub fn size(&self) -> [f64; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    pub fn center(&self) -> [f64; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    pub fn is_valid(&self) -> bool {
        (0..3).all(|i| {
            self.min[i].is_finite() && self.max[i].is_finite() && self.min[i] <= self.max[i]
        })
    }

    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    pub fn intersects(&self, other: &Self) -> bool {
        (0..3).all(|i| self.min[i] <= other.max[i] && self.max[i] >= other.min[i])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticTagKind {
    Face,
    Edge,
    Interface,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticTag {
    pub kind: SemanticTagKind,
    pub name: String,
    pub center: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub area: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geom_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<[f64; 3]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectedHole {
    pub center: [f64; 3],
    pub axis: [f64; 3],
    pub diameter_mm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub through: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JointKind {
    Rigid,
    Revolute,
    Linear,
    Cylindrical,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointMeta {
    pub id: String,
    pub kind: JointKind,
    pub parent_part: String,
    pub child_part: String,
    #[serde(default)]
    pub axis_origin: [f64; 3],
    #[serde(default = "default_z_axis")]
    pub axis_dir: [f64; 3],
    /// Primary DOF range: degrees for revolute/cylindrical, mm for linear, `[0, 0]` for rigid.
    #[serde(default)]
    pub range: [f64; 2],
    #[serde(default)]
    pub value: f64,
    /// Secondary linear DOF for cylindrical joints (mm).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_range: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_value: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DfmSummary {
    #[serde(default = "default_true")]
    pub passed: bool,
    #[serde(default)]
    pub issues: Vec<DfmIssue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bed_contact_area_mm2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fits_build_volume: Option<bool>,
}

impl Default for DfmSummary {
    fn default() -> Self {
        Self {
            passed: true,
            issues: Vec::new(),
            bed_contact_area_mm2: None,
            fits_build_volume: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DfmIssueKind {
    Overhang,
    ThinWall,
    FloatingRegion,
    BedContact,
    BuildVolume,
    Clearance,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Error,
    Warning,
    Info,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DfmIssue {
    pub kind: DfmIssueKind,
    pub severity: Severity,
    #[serde(alias = "part_name")]
    pub part_id: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub face_ids: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionEntry {
    pub part_a: String,
    pub part_b: String,
    #[serde(default)]
    pub volume_mm3: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub penetration_depth_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<BBox>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub joint_state: BTreeMap<String, f64>,
    #[serde(default)]
    pub is_sweep: bool,
}

// ============================================================================
// 2. .cad/comments.json Types
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommentsFile {
    #[serde(default = "default_comments_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub comments: Vec<SpatialComment>,
}

impl Default for CommentsFile {
    fn default() -> Self {
        Self {
            schema_version: COMMENTS_SCHEMA_VERSION,
            comments: Vec::new(),
        }
    }
}

impl CommentsFile {
    pub fn load(path: &Path) -> Result<Self, SceneError> {
        let raw = fs::read_to_string(path)?;
        let file: Self = serde_json::from_str(&raw)?;
        if file.schema_version != COMMENTS_SCHEMA_VERSION {
            return Err(SceneError::UnsupportedCommentsVersion(file.schema_version));
        }
        Ok(file)
    }

    pub fn load_or_default(path: &Path) -> Result<Self, SceneError> {
        match fs::read_to_string(path) {
            Ok(raw) => {
                let file: Self = serde_json::from_str(&raw)?;
                if file.schema_version != COMMENTS_SCHEMA_VERSION {
                    return Err(SceneError::UnsupportedCommentsVersion(file.schema_version));
                }
                Ok(file)
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(SceneError::Io(e)),
        }
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), SceneError> {
        write_json_atomic(path, self)
    }

    pub fn next_id(&self) -> u64 {
        self.comments.iter().map(|c| c.id).max().unwrap_or(0) + 1
    }

    pub fn resolve(
        &mut self,
        id: u64,
        note: Option<String>,
        resolved_at: String,
    ) -> Result<&SpatialComment, SceneError> {
        let c = self
            .comments
            .iter_mut()
            .find(|c| c.id == id)
            .ok_or(SceneError::CommentNotFound(id))?;
        c.status = CommentStatus::Resolved;
        c.resolution_note = note;
        c.resolved_at = Some(resolved_at);
        Ok(c)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommentStatus {
    Open,
    Resolved,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialComment {
    pub id: u64,
    pub status: CommentStatus,
    pub text: String,
    pub resolution_note: Option<String>,
    pub part_name: String,
    pub semantic_face_tag: Option<String>,
    pub point_xyz: [f64; 3],
    pub normal_xyz: [f64; 3],
    pub camera_state: CameraState,
    pub config_name: String,
    #[serde(default)]
    pub joint_values: BTreeMap<String, f64>,
    pub screenshot_path: Option<String>,
    pub created_at: String,
    pub resolved_at: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraState {
    #[serde(alias = "pos")]
    pub position: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub fov: f64,
}

// ============================================================================
// 3. SCMB Binary Mesh Format
// ============================================================================

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ScmbError {
    #[error("truncated SCMB header: expected 24 bytes, got {actual}")]
    TruncatedHeader { actual: usize },
    #[error("invalid SCMB magic: expected 'SCMB', got {found:?}")]
    InvalidMagic { found: [u8; 4] },
    #[error("unsupported SCMB version {version} (expected {SCMB_VERSION})")]
    UnsupportedVersion { version: u32 },
    #[error("invalid has_dfm_flags header value {0} (expected 0 or 1)")]
    InvalidDfmHeaderFlag(u32),
    #[error("invalid SCMB index_count {index_count}: must be divisible by 3")]
    InvalidIndexCount { index_count: u32 },
    #[error("integer overflow computing SCMB buffer size")]
    SizeOverflow,
    #[error("truncated SCMB payload: expected {expected} total bytes, got {actual}")]
    TruncatedPayload { expected: usize, actual: usize },
    #[error("unexpected trailing bytes in SCMB payload: expected {expected} bytes, got {actual}")]
    TrailingBytes { expected: usize, actual: usize },
    #[error(
        "vertex index {index_value} at indices[{index_pos}] out of bounds (vertex_count = {vertex_count})"
    )]
    IndexOutOfBounds {
        index_pos: usize,
        index_value: u32,
        vertex_count: u32,
    },
    #[error("non-finite f32 value in {section} at float index {offset}")]
    NonFiniteFloat {
        section: &'static str,
        offset: usize,
    },
    #[error("positions length ({0}) must be a multiple of 3")]
    InvalidPositionsLength(usize),
    #[error("normals length ({normals}) does not match positions length ({positions})")]
    NormalsLengthMismatch { positions: usize, normals: usize },
    #[error("triangle_face_ids length ({actual}) does not match triangle count ({expected})")]
    FaceIdsLengthMismatch { expected: usize, actual: usize },
    #[error("triangle_dfm_flags length ({actual}) does not match triangle count ({expected})")]
    DfmFlagsLengthMismatch { expected: usize, actual: usize },
    #[error("mesh element count exceeds u32::MAX")]
    CountExceedsU32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScmbHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    pub has_dfm_flags: u32,
    pub reserved: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScmbMesh {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub indices: Vec<u32>,
    pub triangle_face_ids: Vec<u32>,
    /// `Some(flags)` -> `has_dfm_flags = 1`; `None` -> `has_dfm_flags = 0`.
    pub triangle_dfm_flags: Option<Vec<u32>>,
}

impl ScmbMesh {
    pub fn vertex_count(&self) -> usize {
        self.positions.len() / 3
    }

    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn dfm_flags_for_triangle(&self, tri_idx: usize) -> u32 {
        self.triangle_dfm_flags
            .as_ref()
            .and_then(|v| v.get(tri_idx).copied())
            .unwrap_or(0)
    }

    pub fn effective_dfm_flags(&self) -> Cow<'_, [u32]> {
        match &self.triangle_dfm_flags {
            Some(v) => Cow::Borrowed(v.as_slice()),
            None => Cow::Owned(vec![0u32; self.triangle_count()]),
        }
    }

    pub fn validate(&self) -> Result<(), ScmbError> {
        if self.positions.len() % 3 != 0 {
            return Err(ScmbError::InvalidPositionsLength(self.positions.len()));
        }
        if self.normals.len() != self.positions.len() {
            return Err(ScmbError::NormalsLengthMismatch {
                positions: self.positions.len(),
                normals: self.normals.len(),
            });
        }
        if self.indices.len() % 3 != 0 {
            let ic = u32::try_from(self.indices.len()).map_err(|_| ScmbError::CountExceedsU32)?;
            return Err(ScmbError::InvalidIndexCount { index_count: ic });
        }
        let v_count = u32::try_from(self.vertex_count()).map_err(|_| ScmbError::CountExceedsU32)?;
        let _i_count = u32::try_from(self.indices.len()).map_err(|_| ScmbError::CountExceedsU32)?;
        let tri_count = self.indices.len() / 3;

        if self.triangle_face_ids.len() != tri_count {
            return Err(ScmbError::FaceIdsLengthMismatch {
                expected: tri_count,
                actual: self.triangle_face_ids.len(),
            });
        }
        if let Some(dfm) = &self.triangle_dfm_flags {
            if dfm.len() != tri_count {
                return Err(ScmbError::DfmFlagsLengthMismatch {
                    expected: tri_count,
                    actual: dfm.len(),
                });
            }
        }
        for (i, &v) in self.positions.iter().enumerate() {
            if !v.is_finite() {
                return Err(ScmbError::NonFiniteFloat {
                    section: "positions",
                    offset: i,
                });
            }
        }
        for (i, &v) in self.normals.iter().enumerate() {
            if !v.is_finite() {
                return Err(ScmbError::NonFiniteFloat {
                    section: "normals",
                    offset: i,
                });
            }
        }
        for (pos, &idx) in self.indices.iter().enumerate() {
            if idx >= v_count {
                return Err(ScmbError::IndexOutOfBounds {
                    index_pos: pos,
                    index_value: idx,
                    vertex_count: v_count,
                });
            }
        }
        Ok(())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ScmbError> {
        if bytes.len() < SCMB_HEADER_BYTES {
            return Err(ScmbError::TruncatedHeader {
                actual: bytes.len(),
            });
        }
        let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
        if magic != SCMB_MAGIC {
            return Err(ScmbError::InvalidMagic { found: magic });
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != SCMB_VERSION {
            return Err(ScmbError::UnsupportedVersion { version });
        }
        let vertex_count = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let index_count = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let has_dfm_flags = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let _reserved = u32::from_le_bytes(bytes[20..24].try_into().unwrap());

        if has_dfm_flags > 1 {
            return Err(ScmbError::InvalidDfmHeaderFlag(has_dfm_flags));
        }
        if index_count % 3 != 0 {
            return Err(ScmbError::InvalidIndexCount { index_count });
        }

        let v_count = usize::try_from(vertex_count).map_err(|_| ScmbError::SizeOverflow)?;
        let i_count = usize::try_from(index_count).map_err(|_| ScmbError::SizeOverflow)?;
        let tri_count = i_count / 3;

        let v_floats = v_count.checked_mul(3).ok_or(ScmbError::SizeOverflow)?;
        let pos_bytes = v_floats.checked_mul(4).ok_or(ScmbError::SizeOverflow)?;
        let norm_bytes = pos_bytes;
        let idx_bytes = i_count.checked_mul(4).ok_or(ScmbError::SizeOverflow)?;
        let face_bytes = tri_count.checked_mul(4).ok_or(ScmbError::SizeOverflow)?;
        let dfm_bytes = if has_dfm_flags == 1 { face_bytes } else { 0 };

        let expected_len = SCMB_HEADER_BYTES
            .checked_add(pos_bytes)
            .and_then(|n| n.checked_add(norm_bytes))
            .and_then(|n| n.checked_add(idx_bytes))
            .and_then(|n| n.checked_add(face_bytes))
            .and_then(|n| n.checked_add(dfm_bytes))
            .ok_or(ScmbError::SizeOverflow)?;

        if bytes.len() < expected_len {
            return Err(ScmbError::TruncatedPayload {
                expected: expected_len,
                actual: bytes.len(),
            });
        }
        if bytes.len() > expected_len {
            return Err(ScmbError::TrailingBytes {
                expected: expected_len,
                actual: bytes.len(),
            });
        }

        let mut cursor = SCMB_HEADER_BYTES;
        let positions = read_f32_le_slice(&bytes[cursor..cursor + pos_bytes], "positions")?;
        cursor += pos_bytes;
        let normals = read_f32_le_slice(&bytes[cursor..cursor + norm_bytes], "normals")?;
        cursor += norm_bytes;
        let indices = read_u32_le_slice(&bytes[cursor..cursor + idx_bytes]);
        cursor += idx_bytes;
        for (pos, &idx) in indices.iter().enumerate() {
            if idx >= vertex_count {
                return Err(ScmbError::IndexOutOfBounds {
                    index_pos: pos,
                    index_value: idx,
                    vertex_count,
                });
            }
        }
        let triangle_face_ids = read_u32_le_slice(&bytes[cursor..cursor + face_bytes]);
        cursor += face_bytes;
        let triangle_dfm_flags = if has_dfm_flags == 1 {
            Some(read_u32_le_slice(&bytes[cursor..cursor + dfm_bytes]))
        } else {
            None
        };

        Ok(Self {
            positions,
            normals,
            indices,
            triangle_face_ids,
            triangle_dfm_flags,
        })
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, ScmbError> {
        self.validate()?;
        let v_count = self.vertex_count();
        let i_count = self.indices.len();
        let tri_count = self.triangle_count();
        let has_dfm = u32::from(self.triangle_dfm_flags.is_some());

        let total_bytes = SCMB_HEADER_BYTES
            .checked_add(v_count.checked_mul(24).ok_or(ScmbError::SizeOverflow)?)
            .and_then(|n| n.checked_add(i_count.checked_mul(4)?))
            .and_then(|n| n.checked_add(tri_count.checked_mul(4)?))
            .and_then(|n| {
                if has_dfm == 1 {
                    n.checked_add(tri_count.checked_mul(4)?)
                } else {
                    Some(n)
                }
            })
            .ok_or(ScmbError::SizeOverflow)?;

        let mut out = Vec::with_capacity(total_bytes);
        out.extend_from_slice(&SCMB_MAGIC);
        out.extend_from_slice(&SCMB_VERSION.to_le_bytes());
        out.extend_from_slice(&(v_count as u32).to_le_bytes());
        out.extend_from_slice(&(i_count as u32).to_le_bytes());
        out.extend_from_slice(&has_dfm.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved = 0

        for &v in &self.positions {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.normals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &idx in &self.indices {
            out.extend_from_slice(&idx.to_le_bytes());
        }
        for &fid in &self.triangle_face_ids {
            out.extend_from_slice(&fid.to_le_bytes());
        }
        if let Some(dfm) = &self.triangle_dfm_flags {
            for &flag in dfm {
                out.extend_from_slice(&flag.to_le_bytes());
            }
        }
        Ok(out)
    }

    pub fn load_file(path: &Path) -> Result<Self, SceneError> {
        let bytes = fs::read(path)?;
        Ok(Self::from_bytes(&bytes)?)
    }

    pub fn write_file(&self, path: &Path) -> Result<(), SceneError> {
        let bytes = self.to_bytes()?;
        write_bytes_atomic(path, &bytes)
    }
}

fn read_f32_le_slice(bytes: &[u8], section: &'static str) -> Result<Vec<f32>, ScmbError> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        let val = f32::from_le_bytes(chunk.try_into().unwrap());
        if !val.is_finite() {
            return Err(ScmbError::NonFiniteFloat { section, offset: i });
        }
        out.push(val);
    }
    Ok(out)
}

fn read_u32_le_slice(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), SceneError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("data.tmp");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
    let write_res = (|| -> io::Result<()> {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(SceneError::Io(err));
    }
    Ok(())
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), SceneError> {
    let mut buf = serde_json::to_vec_pretty(value)?;
    buf.push(b'\n');
    write_bytes_atomic(path, &buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample_quad_mesh(with_dfm: bool) -> ScmbMesh {
        ScmbMesh {
            positions: vec![
                0.0, 0.0, 0.0, // v0
                10.0, 0.0, 0.0, // v1
                10.0, 10.0, 0.0, // v2
                0.0, 10.0, 0.0, // v3
            ],
            normals: vec![
                0.0, 0.0, 1.0, // n0
                0.0, 0.0, 1.0, // n1
                0.0, 0.0, 1.0, // n2
                0.0, 0.0, 1.0, // n3
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            triangle_face_ids: vec![1, 2],
            triangle_dfm_flags: if with_dfm {
                Some(vec![DFM_FLAG_OVERHANG | DFM_FLAG_THIN_WALL, 0])
            } else {
                None
            },
        }
    }

    #[test]
    fn scene_manifest_golden_project_md_round_trip() {
        let golden = r##"{
          "schema_version": 1,
          "project_name": "enclosure",
          "active_config": "default",
          "configs": ["default", "open", "closed"],
          "printer": { "name": "bambu_p1s", "bed": [256, 256, 256], "nozzle": 0.4, "min_wall": 0.8 },
          "parts": [
            {
              "id": "base",
              "name": "base",
              "material": "PLA",
              "color": "#2B6CB0",
              "printable": true,
              "print_orientation": [0, 0, 0],
              "transform": [1,0,0,10, 0,1,0,20, 0,0,1,30, 0,0,0,1],
              "bbox": { "min": [0,0,0], "max": [50,50,20] },
              "volume_mm3": 12345.6,
              "mesh_bin": "meshes/base.bin",
              "semantic_tags": [{ "kind": "face", "name": "mounting_top", "center": [25,25,20], "normal": [0,0,1] }]
            },
            {
              "id": "bolt_m3",
              "name": "bolt_m3",
              "material": "STEEL",
              "color": "#888888",
              "printable": false,
              "print_orientation": [0, 0, 0],
              "transform": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
              "bbox": { "min": [-5,-5,20], "max": [5,5,32] },
              "volume_mm3": 150.0,
              "mesh_bin": "meshes/bolt_m3.bin",
              "semantic_tags": []
            }
          ],
          "joints": [
            {
              "id": "lid_hinge",
              "kind": "revolute",
              "parent_part": "base",
              "child_part": "lid",
              "axis_origin": [0, 25, 20],
              "axis_dir": [1, 0, 0],
              "range": [0, 120],
              "value": 0
            }
          ],
          "dfm_summary": { "passed": true, "issues": [] },
          "collisions": []
        }"##;

        let manifest: SceneManifest = serde_json::from_str(golden).unwrap();
        assert_eq!(manifest.schema_version, 1);
        assert_eq!(manifest.printable_parts().count(), 1);
        assert_eq!(manifest.printable_parts().next().unwrap().id, "base");

        let overall = manifest.overall_bbox().unwrap();
        assert_eq!(overall.min, [-5.0, -5.0, 0.0]);
        assert_eq!(overall.max, [50.0, 50.0, 32.0]);

        let col_major = manifest.parts[0].transform_col_major();
        assert_eq!(col_major[12], 10.0);
        assert_eq!(col_major[13], 20.0);
        assert_eq!(col_major[14], 30.0);
        assert_eq!(col_major[15], 1.0);

        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("scene.json");
        manifest.save_atomic(&path).unwrap();
        let reloaded = SceneManifest::load(&path).unwrap();
        assert_eq!(reloaded, manifest);
    }

    #[test]
    fn scene_manifest_rejects_unsupported_version() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("scene.json");
        fs::write(
            &path,
            r#"{"schema_version":99,"project_name":"x","active_config":"default","printer":{"name":"p","bed":[200,200,200],"nozzle":0.4,"min_wall":0.8}}"#,
        )
        .unwrap();
        let err = SceneManifest::load(&path).unwrap_err();
        assert!(matches!(err, SceneError::UnsupportedSceneVersion(99)));
    }

    #[test]
    fn comments_file_round_trip_resolve_and_null_preservation() {
        let golden = r#"{
          "schema_version": 1,
          "comments": [
            {
              "id": 1,
              "status": "open",
              "text": "Too thin around USB port",
              "resolution_note": null,
              "part_name": "enclosure_base",
              "semantic_face_tag": "usb_wall",
              "point_xyz": [12.4, 0.0, 8.2],
              "normal_xyz": [0.0, -1.0, 0.0],
              "camera_state": { "pos": [60, -60, 45], "target": [12.4, 0, 8.2], "up": [0, 0, 1], "fov": 45 },
              "config_name": "closed",
              "joint_values": { "z_arm": 10.0, "a_hinge": 45.0 },
              "screenshot_path": ".cad/comment_shots/comment_1.png",
              "created_at": "2026-12-01T08:00:00Z",
              "resolved_at": null
            }
          ]
        }"#;

        let mut file: CommentsFile = serde_json::from_str(golden).unwrap();
        assert_eq!(file.next_id(), 2);

        let json_out = serde_json::to_string(&file).unwrap();
        assert!(json_out.contains("\"resolution_note\":null"));
        assert!(json_out.contains("\"resolved_at\":null"));
        // BTreeMap guarantees sorted keys: a_hinge before z_arm.
        let a_idx = json_out.find("\"a_hinge\"").unwrap();
        let z_idx = json_out.find("\"z_arm\"").unwrap();
        assert!(a_idx < z_idx);

        file.resolve(
            1,
            Some("Thickened wall to 1.6mm".to_string()),
            "2026-12-01T09:00:00Z".to_string(),
        )
        .unwrap();
        assert_eq!(file.comments[0].status, CommentStatus::Resolved);
        assert_eq!(
            file.comments[0].resolution_note.as_deref(),
            Some("Thickened wall to 1.6mm")
        );

        let err = file
            .resolve(999, None, "2026-12-01T09:00:00Z".to_string())
            .unwrap_err();
        assert!(matches!(err, SceneError::CommentNotFound(999)));

        let tmp = TempDir::new().unwrap();
        let comments_path = tmp.path().join(".cad/comments.json");
        assert_eq!(
            CommentsFile::load_or_default(&comments_path).unwrap(),
            CommentsFile::default()
        );
        file.save_atomic(&comments_path).unwrap();
        let loaded = CommentsFile::load(&comments_path).unwrap();
        assert_eq!(loaded, file);
    }

    #[test]
    fn scmb_round_trip_with_and_without_dfm_flags() {
        let with_dfm = sample_quad_mesh(true);
        let bytes = with_dfm.to_bytes().unwrap();
        assert_eq!(&bytes[0..4], b"SCMB");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 6);
        assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(bytes[20..24].try_into().unwrap()), 0);
        assert_eq!(bytes.len(), 24 + 4 * 24 + 6 * 4 + 2 * 4 + 2 * 4);
        assert_eq!(ScmbMesh::from_bytes(&bytes).unwrap(), with_dfm);

        let no_dfm = sample_quad_mesh(false);
        let bytes_no_dfm = no_dfm.to_bytes().unwrap();
        assert_eq!(
            u32::from_le_bytes(bytes_no_dfm[16..20].try_into().unwrap()),
            0
        );
        assert_eq!(bytes_no_dfm.len(), 24 + 4 * 24 + 6 * 4 + 2 * 4);
        assert_eq!(ScmbMesh::from_bytes(&bytes_no_dfm).unwrap(), no_dfm);
        assert_eq!(no_dfm.dfm_flags_for_triangle(0), 0);
        assert_eq!(no_dfm.effective_dfm_flags().as_ref(), &[0, 0]);
    }

    #[test]
    fn scmb_empty_mesh_and_reserved_tolerance() {
        let empty = ScmbMesh {
            positions: vec![],
            normals: vec![],
            indices: vec![],
            triangle_face_ids: vec![],
            triangle_dfm_flags: Some(vec![]),
        };
        let mut bytes = empty.to_bytes().unwrap();
        assert_eq!(bytes.len(), 24);
        assert_eq!(ScmbMesh::from_bytes(&bytes).unwrap(), empty);

        // Non-zero reserved header bytes are tolerated on read, reset to 0 on write.
        bytes[20..24].copy_from_slice(&42u32.to_le_bytes());
        let parsed = ScmbMesh::from_bytes(&bytes).unwrap();
        assert_eq!(parsed, empty);
        let rewritten = parsed.to_bytes().unwrap();
        assert_eq!(&rewritten[20..24], &[0, 0, 0, 0]);
    }

    #[test]
    fn scmb_validation_and_corrupt_header_errors() {
        assert!(matches!(
            ScmbMesh::from_bytes(&[0u8; 23]),
            Err(ScmbError::TruncatedHeader { actual: 23 })
        ));

        let mut bad_magic = sample_quad_mesh(true).to_bytes().unwrap();
        bad_magic[0..4].copy_from_slice(b"ABCD");
        assert_eq!(
            ScmbMesh::from_bytes(&bad_magic),
            Err(ScmbError::InvalidMagic { found: *b"ABCD" })
        );

        let mut bad_ver = sample_quad_mesh(true).to_bytes().unwrap();
        bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            ScmbMesh::from_bytes(&bad_ver),
            Err(ScmbError::UnsupportedVersion { version: 2 })
        ));

        let mut bad_dfm_flag = sample_quad_mesh(true).to_bytes().unwrap();
        bad_dfm_flag[16..20].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            ScmbMesh::from_bytes(&bad_dfm_flag),
            Err(ScmbError::InvalidDfmHeaderFlag(2))
        );

        let mut bad_idx_count = sample_quad_mesh(true).to_bytes().unwrap();
        bad_idx_count[12..16].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(
            ScmbMesh::from_bytes(&bad_idx_count),
            Err(ScmbError::InvalidIndexCount { index_count: 4 })
        );

        let valid_bytes = sample_quad_mesh(true).to_bytes().unwrap();
        assert!(matches!(
            ScmbMesh::from_bytes(&valid_bytes[..valid_bytes.len() - 1]),
            Err(ScmbError::TruncatedPayload { .. })
        ));

        let mut trailing = valid_bytes.clone();
        trailing.push(0xFF);
        assert!(matches!(
            ScmbMesh::from_bytes(&trailing),
            Err(ScmbError::TrailingBytes { .. })
        ));

        // Forged huge vertex_count must return SizeOverflow or TruncatedPayload without OOM.
        let mut overflow_hdr = [0u8; 24];
        overflow_hdr[0..4].copy_from_slice(b"SCMB");
        overflow_hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
        overflow_hdr[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        overflow_hdr[12..16].copy_from_slice(&3u32.to_le_bytes());
        let overflow_res = ScmbMesh::from_bytes(&overflow_hdr);
        assert!(matches!(
            overflow_res,
            Err(ScmbError::SizeOverflow | ScmbError::TruncatedPayload { .. })
        ));

        // Out-of-bounds index
        let bad_oob = ScmbMesh {
            positions: vec![0.0; 9],
            normals: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            indices: vec![0, 1, 3],
            triangle_face_ids: vec![0],
            triangle_dfm_flags: None,
        };
        assert_eq!(
            bad_oob.validate(),
            Err(ScmbError::IndexOutOfBounds {
                index_pos: 2,
                index_value: 3,
                vertex_count: 3
            })
        );

        // Non-finite float
        let mut bad_nan = sample_quad_mesh(false);
        bad_nan.positions[1] = f32::NAN;
        assert_eq!(
            bad_nan.validate(),
            Err(ScmbError::NonFiniteFloat {
                section: "positions",
                offset: 1
            })
        );
    }

    #[test]
    fn scmb_write_file_is_atomic_and_leaves_no_temp_files() {
        let tmp = TempDir::new().unwrap();
        let mesh = sample_quad_mesh(true);
        let mesh_path = tmp.path().join("meshes/part_a.bin");

        mesh.write_file(&mesh_path).unwrap();
        let loaded = ScmbMesh::load_file(&mesh_path).unwrap();
        assert_eq!(loaded, mesh);

        // Overwrite atomically with modified mesh
        let mesh2 = sample_quad_mesh(false);
        mesh2.write_file(&mesh_path).unwrap();
        let reloaded = ScmbMesh::load_file(&mesh_path).unwrap();
        assert_eq!(reloaded, mesh2);

        let entries: Vec<String> = fs::read_dir(mesh_path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["part_a.bin".to_string()]);
    }
}
