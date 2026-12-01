//! `cad.toml` typed parser, defaults, material profile merger, and validator (F30).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs;
use std::path::{Component, Path, PathBuf};
use thiserror::Error;

fn default_project_version() -> String {
    "0.1.0".to_string()
}

fn default_project_entry() -> String {
    "main.py".to_string()
}

fn default_printer_name() -> String {
    "default".to_string()
}

fn default_printer_bed() -> [f64; 3] {
    [256.0, 256.0, 256.0]
}

fn default_nozzle() -> f64 {
    0.4
}

fn default_min_wall() -> f64 {
    0.8
}

fn default_layer_height() -> f64 {
    0.2
}

fn default_material_name() -> String {
    "PLA".to_string()
}

fn default_config_name() -> String {
    "default".to_string()
}

fn default_export_format() -> String {
    "3mf".to_string()
}

fn default_plate_gap() -> f64 {
    5.0
}

fn default_part_spacing() -> f64 {
    4.0
}

fn default_cpu_timeout_secs() -> u64 {
    30
}

fn default_max_memory_mb() -> u64 {
    2048
}

/// Returns the built-in FDM material profiles (`PLA`, `PETG`, `ABS`, `TPU`).
pub fn builtin_material_profiles() -> BTreeMap<String, MaterialProfile> {
    let mut map = BTreeMap::new();
    map.insert(
        "PLA".to_string(),
        MaterialProfile {
            tight: 0.10,
            slip: 0.20,
            loose: 0.35,
            min_wall: 0.8,
        },
    );
    map.insert(
        "PETG".to_string(),
        MaterialProfile {
            tight: 0.15,
            slip: 0.25,
            loose: 0.40,
            min_wall: 0.8,
        },
    );
    map.insert(
        "ABS".to_string(),
        MaterialProfile {
            tight: 0.15,
            slip: 0.25,
            loose: 0.40,
            min_wall: 0.8,
        },
    );
    map.insert(
        "TPU".to_string(),
        MaterialProfile {
            tight: 0.10,
            slip: 0.25,
            loose: 0.45,
            min_wall: 1.2,
        },
    );
    map
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CadConfig {
    pub project: ProjectConfig,
    #[serde(default)]
    pub printer: PrinterConfig,
    #[serde(default)]
    pub material: MaterialSettings,
    #[serde(default)]
    pub tolerances: ToleranceOverrides,
    #[serde(default)]
    pub configs: ConfigsSection,
    #[serde(default)]
    pub export: ExportConfig,
    #[serde(default)]
    pub sandbox: SandboxConfig,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectConfig {
    pub name: String,
    #[serde(default = "default_project_version")]
    pub version: String,
    #[serde(default = "default_project_entry")]
    pub entry: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrinterConfig {
    #[serde(default = "default_printer_name")]
    pub name: String,
    #[serde(default = "default_printer_bed")]
    pub bed: [f64; 3],
    #[serde(default = "default_nozzle")]
    pub nozzle: f64,
    #[serde(default = "default_min_wall")]
    pub min_wall: f64,
    #[serde(default = "default_layer_height")]
    pub layer_height: f64,
}

impl Default for PrinterConfig {
    fn default() -> Self {
        Self {
            name: default_printer_name(),
            bed: default_printer_bed(),
            nozzle: default_nozzle(),
            min_wall: default_min_wall(),
            layer_height: default_layer_height(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialSettings {
    #[serde(default = "default_material_name")]
    pub default: String,
    #[serde(default = "builtin_material_profiles")]
    pub profiles: BTreeMap<String, MaterialProfile>,
}

impl Default for MaterialSettings {
    fn default() -> Self {
        Self {
            default: default_material_name(),
            profiles: builtin_material_profiles(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialProfile {
    pub tight: f64,
    pub slip: f64,
    pub loose: f64,
    #[serde(default = "default_min_wall")]
    pub min_wall: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToleranceOverrides {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tight: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slip: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loose: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigsSection {
    #[serde(default = "default_config_name")]
    pub default: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub available: Vec<String>,
}

impl Default for ConfigsSection {
    fn default() -> Self {
        Self {
            default: default_config_name(),
            available: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportConfig {
    #[serde(default = "default_export_format")]
    pub default_format: String,
    #[serde(default = "default_plate_gap")]
    pub plate_gap: f64,
    #[serde(default = "default_part_spacing")]
    pub part_spacing: f64,
}

impl Default for ExportConfig {
    fn default() -> Self {
        Self {
            default_format: default_export_format(),
            plate_gap: default_plate_gap(),
            part_spacing: default_part_spacing(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SandboxConfig {
    #[serde(default = "default_cpu_timeout_secs")]
    pub cpu_timeout_secs: u64,
    #[serde(default = "default_max_memory_mb")]
    pub max_memory_mb: u64,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            cpu_timeout_secs: default_cpu_timeout_secs(),
            max_memory_mb: default_max_memory_mb(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedTolerances {
    pub material: String,
    pub tight: f64,
    pub slip: f64,
    pub loose: f64,
    pub min_wall: f64,
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{message}")]
    Parse {
        path: Option<PathBuf>,
        line: Option<usize>,
        column: Option<usize>,
        key: Option<String>,
        message: String,
    },
    #[error("{message}")]
    Validation {
        path: Option<PathBuf>,
        line: Option<usize>,
        key: String,
        message: String,
    },
}

impl ConfigError {
    pub fn line(&self) -> Option<usize> {
        match self {
            Self::Io { .. } => None,
            Self::Parse { line, .. } => *line,
            Self::Validation { line, .. } => *line,
        }
    }

    pub fn key(&self) -> Option<&str> {
        match self {
            Self::Io { .. } => None,
            Self::Parse { key, .. } => key.as_deref(),
            Self::Validation { key, .. } => Some(key.as_str()),
        }
    }

    pub fn path(&self) -> Option<&Path> {
        match self {
            Self::Io { path, .. } => Some(path.as_path()),
            Self::Parse { path, .. } | Self::Validation { path, .. } => path.as_deref(),
        }
    }
}

impl CadConfig {
    /// Parses and validates a `cad.toml` string.
    pub fn parse(src: &str) -> Result<Self, ConfigError> {
        Self::parse_with_path(src, None)
    }

    /// Alias for `CadConfig::parse`.
    pub fn from_toml_str(src: &str) -> Result<Self, ConfigError> {
        Self::parse(src)
    }

    /// Parses and validates a `cad.toml` string with optional file path metadata.
    pub fn parse_with_path(src: &str, path: Option<&Path>) -> Result<Self, ConfigError> {
        let mut cfg: Self = toml::from_str(src).map_err(|err| {
            let (line, column, key) = extract_parse_error_location(src, &err);
            let loc_prefix = match (line, column) {
                (Some(l), Some(c)) => format!("line {l}, column {c}: "),
                (Some(l), None) => format!("line {l}: "),
                _ => String::new(),
            };
            let key_prefix = key
                .as_deref()
                .map(|k| format!("[{k}] "))
                .unwrap_or_default();
            ConfigError::Parse {
                path: path.map(Path::to_path_buf),
                line,
                column,
                key,
                message: format!("{loc_prefix}{key_prefix}{}", err.message()),
            }
        })?;

        // Merge any built-in material profiles omitted by partial `[material.profiles.*]` overrides.
        for (name, profile) in builtin_material_profiles() {
            cfg.material.profiles.entry(name).or_insert(profile);
        }

        // Normalize export default_format to lowercase.
        cfg.export.default_format = cfg.export.default_format.trim().to_ascii_lowercase();

        cfg.validate_with_source(Some(src), path)?;
        Ok(cfg)
    }

    /// Loads and validates a `cad.toml` file from an explicit path.
    pub fn from_file(path: &Path) -> Result<Self, ConfigError> {
        let raw = fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse_with_path(&raw, Some(path))
    }

    /// Loads and validates `<project_dir>/cad.toml`.
    pub fn from_project_dir(project_dir: &Path) -> Result<Self, ConfigError> {
        let path = project_dir.join("cad.toml");
        Self::from_file(&path)
    }

    /// Constructs a default `CadConfig` for the given project name.
    pub fn default_for_project(project_name: &str) -> Self {
        Self {
            project: ProjectConfig {
                name: project_name.to_string(),
                version: default_project_version(),
                entry: default_project_entry(),
                description: None,
            },
            printer: PrinterConfig::default(),
            material: MaterialSettings::default(),
            tolerances: ToleranceOverrides::default(),
            configs: ConfigsSection::default(),
            export: ExportConfig::default(),
            sandbox: SandboxConfig::default(),
        }
    }

    /// Validates all semantic constraints on this configuration.
    pub fn validate(&self) -> Result<(), ConfigError> {
        self.validate_with_source(None, None)
    }

    /// Validates all semantic constraints, attaching source line numbers when `src` is provided.
    pub fn validate_with_source(
        &self,
        src: Option<&str>,
        path: Option<&Path>,
    ) -> Result<(), ConfigError> {
        let make_err = |key: &str, msg: String| -> ConfigError {
            let line = src.and_then(|s| find_toml_key_line(s, key));
            let line_prefix = line.map(|l| format!("line {l}: ")).unwrap_or_default();
            ConfigError::Validation {
                path: path.map(Path::to_path_buf),
                line,
                key: key.to_string(),
                message: format!("{line_prefix}invalid '{key}': {msg}"),
            }
        };

        // 1. project.name
        let trimmed_name = self.project.name.trim();
        if trimmed_name.is_empty()
            || trimmed_name == "."
            || trimmed_name == ".."
            || self.project.name.contains('/')
            || self.project.name.contains('\\')
            || self.project.name.contains('\0')
            || self.project.name.contains("..")
        {
            return Err(make_err(
                "project.name",
                "must be non-empty, must not be '.', and must not contain '/', '\\', '\\0', or '..'"
                    .to_string(),
            ));
        }

        // 2. project.version
        if self.project.version.trim().is_empty() {
            return Err(make_err(
                "project.version",
                "must be non-empty".to_string(),
            ));
        }

        // 3. project.entry
        let entry = self.project.entry.as_str();
        let entry_trimmed = entry.trim();
        let entry_bytes = entry_trimmed.as_bytes();
        let has_win_drive =
            entry_bytes.len() >= 2 && entry_bytes[0].is_ascii_alphabetic() && entry_bytes[1] == b':';
        let has_invalid_segment = entry_trimmed
            .split(['/', '\\'])
            .any(|seg| seg.is_empty() || seg == "." || seg == "..");
        let entry_path = Path::new(entry_trimmed);
        let entry_has_invalid_component = entry_path.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::CurDir | Component::RootDir | Component::Prefix(_)
            )
        });
        let bare_dot_py = entry_path.file_name() == Some(OsStr::new(".py"))
            || entry_trimmed.rsplit(['/', '\\']).next() == Some(".py");
        if entry_trimmed.is_empty()
            || entry != entry_trimmed
            || entry_trimmed.contains('\0')
            || entry_trimmed.contains('\\')
            || entry_trimmed.starts_with('/')
            || entry_trimmed.starts_with('\\')
            || has_win_drive
            || has_invalid_segment
            || !entry_trimmed.ends_with(".py")
            || bare_dot_py
            || entry_path.is_absolute()
            || entry_has_invalid_component
        {
            return Err(make_err(
                "project.entry",
                "must be a trimmed relative '.py' file path with a non-empty stem, forward slashes only, and no '.', '..', or drive prefixes"
                    .to_string(),
            ));
        }

        // 4. printer.bed
        if self.printer.bed.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(make_err(
                "printer.bed",
                "all [X, Y, Z] dimensions must be finite and > 0.0".to_string(),
            ));
        }

        // 5. printer.nozzle
        if !self.printer.nozzle.is_finite()
            || self.printer.nozzle <= 0.0
            || self.printer.nozzle > 10.0
        {
            return Err(make_err(
                "printer.nozzle",
                "must be finite, > 0.0, and <= 10.0".to_string(),
            ));
        }

        // 6. printer.min_wall
        if !self.printer.min_wall.is_finite() || self.printer.min_wall <= 0.0 {
            return Err(make_err(
                "printer.min_wall",
                "must be finite and > 0.0".to_string(),
            ));
        }

        // 7. printer.layer_height
        if !self.printer.layer_height.is_finite()
            || self.printer.layer_height <= 0.0
            || self.printer.layer_height > self.printer.nozzle
        {
            return Err(make_err(
                "printer.layer_height",
                format!(
                    "must be finite, > 0.0, and <= printer.nozzle ({})",
                    self.printer.nozzle
                ),
            ));
        }

        // 8. material.default
        if self.material.default.trim().is_empty()
            || !self.material.profiles.contains_key(&self.material.default)
        {
            let available: Vec<&str> = self.material.profiles.keys().map(String::as_str).collect();
            return Err(make_err(
                "material.default",
                format!(
                    "unknown material '{}' (available: {})",
                    self.material.default,
                    available.join(", ")
                ),
            ));
        }

        // 9. material.profiles.*
        for (name, prof) in &self.material.profiles {
            for (field, val) in [
                ("tight", prof.tight),
                ("slip", prof.slip),
                ("loose", prof.loose),
            ] {
                if !val.is_finite() || val < 0.0 {
                    return Err(make_err(
                        &format!("material.profiles.{name}.{field}"),
                        "must be finite and >= 0.0".to_string(),
                    ));
                }
            }
            if !prof.min_wall.is_finite() || prof.min_wall <= 0.0 {
                return Err(make_err(
                    &format!("material.profiles.{name}.min_wall"),
                    "must be finite and > 0.0".to_string(),
                ));
            }
            if prof.tight > prof.slip || prof.slip > prof.loose {
                return Err(make_err(
                    &format!("material.profiles.{name}"),
                    format!(
                        "must satisfy tight ({}) <= slip ({}) <= loose ({})",
                        prof.tight, prof.slip, prof.loose
                    ),
                ));
            }
        }

        // 10. tolerances overrides
        for (field, val_opt) in [
            ("tight", self.tolerances.tight),
            ("slip", self.tolerances.slip),
            ("loose", self.tolerances.loose),
        ] {
            if let Some(val) = val_opt {
                if !val.is_finite() || val < 0.0 {
                    return Err(make_err(
                        &format!("tolerances.{field}"),
                        "must be finite and >= 0.0".to_string(),
                    ));
                }
            }
        }

        let base_prof = &self.material.profiles[&self.material.default];
        let eff_tight = self.tolerances.tight.unwrap_or(base_prof.tight);
        let eff_slip = self.tolerances.slip.unwrap_or(base_prof.slip);
        let eff_loose = self.tolerances.loose.unwrap_or(base_prof.loose);
        if eff_tight > eff_slip || eff_slip > eff_loose {
            return Err(make_err(
                "tolerances",
                format!(
                    "resolved tolerances must satisfy tight ({eff_tight}) <= slip ({eff_slip}) <= loose ({eff_loose})"
                ),
            ));
        }

        // 11. configs.default
        if self.configs.default.trim().is_empty() {
            return Err(make_err(
                "configs.default",
                "must be non-empty".to_string(),
            ));
        }

        // 12. export.default_format
        let fmt = self.export.default_format.trim().to_ascii_lowercase();
        if !matches!(fmt.as_str(), "3mf" | "step" | "stl") {
            return Err(make_err(
                "export.default_format",
                format!(
                    "unsupported format '{}' (expected one of: 3mf, step, stl)",
                    self.export.default_format
                ),
            ));
        }

        // 13. export.plate_gap & export.part_spacing
        if !self.export.plate_gap.is_finite() || self.export.plate_gap < 0.0 {
            return Err(make_err(
                "export.plate_gap",
                "must be finite and >= 0.0".to_string(),
            ));
        }
        if !self.export.part_spacing.is_finite() || self.export.part_spacing < 0.0 {
            return Err(make_err(
                "export.part_spacing",
                "must be finite and >= 0.0".to_string(),
            ));
        }

        // 14. sandbox.cpu_timeout_secs
        if self.sandbox.cpu_timeout_secs < 1 {
            return Err(make_err(
                "sandbox.cpu_timeout_secs",
                "must be >= 1".to_string(),
            ));
        }

        // 15. sandbox.max_memory_mb
        if self.sandbox.max_memory_mb < 1 {
            return Err(make_err(
                "sandbox.max_memory_mb",
                "must be >= 1".to_string(),
            ));
        }

        Ok(())
    }

    /// Resolves effective tight/slip/loose/min_wall tolerances for the active or overridden material.
    pub fn resolved_tolerances(
        &self,
        material_override: Option<&str>,
    ) -> Result<ResolvedTolerances, ConfigError> {
        let mat_name = material_override.unwrap_or(&self.material.default);
        let prof = self.material.profiles.get(mat_name).ok_or_else(|| {
            let available: Vec<&str> = self.material.profiles.keys().map(String::as_str).collect();
            ConfigError::Validation {
                path: None,
                line: None,
                key: "material.default".to_string(),
                message: format!(
                    "unknown material '{}' (available: {})",
                    mat_name,
                    available.join(", ")
                ),
            }
        })?;
        Ok(ResolvedTolerances {
            material: mat_name.to_string(),
            tight: self.tolerances.tight.unwrap_or(prof.tight),
            slip: self.tolerances.slip.unwrap_or(prof.slip),
            loose: self.tolerances.loose.unwrap_or(prof.loose),
            min_wall: prof.min_wall,
        })
    }

    /// Serializes this configuration into a clean, round-trippable `cad.toml` document.
    pub fn to_toml_string(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "[project]");
        let _ = writeln!(out, "name = {}", toml_str(&self.project.name));
        let _ = writeln!(out, "version = {}", toml_str(&self.project.version));
        let _ = writeln!(out, "entry = {}", toml_str(&self.project.entry));
        if let Some(desc) = &self.project.description {
            let _ = writeln!(out, "description = {}", toml_str(desc));
        }

        let _ = writeln!(out);
        let _ = writeln!(out, "[printer]");
        let _ = writeln!(out, "name = {}", toml_str(&self.printer.name));
        let _ = writeln!(
            out,
            "bed = [{}, {}, {}]",
            fmt_num(self.printer.bed[0]),
            fmt_num(self.printer.bed[1]),
            fmt_num(self.printer.bed[2])
        );
        let _ = writeln!(out, "nozzle = {}", fmt_num(self.printer.nozzle));
        let _ = writeln!(out, "min_wall = {}", fmt_num(self.printer.min_wall));
        let _ = writeln!(out, "layer_height = {}", fmt_num(self.printer.layer_height));

        let _ = writeln!(out);
        let _ = writeln!(out, "[material]");
        let _ = writeln!(out, "default = {}", toml_str(&self.material.default));

        for (name, prof) in &self.material.profiles {
            let _ = writeln!(out);
            let _ = writeln!(out, "[material.profiles.{}]", toml_key_segment(name));
            let _ = writeln!(out, "tight = {}", fmt_num(prof.tight));
            let _ = writeln!(out, "slip = {}", fmt_num(prof.slip));
            let _ = writeln!(out, "loose = {}", fmt_num(prof.loose));
            let _ = writeln!(out, "min_wall = {}", fmt_num(prof.min_wall));
        }

        let _ = writeln!(out);
        let _ = writeln!(out, "[tolerances]");
        if self.tolerances.tight.is_none()
            && self.tolerances.slip.is_none()
            && self.tolerances.loose.is_none()
        {
            let _ = writeln!(
                out,
                "# Optional explicit overrides; falls back to active material profile"
            );
            let _ = writeln!(out, "# tight = 0.10");
            let _ = writeln!(out, "# slip = 0.20");
            let _ = writeln!(out, "# loose = 0.35");
        } else {
            if let Some(v) = self.tolerances.tight {
                let _ = writeln!(out, "tight = {}", fmt_num(v));
            }
            if let Some(v) = self.tolerances.slip {
                let _ = writeln!(out, "slip = {}", fmt_num(v));
            }
            if let Some(v) = self.tolerances.loose {
                let _ = writeln!(out, "loose = {}", fmt_num(v));
            }
        }

        let _ = writeln!(out);
        let _ = writeln!(out, "[configs]");
        let _ = writeln!(out, "default = {}", toml_str(&self.configs.default));
        if !self.configs.available.is_empty() {
            let items: Vec<String> = self.configs.available.iter().map(|s| toml_str(s)).collect();
            let _ = writeln!(out, "available = [{}]", items.join(", "));
        }

        let _ = writeln!(out);
        let _ = writeln!(out, "[export]");
        let _ = writeln!(
            out,
            "default_format = {}",
            toml_str(&self.export.default_format)
        );
        let _ = writeln!(out, "plate_gap = {}", fmt_num(self.export.plate_gap));
        let _ = writeln!(out, "part_spacing = {}", fmt_num(self.export.part_spacing));

        let _ = writeln!(out);
        let _ = writeln!(out, "[sandbox]");
        let _ = writeln!(out, "cpu_timeout_secs = {}", self.sandbox.cpu_timeout_secs);
        let _ = writeln!(out, "max_memory_mb = {}", self.sandbox.max_memory_mb);

        out
    }
}

fn toml_str(s: &str) -> String {
    toml::Value::String(s.to_string()).to_string()
}

fn toml_key_segment(s: &str) -> String {
    if !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        s.to_string()
    } else {
        toml_str(s)
    }
}

fn fmt_num(v: f64) -> String {
    if v.fract() == 0.0 && v.is_finite() {
        format!("{v:.1}")
    } else {
        let s = format!("{v}");
        if s.contains('.') || s.contains('e') || s.contains('E') {
            s
        } else {
            format!("{s}.0")
        }
    }
}

fn byte_offset_to_line_col(src: &str, byte_offset: usize) -> (usize, usize) {
    let clamped = byte_offset.min(src.len());
    // Ensure we slice on a UTF-8 char boundary.
    let mut boundary = clamped;
    while boundary > 0 && !src.is_char_boundary(boundary) {
        boundary -= 1;
    }
    let prefix = &src[..boundary];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let last_nl = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let column = prefix[last_nl..].chars().count() + 1;
    (line, column)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TomlStringState {
    Normal,
    MultilineBasic,
    MultilineLiteral,
}

fn scan_toml_line<'a>(line: &'a str, state: &mut TomlStringState) -> Option<&'a str> {
    let bytes = line.as_bytes();
    let mut i = 0usize;

    if *state != TomlStringState::Normal {
        while i < bytes.len() {
            match *state {
                TomlStringState::MultilineBasic => {
                    if bytes[i] == b'\\' {
                        i += 1;
                        if i < bytes.len() {
                            let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
                            i += ch_len;
                        }
                        continue;
                    }
                    if bytes[i..].starts_with(b"\"\"\"") {
                        let mut extra = 0usize;
                        while extra < 2 && bytes[i + 1 + extra..].starts_with(b"\"\"\"") {
                            extra += 1;
                        }
                        i += 3 + extra;
                        *state = TomlStringState::Normal;
                        let _ = i;
                        return None;
                    }
                    let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
                    i += ch_len;
                }
                TomlStringState::MultilineLiteral => {
                    if bytes[i..].starts_with(b"'''") {
                        let mut extra = 0usize;
                        while extra < 2 && bytes[i + 1 + extra..].starts_with(b"'''") {
                            extra += 1;
                        }
                        i += 3 + extra;
                        *state = TomlStringState::Normal;
                        let _ = i;
                        return None;
                    }
                    let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
                    i += ch_len;
                }
                TomlStringState::Normal => unreachable!(),
            }
        }
        return None;
    }

    let mut in_single_basic = false;
    let mut in_single_literal = false;
    while i < bytes.len() {
        if in_single_basic {
            if bytes[i] == b'\\' {
                i += 1;
                if i < bytes.len() {
                    let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
                    i += ch_len;
                }
                continue;
            }
            if bytes[i] == b'"' {
                in_single_basic = false;
            }
            let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
            i += ch_len;
            continue;
        }
        if in_single_literal {
            if bytes[i] == b'\'' {
                in_single_literal = false;
            }
            let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
            i += ch_len;
            continue;
        }

        match *state {
            TomlStringState::MultilineBasic => {
                if bytes[i] == b'\\' {
                    i += 1;
                    if i < bytes.len() {
                        let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
                        i += ch_len;
                    }
                    continue;
                }
                if bytes[i..].starts_with(b"\"\"\"") {
                    let mut extra = 0usize;
                    while extra < 2 && bytes[i + 1 + extra..].starts_with(b"\"\"\"") {
                        extra += 1;
                    }
                    i += 3 + extra;
                    *state = TomlStringState::Normal;
                    continue;
                }
                let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
                i += ch_len;
            }
            TomlStringState::MultilineLiteral => {
                if bytes[i..].starts_with(b"'''") {
                    let mut extra = 0usize;
                    while extra < 2 && bytes[i + 1 + extra..].starts_with(b"'''") {
                        extra += 1;
                    }
                    i += 3 + extra;
                    *state = TomlStringState::Normal;
                    continue;
                }
                let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
                i += ch_len;
            }
            TomlStringState::Normal => {
                if bytes[i..].starts_with(b"\"\"\"") {
                    i += 3;
                    *state = TomlStringState::MultilineBasic;
                } else if bytes[i..].starts_with(b"'''") {
                    i += 3;
                    *state = TomlStringState::MultilineLiteral;
                } else if bytes[i] == b'"' {
                    i += 1;
                    in_single_basic = true;
                } else if bytes[i] == b'\'' {
                    i += 1;
                    in_single_literal = true;
                } else if bytes[i] == b'#' {
                    return Some(&line[..i]);
                } else {
                    let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
                    i += ch_len;
                }
            }
        }
    }
    Some(line)
}

fn parse_table_header(trimmed_no_comment: &str) -> Option<String> {
    if trimmed_no_comment.starts_with("[[") && trimmed_no_comment.ends_with("]]") {
        let inner = trimmed_no_comment[2..trimmed_no_comment.len() - 2].trim();
        return Some(normalize_table_path(inner));
    }
    if trimmed_no_comment.starts_with('[') && trimmed_no_comment.ends_with(']') {
        let inner = trimmed_no_comment[1..trimmed_no_comment.len() - 1].trim();
        return Some(normalize_table_path(inner));
    }
    None
}

fn normalize_table_path(raw: &str) -> String {
    raw.split('.')
        .map(|seg| seg.trim().trim_matches('"').trim_matches('\''))
        .collect::<Vec<_>>()
        .join(".")
}

fn parse_assignment_key_and_rhs(trimmed_no_comment: &str) -> Option<(String, &str)> {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    let mut eq_pos = None;
    for (idx, ch) in trimmed_no_comment.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        match ch {
            '"' => in_double = true,
            '\'' => in_single = true,
            '=' => {
                eq_pos = Some(idx);
                break;
            }
            _ => {}
        }
    }
    let eq = eq_pos?;
    let lhs = trimmed_no_comment[..eq].trim();
    if lhs.is_empty() {
        return None;
    }
    let rhs = trimmed_no_comment[eq + 1..].trim();
    Some((normalize_table_path(lhs), rhs))
}

fn infer_key_at_line(src: &str, target_line: usize) -> Option<String> {
    let mut state = TomlStringState::Normal;
    let mut current_table: Option<String> = None;
    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let Some(clean_raw) = scan_toml_line(raw_line, &mut state) else {
            if line_no == target_line {
                return current_table;
            }
            continue;
        };
        let clean = clean_raw.trim();
        if let Some(table) = parse_table_header(clean) {
            current_table = Some(table);
            if line_no == target_line {
                return current_table;
            }
            continue;
        }
        if line_no == target_line {
            if let Some((lhs, _)) = parse_assignment_key_and_rhs(clean) {
                return Some(match &current_table {
                    Some(tbl) if !tbl.is_empty() => format!("{tbl}.{lhs}"),
                    _ => lhs,
                });
            }
            return current_table;
        }
    }
    current_table
}

fn infer_table_at_line(src: &str, target_line: usize) -> Option<String> {
    let mut state = TomlStringState::Normal;
    let mut current_table: Option<String> = None;
    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let Some(clean_raw) = scan_toml_line(raw_line, &mut state) else {
            if line_no == target_line {
                return current_table;
            }
            continue;
        };
        let clean = clean_raw.trim();
        if let Some(table) = parse_table_header(clean) {
            current_table = Some(table);
            if line_no == target_line {
                return current_table;
            }
            continue;
        }
        if line_no == target_line {
            if let Some((lhs, rhs)) = parse_assignment_key_and_rhs(clean) {
                if rhs.starts_with('{') {
                    return Some(match &current_table {
                        Some(tbl) if !tbl.is_empty() => format!("{tbl}.{lhs}"),
                        _ => lhs,
                    });
                }
                if let Some((prefix, _)) = lhs.rsplit_once('.') {
                    return Some(match &current_table {
                        Some(tbl) if !tbl.is_empty() => format!("{tbl}.{prefix}"),
                        _ => prefix.to_string(),
                    });
                }
            }
            return current_table;
        }
    }
    current_table
}

fn find_toml_key_line(src: &str, dotted_key: &str) -> Option<usize> {
    let mut state = TomlStringState::Normal;
    let mut current_table = String::new();
    let mut best_table_line: Option<usize> = None;

    // Split dotted_key into candidate (table_prefix, leaf_key), also support exact table matches.
    let (want_table, want_leaf) = match dotted_key.rsplit_once('.') {
        Some((t, l)) => (t, l),
        None => ("", dotted_key),
    };
    let dotted_prefix = format!("{dotted_key}.");

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let Some(clean_raw) = scan_toml_line(raw_line, &mut state) else {
            continue;
        };
        let clean = clean_raw.trim();
        if clean.is_empty() {
            continue;
        }
        if let Some(tbl) = parse_table_header(clean) {
            current_table = tbl;
            if current_table == dotted_key || current_table == want_table {
                best_table_line.get_or_insert(line_no);
                if current_table == dotted_key {
                    return Some(line_no);
                }
            }
            continue;
        }
        if let Some((lhs, _)) = parse_assignment_key_and_rhs(clean) {
            let full = if current_table.is_empty() {
                lhs.clone()
            } else {
                format!("{current_table}.{lhs}")
            };
            if full == dotted_key {
                return Some(line_no);
            }
            if current_table == want_table && lhs == want_leaf {
                return Some(line_no);
            }
            if full.starts_with(&dotted_prefix) || (!want_table.is_empty() && full == want_table) {
                best_table_line.get_or_insert(line_no);
            }
        }
    }

    best_table_line.or(Some(1))
}

fn extract_parse_error_location(
    src: &str,
    err: &toml::de::Error,
) -> (Option<usize>, Option<usize>, Option<String>) {
    let display = err.to_string();
    let missing_field = extract_backticked_after(&display, "missing field `");
    let in_table = extract_backticked_after(&display, "in `");
    let span_loc = err
        .span()
        .map(|span| byte_offset_to_line_col(src, span.start));

    let missing_key = match (in_table.as_deref(), missing_field.as_deref()) {
        (Some(tbl), Some(fld)) => Some(format!("{tbl}.{fld}")),
        (None, Some(fld)) => {
            if fld == "project" {
                Some(fld.to_string())
            } else if let Some((line, _)) = span_loc {
                match infer_table_at_line(src, line) {
                    Some(tbl) if !tbl.is_empty() => Some(format!("{tbl}.{fld}")),
                    _ => Some(fld.to_string()),
                }
            } else {
                Some(fld.to_string())
            }
        }
        _ => None,
    };

    if let Some((line, col)) = span_loc {
        let key = missing_key.or_else(|| infer_key_at_line(src, line));
        return (Some(line), Some(col), key);
    }

    let key = missing_key.or(in_table);
    let line = key
        .as_deref()
        .and_then(|k| find_toml_key_line(src, k))
        .or(Some(1));
    (line, None, key)
}

fn extract_backticked_after(haystack: &str, prefix: &str) -> Option<String> {
    let start = haystack.find(prefix)? + prefix.len();
    let rest = &haystack[start..];
    let end = rest.find('`')?;
    Some(rest[..end].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn minimal_config_populates_defaults_and_builtin_materials() {
        let cfg = CadConfig::parse("[project]\nname = \"demo\"\n").expect("valid minimal config");
        assert_eq!(cfg.project.name, "demo");
        assert_eq!(cfg.project.version, "0.1.0");
        assert_eq!(cfg.project.entry, "main.py");
        assert_eq!(cfg.printer.bed, [256.0, 256.0, 256.0]);
        assert_eq!(cfg.printer.nozzle, 0.4);
        assert_eq!(cfg.printer.min_wall, 0.8);
        assert_eq!(cfg.printer.layer_height, 0.2);
        assert_eq!(cfg.material.default, "PLA");
        assert!(cfg.material.profiles.contains_key("PLA"));
        assert!(cfg.material.profiles.contains_key("PETG"));
        assert!(cfg.material.profiles.contains_key("ABS"));
        assert!(cfg.material.profiles.contains_key("TPU"));
        assert_eq!(cfg.export.default_format, "3mf");
        assert_eq!(cfg.sandbox.cpu_timeout_secs, 30);
        assert_eq!(cfg.sandbox.max_memory_mb, 2048);
    }

    #[test]
    fn overriding_one_material_profile_preserves_other_builtins() {
        let toml_src = r#"
[project]
name = "custom_pla"

[material.profiles.PLA]
tight = 0.08
slip = 0.18
loose = 0.30
min_wall = 0.8
"#;
        let cfg = CadConfig::parse(toml_src).expect("should parse and merge");
        assert_eq!(cfg.material.profiles["PLA"].tight, 0.08);
        assert!(cfg.material.profiles.contains_key("PETG"));
        assert!(cfg.material.profiles.contains_key("ABS"));
        assert!(cfg.material.profiles.contains_key("TPU"));
    }

    #[test]
    fn tolerance_overrides_apply_on_top_of_active_material() {
        let toml_src = r#"
[project]
name = "tol_test"

[material]
default = "PETG"

[tolerances]
slip = 0.28
"#;
        let cfg = CadConfig::parse(toml_src).expect("valid overrides");
        let resolved = cfg.resolved_tolerances(None).expect("resolves PETG");
        assert_eq!(resolved.material, "PETG");
        assert_eq!(resolved.tight, 0.15);
        assert_eq!(resolved.slip, 0.28);
        assert_eq!(resolved.loose, 0.40);
        assert_eq!(resolved.min_wall, 0.8);
    }

    #[test]
    fn round_trip_default_for_project_and_quoted_names() {
        for name in ["demo", "my \"quoted\" proj"] {
            let orig = CadConfig::default_for_project(name);
            let toml_text = orig.to_toml_string();
            let parsed = CadConfig::parse(&toml_text).expect("round-trip must parse");
            assert_eq!(parsed, orig);
        }
    }

    #[test]
    fn missing_project_or_empty_name_reports_key_and_line() {
        let err_missing_proj = CadConfig::parse("[printer]\nnozzle = 0.4\n").unwrap_err();
        assert!(matches!(err_missing_proj, ConfigError::Parse { .. }));
        assert!(err_missing_proj.key().unwrap_or("").contains("project"));
        assert!(err_missing_proj.line().is_some());

        let err_empty_name = CadConfig::parse("[project]\nname = \"  \"\n").unwrap_err();
        assert!(matches!(err_empty_name, ConfigError::Validation { .. }));
        assert_eq!(err_empty_name.key(), Some("project.name"));
        assert_eq!(err_empty_name.line(), Some(2));
    }

    #[test]
    fn validation_errors_report_exact_dotted_key_and_line() {
        let cases = [
            (
                "[project]\nname = \"bad/name\"\n",
                "project.name",
                Some(2),
            ),
            (
                "[project]\nname = \"demo\"\nentry = \"../escape.py\"\n",
                "project.entry",
                Some(3),
            ),
            (
                "[project]\nname = \"demo\"\n\n[printer]\nbed = [0.0, 256.0, 256.0]\n",
                "printer.bed",
                Some(5),
            ),
            (
                "[project]\nname = \"demo\"\n\n[printer]\nnozzle = -0.4\n",
                "printer.nozzle",
                Some(5),
            ),
            (
                "[project]\nname = \"demo\"\n\n[printer]\nnozzle = 0.4\nlayer_height = 0.5\n",
                "printer.layer_height",
                Some(6),
            ),
            (
                "[project]\nname = \"demo\"\n\n[material]\ndefault = \"UNKNOWN\"\n",
                "material.default",
                Some(5),
            ),
            (
                "[project]\nname = \"demo\"\n\n[material.profiles.PLA]\ntight = 0.30\nslip = 0.20\nloose = 0.35\n",
                "material.profiles.PLA",
                Some(4),
            ),
            (
                "[project]\nname = \"demo\"\n\n[export]\ndefault_format = \"obj\"\n",
                "export.default_format",
                Some(5),
            ),
            (
                "[project]\nname = \"demo\"\n\n[sandbox]\ncpu_timeout_secs = 0\n",
                "sandbox.cpu_timeout_secs",
                Some(5),
            ),
        ];

        for (src, expected_key, expected_line) in cases {
            let err = CadConfig::parse(src).expect_err(&format!("expected failure for {expected_key}"));
            match &err {
                ConfigError::Validation { key, line, .. } => {
                    assert_eq!(key, expected_key, "for src:\n{src}");
                    assert_eq!(*line, expected_line, "for key {expected_key} in src:\n{src}");
                }
                other => panic!("expected Validation error for {expected_key}, got {other:?}"),
            }
        }
    }

    #[test]
    fn malformed_toml_reports_parse_line_column_and_key() {
        let src = "[project]\nname = \"demo\"\n\n[printer]\nnozzle = \"not_a_number\"\n";
        let err = CadConfig::parse(src).unwrap_err();
        match err {
            ConfigError::Parse {
                line,
                column,
                key,
                ..
            } => {
                assert_eq!(line, Some(5));
                assert!(column.is_some());
                assert_eq!(key.as_deref(), Some("printer.nozzle"));
            }
            other => panic!("expected Parse error, got {other:?}"),
        }
    }

    #[test]
    fn from_project_dir_loads_file_and_reports_io_error_if_missing() {
        let tmp = TempDir::new().unwrap();
        let err = CadConfig::from_project_dir(tmp.path()).unwrap_err();
        assert!(matches!(err, ConfigError::Io { .. }));

        let cfg = CadConfig::default_for_project("from_disk");
        fs::write(tmp.path().join("cad.toml"), cfg.to_toml_string()).unwrap();
        let loaded = CadConfig::from_project_dir(tmp.path()).unwrap();
        assert_eq!(loaded, cfg);
    }

    #[test]
    fn rejects_cross_platform_entry_traversal_prefixes_whitespace_and_bare_dot_py() {
        let bad_entries = [
            "parts\\..\\evil.py",
            "C:\\evil.py",
            "C:/evil.py",
            "C:evil.py",
            "\\\\evil.py",
            "\\\\server\\share\\main.py",
            "/etc/passwd.py",
            "parts\\main.py",
            "./main.py",
            "parts/./main.py",
            "parts//main.py",
            ".py",
            "parts/.py",
            "  main.py  ",
            "main.py ",
            " main.py",
            "main.PY",
            "",
        ];
        for bad in bad_entries {
            let src = format!("[project]\nname = \"demo\"\nentry = {:?}\n", bad);
            let err = CadConfig::parse(&src)
                .expect_err(&format!("expected entry {bad:?} to be rejected"));
            assert_eq!(err.key(), Some("project.entry"), "for entry {bad:?}: {err}");
            assert_eq!(err.line(), Some(3), "for entry {bad:?}: {err}");
        }

        // Valid relative paths with forward slashes must still pass.
        for good in ["main.py", "parts/box.py", "src/v2/model.py", ".hidden.py"] {
            let src = format!("[project]\nname = \"demo\"\nentry = {:?}\n", good);
            let cfg = CadConfig::parse(&src)
                .unwrap_or_else(|e| panic!("expected entry {good:?} to be valid, got: {e}"));
            assert_eq!(cfg.project.entry, good);
        }
    }

    #[test]
    fn rejects_single_dot_project_name() {
        for bad in [".", " . ", ".."] {
            let src = format!("[project]\nname = {:?}\n", bad);
            let err = CadConfig::parse(&src)
                .expect_err(&format!("expected name {bad:?} to be rejected"));
            assert!(matches!(err, ConfigError::Validation { .. }));
            assert_eq!(err.key(), Some("project.name"));
            assert_eq!(err.line(), Some(2));
        }
    }

    #[test]
    fn find_toml_key_line_ignores_multiline_strings_and_handles_dotted_tolerances() {
        let multiline_basic = concat!(
            "[project]\n",
            "name = \"demo\"\n",
            "description = \"\"\"\n",
            "[printer]\n",
            "nozzle = 0.4\n",
            "\"\"\"\n",
            "\n",
            "[printer]\n",
            "nozzle = -0.4\n",
        );
        let err = CadConfig::parse(multiline_basic).unwrap_err();
        assert_eq!(err.key(), Some("printer.nozzle"));
        assert_eq!(err.line(), Some(9));

        let multiline_literal = concat!(
            "[project]\n",
            "name = \"demo\"\n",
            "description = '''\n",
            "[printer]\n",
            "nozzle = 0.4\n",
            "'''\n",
            "\n",
            "[printer]\n",
            "nozzle = -0.4\n",
        );
        let err_lit = CadConfig::parse(multiline_literal).unwrap_err();
        assert_eq!(err_lit.key(), Some("printer.nozzle"));
        assert_eq!(err_lit.line(), Some(9));

        // Parse error after multiline string also resolves real table/key.
        let multiline_parse_err = concat!(
            "[project]\n",
            "name = \"demo\"\n",
            "description = \"\"\"\n",
            "[printer]\n",
            "\"\"\"\n",
            "\n",
            "[printer]\n",
            "nozzle = \"bad\"\n",
        );
        let err_parse = CadConfig::parse(multiline_parse_err).unwrap_err();
        assert_eq!(err_parse.key(), Some("printer.nozzle"));
        assert_eq!(err_parse.line(), Some(8));

        // Top-level dotted tolerances key resolves to its exact line, not line 1.
        let dotted_tol = concat!(
            "# comment\n",
            "# comment2\n",
            "tolerances.tight = 0.25\n",
            "\n",
            "[project]\n",
            "name = \"demo\"\n",
        );
        let err_tol = CadConfig::parse(dotted_tol).unwrap_err();
        assert_eq!(err_tol.key(), Some("tolerances"));
        assert_eq!(err_tol.line(), Some(3));
    }

    #[test]
    fn missing_field_parse_errors_preserve_parent_table_prefix() {
        let missing_name = "[project]\nversion = \"0.1.0\"\n\n[printer]\nnozzle = 0.4\n";
        let err1 = CadConfig::parse(missing_name).unwrap_err();
        assert!(matches!(err1, ConfigError::Parse { .. }));
        assert_eq!(err1.line(), Some(1));
        assert_eq!(err1.key(), Some("project.name"));

        let missing_slip = "[project]\nname = \"demo\"\n\n[material.profiles.PLA]\ntight = 0.08\n";
        let err2 = CadConfig::parse(missing_slip).unwrap_err();
        assert!(matches!(err2, ConfigError::Parse { .. }));
        assert_eq!(err2.line(), Some(4));
        assert_eq!(err2.key(), Some("material.profiles.PLA.slip"));

        // Missing root [project] still reports "project" even when [printer] is on line 1.
        let missing_root_project = "[printer]\nnozzle = 0.4\n";
        let err3 = CadConfig::parse(missing_root_project).unwrap_err();
        assert!(matches!(err3, ConfigError::Parse { .. }));
        assert_eq!(err3.key(), Some("project"));
    }
}
