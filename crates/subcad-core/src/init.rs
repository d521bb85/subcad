//! `subcad init` project scaffolder (F17) with atomic pre-flight conflict checks
//! and byte-identical cross-platform `AGENTS.md` / `CLAUDE.md` templates.

use crate::config::CadConfig;
use crate::scene::CommentsFile;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;

const REQUIRED_DIRS: &[&str] = &[
    "parts",
    "assets",
    "exports",
    ".cad",
    ".cad/build_cache",
    ".cad/build_cache/meshes",
    ".cad/snapshots",
    ".cad/comment_shots",
];

const MANAGED_FILES: &[&str] = &[
    "cad.toml",
    "main.py",
    "AGENTS.md",
    "CLAUDE.md",
    ".gitignore",
    ".cad/comments.json",
];

#[derive(Debug, Clone)]
pub struct InitOptions {
    pub target_dir: PathBuf,
    pub name: Option<String>,
    pub force: bool,
}

impl Default for InitOptions {
    fn default() -> Self {
        Self {
            target_dir: PathBuf::from("."),
            name: None,
            force: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InitReport {
    pub project_dir: String,
    pub project_name: String,
    pub created_files: Vec<String>,
    pub created_dirs: Vec<String>,
    pub overwritten: bool,
}

#[derive(Debug, Error)]
pub enum InitError {
    #[error(
        "invalid project name '{0}': must be non-empty, must not be '.', and must not contain '/', '\\', '\\0', or '..'"
    )]
    InvalidName(String),
    #[error("target path '{0}' exists and is not a directory")]
    InvalidTarget(String),
    #[error(
        "cannot initialize '{dir}': existing files would be overwritten ({}) — pass --force to overwrite",
        conflicts.join(", ")
    )]
    Conflict { dir: String, conflicts: Vec<String> },
    #[error(
        "cannot initialize '{dir}': expected directory at '{path}' but found a non-directory entry"
    )]
    PathTypeConflict { dir: String, path: String },
    #[error("I/O error during init at '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("serialization error: {0}")]
    Serialize(String),
}

/// Initializes a `subcad` project in `opts.target_dir` with pre-flight conflict checks.
pub fn init_project(opts: &InitOptions) -> Result<InitReport, InitError> {
    let abs_target = resolve_target_dir(&opts.target_dir)?;

    if let Ok(meta) = fs::symlink_metadata(&abs_target) {
        if !meta.is_dir() {
            return Err(InitError::InvalidTarget(abs_target.display().to_string()));
        }
    }

    let project_name = resolve_project_name(&abs_target, opts.name.as_deref())?;
    let dir_display = abs_target.display().to_string();

    // Step 1: Atomic pre-flight checks BEFORE touching anything on disk.
    for rel_dir in REQUIRED_DIRS {
        let dir_path = abs_target.join(rel_dir);
        if let Ok(meta) = fs::symlink_metadata(&dir_path) {
            if !meta.is_dir() {
                return Err(InitError::PathTypeConflict {
                    dir: dir_display,
                    path: rel_dir.to_string(),
                });
            }
        }
    }

    let mut conflicts = Vec::new();
    let mut existing_managed_count = 0usize;
    for rel_file in MANAGED_FILES {
        let file_path = abs_target.join(rel_file);
        if let Ok(meta) = fs::symlink_metadata(&file_path) {
            if meta.is_dir() {
                return Err(InitError::PathTypeConflict {
                    dir: dir_display,
                    path: rel_file.to_string(),
                });
            }
            existing_managed_count += 1;
            if !opts.force {
                conflicts.push((*rel_file).to_string());
            }
        }
    }

    if !conflicts.is_empty() {
        return Err(InitError::Conflict {
            dir: dir_display,
            conflicts,
        });
    }

    // Prepare all file contents in memory before creating any directories/files.
    let cad_toml_content = render_cad_toml(&project_name);
    let main_py_content = starter_main_py();
    let agents_content = agents_md_content();
    let gitignore_content = starter_gitignore();
    let mut comments_json_content = serde_json::to_string_pretty(&CommentsFile::default())
        .map_err(|e| InitError::Serialize(e.to_string()))?;
    comments_json_content.push('\n');

    // Step 2: Materialize directories.
    if !abs_target.exists() {
        fs::create_dir_all(&abs_target).map_err(|source| InitError::Io {
            path: abs_target.display().to_string(),
            source,
        })?;
    }

    let mut created_dirs = Vec::new();
    for rel_dir in REQUIRED_DIRS {
        let dir_path = abs_target.join(rel_dir);
        let existed = dir_path.exists();
        fs::create_dir_all(&dir_path).map_err(|source| InitError::Io {
            path: dir_path.display().to_string(),
            source,
        })?;
        if !existed {
            created_dirs.push((*rel_dir).to_string());
        }
    }

    // Step 3: Write managed files (AGENTS.md and CLAUDE.md written with identical UTF-8 bytes).
    let file_specs: [(&str, &str); 6] = [
        ("cad.toml", &cad_toml_content),
        ("main.py", main_py_content),
        ("AGENTS.md", agents_content),
        ("CLAUDE.md", agents_content),
        (".gitignore", gitignore_content),
        (".cad/comments.json", &comments_json_content),
    ];

    let mut created_files = Vec::with_capacity(file_specs.len());
    for (rel_file, contents) in file_specs {
        let file_path = abs_target.join(rel_file);
        fs::write(&file_path, contents.as_bytes()).map_err(|source| InitError::Io {
            path: file_path.display().to_string(),
            source,
        })?;
        created_files.push(rel_file.to_string());
    }

    let canonical_dir = fs::canonicalize(&abs_target).unwrap_or(abs_target);
    Ok(InitReport {
        project_dir: canonical_dir.display().to_string(),
        project_name,
        created_files,
        created_dirs,
        overwritten: opts.force && existing_managed_count > 0,
    })
}

fn resolve_target_dir(target_dir: &Path) -> Result<PathBuf, InitError> {
    if target_dir.is_absolute() {
        Ok(target_dir.to_path_buf())
    } else {
        let cwd = std::env::current_dir().map_err(|source| InitError::Io {
            path: ".".to_string(),
            source,
        })?;
        Ok(cwd.join(target_dir))
    }
}

fn resolve_project_name(abs_target: &Path, explicit: Option<&str>) -> Result<String, InitError> {
    if let Some(raw) = explicit {
        let trimmed = raw.trim();
        validate_project_name(trimmed)?;
        return Ok(trimmed.to_string());
    }

    // Normalize `.` or trailing components cleanly by resolving against components.
    let candidate = abs_target
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "." && *s != "..")
        .unwrap_or("subcad_project");

    if validate_project_name(candidate).is_ok() {
        Ok(candidate.to_string())
    } else {
        Ok("subcad_project".to_string())
    }
}

fn validate_project_name(name: &str) -> Result<(), InitError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name.contains("..")
    {
        return Err(InitError::InvalidName(name.to_string()));
    }
    Ok(())
}

/// Generates a `cad.toml` document consistent with `CadConfig::default_for_project`.
pub fn render_cad_toml(project_name: &str) -> String {
    CadConfig::default_for_project(project_name).to_toml_string()
}

/// Returns the canonical `AGENTS.md` / `CLAUDE.md` guide text embedded in scaffolded projects.
pub fn agents_md_content() -> &'static str {
    AGENTS_MD_TEMPLATE
}

fn starter_main_py() -> &'static str {
    STARTER_MAIN_PY
}

fn starter_gitignore() -> &'static str {
    STARTER_GITIGNORE
}

const STARTER_MAIN_PY: &str = r##"from build123d import Align, Box, BuildPart, SortBy
from subcad import part, tag_face, tol


@part(
    name="base_plate",
    material="PLA",
    color="#2B6CB0",
    print_orientation=(0, 0, 0),
    printable=True,
)
def base_plate():
    """Starter printable plate sitting flat on the Z=0 build bed."""
    width = 60.0
    depth = 40.0
    height = 6.0
    # Reference clearance from cad.toml active material profile (e.g. tol.slip)
    _clearance = tol.slip
    with BuildPart() as bp:
        Box(width, depth, height, align=(Align.CENTER, Align.CENTER, Align.MIN))
        tag_face(bp.faces().sort_by(SortBy.Z)[-1], "top_mount")
        tag_face(bp.faces().sort_by(SortBy.Z)[0], "bed_bottom")
    return bp.part
"##;

const STARTER_GITIGNORE: &str = r##"# subcad internal state (cache, snapshots, spatial comments & screenshots)
.cad/

# Python artifacts
__pycache__/
*.py[cod]
*$py.class
.venv/
.pytest_cache/

# Exported slicer artifacts
exports/*.stl
exports/*.3mf
exports/*.step
exports/*.stp

# OS junk
.DS_Store
Thumbs.db
"##;

const AGENTS_MD_TEMPLATE: &str = r##"# subcad Project Agent Guide

This repository is a code-first FDM 3D-printing CAD project managed by `subcad`.

## Project Layout

- `cad.toml` — Printer bed/nozzle/min_wall, material profiles (`PLA`/`PETG`/`ABS`/`TPU`), tolerance overrides, export & sandbox limits.
- `main.py` — Entry CAD module (`@part`, `@assembly`, `@config` definitions).
- `parts/` — Modular Python part definitions imported by `main.py`.
- `assets/` — External STEP/STL/3MF reference assets.
- `exports/` — Generated STEP, STL, and slicer-ready 3MF plates.
- `.cad/` — Local build cache (`build_cache/`), immutable snapshots (`snapshots/`), and spatial comments (`comments.json`, `comment_shots/`). Ignored by Git.

## CLI Workflow & JSON Contract

All `subcad` commands accept `--json` and auto-emit compact JSON on stdout when stdout is non-TTY:
`{"ok": bool, "command": str, "data": object|null, "error": {"code": str, "message": str, "file": str|null, "line": int|null, "traceback": str|null}|null}`

Exit codes: `0` success/check-pass, `1` build/runtime/check-fail, `2` CLI/config usage error, `3` sandbox violation.

Core commands:
- `subcad build [--config NAME]` — Compile `main.py` in the warm sandboxed OCCT worker into `.cad/build_cache/`.
- `subcad inspect [target]` — Inspect bounding boxes, volume, watertight/manifold validity, semantic tags, and holes.
- `subcad check [--sweep-joints]` — Verify collisions, joint sweeps, clearances, overhangs (>45°), floating shells, thin walls, bed contact, and build volume.
- `subcad render [--views iso,top,...] [--section z=10] [--overlay dfm|collision]` — Render headless offscreen PNGs for visual inspection.
- `subcad diff [ref] [--visual]` — Compare dimension/volume/DFM/collision deltas against a snapshot or Git ref.
- `subcad export --format <step|3mf|stl> --out <PATH>` — Export printable parts (excludes `printable=False` hardware).
- `subcad comments list [--status open]` / `subcad comments resolve <ID> --note "..."` — Review and close 3D viewport spatial comments.
- `subcad open` — Open or focus the read-only 3D inspection desktop viewer.
- `subcad guide [topic]` — Offline cheat-sheet (`sdk`, `fdm`, `cli`, `joints`, `tags`, `profiles`, `workflow`).

## Autonomous Verification Loop

1. Edit `main.py` / `parts/*.py`.
2. Run `subcad build --json` and fix any file/line syntax or OCCT error.
3. Run `subcad inspect --json` to verify dimensions, volume, and watertightness.
4. Run `subcad check --sweep-joints --json` to catch collisions and FDM DFM defects.
5. Run `subcad render --views iso,front,top --overlay dfm --out .cad/preview.png` and inspect the PNG visually.
6. Run `subcad diff --json` to confirm intended deltas and no regressions.
7. Check `subcad comments list --status open --json` and resolve addressed pins with `subcad comments resolve`.

## Python SDK & FDM Design Rules

- Full `build123d` / OCCT is directly available (`from build123d import *` or `subcad.b3d`).
- Decorators: `@part(name=None, material="PLA", color="#2B6CB0", print_orientation=(0,0,0), printable=True)`, `@assembly(name=None)`, `@config(name, description="")`.
- Semantic tagging (TNP mitigation): use `tag_face(face, "name")`, `tag_edge(edge, "name")`, `interface("name", plane_or_loc)` instead of fragile face indices across booleans.
- Kinematics: attach parts with `build123d` `RigidJoint`, `RevoluteJoint`, `LinearJoint`, `CylindricalJoint`.
- Profiles & helpers: `subcad.printer`, `subcad.tol` (`tight`, `slip`, `loose`), `subcad.fdm`, `subcad.hardware`, `import_step`, `import_mesh`.
- FDM rules:
  - Avoid overhangs >45° without support; use `subcad.fdm.teardrop_hole` for horizontal bores.
  - Keep wall thickness `>= printer.min_wall` (default `0.8 mm`, `>= 2 * nozzle`).
  - Ensure printable parts have flat bed contact at `z = 0` (`>= 4.0 mm^2`) in their `print_orientation`.
  - Apply `tol.tight` (press-fit), `tol.slip` (sliding), or `tol.loose` (clearance) from active material profile.
  - Mark fasteners, bearings, heat-set inserts, and reference hardware `printable=False` so they are collision-checked but excluded from print exports.
"##;

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn scaffolds_all_expected_files_and_dirs() {
        let tmp = TempDir::new().unwrap();
        let proj = tmp.path().join("my_enclosure");

        let report = init_project(&InitOptions {
            target_dir: proj.clone(),
            name: None,
            force: false,
        })
        .unwrap();

        assert_eq!(report.project_name, "my_enclosure");
        assert!(!report.overwritten);

        for rel in REQUIRED_DIRS {
            assert!(proj.join(rel).is_dir(), "missing dir {rel}");
        }
        for rel in MANAGED_FILES {
            assert!(proj.join(rel).is_file(), "missing file {rel}");
        }
    }

    #[test]
    fn agents_and_claude_md_are_byte_identical() {
        let tmp = TempDir::new().unwrap();
        let proj = tmp.path().join("sync_check");
        init_project(&InitOptions {
            target_dir: proj.clone(),
            name: None,
            force: false,
        })
        .unwrap();

        let agents = fs::read(proj.join("AGENTS.md")).unwrap();
        let claude = fs::read(proj.join("CLAUDE.md")).unwrap();
        assert_eq!(agents, claude);
        assert_eq!(agents, agents_md_content().as_bytes());
    }

    #[test]
    fn generated_cad_toml_parses_cleanly_with_special_chars() {
        let tmp = TempDir::new().unwrap();
        let proj = tmp.path().join("special");
        let name = "my \"quoted\" proj";

        init_project(&InitOptions {
            target_dir: proj.clone(),
            name: Some(name.to_string()),
            force: false,
        })
        .unwrap();

        let cfg = CadConfig::from_project_dir(&proj).unwrap();
        assert_eq!(cfg.project.name, name);
        assert_eq!(cfg, CadConfig::default_for_project(name));
    }

    #[test]
    fn generated_comments_json_and_gitignore_are_valid() {
        let tmp = TempDir::new().unwrap();
        let proj = tmp.path().join("meta_check");
        init_project(&InitOptions {
            target_dir: proj.clone(),
            name: None,
            force: false,
        })
        .unwrap();

        let comments = CommentsFile::load(&proj.join(".cad/comments.json")).unwrap();
        assert_eq!(comments.schema_version, 1);
        assert!(comments.comments.is_empty());

        let gitignore = fs::read_to_string(proj.join(".gitignore")).unwrap();
        assert!(gitignore.lines().any(|l| l.trim() == ".cad/"));
    }

    #[test]
    fn preflight_conflict_prevents_partial_writes_and_force_overwrites() {
        let tmp = TempDir::new().unwrap();
        let proj = tmp.path().join("conflict_proj");
        fs::create_dir_all(&proj).unwrap();

        // Pre-populate only main.py; pre-flight must fail before creating cad.toml or .cad/.
        fs::write(proj.join("main.py"), "# custom user code\n").unwrap();
        let err = init_project(&InitOptions {
            target_dir: proj.clone(),
            name: None,
            force: false,
        })
        .unwrap_err();
        match err {
            InitError::Conflict { conflicts, .. } => {
                assert_eq!(conflicts, vec!["main.py".to_string()]);
            }
            other => panic!("expected Conflict, got {other:?}"),
        }
        assert_eq!(
            fs::read_to_string(proj.join("main.py")).unwrap(),
            "# custom user code\n"
        );
        assert!(!proj.join("cad.toml").exists());
        assert!(!proj.join(".cad").exists());

        // With force: true, overwrites cleanly.
        let report = init_project(&InitOptions {
            target_dir: proj.clone(),
            name: Some("forced_proj".to_string()),
            force: true,
        })
        .unwrap();
        assert!(report.overwritten);
        assert_ne!(
            fs::read_to_string(proj.join("main.py")).unwrap(),
            "# custom user code\n"
        );
        assert!(proj.join("cad.toml").exists());
    }

    #[test]
    fn rejects_invalid_names_and_non_directory_targets() {
        let tmp = TempDir::new().unwrap();

        for bad in ["", "   ", ".", " . ", "..", "a/b", "a\\b", "foo..bar"] {
            let err = init_project(&InitOptions {
                target_dir: tmp.path().join("ok_dir"),
                name: Some(bad.to_string()),
                force: false,
            })
            .unwrap_err();
            assert!(matches!(err, InitError::InvalidName(_)), "for '{bad}': {err:?}");
        }

        let file_target = tmp.path().join("not_a_dir");
        fs::write(&file_target, b"hello").unwrap();
        let err = init_project(&InitOptions {
            target_dir: file_target,
            name: None,
            force: false,
        })
        .unwrap_err();
        assert!(matches!(err, InitError::InvalidTarget(_)));

        // Non-directory entry at a required subdirectory triggers PathTypeConflict before writes.
        let bad_sub_proj = tmp.path().join("bad_sub");
        fs::create_dir_all(&bad_sub_proj).unwrap();
        fs::write(bad_sub_proj.join("parts"), b"file blocking parts dir").unwrap();
        let err = init_project(&InitOptions {
            target_dir: bad_sub_proj.clone(),
            name: None,
            force: false,
        })
        .unwrap_err();
        assert!(matches!(err, InitError::PathTypeConflict { .. }));
        assert!(!bad_sub_proj.join("cad.toml").exists());
    }
}
