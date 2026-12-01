//! Offline compact SDK & FDM cheat-sheet for `subcad guide` (F26).

use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use thiserror::Error;

pub const AVAILABLE_TOPICS: &[&str] = &[
    "sdk",
    "fdm",
    "cli",
    "joints",
    "tags",
    "profiles",
    "workflow",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GuideTopicInfo {
    pub name: String,
    pub title: String,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GuideSection {
    pub heading: String,
    pub body: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GuideEntry {
    pub topic: String,
    pub title: String,
    pub summary: String,
    pub sections: Vec<GuideSection>,
    pub content: String,
    pub available_topics: Vec<GuideTopicInfo>,
}

#[derive(Debug, Clone, Error, PartialEq, Eq)]
#[error("unknown guide topic '{topic}'. Available topics: {}", available.join(", "))]
pub struct UnknownTopicError {
    pub topic: String,
    pub available: Vec<String>,
}

struct StaticTopic {
    name: &'static str,
    title: &'static str,
    summary: &'static str,
    sections: &'static [(&'static str, &'static str)],
}

const OVERVIEW_TOPIC: StaticTopic = StaticTopic {
    name: "overview",
    title: "subcad — Agent-First Code CAD for FDM 3D Printing",
    summary: "Offline reference for subcad Python SDK, FDM hardware primitives, CLI JSON contract, and verification workflow.",
    sections: &[
        (
            "5-Step Quickstart",
            "1. subcad init my_part         # Scaffold cad.toml, main.py, AGENTS.md, CLAUDE.md, .cad/\n\
             2. subcad build --json         # Compile main.py in warm OCCT worker -> .cad/build_cache/\n\
             3. subcad inspect --json       # Verify bbox, volume, watertightness, tags, holes\n\
             4. subcad check --sweep-joints # Verify collisions, clearances, overhangs, thin walls, bed contact\n\
             5. subcad render --views iso,top --overlay dfm --out preview.png",
        ),
        (
            "Topics (run `subcad guide <topic>`)",
            "- sdk      : @part/@assembly/@config decorators, build123d pass-through, STEP/mesh import\n\
             - fdm      : Heat-set inserts, fasteners, teardrop holes, threads, snap-fits, hinges, bearings\n\
             - cli      : Commands, global --json / non-TTY auto-JSON envelope, exit codes 0/1/2/3\n\
             - joints   : Rigid/Revolute/Linear/Cylindrical build123d joints & --sweep-joints\n\
             - tags     : Semantic face/edge/interface tagging (TNP mitigation)\n\
             - profiles : cad.toml printer, material (PLA/PETG/ABS/TPU), tolerance & sandbox settings\n\
             - workflow : Autonomous agent verification & spatial comments loop",
        ),
    ],
};

const TOPICS: &[StaticTopic] = &[
    StaticTopic {
        name: "sdk",
        title: "Python SDK & build123d Pass-Through",
        summary: "100% build123d/OCCT access with lightweight @part, @assembly, @config decorators and asset imports.",
        sections: &[
            (
                "Imports & Pass-Through",
                "from build123d import *        # or import subcad.b3d as b3d\n\
                 from subcad import part, assembly, config, tag_face, tag_edge, interface\n\
                 from subcad import printer, tol, env, import_step, import_mesh",
            ),
            (
                "Decorators",
                "@part(name=None, material=\"PLA\", color=\"#2B6CB0\", print_orientation=(0, 0, 0), printable=True)\n\
                 @assembly(name=None)\n\
                 @config(name=\"open\", description=\"Lid open 90 deg\")",
            ),
            (
                "External Assets & Reference Hardware",
                "- import_step(\"assets/motor.step\") / import_mesh(\"assets/bracket.stl\")\n\
                 - Set printable=False on fasteners, bearings, motors, and reference parts:\n\
                   they are included in collision checks and excluded from print exports/plate layout.",
            ),
        ],
    },
    StaticTopic {
        name: "fdm",
        title: "FDM Primitives, DFM Thresholds & bd_warehouse",
        summary: "Built-in parametric FDM design helpers and printability check rules.",
        sections: &[
            (
                "FDM & Hardware Modules (subcad.fdm / subcad.hardware)",
                "- subcad.fdm.teardrop_hole(radius, depth, ...)   # Support-free horizontal bores (45 deg peak)\n\
                 - subcad.fdm.heat_set_insert(\"M3\", ...)        # M2-M5 Voron/Ruthex/CNC Kitchen bosses & pockets\n\
                 - subcad.fdm.thread(...) / trapezoidal_thread()  # Print-friendly truncated threads w/ tol.*\n\
                 - subcad.fdm.snap_fit(...)                       # Cantilever hooks & mating catches\n\
                 - subcad.fdm.print_in_place_hinge(...)           # Captive barrel/cone hinges w/ clearance\n\
                 - subcad.hardware: ISO/DIN metric fasteners, counterbore/countersink/tap holes, bearings (bd_warehouse)",
            ),
            (
                "DFM Check Thresholds",
                "- Overhangs     : face/triangle normal nz < -0.7071 (>45 deg), excluding z_min<=0.1mm & bridges <=5mm\n\
                 - Floating      : disconnected shell with z_min > 0.2mm and no support underneath\n\
                 - Thin walls    : wall thickness < printer.min_wall (default 0.8mm = 2 * nozzle)\n\
                 - Bed contact   : downward z=0 contact area >= 4.0 mm^2\n\
                 - Build volume  : printable parts in print_orientation must fit printer.bed [X, Y, Z]",
            ),
        ],
    },
    StaticTopic {
        name: "cli",
        title: "subcad CLI Commands, JSON Envelope & Exit Codes",
        summary: "Structured machine-first stdout envelope, TTY auto-detection, and deterministic exit codes.",
        sections: &[
            (
                "Output Modes & JSON Envelope",
                "- Pass --json anywhere, or pipe stdout (non-TTY auto-enables compact single-line JSON).\n\
                 - Envelope: {\"ok\": bool, \"command\": str, \"data\": object|null, \"error\": {\"code\": str, \"message\": str, \"file\": str|null, \"line\": int|null, \"traceback\": str|null}|null}",
            ),
            (
                "Exit Codes",
                "- 0 : Success / check pass\n\
                 - 1 : Build, runtime, check failure, or diff error\n\
                 - 2 : CLI argument or cad.toml usage/validation error\n\
                 - 3 : OS sandbox security, CPU timeout, or RAM limit violation",
            ),
            (
                "Subcommands",
                "init [dir] [--name N] [--force] | build [--config C] | inspect [target] |\n\
                 check [--sweep-joints] [--sweep-steps N] | render [--views ...] [--section ...] [--overlay ...] |\n\
                 diff [ref] [--visual] | export --format <step|3mf|stl> --out <PATH> |\n\
                 open [dir] | comments <list|resolve> | guide [topic]",
            ),
        ],
    },
    StaticTopic {
        name: "joints",
        title: "Kinematic Joints & Sweep Verification",
        summary: "build123d kinematic joints serialized to scene.json and swept during collision checks.",
        sections: &[
            (
                "Supported Joint Types",
                "- RigidJoint       : Fixed attachment (range [0, 0])\n\
                 - RevoluteJoint    : Rotational DOF in degrees (e.g. range [0, 120])\n\
                 - LinearJoint      : Translational DOF in mm (e.g. range [0, 40])\n\
                 - CylindricalJoint : Combined rotation (deg) + linear travel (mm)",
            ),
            (
                "Verification & Interactive Viewer",
                "- `subcad check --sweep-joints` samples 12 evenly spaced poses across each joint range\n\
                   using exact BRepAlgoAPI_Common interference volume (> 1e-3 mm^3 flagged).\n\
                 - Desktop viewer exposes joint sliders with live collision highlighting.",
            ),
        ],
    },
    StaticTopic {
        name: "tags",
        title: "Semantic Tagging (Topological Naming Mitigation)",
        summary: "Deterministic geometric fingerprints that survive OCCT booleans and rebuilds.",
        sections: &[
            (
                "Tagging API",
                "- tag_face(face_or_selector, \"mounting_top\")  # Records center, normal, area, geom_type\n\
                 - tag_edge(edge_or_selector, \"gasket_groove\") # Records center, direction, length, geom_type\n\
                 - interface(\"usb_port\", plane_or_location)    # Named mating datum",
            ),
            (
                "Downstream Integration",
                "- Stored in scene.json `semantic_tags` and indexed by `triangle_face_ids` in SCMB meshes.\n\
                 - `subcad inspect` reports tagged features; 3D viewer pins attach `semantic_face_tag`.",
            ),
        ],
    },
    StaticTopic {
        name: "profiles",
        title: "cad.toml Printer, Material & Sandbox Profiles",
        summary: "Typed project configuration, built-in FDM tolerance profiles, and sandbox limits.",
        sections: &[
            (
                "Sections",
                "- [project]   : name, version (\"0.1.0\"), entry (\"main.py\")\n\
                 - [printer]   : name, bed ([256, 256, 256]), nozzle (0.4), min_wall (0.8), layer_height (0.2)\n\
                 - [material]  : default = \"PLA\" + [material.profiles.{PLA,PETG,ABS,TPU}]\n\
                 - [tolerances]: optional overrides for tight, slip, loose\n\
                 - [configs]   : default configuration name\n\
                 - [export]    : default_format (3mf|step|stl), plate_gap (5.0), part_spacing (4.0)\n\
                 - [sandbox]   : cpu_timeout_secs (30), max_memory_mb (2048)",
            ),
            (
                "Built-in Material Clearances (mm)",
                "- PLA  : tight=0.10, slip=0.20, loose=0.35, min_wall=0.8\n\
                 - PETG : tight=0.15, slip=0.25, loose=0.40, min_wall=0.8\n\
                 - ABS  : tight=0.15, slip=0.25, loose=0.40, min_wall=0.8\n\
                 - TPU  : tight=0.10, slip=0.25, loose=0.45, min_wall=1.2",
            ),
        ],
    },
    StaticTopic {
        name: "workflow",
        title: "Autonomous Verification & Spatial Comments Loop",
        summary: "Closed-loop agent iteration with build, inspect, check, render, diff, and comments.",
        sections: &[
            (
                "Agent Loop",
                "1. Modify main.py / parts/*.py.\n\
                 2. `subcad build --json` (uses warm worker; reports exact file/line traceback on error).\n\
                 3. `subcad inspect --json` & `subcad check --sweep-joints --json`.\n\
                 4. `subcad render --views iso,front,top --overlay dfm --out .cad/check.png` + VLM inspection.\n\
                 5. `subcad diff --visual --json` to verify geometry/DFM deltas vs previous snapshot or Git ref.",
            ),
            (
                "Human Spatial Comments (.cad/comments.json)",
                "- Reviewers pin face/part comments in `subcad open` with PNG marker screenshots.\n\
                 - Agents read pins via `subcad comments list --status open --json` and mark resolved\n\
                   with `subcad comments resolve <ID> --note \"...\"`.",
            ),
        ],
    },
];

fn build_topic_index() -> Vec<GuideTopicInfo> {
    TOPICS
        .iter()
        .map(|t| GuideTopicInfo {
            name: t.name.to_string(),
            title: t.title.to_string(),
            summary: t.summary.to_string(),
        })
        .collect()
}

fn render_entry(static_topic: &StaticTopic) -> GuideEntry {
    let sections: Vec<GuideSection> = static_topic
        .sections
        .iter()
        .map(|(h, b)| GuideSection {
            heading: (*h).to_string(),
            body: (*b).to_string(),
        })
        .collect();

    let mut content = String::new();
    let _ = writeln!(content, "# {} ({})", static_topic.title, static_topic.name);
    let _ = writeln!(content);
    let _ = writeln!(content, "{}", static_topic.summary);
    for sec in &sections {
        let _ = writeln!(content);
        let _ = writeln!(content, "## {}", sec.heading);
        let _ = writeln!(content, "{}", sec.body);
    }

    GuideEntry {
        topic: static_topic.name.to_string(),
        title: static_topic.title.to_string(),
        summary: static_topic.summary.to_string(),
        sections,
        content,
        available_topics: build_topic_index(),
    }
}

/// Returns offline documentation for `topic`, or `"overview"` when `topic` is `None`.
pub fn get_guide(topic: Option<&str>) -> Result<GuideEntry, UnknownTopicError> {
    match topic {
        None => Ok(render_entry(&OVERVIEW_TOPIC)),
        Some(raw) => {
            let norm = raw.trim().to_ascii_lowercase();
            if norm == "overview" {
                return Ok(render_entry(&OVERVIEW_TOPIC));
            }
            if let Some(found) = TOPICS.iter().find(|t| t.name == norm) {
                return Ok(render_entry(found));
            }
            Err(UnknownTopicError {
                topic: raw.to_string(),
                available: AVAILABLE_TOPICS.iter().map(|s| (*s).to_string()).collect(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overview_lists_all_seven_topics() {
        let entry = get_guide(None).unwrap();
        assert_eq!(entry.topic, "overview");
        assert_eq!(entry.available_topics.len(), 7);
        for t in AVAILABLE_TOPICS {
            assert!(
                entry.available_topics.iter().any(|info| info.name == *t),
                "missing topic {t} in overview"
            );
        }
        assert!(!entry.content.is_empty());
    }

    #[test]
    fn every_canonical_topic_returns_non_empty_sections_and_content() {
        for topic in AVAILABLE_TOPICS {
            let entry = get_guide(Some(topic)).unwrap();
            assert_eq!(entry.topic, *topic);
            assert!(!entry.sections.is_empty());
            assert!(!entry.content.is_empty());
        }
    }

    #[test]
    fn lookup_is_trimmed_and_case_insensitive() {
        let entry = get_guide(Some("  SDK \n")).unwrap();
        assert_eq!(entry.topic, "sdk");

        let ov = get_guide(Some("OVERVIEW")).unwrap();
        assert_eq!(ov.topic, "overview");
    }

    #[test]
    fn unknown_topic_returns_error_listing_available_topics() {
        for bad in ["nonexistent", "", "   "] {
            let err = get_guide(Some(bad)).unwrap_err();
            assert_eq!(err.topic, bad);
            assert_eq!(err.available.len(), AVAILABLE_TOPICS.len());
            let msg = err.to_string();
            for t in AVAILABLE_TOPICS {
                assert!(msg.contains(t), "error message '{msg}' missing '{t}'");
            }
        }
    }

    #[test]
    fn guide_content_never_uses_obsolete_names() {
        let all_entries: Vec<GuideEntry> = std::iter::once(get_guide(None).unwrap())
            .chain(AVAILABLE_TOPICS.iter().map(|t| get_guide(Some(t)).unwrap()))
            .collect();
        for entry in all_entries {
            assert!(!entry.content.contains("cad_sdk"));
            // Ensure CLI examples reference `subcad `, not standalone `cad `.
            for line in entry.content.lines() {
                let trimmed = line.trim_start();
                assert!(
                    !trimmed.starts_with("cad "),
                    "obsolete standalone `cad ` command in line: {line}"
                );
            }
        }
    }
}
