# subcad

An open-source (**Apache-2.0**), agent-first cross-platform desktop CAD application and CLI focused on FDM 3D printing, with zero CAD-editing UI (human viewport inspection and 3D spatial comments only).

## Architecture

```text
AI Agent / User CLI ──(JSON stdout / TTY)──▶ subcad (Rust CLI binary in PATH)
                                                │
           ┌────────────────────────────────────┼────────────────────────────────────┐
           ▼                                    ▼                                    ▼
subcad-sandbox + subcad-worker-host    subcad-renderer (wgpu)              subcad-desktop (Tauri v2)
(embedded uv + Python 3.12 +           (headless offscreen PNGs:           (lightweight window/project,
 build123d + bd_warehouse + OCCT)       iso/ortho, zoom, section,           Three.js WebGL viewport,
           │                            X-ray, DFM/collision, diff)         4 modes, joints, hotbar,
           ▼                                    ▲                           3D comments, live reload)
.cad/build_cache/{scene.json, meshes/*.bin} ────┴────────────────────────────────────┘
.cad/{snapshots/, comments.json, comment_shots/}
```

### Workspace Crates

- `crates/subcad-core`: Typed `cad.toml` config parser/validator, `scene.json` & `SCMB` binary mesh schemas, `.cad/comments.json` store, CLI JSON envelope & exit codes, `init` scaffolder, offline `guide`, plus snapshot/diff/3MF modules.
- `crates/subcad-cli`: The `subcad` CLI binary (`--json` / automatic non-TTY JSON output, exit codes `0` success, `1` runtime/check error, `2` CLI/config usage error, `3` sandbox violation).
- `crates/subcad-worker-host`: Embedded `uv` Python 3.12 provisioning and warm JSON-RPC worker daemon host.
- `crates/subcad-sandbox`: OS-level execution sandbox (macOS Seatbelt + resource watchdog; Linux/Windows isolation).
- `crates/subcad-renderer`: Headless `wgpu` offscreen renderer for multi-view/custom-camera/section/X-ray/DFM PNGs.
- `crates/subcad-desktop`: Lightweight Tauri v2 + Three.js read-only inspection viewport and spatial comments UI.

## CLI Commands

- `subcad init [dir] [--name <NAME>] [--force]` — Scaffold a Git-native `subcad` project (`cad.toml`, `main.py`, `AGENTS.md`, `CLAUDE.md`, `.gitignore`, `.cad/`).
- `subcad guide [topic]` — Offline compact SDK & FDM reference (`sdk`, `fdm`, `cli`, `joints`, `tags`, `profiles`, `workflow`).
- `subcad build [--config <NAME>]` — Execute `main.py` in the warm sandboxed Python/OCCT worker and write `.cad/build_cache/`.
- `subcad inspect [target]` — Output structured JSON geometry introspection (native models or STEP/STL/3MF assets).
- `subcad check [--sweep-joints]` — Run collision/interference checks, joint sweeps, clearance checks, and FDM DFM analysis.
- `subcad render [options]` — Render headless orthographic/isometric/zoom/section/X-ray/overlay PNGs.
- `subcad diff [ref]` — Compare dimension/volume deltas, DFM/collision deltas, and visual diff PNGs across snapshots/Git.
- `subcad export --format <step|3mf|stl>` — Export models and dual-schema slicer 3MF plates (OrcaSlicer/Bambu Studio/PrusaSlicer).
- `subcad open [dir]` — Open or focus the desktop inspection viewer for a project.
- `subcad comments <list|resolve>` — Inspect and resolve 3D spatial comments in `.cad/comments.json`.

Every subcommand accepts `--json` and automatically emits compact JSON envelopes on stdout when stdout is not a TTY.

## License

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) for the full license text.
