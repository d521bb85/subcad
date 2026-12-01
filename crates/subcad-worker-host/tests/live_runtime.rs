//! Live end-to-end verification of `uv` provisioning and warm `subcad_worker.server`
//! communication. Marked `#[ignore]` so offline `cargo test --workspace` remains fast
//! and deterministic; run explicitly with:
//! `cargo test -p subcad-worker-host --test live_runtime -- --ignored --nocapture`

use std::fs;
use std::time::Duration;
use subcad_core::{CadConfig, SceneManifest, ScmbMesh};
use subcad_worker_host::{
    ensure_runtime, is_supported_python_version, ProvisionConfig, WorkerClient, WorkerHostConfig,
    WorkerHostError,
};

#[test]
#[ignore = "requires network/uv Python 3.12 + build123d runtime provisioning"]
fn live_provision_and_warm_worker_lifecycle() {
    let cfg = ProvisionConfig::default();

    // 1. Provision (or reuse) isolated Python 3.12 + build123d + bd_warehouse + subcad-sdk
    let rt1 = ensure_runtime(&cfg).expect("ensure_runtime should provision Python 3.12 venv");
    println!("Provisioned runtime:");
    println!("  uv_bin:         {}", rt1.uv_bin.display());
    println!("  uv_source:      {:?}", rt1.uv_source);
    println!("  uv_version:     {}", rt1.uv_version);
    println!("  data_dir:       {}", rt1.data_dir.display());
    println!("  runtime_dir:    {}", rt1.runtime_dir.display());
    println!("  venv_dir:       {}", rt1.venv_dir.display());
    println!("  python_bin:     {}", rt1.python_bin.display());
    println!("  python_version: {}", rt1.python_version);
    println!("  stamp_path:     {}", rt1.stamp_path.display());
    println!("  cache_hit #1:   {}", rt1.cache_hit);

    assert!(is_supported_python_version(&rt1.python_version));
    assert!(rt1.python_version.starts_with("3.12."));
    assert!(rt1.python_bin.is_file());
    assert!(rt1.stamp_path.is_file());

    // 2. Second call must hit fast-path stamp cache
    let rt2 = ensure_runtime(&cfg).expect("second ensure_runtime should succeed");
    println!("  cache_hit #2:   {}", rt2.cache_hit);
    assert!(rt2.cache_hit);

    // 3. Exercise real WorkerClient against provisioned Python 3.12 + subcad_worker.server
    let proj_tmp = tempfile::TempDir::new().unwrap();
    let sock_tmp = tempfile::Builder::new()
        .prefix("sclv")
        .tempdir_in("/tmp")
        .unwrap();

    let mut host_cfg = WorkerHostConfig::new(proj_tmp.path(), &rt1.runtime_dir);
    host_cfg.python_bin = Some(rt1.python_bin.clone());
    host_cfg.python_sdk_dir = rt1.sdk_source_dir.clone();
    host_cfg.socket_dir = Some(sock_tmp.path().to_path_buf());
    host_cfg.idle_timeout = Duration::from_secs(60);
    host_cfg.startup_timeout = Duration::from_secs(30);

    let client = WorkerClient::new(host_cfg).expect("WorkerClient::new");
    println!("Worker socket: {}", client.endpoint().socket_path.display());

    let p1 = client
        .ensure_worker_running()
        .expect("ensure_worker_running");
    println!(
        "Ping #1 -> status={}, pid={}, python={}, build123d_version={}",
        p1.status, p1.pid, p1.python, p1.build123d_version
    );
    assert_eq!(p1.status, "ok");
    assert!(p1.python.starts_with("3.12."));
    assert_ne!(p1.build123d_version, "unavailable");
    assert!(!p1.build123d_version.is_empty());

    let p2 = client.ping().expect("ping #2");
    println!(
        "Ping #2 -> status={}, pid={}, python={}, build123d_version={}",
        p2.status, p2.pid, p2.python, p2.build123d_version
    );
    assert_eq!(p1.pid, p2.pid, "consecutive pings must reuse warm worker PID");

    let cad_toml_src = r#"[project]
name = "live_probe"
version = "0.1.0"
entry = "main.py"

[configs]
default = "default"
available = ["default", "tall"]
"#;
    let main_py_v1 = r##"from build123d import Align, Axis, Box
from subcad import config, part, tag_face

@part(name="probe_box", material="PLA", color="#2B6CB0", printable=True)
def make_box(h: float = 10.0):
    b = Box(20.0, 20.0, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    tag_face(b.faces().sort_by(Axis.Z)[-1], "top_face", target=b)
    return b

@config("default")
def cfg_default():
    return make_box(10.0)

@config("tall")
def cfg_tall():
    return make_box(25.0)
"##;
    fs::write(proj_tmp.path().join("cad.toml"), cad_toml_src).unwrap();
    fs::write(proj_tmp.path().join("main.py"), main_py_v1).unwrap();
    let cad_cfg = CadConfig::from_project_dir(proj_tmp.path()).unwrap();

    let build_res = client
        .build_project(&cad_cfg, None)
        .expect("M1.3c build_project should succeed");
    println!(
        "Build #1 -> part_count={}, duration_ms={:.1}, configs={:?}",
        build_res.part_count, build_res.duration_ms, build_res.configs
    );
    assert_eq!(build_res.part_count, 1);
    assert_eq!(build_res.configs, vec!["default", "tall"]);

    let manifest = build_res.parse_scene().expect("parse_scene");
    assert_eq!(manifest.project_name, "live_probe");
    assert_eq!(manifest.active_config, "default");
    assert_eq!(manifest.parts.len(), 1);
    assert!((manifest.parts[0].volume_mm3 - 4000.0).abs() < 1.0);
    assert!(manifest.parts[0]
        .semantic_tags
        .iter()
        .any(|t| t.name == "top_face" && t.face_id.is_some()));

    let disk_manifest =
        SceneManifest::load(&proj_tmp.path().join(".cad/build_cache/scene.json"))
            .expect("SceneManifest::load");
    assert_eq!(disk_manifest.parts[0].id, manifest.parts[0].id);

    let scmb_path = proj_tmp
        .path()
        .join(".cad/build_cache")
        .join(&manifest.parts[0].mesh_bin);
    let mesh = ScmbMesh::load_file(&scmb_path).expect("ScmbMesh::load_file");
    assert!(mesh.triangle_count() >= 12);
    assert!(mesh.triangle_dfm_flags.is_some());

    // 4. Warm rebuild after editing main.py + switching config
    let main_py_v2 = main_py_v1.replace("Box(20.0, 20.0, h", "Box(30.0, 20.0, h");
    fs::write(proj_tmp.path().join("main.py"), main_py_v2).unwrap();
    let build_res2 = client
        .build_project(&cad_cfg, Some("tall"))
        .expect("warm rebuild should pick up edited main.py");
    let manifest2 = build_res2.parse_scene().unwrap();
    assert_eq!(manifest2.active_config, "tall");
    assert!((manifest2.parts[0].volume_mm3 - 15000.0).abs() < 2.0);
    let p3 = client.ping().expect("ping #3");
    assert_eq!(p1.pid, p3.pid, "warm worker PID should remain constant across builds");

    // 5. Syntax error returns BUILD_ERROR with file/line/traceback, then warm recovery succeeds
    fs::write(
        proj_tmp.path().join("main.py"),
        "from subcad import part\n\n@part(name='bad')\ndef broken(:\n    pass\n",
    )
    .unwrap();
    let syntax_err = client
        .build_project(&cad_cfg, None)
        .expect_err("syntax error should fail");
    match syntax_err {
        WorkerHostError::Rpc(werr) => {
            assert_eq!(werr.code, "BUILD_ERROR");
            assert_eq!(werr.file.as_deref(), Some("main.py"));
            assert_eq!(werr.line, Some(4));
            assert!(werr.traceback.as_deref().is_some_and(|tb| !tb.is_empty()));
        }
        other => panic!("expected BUILD_ERROR, got {other:?}"),
    }

    fs::write(proj_tmp.path().join("main.py"), main_py_v1).unwrap();
    let recovered = client
        .build_project(&cad_cfg, None)
        .expect("worker should recover after syntax error");
    assert_eq!(recovered.part_count, 1);

    let sd = client
        .shutdown()
        .expect("shutdown should succeed")
        .expect("worker was running");
    println!("Shutdown -> status={}", sd.status);
    assert_eq!(sd.status, "shutting_down");
    assert!(
        !client.endpoint().socket_path.exists(),
        "socket must be removed after shutdown"
    );
    assert!(client.try_ping().unwrap().is_none());
}
