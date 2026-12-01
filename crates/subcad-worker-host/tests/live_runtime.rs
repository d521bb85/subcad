//! Live end-to-end verification of `uv` provisioning and warm `subcad_worker.server`
//! communication. Marked `#[ignore]` so offline `cargo test --workspace` remains fast
//! and deterministic; run explicitly with:
//! `cargo test -p subcad-worker-host --test live_runtime -- --ignored --nocapture`

use std::time::Duration;
use subcad_core::CadConfig;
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

    let cad_cfg = CadConfig::default_for_project("live_probe");
    let build_err = client
        .build_project(&cad_cfg, None)
        .expect_err("M1.2 build must return NOT_IMPLEMENTED");
    println!("Build response -> {build_err:?}");
    match build_err {
        WorkerHostError::Rpc(werr) => {
            assert_eq!(werr.code, "NOT_IMPLEMENTED");
        }
        other => panic!("expected WorkerHostError::Rpc(NOT_IMPLEMENTED), got {other:?}"),
    }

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
