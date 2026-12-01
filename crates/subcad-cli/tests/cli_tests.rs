use serde_json::Value;
use std::fs;
use std::process::{Command, Output};
use subcad_core::config::CadConfig;
use subcad_core::guide::AVAILABLE_TOPICS;
use subcad_core::scene::CommentsFile;
use tempfile::TempDir;

fn subcad_bin() -> &'static str {
    env!("CARGO_BIN_EXE_subcad")
}

fn run_subcad(args: &[&str]) -> Output {
    Command::new(subcad_bin())
        .args(args)
        .output()
        .expect("failed to execute subcad binary")
}

fn parse_stdout_json(output: &Output) -> Value {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let trimmed = stdout.trim();
    assert!(
        !trimmed.is_empty(),
        "expected JSON on stdout, got empty stdout (stderr: {})",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        trimmed.lines().count(),
        1,
        "expected single-line compact JSON, got:\n{trimmed}"
    );
    serde_json::from_str(trimmed).unwrap_or_else(|e| {
        panic!("invalid JSON on stdout: {e}\nstdout:\n{trimmed}");
    })
}

#[test]
fn cli_init_scaffolds_project_and_emits_json() {
    let tmp = TempDir::new().unwrap();
    let proj = tmp.path().join("demo_box");
    let proj_str = proj.to_str().unwrap();

    let out = run_subcad(&["init", proj_str, "--json"]);
    assert_eq!(out.status.code(), Some(0));

    let v = parse_stdout_json(&out);
    assert_eq!(v["ok"], true);
    assert_eq!(v["command"], "init");
    assert!(v["error"].is_null());
    assert_eq!(v["data"]["project_name"], "demo_box");
    let created = v["data"]["created_files"].as_array().unwrap();
    assert!(created.iter().any(|x| x == "cad.toml"));
    assert!(created.iter().any(|x| x == "main.py"));
    assert!(created.iter().any(|x| x == "AGENTS.md"));
    assert!(created.iter().any(|x| x == "CLAUDE.md"));
    assert!(created.iter().any(|x| x == ".gitignore"));
    assert!(created.iter().any(|x| x == ".cad/comments.json"));

    let agents = fs::read(proj.join("AGENTS.md")).unwrap();
    let claude = fs::read(proj.join("CLAUDE.md")).unwrap();
    assert_eq!(agents, claude);

    let cfg = CadConfig::from_project_dir(&proj).unwrap();
    assert_eq!(cfg.project.name, "demo_box");

    let comments = CommentsFile::load(&proj.join(".cad/comments.json")).unwrap();
    assert_eq!(comments.schema_version, 1);
    assert!(comments.comments.is_empty());
}

#[test]
fn cli_init_conflict_exits_1_and_force_overwrites() {
    let tmp = TempDir::new().unwrap();
    let proj = tmp.path().join("reinit_proj");
    let proj_str = proj.to_str().unwrap();

    let first = run_subcad(&["init", proj_str, "--json"]);
    assert_eq!(first.status.code(), Some(0));

    // Modify main.py to ensure conflict does not clobber it.
    fs::write(proj.join("main.py"), "# sentinel\n").unwrap();

    let second = run_subcad(&["init", proj_str]);
    assert_eq!(second.status.code(), Some(1));
    let v = parse_stdout_json(&second);
    assert_eq!(v["ok"], false);
    assert_eq!(v["command"], "init");
    assert!(v["data"].is_null());
    assert_eq!(v["error"]["code"], "INIT_CONFLICT");
    assert_eq!(
        fs::read_to_string(proj.join("main.py")).unwrap(),
        "# sentinel\n"
    );

    let forced = run_subcad(&["init", proj_str, "--force", "--json"]);
    assert_eq!(forced.status.code(), Some(0));
    let vf = parse_stdout_json(&forced);
    assert_eq!(vf["ok"], true);
    assert_eq!(vf["data"]["overwritten"], true);
    assert_ne!(
        fs::read_to_string(proj.join("main.py")).unwrap(),
        "# sentinel\n"
    );
}

#[test]
fn cli_init_invalid_name_exits_2() {
    let tmp = TempDir::new().unwrap();
    for bad in ["", "."] {
        let proj = tmp.path().join("bad_name_proj");
        let out = run_subcad(&["init", proj.to_str().unwrap(), "--name", bad, "--json"]);
        assert_eq!(out.status.code(), Some(2), "for --name {bad:?}");
        let v = parse_stdout_json(&out);
        assert_eq!(v["ok"], false);
        assert_eq!(v["command"], "init");
        assert_eq!(v["error"]["code"], "INVALID_PROJECT_NAME");
    }
}

#[test]
fn cli_guide_overview_and_all_topics() {
    let out = run_subcad(&["guide", "--json"]);
    assert_eq!(out.status.code(), Some(0));
    let v = parse_stdout_json(&out);
    assert_eq!(v["ok"], true);
    assert_eq!(v["command"], "guide");
    assert_eq!(v["data"]["topic"], "overview");

    for topic in AVAILABLE_TOPICS {
        let out_t = run_subcad(&["guide", topic, "--json"]);
        assert_eq!(out_t.status.code(), Some(0));
        let vt = parse_stdout_json(&out_t);
        assert_eq!(vt["ok"], true);
        assert_eq!(vt["data"]["topic"], *topic);
    }
}

#[test]
fn cli_guide_unknown_topic_exits_2() {
    let out = run_subcad(&["guide", "bad_topic", "--json"]);
    assert_eq!(out.status.code(), Some(2));
    let v = parse_stdout_json(&out);
    assert_eq!(v["ok"], false);
    assert_eq!(v["command"], "guide");
    assert_eq!(v["error"]["code"], "UNKNOWN_TOPIC");
    let msg = v["error"]["message"].as_str().unwrap();
    for topic in AVAILABLE_TOPICS {
        assert!(msg.contains(topic));
    }
}

#[test]
fn cli_parse_errors_emit_structured_json_at_exit_2() {
    // Explicit --json flag
    let out1 = run_subcad(&["--bogus", "--json"]);
    assert_eq!(out1.status.code(), Some(2));
    let v1 = parse_stdout_json(&out1);
    assert_eq!(v1["ok"], false);
    assert_eq!(v1["error"]["code"], "CLI_USAGE_ERROR");
    assert!(v1["data"].is_null());

    // Auto-JSON when stdout is piped (non-TTY), even without --json
    let out2 = run_subcad(&["check", "--bogus"]);
    assert_eq!(out2.status.code(), Some(2));
    let v2 = parse_stdout_json(&out2);
    assert_eq!(v2["ok"], false);
    assert_eq!(v2["command"], "check");
    assert_eq!(v2["error"]["code"], "CLI_USAGE_ERROR");
}

#[test]
fn cli_help_and_version_exit_0() {
    let help = run_subcad(&["--help"]);
    assert_eq!(help.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&help.stdout).contains("subcad"));

    let ver = run_subcad(&["--version"]);
    assert_eq!(ver.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&ver.stdout).contains("0.1.0"));
}

#[test]
fn cli_stub_subcommands_parse_flags_and_return_not_implemented() {
    let cases: &[&[&str]] = &[
        &["inspect", "assets/part.step", "--json"],
        &["check", "--sweep-joints", "--sweep-steps", "12", "--json"],
        &[
            "render",
            "--views",
            "iso,top",
            "--section",
            "z=10",
            "--xray",
            "--overlay",
            "dfm",
            "--out",
            "a.png",
            "--json",
        ],
        &["diff", "HEAD~1", "--visual", "--json"],
        &["export", "--format", "3mf", "--out", "out.3mf", "--json"],
        &["open", ".", "--json"],
        &["comments", "list", "--status", "open", "--json"],
        &["comments", "resolve", "1", "--note", "ok", "--json"],
    ];

    for args in cases {
        let out = run_subcad(args);
        assert_eq!(
            out.status.code(),
            Some(1),
            "expected exit 1 for {args:?}, stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let v = parse_stdout_json(&out);
        assert_eq!(v["ok"], false, "for {args:?}");
        assert_eq!(v["error"]["code"], "NOT_IMPLEMENTED", "for {args:?}");
    }
}

#[test]
fn cli_build_missing_cad_toml_exits_1() {
    let tmp = TempDir::new().unwrap();
    let out = run_subcad(&["build", "--dir", tmp.path().to_str().unwrap(), "--json"]);
    assert_eq!(out.status.code(), Some(1));
    let v = parse_stdout_json(&out);
    assert_eq!(v["ok"], false);
    assert_eq!(v["command"], "build");
    assert_eq!(v["error"]["code"], "CONFIG_ERROR");
    assert_eq!(v["error"]["file"], "cad.toml");
}

#[test]
fn cli_build_malformed_and_invalid_cad_toml_exits_2() {
    let tmp = TempDir::new().unwrap();
    let proj = tmp.path().join("bad_toml");
    fs::create_dir_all(&proj).unwrap();
    fs::write(proj.join("cad.toml"), "[printer\nbed = [1, 2\n").unwrap();

    let out = run_subcad(&["build", "--dir", proj.to_str().unwrap(), "--json"]);
    assert_eq!(out.status.code(), Some(2));
    let v = parse_stdout_json(&out);
    assert_eq!(v["ok"], false);
    assert_eq!(v["command"], "build");
    assert_eq!(v["error"]["code"], "CONFIG_ERROR");
    assert_eq!(v["error"]["file"], "cad.toml");
    assert!(v["error"]["line"].is_u64());

    fs::write(
        proj.join("cad.toml"),
        "[project]\nname = \"bad\"\n[sandbox]\ncpu_timeout_secs = 0\n",
    )
    .unwrap();
    let out2 = run_subcad(&["build", "--dir", proj.to_str().unwrap(), "--json"]);
    assert_eq!(out2.status.code(), Some(2));
    let v2 = parse_stdout_json(&out2);
    assert_eq!(v2["ok"], false);
    assert_eq!(v2["error"]["code"], "CONFIG_ERROR");
}

#[test]
fn cli_build_missing_entry_exits_1() {
    let tmp = TempDir::new().unwrap();
    let proj = tmp.path().join("missing_entry");
    fs::create_dir_all(&proj).unwrap();
    fs::write(
        proj.join("cad.toml"),
        "[project]\nname = \"missing_entry\"\nentry = \"missing.py\"\n",
    )
    .unwrap();

    let out = run_subcad(&["build", "--dir", proj.to_str().unwrap(), "--json"]);
    assert_eq!(out.status.code(), Some(1));
    let v = parse_stdout_json(&out);
    assert_eq!(v["ok"], false);
    assert_eq!(v["command"], "build");
    assert_eq!(v["error"]["code"], "NOT_FOUND");
    assert_eq!(v["error"]["file"], "missing.py");
}

#[test]
fn cli_build_invalid_dir_and_unknown_flag_exit_2() {
    let tmp = TempDir::new().unwrap();
    let nonexistent = tmp.path().join("no_such_dir");
    let out_missing = run_subcad(&["build", "--dir", nonexistent.to_str().unwrap(), "--json"]);
    assert_eq!(out_missing.status.code(), Some(2));
    let v_missing = parse_stdout_json(&out_missing);
    assert_eq!(v_missing["error"]["code"], "NOT_FOUND");

    let file_path = tmp.path().join("not_a_dir.txt");
    fs::write(&file_path, "hi").unwrap();
    let out_file = run_subcad(&["build", "--dir", file_path.to_str().unwrap(), "--json"]);
    assert_eq!(out_file.status.code(), Some(2));
    let v_file = parse_stdout_json(&out_file);
    assert_eq!(v_file["error"]["code"], "INVALID_TARGET");

    let out_flag = run_subcad(&["build", "--unknown-flag", "--json"]);
    assert_eq!(out_flag.status.code(), Some(2));
    let v_flag = parse_stdout_json(&out_flag);
    assert_eq!(v_flag["command"], "build");
    assert_eq!(v_flag["error"]["code"], "CLI_USAGE_ERROR");
}

#[test]
fn cli_build_invalid_uv_env_exits_1() {
    let tmp = TempDir::new().unwrap();
    let proj = tmp.path().join("uv_fail_proj");
    let init_out = run_subcad(&["init", proj.to_str().unwrap(), "--json"]);
    assert_eq!(init_out.status.code(), Some(0));

    let out = Command::new(subcad_bin())
        .args(["build", "--dir", proj.to_str().unwrap(), "--json"])
        .env("SUBCAD_UV_BIN", "/nonexistent/subcad_missing_uv_bin")
        .env("SUBCAD_DATA_DIR", tmp.path().join("empty_data_dir"))
        .output()
        .expect("failed to execute subcad binary");
    assert_eq!(out.status.code(), Some(1));
    let v = parse_stdout_json(&out);
    assert_eq!(v["ok"], false);
    assert_eq!(v["command"], "build");
    assert_eq!(v["error"]["code"], "WORKER_ERROR");
}
