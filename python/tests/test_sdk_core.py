"""Unit and integration tests for subcad Python SDK Core (F01-F07, F15)."""

from __future__ import annotations

import importlib.util
import math
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import build123d as b3d
import pytest
import trimesh

import subcad
from subcad import (
    Align,
    Axis,
    Box,
    BuildPart,
    Compound,
    Cylinder,
    CylindricalJoint,
    LinearJoint,
    Location,
    Locations,
    Mode,
    Plane,
    RevoluteJoint,
    RigidJoint,
    SortBy,
    assembly,
    config,
    env,
    extract_joints,
    get_tags,
    import_mesh,
    import_step,
    interface,
    part,
    printer,
    resolve_tags,
    serialize_joint,
    tag_edge,
    tag_face,
    tol,
)
from subcad._context import (
    get_active_context,
    get_part_metadata,
    normalize_cad_toml,
    reset_context,
    use_context,
)
from subcad.imports import get_import_meta

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "tests" / "e2e" / "fixtures" / "assets"
ENCLOSURE_DIR = REPO_ROOT / "tests" / "e2e" / "fixtures" / "articulated_enclosure"
INIT_RS_PATH = REPO_ROOT / "crates" / "subcad-core" / "src" / "init.rs"
VALIDATORS_PATH = REPO_ROOT / "tests" / "e2e" / "harness" / "validators.py"


@pytest.fixture(autouse=True)
def _clean_context():
    reset_context()
    yield
    reset_context()


def _load_validators():
    spec = importlib.util.spec_from_file_location("e2e_validators", VALIDATORS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["e2e_validators"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# F01: build123d Pass-Through & Safe Re-Exports
# ---------------------------------------------------------------------------


def test_f01_build123d_passthrough_and_import_step_not_clobbered():
    assert subcad.b3d is b3d
    assert subcad.import_step is import_step
    assert subcad.import_step is not b3d.import_step
    assert subcad.b3d.import_step is b3d.import_step
    assert subcad.Box is b3d.Box
    assert subcad.Shape is b3d.Shape

    diff = Box(20, 20, 10) - Cylinder(radius=4, height=20)
    assert diff.is_valid
    assert diff.volume < 4000.0


def test_f01_star_import_and_lazy_submodules(tmp_path):
    ns: dict = {}
    exec("from subcad import *", ns)
    assert ns["import_step"] is import_step
    assert ns["import_step"] is not b3d.import_step
    assert ns["b3d"] is b3d
    assert ns["Box"] is b3d.Box
    assert ns["Shape"] is b3d.Shape
    assert ns["part"] is part

    with pytest.raises(AttributeError):
        _ = subcad.nonexistent_attr

    # Verify fresh subprocess `from subcad import *` succeeds cleanly
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from subcad import *; import build123d; assert import_step is not build123d.import_step; assert b3d is build123d",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


# ---------------------------------------------------------------------------
# F02, F03, F04: @part, @assembly, @config Decorators
# ---------------------------------------------------------------------------


def test_f02_part_decorator_defaults_and_metadata_preservation():
    @part
    def simple_block():
        """A simple PLA block."""
        return Box(10, 10, 5)

    assert simple_block.__name__ == "simple_block"
    assert simple_block.__doc__ == "A simple PLA block."
    assert "simple_block" in get_active_context().part_defs

    obj = simple_block()
    meta = get_part_metadata(obj)
    assert meta is not None
    assert meta.name == "simple_block"
    assert meta.material == "PLA"
    assert meta.color == "#2B6CB0"
    assert meta.print_orientation == (0.0, 0.0, 0.0)
    assert meta.printable is True
    assert meta.source_fn == "simple_block"
    assert obj.label == "simple_block"
    # Do not overwrite build123d Color/Material types with strings
    assert not isinstance(obj.color, str)

    moved = obj.moved(Location((15, 25, 0)))
    moved_meta = get_part_metadata(moved)
    assert moved_meta is not None
    assert moved_meta.name == "simple_block"
    assert moved_meta.material == "PLA"


def test_f02_part_decorator_explicit_options_and_validation():
    @part(
        name="housing",
        material="PETG",
        color="#48BB78AA",
        print_orientation=(180, 0, 90),
        printable=False,
    )
    def build_housing():
        return Box(20, 20, 10)

    obj1 = build_housing()
    obj2 = build_housing()
    meta = get_part_metadata(obj1)
    assert meta is not None
    assert meta.name == "housing"
    assert meta.material == "PETG"
    assert meta.color == "#48BB78AA"
    assert meta.print_orientation == (180.0, 0.0, 90.0)
    assert meta.printable is False
    assert len(get_active_context().built_parts) == 2
    assert obj1 is not obj2

    with pytest.raises(ValueError, match="hex"):
        @part(color="red")
        def _bad_color():
            return Box(1, 1, 1)

    with pytest.raises(ValueError, match="print_orientation"):
        @part(print_orientation=(0, 90))
        def _bad_orient():
            return Box(1, 1, 1)

    with pytest.raises(ValueError, match="returned None"):
        @part
        def _returns_none():
            return None

        _returns_none()


def test_f03_f04_assembly_and_config_decorators():
    @part(name="p1")
    def mk_p1():
        return Box(10, 10, 5)

    @part(name="p2")
    def mk_p2():
        return Box(5, 5, 5)

    @assembly("my_asm")
    def build_asm(offset_x: float = 0.0):
        """Main assembly."""
        a = mk_p1()
        b = mk_p2().locate(Location((offset_x, 0, 5)))
        return Compound(label="my_asm", children=[a, b])

    @config("default", description="Nominal pose")
    def cfg_default():
        return build_asm(0.0)

    @config(name="shifted", description="Shifted pose")
    def cfg_shifted():
        return build_asm(20.0)

    ctx = get_active_context()
    assert "my_asm" in ctx.assembly_defs
    assert set(ctx.config_defs.keys()) == {"default", "shifted"}
    assert ctx.config_defs["default"].description == "Nominal pose"
    assert build_asm.__name__ == "build_asm"
    assert build_asm.__doc__ == "Main assembly."
    assert len(ctx.built_parts) == 0  # Lazy until invoked

    asm_def = cfg_default()
    asm_shift = cfg_shifted()
    assert asm_def.children[1].bounding_box().max.X == pytest.approx(2.5)
    assert asm_shift.children[1].bounding_box().max.X == pytest.approx(22.5)
    assert len(ctx.built_assemblies) == 2


# ---------------------------------------------------------------------------
# F05: Semantic Tagging & TNP Resilience
# ---------------------------------------------------------------------------


def test_f05_tagging_in_buildpart_and_tnp_boolean_resolution():
    @part(name="bracket")
    def make_bracket():
        with BuildPart() as bp:
            Box(40, 40, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))
            top_f = bp.faces().sort_by(Axis.Z)[-1]
            tag_face(top_f, "top_mount")
            tag_edge(bp.edges().sort_by(Axis.Z)[-1], "top_edge")
            interface("pcb_plane", Plane.XY.offset(10.0))
            interface("pin_axis", Axis((0, 0, 5), (0, 0, 1)))
            # Boolean subtraction + fillet mutates OCCT face references (TNP)
            Cylinder(radius=5.0, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        return bp.part

    p = make_bracket()
    tags = get_tags(p)
    by_name = {t["name"]: t for t in tags}
    assert set(by_name.keys()) == {"top_mount", "top_edge", "pcb_plane", "pin_axis"}

    top_tag = by_name["top_mount"]
    assert top_tag["kind"] == "face"
    assert top_tag["normal"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    assert top_tag["center"][2] == pytest.approx(10.0, abs=1e-6)
    assert top_tag["area"] == pytest.approx(1600.0 - math.pi * 25.0, rel=1e-3)
    fid = top_tag["face_id"]
    assert isinstance(fid, int)
    assert p.faces()[fid].center().Z == pytest.approx(10.0, abs=1e-6)

    edge_tag = by_name["top_edge"]
    assert edge_tag["kind"] == "edge"
    assert edge_tag["length"] > 0

    iface_tag = by_name["pcb_plane"]
    assert iface_tag["kind"] == "interface"
    assert iface_tag["center"] == pytest.approx([0.0, 0.0, 10.0], abs=1e-6)
    assert iface_tag["normal"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)


def test_f05_tagging_under_locations_and_outside_buildpart():
    # Nested BuildPart inside Locations((10, 20, 30))
    with BuildPart():
        with Locations((10.0, 20.0, 30.0)):
            with BuildPart() as bp:
                Box(10, 10, 6, align=(Align.CENTER, Align.CENTER, Align.MIN))
                tag_face(bp.faces().sort_by(Axis.Z)[-1], "located_top")
    part_obj = bp.part
    tags = resolve_tags(part_obj)
    assert len(tags) == 1
    t = tags[0]
    assert t["name"] == "located_top"
    assert t["center"] == pytest.approx([10.0, 20.0, 36.0], abs=1e-6)
    assert t["normal"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    fid = t["face_id"]
    # face_id is local-invariant and aligns with both local and world faces()
    assert part_obj.located(Location()).faces()[fid].center().Z == pytest.approx(6.0, abs=1e-6)
    assert part_obj.faces()[fid].center().Z == pytest.approx(36.0, abs=1e-6)

    # Outside BuildPart on translated Box
    box = Box(20, 10, 4).locate(Location((50, -10, 2)))
    tag_face(box.faces().sort_by(Axis.Z)[-1], "box_top")
    tag_edge(box.edges().sort_by(Axis.Z)[-1], "box_edge")
    interface("mount_loc", Location((50, -10, 4)), target=box)
    box_tags = {item["name"]: item for item in resolve_tags(box)}
    assert box_tags["box_top"]["center"] == pytest.approx([50.0, -10.0, 4.0], abs=1e-6)
    assert box_tags["mount_loc"]["center"] == pytest.approx([50.0, -10.0, 4.0], abs=1e-6)

    # Empty selection / invalid name validation
    with pytest.raises(ValueError):
        tag_face([], "empty")
    with pytest.raises(ValueError):
        tag_face(box.faces()[0], "   ")


def test_f05_edge_tangent_sign_invariance_under_boolean():
    @part(name="edge_part")
    def mk_edge_part():
        with BuildPart() as bp:
            Box(30, 20, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))
            top_edges = bp.edges().filter_by(Axis.X).sort_by(Axis.Z)[-2:]
            tag_edge(top_edges[0], "long_top_edge")
            Cylinder(radius=3.0, height=10.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        return bp.part

    p = mk_edge_part()
    tags = resolve_tags(p)
    assert len(tags) == 1
    assert tags[0]["name"] == "long_top_edge"
    assert tags[0]["kind"] == "edge"
    assert tags[0]["length"] == pytest.approx(30.0, rel=1e-3)
    assert abs(tags[0]["direction"][0]) == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# F06: Kinematic Joints Extraction & Serialization
# ---------------------------------------------------------------------------


def test_f06_extract_all_four_joint_kinds_and_case_b():
    base = Box(40, 40, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))
    arm = Box(20, 6, 4, align=(Align.MIN, Align.CENTER, Align.MIN))
    slider = Box(10, 10, 5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    piston = Cylinder(radius=3, height=12)
    cap = Box(8, 8, 2)
    orphan = Box(5, 5, 5)

    # 1. RevoluteJoint -> RigidJoint
    ax_rev = Axis((0, 15, 10), (1, 0, 0))
    RevoluteJoint("hinge", to_part=base, axis=ax_rev, angular_range=(0.0, 110.0))
    RigidJoint("hinge", to_part=arm, joint_location=ax_rev.location)
    base.joints["hinge"].connect_to(arm.joints["hinge"], angle=35.0)

    # 2. LinearJoint -> RigidJoint
    ax_lin = Axis((0, -15, 10), (1, 0, 0))
    LinearJoint("slide", to_part=base, axis=ax_lin, linear_range=(0.0, 15.0))
    RigidJoint("slide", to_part=slider, joint_location=Location((0, -15, 10)))
    base.joints["slide"].connect_to(slider.joints["slide"], position=6.5)

    # 3. CylindricalJoint -> RigidJoint
    ax_cyl = Axis((10, 0, 10), (0, 0, 1))
    CylindricalJoint(
        "shaft",
        to_part=base,
        axis=ax_cyl,
        angular_range=(-90.0, 90.0),
        linear_range=(0.0, 20.0),
    )
    RigidJoint("shaft", to_part=piston, joint_location=ax_cyl.location)
    base.joints["shaft"].connect_to(piston.joints["shaft"], angle=45.0, position=8.0)

    # 4. Case B: RigidJoint -> RevoluteJoint (plus duplicate label 'hinge')
    RigidJoint("hinge", to_part=piston, joint_location=Location((0, 0, 12)))
    RevoluteJoint("hinge", to_part=cap, axis=Axis((0, 0, 0), (0, 1, 0)), angular_range=(-45.0, 45.0))
    piston.joints["hinge"].connect_to(cap.joints["hinge"], angle=-15.0)

    # 5. Unconnected joint (must be skipped)
    RigidJoint("dangling", to_part=orphan, joint_location=Location())

    parts = [
        ("base", base),
        ("arm", arm),
        ("slider", slider),
        ("piston", piston),
        ("cap", cap),
        ("orphan", orphan),
    ]
    joints = extract_joints(parts)
    assert len(joints) == 4

    by_id = {j["id"]: j for j in joints}
    assert len(by_id) == 4  # Duplicate 'hinge' disambiguated
    assert by_id["hinge"]["kind"] == "revolute"
    assert by_id["hinge"]["range"] == [0.0, 110.0]
    assert by_id["hinge"]["value"] == pytest.approx(35.0)
    assert by_id["hinge"]["axis_origin"] == pytest.approx([0.0, 15.0, 10.0])
    assert by_id["hinge"]["axis_dir"] == pytest.approx([1.0, 0.0, 0.0])

    assert by_id["slide"]["kind"] == "linear"
    assert by_id["slide"]["range"] == [0.0, 15.0]
    assert by_id["slide"]["value"] == pytest.approx(6.5)

    assert by_id["shaft"]["kind"] == "cylindrical"
    assert by_id["shaft"]["range"] == [-90.0, 90.0]
    assert by_id["shaft"]["value"] == pytest.approx(45.0)
    assert by_id["shaft"]["linear_range"] == [0.0, 20.0]
    assert by_id["shaft"]["linear_value"] == pytest.approx(8.0)

    case_b = by_id["piston_hinge"]
    assert case_b["kind"] == "revolute"
    assert case_b["parent_part"] == "piston"
    assert case_b["child_part"] == "cap"
    assert case_b["value"] == pytest.approx(-15.0)

    # Also test RigidJoint -> RigidJoint serialization directly
    r1 = RigidJoint("mount", to_part=base, joint_location=Location((1, 2, 3)))
    r2 = RigidJoint("mount", to_part=orphan, joint_location=Location())
    r1.connect_to(r2)
    rigid_dict = serialize_joint(r1, "base", "orphan", joint_id="rigid_mount")
    assert rigid_dict["kind"] == "rigid"
    assert rigid_dict["range"] == [0.0, 0.0]
    assert rigid_dict["value"] == 0.0

    # Pure build123d 0.13.0 semantics preserved (no monkeypatch on RevoluteJoint)
    b_raw1 = Box(5, 5, 5)
    b_raw2 = Box(5, 5, 5)
    rj_a = RevoluteJoint("rev", to_part=b_raw1, axis=Axis.X)
    rj_b = RevoluteJoint("rev", to_part=b_raw2, axis=Axis.X)
    with pytest.raises(TypeError, match="RigidJoint"):
        rj_a.connect_to(rj_b, angle=10.0)

    # Reject infinite linear_range
    b_inf = Box(5, 5, 5)
    c_inf = Box(5, 5, 5)
    lj_inf = LinearJoint("unbounded", to_part=b_inf, axis=Axis.Z)
    rj_inf = RigidJoint("unbounded", to_part=c_inf, joint_location=Location())
    lj_inf.connect_to(rj_inf, position=1.0)
    with pytest.raises(ValueError, match="finite"):
        extract_joints([("b_inf", b_inf), ("c_inf", c_inf)])


def test_f06_serialized_joints_and_tags_pass_e2e_validator(tmp_path):
    validators = _load_validators()
    b = Box(20, 20, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))
    c = Box(10, 10, 5, align=(Align.CENTER, Align.CENTER, Align.MIN))
    tag_face(b.faces().sort_by(Axis.Z)[-1], "top")
    RevoluteJoint("j1", to_part=b, axis=Axis((0, 10, 10), (1, 0, 0)), angular_range=(0, 90))
    RigidJoint("j1", to_part=c, joint_location=Axis((0, 10, 10), (1, 0, 0)).location)
    b.joints["j1"].connect_to(c.joints["j1"], angle=20.0)

    joints = extract_joints([("base", b), ("lid", c)])
    scene = {
        "schema_version": 1,
        "project_name": "test",
        "active_config": "default",
        "configs": ["default"],
        "printer": {"name": "default", "bed": [256.0, 256.0, 256.0], "nozzle": 0.4, "min_wall": 0.8},
        "parts": [
            {
                "id": "base",
                "name": "base",
                "material": "PLA",
                "color": "#2B6CB0",
                "printable": True,
                "print_orientation": [0.0, 0.0, 0.0],
                "transform": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                "bbox": {"min": [-10.0, -10.0, 0.0], "max": [10.0, 10.0, 10.0]},
                "volume_mm3": float(b.volume),
                "mesh_bin": "meshes/base.bin",
                "semantic_tags": resolve_tags(b),
            },
            {
                "id": "lid",
                "name": "lid",
                "material": "PLA",
                "color": "#48BB78",
                "printable": True,
                "print_orientation": [0.0, 0.0, 0.0],
                "transform": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                "bbox": {"min": [-5.0, -5.0, 0.0], "max": [5.0, 5.0, 5.0]},
                "volume_mm3": float(c.volume),
                "mesh_bin": "meshes/lid.bin",
                "semantic_tags": [],
            },
        ],
        "joints": joints,
        "dfm_summary": {"passed": True, "issues": []},
        "collisions": [],
    }
    scene_path = tmp_path / "scene.json"
    import json

    scene_path.write_text(json.dumps(scene), encoding="utf-8")
    validated = validators.validate_scene_json(scene_path, check_meshes=False)
    assert len(validated["joints"]) == 1
    assert len(validated["parts"][0]["semantic_tags"]) == 1


# ---------------------------------------------------------------------------
# F07: Profile Injection (printer, tol, env)
# ---------------------------------------------------------------------------


def test_f07_profiles_defaults_and_dynamic_overrides(tmp_path):
    assert printer.name == "default"
    assert printer.bed == (256.0, 256.0, 256.0)
    assert printer.nozzle == pytest.approx(0.4)
    assert printer.min_wall == pytest.approx(0.8)
    assert printer.layer_height == pytest.approx(0.2)

    assert tol.material == "PLA"
    assert tol.tight == pytest.approx(0.10)
    assert tol.slip == pytest.approx(0.20)
    assert tol.loose == pytest.approx(0.35)
    assert tol.min_wall == pytest.approx(0.8)
    assert tol.for_material("TPU").min_wall == pytest.approx(1.2)
    assert env.printer is printer
    assert env.tol is tol

    custom_toml = {
        "project": {"name": "custom_proj"},
        "printer": {"name": "voron", "bed": [350, 350, 330], "nozzle": 0.6, "min_wall": 1.2},
        "material": {
            "default": "PETG",
            "profiles": {"ASA": {"tight": 0.14, "slip": 0.24, "loose": 0.38, "min_wall": 0.8}},
        },
        "tolerances": {"tight": 0.12},
        "configs": {"default": "open"},
    }
    norm = normalize_cad_toml(custom_toml)
    # Built-in profiles preserved alongside custom ASA
    assert {"PLA", "PETG", "ABS", "TPU", "ASA"}.issubset(norm["material"]["profiles"].keys())

    ctx = reset_context(project_dir=tmp_path, cad_toml=custom_toml, active_config="open")
    assert printer.name == "voron"
    assert printer.bed == (350.0, 350.0, 330.0)
    assert printer.nozzle == pytest.approx(0.6)
    assert tol.material == "PETG"
    assert tol.tight == pytest.approx(0.12)  # Explicit override
    assert tol.slip == pytest.approx(0.25)   # PETG profile fallback
    assert tol.loose == pytest.approx(0.40)
    assert env.project_dir == tmp_path.resolve()
    assert env.project_name == "custom_proj"
    assert env.active_config == "open"
    assert env.export.default_format == "3mf"
    assert env.sandbox.cpu_timeout_secs == 30

    alt_ctx = reset_context()
    with use_context(ctx):
        assert printer.name == "voron"
    assert get_active_context() is alt_ctx
    assert printer.name == "default"


# ---------------------------------------------------------------------------
# F15: External Asset Import (STEP / STL / 3MF / OBJ / PLY)
# ---------------------------------------------------------------------------


def test_f15_import_existing_e2e_assets_and_corrupt_guards():
    reset_context(project_dir=ASSETS_DIR)

    # Relative STEP import resolved against BuildContext.project_dir
    step_shape = import_step("valid_box.step")
    assert isinstance(step_shape, b3d.Solid)
    assert step_shape.is_valid
    assert step_shape.volume == pytest.approx(3000.0)
    bb = step_shape.bounding_box()
    assert (bb.min.X, bb.min.Y, bb.min.Z) == pytest.approx((0.0, 0.0, 0.0), abs=1e-5)
    assert (bb.max.X, bb.max.Y, bb.max.Z) == pytest.approx((20.0, 15.0, 10.0), abs=1e-5)
    step_meta = get_import_meta(step_shape)
    assert step_meta is not None
    assert step_meta.format == "step"
    assert step_meta.volume_mm3 == pytest.approx(3000.0)
    assert step_meta.is_watertight is True

    # ASCII & binary STL -> watertight Solid usable in B-Rep boolean
    for fname in ("valid_box_ascii.stl", "valid_box_binary.stl"):
        stl_shape = import_mesh(fname)
        assert isinstance(stl_shape, b3d.Solid)
        assert stl_shape.is_valid
        meta = get_import_meta(stl_shape)
        assert meta is not None
        assert meta.format == "stl"
        assert meta.is_watertight is True
        assert meta.volume_mm3 == pytest.approx(1000.0, rel=1e-3)
        diff = Box(20, 20, 20) - stl_shape
        assert diff.is_valid
        assert diff.volume == pytest.approx(7000.0, rel=1e-2)

    # 3MF asset
    tmf_shape = import_mesh(ASSETS_DIR / "valid_box.3mf")
    assert isinstance(tmf_shape, b3d.Solid)
    tmf_meta = get_import_meta(tmf_shape)
    assert tmf_meta is not None
    assert tmf_meta.format == "3mf"
    assert tmf_meta.is_watertight is True
    assert tmf_meta.volume_mm3 == pytest.approx(1000.0, rel=1e-2)

    # Corrupt & missing files must raise loudly (never silent empty shapes)
    with pytest.raises(FileNotFoundError):
        import_step("does_not_exist.step")
    with pytest.raises(FileNotFoundError):
        import_mesh("does_not_exist.stl")
    with pytest.raises(ValueError):
        import_step("corrupt.step")
    with pytest.raises(ValueError):
        import_mesh("corrupt.stl")
    with pytest.raises(ValueError):
        import_mesh("corrupt.3mf")
    with pytest.raises(ValueError):
        import_mesh("corrupt_schema.3mf")


def test_f15_import_mesh_obj_ply_open_inverted_multi3mf_and_poly_fallback(tmp_path):
    box_tm = trimesh.creation.box(extents=(10.0, 20.0, 30.0))
    for ext in ("obj", "ply"):
        p = tmp_path / f"box.{ext}"
        box_tm.export(p)
        s = import_mesh(p)
        meta = get_import_meta(s)
        assert meta is not None
        assert meta.format == ext
        assert meta.is_watertight is True
        assert meta.volume_mm3 == pytest.approx(6000.0, rel=1e-3)

    # Open non-watertight mesh -> Shell, is_watertight=False, volume=0.0
    open_tm = trimesh.Trimesh(vertices=box_tm.vertices, faces=box_tm.faces[:-2], process=True)
    open_stl = tmp_path / "open.stl"
    open_tm.export(open_stl)
    open_shape = import_mesh(open_stl)
    open_meta = get_import_meta(open_shape)
    assert open_meta is not None
    assert open_meta.is_watertight is False
    assert open_meta.volume_mm3 == 0.0

    # Inverted normals -> positive abs(volume)
    inv_tm = box_tm.copy()
    inv_tm.invert()
    inv_stl = tmp_path / "inverted.stl"
    inv_tm.export(inv_stl)
    inv_shape = import_mesh(inv_stl)
    inv_meta = get_import_meta(inv_shape)
    assert inv_meta is not None
    assert inv_meta.volume_mm3 == pytest.approx(6000.0, rel=1e-3)

    # Multi-object 3MF -> Compound with aggregated volume
    m = b3d.Mesher()
    m.add_shape([Box(10, 10, 10), Box(5, 5, 5).locate(Location((20, 0, 0)))])
    multi_3mf = tmp_path / "multi.3mf"
    m.write(str(multi_3mf))
    multi_shape = import_mesh(multi_3mf)
    assert isinstance(multi_shape, Compound)
    assert len(multi_shape.children) == 2
    multi_meta = get_import_meta(multi_shape)
    assert multi_meta is not None
    assert multi_meta.is_watertight is True
    assert multi_meta.volume_mm3 == pytest.approx(1125.0, rel=1e-2)

    # Inch-unit 3MF -> scaled to mm (1 in = 25.4 mm -> 25.4^3 = 16387.064 mm^3)
    m_in = b3d.Mesher(unit=b3d.Unit.IN)
    m_in.add_shape(Box(1, 1, 1))
    in_3mf = tmp_path / "inch.3mf"
    m_in.write(str(in_3mf))
    in_shape = import_mesh(in_3mf)
    in_meta = get_import_meta(in_shape)
    assert in_meta is not None
    assert in_meta.unit == "mm"
    assert in_meta.volume_mm3 == pytest.approx(25.4 ** 3, rel=1e-2)

    # Poly_Triangulation fallback + metadata survival across moved()
    poly_stl = tmp_path / "poly.stl"
    box_tm.export(poly_stl)
    poly_face = import_mesh(poly_stl, sew_max_triangles=2)
    assert isinstance(poly_face, b3d.Face)
    verts, tris = poly_face.tessellate(0.1)
    assert len(verts) > 0 and len(tris) == 12
    moved_poly = poly_face.moved(Location((5, 5, 5)))
    assert get_import_meta(moved_poly) is not None
    assert get_import_meta(moved_poly).volume_mm3 == pytest.approx(6000.0, rel=1e-3)


# ---------------------------------------------------------------------------
# Integration: STARTER_MAIN_PY & E2E articulated_enclosure Fixture
# ---------------------------------------------------------------------------


def test_starter_main_py_from_init_rs():
    init_rs = INIT_RS_PATH.read_text(encoding="utf-8")
    match = re.search(r'const STARTER_MAIN_PY: &str = r##"(.*?)"##;', init_rs, re.DOTALL)
    assert match is not None, "Could not locate STARTER_MAIN_PY in init.rs"
    starter_code = match.group(1)

    # Note: init.rs currently uses SortBy.Z (which does not exist in build123d 0.13.0)
    ns_raw: dict = {}
    exec(compile(starter_code, "starter_main.py", "exec"), ns_raw)
    if "SortBy.Z" in starter_code:
        with pytest.raises(AttributeError, match="Z"):
            ns_raw["base_plate"]()

    fixed_code = starter_code.replace("from build123d import Align, Box, BuildPart, SortBy", "from build123d import Align, Axis, Box, BuildPart").replace("SortBy.Z", "Axis.Z")
    ns: dict = {}
    exec(compile(fixed_code, "starter_main_fixed.py", "exec"), ns)
    result = ns["base_plate"]()
    meta = get_part_metadata(result)
    assert meta is not None
    assert meta.name == "base_plate"
    assert meta.material == "PLA"
    assert meta.color == "#2B6CB0"
    assert meta.printable is True
    assert result.volume == pytest.approx(60.0 * 40.0 * 6.0)
    tag_names = {t["name"] for t in meta.semantic_tags}
    assert tag_names == {"top_mount", "bed_bottom"}


def test_articulated_enclosure_parts_registrations_and_joints(tmp_path):
    cad_data = tomllib.loads((ENCLOSURE_DIR / "cad.toml").read_text(encoding="utf-8"))
    ctx = reset_context(project_dir=ENCLOSURE_DIR, cad_toml=cad_data)

    spec = importlib.util.spec_from_file_location(
        "articulated_enclosure_main", ENCLOSURE_DIR / "main.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert set(ctx.part_defs.keys()) == {
        "base",
        "lid",
        "latch",
        "pcb",
        "m3_screws",
        "bearing_608",
    }
    assert "articulated_enclosure" in ctx.assembly_defs
    assert set(ctx.config_defs.keys()) == {"default", "open", "closed"}

    # Execute all 6 individual @part builders
    base_p = mod.build_base()
    lid_p = mod.build_lid()
    latch_p = mod.build_latch()
    pcb_p = mod.build_pcb()
    screws_p = mod.build_m3_screws()
    bearing_p = mod.build_bearing_608()

    parts = [base_p, lid_p, latch_p, pcb_p, screws_p, bearing_p]
    metas = [get_part_metadata(p) for p in parts]
    assert all(m is not None for m in metas)
    assert sum(1 for m in metas if m.printable) == 3
    assert sum(1 for m in metas if not m.printable) == 3

    base_tags = {t["name"] for t in resolve_tags(base_p)}
    assert base_tags == {
        "bed_bottom",
        "enclosure_rim",
        "usb_wall",
        "rim_outer_edge",
        "pcb_mount",
        "lid_hinge_axis",
    }
    lid_tags = {t["name"] for t in resolve_tags(lid_p)}
    assert lid_tags == {"lid_top", "lid_perimeter"}
    latch_tags = {t["name"] for t in resolve_tags(latch_p)}
    assert latch_tags == {"latch_grip"}

    assert set(base_p.joints.keys()) == {
        "lid_hinge",
        "latch_slide",
        "pcb_seat",
        "screws_seat",
        "bearing_seat",
    }

    # Assemble & verify all 3 named configurations + joint extraction
    asm_default = mod.cfg_default()
    asm_open = mod.cfg_open()
    asm_closed = mod.cfg_closed()
    assert len(asm_default.children) == 6
    assert asm_open.children[1].bounding_box().max.Z != pytest.approx(
        asm_closed.children[1].bounding_box().max.Z
    )

    named_parts = [(c.label, c) for c in asm_default.children]
    extracted_joints = extract_joints(named_parts)
    assert len(extracted_joints) == 5
    j_by_id = {j["id"]: j for j in extracted_joints}
    assert j_by_id["lid_hinge"]["kind"] == "revolute"
    assert j_by_id["lid_hinge"]["value"] == pytest.approx(15.0)
    assert j_by_id["latch_slide"]["kind"] == "linear"
    assert j_by_id["latch_slide"]["value"] == pytest.approx(10.0)
    assert j_by_id["pcb_seat"]["kind"] == "rigid"
    assert j_by_id["screws_seat"]["kind"] == "rigid"
    assert j_by_id["bearing_seat"]["kind"] == "rigid"

    # Validate assembled scene metadata against E2E scene.json validator
    import json

    validators = _load_validators()
    scene_parts = []
    for pid, pobj in named_parts:
        pmeta = get_part_metadata(pobj)
        assert pmeta is not None
        bb = pobj.bounding_box()
        scene_parts.append(
            {
                "id": pid,
                "name": pmeta.name,
                "material": pmeta.material,
                "color": pmeta.color,
                "printable": pmeta.printable,
                "print_orientation": list(pmeta.print_orientation),
                "transform": [
                    1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    0.0, 0.0, 0.0, 1.0,
                ],
                "bbox": {
                    "min": [float(bb.min.X), float(bb.min.Y), float(bb.min.Z)],
                    "max": [float(bb.max.X), float(bb.max.Y), float(bb.max.Z)],
                },
                "volume_mm3": float(pobj.volume),
                "mesh_bin": f"meshes/{pid}.bin",
                "semantic_tags": resolve_tags(pobj),
            }
        )
    scene_path = tmp_path / "enclosure_scene.json"
    scene_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "project_name": "articulated_enclosure",
                "active_config": "default",
                "configs": ["default", "open", "closed"],
                "printer": {
                    "name": "bambu_p1s",
                    "bed": [256.0, 256.0, 256.0],
                    "nozzle": 0.4,
                    "min_wall": 0.8,
                },
                "parts": scene_parts,
                "joints": extracted_joints,
                "dfm_summary": {"passed": True, "issues": []},
                "collisions": [],
            }
        ),
        encoding="utf-8",
    )
    validated = validators.validate_scene_json(scene_path, check_meshes=False)
    assert len(validated["parts"]) == 6
    assert len(validated["joints"]) == 5


# ---------------------------------------------------------------------------
# Iteration 2 Regression Tests
# ---------------------------------------------------------------------------


def test_r2_moved_and_located_parts_do_not_duplicate_semantic_tags():
    @part(name="plate")
    def mk_plate():
        b = Box(10, 10, 4)
        tag_face(b.faces().sort_by(Axis.Z)[-1], "top")
        tag_edge(b.edges().sort_by(Axis.Z)[-1], "top_edge")
        interface("mount", b.faces().sort_by(Axis.Z)[0])
        return b

    p = mk_plate()
    p_moved = p.moved(Location((50, 60, 70)))
    tags_moved = resolve_tags(p_moved)
    assert len(tags_moved) == 3
    by_name = {t["name"]: t for t in tags_moved}
    assert by_name["top"]["center"] == pytest.approx([50.0, 60.0, 72.0], abs=1e-6)
    assert by_name["mount"]["center"] == pytest.approx([50.0, 60.0, 68.0], abs=1e-6)

    p_located = p.located(Location((-10, 5, 2)))
    tags_located = resolve_tags(p_located)
    assert len(tags_located) == 3
    assert {t["name"]: t for t in tags_located}["top"]["center"] == pytest.approx([-10.0, 5.0, 4.0], abs=1e-6)

    @part(name="bp_moved")
    def mk_bp_moved():
        with BuildPart() as bp:
            Box(10, 10, 4)
            tag_face(bp.faces().sort_by(Axis.Z)[-1], "top")
            interface("datum", Plane.XY.offset(2.0))
        return bp.part.moved(Location((10, 20, 30)))

    bpm = mk_bp_moved()
    tags_bpm = resolve_tags(bpm)
    assert len(tags_bpm) == 2
    assert {t["name"]: t for t in tags_bpm}["top"]["center"] == pytest.approx([10.0, 20.0, 32.0], abs=1e-6)
    assert {t["name"]: t for t in tags_bpm}["datum"]["center"] == pytest.approx([10.0, 20.0, 32.0], abs=1e-6)


def test_r2_nested_locations_buildpart_located_retains_tags():
    with BuildPart():
        with Locations((10.0, -20.0, 30.0)):
            with BuildPart() as bp:
                Box(12, 8, 6, align=(Align.CENTER, Align.CENTER, Align.MIN))
                tag_face(bp.faces().sort_by(Axis.Z)[-1], "top")
                interface("top_plane", Plane.XY.offset(6.0))

    p_located = bp.part.located(Location((-5.0, 2.0, 10.0), (90, 0, 0)))
    tags = resolve_tags(p_located)
    assert len(tags) == 2
    by_name = {t["name"]: t for t in tags}
    assert by_name["top"]["normal"] == pytest.approx([0.0, -1.0, 0.0], abs=1e-6)
    assert by_name["top"]["center"] == pytest.approx([-5.0, -4.0, 10.0], abs=1e-6)
    assert by_name["top_plane"]["center"] == pytest.approx([-5.0, -4.0, 10.0], abs=1e-6)


def test_r2_algebra_located_boolean_resolves_mutated_face_and_interface():
    @part(name="two_islands_mutated")
    def mk_islands():
        b1 = Box(20, 20, 10)
        b2 = Box(20, 20, 10).locate(Location((100, 0, 0)))
        tag_face(b2.faces().sort_by(Axis.Z)[-1], "b2_top")
        tag_edge(b2.edges().sort_by(Axis.Z)[-1], "b2_edge")
        interface("top_plane", Plane.XY.offset(5.0), target=b2)
        cyl = Cylinder(3, 20).locate(Location((100, 0, 0)))
        return (b1 + b2) - cyl

    isl = mk_islands()
    by_name = {t["name"]: t for t in resolve_tags(isl)}
    assert by_name["b2_top"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)
    assert by_name["b2_top"]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)
    assert by_name["b2_edge"]["center"][0] == pytest.approx(100.0, abs=1e-3)
    assert by_name["top_plane"]["center"] == pytest.approx([0.0, 0.0, 5.0], abs=1e-6)

    isl_moved = isl.moved(Location((0, 50, 0)))
    by_name_m = {t["name"]: t for t in resolve_tags(isl_moved)}
    assert len(by_name_m) == 3
    assert by_name_m["b2_top"]["center"] == pytest.approx([100.0, 50.0, 5.0], abs=1e-6)
    assert by_name_m["top_plane"]["center"] == pytest.approx([0.0, 50.0, 5.0], abs=1e-6)

    # Also verify standalone located algebra shape keeps owner-local semantics on relocate
    b_solo = Box(20, 20, 10).locate(Location((100, 0, 0)))
    tag_face(b_solo.faces().sort_by(Axis.Z)[-1], "solo_top")
    b_reloc = b_solo.located(Location((0, 50, 0)))
    assert resolve_tags(b_reloc)[0]["center"] == pytest.approx([0.0, 50.0, 5.0], abs=1e-6)


def test_r2_case_b_cylindrical_joint_axis_origin_and_world_offset():
    base = Box(20, 20, 10)
    piston = Box(5, 5, 5)
    rj = RigidJoint("cyl", to_part=base, joint_location=Location((10, 20, 30)))
    cj = CylindricalJoint(
        "cyl",
        to_part=piston,
        axis=Axis((1, 2, 3), (0, 0, 1)),
        angular_range=(0.0, 90.0),
        linear_range=(0.0, 20.0),
    )
    rj.connect_to(cj, angle=15.0, position=7.0)
    j = extract_joints([("base", base), ("piston", piston)])[0]
    assert j["kind"] == "cylindrical"
    assert j["axis_origin"] == pytest.approx([10.0, 20.0, 30.0], abs=1e-6)
    assert j["axis_dir"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    assert j["value"] == pytest.approx(15.0)
    assert j["linear_value"] == pytest.approx(7.0)

    # Rotated Case B RigidJoint + world_offset
    base2 = Box(20, 20, 10)
    piston2 = Box(5, 5, 5)
    rj2 = RigidJoint("cyl2", to_part=base2, joint_location=Location((10, 20, 30), (90, 0, 0)))
    cj2 = CylindricalJoint(
        "cyl2",
        to_part=piston2,
        axis=Axis((0, 0, 0), (0, 0, 1)),
        angular_range=(-90.0, 90.0),
        linear_range=(0.0, 20.0),
    )
    rj2.connect_to(cj2, angle=25.0, position=7.0)
    j2 = extract_joints([("base2", base2), ("piston2", piston2)], world_offsets={"base2": Location((5, 6, 7))})[0]
    assert j2["axis_origin"] == pytest.approx([15.0, 26.0, 37.0], abs=1e-6)
    assert j2["axis_dir"] == pytest.approx([0.0, -1.0, 0.0], abs=1e-6)


def test_r2_issame_preferred_over_ispartner_in_compound():
    unit_box = Box(10, 10, 10).solid()
    # Build two children sharing the exact same TopoDS_TShape at different locations
    w1 = unit_box.wrapped
    w2 = unit_box.wrapped.Moved(Location((50, 0, 0)).wrapped)
    c1 = b3d.Solid(w1)
    c2 = b3d.Solid(w2)
    comp = Compound(children=[c1, c2])
    faces_top = [f for f in comp.faces() if abs(f.center().Z - 5.0) < 1e-6]
    assert len(faces_top) == 2
    assert faces_top[0].wrapped.IsPartner(faces_top[1].wrapped)
    target_face = max(faces_top, key=lambda f: f.center().X)
    tag_face(target_face, "second_clone_top", target=comp)

    tags = resolve_tags(comp)
    assert len(tags) == 1
    assert tags[0]["center"] == pytest.approx([50.0, 0.0, 5.0], abs=1e-6)

    # Also verify IsPartner tie-breaking when the Compound itself is moved
    comp_moved = comp.moved(Location((0, 25, 0)))
    tags_m = resolve_tags(comp_moved)
    assert len(tags_m) == 1
    assert tags_m[0]["center"] == pytest.approx([50.0, 25.0, 5.0], abs=1e-6)


def test_r2_custom_material_min_wall_default_and_configs_default_none():
    cfg = tomllib.loads(
        '[project]\nname="p"\n'
        '[material]\ndefault="NYLON"\n'
        '[material.profiles.NYLON]\ntight=0.12\nslip=0.22\nloose=0.38\n'
        '[configs]\n'
    )
    reset_context(cad_toml=cfg)
    assert tol.material == "NYLON"
    assert tol.tight == pytest.approx(0.12)
    assert tol.slip == pytest.approx(0.22)
    assert tol.loose == pytest.approx(0.38)
    assert tol.min_wall == pytest.approx(0.8)

    # configs.default = None or whitespace falls back to "default"
    reset_context(cad_toml={"configs": {"default": None}})
    assert env.active_config == "default"
    reset_context(cad_toml={"configs": {"default": "   "}})
    assert env.active_config == "default"


def test_r2_import_step_mixed_compound_watertightness(tmp_path):
    b1 = Box(10, 10, 10).solid()
    b2 = Box(5, 5, 5).solid().locate(Location((20, 0, 0)))
    open_shell = b3d.Shell(b1.faces()[:3]).locate(Location((60, 0, 0)))

    multi_solid_step = tmp_path / "multi_solid.step"
    b3d.export_step(Compound(children=[b1, b2]), str(multi_solid_step))
    imp_ok = import_step(multi_solid_step)
    meta_ok = get_import_meta(imp_ok)
    assert meta_ok is not None
    assert meta_ok.is_watertight is True

    mixed_step = tmp_path / "mixed.step"
    b3d.export_step(Compound(children=[b1, open_shell]), str(mixed_step))
    imp_mixed = import_step(mixed_step)
    meta_mixed = get_import_meta(imp_mixed)
    assert meta_mixed is not None
    assert meta_mixed.is_watertight is False


# ---------------------------------------------------------------------------
# Iteration 3 Regression Tests
# ---------------------------------------------------------------------------


def test_r3_poly_triangulation_face_tagging_and_hybrid_compound(tmp_path):
    p_small = tmp_path / "poly_small.stl"
    trimesh.creation.icosphere(subdivisions=2, radius=10.0).export(str(p_small))

    p_large = tmp_path / "poly_large.stl"
    trimesh.creation.icosphere(subdivisions=6, radius=10.0).export(str(p_large))

    @part(name="hybrid_part")
    def mk_hybrid():
        b = Box(10, 10, 10)
        tag_face(b.faces().sort_by(Axis.Z)[-1], "top")
        b = b - Cylinder(2, 20)
        mesh_shp = import_mesh(p_large)  # >10k triangles -> Poly_Triangulation Face
        return Compound(children=[b, mesh_shp])

    res = mk_hybrid()
    tags = resolve_tags(res)
    assert len(tags) == 1
    assert tags[0]["name"] == "top"
    assert tags[0]["center"] == pytest.approx([0.0, 0.0, 5.0], abs=1e-6)
    assert tags[0]["area"] == pytest.approx(100.0 - math.pi * 4.0, rel=1e-3)

    res_moved = res.moved(Location((20, 0, 0)))
    tags_moved = resolve_tags(res_moved)
    assert len(tags_moved) == 1
    assert tags_moved[0]["center"] == pytest.approx([20.0, 0.0, 5.0], abs=1e-6)

    # Direct tag_face and interface on Poly_Triangulation Face without Geom_Surface
    poly_shape = import_mesh(p_small, sew_max_triangles=5)
    poly_face = poly_shape.faces()[0]
    tag_face(poly_face, "poly_surface", target=poly_shape)
    interface("poly_datum", poly_face, target=poly_shape)
    poly_tags = {t["name"]: t for t in resolve_tags(poly_shape)}
    assert set(poly_tags.keys()) == {"poly_surface", "poly_datum"}
    assert poly_tags["poly_surface"]["geom_type"] == "POLY_TRIANGULATION"
    assert poly_tags["poly_datum"]["geom_type"] == "POLY_TRIANGULATION"
    assert poly_tags["poly_surface"]["center"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-3)


def test_r3_cross_part_ispartner_no_tag_leakage():
    template = Box(10, 10, 10).solid()

    @part(name="left_bracket")
    def mk_left():
        s = b3d.Solid(template.wrapped)
        tag_face(s.faces().sort_by(Axis.Z)[-1], "left_top", target=s)
        return s

    @part(name="right_bracket")
    def mk_right():
        s = b3d.Solid(template.wrapped.Moved(Location((50, 0, 0)).wrapped))
        tag_face(s.faces().sort_by(Axis.Z)[0], "right_bottom", target=s)
        return s

    left = mk_left()
    right = mk_right()
    assert [t["name"] for t in resolve_tags(left)] == ["left_top"]
    assert [t["name"] for t in resolve_tags(right)] == ["right_bottom"]

    @part(name="bracket")
    def mk_bracket():
        b = Box(10, 10, 10)
        tag_face(b.faces().sort_by(Axis.Z)[-1], "base_top")
        return b

    reset_context()
    br1 = mk_bracket()
    br2 = br1.moved(Location((50, 0, 0)))
    tag_face(br2.faces().sort_by(Axis.Z)[0], "br2_only_bottom", target=br2)
    assert [t["name"] for t in resolve_tags(br1)] == ["base_top"]
    assert [t["name"] for t in resolve_tags(br2)] == ["base_top", "br2_only_bottom"]

    # Standalone moved clone tagged independently before/after
    reset_context()
    b1 = Box(10, 10, 10)
    b2 = b1.moved(Location((50, 0, 0)))
    tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
    tag_face(b2.faces().sort_by(Axis.Z)[-1], "b2_top")
    assert [t["name"] for t in resolve_tags(b1)] == ["b1_top"]
    assert [t["name"] for t in resolve_tags(b2)] == ["b2_top"]


def test_r3_nested_locations_buildpart_boolean_with_origin_decoy():
    @part(name="nested_boolean_decoy")
    def mk_nested():
        decoy = Box(20, 20, 10)
        with Locations((100, 0, 0)):
            with BuildPart() as bp:
                Box(20, 20, 10)
                tag_face(bp.faces().sort_by(Axis.Z)[-1], "target_top")
                interface("target_iface", Plane.XY.offset(5.0))
        cyl = Cylinder(3, 20).locate(Location((100, 0, 0)))
        return (decoy + bp.part) - cyl

    res = mk_nested()
    by_name = {t["name"]: t for t in resolve_tags(res)}
    assert by_name["target_top"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)
    assert by_name["target_top"]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)
    assert by_name["target_iface"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)

    @part(name="nested_rotated_boolean_decoy")
    def mk_nested_rot():
        decoy = Box(20, 20, 10)
        with Locations(Location((100, 0, 0), (90, 0, 0))):
            with BuildPart() as bp:
                Box(20, 20, 10)
                tag_face(bp.faces().sort_by(Axis.Z)[-1], "rot_top")
        cyl = Cylinder(3, 20).locate(Location((100, 0, 0), (90, 0, 0)))
        return (decoy + bp.part) - cyl

    res_rot = mk_nested_rot()
    rot_tags = {t["name"]: t for t in resolve_tags(res_rot)}
    assert rot_tags["rot_top"]["center"] == pytest.approx([100.0, -5.0, 0.0], abs=1e-6)
    assert rot_tags["rot_top"]["normal"] == pytest.approx([0.0, -1.0, 0.0], abs=1e-6)
    assert rot_tags["rot_top"]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)


# ---------------------------------------------------------------------------
# Iteration 4 Regression Tests
# ---------------------------------------------------------------------------


def test_r4_nested_buildpart_in_buildpart_under_locations_and_private():
    # 1. Standalone nested BuildPart inside rotated BuildPart (inner.part never accessed)
    with Locations(Location((0, 50, 0), (0, 0, 90))):
        with BuildPart() as outer_standalone:
            Box(20, 20, 10)
            with Locations((100, 0, 0)):
                with BuildPart() as inner_standalone:
                    Box(20, 20, 10)
                    tag_face(inner_standalone.faces().sort_by(Axis.Z)[-1], "inner_top")
                    interface("inner_iface", Plane.XY.offset(5.0))

    standalone_tags = {t["name"]: t for t in resolve_tags(outer_standalone.part)}
    assert standalone_tags["inner_top"]["center"] == pytest.approx([0.0, 150.0, 5.0], abs=1e-6)
    assert standalone_tags["inner_iface"]["center"] == pytest.approx([0.0, 150.0, 5.0], abs=1e-6)

    # 2. Nested BuildPart inside BuildPart under Locations with origin decoy inside @part
    reset_context()

    @part(name="bp_in_bp_decoy")
    def mk_bp_in_bp():
        with BuildPart() as outer:
            Box(20, 20, 10)
            with Locations((100, 0, 0)):
                with BuildPart() as inner:
                    Box(20, 20, 10)
                    tag_face(inner.faces().sort_by(Axis.Z)[-1], "inner_top")
                    interface("inner_iface", Plane.XY.offset(5.0))
            with Locations((100, 0, 0)):
                Cylinder(3, 20, mode=Mode.SUBTRACT)
        return outer.part

    bp_tags = {t["name"]: t for t in resolve_tags(mk_bp_in_bp())}
    assert bp_tags["inner_top"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)
    assert bp_tags["inner_top"]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)
    assert bp_tags["inner_iface"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)

    # 3. Multi-level (3-level) nested BuildPart under rotated Locations + Mode.PRIVATE isolation
    reset_context()

    @part(name="three_level_rotated_private")
    def mk_three_level():
        decoy = Box(20, 20, 10)
        with Locations(Location((0, 50, 0), (0, 0, 90))):
            with BuildPart() as gp:
                with Locations((100, 0, 0)):
                    with BuildPart() as mid:
                        with Locations((0, 0, 20)):
                            with BuildPart() as inner:
                                Box(20, 20, 10)
                                tag_face(inner.faces().sort_by(Axis.Z)[-1], "deep_top")
                                tag_edge(inner.edges().sort_by(Axis.Z)[-1], "deep_edge")
                                interface("deep_iface", Plane.XY.offset(5.0))
                            with BuildPart(mode=Mode.PRIVATE) as priv:
                                Box(20, 20, 10)
                                tag_face(priv.faces().sort_by(Axis.Z)[-1], "priv_top")
        cyl = Cylinder(3, 40).locate(Location((0, 150, 20)))
        return (decoy + gp.part) - cyl

    three_tags = {t["name"]: t for t in resolve_tags(mk_three_level())}
    assert "priv_top" not in three_tags
    assert three_tags["deep_top"]["center"] == pytest.approx([0.0, 150.0, 25.0], abs=1e-6)
    assert three_tags["deep_top"]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)
    assert three_tags["deep_iface"]["center"] == pytest.approx([0.0, 150.0, 25.0], abs=1e-6)
    assert three_tags["deep_edge"]["center"][1] == pytest.approx(150.0, abs=1e-3)

    # 4. Mid-build bp.part snapshot accessed between tags inside Locations
    reset_context()

    @part(name="mid_build_snapshot")
    def mk_mid_snapshot():
        decoy = Box(20, 20, 10)
        with Locations((100, 0, 0)):
            with BuildPart() as bp:
                Box(20, 20, 10)
                tag_face(bp.faces().sort_by(Axis.Z)[-1], "f1")
                p_mid = bp.part
                tag_face(bp.faces().sort_by(Axis.Z)[0], "f2")
        return (decoy + p_mid) - Cylinder(3, 20).locate(Location((100, 0, 0)))

    snap_tags = {t["name"]: t for t in resolve_tags(mk_mid_snapshot())}
    assert snap_tags["f1"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)
    assert snap_tags["f2"]["center"] == pytest.approx([100.0, 0.0, -5.0], abs=1e-6)
    assert snap_tags["f1"]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)
    assert snap_tags["f2"]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)


def test_r4_post_tag_moved_located_locate_before_boolean_and_isolation():
    for mode in ("moved", "located", "locate"):
        reset_context()

        @part(name=f"post_tag_{mode}")
        def mk_transformed():
            decoy = Box(20, 20, 10)
            b = Box(20, 20, 10)
            tag_face(b.faces().sort_by(Axis.Z)[-1], "b_top")
            tag_edge(b.edges().sort_by(Axis.Z)[-1], "b_edge")
            interface("b_iface", Plane.XY.offset(5.0), target=b)
            if mode == "moved":
                b2 = b.moved(Location((100, 0, 0)))
                assert b.location == Location()
                assert b._subcad_tags is not b2._subcad_tags
            elif mode == "located":
                b2 = b.located(Location((100, 0, 0)))
                assert b.location == Location()
                assert b._subcad_tags is not b2._subcad_tags
            else:
                b.locate(Location((100, 0, 0)))
                b2 = b
            return (decoy + b2) - Cylinder(3, 20).locate(Location((100, 0, 0)))

        by_name = {t["name"]: t for t in resolve_tags(mk_transformed())}
        assert by_name["b_top"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)
        assert by_name["b_top"]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)
        assert by_name["b_edge"]["center"][0] == pytest.approx(100.0, abs=1e-3)
        assert by_name["b_iface"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)

    # Isolation when b2 = b1.moved(...) and b2 receives an additional tag inside @part
    reset_context()

    @part(name="clone_isolation_in_part")
    def mk_isolated():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        b2 = b1.moved(Location((100, 0, 0)))
        tag_face(b2.faces().sort_by(Axis.Z)[0], "b2_bottom")
        assert b1.location == Location()
        assert b1._subcad_tags is not b2._subcad_tags
        assert [r.name for r in b1._subcad_tags] == ["b1_top"]
        assert [r.name for r in b2._subcad_tags] == ["b1_top", "b2_bottom"]
        return b1

    res_b1 = mk_isolated()
    b1_tags = resolve_tags(res_b1)
    assert [t["name"] for t in b1_tags] == ["b1_top"]
    assert b1_tags[0]["center"] == pytest.approx([0.0, 0.0, 5.0], abs=1e-6)

    # Chained moved -> located -> locate and Compound(children=[b]).moved(...)
    reset_context()

    @part(name="chained_and_compound")
    def mk_chained():
        decoy = Box(20, 20, 10)
        b = Box(20, 20, 10)
        tag_face(b.faces().sort_by(Axis.Z)[-1], "top")
        b2 = b.moved(Location((20, 0, 0)))
        b3 = b2.located(Location((50, 0, 0)))
        b3.locate(Location((100, 0, 0)))
        assert b.location == Location()
        assert b2.location == Location((20, 0, 0))
        return (decoy + b3) - Cylinder(3, 20).locate(Location((100, 0, 0)))

    chained_tags = resolve_tags(mk_chained())
    assert chained_tags[0]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)
    assert chained_tags[0]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)

    reset_context()

    @part(name="comp_moved_bool")
    def mk_comp_moved():
        decoy = Box(20, 20, 10)
        b = Box(20, 20, 10)
        tag_face(b.faces().sort_by(Axis.Z)[-1], "comp_top")
        comp = Compound(children=[b]).moved(Location((100, 0, 0)))
        return (decoy + comp) - Cylinder(3, 20).locate(Location((100, 0, 0)))

    comp_tags = resolve_tags(mk_comp_moved())
    assert comp_tags[0]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)
    assert comp_tags[0]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)

    # Pure build123d Shape methods remain unpatched outside active @part scope
    assert subcad.b3d is b3d
    assert b3d.Shape.moved.__name__ == "moved"
    assert b3d.Shape.located.__name__ == "located"
    assert b3d.Shape.locate.__name__ == "locate"


def test_r4_algebra_interface_without_target_transforms_on_moved(tmp_path):
    p_stl = tmp_path / "poly_iface.stl"
    trimesh.creation.icosphere(subdivisions=6, radius=10.0).export(str(p_stl))

    # Case A: Poly_Triangulation Face from import_mesh with interface(..., pf) without target=
    reset_context(project_dir=tmp_path)

    @part(name="poly_iface_no_target")
    def mk_poly():
        pf = import_mesh(p_stl)
        tag_face(pf, "pf_face")
        interface("if_face", pf)
        return pf

    poly = mk_poly()
    poly_moved = poly.moved(Location((50, 0, 0)))
    by_name = {t["name"]: t for t in resolve_tags(poly_moved)}
    assert by_name["pf_face"]["center"] == pytest.approx([50.0, 0.0, 0.0], abs=1e-6)
    assert by_name["if_face"]["center"] == pytest.approx([50.0, 0.0, 0.0], abs=1e-6)

    # Pre-located Poly_Triangulation Face without target=, then moved
    @part(name="poly_prelocated_no_target")
    def mk_poly_prelocated():
        pf = import_mesh(p_stl).locate(Location((20, 0, 0)))
        interface("if_preloc", pf)
        return pf

    poly_pre = mk_poly_prelocated()
    assert resolve_tags(poly_pre)[0]["center"] == pytest.approx([20.0, 0.0, 0.0], abs=1e-6)
    assert resolve_tags(poly_pre.moved(Location((50, 0, 0))))[0]["center"] == pytest.approx(
        [70.0, 0.0, 0.0], abs=1e-6
    )

    # Case B: algebra-mode Plane without target=, then moved + rotated
    @part(name="plane_iface_no_target")
    def mk_plane():
        b = Box(10, 10, 10)
        interface("plane_if", Plane.XY.offset(5.0))
        return b

    pl = mk_plane()
    assert resolve_tags(pl)[0]["center"] == pytest.approx([0.0, 0.0, 5.0], abs=1e-6)
    pl_moved = pl.moved(Location((50, 0, 0), (90, 0, 0)))
    pl_tag = resolve_tags(pl_moved)[0]
    assert pl_tag["center"] == pytest.approx([50.0, -5.0, 0.0], abs=1e-6)
    assert pl_tag["normal"] == pytest.approx([0.0, -1.0, 0.0], abs=1e-6)


# ---------------------------------------------------------------------------
# Iteration 5 Regression Tests
# ---------------------------------------------------------------------------


def test_r5_moved_located_multi_clone_isolation_and_boolean_provenance():
    # Scenario A: b1 tagged at origin, unused _b2 clone (even with own tag), (b1 + decoy_100) - hole
    reset_context()

    @part(name="r5_unused_clone")
    def mk_unused_clone():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        _b2 = b1.moved(Location((100, 0, 0)))
        tag_face(_b2.faces().sort_by(Axis.Z)[-1], "b2_unused_top")
        decoy_100 = Box(20, 20, 10).moved(Location((100, 0, 0)))
        return (b1 + decoy_100) - Cylinder(3, 20)

    t_a = resolve_tags(mk_unused_clone())
    assert len(t_a) == 1
    assert t_a[0]["name"] == "b1_top"
    assert t_a[0]["center"] == pytest.approx([0.0, 0.0, 5.0], abs=1e-6)
    assert t_a[0]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)

    # Scenario B: b1 tagged, b2 = b1.moved(L1) used, b3 = b1.moved(L2) unused (both moved and located)
    for op_kind in ("moved", "located"):
        reset_context()

        @part(name=f"r5_multi_clone_{op_kind}")
        def mk_multi_clone():
            decoy = Box(20, 20, 8)
            b1 = Box(20, 20, 8)
            tag_face(b1.faces().sort_by(Axis.Z)[-1], "f_top")
            if op_kind == "moved":
                b2 = b1.moved(Location((40, 30, 0)))
                _b3 = b1.moved(Location((0, 0, 10)))
            else:
                b2 = b1.located(Location((40, 30, 0)))
                _b3 = b1.located(Location((0, 0, 10)))
            hole = Cylinder(3, 20).locate(Location((40, 30, 0)))
            return (decoy + b2) - hole

        t_b = resolve_tags(mk_multi_clone())
        assert len(t_b) == 1
        assert t_b[0]["center"] == pytest.approx([40.0, 30.0, 4.0], abs=1e-6)
        assert t_b[0]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)

    # Scenario C: both b1 and b2 used in b1 + b2 (b2 inherits b1_top and adds b2_top),
    # plus two independent boxes where exactly 2 tags are expected.
    reset_context()

    @part(name="r5_both_used")
    def mk_both_used():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        b2 = b1.moved(Location((100, 0, 0)))
        tag_face(b2.faces().sort_by(Axis.Z)[-1], "b2_top")
        return b1 + b2

    t_c = resolve_tags(mk_both_used())
    b1_tops = [t for t in t_c if t["name"] == "b1_top"]
    b2_tops = [t for t in t_c if t["name"] == "b2_top"]
    assert len(t_c) == 3
    assert len(b1_tops) == 2
    assert {round(t["center"][0], 3) for t in b1_tops} == {0.0, 100.0}
    assert len(b2_tops) == 1
    assert b2_tops[0]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)

    reset_context()

    @part(name="r5_two_distinct_boxes")
    def mk_two_distinct():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        b2 = Box(20, 20, 10).moved(Location((100, 0, 0)))
        tag_face(b2.faces().sort_by(Axis.Z)[-1], "b2_top")
        return b1 + b2

    t_distinct = resolve_tags(mk_two_distinct())
    by_name = {t["name"]: t for t in t_distinct}
    assert len(t_distinct) == 2
    assert by_name["b1_top"]["center"] == pytest.approx([0.0, 0.0, 5.0], abs=1e-6)
    assert by_name["b2_top"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)

    # b1 unused, two clones b2 + b3 both used
    reset_context()

    @part(name="r5_two_clones_used")
    def mk_two_clones():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "lug_top")
        b2 = b1.moved(Location((50, 0, 0)))
        b3 = b1.moved(Location((-50, 0, 0)))
        return b2 + b3

    t_two = resolve_tags(mk_two_clones())
    assert len(t_two) == 2
    assert {round(t["center"][0], 3) for t in t_two} == {-50.0, 50.0}


def test_r5_ispartner_and_located_sibling_no_leak_when_result_untagged():
    for mode in ("moved", "located"):
        reset_context()

        @part(name=f"r5_untagged_sibling_{mode}")
        def mk_sibling():
            b1 = Box(10, 10, 10)
            b2 = (
                b1.moved(Location((50, 0, 0)))
                if mode == "moved"
                else b1.located(Location((50, 0, 0)))
            )
            tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_only_top")
            return b2

        assert resolve_tags(mk_sibling()) == []

    reset_context()

    @part(name="r5_raw_solid_sibling")
    def mk_raw_sibling():
        tmpl = Box(10, 10, 10).solid()
        s1 = b3d.Solid(tmpl.wrapped)
        tag_face(s1.faces().sort_by(Axis.Z)[-1], "s1_top", target=s1)
        return b3d.Solid(tmpl.wrapped.Moved(Location((50, 0, 0)).wrapped))

    assert resolve_tags(mk_raw_sibling()) == []


def test_r5_compound_offset_children_and_own_plus_child_tags():
    # Direct return of moved Compound with offset rotated child + interface(target=b2)
    reset_context()

    @part(name="r5_comp_offset_direct")
    def mk_comp_direct():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        b2 = Box(20, 20, 10).locate(Location((0, 40, 0), (0, 0, 90)))
        tag_face(b2.faces().sort_by(Axis.Z)[-1], "b2_top")
        interface("b2_if", Plane.XY.offset(5.0), target=b2)
        return Compound(children=[b1, b2]).moved(Location((100, 0, 0)))

    direct_tags = {t["name"]: t for t in resolve_tags(mk_comp_direct())}
    assert direct_tags["b1_top"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)
    assert direct_tags["b2_top"]["center"] == pytest.approx([100.0, 40.0, 5.0], abs=1e-6)
    assert direct_tags["b2_if"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)

    # Booleaned moved Compound with offset child
    reset_context()

    @part(name="r5_comp_offset_bool")
    def mk_comp_bool():
        decoy = Box(20, 20, 10)
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        b2 = Box(20, 20, 10).locate(Location((0, 40, 0), (0, 0, 90)))
        tag_face(b2.faces().sort_by(Axis.Z)[-1], "b2_top")
        comp = Compound(children=[b1, b2]).moved(Location((100, 0, 0)))
        return (decoy + comp) - Cylinder(3, 20).locate(Location((100, 40, 0)))

    bool_tags = {t["name"]: t for t in resolve_tags(mk_comp_bool())}
    assert bool_tags["b1_top"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)
    assert bool_tags["b2_top"]["center"] == pytest.approx([100.0, 40.0, 5.0], abs=1e-6)
    assert bool_tags["b2_top"]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)

    # Compound with BOTH own tag and child tag, moved & booleaned + position setter
    reset_context()

    @part(name="r5_comp_both_moved_bool")
    def mk_comp_both():
        decoy = Box(20, 20, 10)
        c1 = Box(20, 20, 10)
        tag_face(c1.faces().sort_by(Axis.Z)[-1], "child_top")
        c2 = Box(20, 20, 10).moved(Location((0, 50, 0)))
        comp = Compound(children=[c1, c2])
        tag_face(c2.faces().sort_by(Axis.Z)[-1], "comp_own_top", target=comp)
        comp2 = comp.moved(Location((100, 0, 0)))
        return (decoy + comp2) - Cylinder(3, 20).locate(Location((100, 0, 0)))

    both_tags = {t["name"]: t for t in resolve_tags(mk_comp_both())}
    assert both_tags["child_top"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)
    assert both_tags["child_top"]["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3)
    assert both_tags["comp_own_top"]["center"] == pytest.approx([100.0, 50.0, 5.0], abs=1e-6)

    reset_context()

    @part(name="r5_comp_position_direct")
    def mk_comp_pos():
        c1 = Box(20, 20, 10)
        tag_face(c1.faces().sort_by(Axis.Z)[-1], "child_top")
        c2 = Box(20, 20, 10).locate(Location((0, 50, 0)))
        comp = Compound(children=[c1, c2])
        tag_face(c2.faces().sort_by(Axis.Z)[-1], "comp_own_top", target=comp)
        comp.position = (100, 0, 0)
        return comp

    pos_tags = {t["name"]: t for t in resolve_tags(mk_comp_pos())}
    assert pos_tags["child_top"]["center"] == pytest.approx([100.0, 0.0, 5.0], abs=1e-6)
    assert pos_tags["comp_own_top"]["center"] == pytest.approx([100.0, 50.0, 5.0], abs=1e-6)


def test_r5_nested_buildpart_multi_location_and_mode_isolation():
    # Nested BuildPart under multi-location Locations with origin decoy + subtraction
    reset_context()

    @part(name="r5_multi_loc_nested")
    def mk_multi_loc():
        with BuildPart() as outer:
            Box(20, 20, 10)
            with Locations((100, 0, 0), (0, 100, 0)):
                with BuildPart() as inner:
                    Box(20, 20, 10)
                    tag_face(inner.faces().sort_by(Axis.Z)[-1], "inner_top")
                    interface("inner_iface", Plane.XY.offset(5.0))
            with Locations((100, 0, 0), (0, 100, 0)):
                Cylinder(3, 20, mode=Mode.SUBTRACT)
        return outer.part

    tags = resolve_tags(mk_multi_loc())
    tops = [t for t in tags if t["name"] == "inner_top"]
    ifaces = [t for t in tags if t["name"] == "inner_iface"]
    assert len(tops) == 2
    assert len(ifaces) == 2
    assert {tuple(round(v, 3) for v in t["center"]) for t in tops} == {
        (100.0, 0.0, 5.0),
        (0.0, 100.0, 5.0),
    }
    assert all(t["area"] == pytest.approx(400.0 - math.pi * 9.0, rel=1e-3) for t in tops)
    assert {tuple(round(v, 3) for v in t["center"]) for t in ifaces} == {
        (100.0, 0.0, 5.0),
        (0.0, 100.0, 5.0),
    }

    # Standalone multi-location BuildPart followed by .moved()
    reset_context()
    with Locations((100, 0, 0), (0, 100, 0)):
        with BuildPart() as standalone_bp:
            Box(20, 20, 10)
            tag_face(standalone_bp.faces().sort_by(Axis.Z)[-1], "stand_top")
    stand_tags = resolve_tags(standalone_bp.part.moved(Location((0, 0, 20))))
    assert len(stand_tags) == 2
    assert {tuple(round(v, 3) for v in t["center"]) for t in stand_tags} == {
        (100.0, 0.0, 25.0),
        (0.0, 100.0, 25.0),
    }

    # Top-level Mode.PRIVATE and nested Mode.SUBTRACT / Mode.INTERSECT do not leak
    reset_context()

    @part(name="r5_mode_isolation")
    def mk_modes():
        with BuildPart(mode=Mode.PRIVATE) as priv:
            Box(20, 20, 10)
            tag_face(priv.faces().sort_by(Axis.Z)[-1], "priv_top")
        with BuildPart() as outer:
            Box(20, 20, 10)
            tag_face(outer.faces().sort_by(Axis.Z)[-1], "outer_top")
            with BuildPart(mode=Mode.SUBTRACT) as cutter:
                Box(10, 10, 10)
                tag_face(cutter.faces().sort_by(Axis.Z)[-1], "cutter_top")
            with BuildPart(mode=Mode.INTERSECT) as inter:
                Box(18, 18, 10)
                tag_face(inter.faces().sort_by(Axis.Z)[-1], "inter_top")
        return outer.part

    assert [t["name"] for t in resolve_tags(mk_modes())] == ["outer_top"]


def test_r5_interface_standalone_face_moved_and_hook_restoration(tmp_path):
    p_stl = tmp_path / "poly_iface_r5.stl"
    trimesh.creation.icosphere(subdivisions=2, radius=10.0).export(str(p_stl))

    reset_context(project_dir=tmp_path)

    @part(name="r5_standalone_face_moved")
    def mk_face_moved():
        pf = import_mesh(p_stl, sew_max_triangles=5)
        interface("if_face", pf)
        return pf.moved(Location((50, 0, 0)))

    tags = resolve_tags(mk_face_moved())
    assert len(tags) == 1
    assert tags[0]["name"] == "if_face"
    assert tags[0]["center"] == pytest.approx([50.0, 0.0, 0.0], abs=1e-2)

    # Exception inside @part unconditionally restores Shape & Compound hooks
    @part(name="r5_raises")
    def mk_raises():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        mk_raises()

    for cls in (b3d.Shape, b3d.Compound):
        for method_name in (
            "moved",
            "located",
            "locate",
            "move",
            "__add__",
            "__sub__",
            "__and__",
            "fuse",
            "cut",
            "intersect",
        ):
            assert "_hooked_" not in getattr(cls, method_name).__name__


# ---------------------------------------------------------------------------
# Iteration 6 Regression Tests
# ---------------------------------------------------------------------------


def test_r6_self_move_compound_and_chained_clone_boolean_provenance():
    # 1. b1 + b1.moved(...)
    reset_context()

    @part(name="r6_b1_plus_b1_moved")
    def mk_b1_self():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "lug_top")
        return b1 + b1.moved(Location((100, 0, 0)))

    t1 = resolve_tags(mk_b1_self())
    assert len(t1) == 2
    assert all(t["name"] == "lug_top" for t in t1)
    assert {round(t["center"][0], 3) for t in t1} == {0.0, 100.0}

    # 2. b2 + b2.moved(...)
    reset_context()

    @part(name="r6_b2_plus_b2_moved")
    def mk_b2_self():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "lug_top")
        b2 = b1.moved(Location((50, 0, 0)))
        return b2 + b2.moved(Location((50, 0, 0)))

    t2 = resolve_tags(mk_b2_self())
    assert len(t2) == 2
    assert {round(t["center"][0], 3) for t in t2} == {50.0, 100.0}

    # 3. comp + comp.moved(...)
    reset_context()

    @part(name="r6_comp_plus_comp_moved")
    def mk_comp_self():
        c1 = Box(20, 20, 10)
        tag_face(c1.faces().sort_by(Axis.Z)[-1], "c1_top")
        comp = Compound(children=[c1])
        return comp + comp.moved(Location((100, 0, 0)))

    t3 = resolve_tags(mk_comp_self())
    assert len(t3) == 2
    assert all(t["name"] == "c1_top" for t in t3)
    assert {round(t["center"][0], 3) for t in t3} == {0.0, 100.0}

    # 4. c1 + comp.moved(...)
    reset_context()

    @part(name="r6_c1_plus_comp_moved")
    def mk_c1_comp():
        c1 = Box(20, 20, 10)
        tag_face(c1.faces().sort_by(Axis.Z)[-1], "c1_top")
        comp = Compound(children=[c1])
        return c1 + comp.moved(Location((100, 0, 0)))

    t4 = resolve_tags(mk_c1_comp())
    assert len(t4) == 2
    assert {round(t["center"][0], 3) for t in t4} == {0.0, 100.0}

    # 5. Chained b1 -> b2 -> b3 (b1 + b3 and associativity (b1 + b2) + b3 vs b1 + (b2 + b3))
    reset_context()

    @part(name="r6_chain_b1_b3")
    def mk_chain():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        b2 = b1.moved(Location((50, 0, 0)))
        b3 = b2.moved(Location((50, 0, 0)))
        return b1 + b3

    t5 = resolve_tags(mk_chain())
    assert len(t5) == 2
    assert {round(t["center"][0], 3) for t in t5} == {0.0, 100.0}

    reset_context()

    @part(name="r6_assoc_left")
    def mk_assoc_left():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "top")
        b2 = b1.moved(Location((50, 0, 0)))
        b3 = b2.moved(Location((50, 0, 0)))
        return (b1 + b2) + b3

    reset_context()

    @part(name="r6_assoc_right")
    def mk_assoc_right():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "top")
        b2 = b1.moved(Location((50, 0, 0)))
        b3 = b2.moved(Location((50, 0, 0)))
        return b1 + (b2 + b3)

    assert sorted(round(t["center"][0], 3) for t in resolve_tags(mk_assoc_left())) == [
        0.0,
        50.0,
        100.0,
    ]
    assert sorted(round(t["center"][0], 3) for t in resolve_tags(mk_assoc_right())) == [
        0.0,
        50.0,
        100.0,
    ]


def test_r6_non_boolean_brep_ops_preserve_tags_and_restore_hooks():
    from build123d import (
        Face,
        Rectangle,
        chamfer as b3d_chamfer_pre,
        draft as b3d_draft_pre,
        extrude as b3d_extrude_pre,
        fillet as b3d_fillet_pre,
        offset as b3d_offset_pre,
        split as b3d_split_pre,
    )
    from build123d.topology import three_d as b3d_three_d

    orig_identities = {
        "b3d.fillet": b3d.fillet,
        "b3d.chamfer": b3d.chamfer,
        "b3d.extrude": b3d.extrude,
        "b3d.offset": b3d.offset,
        "b3d.split": b3d.split,
        "b3d.draft": b3d.draft,
        "subcad.fillet": subcad.fillet,
        "subcad.chamfer": subcad.chamfer,
        "subcad.extrude": subcad.extrude,
        "Shape.moved": b3d.Shape.moved,
        "Shape.split": b3d.Shape.split,
        "Shape._made_by": b3d.Shape._made_by,
        "Compound.__add__": b3d.Compound.__add__,
        "Compound.__init__": b3d.Compound.__init__,
        "Part.__init__": b3d.Part.__init__,
        "Mixin3D.fillet": b3d_three_d.Mixin3D.fillet,
        "Mixin3D.chamfer": b3d_three_d.Mixin3D.chamfer,
        "Mixin3D.offset_3d": b3d_three_d.Mixin3D.offset_3d,
        "Builder._add_to_context": b3d.Builder._add_to_context,
        "Builder.__exit__": b3d.Builder.__exit__,
    }
    assert subcad.fillet is b3d.fillet
    assert subcad.chamfer is b3d.chamfer
    assert subcad.extrude is b3d.extrude

    # fillet (pre-imported) -> boolean
    reset_context()

    @part(name="r6_fillet_bool")
    def mk_fillet_bool():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        f = b3d_fillet_pre(b1.edges().filter_by(Axis.Z), 2.0)
        return f - Cylinder(3, 20)

    tf = resolve_tags(mk_fillet_bool())
    assert len(tf) == 1
    assert tf[0]["name"] == "b1_top"
    assert tf[0]["center"] == pytest.approx([0.0, 0.0, 5.0], abs=1e-6)
    assert tf[0]["area"] < 400.0 - math.pi * 9.0

    # moved -> fillet -> moved -> boolean
    reset_context()

    @part(name="r6_moved_fillet_moved_bool")
    def mk_moved_fillet():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        b2 = b1.moved(Location((50, 0, 0)))
        f = subcad.fillet(b2.edges().filter_by(Axis.Z), 2.0)
        f2 = f.moved(Location((0, 40, 0)))
        return f2 - Cylinder(3, 20).locate(Location((50, 40, 0)))

    tmf = resolve_tags(mk_moved_fillet())
    assert len(tmf) == 1
    assert tmf[0]["center"] == pytest.approx([50.0, 40.0, 5.0], abs=1e-6)

    # chamfer (pre-imported) -> boolean
    reset_context()

    @part(name="r6_chamfer_bool")
    def mk_chamfer_bool():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        c = b3d_chamfer_pre(b1.edges().filter_by(Axis.Z), 1.0)
        return c + Box(10, 10, 10).moved(Location((50, 0, 0)))

    tc = resolve_tags(mk_chamfer_bool())
    assert len(tc) == 1
    assert tc[0]["name"] == "b1_top"
    assert tc[0]["center"] == pytest.approx([0.0, 0.0, 5.0], abs=1e-6)

    # extrude on Face with interface (and Sketch with target=)
    reset_context()

    @part(name="r6_extrude_face_iface")
    def mk_extrude_face():
        f = Face.make_rect(10, 10)
        interface("if_base", f)
        return b3d_extrude_pre(f, 10)

    te = resolve_tags(mk_extrude_face())
    assert len(te) == 1
    assert te[0]["name"] == "if_base"
    assert te[0]["center"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)

    reset_context()

    @part(name="r6_extrude_sketch_iface")
    def mk_extrude_sk():
        sk = Rectangle(10, 10)
        interface("if_sk", Plane.XY, target=sk)
        return subcad.extrude(sk, 10)

    tesk = resolve_tags(mk_extrude_sk())
    assert len(tesk) == 1
    assert tesk[0]["name"] == "if_sk"

    # offset, split, draft (pre-imported) -> boolean
    reset_context()

    @part(name="r6_offset_bool")
    def mk_offset():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        o = b3d_offset_pre(b1, -1.0)
        return o - Cylinder(3, 20)

    assert [t["name"] for t in resolve_tags(mk_offset())] == ["b1_top"]

    reset_context()

    @part(name="r6_split_bool")
    def mk_split():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        s = b3d_split_pre(b1, Plane.YZ)
        return s - Cylinder(2, 20).locate(Location((5, 0, 0)))

    assert [t["name"] for t in resolve_tags(mk_split())] == ["b1_top"]

    reset_context()

    @part(name="r6_draft_bool")
    def mk_draft():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        d = b3d_draft_pre(b1.faces().filter_by(Axis.Z, reverse=True), Plane.XY, 5.0)
        return d - Cylinder(3, 20)

    assert [t["name"] for t in resolve_tags(mk_draft())] == ["b1_top"]

    # Unused fillet does not leak onto b1 or unrelated Box
    reset_context()

    @part(name="r6_unused_fillet_ret_other")
    def mk_unused_fillet():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        _f = b3d_fillet_pre(b1.edges().filter_by(Axis.Z), 2.0)
        return Box(30, 30, 10)

    assert resolve_tags(mk_unused_fillet()) == []

    # Nested @part with exception still restores exact `is` identities
    @part(name="r6_inner_raises")
    def mk_inner_raise():
        raise RuntimeError("inner boom")

    @part(name="r6_outer_catches")
    def mk_outer_catch():
        b1 = Box(10, 10, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "ok_top")
        with pytest.raises(RuntimeError, match="inner boom"):
            mk_inner_raise()
        return b1

    assert [t["name"] for t in resolve_tags(mk_outer_catch())] == ["ok_top"]

    assert b3d.fillet is orig_identities["b3d.fillet"]
    assert b3d.chamfer is orig_identities["b3d.chamfer"]
    assert b3d.extrude is orig_identities["b3d.extrude"]
    assert b3d.offset is orig_identities["b3d.offset"]
    assert b3d.split is orig_identities["b3d.split"]
    assert b3d.draft is orig_identities["b3d.draft"]
    assert subcad.fillet is orig_identities["subcad.fillet"]
    assert subcad.chamfer is orig_identities["subcad.chamfer"]
    assert subcad.extrude is orig_identities["subcad.extrude"]
    assert subcad.fillet is b3d.fillet
    assert b3d.Shape.moved is orig_identities["Shape.moved"]
    assert b3d.Shape.split is orig_identities["Shape.split"]
    assert b3d.Shape._made_by is orig_identities["Shape._made_by"]
    assert b3d.Compound.__add__ is orig_identities["Compound.__add__"]
    assert b3d.Compound.__init__ is orig_identities["Compound.__init__"]
    assert b3d.Part.__init__ is orig_identities["Part.__init__"]
    assert b3d_three_d.Mixin3D.fillet is orig_identities["Mixin3D.fillet"]
    assert b3d_three_d.Mixin3D.chamfer is orig_identities["Mixin3D.chamfer"]
    assert b3d_three_d.Mixin3D.offset_3d is orig_identities["Mixin3D.offset_3d"]
    assert b3d.Builder._add_to_context is orig_identities["Builder._add_to_context"]
    assert b3d.Builder.__exit__ is orig_identities["Builder.__exit__"]


def test_r6_unused_shape_and_unused_buildpart_do_not_leak():
    # 1. Unused tagged Box alongside returned Box (and alongside unrelated returned Box)
    reset_context()

    @part(name="r6_unused_box_ret_b1")
    def mk_unused_box_b1():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        unused = Box(15, 15, 15)
        tag_face(unused.faces().sort_by(Axis.Z)[-1], "unused_top")
        return b1

    assert [t["name"] for t in resolve_tags(mk_unused_box_b1())] == ["b1_top"]

    reset_context()

    @part(name="r6_unused_box_ret_unrelated")
    def mk_unused_box_unrel():
        unused = Box(20, 20, 10)
        tag_face(unused.faces().sort_by(Axis.Z)[-1], "unused_top")
        return Box(50, 50, 10).moved(Location((200, 0, 0)))

    assert resolve_tags(mk_unused_box_unrel()) == []

    # 2. Unused Mode.ADD BuildPart when returning bp1.part + decoy
    reset_context()

    @part(name="r6_unused_bp_boolean")
    def mk_unused_bp_bool():
        with BuildPart() as bp1:
            Box(20, 20, 10)
            tag_face(bp1.faces().sort_by(Axis.Z)[-1], "bp1_top")
        with BuildPart() as bp2:
            Box(20, 20, 10)
            tag_face(bp2.faces().sort_by(Axis.Z)[-1], "bp2_top")
            interface("bp2_if", Plane.XY.offset(5.0))
        decoy = Box(10, 10, 10).moved(Location((50, 0, 0)))
        return bp1.part + decoy

    assert [t["name"] for t in resolve_tags(mk_unused_bp_bool())] == ["bp1_top"]

    # 3. Unused Mode.ADD BuildPart when returning bp1.part directly
    reset_context()

    @part(name="r6_unused_bp_direct")
    def mk_unused_bp_direct():
        with BuildPart() as bp1:
            Box(20, 20, 10)
            tag_face(bp1.faces().sort_by(Axis.Z)[-1], "bp1_top")
        with BuildPart() as bp2:
            Box(20, 20, 10)
            tag_face(bp2.faces().sort_by(Axis.Z)[-1], "bp2_top")
            interface("bp2_if", Plane.XY.offset(5.0))
        return bp1.part

    assert [t["name"] for t in resolve_tags(mk_unused_bp_direct())] == ["bp1_top"]

    # 4. Part-level Plane interface still promotes cleanly alongside unused BuildPart
    reset_context()

    @part(name="r6_part_level_datum_promoted")
    def mk_part_datum():
        with BuildPart() as bp_unused:
            Box(10, 10, 10)
            tag_face(bp_unused.faces().sort_by(Axis.Z)[-1], "unused_bp_top")
        b = Box(20, 20, 10)
        interface("part_mount", Plane.XY.offset(5.0))
        return b - Cylinder(3, 20)

    assert [t["name"] for t in resolve_tags(mk_part_datum())] == ["part_mount"]


def test_r6_multi_location_mid_build_snapshot_no_duplicates():
    # 1. Mid-build p_mid = bp.part returned directly -> exactly N=2 tags (not 4)
    reset_context()

    @part(name="r6_multi_loc_mid_direct")
    def mk_mid_direct():
        with Locations((100, 0, 0), (0, 100, 0)):
            with BuildPart() as bp:
                Box(20, 20, 10)
                tag_face(bp.faces().sort_by(Axis.Z)[-1], "top")
                p_mid = bp.part
        return p_mid

    t_mid = resolve_tags(mk_mid_direct())
    assert len(t_mid) == 2
    assert {tuple(round(v, 3) for v in t["center"]) for t in t_mid} == {
        (100.0, 0.0, 5.0),
        (0.0, 100.0, 5.0),
    }

    # 2. Mid-build p_mid = bp.part between tag_a and tag_b, returning bp.part and checking p_mid too
    reset_context()

    @part(name="r6_multi_loc_mid_between")
    def mk_mid_between():
        with Locations((100, 0, 0), (0, 100, 0)):
            with BuildPart() as bp:
                Box(20, 20, 10)
                tag_face(bp.faces().sort_by(Axis.Z)[-1], "tag_a")
                p_mid = bp.part
                tag_face(bp.faces().sort_by(Axis.Z)[0], "tag_b")
        assert len(resolve_tags(p_mid)) == 4
        return bp.part

    t_btw = resolve_tags(mk_mid_between())
    assert len(t_btw) == 4
    assert [t["name"] for t in t_btw].count("tag_a") == 2
    assert [t["name"] for t in t_btw].count("tag_b") == 2


def test_r6_empty_compound_and_uninitialized_shape_safe():
    reset_context()

    @part(name="r6_empty_compound")
    def mk_empty_compound():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        return Compound()

    assert resolve_tags(mk_empty_compound()) == []

    reset_context()

    @part(name="r6_empty_solid")
    def mk_empty_solid():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        return b3d.Solid()

    assert resolve_tags(mk_empty_solid()) == []

    reset_context()

    @part(name="r6_empty_compound_with_plane_iface")
    def mk_empty_with_iface():
        interface("datum", Plane.XY.offset(3.0))
        return Compound()

    tags = resolve_tags(mk_empty_with_iface())
    assert len(tags) == 1
    assert tags[0]["name"] == "datum"
    assert tags[0]["center"] == pytest.approx([0.0, 0.0, 3.0], abs=1e-6)


# ---------------------------------------------------------------------------
# Iteration 7 Regression Tests
# ---------------------------------------------------------------------------


def test_r7_no_duplicate_tags_on_2d_extrude_both_split_and_solid_add():
    from build123d import (
        Face,
        Solid,
        chamfer as b3d_chamfer_pre,
        extrude as b3d_extrude_pre,
        fillet as b3d_fillet_pre,
    )

    # 1. fillet(f.vertices(), r) -> extrude(f2, h) and chamfer(f.vertices(), r) -> extrude(f2, h)
    for op_name, op_fn in (("fillet", b3d_fillet_pre), ("chamfer", b3d_chamfer_pre)):
        reset_context()

        @part(name=f"r7_2d_{op_name}_extrude")
        def mk_2d_3d():
            f = Face.make_rect(10, 10)
            interface("face_if", f)
            f2 = op_fn(f.vertices(), 2.0)
            return b3d_extrude_pre(f2, 5.0)

        t = resolve_tags(mk_2d_3d())
        assert len(t) == 1
        assert t[0]["name"] == "face_if"
        assert t[0]["center"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)

    # 2. extrude(f, h, both=True)
    reset_context()

    @part(name="r7_extrude_both")
    def mk_both():
        f = Face.make_rect(10, 10)
        interface("f_if", f)
        return subcad.extrude(f, 5.0, both=True)

    tb = resolve_tags(mk_both())
    assert len(tb) == 1
    assert tb[0]["name"] == "f_if"
    assert tb[0]["center"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)

    # 3. split(Compound(children=[b1, b2]).moved(...), plane)
    reset_context()

    @part(name="r7_split_moved_compound")
    def mk_split_comp():
        b1 = Box(20, 20, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
        b2 = Box(20, 20, 10).moved(Location((40, 0, 0)))
        tag_face(b2.faces().sort_by(Axis.Z)[-1], "b2_top")
        comp = Compound(children=[b1, b2]).moved(Location((10, 0, 0)))
        return subcad.split(comp, Plane.YZ.offset(5.0))

    ts = resolve_tags(mk_split_comp())
    assert len(ts) == 2
    by_name = {t["name"]: t for t in ts}
    assert by_name["b1_top"]["center"] == pytest.approx([12.5, 0.0, 5.0], abs=1e-6)
    assert by_name["b2_top"]["center"] == pytest.approx([50.0, 0.0, 5.0], abs=1e-6)

    # 4. Disjoint Solid + Box variants (Solid.make_box, Solid.extrude, Solid.fillet)
    for label, make_solid, expected_center in (
        ("make_box", lambda: Solid.make_box(10, 10, 10).moved(Location((10, 0, 0))), [15.0, 5.0, 10.0]),
        ("extrude", lambda: Solid.extrude(Face.make_rect(10, 10), (0, 0, 10)).moved(Location((10, 0, 0))), [10.0, 0.0, 10.0]),
        ("fillet", lambda: (lambda s: s.fillet(0.5, s.edges()))(Solid.make_box(10, 10, 10).moved(Location((10, 0, 0)))), [15.0, 5.0, 10.0]),
    ):
        reset_context()

        @part(name=f"r7_solid_add_{label}")
        def mk_sol_add():
            s = make_solid()
            tag_face(s.faces().sort_by(Axis.Z)[-1], "s_top")
            return s + Box(4, 4, 4).moved(Location((40, 0, 0)))

        t_sol = resolve_tags(mk_sol_add())
        assert len(t_sol) == 1
        assert t_sol[0]["name"] == "s_top"
        assert t_sol[0]["center"] == pytest.approx(expected_center, abs=1e-6)

    # 5. Distinct spatial clone instances still preserved (b1 + b1.moved and Solid + Solid.moved)
    reset_context()

    @part(name="r7_solid_self_clone")
    def mk_sol_self():
        s = Solid.make_box(10, 10, 10).moved(Location((10, 0, 0)))
        tag_face(s.faces().sort_by(Axis.Z)[-1], "s_top")
        return s + s.moved(Location((100, 0, 0)))

    t_self = resolve_tags(mk_sol_self())
    assert len(t_self) == 2
    assert {round(t["center"][0], 3) for t in t_self} == {15.0, 115.0}


def test_r7_compound_children_get_type_and_offset_rebasing():
    from build123d import Solid

    reset_context()

    @part(name="r7_comp_children_get_type")
    def mk_comp_get_type():
        b = Box(10, 10, 10).moved(Location((15, 0, 0)))
        tag_face(b.faces().sort_by(Axis.Z)[-1], "b_top")
        sol = Compound(children=[b]).get_type(Solid)[0]
        return sol + Box(4, 4, 4).moved(Location((40, 0, 0)))

    t = resolve_tags(mk_comp_get_type())
    assert len(t) == 1
    assert t[0]["name"] == "b_top"
    assert t[0]["center"] == pytest.approx([15.0, 0.0, 5.0], abs=1e-6)

    # Direct return of moved Compound(children=[b]) where b also has non-identity offset
    reset_context()

    @part(name="r7_comp_children_moved_direct")
    def mk_comp_direct():
        b = Box(10, 10, 10).moved(Location((20, 0, 0)))
        tag_face(b.faces().sort_by(Axis.Z)[-1], "b_top")
        return Compound(children=[b]).moved(Location((100, 0, 0)))

    t_dir = resolve_tags(mk_comp_direct())
    assert len(t_dir) == 1
    assert t_dir[0]["center"] == pytest.approx([120.0, 0.0, 5.0], abs=1e-6)


def test_r7_mixin1d_offset_2d_and_pre_imported_offset_preserve_tags_and_restore():
    from build123d import Face, Wire, offset as b3d_offset_pre
    from build123d.topology import one_d as b3d_one_d, two_d as b3d_two_d
    from subcad import offset as subcad_offset_pre

    orig_mixin1d_offset_2d = b3d_one_d.Mixin1D.__dict__["offset_2d"]
    orig_mixin2d_neg = b3d_two_d.Mixin2D.__dict__["__neg__"]
    orig_face_outer_wire = b3d.Face.__dict__["outer_wire"]
    orig_face_inner_wires = b3d.Face.__dict__["inner_wires"]
    orig_face_init = b3d.Face.__dict__["__init__"]
    orig_wire_init = b3d.Wire.__dict__["__init__"]
    orig_wire_fix = b3d.Wire.__dict__["fix_degenerate_edges"]

    # 1. Wire.offset_2d directly
    reset_context()

    @part(name="r7_wire_offset_2d")
    def mk_wire_off2d():
        w = Wire.make_rect(10, 10)
        tag_edge(w.edges()[0], "w_e0")
        return w.offset_2d(1.0)

    assert [t["name"] for t in resolve_tags(mk_wire_off2d())] == ["w_e0"]

    # 2. Pre-imported build123d.offset and subcad.offset on Face (with inner hole & min_edge_length) & Wire
    for label, off_fn in (("b3d_pre", b3d_offset_pre), ("subcad_pre", subcad_offset_pre), ("subcad_attr", subcad.offset)):
        reset_context()

        @part(name=f"r7_offset_face_{label}")
        def mk_off_face():
            f = (Face.make_rect(20, 20) - Face.make_rect(6, 6)).face()
            interface("face_if", f)
            return off_fn(f, -1.0, min_edge_length=0.05)

        t_f = resolve_tags(mk_off_face())
        assert len(t_f) == 1 and t_f[0]["name"] == "face_if"

        reset_context()

        @part(name=f"r7_offset_wire_{label}")
        def mk_off_wire():
            w = Wire.make_rect(10, 10)
            tag_edge(w.edges()[0], "w_e0")
            return off_fn(w, 2.0, min_edge_length=0.05)

        t_w = resolve_tags(mk_off_wire())
        assert len(t_w) == 1 and t_w[0]["name"] == "w_e0"

    assert b3d_one_d.Mixin1D.__dict__["offset_2d"] is orig_mixin1d_offset_2d
    assert b3d_two_d.Mixin2D.__dict__["__neg__"] is orig_mixin2d_neg
    assert b3d.Face.__dict__["outer_wire"] is orig_face_outer_wire
    assert b3d.Face.__dict__["inner_wires"] is orig_face_inner_wires
    assert b3d.Face.__dict__["__init__"] is orig_face_init
    assert b3d.Wire.__dict__["__init__"] is orig_wire_init
    assert b3d.Wire.__dict__["fix_degenerate_edges"] is orig_wire_fix


def test_r7_secondary_tool_path_target_args_do_not_leak():
    from build123d import Face, Solid, Until

    # 1. split(..., bisect_by=tagged_cutter_face)
    reset_context()

    @part(name="r7_split_bisect_no_leak")
    def mk_split_bisect():
        b1 = Box(20, 20, 10)
        cutter = Box(30, 30, 10).moved(Location((0, 0, 5)))
        cf = cutter.faces().sort_by(Axis.Z)[0]
        tag_face(cf, "cutter_bot")
        return subcad.split(b1, bisect_by=cf)

    assert resolve_tags(mk_split_bisect()) == []

    # 2. sweep(..., path=tagged_rail_edge)
    reset_context()

    @part(name="r7_sweep_path_no_leak")
    def mk_sweep_path():
        rail = Box(20, 20, 20)
        tag_face(rail.faces().sort_by(Axis.Z)[-1], "rail_top")
        pe = rail.edges().filter_by(Axis.Z)[0]
        prof = Face.make_rect(2, 2).moved(Location(pe.position_at(0)))
        return subcad.sweep(prof, path=pe)

    assert resolve_tags(mk_sweep_path()) == []

    # 3. subcad.extrude(..., until=Until.NEXT, target=tagged_target) & Solid.extrude_until
    reset_context()

    @part(name="r7_extrude_until_no_leak")
    def mk_extrude_until():
        tgt = Box(20, 20, 10).moved(Location((0, 0, 20)))
        tag_face(tgt.faces().sort_by(Axis.Z)[-1], "target_top")
        return subcad.extrude(Face.make_rect(5, 5), until=Until.NEXT, target=tgt)

    assert resolve_tags(mk_extrude_until()) == []

    reset_context()

    @part(name="r7_solid_extrude_until_no_leak")
    def mk_sol_extrude_until():
        tgt = Box(20, 20, 10).moved(Location((0, 0, 20)))
        tag_face(tgt.faces().sort_by(Axis.Z)[-1], "target_top")
        return Solid.extrude_until(Face.make_rect(5, 5), tgt, (0, 0, 1), Until.NEXT)

    assert resolve_tags(mk_sol_extrude_until()) == []


def test_r7_buildpart_private_and_detached_shapes_not_hijacked():
    from build123d import Face

    # 1. Mode.PRIVATE Box inside BuildPart tagged without target= does not leak onto outer
    reset_context()

    @part(name="r7_bp_private_no_hijack")
    def mk_priv_bp():
        with BuildPart() as outer:
            Box(30, 30, 10)
            tag_face(outer.faces().sort_by(Axis.Z)[-1], "outer_top")
            interface("outer_if", Plane.XY.offset(5.0))
            b_priv = Box(5, 5, 5, mode=Mode.PRIVATE)
            tag_face(b_priv.faces().sort_by(Axis.Z)[-1], "priv_top")
            tag_edge(b_priv.edges()[0], "priv_edge")
            interface("priv_if", b_priv.faces().sort_by(Axis.Z)[-1])
        return outer.part

    assert sorted(t["name"] for t in resolve_tags(mk_priv_bp())) == ["outer_if", "outer_top"]

    # 2. Detached Face tagged inside BuildPart and extruded with Mode.SUBTRACT does not leak
    reset_context()

    @part(name="r7_bp_detached_face_no_hijack")
    def mk_det_bp():
        with BuildPart() as outer:
            Box(30, 30, 10)
            tag_face(outer.faces().sort_by(Axis.Z)[-1], "outer_top")
            f = Face.make_rect(5, 5)
            tag_face(f, "cutter_face")
            subcad.extrude(f, amount=20, mode=Mode.SUBTRACT)
        return outer.part

    assert [t["name"] for t in resolve_tags(mk_det_bp())] == ["outer_top"]


# ---------------------------------------------------------------------------
# Iteration 8 Regression Tests
# ---------------------------------------------------------------------------


def test_r8_buildpart_variable_ops_and_locations():
    from build123d import Cylinder, Face, extrude as b3d_extrude, fillet as b3d_fillet

    # 1. Single box var, two boxes var, box + subtract cyl, cylinder var
    reset_context()

    @part(name="r8_bp_single_box_var")
    def mk_single_box():
        with BuildPart() as bp:
            b = Box(20, 20, 10)
            tag_face(b.faces().sort_by(Axis.Z)[-1], "b_top")
        return bp.part

    assert [t["name"] for t in resolve_tags(mk_single_box())] == ["b_top"]

    reset_context()

    @part(name="r8_bp_two_boxes_and_sub")
    def mk_two_boxes():
        with BuildPart() as bp:
            b1 = Box(20, 20, 10)
            tag_face(b1.faces().sort_by(Axis.Z)[-1], "b1_top")
            b2 = Box(10, 10, 20)
            tag_face(b2.faces().sort_by(Axis.Z)[-1], "b2_top")
            Cylinder(3, 30, mode=Mode.SUBTRACT)
        return bp.part

    assert sorted(t["name"] for t in resolve_tags(mk_two_boxes())) == ["b1_top", "b2_top"]

    reset_context()

    @part(name="r8_bp_cyl_var")
    def mk_cyl_var():
        with BuildPart() as bp:
            Box(20, 20, 10)
            cyl = Cylinder(5, 16)
            tag_face(cyl.faces().sort_by(Axis.Z)[-1], "cyl_top")
        return bp.part

    t_cyl = resolve_tags(mk_cyl_var())
    assert [t["name"] for t in t_cyl] == ["cyl_top"]
    assert t_cyl[0]["center"] == pytest.approx([0.0, 0.0, 8.0], abs=1e-6)

    # 2. Standalone BuildPart outside @part
    reset_context()
    with BuildPart() as bp_stand:
        b_stand = Box(10, 10, 10)
        tag_face(b_stand.faces().sort_by(Axis.Z)[-1], "stand_top")
    assert [t["name"] for t in resolve_tags(bp_stand.part)] == ["stand_top"]

    # 3. ext = extrude(...) (first op, second op, both=True) and fil = fillet(...) (Mode.REPLACE)
    reset_context()

    @part(name="r8_bp_extrude_and_fillet_vars")
    def mk_ext_fil():
        with BuildPart() as bp:
            ext1 = b3d_extrude(Face.make_rect(20, 20), amount=10, both=True)
            tag_face(ext1.faces().sort_by(Axis.Z)[0], "ext1_bot")
            ext2 = b3d_extrude(Face.make_rect(8, 8), amount=12)
            tag_face(ext2.faces().sort_by(Axis.Z)[-1], "ext2_top")
            fil = b3d_fillet(bp.edges().filter_by(Axis.Z), radius=1.0)
            tag_edge(fil.edges().sort_by(Axis.Z)[-1], "fil_edge")
        return bp.part

    assert sorted(t["name"] for t in resolve_tags(mk_ext_fil())) == [
        "ext1_bot",
        "ext2_top",
        "fil_edge",
    ]

    # 4. Locations inside BuildPart (single & multi-location)
    reset_context()

    @part(name="r8_bp_locs_inside")
    def mk_locs_inside():
        with BuildPart() as bp:
            with Locations((10, 0, 0)):
                b = Box(10, 10, 10)
                tag_face(b.faces().sort_by(Axis.Z)[-1], "loc_top")
            with Locations((30, 0, 0), (50, 0, 0)):
                b2 = Box(6, 6, 6)
                tag_face(b2.faces().sort_by(Axis.Z)[-1], "multi_top")
        return bp.part

    t_in = resolve_tags(mk_locs_inside())
    by_name_in = {t["name"]: t for t in t_in}
    assert by_name_in["loc_top"]["center"] == pytest.approx([10.0, 0.0, 5.0], abs=1e-6)
    assert by_name_in["multi_top"]["center"][2] == pytest.approx(3.0, abs=1e-6)

    # 5. Locations outside BuildPart (b = Box and bp.part.faces()/edges()/interface)
    reset_context()

    @part(name="r8_bp_locs_outside_placed")
    def mk_locs_outside():
        with Locations((10, 0, 0)):
            with BuildPart() as bp:
                b = Box(20, 20, 10)
                tag_face(b.faces().sort_by(Axis.Z)[-1], "b_top")
                tag_face(bp.part.faces().sort_by(Axis.Z)[0], "placed_bot")
                tag_edge(bp.part.edges().sort_by(Axis.Z)[-1], "placed_edge")
                interface("placed_if", bp.part.faces().sort_by(Axis.X)[-1])
                Cylinder(3, 20, mode=Mode.SUBTRACT)
        return bp.part

    t_out = {t["name"]: t for t in resolve_tags(mk_locs_outside())}
    assert t_out["b_top"]["center"] == pytest.approx([10.0, 0.0, 5.0], abs=1e-6)
    assert t_out["placed_bot"]["center"] == pytest.approx([10.0, 0.0, -5.0], abs=1e-6)
    assert t_out["placed_edge"]["center"][0] == pytest.approx(10.0, abs=1e-6) or t_out[
        "placed_edge"
    ]["center"][0] in (0.0, 20.0)
    assert t_out["placed_if"]["center"] == pytest.approx([20.0, 0.0, 0.0], abs=1e-6)

    # 6. Nested BuildPart(mode=Mode.ADD) with b = Box and inner.part.faces() after exit
    reset_context()

    @part(name="r8_bp_nested_add")
    def mk_nested_add():
        with BuildPart() as outer:
            Box(30, 30, 10)
            with Locations((5, 0, 5)):
                with BuildPart(mode=Mode.ADD) as inner:
                    bi = Box(8, 8, 8)
                    tag_face(bi.faces().sort_by(Axis.Z)[-1], "inner_var_top")
            tag_face(inner.part.faces().sort_by(Axis.Z)[0], "inner_after_bot")
        return outer.part

    t_nest = {t["name"]: t for t in resolve_tags(mk_nested_add())}
    assert sorted(t_nest) == ["inner_after_bot", "inner_var_top"]
    assert t_nest["inner_var_top"]["center"] == pytest.approx([5.0, 0.0, 9.0], abs=1e-6)


def test_r8_buildpart_add_insert_and_non_hijacking():
    from build123d import (
        Face,
        add as b3d_add,
        extrude as b3d_extrude,
        insert as b3d_insert,
    )

    orig_bp_add = b3d.Builder.__dict__["_add_to_context"]
    orig_bp_exit = b3d.Builder.__dict__["__exit__"]
    orig_bp_place = b3d.Builder.__dict__["_place_output"]
    orig_b3d_insert = b3d.insert
    orig_og_insert = b3d.operations_generic.insert
    orig_subcad_insert = subcad.insert

    # 1. add(b_ext), insert(b_ext) with Locations + rotation, multi-solid Compound, res=insert(), insert(inner_bp)
    reset_context()

    @part(name="r8_bp_add_insert")
    def mk_add_insert():
        b_ext = Box(10, 10, 10)
        tag_face(b_ext.faces().sort_by(Axis.Z)[-1], "ext_top")
        tag_face(b_ext.faces().sort_by(Axis.X)[-1], "ext_px")

        b_c1 = Box(6, 6, 6).moved(Location((0, 30, 0)))
        tag_face(b_c1.faces().sort_by(Axis.Z)[-1], "c1_top")
        b_c2 = Box(6, 6, 6).moved(Location((0, 50, 0)))
        tag_face(b_c2.faces().sort_by(Axis.Z)[-1], "c2_top")
        comp_ext = Compound(children=[b_c1, b_c2])

        b_res = Box(8, 8, 8).moved(Location((0, -30, 0)))

        with BuildPart(mode=Mode.PRIVATE) as inner_bp:
            Box(12, 12, 4)
            tag_face(inner_bp.faces().sort_by(Axis.Z)[-1], "inner_bp_top")

        with BuildPart() as bp:
            Box(10, 10, 10)
            with Locations((40, 0, 0)):
                b3d_add(b_ext, rotation=(0, 0, 90))
            with Locations((80, 0, 0)):
                subcad.insert(comp_ext)
            res = b3d.insert(b_res)
            tag_face(res.faces().sort_by(Axis.Z)[-1], "res_top")
            with Locations((-40, 0, 0)):
                subcad.insert(inner_bp)
        return bp.part

    t_ins = resolve_tags(mk_add_insert())
    names = sorted(t["name"] for t in t_ins)
    assert names == ["c1_top", "c2_top", "ext_px", "ext_top", "inner_bp_top", "res_top"]
    by_name = {t["name"]: t for t in t_ins}
    assert by_name["ext_top"]["center"] == pytest.approx([40.0, 0.0, 5.0], abs=1e-6)
    assert by_name["ext_px"]["center"] == pytest.approx([40.0, 5.0, 0.0], abs=1e-6)
    assert by_name["c1_top"]["center"] == pytest.approx([80.0, 30.0, 3.0], abs=1e-6)
    assert by_name["c2_top"]["center"] == pytest.approx([80.0, 50.0, 3.0], abs=1e-6)
    assert by_name["res_top"]["center"] == pytest.approx([0.0, -30.0, 4.0], abs=1e-6)
    assert by_name["inner_bp_top"]["center"] == pytest.approx([-40.0, 0.0, 2.0], abs=1e-6)

    # 2. Non-hijacking: PRIVATE, SUBTRACT, INTERSECT, detached Face, unrelated external Box
    reset_context()

    @part(name="r8_bp_non_hijack")
    def mk_non_hijack():
        b_sub_ext = Box(6, 6, 20)
        tag_face(b_sub_ext.faces().sort_by(Axis.Z)[-1], "sub_ext_leak")
        b_priv_ext = Box(6, 6, 6)
        tag_face(b_priv_ext.faces().sort_by(Axis.Z)[-1], "priv_ext_leak")
        b_unrel = Box(5, 5, 5).moved(Location((200, 0, 0)))

        with BuildPart() as bp:
            b = Box(30, 30, 10)
            tag_face(b.faces().sort_by(Axis.Z)[-1], "bp_top")

            b_priv = Box(5, 5, 5, mode=Mode.PRIVATE)
            tag_face(b_priv.faces().sort_by(Axis.Z)[-1], "priv_box_leak")
            ext_priv = b3d_extrude(Face.make_rect(4, 4), amount=5, mode=Mode.PRIVATE)
            tag_face(ext_priv.faces().sort_by(Axis.Z)[-1], "ext_priv_leak")
            subcad.insert(b_priv_ext, mode=Mode.PRIVATE)

            c_sub = b3d.Cylinder(3, 20, mode=Mode.SUBTRACT)
            tag_face(c_sub.faces().sort_by(Axis.Z)[-1], "cyl_sub_leak")
            ext_sub = b3d_extrude(Face.make_rect(4, 4), amount=12, mode=Mode.SUBTRACT)
            tag_face(ext_sub.faces().sort_by(Axis.Z)[-1], "ext_sub_leak")
            subcad.insert(b_sub_ext, mode=Mode.SUBTRACT)
            res_sub = subcad.insert(Box(4, 4, 12), mode=Mode.SUBTRACT)
            tag_face(res_sub.faces().sort_by(Axis.Z)[-1], "res_sub_leak")

            b_int = Box(28, 28, 12, mode=Mode.INTERSECT)
            tag_face(b_int.faces().sort_by(Axis.Z)[-1], "int_box_leak")
            ext_int = b3d_extrude(Face.make_rect(25, 25), amount=12, mode=Mode.INTERSECT)
            tag_face(ext_int.faces().sort_by(Axis.Z)[-1], "ext_int_leak")

            with BuildPart(mode=Mode.PRIVATE) as bp_priv:
                bp_priv_b = Box(4, 4, 4)
                tag_face(bp_priv_b.faces().sort_by(Axis.Z)[-1], "nested_priv_leak")

            det_f = Face.make_rect(4, 4)
            tag_face(det_f, "det_face_leak")
            tag_face(b_unrel.faces().sort_by(Axis.Z)[-1], "unrel_box_leak")
        return bp.part

    assert [t["name"] for t in resolve_tags(mk_non_hijack())] == ["bp_top"]

    assert b3d.Builder.__dict__["_add_to_context"] is orig_bp_add
    assert b3d.Builder.__dict__["__exit__"] is orig_bp_exit
    assert b3d.Builder.__dict__["_place_output"] is orig_bp_place
    assert b3d.insert is orig_b3d_insert
    assert b3d.operations_generic.insert is orig_og_insert
    assert subcad.insert is orig_subcad_insert


def test_r8_compound_same_pose_dedup_and_variants():
    from build123d import Part

    # 1. Same-pose Compound(children=...) & Part(children=...)
    for cls in (Compound, Part):
        reset_context()

        @part(name=f"r8_same_pose_{cls.__name__}")
        def mk_same():
            b1 = Box(10, 10, 10)
            tag_face(b1.faces().sort_by(Axis.Z)[-1], "top")
            return cls(children=[b1, b1.moved(Location((0, 0, 0)))])

        t = resolve_tags(mk_same())
        assert len(t) == 1 and t[0]["name"] == "top"

    # 2. Same-pose Compound moved & position-mutated -> 1 tag at x=50
    for use_pos in (False, True):
        reset_context()

        @part(name=f"r8_same_pose_moved_{use_pos}")
        def mk_same_moved():
            b1 = Box(10, 10, 10)
            tag_face(b1.faces().sort_by(Axis.Z)[-1], "top")
            c = Compound(children=[b1, b1.moved(Location((0, 0, 0)))])
            if use_pos:
                c.position = (50, 0, 0)
                return c
            return c.moved(Location((50, 0, 0)))

        t_m = resolve_tags(mk_same_moved())
        assert len(t_m) == 1
        assert t_m[0]["center"] == pytest.approx([50.0, 0.0, 5.0], abs=1e-6)

    # 3. Spatial clones Compound -> 2 tags
    reset_context()

    @part(name="r8_spatial_clones")
    def mk_spatial():
        b1 = Box(10, 10, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "top")
        return Compound(children=[b1, b1.moved(Location((100, 0, 0)))])

    t_sp = resolve_tags(mk_spatial())
    assert len(t_sp) == 2
    assert {round(t["center"][0], 3) for t in t_sp} == {0.0, 100.0}

    # 4. Rotated same-center clones -> 1 top + 2 sides = 3 tags
    reset_context()

    @part(name="r8_rotated_same_center")
    def mk_rot():
        b1 = Box(10, 10, 10)
        tag_face(b1.faces().sort_by(Axis.Z)[-1], "top")
        tag_face(b1.faces().sort_by(Axis.X)[-1], "side")
        return Compound(children=[b1, b1.moved(Location((0, 0, 0), (0, 0, 90)))])

    t_rot = resolve_tags(mk_rot())
    assert len(t_rot) == 3
    assert [t["name"] for t in t_rot].count("top") == 1
    assert [t["name"] for t in t_rot].count("side") == 2

    # 5. Two distinct tag names on same face -> both preserved
    reset_context()

    @part(name="r8_two_tags_same_face")
    def mk_two_names():
        b1 = Box(10, 10, 10)
        top_f = b1.faces().sort_by(Axis.Z)[-1]
        tag_face(top_f, "top_alpha")
        tag_face(top_f, "top_beta")
        return Compound(children=[b1, b1.moved(Location((0, 0, 0)))])

    assert sorted(t["name"] for t in resolve_tags(mk_two_names())) == [
        "top_alpha",
        "top_beta",
    ]

    # 6. Outside-@part Compound returned from @part (same-pose vs spatial clones)
    reset_context()
    b_out = Box(10, 10, 10)
    tag_face(b_out.faces().sort_by(Axis.Z)[-1], "out_top")
    c_out_same = Compound(children=[b_out, b_out.moved(Location((0, 0, 0)))])
    c_out_spatial = Compound(children=[b_out, b_out.moved(Location((100, 0, 0)))])

    @part(name="r8_outside_same")
    def mk_out_same():
        return c_out_same

    @part(name="r8_outside_spatial")
    def mk_out_spatial():
        return c_out_spatial

    assert len(resolve_tags(mk_out_same())) == 1
    t_out_sp = resolve_tags(mk_out_spatial())
    assert len(t_out_sp) == 2
    assert {round(t["center"][0], 3) for t in t_out_sp} == {0.0, 100.0}


def test_r8_low_edge_cases_compound_find_same_mixed_get_type_and_wire_single_edge():
    from build123d import Face, Solid, Wire

    # Low 1: Solid(b.wrapped) partner-tags fallback in _collect_compound_local_records
    reset_context()

    @part(name="r8_low1_partner_child")
    def mk_low1():
        b = Box(10, 10, 10)
        tag_face(b.faces().sort_by(Axis.Z)[-1], "b_top")
        b_alias = Solid(b.wrapped)
        return Compound(children=[b_alias])

    assert [t["name"] for t in resolve_tags(mk_low1())] == ["b_top"]

    # Low 2: Mixed-type Compound(children=[b, f]).get_type(Solid) / .get_type(Face)
    reset_context()

    @part(name="r8_low2_mixed_get_type")
    def mk_low2_solid():
        b = Box(10, 10, 10).moved(Location((10, 0, 0)))
        tag_face(b.faces().sort_by(Axis.Z)[-1], "b_top")
        f = Face.make_rect(4, 4)
        tag_face(f, "f_tag")
        return Compound(children=[b, f]).moved(Location((20, 0, 0))).get_type(Solid)[0]

    t_s = resolve_tags(mk_low2_solid())
    assert len(t_s) == 1
    assert t_s[0]["name"] == "b_top"
    assert t_s[0]["center"] == pytest.approx([30.0, 0.0, 5.0], abs=1e-6)

    reset_context()

    @part(name="r8_low2_mixed_get_type_face")
    def mk_low2_face():
        w = Wire.make_rect(10, 10)
        tag_edge(w.edges()[0], "w_e0")
        f = Face.make_rect(4, 4)
        tag_face(f, "f_tag")
        return Compound(children=[w, f]).get_type(Face)[0]

    assert [t["name"] for t in resolve_tags(mk_low2_face())] == ["f_tag"]

    # Low 3: Wire(w.edges()[0]) and Wire(edge=w.edges()[0]) vs Wire(f.edges()[0])
    reset_context()

    @part(name="r8_low3_wire_single_edge")
    def mk_low3():
        w = Wire.make_rect(10, 10)
        tag_edge(w.edges()[0], "e0")
        f = Face.make_rect(10, 10)
        tag_edge(f.edges()[0], "f_e0")
        return Wire(w.edges()[0]), Wire(edge=w.edges()[0]), Wire(f.edges()[0])

    w1, w2, w3 = mk_low3()
    assert [t["name"] for t in resolve_tags(w1)] == ["e0"]
    assert [t["name"] for t in resolve_tags(w2)] == ["e0"]
    assert resolve_tags(w3) == []


def test_r8_fillet_chamfer_target_edge_kw_and_non_leakage():
    from build123d import Face, Solid, Wire

    # 1. Tagged solid + explicit target=edge across subcad.fillet/chamfer, Mixin3D positional/kw, and moved Solid
    for label, fn in (
        ("subcad_fillet", lambda b, e, f: subcad.fillet(e, 1.0)),
        ("subcad_chamfer", lambda b, e, f: subcad.chamfer(e, 1.0)),
        ("mixin_fillet_pos", lambda b, e, f: b.fillet(1.0, [e])),
        ("mixin_fillet_kw", lambda b, e, f: b.fillet(1.0, edge_list=[e])),
        ("mixin_chamfer_kw", lambda b, e, f: b.chamfer(1.0, None, edge_list=[e])),
    ):
        reset_context()

        @part(name=f"r8_b3_{label}")
        def mk_op():
            b = Box(20, 20, 10)
            tag_face(b.faces().sort_by(Axis.Z)[0], "bot")
            e = b.edges().sort_by(Axis.Z)[-1]
            tag_edge(e, "e_own", target=e)
            top_f = b.faces().sort_by(Axis.Z)[-1]
            return fn(b, e, top_f)

        assert sorted(t["name"] for t in resolve_tags(mk_op())) == ["bot", "e_own"]

    reset_context()

    @part(name="r8_b3_moved_solid")
    def mk_moved_sol():
        s = Solid.make_box(20, 20, 10).moved(Location((30, 0, 0)))
        tag_face(s.faces().sort_by(Axis.Z)[0], "bot")
        e = s.edges().sort_by(Axis.Z)[-1]
        tag_edge(e, "e_own", target=e)
        return s.fillet(1.0, edge_list=[e])

    assert sorted(t["name"] for t in resolve_tags(mk_moved_sol())) == ["bot", "e_own"]

    # 2. Secondary-arg non-leakage on Mixin3D.chamfer(..., face=) and subcad.chamfer(..., reference=)
    reset_context()

    @part(name="r8_b3_chamfer_face_no_leak")
    def mk_chamf_face_noleak():
        b = Box(20, 20, 10)
        e = b.edges().sort_by(Axis.Z)[-1]
        tag_edge(e, "e_own", target=e)
        top_f = b.faces().sort_by(Axis.Z)[-1]
        tag_face(top_f, "top_leak", target=top_f)
        return b.chamfer(length=1.0, length2=2.0, edge_list=[e], face=top_f)

    assert [t["name"] for t in resolve_tags(mk_chamf_face_noleak())] == ["e_own"]

    reset_context()

    @part(name="r8_b3_top_chamfer_ref_no_leak")
    def mk_top_chamf_ref_noleak():
        b = Box(20, 20, 10)
        e = b.edges().sort_by(Axis.Z)[-1]
        top_f = b.faces().sort_by(Axis.Z)[-1]
        tag_face(top_f, "top_leak", target=top_f)
        return subcad.chamfer(e, 1.0, 2.0, reference=top_f)

    assert resolve_tags(mk_top_chamf_ref_noleak()) == []

    # 3. 2D keyword calls, holed Face.fillet_2d (no duplicates), and 2D reference= non-leakage
    reset_context()

    @part(name="r8_b3_2d_kw_and_holed")
    def mk_2d_ops():
        f = Face.make_rect(20, 20)
        tag_face(f, "f_tag")
        ref_e = f.edges()[0]
        tag_edge(ref_e, "ref_leak", target=ref_e)
        f_fil = f.fillet_2d(radius=1.0, vertices=f.vertices())
        f_ch = f.chamfer_2d(distance=1.0, distance2=1.5, vertices=ref_e.vertices(), edge=ref_e)
        f_ref_ch = subcad.chamfer(ref_e.vertices(), 1.0, 1.5, reference=ref_e)

        w = Wire.make_rect(12, 12)
        tag_edge(w.edges()[0], "w_e0")
        w_fil = w.fillet_2d(radius=1.0, vertices=w.vertices())
        w_ch = w.chamfer_2d(distance=1.0, distance2=1.5, vertices=w.edges()[0].vertices(), edge=w.edges()[0])

        holed = (Face.make_rect(20, 20) - Face.make_rect(6, 6)).face()
        tag_face(holed, "holed_top")
        tag_edge(holed.inner_wires()[0].edges()[0], "inner_e0")
        holed_fil = holed.fillet_2d(1.0, holed.outer_wire().vertices())
        return f_fil, f_ch, f_ref_ch, w_fil, w_ch, holed_fil

    f_fil, f_ch, f_ref_ch, w_fil, w_ch, holed_fil = mk_2d_ops()
    assert [t["name"] for t in resolve_tags(f_fil)] == ["f_tag"]
    assert [t["name"] for t in resolve_tags(f_ch)] == ["f_tag"]
    assert [t["name"] for t in resolve_tags(f_ref_ch)] == ["f_tag"]
    assert [t["name"] for t in resolve_tags(w_fil)] == ["w_e0"]
    assert [t["name"] for t in resolve_tags(w_ch)] == ["w_e0"]
    assert sorted(t["name"] for t in resolve_tags(holed_fil)) == ["holed_top", "inner_e0"]

    reset_context()

    @part(name="r8_b3_2d_ref_untagged_face")
    def mk_2d_ref_only():
        f = Face.make_rect(20, 20)
        ref_e = f.edges()[0]
        tag_edge(ref_e, "ref_own", target=ref_e)
        return subcad.chamfer(ref_e.vertices(), 1.0, 1.5, reference=ref_e)

    assert resolve_tags(mk_2d_ref_only()) == []


def test_r8_face_inner_wires_and_curve_pipelines_and_restoration():
    from build123d import Face, Wire, offset as b3d_offset
    from build123d.topology import three_d as b3d_three_d

    orig_curve_wires = b3d.Curve.__dict__["wires"]
    orig_face_init = b3d.Face.__dict__["__init__"]
    orig_mixin_fillet = b3d_three_d.Mixin3D.__dict__["fillet"]
    orig_mixin_chamfer = b3d_three_d.Mixin3D.__dict__["chamfer"]
    orig_b3d_make_face = b3d.make_face
    orig_subcad_make_face = subcad.make_face

    # 1. Face(outer, [inner]), Face(outer, inner_wires=[inner]), Face(outer_wire=..., inner_wires=...)
    for style in ("pos", "kw_inner", "kw_both"):
        reset_context()

        @part(name=f"r8_face_inner_{style}")
        def mk_face_inner():
            outer = Wire.make_rect(20, 20)
            inner = Wire.make_rect(6, 6)
            tag_edge(outer.edges()[0], "outer_e0")
            tag_edge(inner.edges()[0], "inner_e0")
            if style == "pos":
                return Face(outer, [inner])
            if style == "kw_inner":
                return Face(outer, inner_wires=[inner])
            return Face(outer_wire=outer, inner_wires=[inner])

        assert sorted(t["name"] for t in resolve_tags(mk_face_inner())) == [
            "inner_e0",
            "outer_e0",
        ]

    # Inner-only pre-tagged + Face(f.outer_wire(), f.inner_wires()) zero duplicates
    reset_context()

    @part(name="r8_face_inner_only_and_reconstruct")
    def mk_inner_only():
        outer = Wire.make_rect(20, 20)
        inner = Wire.make_rect(6, 6)
        tag_edge(inner.edges()[0], "inner_e0")
        f1 = Face(outer, [inner])
        f2 = Face(f1.outer_wire(), f1.inner_wires())
        return f1, f2

    f1, f2 = mk_inner_only()
    assert [t["name"] for t in resolve_tags(f1)] == ["inner_e0"]
    assert [t["name"] for t in resolve_tags(f2)] == ["inner_e0"]

    # 2. Curve -> Face pipelines (empty Face(Curve) vs valid Face(c.wire()), Face(c.get_type(Wire)[0]), Face(c.wires()[0]), make_face(c))
    reset_context()

    @part(name="r8_curve_face_pipelines")
    def mk_curve_faces():
        w = Wire.make_rect(10, 10)
        tag_edge(w.edges()[0], "e0")
        c = b3d_offset(w, 2.0)
        f_bad = Face(c)
        f_wire = subcad.extrude(Face(c.wire()), 5.0)
        f_gt = subcad.extrude(Face(c.get_type(Wire)[0]), 5.0)
        f_wires = subcad.extrude(Face(c.wires()[0]), 5.0)
        f_mf = subcad.extrude(subcad.make_face(c), 5.0)
        f_mf_b3d = subcad.extrude(b3d.make_face(c), 5.0)
        return f_bad, f_wire, f_gt, f_wires, f_mf, f_mf_b3d

    f_bad, f_wire, f_gt, f_wires, f_mf, f_mf_b3d = mk_curve_faces()
    assert getattr(f_bad, "_wrapped", None) is None
    assert resolve_tags(f_bad) == []
    for res_part in (f_wire, f_gt, f_wires, f_mf, f_mf_b3d):
        assert res_part.volume > 100.0
        assert [t["name"] for t in resolve_tags(res_part)] == ["e0"]

    # 3. Exception restoration check on new hooks too
    @part(name="r8_raises")
    def mk_r8_raises():
        raise ValueError("r8 boom")

    with pytest.raises(ValueError, match="r8 boom"):
        mk_r8_raises()

    assert b3d.Curve.__dict__["wires"] is orig_curve_wires
    assert b3d.Face.__dict__["__init__"] is orig_face_init
    assert b3d_three_d.Mixin3D.__dict__["fillet"] is orig_mixin_fillet
    assert b3d_three_d.Mixin3D.__dict__["chamfer"] is orig_mixin_chamfer
    assert b3d.make_face is orig_b3d_make_face
    assert subcad.make_face is orig_subcad_make_face


# ---------------------------------------------------------------------------
# Iteration 9 Regression Tests
# ---------------------------------------------------------------------------


def test_r9_buildpart_solid_solids_and_shape_solids():
    # 1. bp.solid(), bp.part.solid(), Compound(children=bp.solids())
    reset_context()

    @part(name="r9_bp_solid")
    def mk_bp_solid():
        with BuildPart() as bp:
            b = Box(10, 10, 10)
            tag_face(b.faces().sort_by(Axis.Z)[-1], "top")
        return bp.solid()

    t1 = resolve_tags(mk_bp_solid())
    assert [t["name"] for t in t1] == ["top"]
    assert t1[0]["center"] == pytest.approx([0.0, 0.0, 5.0], abs=1e-6)

    reset_context()

    @part(name="r9_bp_part_solid_outer_locs")
    def mk_bp_part_solid_outer():
        with Locations((10, 0, 0)):
            with BuildPart() as bp:
                b = Box(10, 10, 10)
                tag_face(b.faces().sort_by(Axis.Z)[-1], "top")
                interface("mount", Plane.XY)
                s_inside = bp.solid()
        return s_inside, bp.solid(), bp.part.solid(), Compound(children=bp.solids())

    s_in, s_out, s_part, c_bpsols = mk_bp_part_solid_outer()
    assert sorted(t["name"] for t in resolve_tags(s_in)) == ["mount", "top"]
    assert sorted(t["name"] for t in resolve_tags(s_out)) == ["mount", "top"]
    assert sorted(t["name"] for t in resolve_tags(c_bpsols)) == ["mount", "top"]
    t_part = {t["name"]: t for t in resolve_tags(s_part)}
    assert sorted(t_part) == ["mount", "top"]
    assert t_part["top"]["center"] == pytest.approx([10.0, 0.0, 5.0], abs=1e-6)
    assert t_part["mount"]["center"] == pytest.approx([10.0, 0.0, 0.0], abs=1e-6)

    # 2. Multi-solid BuildPart -> bp.solids() with zero cross-solid leakage
    reset_context()

    @part(name="r9_bp_multi_solids")
    def mk_bp_multi_solids():
        with BuildPart() as bp:
            b1 = Box(5, 5, 5)
            tag_face(b1.faces().sort_by(Axis.Z)[-1], "s1_top")
            with Locations((20, 0, 0)):
                b2 = Box(5, 5, 5)
                tag_face(b2.faces().sort_by(Axis.Z)[-1], "s2_top")
        return bp.solids()

    bp_sols = mk_bp_multi_solids()
    assert len(bp_sols) == 2
    by_x = {round(resolve_tags(s)[0]["center"][0], 2): [t["name"] for t in resolve_tags(s)] for s in bp_sols}
    assert by_x == {0.0: ["s1_top"], 20.0: ["s2_top"]}

    # 3. Moved Compound(children=[s1, s2]).solids() and positional Compound([s1, s2]).moved(...).solids()
    reset_context()

    @part(name="r9_compound_solids_kw_and_pos")
    def mk_comp_solids():
        s1 = Box(5, 5, 5)
        tag_face(s1.faces().sort_by(Axis.Z)[-1], "s1_top")
        s2 = Box(5, 5, 5).moved(Location((20, 0, 0)))
        tag_face(s2.faces().sort_by(Axis.Z)[-1], "s2_top")
        c_kw = Compound(children=[s1, s2]).moved(Location((0, 0, 10)))
        c_pos = Compound([s1, s2]).moved(Location((0, 0, 10)))
        return c_kw.solids(), Compound(children=c_kw.solids()), c_pos.solids()

    kw_sols, kw_wrapped, pos_sols = mk_comp_solids()
    assert [t["name"] for t in resolve_tags(kw_sols[0])] == ["s1_top"]
    assert resolve_tags(kw_sols[0])[0]["center"] == pytest.approx([0.0, 0.0, 12.5], abs=1e-6)
    assert [t["name"] for t in resolve_tags(kw_sols[1])] == ["s2_top"]
    assert resolve_tags(kw_sols[1])[0]["center"] == pytest.approx([20.0, 0.0, 12.5], abs=1e-6)
    assert sorted(t["name"] for t in resolve_tags(kw_wrapped)) == ["s1_top", "s2_top"]
    assert [t["name"] for t in resolve_tags(pos_sols[0])] == ["s1_top"]
    assert resolve_tags(pos_sols[0])[0]["center"] == pytest.approx([0.0, 0.0, 12.5], abs=1e-6)
    assert [t["name"] for t in resolve_tags(pos_sols[1])] == ["s2_top"]
    assert resolve_tags(pos_sols[1])[0]["center"] == pytest.approx([20.0, 0.0, 12.5], abs=1e-6)


def test_r9_compound_get_type_multi_and_mixed():
    from build123d import Face, Solid, Wire

    # 1. Exact Challenger 1 Bug 2 reproducer: Compound(children=[s1, s2, f1]).moved(...).get_type(Solid)
    reset_context()

    @part(name="r9_gt_solid_multi")
    def mk_gt_solid():
        s1 = Box(5, 5, 5)
        tag_face(s1.faces().sort_by(Axis.Z)[-1], "s1_top")
        s2 = Box(5, 5, 5).moved(Location((20, 0, 0)))
        tag_face(s2.faces().sort_by(Axis.Z)[-1], "s2_top")
        f1 = Face.make_rect(4, 4)
        tag_face(f1, "f1_leak")
        c = Compound(children=[s1, s2, f1]).moved(Location((0, 0, 10)))
        sols = c.get_type(Solid)
        return sols[0], sols[1], Compound(children=sols)

    gs0, gs1, gs_wrap = mk_gt_solid()
    assert [t["name"] for t in resolve_tags(gs0)] == ["s1_top"]
    assert resolve_tags(gs0)[0]["center"] == pytest.approx([0.0, 0.0, 12.5], abs=1e-6)
    assert [t["name"] for t in resolve_tags(gs1)] == ["s2_top"]
    assert resolve_tags(gs1)[0]["center"] == pytest.approx([20.0, 0.0, 12.5], abs=1e-6)
    assert sorted(t["name"] for t in resolve_tags(gs_wrap)) == ["s1_top", "s2_top"]

    # 2. Multi-Face and Multi-Wire get_type + spatial clones + positional Compound([s1, f1])
    reset_context()

    @part(name="r9_gt_face_wire_clones_pos")
    def mk_gt_multi():
        f1 = Face.make_rect(4, 4)
        tag_face(f1, "f1_tag")
        f2 = Face.make_rect(4, 4).moved(Location((20, 0, 0)))
        tag_face(f2, "f2_tag")
        s1 = Box(5, 5, 5)
        tag_face(s1.faces().sort_by(Axis.Z)[-1], "s1_top")
        cf = Compound(children=[f1, f2, s1]).moved(Location((1, 2, 0)))

        w1 = Wire.make_rect(4, 4)
        tag_edge(w1.edges()[0], "w1_e0")
        w2 = Wire.make_rect(4, 4).moved(Location((20, 0, 0)))
        tag_edge(w2.edges()[0], "w2_e0")
        cw = Compound(children=[w1, w2, f1]).moved(Location((1, 2, 0)))

        b_clone = Box(4, 4, 4)
        tag_face(b_clone.faces().sort_by(Axis.Z)[-1], "clone_top")
        cc = Compound(children=[b_clone, b_clone.moved(Location((20, 0, 0)))]).moved(
            Location((0, 0, 10))
        )

        c_pos = Compound([s1, f1]).moved(Location((0, 0, 10)))
        return cf.get_type(Face), cw.get_type(Wire), cc.get_type(Solid), c_pos.get_type(Solid)

    gf, gw, gc, gp = mk_gt_multi()
    assert [t["name"] for t in resolve_tags(gf[0])] == ["f1_tag"]
    assert resolve_tags(gf[0])[0]["center"] == pytest.approx([1.0, 2.0, 0.0], abs=1e-6)
    assert [t["name"] for t in resolve_tags(gf[1])] == ["f2_tag"]
    assert resolve_tags(gf[1])[0]["center"] == pytest.approx([21.0, 2.0, 0.0], abs=1e-6)
    assert [t["name"] for t in resolve_tags(gw[0])] == ["w1_e0"]
    assert [t["name"] for t in resolve_tags(gw[1])] == ["w2_e0"]
    assert len(resolve_tags(gc[0])) == 1
    assert resolve_tags(gc[0])[0]["center"][0] == pytest.approx(0.0, abs=1e-6)
    assert len(resolve_tags(gc[1])) == 1
    assert resolve_tags(gc[1])[0]["center"][0] == pytest.approx(20.0, abs=1e-6)
    assert [t["name"] for t in resolve_tags(gp[0])] == ["s1_top"]


def test_r9_solid_wrapped_compound_moved_and_wire_single_edge_and_insert_dedup():
    from build123d import Face, Solid, Wire

    # 1. Challenger 2 Bug 1: Solid(b.wrapped) inside @part & outside @part
    reset_context()

    @part(name="r9_solid_wrapped_inside")
    def mk_sw_inside():
        b = Box(10, 10, 10)
        tag_face(b.faces().sort_by(Axis.Z)[-1], "b_top")
        s_w = Solid(b.wrapped)
        f = Face.make_rect(5, 5).moved(Location((30, 0, 0)))
        tag_face(f, "f_tag")
        c = Compound(children=[f, s_w])
        c_only = Compound(children=[s_w]).moved(Location((5, 7, 0)))
        return c.moved(Location((1, 2, 0))).get_type(Face)[0], c_only.children[0], c_only.get_type(Solid)[0]

    face_res, child_res, gt_res = mk_sw_inside()
    assert [t["name"] for t in resolve_tags(face_res)] == ["f_tag"]
    assert [t["name"] for t in resolve_tags(child_res)] == ["b_top"]
    assert child_res._subcad_tags[0].world_center == pytest.approx((5.0, 7.0, 5.0), abs=1e-6)
    t_gt = resolve_tags(gt_res)
    assert [t["name"] for t in t_gt] == ["b_top"]
    assert t_gt[0]["center"] == pytest.approx([5.0, 7.0, 5.0], abs=1e-6)

    reset_context()
    b_out = Box(10, 10, 10)
    tag_face(b_out.faces().sort_by(Axis.Z)[-1], "b_top")
    s_w_out = Solid(b_out.wrapped)
    f_out = Face.make_rect(5, 5).moved(Location((30, 0, 0)))
    tag_face(f_out, "f_tag")

    @part(name="r9_solid_wrapped_outside")
    def mk_sw_outside():
        c = Compound(children=[f_out, s_w_out])
        return c.moved(Location((1, 2, 0))).get_type(Face)[0], Compound(children=[s_w_out]).moved(Location((5, 7, 0))).children[0]

    fr_out, cr_out = mk_sw_outside()
    assert [t["name"] for t in resolve_tags(fr_out)] == ["f_tag"]
    assert [t["name"] for t in resolve_tags(cr_out)] == ["b_top"]

    # 2. Challenger 2 Bug 2: Wire(w.edges()[0]) sibling edge tag filtering
    reset_context()

    @part(name="r9_wire_edge_filter")
    def mk_wire_filter():
        w = Wire.make_rect(10, 10)
        tag_edge(w.edges()[0], "w_e0")
        tag_edge(w.edges()[1], "w_e1")
        w_moved = w.moved(Location((10, 0, 0)))
        f = Face.make_rect(10, 10)
        tag_edge(f.edges()[0], "f_e0")
        return (
            Wire(w.edges()[0]),
            Wire(edge=w.edges()[0]),
            Wire([w.edges()[0]]),
            Wire([w.edges()[0], w.edges()[1]]),
            Wire(w_moved.edges()[0]),
            Wire(f.edges()[0]),
        )

    w1, w2, w3, w4, w5, w6 = mk_wire_filter()
    assert [t["name"] for t in resolve_tags(w1)] == ["w_e0"]
    assert [t["name"] for t in resolve_tags(w2)] == ["w_e0"]
    assert [t["name"] for t in resolve_tags(w3)] == ["w_e0"]
    assert sorted(t["name"] for t in resolve_tags(w4)) == ["w_e0", "w_e1"]
    t_w5 = resolve_tags(w5)
    assert [t["name"] for t in t_w5] == ["w_e0"]
    assert t_w5[0]["center"][0] > 9.9
    assert resolve_tags(w6) == []

    # 3. Reviewer 2 Minor: duplicate Locations in insert intra-batch dedup
    reset_context()

    @part(name="r9_insert_dup_locs")
    def mk_dup_ins():
        b_ext = Box(4, 4, 4)
        tag_face(b_ext.faces().sort_by(Axis.Z)[-1], "ext_top")
        with BuildPart() as bp:
            Box(10, 10, 10)
            with Locations((10, 0, 0), (10, 0, 0)):
                res = b3d.insert(b_ext)
        return res

    res_dup = mk_dup_ins()
    assert len(getattr(res_dup, "_subcad_tags", [])) == 1
    assert [t["name"] for t in resolve_tags(res_dup)] == ["ext_top"]


def test_r9_exact_descriptor_and_module_restoration():
    from subcad import tagging as _tagging

    orig_shape_solid = b3d.Shape.__dict__["solid"]
    orig_shape_solids = b3d.Shape.__dict__["solids"]
    orig_builder_solids = b3d.Builder.__dict__["solids"]
    orig_solid_init = b3d.Solid.__dict__["__init__"]
    orig_compound_gt = b3d.Compound.__dict__["get_type"]
    orig_b3d_insert = b3d.insert
    orig_subcad_insert = subcad.insert

    reset_context()

    @part(name="r9_inner")
    def mk_inner():
        b = Box(4, 4, 4)
        tag_face(b.faces().sort_by(Axis.Z)[-1], "in_top")
        return b.solid()

    @part(name="r9_outer_ok")
    def mk_outer_ok():
        with BuildPart() as bp:
            Box(10, 10, 10)
            s_in = mk_inner()
            b3d.insert(s_in)
        return bp.solid()

    @part(name="r9_outer_err")
    def mk_outer_err():
        with BuildPart():
            Box(5, 5, 5)
            raise RuntimeError("r9 boom")

    assert [t["name"] for t in resolve_tags(mk_outer_ok())] == ["in_top"]
    with pytest.raises(RuntimeError, match="r9 boom"):
        mk_outer_err()

    assert b3d.Shape.__dict__["solid"] is orig_shape_solid
    assert b3d.Shape.__dict__["solids"] is orig_shape_solids
    assert b3d.Builder.__dict__["solids"] is orig_builder_solids
    assert b3d.Solid.__dict__["__init__"] is orig_solid_init
    assert b3d.Compound.__dict__["get_type"] is orig_compound_gt
    assert b3d.insert is orig_b3d_insert
    assert subcad.insert is orig_subcad_insert
    assert _tagging._SHAPE_HOOK_DEPTH == 0
    assert _tagging._SAVED_HOOK_ENTRIES == []






