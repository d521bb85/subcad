#!/usr/bin/env python3
"""Deterministic stdlib-only generator for static STEP, STL, and 3MF E2E assets."""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

_BOX_VERTS = [
    (0.0, 0.0, 0.0),    # 0
    (10.0, 0.0, 0.0),   # 1
    (10.0, 10.0, 0.0),  # 2
    (0.0, 10.0, 0.0),   # 3
    (0.0, 0.0, 10.0),   # 4
    (10.0, 0.0, 10.0),  # 5
    (10.0, 10.0, 10.0), # 6
    (0.0, 10.0, 10.0),  # 7
]

# 12 outward-CCW triangles for [0, 10]^3 box
_BOX_TRIS = [
    # Bottom (z=0, normal 0,0,-1)
    ((0.0, 0.0, -1.0), 0, 2, 1),
    ((0.0, 0.0, -1.0), 0, 3, 2),
    # Top (z=10, normal 0,0,1)
    ((0.0, 0.0, 1.0), 4, 5, 6),
    ((0.0, 0.0, 1.0), 4, 6, 7),
    # Front (y=0, normal 0,-1,0)
    ((0.0, -1.0, 0.0), 0, 1, 5),
    ((0.0, -1.0, 0.0), 0, 5, 4),
    # Back (y=10, normal 0,1,0)
    ((0.0, 1.0, 0.0), 3, 7, 6),
    ((0.0, 1.0, 0.0), 3, 6, 2),
    # Left (x=0, normal -1,0,0)
    ((-1.0, 0.0, 0.0), 0, 4, 7),
    ((-1.0, 0.0, 0.0), 0, 7, 3),
    # Right (x=10, normal 1,0,0)
    ((1.0, 0.0, 0.0), 1, 2, 6),
    ((1.0, 0.0, 0.0), 1, 6, 5),
]

_VALID_STEP = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('subcad valid test box 20x15x10'),'2;1');
FILE_NAME('valid_box.step','2026-12-01T00:00:00',('subcad'),('subcad-e2e'),'subcad','subcad','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 3 1 1 1 }'));
ENDSEC;
DATA;
#1 = APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2010,#2);
#2 = APPLICATION_CONTEXT('core data for automotive mechanical design processes');
#3 = PRODUCT_CONTEXT('part definition',#2,'mechanical');
#4 = PRODUCT('valid_box','valid_box','',(#3));
#5 = PRODUCT_DEFINITION_FORMATION('1','',#4);
#6 = PRODUCT_DEFINITION_CONTEXT('part definition',#2,'design');
#7 = PRODUCT_DEFINITION('design','',#5,#6);
#8 = PRODUCT_DEFINITION_SHAPE('','',#7);
#9 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#10 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) );
#11 = ( NAMED_UNIT(*) SOLID_ANGLE_UNIT() );
#12 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05),#9,'distance_accuracy_value','confusion accuracy');
#13 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11)) REPRESENTATION_CONTEXT('Context3D','3D Context') );
#14 = CARTESIAN_POINT('',(0.0,0.0,0.0));
#15 = DIRECTION('',(0.0,0.0,1.0));
#16 = DIRECTION('',(1.0,0.0,0.0));
#17 = AXIS2_PLACEMENT_3D('',#14,#15,#16);
/* 8 Vertices */
#20 = CARTESIAN_POINT('',(0.0,0.0,0.0));
#21 = CARTESIAN_POINT('',(20.0,0.0,0.0));
#22 = CARTESIAN_POINT('',(20.0,15.0,0.0));
#23 = CARTESIAN_POINT('',(0.0,15.0,0.0));
#24 = CARTESIAN_POINT('',(0.0,0.0,10.0));
#25 = CARTESIAN_POINT('',(20.0,0.0,10.0));
#26 = CARTESIAN_POINT('',(20.0,15.0,10.0));
#27 = CARTESIAN_POINT('',(0.0,15.0,10.0));
#30 = VERTEX_POINT('',#20);
#31 = VERTEX_POINT('',#21);
#32 = VERTEX_POINT('',#22);
#33 = VERTEX_POINT('',#23);
#34 = VERTEX_POINT('',#24);
#35 = VERTEX_POINT('',#25);
#36 = VERTEX_POINT('',#26);
#37 = VERTEX_POINT('',#27);
/* Unit Directions */
#40 = DIRECTION('',(1.0,0.0,0.0));
#41 = DIRECTION('',(0.0,1.0,0.0));
#42 = DIRECTION('',(-1.0,0.0,0.0));
#43 = DIRECTION('',(0.0,-1.0,0.0));
#44 = DIRECTION('',(0.0,0.0,1.0));
#45 = DIRECTION('',(0.0,0.0,-1.0));
/* 12 Edge Curves */
#50 = VECTOR('',#40,1.0); #51 = LINE('',#20,#50); #52 = EDGE_CURVE('',#30,#31,#51,.T.);
#53 = VECTOR('',#41,1.0); #54 = LINE('',#21,#53); #55 = EDGE_CURVE('',#31,#32,#54,.T.);
#56 = VECTOR('',#42,1.0); #57 = LINE('',#22,#56); #58 = EDGE_CURVE('',#32,#33,#57,.T.);
#59 = VECTOR('',#43,1.0); #60 = LINE('',#23,#59); #61 = EDGE_CURVE('',#33,#30,#60,.T.);
#62 = VECTOR('',#40,1.0); #63 = LINE('',#24,#62); #64 = EDGE_CURVE('',#34,#35,#63,.T.);
#65 = VECTOR('',#41,1.0); #66 = LINE('',#25,#65); #67 = EDGE_CURVE('',#35,#36,#66,.T.);
#68 = VECTOR('',#42,1.0); #69 = LINE('',#26,#68); #70 = EDGE_CURVE('',#36,#37,#69,.T.);
#71 = VECTOR('',#43,1.0); #72 = LINE('',#27,#71); #73 = EDGE_CURVE('',#37,#34,#72,.T.);
#74 = VECTOR('',#44,1.0); #75 = LINE('',#20,#74); #76 = EDGE_CURVE('',#30,#34,#75,.T.);
#77 = VECTOR('',#44,1.0); #78 = LINE('',#21,#77); #79 = EDGE_CURVE('',#31,#35,#78,.T.);
#80 = VECTOR('',#44,1.0); #81 = LINE('',#22,#80); #82 = EDGE_CURVE('',#32,#36,#81,.T.);
#83 = VECTOR('',#44,1.0); #84 = LINE('',#23,#83); #85 = EDGE_CURVE('',#33,#37,#84,.T.);
/* Face 1: Bottom z=0, normal (0,0,-1) */
#100 = AXIS2_PLACEMENT_3D('',#20,#45,#40);
#101 = PLANE('',#100);
#102 = ORIENTED_EDGE('',*,*,#61,.F.);
#103 = ORIENTED_EDGE('',*,*,#58,.F.);
#104 = ORIENTED_EDGE('',*,*,#55,.F.);
#105 = ORIENTED_EDGE('',*,*,#52,.F.);
#106 = EDGE_LOOP('',(#102,#103,#104,#105));
#107 = FACE_OUTER_BOUND('',#106,.T.);
#108 = ADVANCED_FACE('',(#107),#101,.T.);
/* Face 2: Top z=10, normal (0,0,1) */
#110 = AXIS2_PLACEMENT_3D('',#24,#44,#40);
#111 = PLANE('',#110);
#112 = ORIENTED_EDGE('',*,*,#64,.T.);
#113 = ORIENTED_EDGE('',*,*,#67,.T.);
#114 = ORIENTED_EDGE('',*,*,#70,.T.);
#115 = ORIENTED_EDGE('',*,*,#73,.T.);
#116 = EDGE_LOOP('',(#112,#113,#114,#115));
#117 = FACE_OUTER_BOUND('',#116,.T.);
#118 = ADVANCED_FACE('',(#117),#111,.T.);
/* Face 3: Front y=0, normal (0,-1,0) */
#120 = AXIS2_PLACEMENT_3D('',#20,#43,#40);
#121 = PLANE('',#120);
#122 = ORIENTED_EDGE('',*,*,#52,.T.);
#123 = ORIENTED_EDGE('',*,*,#79,.T.);
#124 = ORIENTED_EDGE('',*,*,#64,.F.);
#125 = ORIENTED_EDGE('',*,*,#76,.F.);
#126 = EDGE_LOOP('',(#122,#123,#124,#125));
#127 = FACE_OUTER_BOUND('',#126,.T.);
#128 = ADVANCED_FACE('',(#127),#121,.T.);
/* Face 4: Back y=15, normal (0,1,0) */
#130 = AXIS2_PLACEMENT_3D('',#23,#41,#42);
#131 = PLANE('',#130);
#132 = ORIENTED_EDGE('',*,*,#58,.T.);
#133 = ORIENTED_EDGE('',*,*,#85,.T.);
#134 = ORIENTED_EDGE('',*,*,#70,.F.);
#135 = ORIENTED_EDGE('',*,*,#82,.F.);
#136 = EDGE_LOOP('',(#132,#133,#134,#135));
#137 = FACE_OUTER_BOUND('',#136,.T.);
#138 = ADVANCED_FACE('',(#137),#131,.T.);
/* Face 5: Left x=0, normal (-1,0,0) */
#140 = AXIS2_PLACEMENT_3D('',#20,#42,#43);
#141 = PLANE('',#140);
#142 = ORIENTED_EDGE('',*,*,#61,.T.);
#143 = ORIENTED_EDGE('',*,*,#76,.T.);
#144 = ORIENTED_EDGE('',*,*,#73,.F.);
#145 = ORIENTED_EDGE('',*,*,#85,.F.);
#146 = EDGE_LOOP('',(#142,#143,#144,#145));
#147 = FACE_OUTER_BOUND('',#146,.T.);
#148 = ADVANCED_FACE('',(#147),#141,.T.);
/* Face 6: Right x=20, normal (1,0,0) */
#150 = AXIS2_PLACEMENT_3D('',#21,#40,#41);
#151 = PLANE('',#150);
#152 = ORIENTED_EDGE('',*,*,#55,.T.);
#153 = ORIENTED_EDGE('',*,*,#82,.T.);
#154 = ORIENTED_EDGE('',*,*,#67,.F.);
#155 = ORIENTED_EDGE('',*,*,#79,.F.);
#156 = EDGE_LOOP('',(#152,#153,#154,#155));
#157 = FACE_OUTER_BOUND('',#156,.T.);
#158 = ADVANCED_FACE('',(#157),#151,.T.);
/* Shell & Solid */
#160 = CLOSED_SHELL('',(#108,#118,#128,#138,#148,#158));
#161 = MANIFOLD_SOLID_BREP('valid_box',#160);
#162 = ADVANCED_BREP_SHAPE_REPRESENTATION('valid_box',(#161,#17),#13);
#163 = SHAPE_DEFINITION_REPRESENTATION(#8,#162);
ENDSEC;
END-ISO-10303-21;
"""

_CORRUPT_STEP = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('corrupt step'),'2;1');
DATA;
#1 = MANIFOLD_SOLID_BREP('broken', #99999);
"""


def _build_ascii_stl() -> str:
    lines = ["solid valid_box"]
    for norm, i1, i2, i3 in _BOX_TRIS:
        lines.append(f"  facet normal {norm[0]:.6f} {norm[1]:.6f} {norm[2]:.6f}")
        lines.append("    outer loop")
        for idx in (i1, i2, i3):
            vx, vy, vz = _BOX_VERTS[idx]
            lines.append(f"      vertex {vx:.6f} {vy:.6f} {vz:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid valid_box")
    return "\n".join(lines) + "\n"


def _build_binary_stl() -> bytes:
    header = b"subcad-e2e-binary-stl-box-10x10x10".ljust(80, b"\x00")
    chunks = [header, struct.pack("<I", len(_BOX_TRIS))]
    for norm, i1, i2, i3 in _BOX_TRIS:
        v1 = _BOX_VERTS[i1]
        v2 = _BOX_VERTS[i2]
        v3 = _BOX_VERTS[i3]
        chunks.append(struct.pack("<12fH", *norm, *v1, *v2, *v3, 0))
    return b"".join(chunks)


_FIXED_ZIP_TIME = (2026, 12, 1, 0, 0, 0)


def _write_zip_entry(zf: zipfile.ZipFile, name: str, content: str | bytes) -> None:
    info = zipfile.ZipInfo(filename=name, date_time=_FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    raw = content.encode("utf-8") if isinstance(content, str) else content
    zf.writestr(info, raw)


def _write_valid_3mf(out_path: Path) -> None:
    content_types = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
  <Default Extension="config" ContentType="text/plain"/>
</Types>
"""
    rels = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""
    verts_xml = "\n".join(
        f'          <vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in _BOX_VERTS
    )
    tris_xml = "\n".join(
        f'          <triangle v1="{i1}" v2="{i2}" v3="{i3}"/>'
        for _, i1, i2, i3 in _BOX_TRIS
    )
    model_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">
  <resources>
    <object id="1" type="model" name="valid_box" p:UUID="11111111-1111-4111-8111-111111111111">
      <mesh>
        <vertices>
{verts_xml}
        </vertices>
        <triangles>
{tris_xml}
        </triangles>
      </mesh>
    </object>
  </resources>
  <build p:UUID="00000000-0000-4000-8000-000000000001">
    <item objectid="1" p:UUID="22222222-2222-4222-8222-222222222222" printable="1"/>
  </build>
</model>
"""
    model_settings = """<?xml version="1.0" encoding="UTF-8"?>
<config>
  <object id="1">
    <metadata key="name" value="valid_box"/>
    <part id="1" subtype="normal_part">
      <metadata key="name" value="valid_box"/>
      <metadata key="extruder" value="1"/>
    </part>
  </object>
  <plate>
    <metadata key="plater_id" value="1"/>
    <model_instance>
      <metadata key="object_id" value="1"/>
      <metadata key="instance_id" value="0"/>
    </model_instance>
  </plate>
</config>
"""
    project_settings = json.dumps(
        {
            "filament_colour": ["#2B6CB0"],
            "filament_type": ["PLA"],
            "nozzle_diameter": ["0.4"],
        },
        indent=2,
    )
    slic3r_cfg = """<?xml version="1.0" encoding="UTF-8"?>
<model_config>
  <object id="1" instances_count="1">
    <metadata type="object" key="name" value="valid_box"/>
    <volume firstid="0" lastid="11">
      <metadata type="volume" key="name" value="valid_box"/>
      <metadata type="volume" key="extruder" value="1"/>
      <metadata type="volume" key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>
    </volume>
  </object>
</model_config>
"""
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _write_zip_entry(zf, "[Content_Types].xml", content_types)
        _write_zip_entry(zf, "_rels/.rels", rels)
        _write_zip_entry(zf, "3D/3dmodel.model", model_xml)
        _write_zip_entry(zf, "Metadata/model_settings.config", model_settings)
        _write_zip_entry(zf, "Metadata/project_settings.config", project_settings)
        _write_zip_entry(zf, "Metadata/Slic3r_PE_model.config", slic3r_cfg)


def _write_corrupt_schema_3mf(out_path: Path) -> None:
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _write_zip_entry(
            zf,
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
        )
        _write_zip_entry(
            zf,
            "_rels/.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"/>',
        )
        _write_zip_entry(zf, "3D/3dmodel.model", "<model><broken_unclosed>")


def generate_all(out_dir: Path | None = None) -> None:
    target = Path(out_dir) if out_dir is not None else Path(__file__).resolve().parent
    target.mkdir(parents=True, exist_ok=True)

    (target / "valid_box.step").write_text(_VALID_STEP, encoding="utf-8")
    (target / "valid_box_ascii.stl").write_text(_build_ascii_stl(), encoding="utf-8")
    (target / "valid_box_binary.stl").write_bytes(_build_binary_stl())
    _write_valid_3mf(target / "valid_box.3mf")

    (target / "corrupt.step").write_text(_CORRUPT_STEP, encoding="utf-8")
    (target / "corrupt.stl").write_bytes(
        b"subcad-corrupt-stl".ljust(80, b"\x00") + struct.pack("<I", 999999) + b"\x01" * 10
    )
    (target / "corrupt.3mf").write_bytes(b"NOT_A_VALID_3MF_ZIP_ARCHIVE\x00\xff\xfe")
    _write_corrupt_schema_3mf(target / "corrupt_schema.3mf")


if __name__ == "__main__":
    generate_all()
