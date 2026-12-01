"""F09: ISO/DIN metric fasteners (screw, bolt, nut, washer) backed by bd_warehouse."""

from __future__ import annotations

import build123d as b3d
from bd_warehouse.fastener import (
    HexHeadScrew,
    HexNut,
    PlainWasher,
    SocketHeadCapScrew,
)

from .._context import PartMetadata, attach_part_metadata
from ..fdm._validation import validate_positive_float
from .specs import normalize_metric_size


def screw(
    size: str,
    length: float,
    *,
    fastener_type: str = "iso4762",
    simple: bool = True,
    align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = (
        b3d.Align.CENTER,
        b3d.Align.CENTER,
        b3d.Align.MIN,
    ),
    rotation: b3d.RotationLike = (0, 0, 0),
    mode: b3d.Mode = b3d.Mode.ADD,
) -> b3d.Part:
    """Create a non-printable ISO/DIN Socket Head Cap Screw via bd_warehouse."""
    canonical, spec = normalize_metric_size(size)
    ln = validate_positive_float(length, "screw length")
    obj = SocketHeadCapScrew(
        size=spec["bdw_size"],
        length=ln,
        fastener_type=fastener_type,
        simple=simple,
        rotation=rotation,
        align=align,
        mode=mode,
    )
    attach_part_metadata(
        obj,
        PartMetadata(
            name=f"screw_{canonical}",
            material="Steel",
            color="#A0AEC0",
            printable=False,
        ),
    )
    return obj


def bolt(
    size: str,
    length: float,
    *,
    fastener_type: str = "iso4017",
    simple: bool = True,
    align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = (
        b3d.Align.CENTER,
        b3d.Align.CENTER,
        b3d.Align.MIN,
    ),
    rotation: b3d.RotationLike = (0, 0, 0),
    mode: b3d.Mode = b3d.Mode.ADD,
) -> b3d.Part:
    """Create a non-printable ISO/DIN Hex Head Bolt/Screw via bd_warehouse."""
    canonical, spec = normalize_metric_size(size)
    ln = validate_positive_float(length, "bolt length")
    obj = HexHeadScrew(
        size=spec["bdw_size"],
        length=ln,
        fastener_type=fastener_type,
        simple=simple,
        rotation=rotation,
        align=align,
        mode=mode,
    )
    attach_part_metadata(
        obj,
        PartMetadata(
            name=f"bolt_{canonical}",
            material="Steel",
            color="#A0AEC0",
            printable=False,
        ),
    )
    return obj


def nut(
    size: str,
    *,
    fastener_type: str = "iso4032",
    simple: bool = True,
    align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = (
        b3d.Align.CENTER,
        b3d.Align.CENTER,
        b3d.Align.MIN,
    ),
    rotation: b3d.RotationLike = (0, 0, 0),
    mode: b3d.Mode = b3d.Mode.ADD,
) -> b3d.Part:
    """Create a non-printable ISO/DIN Hex Nut via bd_warehouse."""
    canonical, spec = normalize_metric_size(size)
    obj = HexNut(
        size=spec["bdw_size"],
        fastener_type=fastener_type,
        simple=simple,
        rotation=rotation,
        align=align,
        mode=mode,
    )
    attach_part_metadata(
        obj,
        PartMetadata(
            name=f"nut_{canonical}",
            material="Steel",
            color="#A0AEC0",
            printable=False,
        ),
    )
    return obj


def washer(
    size: str,
    *,
    fastener_type: str = "iso7089",
    align: b3d.Align | tuple[b3d.Align, b3d.Align, b3d.Align] | None = (
        b3d.Align.CENTER,
        b3d.Align.CENTER,
        b3d.Align.MIN,
    ),
    rotation: b3d.RotationLike = (0, 0, 0),
    mode: b3d.Mode = b3d.Mode.ADD,
) -> b3d.Part:
    """Create a non-printable ISO/DIN Plain Washer via bd_warehouse."""
    canonical, _ = normalize_metric_size(size)
    obj = PlainWasher(
        size=canonical,
        fastener_type=fastener_type,
        rotation=rotation,
        align=align,
        mode=mode,
    )
    attach_part_metadata(
        obj,
        PartMetadata(
            name=f"washer_{canonical}",
            material="Steel",
            color="#A0AEC0",
            printable=False,
        ),
    )
    return obj
