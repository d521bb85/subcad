"""Standard ISO/DIN metric fastener and rolling bearing specifications."""

from __future__ import annotations

import re
from typing import Any

METRIC_SPECS: dict[str, dict[str, Any]] = {
    "M2": {
        "nominal": 2.0,
        "pitch": 0.4,
        "bdw_size": "M2-0.4",
        "tap_d": 1.6,
        "clearance": {"tight": 2.2, "slip": 2.4, "loose": 2.6},
        "cb_d": 4.4,
        "cb_depth": 2.2,
        "cs_d": 4.2,
    },
    "M2.5": {
        "nominal": 2.5,
        "pitch": 0.45,
        "bdw_size": "M2.5-0.45",
        "tap_d": 2.05,
        "clearance": {"tight": 2.7, "slip": 2.9, "loose": 3.1},
        "cb_d": 5.2,
        "cb_depth": 2.7,
        "cs_d": 5.2,
    },
    "M3": {
        "nominal": 3.0,
        "pitch": 0.5,
        "bdw_size": "M3-0.5",
        "tap_d": 2.5,
        "clearance": {"tight": 3.2, "slip": 3.4, "loose": 3.6},
        "cb_d": 6.2,
        "cb_depth": 3.4,
        "cs_d": 6.2,
    },
    "M4": {
        "nominal": 4.0,
        "pitch": 0.7,
        "bdw_size": "M4-0.7",
        "tap_d": 3.3,
        "clearance": {"tight": 4.3, "slip": 4.5, "loose": 4.8},
        "cb_d": 7.8,
        "cb_depth": 4.4,
        "cs_d": 8.4,
    },
    "M5": {
        "nominal": 5.0,
        "pitch": 0.8,
        "bdw_size": "M5-0.8",
        "tap_d": 4.2,
        "clearance": {"tight": 5.3, "slip": 5.5, "loose": 5.8},
        "cb_d": 9.4,
        "cb_depth": 5.4,
        "cs_d": 10.4,
    },
    "M6": {
        "nominal": 6.0,
        "pitch": 1.0,
        "bdw_size": "M6-1",
        "tap_d": 5.0,
        "clearance": {"tight": 6.4, "slip": 6.6, "loose": 7.0},
        "cb_d": 11.0,
        "cb_depth": 6.4,
        "cs_d": 12.6,
    },
    "M8": {
        "nominal": 8.0,
        "pitch": 1.25,
        "bdw_size": "M8-1.25",
        "tap_d": 6.8,
        "clearance": {"tight": 8.4, "slip": 9.0, "loose": 10.0},
        "cb_d": 14.2,
        "cb_depth": 8.4,
        "cs_d": 16.6,
    },
    "M10": {
        "nominal": 10.0,
        "pitch": 1.5,
        "bdw_size": "M10-1.5",
        "tap_d": 8.5,
        "clearance": {"tight": 10.5, "slip": 11.0, "loose": 12.0},
        "cb_d": 17.2,
        "cb_depth": 10.4,
        "cs_d": 20.6,
    },
    "M12": {
        "nominal": 12.0,
        "pitch": 1.75,
        "bdw_size": "M12-1.75",
        "tap_d": 10.2,
        "clearance": {"tight": 12.5, "slip": 13.5, "loose": 14.5},
        "cb_d": 19.2,
        "cb_depth": 12.4,
        "cs_d": 24.6,
    },
}

_METRIC_RE = re.compile(r"^\s*(M\d+(?:\.\d+)?)(?:-\d+(?:\.\d+)?)?\s*$", re.IGNORECASE)

_FIT_ALIASES: dict[str, str] = {
    "tight": "tight",
    "close": "tight",
    "slip": "slip",
    "normal": "slip",
    "medium": "slip",
    "loose": "loose",
}


def normalize_metric_size(size: Any) -> tuple[str, dict[str, Any]]:
    """Normalize a metric fastener size string (e.g. 'M3' or 'm3-0.5') to canonical spec."""
    if not isinstance(size, str) or not size.strip():
        raise ValueError(
            f"Unsupported fastener size {size!r}; expected one of {', '.join(METRIC_SPECS)}"
        )
    m = _METRIC_RE.match(size)
    if not m:
        raise ValueError(
            f"Unsupported fastener size {size!r}; expected one of {', '.join(METRIC_SPECS)}"
        )
    canonical = m.group(1).upper()
    spec = METRIC_SPECS.get(canonical)
    if spec is None:
        raise ValueError(
            f"Unsupported fastener size {size!r}; expected one of {', '.join(METRIC_SPECS)}"
        )
    return canonical, spec


def normalize_fit(fit: Any) -> str:
    """Normalize clearance fit names ('tight'/'close', 'slip'/'normal', 'loose')."""
    if not isinstance(fit, str) or not fit.strip():
        raise ValueError(
            f"Unsupported fit {fit!r}; expected one of 'tight', 'slip', 'loose'"
        )
    key = fit.strip().lower()
    canonical = _FIT_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unsupported fit {fit!r}; expected one of 'tight', 'slip', 'loose'"
        )
    return canonical


# Standard deep-groove ball bearing catalog: designation -> (id, od, width, bdw_skt_size | None)
BEARING_SPECS: dict[str, dict[str, Any]] = {
    "623": {"id": 3.0, "od": 10.0, "width": 4.0, "bdw_size": "M3-10-4"},
    "624": {"id": 4.0, "od": 13.0, "width": 5.0, "bdw_size": "M4-13-5"},
    "625": {"id": 5.0, "od": 16.0, "width": 5.0, "bdw_size": "M5-16-5"},
    "635": {"id": 5.0, "od": 19.0, "width": 6.0, "bdw_size": "M5-19-6"},
    "626": {"id": 6.0, "od": 19.0, "width": 6.0, "bdw_size": "M6-19-6"},
    "627": {"id": 7.0, "od": 22.0, "width": 7.0, "bdw_size": "M7-22-7"},
    "608": {"id": 8.0, "od": 22.0, "width": 7.0, "bdw_size": "M8-22-7"},
    "628": {"id": 8.0, "od": 24.0, "width": 8.0, "bdw_size": "M8-24-8"},
    "688": {"id": 8.0, "od": 16.0, "width": 5.0, "bdw_size": None},
    "6000": {"id": 10.0, "od": 26.0, "width": 8.0, "bdw_size": "M10-26-8"},
    "6200": {"id": 10.0, "od": 30.0, "width": 9.0, "bdw_size": "M10-30-9"},
    "6800": {"id": 10.0, "od": 19.0, "width": 5.0, "bdw_size": None},
    "6001": {"id": 12.0, "od": 28.0, "width": 8.0, "bdw_size": None},
    "6201": {"id": 12.0, "od": 32.0, "width": 10.0, "bdw_size": None},
    "6002": {"id": 15.0, "od": 32.0, "width": 9.0, "bdw_size": None},
    "6003": {"id": 17.0, "od": 35.0, "width": 10.0, "bdw_size": None},
    "6004": {"id": 20.0, "od": 42.0, "width": 12.0, "bdw_size": None},
    "6700": {"id": 10.0, "od": 15.0, "width": 4.0, "bdw_size": None},
    "6701": {"id": 12.0, "od": 18.0, "width": 4.0, "bdw_size": None},
    "6801": {"id": 12.0, "od": 21.0, "width": 5.0, "bdw_size": None},
    "6900": {"id": 10.0, "od": 22.0, "width": 6.0, "bdw_size": None},
    "6901": {"id": 12.0, "od": 24.0, "width": 6.0, "bdw_size": None},
}

_BEARING_DIM_RE = re.compile(
    r"^\s*M(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\s*$", re.IGNORECASE
)


def normalize_bearing_designation(designation: Any) -> tuple[str, dict[str, Any]]:
    """Normalize a bearing designation ('608', '608ZZ', '608-2RS', 'M8-22-7', etc.)."""
    if not isinstance(designation, str) or not designation.strip():
        raise ValueError(f"Unknown or unsupported bearing designation {designation!r}")

    raw = designation.strip().upper()
    # Strip common shield/seal suffixes like 608ZZ, 608-2RS, 608RS
    stripped = re.sub(r"[-_]?(2RS|RS|ZZ|Z)$", "", raw)
    if stripped in BEARING_SPECS:
        return stripped, dict(BEARING_SPECS[stripped])

    m = _BEARING_DIM_RE.match(raw)
    if m:
        bid = float(m.group(1))
        bod = float(m.group(2))
        bw = float(m.group(3))
        if bid <= 0 or bod <= bid or bw <= 0:
            raise ValueError(f"Unknown or unsupported bearing designation {designation!r}")
        for code, spec in BEARING_SPECS.items():
            if (
                abs(spec["id"] - bid) < 1e-6
                and abs(spec["od"] - bod) < 1e-6
                and abs(spec["width"] - bw) < 1e-6
            ):
                return code, dict(spec)
        # Check if bd_warehouse SKT supports it directly
        bdw_key = f"M{m.group(1)}-{m.group(2)}-{m.group(3)}"
        return bdw_key, {"id": bid, "od": bod, "width": bw, "bdw_size": bdw_key}

    raise ValueError(f"Unknown or unsupported bearing designation {designation!r}")
