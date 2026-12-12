# SPDX-License-Identifier: MIT
"""Flexible CNC spindle-probing and tool-setting subsystem with Haas WIPS-R implementation.

Provides a pluggable, clean-room MIT driver architecture (:class:`ProbingDriver`
and :data:`PROBING_DRIVERS`) for:
  1. **Automatic Tool Setting** prior to cutting (e.g. **Renishaw OTS** optical
     table tool setter measuring length ``H`` and rotating cutter diameter ``D``
     via ``G65 P9995`` on Haas NGC or ``G65 P9857`` on ISO Inspection Plus).
  2. **First-Step & Post-Flip Workpiece WCS Probing** (e.g. **Renishaw OMP40-2**
     optical spindle probe executing as Operation 1 in ``G54`` and executing
     again immediately after an ``M00`` part flip in ``G55`` soft jaws).
  3. **Operator Setup Sheet Synthesis** (:func:`build_setup_sheet`) describing
     exact part-to-probe pre-positioning, Kurt DX6 jaw datum references, 5-point
     touch coordinates, and per-tool OTS calibration schedules for the webapp.
"""

from __future__ import annotations

import dataclasses
import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from benchmarks import contracts as C
from cam.config import MachineConfig
from cam.dialects.base import (
    feed_out,
    fmt_int,
    fmt_real,
    len_out,
    sanitize_comment,
)

INCH_MM: float = 25.4
MIN_VISE_TOOL_CLEARANCE_IN: float = 0.050
MIN_VISE_TOOL_CLEARANCE_MM: float = MIN_VISE_TOOL_CLEARANCE_IN * INCH_MM  # 1.27 mm
PLAN_VISE_CLEARANCE_MM: float = 1.60  # >= 0.063 in target buffer (> 0.050 in minimum)

ROTATING_MILL_ENTITY_TYPES: frozenset[str] = frozenset(
    {
        "flat end mill",
        "bull nose end mill",
        "ball end mill",
        "face mill",
        "slot mill",
        "lollipop mill",
        "dovetail mill",
        "tapered mill",
    }
)


@dataclass(frozen=True)
class SpindleProbeSpec:
    """Hardware & cycle geometry specification for a 3-axis spindle touch probe."""

    model_id: str = "renishaw_omp40_2"
    label: str = "Renishaw OMP40-2 Optical Spindle Probe"
    vendor_package: str = "Haas WIPS-R"
    transmission: str = "Optical Infrared (OMI-2H / OMI-2T)"
    tool_number: int = 99
    stylus_diameter_mm: float = 6.0
    stylus_length_mm: float = 50.0
    body_diameter_mm: float = 40.0
    body_length_mm: float = 50.0
    z_safe_mm: float = 8.0
    pre_position_z_mm: float = 10.0
    xy_jog_tolerance_mm: float = 5.0
    z_jog_tolerance_mm: float = 4.0
    radial_clearance_mm: float = 6.0
    side_touch_depth_mm: float = 3.5
    overtravel_mm: float = 10.0
    protected_feed_mm_min: float = 1500.0
    touch_feed_mm_s: float = 25.0


@dataclass(frozen=True)
class ToolSetterSpec:
    """Hardware & calibration policy for an automated table-mounted tool setter."""

    model_id: str = "renishaw_ots"
    label: str = "Renishaw OTS Optical Table Tool Setter"
    vendor_package: str = "Haas WIPS-R"
    transmission: str = "Optical Infrared (OMI-2H / OMI-2T)"
    stylus_disc_diameter_mm: float = 12.7
    measure_length: bool = True
    measure_rotating_diameter: bool = True
    check_breakage_after_cut: bool = False
    table_mount_zone: str = "Right table (+X) clear of Kurt DX6 vise"
    min_cutter_diameter_for_auto_dia_mm: float = 1.5
    max_cutter_diameter_for_auto_dia_mm: float = 65.0


@dataclass(frozen=True)
class ProbingConfig:
    """Top-level configuration selecting probing hardware and active cycle stages."""

    enabled: bool = True
    profile_id: str = "haas_wips_r"
    enable_spindle_wcs_probe: bool = True
    enable_tool_setter: bool = True
    probe_tools_in_program: bool = False
    probe_after_flip: bool = True
    spindle_probe: SpindleProbeSpec = field(default_factory=SpindleProbeSpec)
    tool_setter: ToolSetterSpec = field(default_factory=ToolSetterSpec)


@dataclass(frozen=True)
class ToolSettingInput:
    """Metadata for a single tool scheduled for automatic tool-setter calibration."""

    tool_number: int
    tool_label: str
    entity_type: str = "flat end mill"
    diameter_mm: float = 6.0
    stickout_mm: float = 30.0
    flutes: int = 3
    holder_label: str = ""


def classify_ots_tool_mode(
    tool: ToolSettingInput,
    config: ProbingConfig,
) -> Tuple[str, str]:
    """Return ``(ots_mode_id, human_label)`` for ``tool`` under ``config``."""
    etype = str(tool.entity_type or "").strip().lower()
    if etype == "probe" or int(tool.tool_number) == int(config.spindle_probe.tool_number):
        t_num = int(config.spindle_probe.tool_number)
        return (
            "spindle_probe_master",
            f"Master Spindle Probe (H{t_num} / Stylus Sphere Calibrated)",
        )
    if not config.enabled or not config.enable_tool_setter:
        return ("manual_offset", "Manual Tool Length / Diameter Offset")

    ts = config.tool_setter
    d_mm = float(tool.diameter_mm)
    prefix = "OTS Auto" if config.probe_tools_in_program else "Pre-Measured on OTS:"
    if (
        ts.measure_rotating_diameter
        and etype in ROTATING_MILL_ENTITY_TYPES
        and ts.min_cutter_diameter_for_auto_dia_mm <= d_mm <= ts.max_cutter_diameter_for_auto_dia_mm
    ):
        return (
            "ots_length_and_diameter",
            f"{prefix} Length (H) + Rotating Diameter (D)",
        )
    if d_mm > ts.stylus_disc_diameter_mm and etype in ROTATING_MILL_ENTITY_TYPES:
        return (
            "ots_rotating_length",
            f"{prefix} Off-Center Rotating Length (H)",
        )
    return (
        "ots_centerline_length",
        f"{prefix} On-Center Tool Length (H)",
    )


def compute_safe_side_touch_z_mm(
    z_top_datum_mm: float,
    side_touch_depth_mm: float,
    jaw_top_z_mm: Optional[float] = None,
    stock_min_z_mm: Optional[float] = None,
) -> float:
    """Compute a side-web touch Z coordinate with >= 0.050 in (1.27 mm) vise jaw clearance."""
    desired = float(z_top_datum_mm) - abs(float(side_touch_depth_mm))
    floor_limits: List[float] = []
    if jaw_top_z_mm is not None and math.isfinite(jaw_top_z_mm):
        floor_limits.append(float(jaw_top_z_mm) + PLAN_VISE_CLEARANCE_MM)
    if stock_min_z_mm is not None and math.isfinite(stock_min_z_mm):
        floor_limits.append(float(stock_min_z_mm) + PLAN_VISE_CLEARANCE_MM)
    if floor_limits:
        safe_floor = max(floor_limits)
        desired = max(desired, safe_floor)
        top_cap = float(z_top_datum_mm) - 0.50
        if top_cap >= safe_floor - 0.20:
            desired = min(top_cap, desired)
        if jaw_top_z_mm is not None and math.isfinite(jaw_top_z_mm):
            desired = max(desired, float(jaw_top_z_mm) + MIN_VISE_TOOL_CLEARANCE_MM + 0.08)
        return round(desired, 4)
    return round(min(float(z_top_datum_mm) - 0.60, desired), 4)


def compute_ots_table_position_mm(
    stock_min_mm: Tuple[float, float, float],
    stock_max_mm: Tuple[float, float, float],
    workholding: Optional[Dict[str, Any]] = None,
    *,
    setup_index: int = 1,
    stylus_disc_diameter_mm: float = 12.7,
) -> Dict[str, Any]:
    """Compute deterministic 3D coordinates for the table-mounted Renishaw OTS tool setter.

    Mounts the OTS clear on the right (``+X``) side of the machine table beyond the
    Kurt DX6 vise body and raw stock, standing ``118.0 mm`` (``~4.65 in``) above the
    machine table T-slot plane so its Ø12.7 mm stylus disc sits near vise-jaw elevation.
    """
    wh = workholding or {}
    wh_setups = wh.get("setups") or {}
    s_key = "2" if int(setup_index) >= 2 and "2" in wh_setups else "1"
    st = wh_setups.get(s_key) or wh_setups.get("1") or {}
    s1 = wh_setups.get("1") or st
    clamp_axis = str(st.get("clamping_axis") or wh.get("clamping_axis") or "Y").upper()

    sx1 = float(stock_max_mm[0])
    sz0 = float(stock_min_mm[2])
    if clamp_axis == "X":
        span_max = float(s1.get("clamped_span_max_mm", sx1))
        vise_max_x = max(span_max + 115.0, sx1 + 40.0)
    else:
        half_jaw_w = 0.5 * float(wh.get("jaw_width_mm", 152.4))
        vise_max_x = max(half_jaw_w + 18.0, sx1)

    ots_x = round(max(vise_max_x + 52.0, sx1 + 56.0), 3)
    ots_y = 0.0

    default_table_z = (sz0 + 2.0) - 44.45 - 73.025
    table_z = float(st.get("table_z_mm", default_table_z))
    ots_height_mm = 118.0
    stylus_top_z = round(table_z + ots_height_mm, 3)

    return {
        "center_xy_mm": [ots_x, ots_y],
        "stylus_top_z_mm": stylus_top_z,
        "table_z_mm": round(table_z, 3),
        "body_height_mm": ots_height_mm,
        "stylus_disc_diameter_mm": round(float(stylus_disc_diameter_mm), 3),
        "clearance_from_vise_x_mm": round(ots_x - vise_max_x, 2),
        "setup_index": int(setup_index),
    }


def build_ots_tool_setting_motion_plan(
    ots_position: Dict[str, Any],
    *,
    tool: ToolSettingInput,
    config: Optional[ProbingConfig] = None,
    z_safe_mm: float = 10.0,
    rapid_mm_s: float = 100.0,
    touch_feed_mm_s: float = 15.0,
    provenance: str = "diffcam:wips_r_ots",
) -> C.MotionPlan:
    """Synthesize a 3D MotionPlan for Renishaw OTS tool length (H) & rotating diameter (D) calibration."""
    cfg = config or ProbingConfig()
    mode_id, _ = classify_ots_tool_mode(tool, cfg)
    cxy = ots_position.get("center_xy_mm") or [146.0, 0.0]
    ots_x = float(cxy[0])
    ots_y = float(cxy[1])
    ots_z = float(ots_position.get("stylus_top_z_mm", -15.0))
    disc_r = 0.5 * float(ots_position.get("stylus_disc_diameter_mm", cfg.tool_setter.stylus_disc_diameter_mm))
    r_tool = max(0.2, 0.5 * float(tool.diameter_mm))
    z_safe = max(float(z_safe_mm), ots_z + 14.0, 8.0)
    feed_s = max(2.0, float(touch_feed_mm_s))
    fine_feed_s = max(1.5, 0.45 * feed_s)

    segs: List[C.Segment] = []
    cur = (0.0, 0.0, z_safe)
    sid = 0

    def _push(pt: Tuple[float, float, float], kind: C.SegmentKind, feed: Optional[float]) -> None:
        nonlocal cur, sid
        dist = math.dist(cur, pt)
        if dist <= 1e-6:
            return
        spd = rapid_mm_s if kind == C.SegmentKind.RAPID or feed is None else feed
        segs.append(
            C.Segment(
                id=f"ots{sid:04d}",
                kind=kind,
                start_mm=cur,
                end_mm=pt,
                feed_mm_s=None if kind == C.SegmentKind.RAPID else round(float(spd), 4),
                duration_s=dist / max(spd, 1e-6),
            )
        )
        cur = pt
        sid += 1

    if mode_id in ("ots_length_and_diameter", "ots_rotating_length"):
        # Shift spindle slightly off-center so outer flute tip contacts the Ø12.7 mm stylus disc
        x_len = round(ots_x - min(r_tool * 0.65, disc_r * 0.55), 4)
        _push((x_len, ots_y, z_safe), C.SegmentKind.RAPID, None)
        _push((x_len, ots_y, ots_z + 6.0), C.SegmentKind.RAPID, None)
        _push((x_len, ots_y, ots_z + 0.02), C.SegmentKind.FEED, feed_s)
        _push((x_len, ots_y, ots_z + 2.0), C.SegmentKind.FEED, feed_s)
        _push((x_len, ots_y, ots_z + 0.01), C.SegmentKind.FEED, fine_feed_s)
        _push((x_len, ots_y, ots_z + 3.5), C.SegmentKind.FEED, feed_s)

        if mode_id == "ots_length_and_diameter":
            z_rad = round(ots_z - 1.6, 4)
            for sign in (-1.0, 1.0):
                x_app = round(ots_x + sign * (disc_r + r_tool + 3.5), 4)
                x_tch = round(ots_x + sign * (disc_r + r_tool + 0.02), 4)
                _push((x_app, ots_y, ots_z + 3.5), C.SegmentKind.RAPID, None)
                _push((x_app, ots_y, z_rad), C.SegmentKind.RAPID, None)
                _push((x_tch, ots_y, z_rad), C.SegmentKind.FEED, feed_s)
                _push((x_app, ots_y, z_rad), C.SegmentKind.FEED, feed_s)
                _push((x_app, ots_y, ots_z + 3.5), C.SegmentKind.RAPID, None)
            _push((ots_x, ots_y, z_safe), C.SegmentKind.RAPID, None)
        else:
            _push((x_len, ots_y, z_safe), C.SegmentKind.RAPID, None)
    else:
        # On-center axial tool length calibration (drills, spot drills, chamfer mills, taps)
        _push((ots_x, ots_y, z_safe), C.SegmentKind.RAPID, None)
        _push((ots_x, ots_y, ots_z + 6.0), C.SegmentKind.RAPID, None)
        _push((ots_x, ots_y, ots_z + 0.02), C.SegmentKind.FEED, feed_s)
        _push((ots_x, ots_y, ots_z + 2.0), C.SegmentKind.FEED, feed_s)
        _push((ots_x, ots_y, ots_z + 0.01), C.SegmentKind.FEED, fine_feed_s)
        _push((ots_x, ots_y, z_safe), C.SegmentKind.RAPID, None)

    _push((0.0, 0.0, z_safe), C.SegmentKind.RAPID, None)
    durs = C.blended_segment_durations(segs, rapid_mm_s, 150.0)
    segs = [dataclasses.replace(s, duration_s=float(d)) for s, d in zip(segs, durs)]
    return C.MotionPlan(
        frame=C.Frame.MACHINE,
        timing_rule=C.TimingRule.BLENDED_ACCEL_BOUNDED,
        initial_state=C.MachineState(position_mm=(0.0, 0.0, z_safe), frame=C.Frame.MACHINE),
        segments=tuple(segs),
        provenance=provenance,
    )


def build_wcs_probe_motion_plan(
    target_min_mm: Tuple[float, float, float],
    target_max_mm: Tuple[float, float, float],
    *,
    spec: Optional[SpindleProbeSpec] = None,
    stylus_radius_mm: Optional[float] = None,
    z_top_datum_mm: float = 0.0,
    jaw_top_z_mm: Optional[float] = None,
    rapid_mm_s: float = 100.0,
    provenance: str = "diffcam:wips_r_omp40_2",
) -> C.MotionPlan:
    """Synthesize a collision-checked 5-point (Top Z0 + 4 XY web) spindle probe MotionPlan."""
    sp = spec or SpindleProbeSpec()
    r_styl = float(stylus_radius_mm) if stylus_radius_mm is not None else 0.5 * float(sp.stylus_diameter_mm)
    r_styl = max(0.5, r_styl)
    z_safe = max(float(sp.z_safe_mm), float(z_top_datum_mm) + 5.0)
    z_side = compute_safe_side_touch_z_mm(
        z_top_datum_mm=z_top_datum_mm,
        side_touch_depth_mm=sp.side_touch_depth_mm,
        jaw_top_z_mm=jaw_top_z_mm,
        stock_min_z_mm=target_min_mm[2],
    )
    clear = r_styl + max(2.5, float(sp.radial_clearance_mm))
    touch = r_styl + 0.02
    feed_s = max(2.0, float(sp.touch_feed_mm_s))

    x0, y0, _ = target_min_mm
    x1, y1, _ = target_max_mm
    cx = 0.5 * (float(x0) + float(x1))
    cy = 0.5 * (float(y0) + float(y1))

    segs: List[C.Segment] = []
    cur = (cx, cy, z_safe)
    sid = 0

    def _push(pt: Tuple[float, float, float], kind: C.SegmentKind, feed: Optional[float]) -> None:
        nonlocal cur, sid
        dist = math.dist(cur, pt)
        if dist <= 1e-6:
            return
        spd = rapid_mm_s if kind == C.SegmentKind.RAPID or feed is None else feed
        segs.append(
            C.Segment(
                id=f"pr{sid:04d}",
                kind=kind,
                start_mm=cur,
                end_mm=pt,
                feed_mm_s=None if kind == C.SegmentKind.RAPID else round(float(spd), 4),
                duration_s=dist / max(spd, 1e-6),
            )
        )
        cur = pt
        sid += 1

    # 1. Protected approach & single-surface top Z0 datum touch at (cx, cy)
    _push((cx, cy, float(z_top_datum_mm) + 4.0), C.SegmentKind.RAPID, None)
    _push((cx, cy, float(z_top_datum_mm) + 0.02), C.SegmentKind.FEED, feed_s)
    _push((cx, cy, z_safe), C.SegmentKind.RAPID, None)

    # 2. Four-side (-X, +X, -Y, +Y) web centering touches safely above vise jaws
    for (ax, ay), (tx, ty) in (
        ((float(x0) - clear, cy), (float(x0) - touch, cy)),
        ((float(x1) + clear, cy), (float(x1) + touch, cy)),
        ((cx, float(y0) - clear), (cx, float(y0) - touch)),
        ((cx, float(y1) + clear), (cx, float(y1) + touch)),
    ):
        _push((ax, ay, z_safe), C.SegmentKind.RAPID, None)
        _push((ax, ay, z_side), C.SegmentKind.RAPID, None)
        _push((tx, ty, z_side), C.SegmentKind.FEED, feed_s)
        _push((ax, ay, z_side), C.SegmentKind.FEED, feed_s)
        _push((ax, ay, z_safe), C.SegmentKind.RAPID, None)

    _push((cx, cy, z_safe), C.SegmentKind.RAPID, None)
    durs = C.blended_segment_durations(segs, rapid_mm_s, 150.0)
    segs = [dataclasses.replace(s, duration_s=float(d)) for s, d in zip(segs, durs)]
    return C.MotionPlan(
        frame=C.Frame.MACHINE,
        timing_rule=C.TimingRule.BLENDED_ACCEL_BOUNDED,
        initial_state=C.MachineState(position_mm=(cx, cy, z_safe), frame=C.Frame.MACHINE),
        segments=tuple(segs),
        provenance=provenance,
    )


def build_soft_jaw_wcs_probe_motion_plan(
    *,
    jaw_width_mm: float = 152.4,
    jaw_thickness_mm: float = 25.4,
    jaw_height_mm: float = 44.45,
    spacer_gap_mm: float = 19.05,
    spacer_top_z_mm: float = -19.05,
    clamp_axis: str = "Y",
    spec: Optional[SpindleProbeSpec] = None,
    stylus_radius_mm: Optional[float] = None,
    z_top_datum_mm: float = 0.0,
    rapid_mm_s: float = 100.0,
    provenance: str = "diffcam:wips_r_omp40_2_softjaws",
) -> C.MotionPlan:
    """Synthesize a 5-point G56 spindle probe MotionPlan on preloaded 6061 soft-jaw blanks.

    Probes top Z0 on the stationary/fixed jaw away from the twin 1/2"-13 SHCS
    counterbores, probes the outer perpendicular jaw web across ``jaw_width_mm``,
    and probes the opposing inner jaw faces across ``spacer_gap_mm`` above the
    preload spacer block to set ``G56`` XYZ centered on the preload gap.
    """
    sp = spec or SpindleProbeSpec()
    r_styl = float(stylus_radius_mm) if stylus_radius_mm is not None else 0.5 * float(sp.stylus_diameter_mm)
    r_styl = max(0.5, r_styl)
    ax = "X" if str(clamp_axis or "Y").strip().upper() == "X" else "Y"
    half_gap = 0.5 * max(2.0 * r_styl + 2.0, float(spacer_gap_mm))
    half_u = 0.5 * float(jaw_width_mm)
    # Fixed jaw spans V in [-(half_gap + jaw_thickness_mm), -half_gap] along clamping axis
    v_fixed_mid = -(half_gap + 0.5 * float(jaw_thickness_mm))

    def _uv_to_xy(u: float, v: float) -> Tuple[float, float]:
        return (v, u) if ax == "X" else (u, v)

    z_safe = max(float(sp.z_safe_mm), float(z_top_datum_mm) + 6.0)
    z_side = compute_safe_side_touch_z_mm(
        z_top_datum_mm=z_top_datum_mm,
        side_touch_depth_mm=min(float(sp.side_touch_depth_mm), 4.0),
        jaw_top_z_mm=float(spacer_top_z_mm),
        stock_min_z_mm=-abs(float(jaw_height_mm)),
    )
    clear_u = r_styl + max(2.5, float(sp.radial_clearance_mm))
    touch_outer_u = r_styl + 0.02
    gap_touch_v = max(0.05, half_gap - (r_styl + 0.02))
    feed_s = max(2.0, float(sp.touch_feed_mm_s))

    z_fx, z_fy = _uv_to_xy(0.0, v_fixed_mid)
    segs: List[C.Segment] = []
    cur = (z_fx, z_fy, z_safe)
    sid = 0

    def _push(pt: Tuple[float, float, float], kind: C.SegmentKind, feed: Optional[float]) -> None:
        nonlocal cur, sid
        dist = math.dist(cur, pt)
        if dist <= 1e-6:
            return
        spd = rapid_mm_s if kind == C.SegmentKind.RAPID or feed is None else feed
        segs.append(
            C.Segment(
                id=f"psj{sid:04d}",
                kind=kind,
                start_mm=cur,
                end_mm=pt,
                feed_mm_s=None if kind == C.SegmentKind.RAPID else round(float(spd), 4),
                duration_s=dist / max(spd, 1e-6),
            )
        )
        cur = pt
        sid += 1

    # 1. Top Z0 datum touch at fixed-jaw midpoint (U = 0 avoids bolt counterbores at U = +-49.21 mm)
    _push((z_fx, z_fy, float(z_top_datum_mm) + 4.0), C.SegmentKind.RAPID, None)
    _push((z_fx, z_fy, float(z_top_datum_mm) + 0.02), C.SegmentKind.FEED, feed_s)
    _push((z_fx, z_fy, z_safe), C.SegmentKind.RAPID, None)

    # 2. Outer perpendicular web (-U, +U) across the 6.000 in (152.4 mm) fixed jaw
    for a_uv, t_uv in (
        ((-half_u - clear_u, v_fixed_mid), (-half_u - touch_outer_u, v_fixed_mid)),
        ((half_u + clear_u, v_fixed_mid), (half_u + touch_outer_u, v_fixed_mid)),
    ):
        ax_x, ax_y = _uv_to_xy(*a_uv)
        tx_x, tx_y = _uv_to_xy(*t_uv)
        _push((ax_x, ax_y, z_safe), C.SegmentKind.RAPID, None)
        _push((ax_x, ax_y, z_side), C.SegmentKind.RAPID, None)
        _push((tx_x, tx_y, z_side), C.SegmentKind.FEED, feed_s)
        _push((ax_x, ax_y, z_side), C.SegmentKind.FEED, feed_s)
        _push((ax_x, ax_y, z_safe), C.SegmentKind.RAPID, None)

    # 3. Inner preload-gap slot probing (-V fixed inner face, +V movable inner face)
    gap_cx, gap_cy = _uv_to_xy(0.0, 0.0)
    gx_neg, gy_neg = _uv_to_xy(0.0, -gap_touch_v)
    gx_pos, gy_pos = _uv_to_xy(0.0, gap_touch_v)
    _push((gap_cx, gap_cy, z_safe), C.SegmentKind.RAPID, None)
    _push((gap_cx, gap_cy, z_side), C.SegmentKind.RAPID, None)
    _push((gx_neg, gy_neg, z_side), C.SegmentKind.FEED, feed_s)
    _push((gap_cx, gap_cy, z_side), C.SegmentKind.FEED, feed_s)
    _push((gx_pos, gy_pos, z_side), C.SegmentKind.FEED, feed_s)
    _push((gap_cx, gap_cy, z_side), C.SegmentKind.FEED, feed_s)
    _push((gap_cx, gap_cy, z_safe), C.SegmentKind.RAPID, None)

    durs = C.blended_segment_durations(segs, rapid_mm_s, 150.0)
    segs = [dataclasses.replace(s, duration_s=float(d)) for s, d in zip(segs, durs)]
    return C.MotionPlan(
        frame=C.Frame.MACHINE,
        timing_rule=C.TimingRule.BLENDED_ACCEL_BOUNDED,
        initial_state=C.MachineState(position_mm=(z_fx, z_fy, z_safe), frame=C.Frame.MACHINE),
        segments=tuple(segs),
        provenance=provenance,
    )


def _wcs_codes(work_offset: str) -> Tuple[int, int]:
    """Return ``(haas_w_code, iso_s_index)`` for ``work_offset`` (e.g. ``G54`` -> ``(54, 1)``)."""
    cleaned = str(work_offset).strip().upper()
    if len(cleaned) == 3 and cleaned.startswith("G5") and cleaned[2].isdigit():
        g_num = int(cleaned[1:])
        if 54 <= g_num <= 59:
            return g_num, g_num - 53
    return 54, 1


class ProbingDriver(ABC):
    """Pluggable clean-room interface for machine probing and tool-setting packages."""

    profile_id: str
    package_label: str
    package_url: str

    def default_config(self) -> ProbingConfig:
        """Return default :class:`ProbingConfig` for this probing package."""
        return ProbingConfig(profile_id=self.profile_id)

    @abstractmethod
    def emit_tool_setting_preamble(
        self,
        tools: Sequence[ToolSettingInput],
        *,
        config: ProbingConfig,
        dialect_id: str,
        machine_cfg: MachineConfig,
        xyz_p: int,
        feed_p: int,
        home_z_blocks: Sequence[str],
    ) -> List[str]:
        """Emit automatic tool-setter calibration NC lines prior to cutting operations."""

    @abstractmethod
    def emit_wcs_probe_on_lines(
        self,
        *,
        config: ProbingConfig,
        dialect_id: str,
        work_offset: str,
        setup_index: int,
        probe_gap_mm: Optional[float] = None,
    ) -> List[str]:
        """Emit spindle-probe activation / banner lines immediately after ``G43 H99``."""

    @abstractmethod
    def format_probe_Protected_move(
        self,
        coords_str: str,
        feed_str: str,
        *,
        config: ProbingConfig,
        dialect_id: str,
    ) -> str:
        """Format a single protected positioning / touch move block."""

    @abstractmethod
    def emit_wcs_probe_off_and_update_lines(
        self,
        *,
        config: ProbingConfig,
        dialect_id: str,
        work_offset: str,
        setup_index: int,
        stock_dims_mm: Tuple[float, float, float],
        side_touch_z_mm: float,
        machine_cfg: MachineConfig,
        xyz_p: int,
        probe_gap_mm: Optional[float] = None,
        clamp_axis: Optional[str] = None,
        z_pre_position_mm: Optional[float] = None,
    ) -> List[str]:
        """Emit WCS offset update + spindle-probe deactivation lines at the end of a probe op."""

    def emit_standalone_wcs_probe_cycle(
        self,
        *,
        config: ProbingConfig,
        dialect_id: str,
        work_offset: str,
        setup_index: int,
        stock_dims_mm: Tuple[float, float, float],
        side_touch_z_mm: float,
        machine_cfg: MachineConfig,
        xyz_p: int,
        feed_p: int,
        home_z_blocks: Sequence[str],
        probe_gap_mm: Optional[float] = None,
        clamp_axis: Optional[str] = None,
    ) -> List[str]:
        """Emit a self-contained WCS spindle-probe block sequence (when not represented as an op)."""
        sp = config.spindle_probe
        t_prb = fmt_int(sp.tool_number, name="T")
        z_safe_out = fmt_real(float(len_out(max(20.0, sp.z_safe_mm), machine_cfg)), xyz_p, force_decimal=True)
        z_app_out = fmt_real(float(len_out(sp.pre_position_z_mm, machine_cfg)), xyz_p, force_decimal=True)
        f_prot = fmt_real(float(feed_out(sp.protected_feed_mm_min, machine_cfg)), feed_p, force_decimal=True)
        is_haas_rect = dialect_id == "haas_ngc" and (probe_gap_mm is None or float(probe_gap_mm) <= 0.0)

        out: List[str] = [
            f"({sanitize_comment(f'--- SETUP {setup_index} {sp.model_id.upper()} WCS PROBE {work_offset} ---')})",
            f"T{t_prb} M6",
            work_offset,
            "G90 G0 X0.0 Y0.0",
            f"G43 H{t_prb} Z{z_app_out if is_haas_rect else z_safe_out}",
        ]
        out.extend(
            self.emit_wcs_probe_on_lines(
                config=config,
                dialect_id=dialect_id,
                work_offset=work_offset,
                setup_index=setup_index,
                probe_gap_mm=probe_gap_mm,
            )
        )
        if not is_haas_rect:
            out.append(
                self.format_probe_Protected_move(
                    f"Z{z_app_out}",
                    f_prot,
                    config=config,
                    dialect_id=dialect_id,
                )
            )
        out.extend(
            self.emit_wcs_probe_off_and_update_lines(
                config=config,
                dialect_id=dialect_id,
                work_offset=work_offset,
                setup_index=setup_index,
                stock_dims_mm=stock_dims_mm,
                side_touch_z_mm=side_touch_z_mm,
                machine_cfg=machine_cfg,
                xyz_p=xyz_p,
                probe_gap_mm=probe_gap_mm,
                clamp_axis=clamp_axis,
                z_pre_position_mm=sp.pre_position_z_mm,
            )
        )
        out.extend(home_z_blocks)
        return out

    def format_ots_macro_preview(
        self,
        tool: ToolSettingInput,
        *,
        config: ProbingConfig,
        dialect_id: str = "haas_ngc",
        unit_output: str = "mm",
    ) -> str:
        """Return a concise single-line preview of the tool-setter macro for the Setup Sheet."""
        mode_id, _ = classify_ots_tool_mode(tool, config)
        t_num = int(tool.tool_number)
        if mode_id == "spindle_probe_master":
            if dialect_id == "haas_ngc":
                return f"T{t_num} Master OMP40-2 (G65 P9995 A20. / A13.)"
            return f"T{t_num} Master OMP40-2 (G65 P9832 / P9811 / P9812)"
        if mode_id == "manual_offset":
            return f"Manual H{t_num} / D{t_num}"
        is_in = str(unit_output).lower() in {"in", "inch", "inches", "imperial", "g20"}
        e_val = (tool.stickout_mm / INCH_MM) if is_in else tool.stickout_mm
        d_val = (tool.diameter_mm / INCH_MM) if is_in else tool.diameter_mm
        e_fmt = f"{e_val:.3f}" if is_in else f"{e_val:.1f}"
        d_fmt = f"{d_val:.4f}" if is_in else f"{d_val:.2f}"
        if dialect_id == "haas_ngc":
            b_code = "B3." if mode_id == "ots_length_and_diameter" else ("B2." if mode_id == "ots_rotating_length" else "B1.")
            return (
                f"G65 P9995 A0. {b_code} C2. T{t_num}. "
                f"E{e_fmt} D{d_fmt}"
            )
        if dialect_id == "rs274":
            return f"G38.2 OTS Touch -> G10 L1 P{t_num}"
        b_code = "B3." if mode_id == "ots_length_and_diameter" else "B1."
        return f"G65 P9857 {b_code} T{t_num}. D{d_fmt}"

    def emit_single_tool_ots_cycle_lines(
        self,
        tool: ToolSettingInput,
        *,
        config: ProbingConfig,
        dialect_id: str,
        machine_cfg: MachineConfig,
        xyz_p: int,
    ) -> List[str]:
        """Emit controller-native OTS offset-update macro lines at the end of an ``ots_tool_set`` op."""
        if not config.enabled or not config.enable_tool_setter:
            return []
        t_num = fmt_int(tool.tool_number, name="T")
        mode_id, mode_lbl = classify_ots_tool_mode(tool, config)
        d_str = fmt_real(float(len_out(max(0.2, tool.diameter_mm), machine_cfg)), xyz_p, force_decimal=True)
        e_str = fmt_real(float(len_out(max(5.0, tool.stickout_mm), machine_cfg)), xyz_p, force_decimal=True)
        if dialect_id == "haas_ngc":
            b_code = (
                "B3."
                if mode_id == "ots_length_and_diameter"
                else ("B2." if mode_id == "ots_rotating_length" else "B1.")
            )
            return [
                f"G65 P9995 A0. {b_code} C2. T{t_num}. E{e_str} D{d_str} "
                f"({sanitize_comment(mode_lbl.upper())})"
            ]
        if dialect_id == "rs274":
            r_str = fmt_real(float(len_out(0.5 * max(0.2, tool.diameter_mm), machine_cfg)), xyz_p, force_decimal=True)
            return [f"G10 L1 P{t_num} Z0.0 R{r_str} ({sanitize_comment(mode_lbl.upper())})"]
        if mode_id == "ots_length_and_diameter":
            return [f"G65 P9857 B3. T{t_num}. D{d_str} ({sanitize_comment(mode_lbl.upper())})"]
        return [f"G65 P9857 B1. T{t_num}. ({sanitize_comment(mode_lbl.upper())})"]


class HaasWipsRDriver(ProbingDriver):
    """Haas WIPS-R package driver (Renishaw OMP40-2 Spindle Probe + OTS Tool Setter)."""

    profile_id = "haas_wips_r"
    package_label = "Haas WIPS-R (Renishaw OMP40-2 Spindle Probe + OTS Tool Setter)"
    package_url = "https://haascnc.com/productivity/probe-system/wips-r"

    def emit_tool_setting_preamble(
        self,
        tools: Sequence[ToolSettingInput],
        *,
        config: ProbingConfig,
        dialect_id: str,
        machine_cfg: MachineConfig,
        xyz_p: int,
        feed_p: int,
        home_z_blocks: Sequence[str],
    ) -> List[str]:
        if not config.enabled or not config.enable_tool_setter:
            return []
        cutting_tools = [
            t
            for t in tools
            if str(t.entity_type).strip().lower() != "probe"
            and int(t.tool_number) != int(config.spindle_probe.tool_number)
        ]
        if not cutting_tools:
            return []

        ts = config.tool_setter
        out: List[str] = [
            f"({sanitize_comment(f'--- STEP 0: {ts.vendor_package.upper()} OTS AUTOMATIC TOOL SETTING ---')})"
        ]
        for tool in cutting_tools:
            t_num = fmt_int(tool.tool_number, name="T")
            mode_id, mode_lbl = classify_ots_tool_mode(tool, config)
            d_str = fmt_real(float(len_out(max(0.2, tool.diameter_mm), machine_cfg)), xyz_p, force_decimal=True)
            e_str = fmt_real(float(len_out(max(5.0, tool.stickout_mm), machine_cfg)), xyz_p, force_decimal=True)
            out.append(f"T{t_num} M6 ({sanitize_comment(f'{tool.tool_label} - {mode_lbl}')})")
            if dialect_id == "haas_ngc":
                b_code = (
                    "B3."
                    if mode_id == "ots_length_and_diameter"
                    else ("B2." if mode_id == "ots_rotating_length" else "B1.")
                )
                out.append(
                    f"G65 P9995 A0. {b_code} C2. T{t_num}. E{e_str} D{d_str} "
                    f"({sanitize_comment(mode_lbl.upper())})"
                )
            elif dialect_id == "rs274":
                z_ots = fmt_real(float(len_out(-25.0, machine_cfg)), xyz_p, force_decimal=True)
                f_ots = fmt_real(float(feed_out(150.0, machine_cfg)), feed_p, force_decimal=True)
                r_str = fmt_real(float(len_out(0.5 * max(0.2, tool.diameter_mm), machine_cfg)), xyz_p, force_decimal=True)
                out.append(f"G38.2 Z{z_ots} F{f_ots} (OTS TOOL LENGTH TOUCH)")
                out.append(f"G10 L1 P{t_num} Z0.0 R{r_str}")
            else:
                out.append("G65 P9832 (OTS PROBE ON)")
                if mode_id == "ots_length_and_diameter":
                    out.append(
                        f"G65 P9857 B3. T{t_num}. D{d_str} ({sanitize_comment(mode_lbl.upper())})"
                    )
                else:
                    out.append(
                        f"G65 P9857 B1. T{t_num}. ({sanitize_comment(mode_lbl.upper())})"
                    )
                out.append("G65 P9833 (OTS PROBE OFF)")
            out.extend(home_z_blocks)
        return out

    def emit_wcs_probe_on_lines(
        self,
        *,
        config: ProbingConfig,
        dialect_id: str,
        work_offset: str,
        setup_index: int,
        probe_gap_mm: Optional[float] = None,
    ) -> List[str]:
        _ = config
        stage_tag = "POST-FLIP RE-PROBE" if setup_index >= 2 else "INITIAL WCS PROBE"
        if dialect_id == "rs274":
            return [f"({sanitize_comment(f'OMP40-2 {stage_tag} FOR {work_offset}')})"]
        if dialect_id == "haas_ngc" and (probe_gap_mm is None or float(probe_gap_mm) <= 0.0):
            return [f"({sanitize_comment(f'RECTANGLE BLOCK PROBE WITH Z - {work_offset} {stage_tag}')})"]
        if dialect_id == "haas_ngc":
            return [f"G65 P9832 ({sanitize_comment(f'WIPS-R OMP40-2 OPTICAL PROBE ON - {stage_tag}')})"]
        return [f"G65 P9832 ({sanitize_comment(f'RENISHAW OMP40-2 PROBE ON - {stage_tag}')})"]

    def format_probe_Protected_move(
        self,
        coords_str: str,
        feed_str: str,
        *,
        config: ProbingConfig,
        dialect_id: str,
    ) -> str:
        _ = config
        if dialect_id == "rs274":
            return f"G38.2 {coords_str} F{feed_str}"
        return f"G65 P9810 {coords_str} F{feed_str}"

    def emit_wcs_probe_off_and_update_lines(
        self,
        *,
        config: ProbingConfig,
        dialect_id: str,
        work_offset: str,
        setup_index: int,
        stock_dims_mm: Tuple[float, float, float],
        side_touch_z_mm: float,
        machine_cfg: MachineConfig,
        xyz_p: int,
        probe_gap_mm: Optional[float] = None,
        clamp_axis: Optional[str] = None,
        z_pre_position_mm: Optional[float] = None,
    ) -> List[str]:
        sp = config.spindle_probe
        w_num, p_idx = _wcs_codes(work_offset)
        sx_out = fmt_real(float(len_out(max(1.0, float(stock_dims_mm[0])), machine_cfg)), xyz_p, force_decimal=True)
        sy_out = fmt_real(float(len_out(max(1.0, float(stock_dims_mm[1])), machine_cfg)), xyz_p, force_decimal=True)
        z_side_out = fmt_real(float(len_out(float(side_touch_z_mm), machine_cfg)), xyz_p, force_decimal=True)
        q_out = fmt_real(float(len_out(max(2.0, sp.overtravel_mm), machine_cfg)), xyz_p, force_decimal=True)
        r_out = fmt_real(float(len_out(max(2.0, sp.radial_clearance_mm), machine_cfg)), xyz_p, force_decimal=True)
        stage_note = "POST-FLIP " if setup_index >= 2 else ""

        if probe_gap_mm is not None and float(probe_gap_mm) > 0.0:
            ax = "X" if str(clamp_axis or "Y").strip().upper() == "X" else "Y"
            u_ax = "Y" if ax == "X" else "X"
            u_span_out = sy_out if ax == "X" else sx_out
            gap_out = fmt_real(float(len_out(float(probe_gap_mm), machine_cfg)), xyz_p, force_decimal=True)
            if dialect_id == "rs274":
                return [
                    f"G10 L20 P{fmt_int(p_idx, name='P')} X0.0 Y0.0 Z0.0 "
                    f"({sanitize_comment(f'OMP40-2 SET {work_offset} SOFT-JAW GAP DATUM')})"
                ]
            lines_gap = [
                f"G65 P9811 Z0.0 Q{q_out} S{p_idx}. "
                f"({sanitize_comment(f'OMP40-2 SET {work_offset} FIXED SOFT-JAW TOP Z0 DATUM')})",
                f"G65 P9812 {u_ax}{u_span_out} Z{z_side_out} Q{q_out} R{r_out} S{p_idx}. "
                f"({sanitize_comment(f'OMP40-2 SET {work_offset} SOFT-JAW {u_ax} WEB CENTER')})",
                f"G65 P9812 {ax}{gap_out} Q{q_out} S{p_idx}. "
                f"({sanitize_comment(f'OMP40-2 SET {work_offset} PRELOAD GAP {ax} SLOT CENTER')})",
            ]
            if dialect_id == "haas_ngc":
                lines_gap.append("G65 P9833 (WIPS-R OMP40-2 OPTICAL PROBE OFF)")
            else:
                lines_gap.append("G65 P9833 (OMP40-2 PROBE OFF)")
            return lines_gap

        if dialect_id == "rs274":
            return [
                f"G10 L20 P{fmt_int(p_idx, name='P')} Z0.0 "
                f"({sanitize_comment(f'OMP40-2 {stage_note}SET {work_offset} Z0 DATUM')})"
            ]
        if dialect_id == "haas_ngc":
            z_pre_mm = float(z_pre_position_mm) if z_pre_position_mm is not None else float(sp.z_safe_mm)
            z_probe_travel_mm = max(z_pre_mm + float(sp.z_jog_tolerance_mm) + 2.0, z_pre_mm + 6.0)
            z_travel_out = fmt_real(float(len_out(-abs(z_probe_travel_mm), machine_cfg)), xyz_p, force_decimal=True)
            return [
                f"G65 P9995 W{w_num}. A20. H{z_travel_out} "
                f"({sanitize_comment(f'WIPS {stage_note}TOP Z0 PROBE {work_offset}')})",
                work_offset,
                f"G65 P9995 W{w_num}. A13. D{sx_out} E{sy_out} H [ [ {z_side_out} ] + [ #5083 - #5043 ] ] I0. J0. "
                f"({sanitize_comment(f'WIPS {stage_note}RECT BLOCK XY CENTER {work_offset}')})",
            ]
        return [
            f"G65 P9811 Z0.0 Q{q_out} S{p_idx}. "
            f"({sanitize_comment(f'OMP40-2 {stage_note}SET {work_offset} TOP Z0 DATUM')})",
            f"G65 P9812 X{sx_out} Z{z_side_out} Q{q_out} R{r_out} S{p_idx}. "
            f"({sanitize_comment(f'OMP40-2 {stage_note}SET {work_offset} X WEB CENTER')})",
            f"G65 P9812 Y{sy_out} Z{z_side_out} Q{q_out} R{r_out} S{p_idx}. "
            f"({sanitize_comment(f'OMP40-2 {stage_note}SET {work_offset} Y WEB CENTER')})",
            "G65 P9833 (OMP40-2 PROBE OFF)",
        ]


class RenishawInspectionPlusDriver(HaasWipsRDriver):
    """Generic ISO Renishaw Inspection Plus + OTS/TS27R probing driver."""

    profile_id = "renishaw_inspection_plus"
    package_label = "Renishaw Inspection Plus (OMP40-2 / OMP60 + OTS / TS27R)"
    package_url = "https://www.renishaw.com"

    def default_config(self) -> ProbingConfig:
        return ProbingConfig(
            profile_id=self.profile_id,
            spindle_probe=SpindleProbeSpec(vendor_package="Renishaw Inspection Plus"),
            tool_setter=ToolSetterSpec(vendor_package="Renishaw Inspection Plus"),
        )


class RS274TouchProbeDriver(HaasWipsRDriver):
    """Clean-room NIST RS274NGC / LinuxCNC ``G38.2`` + ``G10`` touch-probe driver."""

    profile_id = "rs274_g38"
    package_label = "RS274NGC G38.2 Spindle Probe + G10 L1 Tool Setter"
    package_url = "https://linuxcnc.org/docs/html/gcode/g-code.html#gcode:g38"

    def default_config(self) -> ProbingConfig:
        return ProbingConfig(
            profile_id=self.profile_id,
            spindle_probe=SpindleProbeSpec(
                model_id="rs274_touch_probe",
                label="3D Touch Trigger Spindle Probe (G38.2)",
                vendor_package="RS274NGC",
                transmission="Hardwired / Optical Skip",
            ),
            tool_setter=ToolSetterSpec(
                model_id="rs274_tool_setter",
                label="Table Tool Touch-Off Pad (G38.2 + G10 L1)",
                vendor_package="RS274NGC",
                transmission="Hardwired Skip",
                measure_rotating_diameter=False,
            ),
        )


PROBING_DRIVERS: Dict[str, ProbingDriver] = {
    HaasWipsRDriver.profile_id: HaasWipsRDriver(),
    RenishawInspectionPlusDriver.profile_id: RenishawInspectionPlusDriver(),
    RS274TouchProbeDriver.profile_id: RS274TouchProbeDriver(),
}

ALLOWED_PROBING_PROFILES: frozenset[str] = frozenset(PROBING_DRIVERS.keys())


def register_probing_driver(driver: ProbingDriver) -> None:
    """Register a custom :class:`ProbingDriver` implementation by ``driver.profile_id``."""
    key = str(driver.profile_id).strip().lower()
    if not key:
        raise ValueError("ProbingDriver.profile_id must be non-empty")
    PROBING_DRIVERS[key] = driver


def get_probing_driver(profile_id: str = "haas_wips_r") -> ProbingDriver:
    """Resolve a registered :class:`ProbingDriver` by ``profile_id``."""
    key = str(profile_id or "haas_wips_r").strip().lower()
    if key in PROBING_DRIVERS:
        return PROBING_DRIVERS[key]
    raise ValueError(
        f"Unknown probing profile {profile_id!r}; registered profiles: {sorted(PROBING_DRIVERS)}"
    )


def make_probing_config(
    *,
    enabled: bool = True,
    profile_id: str = "haas_wips_r",
    enable_spindle_wcs_probe: bool = True,
    enable_tool_setter: bool = True,
    probe_tools_in_program: bool = False,
    probe_after_flip: bool = True,
    probe_tool_number: Optional[int] = None,
) -> ProbingConfig:
    """Construct a validated :class:`ProbingConfig` for ``profile_id``."""
    drv = get_probing_driver(profile_id)
    base = drv.default_config()
    if probe_tool_number is not None:
        if isinstance(probe_tool_number, bool):
            raise ValueError("probe_tool_number must be an integer between 1 and 99.")
        try:
            t_prb = int(probe_tool_number)
            if isinstance(probe_tool_number, float) and float(t_prb) != probe_tool_number:
                raise ValueError("non-integer float")
        except (TypeError, ValueError) as exc:
            raise ValueError("probe_tool_number must be an integer between 1 and 99.") from exc
        if t_prb < 1 or t_prb > 99:
            raise ValueError("probe_tool_number must be between 1 and 99.")
        spindle_probe = dataclasses.replace(base.spindle_probe, tool_number=t_prb)
    else:
        spindle_probe = base.spindle_probe
    return dataclasses.replace(
        base,
        enabled=bool(enabled),
        enable_spindle_wcs_probe=bool(enable_spindle_wcs_probe),
        enable_tool_setter=bool(enable_tool_setter),
        probe_tools_in_program=bool(probe_tools_in_program),
        probe_after_flip=bool(probe_after_flip),
        spindle_probe=spindle_probe,
    )


_STANDARD_INCH_PARALLELS: Tuple[Tuple[str, float], ...] = (
    ('1/2"', 0.500 * INCH_MM),
    ('5/8"', 0.625 * INCH_MM),
    ('3/4"', 0.750 * INCH_MM),
    ('7/8"', 0.875 * INCH_MM),
    ('1"', 1.000 * INCH_MM),
    ('1-1/8"', 1.125 * INCH_MM),
    ('1-1/4"', 1.250 * INCH_MM),
    ('1-3/8"', 1.375 * INCH_MM),
    ('1-1/2"', 1.500 * INCH_MM),
    ('1-5/8"', 1.625 * INCH_MM),
)
_STANDARD_MM_PARALLELS: Tuple[float, ...] = (
    14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0, 42.0,
)


def recommend_standard_parallel(
    target_parallel_mm: float,
    jaw_height_mm: float,
    stock_height_mm: float,
) -> Dict[str, Any]:
    """Select the tallest standard inch and metric parallels that preserve safe vise grip bite."""
    jaw_h = max(10.0, float(jaw_height_mm))
    stock_h = max(1.0, float(stock_height_mm))
    target_h = max(6.0, float(target_parallel_mm))
    min_grip_mm = 1.27  # >= 0.050 in minimum vise bite

    def _pick(candidates: Sequence[Tuple[str, float]]) -> Tuple[str, float]:
        safe = [c for c in candidates if c[1] <= target_h + 0.05 and (jaw_h - c[1]) >= min_grip_mm - 1e-6]
        if safe:
            return safe[-1]
        under_jaw = [c for c in candidates if (jaw_h - c[1]) >= min_grip_mm - 1e-6]
        if under_jaw:
            return min(under_jaw, key=lambda c: abs(c[1] - target_h))
        return candidates[0]

    in_label, in_mm = _pick(_STANDARD_INCH_PARALLELS)
    mm_label, mm_val = _pick([(f"{int(v)} mm", float(v)) for v in _STANDARD_MM_PARALLELS])
    grip_in_mm = max(0.0, jaw_h - in_mm)
    grip_mm_val = max(0.0, jaw_h - mm_val)
    return {
        "recommended_parallel_in_label": in_label,
        "recommended_parallel_in_mm": round(in_mm, 3),
        "recommended_parallel_grip_in_mm": round(grip_in_mm, 3),
        "recommended_parallel_stickout_in_mm": round(max(0.0, stock_h - grip_in_mm), 3),
        "recommended_parallel_mm_label": mm_label,
        "recommended_parallel_mm": round(mm_val, 3),
        "recommended_parallel_grip_mm": round(grip_mm_val, 3),
        "recommended_parallel_stickout_mm": round(max(0.0, stock_h - grip_mm_val), 3),
    }


def build_setup_sheet(
    *,
    part_id: str,
    part_title: str,
    program_number: int,
    stock_material_id: str,
    primary_dialect: str,
    stock_min_mm: Tuple[float, float, float],
    stock_max_mm: Tuple[float, float, float],
    part_min_mm: Tuple[float, float, float],
    part_max_mm: Tuple[float, float, float],
    workholding: Dict[str, Any],
    tools_table: Dict[str, Dict[str, Any]],
    operations_table: Sequence[Dict[str, Any]],
    probing_config: Optional[ProbingConfig] = None,
    output_units: str = "mm",
    auto_stock_dims_mm: Optional[Tuple[float, float, float]] = None,
    has_custom_stock: bool = False,
    soft_jaw_summary: Optional[Dict[str, Any]] = None,
    machine_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a complete operator Setup Sheet & Per-Tool OTS schedule for the webapp."""
    unit_norm = "inch" if str(output_units).lower() in {"in", "inch", "inches", "imperial", "g20"} else "mm"
    cfg = probing_config if probing_config is not None else make_probing_config(enabled=True)
    drv = get_probing_driver(cfg.profile_id)
    sp = cfg.spindle_probe
    ts = cfg.tool_setter

    lx = round(float(stock_max_mm[0] - stock_min_mm[0]), 3)
    ly = round(float(stock_max_mm[1] - stock_min_mm[1]), 3)
    lz = round(float(stock_max_mm[2] - stock_min_mm[2]), 3)
    px = round(float(part_max_mm[0] - part_min_mm[0]), 3)
    py = round(float(part_max_mm[1] - part_min_mm[1]), 3)
    pz = round(float(part_max_mm[2] - part_min_mm[2]), 3)
    cx = round(0.5 * float(stock_min_mm[0] + stock_max_mm[0]), 3)
    cy = round(0.5 * float(stock_min_mm[1] + stock_max_mm[1]), 3)

    clamp_axis = str(workholding.get("clamping_axis") or "Y").upper()
    wh_setups = workholding.get("setups") or {}
    s1_wh = wh_setups.get("1") or {}
    s2_wh = wh_setups.get("2") or {}
    has_op2 = bool(
        workholding.get("has_op2_soft_jaws")
        or any(int(op.get("setup_index") or 1) >= 2 for op in operations_table)
    )

    jaw_top_s1 = float(s1_wh.get("jaw_top_z_mm", float(stock_min_mm[2]) + 2.0))
    z_side_s1 = compute_safe_side_touch_z_mm(0.0, sp.side_touch_depth_mm, jaw_top_s1, stock_min_mm[2])
    r_styl = 0.5 * float(sp.stylus_diameter_mm)

    fixed_jaw_desc = (
        "Fixed Rear Jaw (+Y / Stationary Vise Body) — set X workstop on left (-X) end of billet."
        if clamp_axis == "Y"
        else "Fixed Left Jaw (-X / Stationary Vise Body) — set Y workstop on front (-Y) end of billet."
    )

    s1_checklist_mm = [
        (
            f"Verify Renishaw OMP40-2 (T{sp.tool_number}, Ø{sp.stylus_diameter_mm:g} mm ruby ball) in spindle/ATC and Renishaw OTS clear on right (+X) table."
            if cfg.probe_tools_in_program
            else f"Pre-measure all cutting tools ahead of time on the Renishaw OTS (store H & D offsets in tool table) and verify calibrated OMP40-2 (T{sp.tool_number}, Ø{sp.stylus_diameter_mm:g} mm ruby ball) in ATC."
        ),
        f"Seat {lx:.1f} × {ly:.1f} × {lz:.1f} mm billet on {float(s1_wh.get('parallel_height_mm', 42.45)):.2f} mm parallels in Kurt DX6 ({float(s1_wh.get('grip_z_mm', 2.0)):.1f} mm grip bite); tap down flush.",
        f"First part: manually probe G54 (Z + XY Rectangle Block) via the Haas WIPS GUI before running the program. For rough G54 XY seeding on subsequent parts, handle-jog T{sp.tool_number} OMP40-2 ruby tip over billet top-center within ±{sp.xy_jog_tolerance_mm:g} mm XY and Z = +{sp.pre_position_z_mm:g} mm (+{sp.pre_position_z_mm / INCH_MM:.2f} in) above top surface; highlight G54 X under [OFFSET] → Work tab, press [PART ZERO SET] (press again on Y), and confirm G54 X/Y cells update immediately to Machine X/Y and [POSITION] → Work reads X 0.000, Y 0.000. WARNING: Do NOT use [PART ZERO SET] for Z — it does not work for Z and can write a large, incorrect -Z offset.",
        (
            "Press Cycle Start: OTS automatically sets length (H) & rotating diameter (D) for all cutting tools, then OMP40-2 probes exact G54 Z0 and XY web center before Op1 cutting."
            if cfg.probe_tools_in_program
            else f"Press Cycle Start: T{sp.tool_number} OMP40-2 probes exact G54 Z0 and XY billet web center as Step 1, then immediately begins Op1 cutting using pre-measured tool offsets."
        ),
    ]
    s1_checklist_in = [
        (
            f"Verify Renishaw OMP40-2 (T{sp.tool_number}, Ø{sp.stylus_diameter_mm / INCH_MM:.3f} in ruby ball) in spindle/ATC and Renishaw OTS clear on right (+X) table."
            if cfg.probe_tools_in_program
            else f"Pre-measure all cutting tools ahead of time on the Renishaw OTS (store H & D offsets in tool table) and verify calibrated OMP40-2 (T{sp.tool_number}, Ø{sp.stylus_diameter_mm / INCH_MM:.3f} in ruby ball) in ATC."
        ),
        f"Seat {lx / INCH_MM:.3f} × {ly / INCH_MM:.3f} × {lz / INCH_MM:.3f} in billet on {float(s1_wh.get('parallel_height_mm', 42.45)) / INCH_MM:.3f} in parallels in Kurt DX6 ({float(s1_wh.get('grip_z_mm', 2.0)) / INCH_MM:.3f} in grip bite); tap down flush.",
        f"First part: manually probe G54 (Z + XY Rectangle Block) via the Haas WIPS GUI before running the program. For rough G54 XY seeding on subsequent parts, handle-jog T{sp.tool_number} OMP40-2 ruby tip over billet top-center within ±{sp.xy_jog_tolerance_mm / INCH_MM:.2f} in XY and Z = +{sp.pre_position_z_mm / INCH_MM:.2f} in above top surface; highlight G54 X under [OFFSET] → Work tab, press [PART ZERO SET] (press again on Y), and confirm G54 X/Y cells update immediately to Machine X/Y and [POSITION] → Work reads X 0.0000, Y 0.0000. WARNING: Do NOT use [PART ZERO SET] for Z — it does not work for Z and can write a large, incorrect -Z offset.",
        (
            "Press Cycle Start: OTS automatically sets length (H) & rotating diameter (D) for all cutting tools, then OMP40-2 probes exact G54 Z0 and XY web center before Op1 cutting."
            if cfg.probe_tools_in_program
            else f"Press Cycle Start: T{sp.tool_number} OMP40-2 probes exact G54 Z0 and XY billet web center as Step 1, then immediately begins Op1 cutting using pre-measured tool offsets."
        ),
    ]

    jaw_height_s1 = float(s1_wh.get("jaw_height_mm", workholding.get("jaw_height_mm", 44.45)))
    grip_z_s1 = float(s1_wh.get("grip_z_mm", 2.0))
    parallel_h_s1 = float(s1_wh.get("parallel_height_mm", max(6.0, jaw_height_s1 - grip_z_s1)))
    stock_above_vise_s1 = max(0.0, float(stock_max_mm[2]) - jaw_top_s1)
    part_above_vise_s1 = max(0.0, float(part_max_mm[2]) - jaw_top_s1)
    par_rec_s1 = recommend_standard_parallel(parallel_h_s1, jaw_height_s1, lz)

    setups_out: List[Dict[str, Any]] = [
        {
            "setup_index": 1,
            "work_offset": "G54",
            "stage_badge": "INITIAL PROBE · STEP 1",
            "title": "Setup 1 (G54) — Raw Billet Clamping & OMP40-2 Pre-Start Position",
            "vise_configuration": str(
                s1_wh.get("label")
                or f"Kurt DX6 Hardened Jaws + {parallel_h_s1:.2f} mm Parallels"
            ),
            "clamping_axis": clamp_axis,
            "jaw_opening_mm": round(float(s1_wh.get("jaw_opening_mm", ly if clamp_axis == "Y" else lx)), 2),
            "jaw_height_mm": round(jaw_height_s1, 3),
            "grip_z_mm": round(grip_z_s1, 2),
            "parallel_height_mm": round(parallel_h_s1, 2),
            "jaw_top_z_mm": round(jaw_top_s1, 3),
            "stock_above_vise_mm": round(stock_above_vise_s1, 3),
            "part_above_vise_mm": round(part_above_vise_s1, 3),
            **par_rec_s1,
            "fixed_jaw_reference": fixed_jaw_desc,
            "wcs_datum_description": "Top-Center of Raw Stock Billet (X = 0.000, Y = 0.000, Z = 0.000 at unmachined top face)",
            "probe_start_xyz_mm": [cx, cy, round(float(sp.pre_position_z_mm), 2)],
            "probe_start_xyz_in": [
                round(cx / INCH_MM, 4),
                round(cy / INCH_MM, 4),
                round(float(sp.pre_position_z_mm) / INCH_MM, 4),
            ],
            "xy_jog_tolerance_mm": round(float(sp.xy_jog_tolerance_mm), 2),
            "z_jog_tolerance_mm": round(float(sp.z_jog_tolerance_mm), 2),
            "probed_span_xy_mm": [lx, ly],
            "side_touch_z_mm": round(z_side_s1, 3),
            "radial_clearance_mm": round(float(sp.radial_clearance_mm), 2),
            "touch_points_mm": [
                {"id": "Z_TOP", "label": "1. Top Face Z0 Datum", "xyz_mm": [cx, cy, 0.0]},
                {"id": "X_NEG", "label": "2. -X Billet Wall", "xyz_mm": [round(float(stock_min_mm[0]) - r_styl, 3), cy, round(z_side_s1, 3)]},
                {"id": "X_POS", "label": "3. +X Billet Wall", "xyz_mm": [round(float(stock_max_mm[0]) + r_styl, 3), cy, round(z_side_s1, 3)]},
                {"id": "Y_NEG", "label": "4. -Y Billet Wall", "xyz_mm": [cx, round(float(stock_min_mm[1]) - r_styl, 3), round(z_side_s1, 3)]},
                {"id": "Y_POS", "label": "5. +Y Billet Wall", "xyz_mm": [cx, round(float(stock_max_mm[1]) + r_styl, 3), round(z_side_s1, 3)]},
            ],
            "checklist": s1_checklist_in if unit_norm == "inch" else s1_checklist_mm,
            "checklist_mm": s1_checklist_mm,
            "checklist_in": s1_checklist_in,
        }
    ]

    if has_op2:
        jaw_top_s2 = float(s2_wh.get("jaw_top_z_mm", -3.2))
        z_side_s2 = compute_safe_side_touch_z_mm(0.0, sp.side_touch_depth_mm, jaw_top_s2, stock_min_mm[2])
        s2_checklist_mm = [
            "At M00 program stop, open Kurt DX6 jaws, clear chips with air blast, and install/clean G55 contoured 6061 soft jaws.",
            "Flip Op1-machined part 180° about the X-axis (unmachined Op1 grip hat now faces +Z) and torque into G55 soft-jaw pocket.",
            f"First flipped part: manually probe G55 (Z + XY Rectangle Block) via the Haas WIPS GUI before running Op2. Ensure G55 rough seed is within ±{sp.xy_jog_tolerance_mm:g} mm of flipped center (Z = 0 at flipped hat top, side touches clear soft jaws at Z = {z_side_s2:.2f} mm > jaw top {jaw_top_s2:.2f} mm); set rough G55 XY via [OFFSET] → Work → G55 X/Y → [PART ZERO SET] and confirm G55 cells update and [POSITION] → Work reads X 0.000, Y 0.000. WARNING: Do NOT use [PART ZERO SET] for Z — it does not work for Z and can write a large, incorrect -Z offset.",
            f"Press Cycle Start: T{sp.tool_number} OMP40-2 automatically re-probes exact G55 Z0 and XY center before facing off the carrier hat and finishing Op2 features.",
        ]
        s2_checklist_in = [
            "At M00 program stop, open Kurt DX6 jaws, clear chips with air blast, and install/clean G55 contoured 6061 soft jaws.",
            "Flip Op1-machined part 180° about the X-axis (unmachined Op1 grip hat now faces +Z) and torque into G55 soft-jaw pocket.",
            f"First flipped part: manually probe G55 (Z + XY Rectangle Block) via the Haas WIPS GUI before running Op2. Ensure G55 rough seed is within ±{sp.xy_jog_tolerance_mm / INCH_MM:.2f} in of flipped center (Z = 0 at flipped hat top, side touches clear soft jaws at Z = {z_side_s2 / INCH_MM:.3f} in > jaw top {jaw_top_s2 / INCH_MM:.3f} in); set rough G55 XY via [OFFSET] → Work → G55 X/Y → [PART ZERO SET] and confirm G55 cells update and [POSITION] → Work reads X 0.0000, Y 0.0000. WARNING: Do NOT use [PART ZERO SET] for Z — it does not work for Z and can write a large, incorrect -Z offset.",
            f"Press Cycle Start: T{sp.tool_number} OMP40-2 automatically re-probes exact G55 Z0 and XY center before facing off the carrier hat and finishing Op2 features.",
        ]
        setups_out.append(
            {
                "setup_index": 2,
                "work_offset": "G55",
                "stage_badge": "POST-FLIP RE-PROBE · AFTER M00",
                "title": "Setup 2 (G55) — 180° Part Flip in Soft Jaws & OMP40-2 Re-Probing",
                "vise_configuration": str(
                    s2_wh.get("label") or "Kurt DX6 Machined 6061-T6 Contoured Soft Jaws"
                ),
                "clamping_axis": clamp_axis,
                "jaw_opening_mm": round(float(s2_wh.get("jaw_opening_mm", py if clamp_axis == "Y" else px)), 2),
                "jaw_height_mm": round(float(s2_wh.get("jaw_height_mm", workholding.get("jaw_height_mm", 44.45))), 3),
                "grip_z_mm": round(float(s2_wh.get("grip_z_mm", 4.0)), 2),
                "seat_z_mm": round(float(s2_wh.get("seat_z_mm", -6.0)), 2),
                "jaw_top_z_mm": round(jaw_top_s2, 3),
                "stock_above_vise_mm": round(max(0.0, float(stock_max_mm[2]) - jaw_top_s2), 3),
                "part_above_vise_mm": round(max(0.0, float(part_max_mm[2]) - jaw_top_s2), 3),
                "fixed_jaw_reference": "Contoured G55 6061-T6 Soft Jaws — flip part 180° around X-axis (Y -> -Y, Z -> -Z) so carrier hat faces +Z.",
                "wcs_datum_description": "Top-Center of Flipped Carrier Hat / Part in G55 Soft Jaws (X = 0.000, Y = 0.000, Z = 0.000 at flipped top)",
                "probe_start_xyz_mm": [cx, cy, round(float(sp.pre_position_z_mm), 2)],
                "probe_start_xyz_in": [
                    round(cx / INCH_MM, 4),
                    round(cy / INCH_MM, 4),
                    round(float(sp.pre_position_z_mm) / INCH_MM, 4),
                ],
                "xy_jog_tolerance_mm": round(float(sp.xy_jog_tolerance_mm), 2),
                "z_jog_tolerance_mm": round(float(sp.z_jog_tolerance_mm), 2),
                "probed_span_xy_mm": [lx, ly],
                "side_touch_z_mm": round(z_side_s2, 3),
                "radial_clearance_mm": round(float(sp.radial_clearance_mm), 2),
                "touch_points_mm": [
                    {"id": "Z_TOP", "label": "1. Flipped Top Z0 Datum", "xyz_mm": [cx, cy, 0.0]},
                    {"id": "X_NEG", "label": "2. -X Flipped Hat Wall", "xyz_mm": [round(float(stock_min_mm[0]) - r_styl, 3), cy, round(z_side_s2, 3)]},
                    {"id": "X_POS", "label": "3. +X Flipped Hat Wall", "xyz_mm": [round(float(stock_max_mm[0]) + r_styl, 3), cy, round(z_side_s2, 3)]},
                    {"id": "Y_NEG", "label": "4. -Y Flipped Hat Wall", "xyz_mm": [cx, round(float(stock_min_mm[1]) - r_styl, 3), round(z_side_s2, 3)]},
                    {"id": "Y_POS", "label": "5. +Y Flipped Hat Wall", "xyz_mm": [cx, round(float(stock_max_mm[1]) + r_styl, 3), round(z_side_s2, 3)]},
                ],
                "checklist": s2_checklist_in if unit_norm == "inch" else s2_checklist_mm,
                "checklist_mm": s2_checklist_mm,
                "checklist_in": s2_checklist_in,
            }
        )

    tools_schedule = _build_tools_schedule(
        drv=drv,
        cfg=cfg,
        sp=sp,
        primary_dialect=primary_dialect,
        unit_norm=unit_norm,
        tools_table=tools_table,
        operations_table=operations_table,
    )

    return {
        "schema": "diffcam-setup-sheet/1",
        "part_id": part_id,
        "part_title": part_title,
        "program_number": int(program_number),
        "stock_material_id": stock_material_id,
        "primary_dialect": primary_dialect,
        "output_units": unit_norm,
        "probing_enabled": bool(cfg.enabled),
        "probe_after_flip": bool(cfg.enabled and cfg.probe_after_flip and has_op2),
        "ots_enabled": bool(cfg.enabled and cfg.enable_tool_setter),
        "probe_tools_in_program": bool(cfg.enabled and cfg.enable_tool_setter and cfg.probe_tools_in_program),
        "probe_package": {
            "profile_id": drv.profile_id,
            "package_label": drv.package_label,
            "package_url": drv.package_url,
            "spindle_probe": asdict(sp),
            "tool_setter": asdict(ts),
        },
        "ots_position": compute_ots_table_position_mm(
            stock_min_mm,
            stock_max_mm,
            workholding,
            setup_index=1,
            stylus_disc_diameter_mm=ts.stylus_disc_diameter_mm,
        ),
        "stock_dims_mm": [lx, ly, lz],
        "auto_stock_dims_mm": (
            [round(float(d), 3) for d in auto_stock_dims_mm]
            if auto_stock_dims_mm is not None
            else [lx, ly, lz]
        ),
        "has_custom_stock": bool(has_custom_stock),
        "stock_min_mm": [round(float(v), 3) for v in stock_min_mm],
        "stock_max_mm": [round(float(v), 3) for v in stock_max_mm],
        "part_dims_mm": [px, py, pz],
        "part_min_mm": [round(float(v), 3) for v in part_min_mm],
        "part_max_mm": [round(float(v), 3) for v in part_max_mm],
        "has_op2_flip": has_op2,
        "soft_jaw_fixture": soft_jaw_summary,
        "machine": dict(machine_config) if machine_config is not None else None,
        "setups": setups_out,
        "tools_schedule": tools_schedule,
    }


def _build_tools_schedule(
    *,
    drv: ProbingDriver,
    cfg: ProbingConfig,
    sp: SpindleProbeSpec,
    primary_dialect: str,
    unit_norm: str,
    tools_table: Dict[str, Dict[str, Any]],
    operations_table: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Assemble sorted per-tool calibration schedule for operator Setup Sheets."""
    ops_by_tnum: Dict[int, List[str]] = {}
    for op in operations_table:
        tn = int(op.get("tool_number") or 1)
        wcs_s = str(op.get("work_offset") or ("G55" if int(op.get("setup_index") or 1) >= 2 else "G54"))
        ops_by_tnum.setdefault(tn, []).append(f"Op{op.get('op_index', '?')} ({wcs_s})")

    raw_tool_entries: List[Tuple[int, Dict[str, Any]]] = []
    for k, tdict in tools_table.items():
        try:
            tn = int(tdict.get("tool_number") or k)
        except (TypeError, ValueError):
            tn = 1
        raw_tool_entries.append((tn, tdict))

    raw_tool_entries.sort(key=lambda pair: (0 if pair[0] == sp.tool_number else 1, pair[0]))

    tools_schedule: List[Dict[str, Any]] = []
    for tn, tdict in raw_tool_entries:
        d_mm = float(tdict.get("diameter_mm", 2.0 * float(tdict.get("cutter_radius_mm", 3.0))))
        stick_mm = float(tdict.get("stickout_mm", tdict.get("holder_bottom_mm", 30.0)))
        flute_len_mm = float(tdict.get("flute_length_mm", 0.5 * stick_mm))
        flutes = int(tdict.get("flutes", 1 if str(tdict.get("entity_type")) == "probe" else 2))
        etype = str(tdict.get("entity_type") or ("probe" if tn == sp.tool_number else "flat end mill"))
        lbl = str(tdict.get("nominal_label") or tdict.get("label") or f"Tool T{tn}")
        holder_taper = str(tdict.get("holder_taper") or "CAT40")
        hld_lbl = str(tdict.get("holder_description") or tdict.get("holder_id") or f"{holder_taper} Collet")
        shank_d_mm = float(tdict.get("shank_diameter_mm", d_mm))
        oal_mm = max(float(tdict.get("overall_length_mm", stick_mm + 28.0)), stick_mm)
        exposed_shank_mm = max(0.0, stick_mm - flute_len_mm)

        ts_in = ToolSettingInput(
            tool_number=tn,
            tool_label=lbl,
            entity_type=etype,
            diameter_mm=d_mm,
            stickout_mm=stick_mm,
            flutes=flutes,
            holder_label=hld_lbl,
        )
        ots_mode_id, ots_mode_lbl = classify_ots_tool_mode(ts_in, cfg)
        ots_macro_mm = drv.format_ots_macro_preview(ts_in, config=cfg, dialect_id=primary_dialect, unit_output="mm")
        ots_macro_in = drv.format_ots_macro_preview(ts_in, config=cfg, dialect_id=primary_dialect, unit_output="inch")

        tools_schedule.append(
            {
                "tool_number": tn,
                "offset_registers": f"H{tn}" + (f" / D{tn}" if ots_mode_id == "ots_length_and_diameter" else ""),
                "tool_id": str(tdict.get("tool_id") or f"t{tn}"),
                "label": lbl,
                "entity_type": etype,
                "diameter_mm": round(d_mm, 3),
                "diameter_in": round(d_mm / INCH_MM, 4),
                "flutes": flutes,
                "flute_length_mm": round(flute_len_mm, 2),
                "flute_length_in": round(flute_len_mm / INCH_MM, 3),
                "exposed_shank_mm": round(exposed_shank_mm, 2),
                "exposed_shank_in": round(exposed_shank_mm / INCH_MM, 3),
                "stickout_mm": round(stick_mm, 2),
                "stickout_in": round(stick_mm / INCH_MM, 3),
                "shank_diameter_mm": round(shank_d_mm, 3),
                "shank_diameter_in": round(shank_d_mm / INCH_MM, 4),
                "overall_length_mm": round(oal_mm, 2),
                "overall_length_in": round(oal_mm / INCH_MM, 3),
                "corner_radius_mm": round(float(tdict.get("corner_radius_mm", 0.0)), 3),
                "tip_angle_deg": round(float(tdict.get("tip_angle_deg", 0.0)), 1),
                "holder_taper": holder_taper,
                "holder_label": hld_lbl,
                "ots_mode": ots_mode_id,
                "ots_mode_label": ots_mode_lbl,
                "ots_macro_preview": ots_macro_in if unit_norm == "inch" else ots_macro_mm,
                "ots_macro_preview_mm": ots_macro_mm,
                "ots_macro_preview_in": ots_macro_in,
                "used_in_ops": ops_by_tnum.get(tn, []),
            }
        )
    return tools_schedule


def build_soft_jaw_setup_sheet(
    *,
    part_id: str,
    part_title: str,
    target_part_id: str,
    target_part_title: str,
    program_number: int,
    primary_dialect: str,
    jaw_width_mm: float,
    jaw_height_mm: float,
    jaw_thickness_mm: float,
    spacer_gap_mm: float,
    spacer_top_z_mm: float,
    seat_z_mm: float,
    clamp_axis: str,
    dogbone_count: int,
    clearance_per_side_mm: float,
    workholding: Dict[str, Any],
    tools_table: Dict[str, Dict[str, Any]],
    operations_table: Sequence[Dict[str, Any]],
    probing_config: Optional[ProbingConfig] = None,
    output_units: str = "mm",
    machine_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build an operator Setup Sheet for machining companion G56 Kurt DX6 6061-T6 soft jaws."""
    unit_norm = "inch" if str(output_units).lower() in {"in", "inch", "inches", "imperial", "g20"} else "mm"
    cfg = probing_config if probing_config is not None else make_probing_config(enabled=True)
    drv = get_probing_driver(cfg.profile_id)
    sp = cfg.spindle_probe
    ts = cfg.tool_setter

    ax = "X" if str(clamp_axis or "Y").strip().upper() == "X" else "Y"
    half_gap = 0.5 * float(spacer_gap_mm)
    half_u = 0.5 * float(jaw_width_mm)
    total_v = float(spacer_gap_mm) + 2.0 * float(jaw_thickness_mm)
    v_fixed_mid = -(half_gap + 0.5 * float(jaw_thickness_mm))
    r_styl = 0.5 * float(sp.stylus_diameter_mm)
    z_side = compute_safe_side_touch_z_mm(0.0, min(float(sp.side_touch_depth_mm), 4.0), spacer_top_z_mm, -jaw_height_mm)

    def _uv_to_xy(u: float, v: float) -> Tuple[float, float]:
        return (v, u) if ax == "X" else (u, v)

    z_fx, z_fy = _uv_to_xy(0.0, v_fixed_mid)
    u_neg_x, u_neg_y = _uv_to_xy(-half_u - r_styl, v_fixed_mid)
    u_pos_x, u_pos_y = _uv_to_xy(half_u + r_styl, v_fixed_mid)
    gap_neg_x, gap_neg_y = _uv_to_xy(0.0, -max(0.05, half_gap - r_styl))
    gap_pos_x, gap_pos_y = _uv_to_xy(0.0, max(0.05, half_gap - r_styl))
    u_axis_lbl = "Y" if ax == "X" else "X"

    stock_min_mm = (
        (-(half_gap + jaw_thickness_mm), -half_u, -jaw_height_mm)
        if ax == "X"
        else (-half_u, -(half_gap + jaw_thickness_mm), -jaw_height_mm)
    )
    stock_max_mm = (
        ((half_gap + jaw_thickness_mm), half_u, 0.0)
        if ax == "X"
        else (half_u, (half_gap + jaw_thickness_mm), 0.0)
    )
    lx = round(stock_max_mm[0] - stock_min_mm[0], 3)
    ly = round(stock_max_mm[1] - stock_min_mm[1], 3)
    lz = round(jaw_height_mm, 3)

    checklist_mm = [
        f"Bolt twin 152.4 × 44.45 × 25.4 mm (6.000 × 1.750 × 1.000 in) 6061-T6 soft-jaw blanks to the Kurt DX6 carriers using 1/2\"-13 SHCS at 98.43 mm (3.875 in) centers (heads recessed below Z -13.5 mm).",
        f"Seat a precision {spacer_gap_mm:.2f} mm ({spacer_gap_mm / INCH_MM:.3f} in) steel spacer/parallel on the vise bed (spacer top at Z = {spacer_top_z_mm:.2f} mm, clearing the Z = {seat_z_mm:.2f} mm stepped jaw pocket) and torque Kurt DX6 jaws inward onto the spacer to remove leadscrew backlash.",
        f"Verify calibrated T{sp.tool_number} OMP40-2 probe and handle-jog tip +{sp.pre_position_z_mm:g} mm above fixed jaw midpoint (X={z_fx:.1f}, Y={z_fy:.1f}); seed rough G56.",
        f"Press Cycle Start: G56 probes fixed-jaw top Z0, {u_axis_lbl} outer web ({jaw_width_mm:.1f} mm), and {ax} preload gap centerline ({spacer_gap_mm:.2f} mm), then machines contoured Op2 seating pockets ({dogbone_count} corner dogbone reliefs, {clearance_per_side_mm:.3f} mm slip fit per side).",
    ]
    checklist_in = [
        f"Bolt twin 6.000 × 1.750 × 1.000 in (152.4 × 44.45 × 25.4 mm) 6061-T6 soft-jaw blanks to the Kurt DX6 carriers using 1/2\"-13 SHCS at 3.875 in centers (heads recessed below Z -0.531 in).",
        f"Seat a precision {spacer_gap_mm / INCH_MM:.3f} in ({spacer_gap_mm:.2f} mm) steel spacer/parallel on the vise bed (spacer top at Z = {spacer_top_z_mm / INCH_MM:.3f} in, clearing the Z = {seat_z_mm / INCH_MM:.3f} in stepped jaw pocket) and torque Kurt DX6 jaws inward onto the spacer to remove leadscrew backlash.",
        f"Verify calibrated T{sp.tool_number} OMP40-2 probe and handle-jog tip +{sp.pre_position_z_mm / INCH_MM:.2f} in above fixed jaw midpoint (X={z_fx / INCH_MM:.3f}, Y={z_fy / INCH_MM:.3f} in); seed rough G56.",
        f"Press Cycle Start: G56 probes fixed-jaw top Z0, {u_axis_lbl} outer web ({jaw_width_mm / INCH_MM:.3f} in), and {ax} preload gap centerline ({spacer_gap_mm / INCH_MM:.3f} in), then machines contoured Op2 seating pockets ({dogbone_count} corner dogbone reliefs, {clearance_per_side_mm / INCH_MM:.4f} in slip fit per side).",
    ]

    setups_out = [
        {
            "setup_index": 1,
            "work_offset": "G56",
            "stage_badge": "PRELOAD SOFT-JAW MILLING · G56",
            "title": f"Fixture Op (G56) — Kurt DX6 6061-T6 Contoured Soft Jaws for {target_part_title}",
            "vise_configuration": f"Kurt DX6 Twin 6061-T6 Soft-Jaw Blanks + {spacer_gap_mm:.2f} mm Preload Spacer ({ax}-Clamp)",
            "clamping_axis": ax,
            "jaw_opening_mm": round(spacer_gap_mm, 3),
            "grip_z_mm": round(abs(seat_z_mm), 3),
            "seat_z_mm": round(seat_z_mm, 3),
            "spacer_top_z_mm": round(spacer_top_z_mm, 3),
            "jaw_top_z_mm": 0.0,
            "fixed_jaw_reference": f"Stationary carrier jaw preloaded against {spacer_gap_mm:.2f} mm bed spacer; G56 XY0 centered in spacer gap, Z0 at unmachined blank top.",
            "wcs_datum_description": f"Top of Raw Soft-Jaw Blanks (Z = 0.000) Centered on {spacer_gap_mm:.2f} mm Preload Gap ({ax}=0) & Jaw Centerline ({u_axis_lbl}=0)",
            "probe_start_xyz_mm": [round(z_fx, 3), round(z_fy, 3), round(float(sp.pre_position_z_mm), 2)],
            "probe_start_xyz_in": [
                round(z_fx / INCH_MM, 4),
                round(z_fy / INCH_MM, 4),
                round(float(sp.pre_position_z_mm) / INCH_MM, 4),
            ],
            "xy_jog_tolerance_mm": round(float(sp.xy_jog_tolerance_mm), 2),
            "z_jog_tolerance_mm": round(float(sp.z_jog_tolerance_mm), 2),
            "probed_span_xy_mm": [round(total_v if ax == "X" else jaw_width_mm, 2), round(jaw_width_mm if ax == "X" else total_v, 2)],
            "side_touch_z_mm": round(z_side, 3),
            "radial_clearance_mm": round(float(sp.radial_clearance_mm), 2),
            "touch_points_mm": [
                {"id": "Z_TOP", "label": "1. Fixed Jaw Top Z0", "xyz_mm": [round(z_fx, 3), round(z_fy, 3), 0.0]},
                {"id": f"{u_axis_lbl}_NEG", "label": f"2. -{u_axis_lbl} Fixed Jaw End", "xyz_mm": [round(u_neg_x, 3), round(u_neg_y, 3), round(z_side, 3)]},
                {"id": f"{u_axis_lbl}_POS", "label": f"3. +{u_axis_lbl} Fixed Jaw End", "xyz_mm": [round(u_pos_x, 3), round(u_pos_y, 3), round(z_side, 3)]},
                {"id": "GAP_NEG", "label": f"4. Fixed Jaw Inner Face (-{ax})", "xyz_mm": [round(gap_neg_x, 3), round(gap_neg_y, 3), round(z_side, 3)]},
                {"id": "GAP_POS", "label": f"5. Movable Jaw Inner Face (+{ax})", "xyz_mm": [round(gap_pos_x, 3), round(gap_pos_y, 3), round(z_side, 3)]},
            ],
            "checklist": checklist_in if unit_norm == "inch" else checklist_mm,
            "checklist_mm": checklist_mm,
            "checklist_in": checklist_in,
        }
    ]

    tools_schedule = _build_tools_schedule(
        drv=drv,
        cfg=cfg,
        sp=sp,
        primary_dialect=primary_dialect,
        unit_norm=unit_norm,
        tools_table=tools_table,
        operations_table=operations_table,
    )

    return {
        "schema": "diffcam-setup-sheet/1",
        "part_id": part_id,
        "part_title": part_title,
        "is_soft_jaw_fixture": True,
        "target_part_id": target_part_id,
        "target_part_title": target_part_title,
        "program_number": int(program_number),
        "stock_material_id": "al_6061_t6",
        "primary_dialect": primary_dialect,
        "output_units": unit_norm,
        "probing_enabled": bool(cfg.enabled),
        "probe_after_flip": False,
        "ots_enabled": bool(cfg.enabled and cfg.enable_tool_setter),
        "probe_tools_in_program": bool(cfg.enabled and cfg.enable_tool_setter and cfg.probe_tools_in_program),
        "probe_package": {
            "profile_id": drv.profile_id,
            "package_label": drv.package_label,
            "package_url": drv.package_url,
            "spindle_probe": asdict(sp),
            "tool_setter": asdict(ts),
        },
        "ots_position": compute_ots_table_position_mm(
            stock_min_mm,
            stock_max_mm,
            workholding,
            setup_index=1,
            stylus_disc_diameter_mm=ts.stylus_disc_diameter_mm,
        ),
        "stock_dims_mm": [lx, ly, lz],
        "auto_stock_dims_mm": [lx, ly, lz],
        "has_custom_stock": False,
        "stock_min_mm": [round(float(v), 3) for v in stock_min_mm],
        "stock_max_mm": [round(float(v), 3) for v in stock_max_mm],
        "part_dims_mm": [lx, ly, round(abs(seat_z_mm), 3)],
        "part_min_mm": [round(float(v), 3) for v in stock_min_mm],
        "part_max_mm": [round(float(v), 3) for v in stock_max_mm],
        "has_op2_flip": False,
        "spacer_gap_mm": round(float(spacer_gap_mm), 3),
        "spacer_top_z_mm": round(float(spacer_top_z_mm), 3),
        "seat_z_mm": round(float(seat_z_mm), 3),
        "dogbone_count": int(dogbone_count),
        "machine": dict(machine_config) if machine_config is not None else None,
        "setups": setups_out,
        "tools_schedule": tools_schedule,
    }


__all__ = [
    "ALLOWED_PROBING_PROFILES",
    "HaasWipsRDriver",
    "MIN_VISE_TOOL_CLEARANCE_IN",
    "MIN_VISE_TOOL_CLEARANCE_MM",
    "PLAN_VISE_CLEARANCE_MM",
    "PROBING_DRIVERS",
    "ProbingConfig",
    "ProbingDriver",
    "RS274TouchProbeDriver",
    "RenishawInspectionPlusDriver",
    "SpindleProbeSpec",
    "ToolSetterSpec",
    "ToolSettingInput",
    "build_ots_tool_setting_motion_plan",
    "build_setup_sheet",
    "build_soft_jaw_setup_sheet",
    "build_soft_jaw_wcs_probe_motion_plan",
    "build_wcs_probe_motion_plan",
    "classify_ots_tool_mode",
    "compute_ots_table_position_mm",
    "compute_safe_side_touch_z_mm",
    "get_probing_driver",
    "make_probing_config",
    "register_probing_driver",
]
