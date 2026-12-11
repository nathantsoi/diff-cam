# SPDX-License-Identifier: MIT
"""Unit and integration tests for Line+Arc contour slicing, offsetting, arc G2/G3 posting,
and rest-roughing pruning."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from benchmarks import contracts as C
from cam.arbitrary_cad_ops import (
    ROUGH_STOCK_TO_LEAVE_MM,
    build_contour_finishing_motion_plan,
    estimate_ipw_wall_stock_mm,
)
from cam.contour_arcs import (
    Arc2D,
    BRepCylinderWall,
    ContourLoop2D,
    Line2D,
    compute_arc_leads_2d,
    fit_line_arc_loop_2d,
    offset_contour_loop_2d,
    rotate_contour_loop_nearest,
    sample_arc_points,
    slice_mesh_to_polylines_2d,
)
from cam.dialects import verify_hardware_syntax
from cam.tamp_planner import (
    HoleBlueprint,
    PocketBlueprint,
    PrismaticPartBlueprint,
    _needs_rest_roughing,
    _plan_contour_finish_physics,
    build_stl_from_blueprint,
    execute_tamp_pipeline,
    resolve_machine_profile,
)
from cam.tool_library import DEFAULT_TOOL_LIBRARY

REPO_ROOT = Path(__file__).resolve().parents[1]
BOLTTOOL_STEP = (
    REPO_ROOT
    / "runs"
    / "pub-v2-20261110"
    / "uploads_quarantine"
    / "ab7533883d5f4215955f7e1be5414137.step"
)
BOLTTOOL_CASE_JSON = (
    REPO_ROOT
    / "runs"
    / "pub-v2-20261110"
    / "simulator_viewer"
    / "cases"
    / "custom-bolttool-a78b37.json"
)
BOLTTOOL_Z02_STEP = (
    REPO_ROOT
    / "runs"
    / "pub-v2-20261110"
    / "uploads_quarantine"
    / "347a3d0dd01c4e63845865fa52ee1d80.step"
)
BOLTTOOL_Z02_CASE_JSON = (
    REPO_ROOT
    / "runs"
    / "pub-v2-20261110"
    / "simulator_viewer"
    / "cases"
    / "custom-bolttool-z0-2in-9e620b.json"
)


def _rounded_rect_prism_triangles(
    hx: float, hy: float, r_corner: float, z0: float, z1: float, n_arc: int = 16
) -> np.ndarray:
    """Build a watertight triangulated extrusion of a CCW rounded rectangle."""
    c_x = hx - r_corner
    c_y = hy - r_corner
    ring_xy = []
    corners = [
        (c_x, c_y, 0.0, 0.5 * math.pi),
        (-c_x, c_y, 0.5 * math.pi, math.pi),
        (-c_x, -c_y, math.pi, 1.5 * math.pi),
        (c_x, -c_y, 1.5 * math.pi, 2.0 * math.pi),
    ]
    for cx, cy, th0, th1 in corners:
        for k in range(n_arc + 1):
            th = th0 + (th1 - th0) * (k / n_arc)
            ring_xy.append((cx + r_corner * math.cos(th), cy + r_corner * math.sin(th)))
    # Deduplicate consecutive close vertices
    clean = [ring_xy[0]]
    for pt in ring_xy[1:]:
        if math.hypot(pt[0] - clean[-1][0], pt[1] - clean[-1][1]) > 1e-6:
            clean.append(pt)
    if math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 1e-6:
        clean.pop()

    tris = []
    n = len(clean)
    for i in range(n):
        x0, y0 = clean[i]
        x1, y1 = clean[(i + 1) % n]
        # Side quad -> 2 triangles
        tris.append([[x0, y0, z0], [x1, y1, z0], [x1, y1, z1]])
        tris.append([[x0, y0, z0], [x1, y1, z1], [x0, y0, z1]])
        # Top cap & bottom cap
        tris.append([[0.0, 0.0, z1], [x0, y0, z1], [x1, y1, z1]])
        tris.append([[0.0, 0.0, z0], [x1, y1, z0], [x0, y0, z0]])
    return np.asarray(tris, dtype=np.float64)


def test_contour_arcs_slice_fit_offset_and_leads() -> None:
    tris = _rounded_rect_prism_triangles(hx=16.0, hy=12.0, r_corner=4.0, z0=-6.0, z1=0.0, n_arc=16)
    loops = slice_mesh_to_polylines_2d(tris, z_plane_mm=-3.0)
    assert len(loops) == 1
    poly, is_closed = loops[0]
    assert is_closed is True
    assert len(poly) >= 40

    # Provide B-Rep cylinders for the 4 corners and check snapping
    brep_cyls = tuple(
        BRepCylinderWall(
            center_xy_mm=(sx * 12.0, sy * 8.0),
            radius_mm=4.0,
            z_min_mm=-6.0,
            z_max_mm=0.0,
            inward_concave=False,
        )
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
    )
    # Orient CW (outer profile: air on left when climbing)
    poly_cw = poly[::-1].copy()
    fitted = fit_line_arc_loop_2d(poly_cw, is_closed, brep_cylinders=brep_cyls, z_plane_mm=-3.0)
    arcs = [s for s in fitted.segments if isinstance(s, Arc2D)]
    lines = [s for s in fitted.segments if isinstance(s, Line2D)]
    assert len(arcs) >= 4
    assert len(lines) >= 4
    for a in arcs:
        assert abs(a.radius - 4.0) < 0.08
        assert abs(a.sweep_rad()) <= math.radians(170.0) + 1e-6

    # Analytical +3.0 mm offset around CW boss -> 4 straight walls + 4 R=7.0 mm corner arcs
    r_cut = 3.0
    off_loop = offset_contour_loop_2d(fitted, offset_left_mm=r_cut)
    assert off_loop is not None
    off_loop = rotate_contour_loop_nearest(off_loop, (0.0, -20.0))
    # Should start near a straight bottom horizontal wall at y = -(12 + 3) = -15
    assert isinstance(off_loop.segments[0], Line2D)
    off_arcs = [s for s in off_loop.segments if isinstance(s, Arc2D)]
    assert len(off_arcs) >= 4
    for a in off_arcs:
        assert abs(a.radius - 7.0) < 0.12
        assert abs(a.sweep_rad()) <= math.radians(170.0) + 1e-6

    leads = compute_arc_leads_2d(off_loop, cutter_radius_mm=r_cut, point_safe_fn=lambda x, y: True)
    assert leads is not None
    # Verify sampled arc points match target corner radius cleanly
    pts0 = sample_arc_points(off_arcs[0], max_chord_err_mm=0.05)
    assert len(pts0) >= 3
    for px, py in pts0:
        d = math.hypot(px - off_arcs[0].center[0], py - off_arcs[0].center[1])
        assert abs(d - off_arcs[0].radius) < 1e-6


def test_bolttool_skips_rest_finish_and_emits_smooth_g2_g3_arcs() -> None:
    if not BOLTTOOL_STEP.exists() or not BOLTTOOL_CASE_JSON.exists():
        pytest.skip("BoltTool fixtures missing in runs/pub-v2-20261110")

    saved = json.loads(BOLTTOOL_CASE_JSON.read_text(encoding="utf-8"))
    cad_meta = saved.get("cad_metadata") or {}
    po = cad_meta.get("plan_options") or {}
    smin = saved["stock_min_mm"]
    smax = saved["stock_max_mm"]
    stock_dims = (
        round(float(smax[0] - smin[0]), 4),
        round(float(smax[1] - smin[1]), 4),
        round(float(smax[2] - smin[2]), 4),
    )

    res = execute_tamp_pipeline(
        BOLTTOOL_STEP.read_bytes(),
        part_id="bolttool-arc-test",
        title="BoltTool Arc & Rest Prune Test",
        program_number=2412,
        library=DEFAULT_TOOL_LIBRARY,
        unit_system=po.get("unit_system", "inches"),
        allowed_tool_ids=po.get("allowed_tool_ids"),
        default_flutes=po.get("default_flutes", 2),
        tool_flute_overrides=po.get("tool_flute_overrides"),
        tool_geometry_overrides=po.get("tool_geometry_overrides"),
        probing_profile=po.get("probing_profile", "haas_wips_r"),
        enable_probing=bool(po.get("enable_probing", True)),
        enable_ots_tool_setter=bool(po.get("enable_ots", True)),
        enable_chamfer=bool(po.get("enable_chamfer", True)),
        enable_threading=bool(po.get("enable_threading", True)),
        custom_stock_dims_mm=stock_dims,
        stock_top_margin_mm=float(cad_meta.get("stock_top_margin_mm", 1.499)),
        drill_tolerance_mm=float(po.get("drill_tolerance_mm", 0.0533)),
        machine_profile=resolve_machine_profile(
            po.get("machine_profile_id", "haas_mini_mill_5000"),
            po.get("machine_config"),
        ),
        output_units="inch",
        opt_iters_per_op=8,
        filename_hint="BoltTool.step",
    )

    op_kinds = [op.op_kind for op in res.operations]
    # OP4 redundant rest-roughing must be removed; roughing goes straight to contour finishing
    assert "levelset_rest_finish" not in op_kinds
    assert "op2_levelset_rest_finish" not in op_kinds
    rough_idx = op_kinds.index("levelset_rough")
    assert op_kinds[rough_idx + 1] == "contour_finish"

    # Contour finish must contain real ARC segments in viewer serialization and run at a single Z height
    fin_op = next(op for op in res.operations if op.op_kind == "contour_finish")
    assert fin_op.setup_index == 1
    assert fin_op.doc_mm >= 4.9

    viewer_opt = res.viewer_variants["chipload_ste"]
    fin_viewer_segs = [
        s for s in viewer_opt["segments"] if s.get("op_kind") == "contour_finish"
    ]
    fin_horiz_zs = {
        round(float(s["end"][2]), 3)
        for s in fin_viewer_segs
        if s.get("kind") != "rapid" and abs(float(s["start"][2]) - float(s["end"][2])) <= 1e-3
    }
    assert len(fin_horiz_zs) == 1, f"Expected single-height contour_finish, got Zs={sorted(fin_horiz_zs)}"
    viewer_arcs = [s for s in fin_viewer_segs if s.get("kind") == "arc" and s.get("arc")]
    assert len(viewer_arcs) >= 10, f"Expected >= 10 arc segments in contour_finish, got {len(viewer_arcs)}"
    for sa in viewer_arcs:
        assert sa["arc"]["plane"] == "XY"
        assert sa["arc"]["direction"].upper() in ("CW", "CCW")
        assert sa["arc"]["radius_mm"] > 0.05
    assert max(sa["arc"]["radius_mm"] for sa in viewer_arcs) > 5.0

    # Safety audit must pass cleanly
    assert res.safety_pass is True, (
        f"Safety audit failed: vise={res.vise_collision}, holder={res.holder_collision}, "
        f"rapid={res.rapid_collision}, gouge_mm3={res.gouge_volume_mm3}"
    )

    # Posted NC in both inch and mm must contain G2/G3 moves and pass verify_hardware_syntax for all 6 dialects
    gcode_opt = res.gcode_by_dialect
    assert "haas_ngc" in gcode_opt
    assert any(ln.startswith(("G2 ", "G3 ")) for ln in gcode_opt["haas_ngc"]["text"].splitlines())
    for dial_id, ginfo in gcode_opt.items():
        ctrl_d = "haas" if dial_id == "haas_ngc" else dial_id
        txt_chk = ginfo["text"] + "%\n" if dial_id == "mazak" and not ginfo["text"].rstrip().endswith("%") else ginfo["text"]
        verify_hardware_syntax(txt_chk, ctrl_d, units="inch")
    for dial_id, ginfo in res.gcode_by_units["mm"].items():
        assert any(ln.startswith(("G2 ", "G3 ")) for ln in ginfo["text"].splitlines())
        ctrl_d = "haas" if dial_id == "haas_ngc" else dial_id
        txt_chk = ginfo["text"] + "%\n" if dial_id == "mazak" and not ginfo["text"].rstrip().endswith("%") else ginfo["text"]
        verify_hardware_syntax(txt_chk, ctrl_d, units="mm")


def test_narrow_pocket_retains_rest_roughing() -> None:
    """When a roughing mill genuinely cannot enter a narrow pocket, rest-finishing must stay."""
    # Narrow 5.5 mm channel pocket inside 36x28 mm block: 12.7 mm roughing cutter cannot enter; 3.175 mm cutter can.
    pitch = 0.4
    xs = np.arange(-18.0, 18.0 + 0.5 * pitch, pitch)
    ys = np.arange(-14.0, 14.0 + 0.5 * pitch, pitch)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    z_tgt = np.zeros_like(gx)
    in_narrow_pocket = (np.abs(gx) <= 10.0) & (np.abs(gy) <= 2.75)
    z_tgt[in_narrow_pocket] = -5.0

    needs = _needs_rest_roughing(
        xs,
        ys,
        z_tgt,
        holes=(),
        z_top_start_mm=0.0,
        z_bottom_limit_mm=-5.0,
        r_rough=6.35,
        r_finish=1.5875,
    )
    assert needs is True

    # Full pipeline on a narrow-pocket blueprint also keeps rest-roughing or rest-finishing
    bp = PrismaticPartBlueprint(
        part_id="narrow-channel-test",
        title="Narrow Channel Rest Test",
        outer_min_mm=(-18.0, -14.0, -8.0),
        outer_max_mm=(18.0, 14.0, 0.0),
        stock_top_margin_mm=1.0,
        vise_grip_z_mm=2.0,
        pockets=(
            PocketBlueprint(
                min_xy_mm=(-11.0, -2.75),
                max_xy_mm=(11.0, 2.75),
                floor_z_mm=-4.0,
                corner_fillet_mm=1.6,
            ),
        ),
        holes=(HoleBlueprint(center_xy_mm=(-14.5, -10.5), diameter_mm=4.0, z_top_mm=0.0, z_bottom_mm=-8.0),),
    )
    stl_bytes = build_stl_from_blueprint(bp)
    res = execute_tamp_pipeline(
        stl_bytes,
        part_id="narrow-channel-stl",
        title="Narrow Channel STL",
        program_number=3101,
        unit_system="inches",
        opt_iters_per_op=4,
    )
    op_kinds = [op.op_kind for op in res.operations]
    assert "levelset_rest_finish" in op_kinds or "pocket_rest_finish" in op_kinds


def test_bolttool_z02_single_height_contour_finish() -> None:
    if not BOLTTOOL_Z02_STEP.exists() or not BOLTTOOL_Z02_CASE_JSON.exists():
        pytest.skip("BoltTool-Z0.2in fixtures missing in runs/pub-v2-20261110")

    saved = json.loads(BOLTTOOL_Z02_CASE_JSON.read_text(encoding="utf-8"))
    cad_meta = saved.get("cad_metadata") or {}
    po = cad_meta.get("plan_options") or {}
    smin = saved["stock_min_mm"]
    smax = saved["stock_max_mm"]
    stock_dims = (
        round(float(smax[0] - smin[0]), 4),
        round(float(smax[1] - smin[1]), 4),
        round(float(smax[2] - smin[2]), 4),
    )

    res = execute_tamp_pipeline(
        BOLTTOOL_Z02_STEP.read_bytes(),
        part_id="bolttool-z02-single-height-test",
        title="BoltTool-Z0.2in Single Height Finish Test",
        program_number=2415,
        library=DEFAULT_TOOL_LIBRARY,
        unit_system=po.get("unit_system", "inches"),
        allowed_tool_ids=po.get("allowed_tool_ids"),
        default_flutes=po.get("default_flutes", 2),
        tool_flute_overrides=po.get("tool_flute_overrides"),
        tool_geometry_overrides=po.get("tool_geometry_overrides"),
        probing_profile=po.get("probing_profile", "haas_wips_r"),
        enable_probing=bool(po.get("enable_probing", True)),
        enable_ots_tool_setter=bool(po.get("enable_ots", True)),
        enable_chamfer=bool(po.get("enable_chamfer", True)),
        enable_threading=bool(po.get("enable_threading", True)),
        custom_stock_dims_mm=stock_dims,
        stock_top_margin_mm=float(cad_meta.get("stock_top_margin_mm", 1.499)),
        drill_tolerance_mm=float(po.get("drill_tolerance_mm", 0.0533)),
        machine_profile=resolve_machine_profile(
            po.get("machine_profile_id", "haas_mini_mill_5000"),
            po.get("machine_config"),
        ),
        output_units="inch",
        opt_iters_per_op=8,
        filename_hint="BoltTool-Z0.2in.step",
    )

    fin_op = next(op for op in res.operations if op.op_kind == "contour_finish")
    assert fin_op.doc_mm >= 4.9, f"Expected full-wall doc_mm >= 4.9, got {fin_op.doc_mm}"

    fin_segs = [
        s for s in res.viewer_variants["chipload_ste"]["segments"] if s.get("op_kind") == "contour_finish"
    ]
    fin_horiz_zs = sorted(
        {
            round(float(s["end"][2]), 3)
            for s in fin_segs
            if s.get("kind") != "rapid" and abs(float(s["start"][2]) - float(s["end"][2])) <= 1e-3
        }
    )
    assert len(fin_horiz_zs) == 1, f"Expected single Z level in op4, got {fin_horiz_zs}"
    assert res.safety_pass is True
    assert res.gouge_volume_mm3 == 0.0
    fin_arcs = [s for s in fin_segs if s.get("kind") == "arc" and s.get("arc")]
    assert len(fin_arcs) >= 10


def test_contour_finish_uses_single_height_when_ipw_preroughed_and_steps_when_unroughed() -> None:
    """IPW-aware contour finish uses 1 pass on pre-roughed vertical walls and steps down on heavy/tapered walls."""
    pitch = 0.25
    xs = np.arange(-20.0, 20.0 + 0.5 * pitch, pitch)
    ys = np.arange(-16.0, 16.0 + 0.5 * pitch, pitch)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    mach = resolve_machine_profile("haas_mini_mill_5000")

    # 1. Pre-roughed vertical boss (5.0 mm tall, 0.254 mm radial stock remaining around boss)
    z_tgt_vert = np.where((np.abs(gx) <= 10.0) & (np.abs(gy) <= 8.0), 0.0, -5.0)
    z_ipw_preroughed = np.where((np.abs(gx) <= 10.3) & (np.abs(gy) <= 8.3), 0.0, -5.0)

    t_quarter = next(t for t in DEFAULT_TOOL_LIBRARY.tools if t.tool_id == "mill_in_flat_1_4")
    r_quarter = 0.5 * float(t_quarter.diameter_mm)
    eff_woc, max_woc, is_vert = estimate_ipw_wall_stock_mm(
        xs, ys, z_tgt_vert, z_ipw_preroughed, r_quarter, z_top_mm=0.0, z_bottom_mm=-5.0
    )
    assert is_vert is True
    assert 0.20 <= eff_woc <= 0.70, f"Unexpected pre-roughed wall woc={eff_woc} (max={max_woc})"

    fs_single = _plan_contour_finish_physics(
        op_kind="contour_finish",
        stock_material_id="al_6061_t6",
        tool_record=t_quarter,
        tool_material_id="carbide_coated",
        machine=mach,
        wall_height_mm=5.0,
        wall_woc_mm=eff_woc,
    )
    assert fs_single.doc_mm >= 4.95

    tris_vert = _rounded_rect_prism_triangles(10.0, 8.0, 1.5, -5.0, 0.0)
    plan_single = build_contour_finishing_motion_plan(
        xs,
        ys,
        z_tgt_vert,
        z_ipw_preroughed,
        r_quarter,
        z_top_start_mm=0.0,
        z_bottom_limit_mm=-5.0,
        doc_mm=fs_single.doc_mm,
        woc_mm=fs_single.woc_mm,
        base_feed_mm_s=fs_single.feed_mm_s,
        mesh_triangles_mm=tris_vert,
    )
    zs_single = {
        round(float(s.end_mm[2]), 3)
        for s in plan_single.segments
        if s.kind != C.SegmentKind.RAPID and abs(float(s.start_mm[2]) - float(s.end_mm[2])) <= 1e-3
    }
    assert zs_single == {-5.0}, f"Expected single Z=-5.0 pass, got {sorted(zs_single)}"

    # 2. Unroughed thick-stock vertical wall with slender 1/8" tool -> steps down automatically
    t_eighth = next(t for t in DEFAULT_TOOL_LIBRARY.tools if t.tool_id == "mill_in_flat_1_8")
    r_eighth = 0.5 * float(t_eighth.diameter_mm)
    z_ipw_unroughed = np.zeros_like(z_tgt_vert)
    eff_woc_heavy, _, is_vert_heavy = estimate_ipw_wall_stock_mm(
        xs, ys, z_tgt_vert, z_ipw_unroughed, r_eighth, z_top_mm=0.0, z_bottom_mm=-5.0
    )
    assert is_vert_heavy is True
    assert eff_woc_heavy >= 1.5
    fs_multi = _plan_contour_finish_physics(
        op_kind="contour_finish",
        stock_material_id="al_6061_t6",
        tool_record=t_eighth,
        tool_material_id="carbide_coated",
        machine=mach,
        wall_height_mm=5.0,
        wall_woc_mm=eff_woc_heavy,
    )
    assert fs_multi.doc_mm < 2.6, f"Expected multi-pass doc_mm < 2.6 on unroughed 1/8\" cut, got {fs_multi.doc_mm}"

    plan_multi = build_contour_finishing_motion_plan(
        xs,
        ys,
        z_tgt_vert,
        z_ipw_unroughed,
        r_eighth,
        z_top_start_mm=0.0,
        z_bottom_limit_mm=-5.0,
        doc_mm=fs_multi.doc_mm,
        woc_mm=fs_multi.woc_mm,
        base_feed_mm_s=fs_multi.feed_mm_s,
    )
    zs_multi = {
        round(float(s.end_mm[2]), 3)
        for s in plan_multi.segments
        if s.kind != C.SegmentKind.RAPID and abs(float(s.start_mm[2]) - float(s.end_mm[2])) <= 1e-3
    }
    assert len(zs_multi) >= 2, f"Expected multiple Z passes for unroughed slender tool, got {sorted(zs_multi)}"

    # 3. Tapered/stepped non-vertical wall -> preserves multi-height Z passes even when doc_mm >= wall height
    dist_box = np.maximum(np.abs(gx) - 8.0, np.abs(gy) - 6.0)
    z_tgt_taper = np.clip(-2.5 * np.maximum(0.0, dist_box), -5.0, 0.0)
    z_ipw_taper = np.minimum(0.0, z_tgt_taper + ROUGH_STOCK_TO_LEAVE_MM)
    _, _, is_vert_taper = estimate_ipw_wall_stock_mm(
        xs, ys, z_tgt_taper, z_ipw_taper, r_quarter, z_top_mm=0.0, z_bottom_mm=-5.0
    )
    assert is_vert_taper is False
    plan_taper = build_contour_finishing_motion_plan(
        xs,
        ys,
        z_tgt_taper,
        z_ipw_taper,
        r_quarter,
        z_top_start_mm=0.0,
        z_bottom_limit_mm=-5.0,
        doc_mm=5.0,
        woc_mm=ROUGH_STOCK_TO_LEAVE_MM,
        base_feed_mm_s=4.0,
    )
    zs_taper = {
        round(float(s.end_mm[2]), 3)
        for s in plan_taper.segments
        if s.kind != C.SegmentKind.RAPID and abs(float(s.start_mm[2]) - float(s.end_mm[2])) <= 1e-3
    }
    assert len(zs_taper) >= 2, f"Expected multi-height contour finish on tapered wall, got {sorted(zs_taper)}"
