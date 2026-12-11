# SPDX-License-Identifier: MIT
"""Arbitrary-CAD 2.5D/3D toolpath generators and persistent-IPW CWE trajectory optimizer.

Provides clean-room MIT toolpath synthesis for arbitrary STEP/STL geometries:
  - Distance-transform multi-level inward/outward contour & rest-pocket clearing
  - Exact ball-endmill cutter-location (``z_CL``) 3D scallop surfacing
  - Helical bore & counterbore interpolation (enabling large bores with standard cribs)
  - 82°/90° countersinking, 45° perimeter chamfer milling, and climb helical thread milling
  - Differentiable persistent-IPW cutter-workpiece-engagement (CWE) feed & shortcut optimization
"""

from __future__ import annotations

import dataclasses
import heapq
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from algorithms.chipload_opt import (
    _sweep_removes_or_updates_dexels,
    blended_durations_with_pullback,
)
from benchmarks import contracts as C
from cam.contour_arcs import (
    Arc2D,
    BRepCylinderWall,
    ContourLoop2D,
    Line2D,
    compute_arc_leads_2d,
    contour_signed_area,
    fit_line_arc_loop_2d,
    offset_contour_loop_2d,
    rotate_contour_loop_nearest,
    sample_arc_points,
    sample_contour_loop_points,
    slice_mesh_to_polylines_2d,
)
from cam.feeds_and_speeds import CutterGeometrySpec, MachineEnvelopeSpec, MachineProfile
from cam.physics_optimizer import (
    MillingStrategy,
    OptimizationGoal,
    SegmentFeedEnvelope,
    solve_segment_feed_band,
)
from cam.step_brep import BRepChamferFeature, BRepFreeformRegion, BRepHoleFeature


# Standard roughing / rest-adaptive tolerance left for dedicated finishing passes (0.010 in)
ROUGH_STOCK_TO_LEAVE_IN: float = 0.010
ROUGH_STOCK_TO_LEAVE_MM: float = 0.254


# ---------------------------------------------------------------------------
# 1. Marching-Squares 2D Iso-Contour Extraction & Simplification
# ---------------------------------------------------------------------------
def _rdp_simplify_2d(pts: np.ndarray, eps: float = 0.12) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker polyline simplifier in 2D."""
    if len(pts) <= 3:
        return pts
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: List[Tuple[int, int]] = [(0, len(pts) - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        p0, p1 = pts[i0], pts[i1]
        seg = p1 - p0
        slen2 = float(np.dot(seg, seg))
        sub = pts[i0 + 1 : i1]
        if slen2 <= 1e-12:
            dists = np.linalg.norm(sub - p0[None, :], axis=1)
        else:
            t = np.clip(((sub - p0[None, :]) @ seg) / slen2, 0.0, 1.0)
            proj = p0[None, :] + t[:, None] * seg[None, :]
            dists = np.linalg.norm(sub - proj, axis=1)
        imax = int(np.argmax(dists))
        if float(dists[imax]) > eps:
            split = i0 + 1 + imax
            keep[split] = True
            stack.append((i0, split))
            stack.append((split, i1))
    return pts[keep]


def trace_iso_contours_2d(
    xs: np.ndarray,
    ys: np.ndarray,
    field_2d: np.ndarray,
    level: float,
    simplify_tol_mm: float = 0.14,
) -> List[np.ndarray]:
    """Extract ordered 2D iso-contours ``field_2d == level`` via marching squares."""
    nx, ny = field_2d.shape
    if nx < 2 or ny < 2:
        return []

    v00 = field_2d[:-1, :-1]
    v10 = field_2d[1:, :-1]
    v11 = field_2d[1:, 1:]
    v01 = field_2d[:-1, 1:]

    b0 = (v00 >= level).astype(np.int8)
    b1 = (v10 >= level).astype(np.int8)
    b2 = (v11 >= level).astype(np.int8)
    b3 = (v01 >= level).astype(np.int8)
    code = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)

    active_ix, active_iy = np.where((code > 0) & (code < 15))
    if len(active_ix) == 0:
        return []

    # Marching-squares directed edge table (keeps >= level interior on the left)
    # Edges: 0=bottom(00-10), 1=right(10-11), 2=top(01-11), 3=left(00-01)
    ms_table: Dict[int, Tuple[Tuple[int, int], ...]] = {
        1: ((3, 0),),
        2: ((0, 1),),
        3: ((3, 1),),
        4: ((1, 2),),
        5: ((3, 2), (1, 0)),
        6: ((0, 2),),
        7: ((3, 2),),
        8: ((2, 3),),
        9: ((2, 0),),
        10: ((0, 3), (2, 1)),
        11: ((2, 1),),
        12: ((1, 3),),
        13: ((1, 0),),
        14: ((0, 3),),
    }

    def _edge_pt_and_key(ix: int, iy: int, edge_id: int) -> Tuple[Tuple[int, int, int], Tuple[float, float]]:
        x0, x1 = float(xs[ix]), float(xs[ix + 1])
        y0, y1 = float(ys[iy]), float(ys[iy + 1])
        if edge_id == 0:  # bottom: (ix, iy) - (ix+1, iy)
            fa, fb = float(field_2d[ix, iy]), float(field_2d[ix + 1, iy])
            t = 0.5 if abs(fb - fa) < 1e-12 else max(0.0, min(1.0, (level - fa) / (fb - fa)))
            return (0, ix, iy), (x0 + t * (x1 - x0), y0)
        if edge_id == 1:  # right: (ix+1, iy) - (ix+1, iy+1)
            fa, fb = float(field_2d[ix + 1, iy]), float(field_2d[ix + 1, iy + 1])
            t = 0.5 if abs(fb - fa) < 1e-12 else max(0.0, min(1.0, (level - fa) / (fb - fa)))
            return (1, ix + 1, iy), (x1, y0 + t * (y1 - y0))
        if edge_id == 2:  # top: (ix, iy+1) - (ix+1, iy+1)
            fa, fb = float(field_2d[ix, iy + 1]), float(field_2d[ix + 1, iy + 1])
            t = 0.5 if abs(fb - fa) < 1e-12 else max(0.0, min(1.0, (level - fa) / (fb - fa)))
            return (0, ix, iy + 1), (x0 + t * (x1 - x0), y1)
        # left: (ix, iy) - (ix, iy+1)
        fa, fb = float(field_2d[ix, iy]), float(field_2d[ix, iy + 1])
        t = 0.5 if abs(fb - fa) < 1e-12 else max(0.0, min(1.0, (level - fa) / (fb - fa)))
        return (1, ix, iy), (x0, y0 + t * (y1 - y0))

    adj: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = {}
    in_deg: Dict[Tuple[int, int, int], int] = {}
    pt_map: Dict[Tuple[int, int, int], Tuple[float, float]] = {}

    for ix_np, iy_np in zip(active_ix, active_iy):
        ix, iy = int(ix_np), int(iy_np)
        c_val = int(code[ix, iy])
        for ea, eb in ms_table.get(c_val, ()):
            ka, pa = _edge_pt_and_key(ix, iy, ea)
            kb, pb = _edge_pt_and_key(ix, iy, eb)
            pt_map[ka] = pa
            pt_map[kb] = pb
            adj.setdefault(ka, []).append(kb)
            in_deg[kb] = in_deg.get(kb, 0) + 1
            in_deg.setdefault(ka, 0)

    contours: List[np.ndarray] = []
    # Trace open chains first (in_deg == 0), then closed rings
    starts = [k for k, deg in in_deg.items() if deg == 0 and adj.get(k)]
    for pass_open in (True, False):
        seed_keys = starts if pass_open else list(adj.keys())
        for sk in seed_keys:
            while adj.get(sk):
                chain = [pt_map[sk]]
                cur = sk
                while adj.get(cur):
                    nxt = adj[cur].pop(0)
                    chain.append(pt_map[nxt])
                    cur = nxt
                    if cur == sk:
                        break
                if len(chain) >= 3:
                    arr = _rdp_simplify_2d(np.asarray(chain, dtype=np.float64), eps=simplify_tol_mm)
                    if len(arr) >= 2 and float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1))) >= 0.8:
                        contours.append(arr)
    return contours


# ---------------------------------------------------------------------------
# 2. Arbitrary 2.5D Level-Set Clearing, 3D Ball Scallop, & Hole/Thread Builders
# ---------------------------------------------------------------------------
def _sweep_segment_dexels(
    xs: np.ndarray,
    ys: np.ndarray,
    z_grid: np.ndarray,
    x0_g: float,
    y0_g: float,
    pitch: float,
    cutter_radius_mm: float,
    z_min_s: float,
    z_max_s: float,
    seg: C.Segment,
    *,
    mutate: bool = True,
) -> float:
    """Evaluate or carve 2.5D dexels along either a linear or circular-arc ``C.Segment``."""
    if seg.kind == C.SegmentKind.ARC and seg.arc is not None:
        arc = seg.arc
        a2d = Arc2D(
            start=(seg.start_mm[0], seg.start_mm[1]),
            end=(seg.end_mm[0], seg.end_mm[1]),
            center=(arc.centre_mm[0], arc.centre_mm[1]),
            radius=math.hypot(seg.start_mm[0] - arc.centre_mm[0], seg.start_mm[1] - arc.centre_mm[1]),
            cw=(arc.direction == C.ArcDirection.CW),
            full_circle=False,
        )
        pts2 = sample_arc_points(a2d, max_chord_err_mm=min(0.015, 0.08 * pitch), max_step_mm=max(0.15, 0.45 * pitch))
        z0, z1 = float(seg.start_mm[2]), float(seg.end_mm[2])
        n_s = max(1, len(pts2) - 1)
        tot_vol = 0.0
        for k in range(n_s):
            za = z0 + (k / n_s) * (z1 - z0)
            zb = z0 + ((k + 1) / n_s) * (z1 - z0)
            tot_vol += _sweep_removes_or_updates_dexels(
                xs,
                ys,
                z_grid,
                x0_g,
                y0_g,
                pitch,
                cutter_radius_mm,
                z_min_s,
                z_max_s,
                (float(pts2[k, 0]), float(pts2[k, 1]), za),
                (float(pts2[k + 1, 0]), float(pts2[k + 1, 1]), zb),
                mutate=mutate,
            )
        return tot_vol
    return _sweep_removes_or_updates_dexels(
        xs,
        ys,
        z_grid,
        x0_g,
        y0_g,
        pitch,
        cutter_radius_mm,
        z_min_s,
        z_max_s,
        seg.start_mm,
        seg.end_mm,
        mutate=mutate,
    )


def _make_motion_plan_from_segs(
    segs: List[C.Segment],
    z_safe_mm: float,
    rapid_mm_s: float = 100.0,
    max_accel_mm_s2: float = 150.0,
    provenance: str = "diffcam:arbitrary_cad",
) -> C.MotionPlan:
    if not segs:
        segs = [
            C.Segment(
                id="noop0",
                kind=C.SegmentKind.RAPID,
                start_mm=(0.0, 0.0, z_safe_mm),
                end_mm=(0.0, 0.0, z_safe_mm),
                feed_mm_s=None,
                duration_s=0.001,
            )
        ]
    else:
        durs = C.blended_segment_durations(segs, rapid_mm_s, max_accel_mm_s2)
        segs = [dataclasses.replace(s, duration_s=max(1e-5, float(d))) for s, d in zip(segs, durs)]
    return C.MotionPlan(
        frame=C.Frame.MACHINE,
        timing_rule=C.TimingRule.BLENDED_ACCEL_BOUNDED,
        initial_state=C.MachineState(position_mm=(0.0, 0.0, z_safe_mm), frame=C.Frame.MACHINE),
        segments=tuple(segs),
        provenance=provenance,
    )


def build_facing_motion_plan(
    stock_min_mm: Tuple[float, float, float],
    stock_max_mm: Tuple[float, float, float],
    z_face_target_mm: float,
    z_start_top_mm: float,
    cutter_radius_mm: float,
    *,
    doc_mm: float,
    woc_mm: float,
    base_feed_mm_s: float,
    finish_allowance_mm: float = ROUGH_STOCK_TO_LEAVE_MM,
    rough_only: bool = False,
    finish_only: bool = False,
    rapid_mm_s: float = 100.0,
    z_safe_mm: float = 6.0,
) -> C.MotionPlan:
    """Multi-pass bidirectional zig-zag facing with optional rough-only / finish-only split at ``z_face_target_mm``.

    When ``total_dz > 0.38`` mm and ``finish_allowance_mm > 0``, roughing passes stop at
    ``z_face_target_mm + min(finish_allowance_mm, 0.5 * total_dz)`` and are followed by a
    dedicated ``0.50 * D`` stepover finishing skim at ``z_face_target_mm``.
    """
    x0, y0, _ = stock_min_mm
    x1, y1, _ = stock_max_mm
    segs: List[C.Segment] = []
    cur = (0.0, 0.0, z_safe_mm)
    sid = 0

    def _push(pt: Tuple[float, float, float], kind: C.SegmentKind, feed: Optional[float]) -> None:
        nonlocal cur, sid
        dist = math.dist(cur, pt)
        if dist <= 1e-7:
            return
        spd = rapid_mm_s if kind == C.SegmentKind.RAPID or feed is None else feed
        segs.append(
            C.Segment(
                id=f"fc{sid:04d}",
                kind=kind,
                start_mm=cur,
                end_mm=pt,
                feed_mm_s=None if kind == C.SegmentKind.RAPID else round(float(spd), 4),
                duration_s=dist / max(spd, 1e-6),
            )
        )
        cur = pt
        sid += 1

    total_dz = max(0.0, z_start_top_mm - z_face_target_mm)
    if total_dz <= 1e-4:
        return _make_motion_plan_from_segs([], z_safe_mm, rapid_mm_s, provenance="diffcam:facing")

    diam = 2.0 * cutter_radius_mm
    z_passes: List[Tuple[float, float, float]] = []
    if finish_only:
        fin_woc = min(float(woc_mm), max(0.5, 0.50 * diam))
        fin_feed = 0.85 * float(base_feed_mm_s)
        z_passes.append((float(z_face_target_mm), fin_woc, fin_feed))
    elif rough_only:
        fin_allow = (
            min(max(0.0, float(finish_allowance_mm)), 0.8 * total_dz)
            if total_dz > float(finish_allowance_mm) + 0.05
            else 0.0
        )
        rough_dz = total_dz - fin_allow
        if rough_dz > 1e-4:
            n_z = max(1, int(math.ceil(rough_dz / max(doc_mm, 0.25))))
            for k in range(n_z):
                zc = z_face_target_mm + fin_allow if k == n_z - 1 else z_start_top_mm - (k + 1) * (rough_dz / n_z)
                z_passes.append((zc, float(woc_mm), float(base_feed_mm_s)))
    else:
        fin_allow = min(max(0.0, float(finish_allowance_mm)), 0.5 * total_dz) if total_dz > 0.38 else 0.0
        rough_dz = total_dz - fin_allow
        if rough_dz > 1e-4:
            n_z = max(1, int(math.ceil(rough_dz / max(doc_mm, 0.25))))
            for k in range(n_z):
                zc = z_face_target_mm + fin_allow if k == n_z - 1 else z_start_top_mm - (k + 1) * (rough_dz / n_z)
                z_passes.append((zc, float(woc_mm), float(base_feed_mm_s)))

        fin_woc = min(float(woc_mm), max(0.5, 0.50 * diam)) if fin_allow > 1e-4 else float(woc_mm)
        fin_feed = (0.85 * float(base_feed_mm_s)) if fin_allow > 1e-4 else float(base_feed_mm_s)
        z_passes.append((float(z_face_target_mm), fin_woc, fin_feed))

    if not z_passes:
        return _make_motion_plan_from_segs([], z_safe_mm, rapid_mm_s, provenance="diffcam:facing")

    lead_x = cutter_radius_mm + 1.5
    for z_cut, pass_woc, pass_feed in z_passes:
        n_y = max(1, int(math.ceil((y1 - y0) / max(pass_woc, 0.5))))
        ys_pass = (
            np.linspace(y0 + 0.30 * pass_woc, y1 - 0.30 * pass_woc, n_y)
            if n_y > 1
            else np.array([0.5 * (y0 + y1)])
        )
        x_left = x0 - lead_x
        x_right = x1 + lead_x
        _push((x_left, float(ys_pass[0]), z_safe_mm), C.SegmentKind.RAPID, None)
        _push((x_left, float(ys_pass[0]), z_cut), C.SegmentKind.FEED, 0.65 * pass_feed)
        for idx, yp in enumerate(ys_pass):
            yf = float(yp)
            if idx > 0:
                _push((cur[0], yf, z_cut), C.SegmentKind.FEED, pass_feed)
            x_end = x_right if (idx % 2 == 0) else x_left
            _push((x_end, yf, z_cut), C.SegmentKind.FEED, pass_feed)
        _push((cur[0], cur[1], z_safe_mm), C.SegmentKind.RAPID, None)

    _push((0.0, 0.0, z_safe_mm), C.SegmentKind.RAPID, None)
    return _make_motion_plan_from_segs(segs, z_safe_mm, rapid_mm_s, provenance="diffcam:facing")


_STRUCT_8_CAD = np.ones((3, 3), dtype=np.int32)


def _rotate_closed_loop_nearest(loop: np.ndarray, cur_xy: Tuple[float, float]) -> np.ndarray:
    """Cyclically shift a closed 2D loop so vertex 0 is nearest ``cur_xy`` (preserving climb orientation)."""
    if len(loop) < 4:
        return loop
    ring = loop[:-1]
    d2 = (ring[:, 0] - cur_xy[0]) ** 2 + (ring[:, 1] - cur_xy[1]) ** 2
    best_i = int(np.argmin(d2))
    if best_i == 0:
        return loop
    return np.vstack([ring[best_i:], ring[:best_i], ring[best_i : best_i + 1]])


def build_levelset_clearing_motion_plan(
    xs: np.ndarray,
    ys: np.ndarray,
    z_target_safe: np.ndarray,
    z_ipw: np.ndarray,
    cutter_radius_mm: float,
    *,
    z_top_start_mm: float,
    z_bottom_limit_mm: float,
    doc_mm: float,
    woc_mm: float,
    base_feed_mm_s: float,
    radial_stock_mm: float = 0.04,
    axial_stock_mm: float = 0.0,
    is_rest: bool = False,
    rapid_mm_s: float = 100.0,
    z_safe_mm: float = 6.0,
    holder_bottom_mm: float = 35.0,
    holder_radius_mm: float = 0.0,
) -> C.MotionPlan:
    """Depth-first adaptive stay-down 2.5D pocket/boss/rest clearing via Euclidean EDT & live IPW."""
    pitch = float(xs[1] - xs[0]) if len(xs) > 1 else 0.5
    nx, ny = z_target_safe.shape
    x0_g = float(xs[0])
    y0_g = float(ys[0])
    segs: List[C.Segment] = []
    cur = (0.0, 0.0, z_safe_mm)
    sid = 0

    z_hi = float(z_top_start_mm)
    ax_stock = max(0.0, float(axial_stock_mm))
    z_target_eff = (
        np.where(
            z_target_safe < (z_hi - 0.10),
            np.minimum(z_hi - 0.05, z_target_safe + ax_stock),
            z_target_safe,
        )
        if ax_stock > 1e-6
        else z_target_safe
    )
    z_lo = max(float(z_bottom_limit_mm), float(np.min(z_target_eff)))
    if z_hi - z_lo <= 0.12:
        return _make_motion_plan_from_segs([], z_safe_mm, rapid_mm_s, provenance="diffcam:levelset_25d")

    # Live simulated dexel IPW updated on every FEED move for chronological stay-down routing
    z_sim = z_ipw.copy()
    z_min_s = float(min(z_lo - 5.0, np.min(z_target_eff) - 2.0))
    z_max_s = float(max(z_safe_mm + 2.0, np.max(z_ipw) + 2.0))

    def _push(pt: Tuple[float, float, float], kind: C.SegmentKind, feed: Optional[float]) -> None:
        nonlocal cur, sid
        dist = math.dist(cur, pt)
        if dist <= 1e-6:
            return
        if kind != C.SegmentKind.RAPID:
            _sweep_removes_or_updates_dexels(
                xs, ys, z_sim, x0_g, y0_g, pitch, cutter_radius_mm, z_min_s, z_max_s, cur, pt, mutate=True
            )
        spd = rapid_mm_s if kind == C.SegmentKind.RAPID or feed is None else feed
        segs.append(
            C.Segment(
                id=f"ls{sid:05d}",
                kind=kind,
                start_mm=cur,
                end_mm=pt,
                feed_mm_s=None if kind == C.SegmentKind.RAPID else round(float(spd), 4),
                duration_s=dist / max(spd, 1e-6),
            )
        )
        cur = pt
        sid += 1

    # 1. Detect genuine horizontal floors (ignoring angled chamfer/countersink/fillet slopes)
    gx_sl = np.zeros_like(z_target_eff)
    gy_sl = np.zeros_like(z_target_eff)
    if nx >= 3:
        gx_sl[1:-1, :] = 0.5 * np.abs(z_target_eff[2:, :] - z_target_eff[:-2, :])
    if ny >= 3:
        gy_sl[:, 1:-1] = 0.5 * np.abs(z_target_eff[:, 2:] - z_target_eff[:, :-2])
    flat_tol = max(0.035, 0.09 * pitch)
    in_band = (z_target_eff >= z_lo - 0.05) & (z_target_eff <= z_hi - 0.12)
    flat_cells = in_band & (gx_sl <= flat_tol) & (gy_sl <= flat_tol)

    true_floors: List[float] = []
    if np.any(flat_cells):
        q_vals = np.round(z_target_eff[flat_cells] * 20.0) / 20.0
        u_vals, u_cnts = np.unique(q_vals, return_counts=True)
        min_floor_px = max(10, int(math.ceil(3.5 / max(pitch * pitch, 1e-4))))
        floor_cands = [
            (float(v), int(c))
            for v, c in zip(u_vals, u_cnts)
            if c >= min_floor_px and (z_lo - 0.02 <= float(v) <= z_hi - 0.12)
        ]
        floor_cands.sort(key=lambda vc: vc[0], reverse=True)
        merged: List[Tuple[float, int]] = []
        for fv, fc in floor_cands:
            if merged and (merged[-1][0] - fv) < 0.25:
                if fc > merged[-1][1]:
                    merged[-1] = (fv, fc)
            else:
                merged.append((fv, fc))
        true_floors = [round(fv, 4) for fv, _ in merged]

    if np.any(z_target_eff <= z_lo + 0.08):
        if not true_floors or abs(true_floors[-1] - z_lo) > 0.18:
            if true_floors and (true_floors[-1] - z_lo) < 0.25:
                true_floors[-1] = round(z_lo, 4)
            else:
                true_floors.append(round(z_lo, 4))
    elif not true_floors:
        true_floors.append(round(z_lo, 4))

    true_floors = sorted(set(true_floors), reverse=True)

    # Subdivide intervals between z_hi and each true floor evenly by step_z (zero thin slivers)
    step_z = max(0.5, float(doc_mm))
    z_levels: List[float] = []
    z_prev_f = z_hi
    for zf in true_floors:
        dz_int = z_prev_f - zf
        if dz_int <= 0.14:
            if not z_levels:
                z_levels.append(zf)
            else:
                z_levels[-1] = zf
            z_prev_f = zf
            continue
        n_sub = max(1, int(math.ceil((dz_int - 0.08) / step_z)))
        for s_i in range(1, n_sub + 1):
            zv = zf if s_i == n_sub else round(z_prev_f - (s_i / n_sub) * dz_int, 4)
            if not z_levels or (z_levels[-1] - zv) >= 0.15:
                z_levels.append(zv)
            else:
                z_levels[-1] = zv
        z_prev_f = zf

    if not z_levels:
        return _make_motion_plan_from_segs([], z_safe_mm, rapid_mm_s, provenance="diffcam:levelset_25d")
    if len(z_levels) > 14:
        idx_keep = np.unique(np.round(np.linspace(0, len(z_levels) - 1, 12)).astype(int))
        z_levels = [z_levels[i] for i in idx_keep]

    # Pad grid by >= 2.15 * R + 1.5 mm around outer stock perimeter so open exterior contours have
    # a continuous, stock-free stay-down linking corridor around the outside of the billet.
    pad = max(3, int(math.ceil((2.15 * cutter_radius_mm + 1.5) / pitch)))
    xs_pad = np.concatenate(
        [
            xs[0] - np.arange(pad, 0, -1, dtype=np.float64) * pitch,
            xs,
            xs[-1] + np.arange(1, pad + 1, dtype=np.float64) * pitch,
        ]
    )
    ys_pad = np.concatenate(
        [
            ys[0] - np.arange(pad, 0, -1, dtype=np.float64) * pitch,
            ys,
            ys[-1] + np.arange(1, pad + 1, dtype=np.float64) * pitch,
        ]
    )
    nx_p, ny_p = len(xs_pad), len(ys_pad)
    x0_p, y0_p = float(xs_pad[0]), float(ys_pad[0])

    step_xy = max(0.35, float(woc_mm))
    grid_guard = (0.12 * pitch) if radial_stock_mm >= 0.15 else (0.50 * pitch)
    r_req = cutter_radius_mm + max(0.05, radial_stock_mm) + grid_guard
    reach_r = cutter_radius_mm * (0.82 if is_rest else 0.96)
    simp_tol = min(0.10, 0.18 * pitch)
    closed_tol = max(0.35, 1.15 * pitch)

    safe_cache: Dict[float, np.ndarray] = {}

    def _get_safe_mask(z_val: float) -> np.ndarray:
        zk = round(float(z_val), 3)
        cached = safe_cache.get(zk)
        if cached is not None:
            return cached
        p_sol = np.zeros((nx_p, ny_p), dtype=bool)
        p_sol[pad : pad + nx, pad : pad + ny] = z_target_eff > (zk + 0.035)
        d_prt = (
            distance_transform_edt(~p_sol) * pitch
            if np.any(p_sol)
            else np.full((nx_p, ny_p), 999.0, dtype=np.float64)
        )
        sm = d_prt >= r_req
        safe_cache[zk] = sm
        return sm

    def _local_sim_ceil(px_c: float, py_c: float, extra_r: float = 0.0) -> float:
        rad_c = max(0.05, cutter_radius_mm + extra_r - 0.35 * pitch)
        ix0_c = max(0, int(math.floor((px_c - rad_c - x0_g) / pitch)))
        ix1_c = min(nx, int(math.ceil((px_c + rad_c - x0_g) / pitch)) + 1)
        iy0_c = max(0, int(math.floor((py_c - rad_c - y0_g) / pitch)))
        iy1_c = min(ny, int(math.ceil((py_c + rad_c - y0_g) / pitch)) + 1)
        if ix0_c < ix1_c and iy0_c < iy1_c:
            sub_x = xs[ix0_c:ix1_c, None] - px_c
            sub_y = ys[None, iy0_c:iy1_c] - py_c
            disk = (sub_x * sub_x + sub_y * sub_y) <= (rad_c * rad_c)
            if np.any(disk):
                return float(np.max(z_sim[ix0_c:ix1_c, iy0_c:iy1_c][disk]))
            return float(z_sim[min(max(int(round((px_c - x0_g) / pitch)), 0), nx - 1), min(max(int(round((py_c - y0_g) / pitch)), 0), ny - 1)])
        return z_min_s

    def _chord_in_mask(pa_xy: Tuple[float, float], pb_xy: Tuple[float, float], mask_2d: np.ndarray) -> bool:
        d_xy = math.hypot(pb_xy[0] - pa_xy[0], pb_xy[1] - pa_xy[1])
        n_chk = max(2, int(math.ceil(d_xy / max(0.35 * pitch, 0.18))))
        for s_k in range(n_chk + 1):
            u_f = s_k / n_chk
            mx = pa_xy[0] + u_f * (pb_xy[0] - pa_xy[0])
            my = pa_xy[1] + u_f * (pb_xy[1] - pa_xy[1])
            ix_m = int(round((mx - x0_p) / pitch))
            iy_m = int(round((my - y0_p) / pitch))
            if not (0 <= ix_m < nx_p and 0 <= iy_m < ny_p and mask_2d[ix_m, iy_m]):
                return False
        return True

    def _holder_safe_chord(pa_xy: Tuple[float, float], pb_xy: Tuple[float, float], z_tip: float) -> bool:
        if holder_radius_mm <= cutter_radius_mm + 0.1:
            return True
        z_hld = z_tip + holder_bottom_mm
        if z_hld > z_max_s:
            return True
        ix0 = max(0, int(math.floor((min(pa_xy[0], pb_xy[0]) - holder_radius_mm - x0_g) / pitch)))
        ix1 = min(nx, int(math.ceil((max(pa_xy[0], pb_xy[0]) + holder_radius_mm - x0_g) / pitch)) + 1)
        iy0 = max(0, int(math.floor((min(pa_xy[1], pb_xy[1]) - holder_radius_mm - y0_g) / pitch)))
        iy1 = min(ny, int(math.ceil((max(pa_xy[1], pb_xy[1]) + holder_radius_mm - y0_g) / pitch)) + 1)
        if ix0 < ix1 and iy0 < iy1 and float(np.max(z_sim[ix0:ix1, iy0:iy1])) > z_hld - 0.15:
            return False
        return True

    def _route_cleared_glide(
        pa_xy: Tuple[float, float],
        pb_xy: Tuple[float, float],
        z_glide: float,
        safe_2d: np.ndarray,
    ) -> Optional[List[Tuple[float, float]]]:
        """Find a collision-free stay-down 2D path at ``z_glide`` through cleared IPW."""
        r_chk = max(0.08, cutter_radius_mm - 0.02)
        # Fast check 1: direct straight chord in 100% cleared air (strictly <= 1e-7 for early-exit probe!)
        if (
            _chord_in_mask(pa_xy, pb_xy, safe_2d)
            and _holder_safe_chord(pa_xy, pb_xy, z_glide)
            and _sweep_removes_or_updates_dexels(
                xs, ys, z_sim, x0_g, y0_g, pitch, r_chk, z_min_s, z_max_s,
                (pa_xy[0], pa_xy[1], z_glide), (pb_xy[0], pb_xy[1], z_glide), mutate=False,
            ) <= 1e-7
        ):
            return [pa_xy, pb_xy]

        # Build cleared-IPW passable grid at z_glide
        uncut_g = np.zeros((nx_p, ny_p), dtype=bool)
        uncut_g[pad : pad + nx, pad : pad + ny] = z_sim > (z_glide - 0.05)
        if np.any(uncut_g):
            dist_uncut = distance_transform_edt(~uncut_g) * pitch
            clr_mask = dist_uncut >= max(0.0, cutter_radius_mm - 0.55 * pitch)
        else:
            clr_mask = np.ones((nx_p, ny_p), dtype=bool)

        if holder_radius_mm > cutter_radius_mm + 0.1 and (z_glide + holder_bottom_mm) <= z_max_s:
            hld_obs = np.zeros((nx_p, ny_p), dtype=bool)
            hld_obs[pad : pad + nx, pad : pad + ny] = z_sim > (z_glide + holder_bottom_mm - 0.15)
            if np.any(hld_obs):
                clr_mask = clr_mask & ((distance_transform_edt(~hld_obs) * pitch) >= (holder_radius_mm + 0.5 * pitch))

        passable = safe_2d & clr_mask

        def _snap_p(pt_xy: Tuple[float, float]) -> Optional[Tuple[int, int]]:
            ci = min(max(int(round((pt_xy[0] - x0_p) / pitch)), 0), nx_p - 1)
            cj = min(max(int(round((pt_xy[1] - y0_p) / pitch)), 0), ny_p - 1)
            best_ij: Optional[Tuple[int, int]] = None
            best_d2 = float("inf")
            for di in range(-2, 3):
                ii = ci + di
                if ii < 0 or ii >= nx_p:
                    continue
                for dj in range(-2, 3):
                    jj = cj + dj
                    if jj < 0 or jj >= ny_p:
                        continue
                    if not passable[ii, jj]:
                        continue
                    gpt = (float(xs_pad[ii]), float(ys_pad[jj]))
                    if not _chord_in_mask(pt_xy, gpt, safe_2d) or not _holder_safe_chord(pt_xy, gpt, z_glide):
                        continue
                    if _sweep_removes_or_updates_dexels(
                        xs, ys, z_sim, x0_g, y0_g, pitch, r_chk, z_min_s, z_max_s,
                        (pt_xy[0], pt_xy[1], z_glide), (gpt[0], gpt[1], z_glide), mutate=False,
                    ) > 1e-7:
                        continue
                    d2 = (gpt[0] - pt_xy[0]) ** 2 + (gpt[1] - pt_xy[1]) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_ij = (ii, jj)
            return best_ij

        s_ij = _snap_p(pa_xy)
        g_ij = _snap_p(pb_xy)
        if s_ij is None or g_ij is None:
            return None

        pass_work = passable.copy()
        pass_work[s_ij[0], s_ij[1]] = True
        pass_work[g_ij[0], g_ij[1]] = True

        lbl_p, _ = label(pass_work, structure=_STRUCT_8_CAD)
        cid_p = int(lbl_p[s_ij[0], s_ij[1]])
        if cid_p == 0 or int(lbl_p[g_ij[0], g_ij[1]]) != cid_p:
            return None

        in_c = lbl_p == cid_p
        si, sj = s_ij
        gi, gj = g_ij
        if (si, sj) == (gi, gj):
            raw_chain = [pa_xy, (float(xs_pad[si]), float(ys_pad[sj])), pb_xy]
        else:
            g_cost = np.full((nx_p, ny_p), np.inf, dtype=np.float64)
            par_i = np.full((nx_p, ny_p), -1, dtype=np.int32)
            par_j = np.full((nx_p, ny_p), -1, dtype=np.int32)
            g_cost[si, sj] = 0.0
            diag = math.sqrt(2.0) * pitch
            nbrs = (
                (-1, 0, pitch), (1, 0, pitch), (0, -1, pitch), (0, 1, pitch),
                (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag),
            )
            h_init = pitch * (abs(gi - si) + abs(gj - sj) + (math.sqrt(2.0) - 2.0) * min(abs(gi - si), abs(gj - sj)))
            heap: List[Tuple[float, float, int, int]] = [(h_init, 0.0, si, sj)]
            found = False
            while heap:
                _, cg, ci, cj = heapq.heappop(heap)
                if cg > g_cost[ci, cj] + 1e-12:
                    continue
                if ci == gi and cj == gj:
                    found = True
                    break
                for di, dj, sd in nbrs:
                    ni, nj = ci + di, cj + dj
                    if 0 <= ni < nx_p and 0 <= nj < ny_p and in_c[ni, nj]:
                        if di != 0 and dj != 0 and not (in_c[ci + di, cj] and in_c[ci, cj + dj]):
                            continue
                        ng = cg + sd
                        if ng + 1e-12 < g_cost[ni, nj]:
                            g_cost[ni, nj] = ng
                            par_i[ni, nj] = ci
                            par_j[ni, nj] = cj
                            dxi, dyi = abs(gi - ni), abs(gj - nj)
                            hv = 1.001 * pitch * (dxi + dyi + (math.sqrt(2.0) - 2.0) * min(dxi, dyi))
                            heapq.heappush(heap, (ng + hv, ng, ni, nj))
            if not found:
                return None
            pts_grid: List[Tuple[float, float]] = []
            ci, cj = gi, gj
            while ci >= 0 and cj >= 0:
                pts_grid.append((float(xs_pad[ci]), float(ys_pad[cj])))
                if ci == si and cj == sj:
                    break
                ci, cj = int(par_i[ci, cj]), int(par_j[ci, cj])
            pts_grid.reverse()
            raw_chain = [pa_xy] + pts_grid + [pb_xy]

        dedup: List[Tuple[float, float]] = [raw_chain[0]]
        for p in raw_chain[1:]:
            if math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) > 1e-4:
                dedup.append(p)
        if len(dedup) < 2:
            return None

        # Greedy collision-free stay-down chord simplification
        simp: List[Tuple[float, float]] = [dedup[0]]
        idx_s = 0
        n_d = len(dedup)
        while idx_s < n_d - 1:
            jumped = idx_s + 1
            for prb in range(n_d - 1, idx_s + 1, -1):
                qa, qb = dedup[idx_s], dedup[prb]
                if (
                    _chord_in_mask(qa, qb, safe_2d)
                    and _holder_safe_chord(qa, qb, z_glide)
                    and _sweep_removes_or_updates_dexels(
                        xs, ys, z_sim, x0_g, y0_g, pitch, r_chk, z_min_s, z_max_s,
                        (qa[0], qa[1], z_glide), (qb[0], qb[1], z_glide), mutate=False,
                    ) <= 1e-7
                ):
                    jumped = prb
                    break
            qa, qb = dedup[idx_s], dedup[jumped]
            if not _chord_in_mask(qa, qb, safe_2d) or not _holder_safe_chord(qa, qb, z_glide):
                return None
            simp.append(qb)
            idx_s = jumped

        tot_len = sum(math.hypot(simp[k + 1][0] - simp[k][0], simp[k + 1][1] - simp[k][1]) for k in range(len(simp) - 1))
        if tot_len > 280.0:
            return None
        return simp

    # 2. Extract connected pocket/contour regions across all Z levels
    # Each node: (l_idx, z_cut, reg_mask, loops_with_rank[(rank, arr, is_closed)], centroid_xy)
    region_nodes: List[Tuple[int, float, np.ndarray, List[Tuple[int, np.ndarray, bool]], Tuple[float, float]]] = []
    ipw_init_pad = np.zeros((nx_p, ny_p), dtype=np.float64) - 1e6
    ipw_init_pad[pad : pad + nx, pad : pad + ny] = z_ipw

    for l_idx, z_cut in enumerate(z_levels):
        safe_mask = _get_safe_mask(z_cut)
        ipw_solid = ipw_init_pad > (z_cut + 0.06)
        if not np.any(ipw_solid):
            continue
        dist_ipw = distance_transform_edt(~ipw_solid) * pitch
        active = safe_mask & (dist_ipw <= reach_r)
        if int(np.count_nonzero(active)) < 4:
            continue

        # Cluster active cells into distinct spatial pockets/regions within safe_mask
        bridge_mm = (2.1 * cutter_radius_mm if is_rest else 0.75 * cutter_radius_mm) + pitch
        bridged = safe_mask & ((distance_transform_edt(~active) * pitch) <= bridge_mm)
        lbl_reg, n_reg = label(bridged, structure=_STRUCT_8_CAD)

        for r_id in range(1, n_reg + 1):
            reg_active = active & (lbl_reg == r_id)
            if int(np.count_nonzero(reg_active)) < 4:
                continue
            d_in = distance_transform_edt(reg_active) * pitch
            d_max = float(np.max(d_in))
            if d_max <= 0.15 * pitch:
                continue

            iso_vals: List[float] = [min(0.50 * pitch, 0.45 * d_max)]
            lv = iso_vals[0] + step_xy
            while lv < d_max - 0.20 * pitch and len(iso_vals) < 36:
                iso_vals.append(lv)
                lv += step_xy

            reg_loops: List[Tuple[int, np.ndarray, bool]] = []
            for rnk, iv in enumerate(reversed(iso_vals)):
                lps = trace_iso_contours_2d(xs_pad, ys_pad, d_in, iv, simplify_tol_mm=simp_tol)
                for lp in lps:
                    is_cl = len(lp) >= 4 and math.hypot(float(lp[0, 0] - lp[-1, 0]), float(lp[0, 1] - lp[-1, 1])) <= closed_tol
                    if is_cl:
                        lp = np.vstack([lp[:-1], lp[0:1]])
                    reg_loops.append((rnk, lp, is_cl))

            if not reg_loops:
                continue
            pts_ij = np.argwhere(reg_active)
            c_xy = (float(xs_pad[int(round(float(pts_ij[:, 0].mean())))]), float(ys_pad[int(round(float(pts_ij[:, 1].mean())))]))
            region_nodes.append((l_idx, z_cut, reg_active, reg_loops, c_xy))

    if not region_nodes:
        return _make_motion_plan_from_segs([], z_safe_mm, rapid_mm_s, provenance="diffcam:levelset_25d")

    # 3. Build top-down prerequisite DAG (cutter overlap + holder clearance) for depth-first traversal
    n_nodes = len(region_nodes)
    parents: List[List[int]] = [[] for _ in range(n_nodes)]
    children: List[List[int]] = [[] for _ in range(n_nodes)]

    for v_idx in range(n_nodes):
        lv_v, zv, mask_v, _, _ = region_nodes[v_idx]
        if lv_v == 0:
            continue
        edt_v = distance_transform_edt(~mask_v) * pitch
        cut_zone = edt_v <= (cutter_radius_mm + 0.65 * step_xy + pitch)
        use_hld = holder_radius_mm > cutter_radius_mm + 0.1 and (zv + holder_bottom_mm) < (z_hi + 0.5)
        hld_zone = edt_v <= (holder_radius_mm + cutter_radius_mm + 2.0 * pitch) if use_hld else None

        for u_idx in range(v_idx):
            lv_u, zu, mask_u, _, _ = region_nodes[u_idx]
            if lv_u >= lv_v:
                continue
            need_dep = bool(np.any(mask_u & cut_zone))
            if not need_dep and hld_zone is not None and zu >= (zv + holder_bottom_mm - 1.0):
                need_dep = bool(np.any(mask_u & hld_zone))
            if need_dep:
                parents[v_idx].append(u_idx)
                children[u_idx].append(v_idx)

    rem_deps = [len(p) for p in parents]
    done_node = [False] * n_nodes
    last_node: Optional[int] = None

    def _ramp_and_trace_loop(loop: np.ndarray, is_cl: bool, z_from: float, z_cut: float) -> None:
        sx, sy = float(loop[0, 0]), float(loop[0, 1])
        dz_r = z_from - z_cut
        seg_vecs = np.diff(loop, axis=0)
        seg_lens = np.hypot(seg_vecs[:, 0], seg_vecs[:, 1])
        tot_lp_len = float(np.sum(seg_lens))

        # Check if stock along loop is already cleared near z_cut
        s_step = max(1, len(loop) // 16)
        max_sim_lp = max(_local_sim_ceil(float(loop[k, 0]), float(loop[k, 1])) for k in range(0, len(loop), s_step))
        if dz_r <= 0.04 or max_sim_lp <= z_cut + 0.05:
            if abs(cur[2] - z_cut) > 1e-5:
                _push((sx, sy, z_cut), C.SegmentKind.FEED, 1.15 * base_feed_mm_s if max_sim_lp <= z_cut + 0.05 else 0.70 * base_feed_mm_s)
            for k in range(1, len(loop)):
                _push((float(loop[k, 0]), float(loop[k, 1]), z_cut), C.SegmentKind.FEED, base_feed_mm_s)
            return

        z_eff_top = min(z_from, max(z_cut + 0.35, max_sim_lp + 0.35))
        if cur[2] > z_eff_top + 0.05:
            _push((sx, sy, z_eff_top), C.SegmentKind.FEED, 1.35 * base_feed_mm_s)
        dz_eff = max(0.0, z_eff_top - z_cut)
        ramp_run = min(50.0, max(1.8, 4.2 * dz_eff))

        if is_cl and tot_lp_len >= 1.0 and len(loop) >= 4:
            # Continuous helical contour ramp around closed loop directly into flat 360° pass
            ring = loop[:-1]
            n_r = len(ring)
            traveled = 0.0
            r_idx = 0
            guard_steps = 0
            while traveled < ramp_run - 1e-4 and guard_steps < max(24, 8 * n_r):
                nxt_i = (r_idx + 1) % n_r
                pa_r = ring[r_idx]
                pb_r = ring[nxt_i]
                ds = float(math.hypot(float(pb_r[0] - pa_r[0]), float(pb_r[1] - pa_r[1])))
                if ds > 1e-6:
                    traveled = min(ramp_run, traveled + ds)
                    zk = z_eff_top - (traveled / ramp_run) * dz_eff
                    _push((float(pb_r[0]), float(pb_r[1]), zk), C.SegmentKind.FEED, 0.68 * base_feed_mm_s)
                r_idx = nxt_i
                guard_steps += 1
            # Full flat cleanup circuit starting seamlessly at r_idx
            for step_c in range(1, n_r + 1):
                vi = (r_idx + step_c) % n_r
                _push((float(ring[vi, 0]), float(ring[vi, 1]), z_cut), C.SegmentKind.FEED, base_feed_mm_s)
        elif tot_lp_len >= 0.6 and len(loop) >= 2:
            # Smooth back-and-forth contour ramp along open chain prefix back to loop[0] at z_cut
            half_run = min(tot_lp_len, max(0.7, 0.5 * ramp_run))
            fwd_pts: List[Tuple[float, float]] = [(sx, sy)]
            acc_d = 0.0
            for k in range(1, len(loop)):
                px_k, py_k = float(loop[k, 0]), float(loop[k, 1])
                ds = math.hypot(px_k - fwd_pts[-1][0], py_k - fwd_pts[-1][1])
                if ds <= 1e-6:
                    continue
                if acc_d + ds >= half_run:
                    t_f = (half_run - acc_d) / ds
                    fwd_pts.append((fwd_pts[-1][0] + t_f * (px_k - fwd_pts[-1][0]), fwd_pts[-1][1] + t_f * (py_k - fwd_pts[-1][1])))
                    acc_d = half_run
                    break
                fwd_pts.append((px_k, py_k))
                acc_d += ds
            z_mid = 0.5 * (z_eff_top + z_cut)
            d_so_far = 0.0
            for k in range(1, len(fwd_pts)):
                d_so_far += math.hypot(fwd_pts[k][0] - fwd_pts[k - 1][0], fwd_pts[k][1] - fwd_pts[k - 1][1])
                zk = z_eff_top - (d_so_far / max(acc_d, 1e-6)) * (z_eff_top - z_mid)
                _push((fwd_pts[k][0], fwd_pts[k][1], zk), C.SegmentKind.FEED, 0.65 * base_feed_mm_s)
            d_so_far = 0.0
            for k in range(len(fwd_pts) - 2, -1, -1):
                d_so_far += math.hypot(fwd_pts[k][0] - fwd_pts[k + 1][0], fwd_pts[k][1] - fwd_pts[k + 1][1])
                zk = z_mid - (d_so_far / max(acc_d, 1e-6)) * (z_mid - z_cut)
                _push((fwd_pts[k][0], fwd_pts[k][1], zk), C.SegmentKind.FEED, 0.65 * base_feed_mm_s)
            for k in range(1, len(loop)):
                _push((float(loop[k, 0]), float(loop[k, 1]), z_cut), C.SegmentKind.FEED, base_feed_mm_s)
        else:
            _push((sx, sy, z_cut), C.SegmentKind.FEED, 0.50 * base_feed_mm_s)
            for k in range(1, len(loop)):
                _push((float(loop[k, 0]), float(loop[k, 1]), z_cut), C.SegmentKind.FEED, base_feed_mm_s)

    def _safe_retract_z_safe() -> None:
        if cur[2] >= z_safe_mm - 1e-5:
            return
        p_up = (cur[0], cur[1], z_safe_mm)
        v_probe = _sweep_removes_or_updates_dexels(
            xs, ys, z_sim, x0_g, y0_g, pitch, cutter_radius_mm, z_min_s, z_max_s, cur, p_up, mutate=False
        )
        if v_probe <= 1e-7:
            _push(p_up, C.SegmentKind.RAPID, None)
        else:
            _push(p_up, C.SegmentKind.FEED, min(rapid_mm_s * 0.85, 2.2 * base_feed_mm_s))

    # 4. Execute Region DAG Depth-First with Stay-Down Linking
    v_glide = min(rapid_mm_s * 0.85, 2.25 * base_feed_mm_s)
    rem_count = n_nodes
    while rem_count > 0:
        ready = [i for i in range(n_nodes) if not done_node[i] and rem_deps[i] == 0]
        if not ready:
            min_lv = min(region_nodes[i][0] for i in range(n_nodes) if not done_node[i])
            ready = [i for i in range(n_nodes) if not done_node[i] and region_nodes[i][0] == min_lv]

        cur_xy_now = (cur[0], cur[1])
        down_now = cur[2] < z_safe_mm - 0.25

        def _node_entry_xy(n_i: int) -> Tuple[float, float]:
            _, _, _, lps_n, c_xy_n = region_nodes[n_i]
            if not lps_n:
                return c_xy_n
            _, lp0, is_cl0 = lps_n[0]
            if is_cl0:
                d2 = (lp0[:, 0] - cur_xy_now[0]) ** 2 + (lp0[:, 1] - cur_xy_now[1]) ** 2
                bi = int(np.argmin(d2))
                return (float(lp0[bi, 0]), float(lp0[bi, 1]))
            return (float(lp0[0, 0]), float(lp0[0, 1]))

        def _node_score(n_i: int) -> Tuple[int, int, float, int]:
            lv_i, z_i, _, _, _ = region_nodes[n_i]
            is_child = 0 if (last_node is not None and n_i in children[last_node]) else 1
            ep = _node_entry_xy(n_i)
            d_xy = math.hypot(ep[0] - cur_xy_now[0], ep[1] - cur_xy_now[1])
            same_cav = 1
            if down_now:
                sm_ref = _get_safe_mask(max(cur[2], z_i))
                ix_a = min(max(int(round((cur_xy_now[0] - x0_p) / pitch)), 0), nx_p - 1)
                iy_a = min(max(int(round((cur_xy_now[1] - y0_p) / pitch)), 0), ny_p - 1)
                ix_b = min(max(int(round((ep[0] - x0_p) / pitch)), 0), nx_p - 1)
                iy_b = min(max(int(round((ep[1] - y0_p) / pitch)), 0), ny_p - 1)
                if sm_ref[ix_a, iy_a] and sm_ref[ix_b, iy_b]:
                    if _chord_in_mask(cur_xy_now, ep, sm_ref):
                        same_cav = 0
                    else:
                        lbl_s, _ = label(sm_ref, structure=_STRUCT_8_CAD)
                        if lbl_s[ix_a, iy_a] > 0 and lbl_s[ix_a, iy_a] == lbl_s[ix_b, iy_b]:
                            same_cav = 0
            return (is_child, same_cav, d_xy, lv_i)

        pick_n = min(ready, key=_node_score)
        done_node[pick_n] = True
        rem_count -= 1
        for ch_i in children[pick_n]:
            rem_deps[ch_i] = max(0, rem_deps[ch_i] - 1)

        _, z_cut, reg_mask, reg_loops, _ = region_nodes[pick_n]
        safe_mask_cut = _get_safe_mask(z_cut)

        # Within-region prerequisite-safe contour continuation (keeps multi-lobe offsets stay-down)
        n_lp = len(reg_loops)
        lp_parents: List[List[int]] = [[] for _ in range(n_lp)]
        lp_children: List[List[int]] = [[] for _ in range(n_lp)]
        by_rnk: Dict[int, List[int]] = {}
        for li, (rnk, _, _) in enumerate(reg_loops):
            by_rnk.setdefault(rnk, []).append(li)
        rnk_sorted = sorted(by_rnk.keys())
        dep_rad2 = (2.45 * step_xy + pitch) ** 2
        for r_pos in range(1, len(rnk_sorted)):
            prev_r = rnk_sorted[r_pos - 1]
            cur_r = rnk_sorted[r_pos]
            for ci_l in by_rnk[cur_r]:
                pts_c = reg_loops[ci_l][1]
                for pi_l in by_rnk[prev_r]:
                    pts_p = reg_loops[pi_l][1]
                    # Subsample up to 24 vertices for fast O(1) min-distance check
                    sc = pts_c[:: max(1, len(pts_c) // 24)]
                    sp = pts_p[:: max(1, len(pts_p) // 24)]
                    d2_min = float(np.min((sc[:, None, 0] - sp[None, :, 0]) ** 2 + (sc[:, None, 1] - sp[None, :, 1]) ** 2))
                    if d2_min <= dep_rad2:
                        lp_parents[ci_l].append(pi_l)
                        lp_children[pi_l].append(ci_l)

        lp_rem = [len(p) for p in lp_parents]
        lp_done = [False] * n_lp
        lp_left = n_lp

        while lp_left > 0:
            lp_ready = [i for i in range(n_lp) if not lp_done[i] and lp_rem[i] == 0]
            if not lp_ready:
                min_rk = min(reg_loops[i][0] for i in range(n_lp) if not lp_done[i])
                lp_ready = [i for i in range(n_lp) if not lp_done[i] and reg_loops[i][0] == min_rk]

            cxy = (cur[0], cur[1])

            def _lp_dist(li: int) -> Tuple[float, int]:
                rnk_l, arr_l, cl_l = reg_loops[li]
                if cl_l:
                    d2 = (arr_l[:, 0] - cxy[0]) ** 2 + (arr_l[:, 1] - cxy[1]) ** 2
                    return (float(math.sqrt(float(np.min(d2)))), rnk_l)
                return (math.hypot(float(arr_l[0, 0]) - cxy[0], float(arr_l[0, 1]) - cxy[1]), rnk_l)

            pick_l = min(lp_ready, key=_lp_dist)
            lp_done[pick_l] = True
            lp_left -= 1
            for ch_l in lp_children[pick_l]:
                lp_rem[ch_l] = max(0, lp_rem[ch_l] - 1)

            _, loop_raw, is_cl = reg_loops[pick_l]
            loop = _rotate_closed_loop_nearest(loop_raw, (cur[0], cur[1])) if is_cl else loop_raw
            sx, sy = float(loop[0, 0]), float(loop[0, 1])

            linked_stay_down = False
            if cur[2] < z_safe_mm - 0.2:
                dist_xy = math.hypot(sx - cur[0], sy - cur[1])
                # Tier 1: Direct horizontal stepover at z_cut
                if (
                    abs(cur[2] - z_cut) <= 1e-4
                    and dist_xy <= 2.65 * step_xy + cutter_radius_mm
                    and _chord_in_mask((cur[0], cur[1]), (sx, sy), safe_mask_cut)
                    and _holder_safe_chord((cur[0], cur[1]), (sx, sy), z_cut)
                ):
                    z_mid_ceil = _local_sim_ceil(0.5 * (cur[0] + sx), 0.5 * (cur[1] + sy))
                    if z_mid_ceil <= z_cut + doc_mm + 0.65:
                        _push((sx, sy, z_cut), C.SegmentKind.FEED, 0.88 * base_feed_mm_s)
                        for k in range(1, len(loop)):
                            _push((float(loop[k, 0]), float(loop[k, 1]), z_cut), C.SegmentKind.FEED, base_feed_mm_s)
                        linked_stay_down = True

                # Tier 2 & 3: Stay-down cleared-IPW glide (direct chord, 2D A*, or cleared-pocket lateral lead-in)
                if not linked_stay_down:
                    z_ref = max(cur[2], z_cut)
                    z_glide = min(z_safe_mm - 0.35, z_ref + 0.22)
                    r_air_chk = max(0.08, cutter_radius_mm - 0.02)
                    rise_ok = True
                    if z_glide > cur[2] + 1e-4:
                        v_up = _sweep_removes_or_updates_dexels(
                            xs, ys, z_sim, x0_g, y0_g, pitch, r_air_chk, z_min_s, z_max_s,
                            cur, (cur[0], cur[1], z_glide), mutate=False,
                        )
                        if v_up > 1e-7 or not _holder_safe_chord((cur[0], cur[1]), (cur[0], cur[1]), cur[2]):
                            rise_ok = False
                    if rise_ok:
                        sm_ref = _get_safe_mask(z_ref)
                        glide_pts = _route_cleared_glide((cur[0], cur[1]), (sx, sy), z_glide, sm_ref)
                        if glide_pts is not None and len(glide_pts) >= 2:
                            if abs(cur[2] - z_glide) > 1e-5:
                                _push((cur[0], cur[1], z_glide), C.SegmentKind.FEED, v_glide)
                            for gx_p, gy_p in glide_pts[1:]:
                                _push((gx_p, gy_p, z_glide), C.SegmentKind.FEED, v_glide)
                            _ramp_and_trace_loop(loop, is_cl, z_glide, z_cut)
                            linked_stay_down = True
                        else:
                            # Rest-pocket lateral lead-in: find a nearby cleared pocket interior point
                            # already machined down to z_cut and step laterally into (sx, sy, z_cut)!
                            lead_r_px = max(2, int(math.ceil((1.75 * cutter_radius_mm + step_xy) / pitch)))
                            ci_t = min(max(int(round((sx - x0_p) / pitch)), 0), nx_p - 1)
                            cj_t = min(max(int(round((sy - y0_p) / pitch)), 0), ny_p - 1)
                            best_lead: Optional[Tuple[float, float]] = None
                            best_ld2 = float("inf")
                            for di_l in range(-lead_r_px, lead_r_px + 1, max(1, lead_r_px // 4)):
                                ii_l = ci_t + di_l
                                if ii_l < 0 or ii_l >= nx_p:
                                    continue
                                for dj_l in range(-lead_r_px, lead_r_px + 1, max(1, lead_r_px // 4)):
                                    jj_l = cj_t + dj_l
                                    if jj_l < 0 or jj_l >= ny_p or not safe_mask_cut[ii_l, jj_l] or not sm_ref[ii_l, jj_l]:
                                        continue
                                    lx, ly = float(xs_pad[ii_l]), float(ys_pad[jj_l])
                                    ld2 = (lx - sx) ** 2 + (ly - sy) ** 2
                                    if ld2 >= best_ld2 or ld2 < (0.3 * pitch) ** 2:
                                        continue
                                    if _local_sim_ceil(lx, ly, extra_r=0.10) > z_cut + 0.04:
                                        continue
                                    if not _chord_in_mask((lx, ly), (sx, sy), safe_mask_cut) or not _holder_safe_chord((lx, ly), (sx, sy), z_cut):
                                        continue
                                    if _local_sim_ceil(0.5 * (lx + sx), 0.5 * (ly + sy)) > z_cut + doc_mm + 0.65:
                                        continue
                                    best_ld2 = ld2
                                    best_lead = (lx, ly)
                            if best_lead is not None:
                                g_lead = _route_cleared_glide((cur[0], cur[1]), best_lead, z_glide, sm_ref)
                                if g_lead is not None and len(g_lead) >= 2:
                                    v_drop = _sweep_removes_or_updates_dexels(
                                        xs, ys, z_sim, x0_g, y0_g, pitch, r_air_chk, z_min_s, z_max_s,
                                        (best_lead[0], best_lead[1], z_glide), (best_lead[0], best_lead[1], z_cut), mutate=False,
                                    )
                                    if v_drop <= 1e-7:
                                        if abs(cur[2] - z_glide) > 1e-5:
                                            _push((cur[0], cur[1], z_glide), C.SegmentKind.FEED, v_glide)
                                        for gx_p, gy_p in g_lead[1:]:
                                            _push((gx_p, gy_p, z_glide), C.SegmentKind.FEED, v_glide)
                                        _push((best_lead[0], best_lead[1], z_cut), C.SegmentKind.FEED, v_glide)
                                        _push((sx, sy, z_cut), C.SegmentKind.FEED, 0.72 * base_feed_mm_s)
                                        for k in range(1, len(loop)):
                                            _push((float(loop[k, 0]), float(loop[k, 1]), z_cut), C.SegmentKind.FEED, base_feed_mm_s)
                                        linked_stay_down = True

            # Tier 4: Safe z_safe_mm retract + rapid + contour ramp (only across solid walls/bosses)
            if not linked_stay_down:
                _safe_retract_z_safe()
                _push((sx, sy, z_safe_mm), C.SegmentKind.RAPID, None)
                z_loc_top = _local_sim_ceil(sx, sy)
                for k_chk in range(1, min(len(loop), 6)):
                    z_loc_top = max(z_loc_top, _local_sim_ceil(float(loop[k_chk, 0]), float(loop[k_chk, 1])))
                z_ramp_top = max(z_cut + 0.6, min(z_cut + max(1.0, doc_mm + 0.5), max(z_cut + 0.6, z_loc_top + 0.45)))
                z_above = min(z_safe_mm, max(z_ramp_top, z_loc_top + 0.75))
                if z_above < z_safe_mm - 1e-4:
                    v_dn = _sweep_removes_or_updates_dexels(
                        xs, ys, z_sim, x0_g, y0_g, pitch, cutter_radius_mm, z_min_s, z_max_s,
                        (sx, sy, z_safe_mm), (sx, sy, z_above), mutate=False,
                    )
                    if v_dn <= 1e-7:
                        _push((sx, sy, z_above), C.SegmentKind.RAPID, None)
                    else:
                        _push((sx, sy, z_above), C.SegmentKind.FEED, v_glide)
                _ramp_and_trace_loop(loop, is_cl, cur[2], z_cut)

        last_node = pick_n

    _safe_retract_z_safe()
    _push((0.0, 0.0, z_safe_mm), C.SegmentKind.RAPID, None)
    return _make_motion_plan_from_segs(segs, z_safe_mm, rapid_mm_s, provenance="diffcam:levelset_25d")


def _closest_pts_on_segs_2d(pts_xy: np.ndarray, segs_ab: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute closest points ``(M, 2)`` and Euclidean distances ``(M,)`` from 2D query points to segments ``(S, 4)``."""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    m = len(pts)
    if m == 0 or len(segs_ab) == 0:
        return pts.copy(), np.full((m,), 1e9, dtype=np.float64)
    a = segs_ab[:, 0:2]
    ab = segs_ab[:, 2:4] - a
    len2 = np.maximum(np.sum(ab * ab, axis=1), 1e-18)
    q_out = np.empty_like(pts)
    d_out = np.empty((m,), dtype=np.float64)
    batch = 128
    for i0 in range(0, m, batch):
        i1 = min(m, i0 + batch)
        p = pts[i0:i1]
        diff = p[:, None, :] - a[None, :, :]
        t = np.sum(diff * ab[None, :, :], axis=2) / len2[None, :]
        t = np.clip(t, 0.0, 1.0)
        proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d2 = np.sum((p[:, None, :] - proj) ** 2, axis=2)
        best_idx = np.argmin(d2, axis=1)
        rows = np.arange(i1 - i0)
        q_out[i0:i1] = proj[rows, best_idx]
        d_out[i0:i1] = np.sqrt(np.maximum(d2[rows, best_idx], 0.0))
    return q_out, d_out


def _slice_mesh_boundary_segments_2d(
    mesh_triangles_mm: np.ndarray,
    z_plane_mm: float,
    masked_holes_xy_r_z: Optional[Sequence[Tuple[float, float, float, float]]],
    z_cut_mm: float,
) -> np.ndarray:
    """Intersect 3D mesh triangles with horizontal plane ``Z = z_plane_mm`` into exact 2D segments ``(S, 4)``."""
    tris = np.asarray(mesh_triangles_mm, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    zv = tris[:, :, 2].copy()
    z_min = np.min(zv, axis=1)
    z_max = np.max(zv, axis=1)
    cross_mask = (z_min < z_plane_mm - 1e-7) & (z_max > z_plane_mm + 1e-7)
    if not np.any(cross_mask):
        return np.zeros((0, 4), dtype=np.float64)
    ctris = tris[cross_mask]
    cz = zv[cross_mask]
    # Infinitesimally perturb exact vertex ties so every straddling triangle cuts cleanly on 2 edges
    cz[np.abs(cz - z_plane_mm) <= 1e-8] += 1e-7

    segs_list: List[np.ndarray] = []
    # Vectorized edge pairs per crossing triangle: collect the 2 edges that straddle z_plane_mm
    ab_hits = np.zeros((len(ctris), 3, 2), dtype=np.float64)
    hit_cnt = np.zeros(len(ctris), dtype=np.int32)
    for ia, ib in ((0, 1), (1, 2), (2, 0)):
        za = cz[:, ia]
        zb = cz[:, ib]
        e_cross = (za < z_plane_mm) ^ (zb < z_plane_mm)
        idxs = np.flatnonzero(e_cross)
        if len(idxs) == 0:
            continue
        t = (z_plane_mm - za[idxs]) / (zb[idxs] - za[idxs])
        px = ctris[idxs, ia, 0] + t * (ctris[idxs, ib, 0] - ctris[idxs, ia, 0])
        py = ctris[idxs, ia, 1] + t * (ctris[idxs, ib, 1] - ctris[idxs, ia, 1])
        slot = hit_cnt[idxs]
        keep = slot < 2
        if np.any(keep):
            ki = idxs[keep]
            ks = slot[keep]
            ab_hits[ki, ks, 0] = px[keep]
            ab_hits[ki, ks, 1] = py[keep]
            hit_cnt[ki] += 1

    valid = hit_cnt == 2
    if not np.any(valid):
        return np.zeros((0, 4), dtype=np.float64)
    segs = np.hstack([ab_hits[valid, 0, :], ab_hits[valid, 1, :]])
    seg_len2 = (segs[:, 2] - segs[:, 0]) ** 2 + (segs[:, 3] - segs[:, 1]) ** 2
    segs = segs[seg_len2 > 1e-10]
    if len(segs) == 0:
        return segs

    if masked_holes_xy_r_z:
        mxs = 0.5 * (segs[:, 0] + segs[:, 2])
        mys = 0.5 * (segs[:, 1] + segs[:, 3])
        keep_m = np.ones(len(segs), dtype=bool)
        for cx, cy, mr, z_top_h in masked_holes_xy_r_z:
            if z_cut_mm <= float(z_top_h) + 0.25:
                inside_h = ((mxs - float(cx)) ** 2 + (mys - float(cy)) ** 2) <= (float(mr) + 0.12) ** 2
                keep_m &= ~inside_h
        segs = segs[keep_m]
    return segs


def _refine_horizontal_floors_from_triangles(
    true_floors: List[float],
    mesh_triangles_mm: Optional[np.ndarray],
    z_lo: float,
    z_hi: float,
) -> List[float]:
    """Snap detected floor elevations to exact horizontal CAD triangle planes."""
    if mesh_triangles_mm is None:
        return true_floors
    tris = np.asarray(mesh_triangles_mm, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
        return true_floors

    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    nvec = np.cross(e1, e2)
    nlen = np.linalg.norm(nvec, axis=1)
    z_span = np.max(tris[:, :, 2], axis=1) - np.min(tris[:, :, 2], axis=1)
    z_mean = np.mean(tris[:, :, 2], axis=1)
    area = 0.5 * np.abs(nvec[:, 2])

    valid = (
        (nlen > 1e-9)
        & (nvec[:, 2] > 0.999 * np.maximum(nlen, 1e-9))
        & (z_span < 0.015)
        & (z_mean >= z_lo - 0.05)
        & (z_mean <= z_hi - 0.05)
        & (area > 1e-6)
    )
    if not np.any(valid):
        return true_floors

    zs_v = z_mean[valid]
    ar_v = area[valid]
    order = np.argsort(zs_v)
    zs_v = zs_v[order]
    ar_v = ar_v[order]

    clusters: List[Tuple[float, float]] = []  # (z_exact, total_area)
    cur_wsum = float(zs_v[0] * ar_v[0])
    cur_asum = float(ar_v[0])
    cur_zref = float(zs_v[0])
    for zv, av in zip(zs_v[1:], ar_v[1:]):
        zvf, avf = float(zv), float(av)
        if abs(zvf - cur_zref) <= 0.02:
            cur_wsum += zvf * avf
            cur_asum += avf
        else:
            if cur_asum >= 2.0:
                clusters.append((cur_wsum / cur_asum, cur_asum))
            cur_wsum = zvf * avf
            cur_asum = avf
            cur_zref = zvf
    if cur_asum >= 2.0:
        clusters.append((cur_wsum / cur_asum, cur_asum))

    if not clusters:
        return true_floors

    refined: List[float] = []
    for fv in true_floors:
        near = min(clusters, key=lambda c: abs(c[0] - fv))
        if abs(near[0] - fv) <= 0.15:
            refined.append(round(near[0], 5))
        else:
            refined.append(fv)

    for cz, ca in clusters:
        if ca >= 3.5 and (z_lo - 0.02 <= cz <= z_hi - 0.08):
            if not any(abs(cz - rv) <= 0.15 for rv in refined):
                refined.append(round(cz, 5))

    return sorted(set(refined), reverse=True)


def estimate_ipw_wall_stock_mm(
    xs: np.ndarray,
    ys: np.ndarray,
    z_target_eff: np.ndarray,
    z_ipw: np.ndarray,
    cutter_radius_mm: float,
    z_top_mm: float,
    z_bottom_mm: float,
) -> Tuple[float, float, bool]:
    """Estimate remaining radial wall stock and wall verticality from the dexel IPW.

    Returns ``(effective_radial_woc_mm, max_radial_woc_mm, is_vertical_wall)``.
    """
    pitch = float(xs[1] - xs[0]) if len(xs) > 1 else 0.5
    dz = float(z_top_mm - z_bottom_mm)
    if dz <= 0.15:
        return 0.0, 0.0, True

    z_top_chk = float(z_top_mm) - min(0.85, 0.25 * dz)
    z_bot_chk = float(z_bottom_mm) + min(0.35, 0.20 * dz)
    part_top = z_target_eff > (z_top_chk + 0.05)
    part_bot = z_target_eff > (z_bot_chk + 0.05)
    step_diff = part_bot & (~part_top)
    if np.any(step_diff):
        is_vertical = bool(np.any(part_top)) and (
            float(np.max(distance_transform_edt(~part_top)[step_diff]) * pitch) <= max(0.85, 2.2 * pitch)
        )
    else:
        is_vertical = True

    z_lo_s = float(z_bottom_mm) + min(0.20, 0.15 * dz)
    z_hi_s = float(z_top_mm) - min(0.20, 0.15 * dz)
    if z_hi_s <= z_lo_s:
        z_samples = [0.5 * (float(z_bottom_mm) + float(z_top_mm))]
    else:
        z_samples = [float(z_s) for z_s in np.linspace(z_lo_s, z_hi_s, 4)]

    radial_samples: List[np.ndarray] = []
    for z_s in z_samples:
        part_sol = z_target_eff > (z_s + 0.05)
        ipw_sol = z_ipw > (z_s + 0.05)
        uncut = ipw_sol & (~part_sol)
        if not np.any(part_sol) or not np.any(uncut):
            continue
        d_part = distance_transform_edt(~part_sol) * pitch
        path_c = (d_part >= max(0.25 * pitch, float(cutter_radius_mm) - 0.55 * pitch)) & (
            d_part <= float(cutter_radius_mm) + 0.75 * pitch
        )
        if not np.any(path_c):
            continue
        in_sweep = (distance_transform_edt(~path_c) * pitch) <= (float(cutter_radius_mm) + 0.25 * pitch)
        wall_uncut = uncut & in_sweep
        if np.any(wall_uncut):
            radial_samples.append(d_part[wall_uncut])

    if not radial_samples:
        return 0.0, 0.0, is_vertical

    all_d = np.concatenate(radial_samples)
    p85 = float(np.percentile(all_d, 85))
    max_woc = float(np.max(all_d))
    eff_woc = max(ROUGH_STOCK_TO_LEAVE_MM, min(2.0 * float(cutter_radius_mm), p85 - 0.5 * pitch))
    return round(eff_woc, 4), round(max_woc, 4), is_vertical


def build_contour_finishing_motion_plan(
    xs: np.ndarray,
    ys: np.ndarray,
    z_target_safe: np.ndarray,
    z_ipw: np.ndarray,
    cutter_radius_mm: float,
    *,
    z_top_start_mm: float,
    z_bottom_limit_mm: float,
    doc_mm: float,
    woc_mm: float,
    base_feed_mm_s: float,
    rapid_mm_s: float = 100.0,
    z_safe_mm: float = 6.0,
    holder_bottom_mm: float = 35.0,
    holder_radius_mm: float = 0.0,
    mesh_triangles_mm: Optional[np.ndarray] = None,
    masked_holes_xy_r_z: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    brep_cylinders: Sequence[BRepCylinderWall] = (),
) -> C.MotionPlan:
    """2.5D horizontal floor skim & exact CAD-contour climb-milled wall finishing passes to 0.000 in."""
    pitch = float(xs[1] - xs[0]) if len(xs) > 1 else 0.5
    nx, ny = z_target_safe.shape
    x0_g = float(xs[0])
    y0_g = float(ys[0])
    segs: List[C.Segment] = []
    cur = (0.0, 0.0, z_safe_mm)
    sid = 0

    z_tgt_eff = z_target_safe
    if masked_holes_xy_r_z:
        z_tgt_eff = z_target_safe.copy()
        gx_m, gy_m = np.meshgrid(xs, ys, indexing="ij")
        for cx_h, cy_h, mr_h, z_top_h in masked_holes_xy_r_z:
            d2_h = (gx_m - float(cx_h)) ** 2 + (gy_m - float(cy_h)) ** 2
            in_h = d2_h <= float(mr_h) ** 2
            if np.any(in_h):
                r_in = float(mr_h) + 0.35 * pitch
                r_out = float(mr_h) + max(1.6, 2.8 * pitch)
                ring = (d2_h > r_in * r_in) & (d2_h <= r_out * r_out)
                z_seal = min(float(z_top_h), float(np.median(z_target_safe[ring]))) if np.any(ring) else float(z_top_h)
                z_tgt_eff[in_h] = np.maximum(z_tgt_eff[in_h], z_seal)

    z_hi = float(z_top_start_mm)
    z_lo = max(float(z_bottom_limit_mm), float(np.min(z_tgt_eff)))
    if z_hi - z_lo <= 0.12:
        return _make_motion_plan_from_segs([], z_safe_mm, rapid_mm_s, provenance="diffcam:contour_finish")

    z_sim = z_ipw.copy()
    z_min_s = float(min(z_lo - 5.0, np.min(z_target_safe) - 2.0))
    z_max_s = float(max(z_safe_mm + 2.0, np.max(z_ipw) + 2.0))

    def _push(pt: Tuple[float, float, float], kind: C.SegmentKind, feed: Optional[float]) -> None:
        nonlocal cur, sid
        dist = math.dist(cur, pt)
        if dist <= 1e-6:
            return
        if kind != C.SegmentKind.RAPID:
            _sweep_removes_or_updates_dexels(
                xs, ys, z_sim, x0_g, y0_g, pitch, cutter_radius_mm, z_min_s, z_max_s, cur, pt, mutate=True
            )
        spd = rapid_mm_s if kind == C.SegmentKind.RAPID or feed is None else feed
        segs.append(
            C.Segment(
                id=f"cf{sid:05d}",
                kind=kind,
                start_mm=cur,
                end_mm=pt,
                feed_mm_s=None if kind == C.SegmentKind.RAPID else round(float(spd), 4),
                duration_s=dist / max(spd, 1e-6),
            )
        )
        cur = pt
        sid += 1

    def _push_arc(end_pt: Tuple[float, float, float], center_xy: Tuple[float, float], cw: bool, feed: float) -> None:
        nonlocal cur, sid
        r0 = math.hypot(cur[0] - center_xy[0], cur[1] - center_xy[1])
        r1 = math.hypot(end_pt[0] - center_xy[0], end_pt[1] - center_xy[1])
        chord = math.dist(cur, end_pt)
        if chord <= 1e-5:
            return
        if r0 <= C.ARC_RADIUS_TOL_MM or r0 > 450.0:
            _push(end_pt, C.SegmentKind.FEED, feed)
            return
        if abs(r0 - r1) > C.ARC_RADIUS_TOL_MM:
            a_fb = Arc2D(
                start=(cur[0], cur[1]),
                end=(end_pt[0], end_pt[1]),
                center=(float(center_xy[0]), float(center_xy[1])),
                radius=0.5 * (r0 + r1),
                cw=cw,
                full_circle=False,
            )
            pts_fb = sample_arc_points(a_fb, max_chord_err_mm=0.005, max_step_mm=0.25)
            z_s, z_e = float(cur[2]), float(end_pt[2])
            n_fb = max(1, len(pts_fb) - 1)
            for k_fb in range(1, n_fb):
                zf = z_s + (k_fb / n_fb) * (z_e - z_s)
                _push((float(pts_fb[k_fb, 0]), float(pts_fb[k_fb, 1]), zf), C.SegmentKind.FEED, feed)
            _push(end_pt, C.SegmentKind.FEED, feed)
            return
        arc_data = C.ArcData(
            centre_mm=(float(center_xy[0]), float(center_xy[1]), float(cur[2])),
            plane=C.ArcPlane.XY,
            direction=C.ArcDirection.CW if cw else C.ArcDirection.CCW,
        )
        try:
            arc_len = C.arc_geometry(cur, end_pt, arc_data, segment_id=f"cf{sid:05d}")["length_mm"]
        except C.ContractError:
            _push(end_pt, C.SegmentKind.FEED, feed)
            return
        seg = C.Segment(
            id=f"cf{sid:05d}",
            kind=C.SegmentKind.ARC,
            start_mm=cur,
            end_mm=end_pt,
            feed_mm_s=round(float(feed), 4),
            arc=arc_data,
            duration_s=arc_len / max(feed, 1e-6),
        )
        _sweep_segment_dexels(
            xs, ys, z_sim, x0_g, y0_g, pitch, cutter_radius_mm, z_min_s, z_max_s, seg, mutate=True
        )
        segs.append(seg)
        cur = end_pt
        sid += 1

    # 1. Detect genuine horizontal floors (ignoring angled chamfers/fillets)
    gx_sl = np.zeros_like(z_tgt_eff)
    gy_sl = np.zeros_like(z_tgt_eff)
    if nx >= 3:
        gx_sl[1:-1, :] = 0.5 * np.abs(z_tgt_eff[2:, :] - z_tgt_eff[:-2, :])
    if ny >= 3:
        gy_sl[:, 1:-1] = 0.5 * np.abs(z_tgt_eff[:, 2:] - z_tgt_eff[:, :-2])
    flat_tol = max(0.035, 0.09 * pitch)
    in_band = (z_tgt_eff >= z_lo - 0.05) & (z_tgt_eff <= z_hi - 0.08)
    flat_cells = in_band & (gx_sl <= flat_tol) & (gy_sl <= flat_tol)

    true_floors: List[float] = []
    if np.any(flat_cells):
        q_vals = np.round(z_tgt_eff[flat_cells] * 20.0) / 20.0
        u_vals, u_cnts = np.unique(q_vals, return_counts=True)
        min_floor_px = max(10, int(math.ceil(3.5 / max(pitch * pitch, 1e-4))))
        floor_cands = [
            (float(v), int(c))
            for v, c in zip(u_vals, u_cnts)
            if c >= min_floor_px and (z_lo - 0.02 <= float(v) <= z_hi - 0.08)
        ]
        floor_cands.sort(key=lambda vc: vc[0], reverse=True)
        merged: List[Tuple[float, int]] = []
        for fv, fc in floor_cands:
            if merged and (merged[-1][0] - fv) < 0.25:
                if fc > merged[-1][1]:
                    merged[-1] = (fv, fc)
            else:
                merged.append((fv, fc))
        true_floors = [round(fv, 4) for fv, _ in merged]

    if np.any(z_tgt_eff <= z_lo + 0.08):
        if not true_floors or abs(true_floors[-1] - z_lo) > 0.18:
            if true_floors and (true_floors[-1] - z_lo) < 0.25:
                true_floors[-1] = round(z_lo, 4)
            else:
                true_floors.append(round(z_lo, 4))
    elif not true_floors:
        true_floors.append(round(z_lo, 4))
    true_floors = _refine_horizontal_floors_from_triangles(
        sorted(set(true_floors), reverse=True),
        mesh_triangles_mm,
        z_lo,
        z_hi,
    )

    pad = max(3, int(math.ceil((2.15 * cutter_radius_mm + 1.5) / pitch)))
    xs_pad = np.concatenate(
        [
            xs[0] - np.arange(pad, 0, -1, dtype=np.float64) * pitch,
            xs,
            xs[-1] + np.arange(1, pad + 1, dtype=np.float64) * pitch,
        ]
    )
    ys_pad = np.concatenate(
        [
            ys[0] - np.arange(pad, 0, -1, dtype=np.float64) * pitch,
            ys,
            ys[-1] + np.arange(1, pad + 1, dtype=np.float64) * pitch,
        ]
    )
    nx_p, ny_p = len(xs_pad), len(ys_pad)
    x0_p, y0_p = float(xs_pad[0]), float(ys_pad[0])

    has_tris = mesh_triangles_mm is not None and len(mesh_triangles_mm) > 0
    r_fin = cutter_radius_mm + (6e-4 if has_tris else max(0.025, 0.12 * pitch))
    r_safe_grid = cutter_radius_mm + max(0.03, 0.58 * pitch)
    simp_wall = min(0.012, 0.03 * pitch)
    simp_floor = min(0.06, 0.14 * pitch)
    closed_tol = max(0.35, 1.15 * pitch)
    step_floor = min(
        max(0.45, 0.14 * 2.0 * cutter_radius_mm, float(woc_mm)),
        max(0.45, 0.55 * 2.0 * cutter_radius_mm),
    )
    v_fin = 0.85 * float(base_feed_mm_s)
    v_glide = min(rapid_mm_s * 0.85, 2.25 * float(base_feed_mm_s))

    dist_cache: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
    slice_cache: Dict[float, np.ndarray] = {}

    def _get_dist_and_safe(z_val: float) -> Tuple[np.ndarray, np.ndarray]:
        zk = round(float(z_val), 3)
        cached = dist_cache.get(zk)
        if cached is not None:
            return cached
        p_sol = np.zeros((nx_p, ny_p), dtype=bool)
        p_sol[pad : pad + nx, pad : pad + ny] = z_tgt_eff > (zk + 0.035)
        d_prt = (
            distance_transform_edt(~p_sol) * pitch
            if np.any(p_sol)
            else np.full((nx_p, ny_p), 999.0, dtype=np.float64)
        )
        sm = d_prt >= r_safe_grid
        dist_cache[zk] = (d_prt, sm)
        return d_prt, sm

    def _get_slice_segs(z_val: float) -> np.ndarray:
        if not has_tris or mesh_triangles_mm is None:
            return np.zeros((0, 4), dtype=np.float64)
        zk = round(float(z_val), 4)
        cached_s = slice_cache.get(zk)
        if cached_s is not None:
            return cached_s
        s_arr = _slice_mesh_boundary_segments_2d(
            mesh_triangles_mm,
            float(z_val) + 0.015,
            masked_holes_xy_r_z,
            float(z_val),
        )
        if len(s_arr) > 0:
            p_sol_s = np.zeros((nx_p, ny_p), dtype=bool)
            p_sol_s[pad : pad + nx, pad : pad + ny] = z_tgt_eff > (float(z_val) + 0.035)
            if np.any(p_sol_s):
                d_out_s, _ = _get_dist_and_safe(z_val)
                d_in_s = distance_transform_edt(p_sol_s) * pitch
                mxs_s = 0.5 * (s_arr[:, 0] + s_arr[:, 2])
                mys_s = 0.5 * (s_arr[:, 1] + s_arr[:, 3])
                ix_s = np.clip(np.round((mxs_s - x0_p) / pitch).astype(int), 0, nx_p - 1)
                iy_s = np.clip(np.round((mys_s - y0_p) / pitch).astype(int), 0, ny_p - 1)
                bnd_lim = max(0.45, 1.85 * pitch)
                s_arr = s_arr[(d_out_s[ix_s, iy_s] <= bnd_lim) & (d_in_s[ix_s, iy_s] <= bnd_lim)]
            else:
                s_arr = np.zeros((0, 4), dtype=np.float64)
        slice_cache[zk] = s_arr
        return s_arr

    def _holder_ok_at(px_c: float, py_c: float, z_tip: float) -> bool:
        if holder_radius_mm <= cutter_radius_mm + 0.1:
            return True
        z_hld = z_tip + holder_bottom_mm
        if z_hld > z_max_s:
            return True
        ix0 = max(0, int(math.floor((px_c - holder_radius_mm - x0_g) / pitch)))
        ix1 = min(nx, int(math.ceil((px_c + holder_radius_mm - x0_g) / pitch)) + 1)
        iy0 = max(0, int(math.floor((py_c - holder_radius_mm - y0_g) / pitch)))
        iy1 = min(ny, int(math.ceil((py_c + holder_radius_mm - y0_g) / pitch)) + 1)
        if ix0 < ix1 and iy0 < iy1 and float(np.max(z_sim[ix0:ix1, iy0:iy1])) > z_hld - 0.15:
            return False
        return True

    def _chord_in_safe(pa_xy: Tuple[float, float], pb_xy: Tuple[float, float], sm: np.ndarray) -> bool:
        d_xy = math.hypot(pb_xy[0] - pa_xy[0], pb_xy[1] - pa_xy[1])
        n_chk = max(2, int(math.ceil(d_xy / max(0.35 * pitch, 0.18))))
        for s_k in range(n_chk + 1):
            u_f = s_k / n_chk
            mx = pa_xy[0] + u_f * (pb_xy[0] - pa_xy[0])
            my = pa_xy[1] + u_f * (pb_xy[1] - pa_xy[1])
            ix_m = int(round((mx - x0_p) / pitch))
            iy_m = int(round((my - y0_p) / pitch))
            if not (0 <= ix_m < nx_p and 0 <= iy_m < ny_p and sm[ix_m, iy_m]):
                return False
        return True

    def _safe_retract() -> None:
        if cur[2] >= z_safe_mm - 1e-5:
            return
        p_up = (cur[0], cur[1], z_safe_mm)
        vp = _sweep_removes_or_updates_dexels(
            xs, ys, z_sim, x0_g, y0_g, pitch, cutter_radius_mm, z_min_s, z_max_s, cur, p_up, mutate=False
        )
        if vp <= 1e-7:
            _push(p_up, C.SegmentKind.RAPID, None)
        else:
            _push(p_up, C.SegmentKind.FEED, v_glide)

    def _loop_has_stock(lp: np.ndarray, z_cut: float, dist_ipw: np.ndarray) -> bool:
        if len(lp) < 3:
            return False
        min_x_lim = float(xs[0]) - cutter_radius_mm - 1.2
        max_x_lim = float(xs[-1]) + cutter_radius_mm + 1.2
        min_y_lim = float(ys[0]) - cutter_radius_mm - 1.2
        max_y_lim = float(ys[-1]) + cutter_radius_mm + 1.2
        in_bounds = False
        near_stock = False
        step_chk = max(1, len(lp) // 36)
        for k in range(0, len(lp), step_chk):
            px, py = float(lp[k, 0]), float(lp[k, 1])
            if min_x_lim <= px <= max_x_lim and min_y_lim <= py <= max_y_lim:
                in_bounds = True
            ix = min(max(int(round((px - x0_p) / pitch)), 0), nx_p - 1)
            iy = min(max(int(round((py - y0_p) / pitch)), 0), ny_p - 1)
            if dist_ipw[ix, iy] <= r_fin + 0.65:
                near_stock = True
                break
        if not in_bounds or not near_stock:
            return False
        # Verify loop length is meaningful (> 0.6 mm)
        tot_l = float(np.sum(np.hypot(np.diff(lp[:, 0]), np.diff(lp[:, 1]))))
        return tot_l >= 0.60

    def _loop_in_masked_hole(lp: np.ndarray, z_cut: float) -> bool:
        if not masked_holes_xy_r_z or len(lp) < 3:
            return False
        span_x = float(np.max(lp[:, 0]) - np.min(lp[:, 0]))
        span_y = float(np.max(lp[:, 1]) - np.min(lp[:, 1]))
        span = max(span_x, span_y)
        for cx_h, cy_h, mr_h, z_top_h in masked_holes_xy_r_z:
            if z_cut <= float(z_top_h) + 0.25:
                r_lim = float(mr_h) + cutter_radius_mm + 0.65
                if span <= 2.0 * r_lim and float(np.max(np.hypot(lp[:, 0] - float(cx_h), lp[:, 1] - float(cy_h)))) <= r_lim:
                    return True
        return False

    def _project_points_to_slice_offset(pts: np.ndarray, segs_ab: np.ndarray) -> np.ndarray:
        """Project 2D vertices smoothly onto the exact offset ``r_fin`` from ``segs_ab`` without clipping concave corners."""
        out = np.asarray(pts, dtype=np.float64).copy()
        if len(out) == 0 or len(segs_ab) == 0:
            return out
        band = max(1.75 * pitch, 0.25)
        for _pass in range(2):
            q_all, d_all = _closest_pts_on_segs_2d(out, segs_ab)
            vec = out - q_all
            mov_mask = (d_all > max(0.05 * cutter_radius_mm, 1e-4)) & (np.abs(d_all - r_fin) <= band)
            if not np.any(mov_mask):
                break
            cands = out.copy()
            cands[mov_mask] = q_all[mov_mask] + (r_fin / d_all[mov_mask])[:, None] * vec[mov_mask]
            _, d_chk = _closest_pts_on_segs_2d(cands[mov_mask], segs_ab)
            m_idxs = np.flatnonzero(mov_mask)
            ok_mask = d_chk >= r_fin - 2e-4
            out[m_idxs[ok_mask]] = cands[m_idxs[ok_mask]]
            # For concave corners where moving directly toward wall A would clip adjacent wall B, bisect safely
            bad_idxs = m_idxs[~ok_mask]
            if len(bad_idxs) > 0:
                lo_pts = out[bad_idxs]
                hi_pts = cands[bad_idxs]
                for _bi in range(5):
                    mid_pts = 0.5 * (lo_pts + hi_pts)
                    _, d_mid = _closest_pts_on_segs_2d(mid_pts, segs_ab)
                    keep_hi = d_mid >= r_fin - 2e-4
                    lo_pts = np.where(keep_hi[:, None], mid_pts, lo_pts)
                    hi_pts = np.where(keep_hi[:, None], hi_pts, mid_pts)
                _, d_lo = _closest_pts_on_segs_2d(lo_pts, segs_ab)
                accept = (d_lo >= r_fin - 2e-4) | (d_lo >= d_all[bad_idxs] - 1e-5)
                out[bad_idxs[accept]] = lo_pts[accept]
        for _rep in range(5):
            q_r, d_r = _closest_pts_on_segs_2d(out, segs_ab)
            bad_r = (d_r > 1e-5) & (d_r < r_fin - 1e-4)
            if not np.any(bad_r):
                break
            out[bad_r] = q_r[bad_r] + ((r_fin + 2e-4) / d_r[bad_r])[:, None] * (out[bad_r] - q_r[bad_r])
        return out

    def _project_wall_loop_exact(lp: np.ndarray, z_cut: float, segs_ab: np.ndarray, is_cl: bool) -> np.ndarray:
        if len(segs_ab) == 0 or len(lp) < 2:
            return lp
        ring = lp[:-1] if (is_cl and len(lp) >= 3) else lp
        max_step = min(0.65, max(0.18, 0.45 * cutter_radius_mm))
        dense_pts: List[np.ndarray] = [ring[0]]
        n_edges = len(ring) if is_cl else (len(ring) - 1)
        for ei in range(n_edges):
            p0 = ring[ei]
            p1 = ring[(ei + 1) % len(ring)]
            elen = float(math.hypot(float(p1[0] - p0[0]), float(p1[1] - p0[1])))
            n_sub = max(1, int(math.ceil(elen / max_step)))
            for sk in range(1, n_sub):
                u = sk / n_sub
                dense_pts.append(p0 + u * (p1 - p0))
            if not (is_cl and ei == n_edges - 1):
                dense_pts.append(p1)
        work = _project_points_to_slice_offset(np.vstack(dense_pts), segs_ab)

        # Adaptive curvature midpoint refinement (<= 0.002 mm chord sagitta on curved walls/holes)
        for _ref in range(4):
            if len(work) >= 3200:
                break
            mids: List[np.ndarray] = []
            edge_pair_idxs: List[int] = []
            nw = len(work)
            n_e = nw if is_cl else (nw - 1)
            for ei in range(n_e):
                p0 = work[ei]
                p1 = work[(ei + 1) % nw]
                if float(math.hypot(float(p1[0] - p0[0]), float(p1[1] - p0[1]))) > 0.025:
                    mids.append(0.5 * (p0 + p1))
                    edge_pair_idxs.append(ei)
            if not mids:
                break
            mids_arr = np.vstack(mids)
            mids_proj = _project_points_to_slice_offset(mids_arr, segs_ab)
            devs = np.hypot(mids_proj[:, 0] - mids_arr[:, 0], mids_proj[:, 1] - mids_arr[:, 1])
            insert_map: Dict[int, np.ndarray] = {}
            for k_idx, ei in enumerate(edge_pair_idxs):
                if float(devs[k_idx]) > 0.0012:
                    insert_map[ei] = mids_proj[k_idx]
            if not insert_map:
                break
            rebuilt: List[np.ndarray] = []
            for ei in range(n_e):
                rebuilt.append(work[ei])
                if ei in insert_map and len(rebuilt) < 3400:
                    rebuilt.append(insert_map[ei])
            if not is_cl:
                rebuilt.append(work[-1])
            work = np.vstack(rebuilt)

        cand_lp = np.vstack([work, work[0:1]]) if is_cl else work
        # Final gouge verification against exact mesh slice and unmasked z_target_safe
        r_safe_dex = max(0.05, cutter_radius_mm - 0.03)
        for k_s in range(len(cand_lp) - 1):
            p0 = (float(cand_lp[k_s, 0]), float(cand_lp[k_s, 1]), z_cut)
            p1 = (float(cand_lp[k_s + 1, 0]), float(cand_lp[k_s + 1, 1]), z_cut)
            gv = _sweep_removes_or_updates_dexels(
                xs, ys, z_target_safe, x0_g, y0_g, pitch, r_safe_dex, z_min_s, z_max_s, p0, p1, mutate=False
            )
            if gv > 1e-6:
                return lp
        mids_f = 0.5 * (cand_lp[:-1] + cand_lp[1:])
        if len(mids_f) > 0:
            _, d_mids = _closest_pts_on_segs_2d(mids_f, segs_ab)
            if float(np.min(d_mids)) < cutter_radius_mm - 2e-3:
                return lp
        return cand_lp

    def _compute_arc_lead(
        loop: np.ndarray,
        is_cl: bool,
        d_prt: np.ndarray,
        z_cut: float,
        slice_segs: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]]:
        if not is_cl or len(loop) < 4:
            return None
        s0 = (float(loop[0, 0]), float(loop[0, 1]))
        s1 = (float(loop[1, 0]), float(loop[1, 1]))
        ds = math.hypot(s1[0] - s0[0], s1[1] - s0[1])
        if ds <= 1e-4:
            return None
        tx, ty = (s1[0] - s0[0]) / ds, (s1[1] - s0[1]) / ds
        # Inward normal into safe_mask (left side of CCW/climb iso-contour)
        nx_in, ny_in = -ty, tx
        r_arc = min(0.42 * cutter_radius_mm, 1.25)
        if r_arc < 0.18:
            return None
        cx_a = s0[0] + r_arc * nx_in
        cy_a = s0[1] + r_arc * ny_in

        def _arc_pt_safe(px: float, py: float) -> bool:
            ix = min(max(int(round((px - x0_p) / pitch)), 0), nx_p - 1)
            iy = min(max(int(round((py - y0_p) / pitch)), 0), ny_p - 1)
            if d_prt[ix, iy] < r_fin - 0.12 * pitch or not _holder_ok_at(px, py, z_cut):
                return False
            if slice_segs is not None and len(slice_segs) > 0:
                _, d_ex = _closest_pts_on_segs_2d(np.array([[px, py]], dtype=np.float64), slice_segs)
                if float(d_ex[0]) < cutter_radius_mm + 1e-4:
                    return False
            return True

        # Build 4-chord quarter-arc lead-in ending tangent to S0, and symmetric lead-out
        n_q = 4
        lead_in: List[Tuple[float, float]] = []
        for q_i in range(n_q + 1):
            th = (math.pi * 0.5) * (1.0 - q_i / n_q)
            px = cx_a - r_arc * math.sin(th) * tx - r_arc * math.cos(th) * nx_in
            py = cy_a - r_arc * math.sin(th) * ty - r_arc * math.cos(th) * ny_in
            if not _arc_pt_safe(px, py):
                return None
            lead_in.append((px, py))

        lead_out: List[Tuple[float, float]] = []
        for q_i in range(1, n_q + 1):
            th = (math.pi * 0.5) * (q_i / n_q)
            px = cx_a + r_arc * math.sin(th) * tx - r_arc * math.cos(th) * nx_in
            py = cy_a + r_arc * math.sin(th) * ty - r_arc * math.cos(th) * ny_in
            if not _arc_pt_safe(px, py):
                lead_out = []
                break
            lead_out.append((px, py))
        return lead_in, lead_out

    def _move_to_entry_and_cut(
        entry_xy: Tuple[float, float],
        pre_pts: List[Tuple[float, float]],
        loop: np.ndarray,
        post_pts: List[Tuple[float, float]],
        z_cut: float,
        sm: np.ndarray,
    ) -> None:
        sx, sy = entry_xy
        moved_stay_down = False
        if cur[2] < z_safe_mm - 0.2:
            # Direct safe link at current/cut Z or low glide in cleared IPW
            d_xy = math.hypot(sx - cur[0], sy - cur[1])
            if (
                abs(cur[2] - z_cut) <= 1e-4
                and d_xy <= 3.0 * cutter_radius_mm + 2.0
                and _chord_in_safe((cur[0], cur[1]), (sx, sy), sm)
                and _holder_ok_at(sx, sy, z_cut)
            ):
                if (
                    _sweep_removes_or_updates_dexels(
                        xs, ys, z_sim, x0_g, y0_g, pitch, max(0.08, cutter_radius_mm - 0.02),
                        z_min_s, z_max_s, (cur[0], cur[1], z_cut), (sx, sy, z_cut), mutate=False,
                    )
                    <= 1e-6
                ):
                    _push((sx, sy, z_cut), C.SegmentKind.FEED, v_glide)
                    moved_stay_down = True
            if not moved_stay_down and cur[2] >= z_cut - 1e-4:
                z_gl = min(z_safe_mm - 0.35, max(cur[2], z_cut) + 0.30)
                if _chord_in_safe((cur[0], cur[1]), (sx, sy), sm) and _holder_ok_at(sx, sy, z_gl):
                    v_air_chk = _sweep_removes_or_updates_dexels(
                        xs, ys, z_sim, x0_g, y0_g, pitch, max(0.08, cutter_radius_mm - 0.02),
                        z_min_s, z_max_s, (cur[0], cur[1], z_gl), (sx, sy, z_gl), mutate=False,
                    )
                    if v_air_chk <= 1e-6:
                        if abs(cur[2] - z_gl) > 1e-5:
                            _push((cur[0], cur[1], z_gl), C.SegmentKind.FEED, v_glide)
                        _push((sx, sy, z_gl), C.SegmentKind.FEED, v_glide)
                        _push((sx, sy, z_cut), C.SegmentKind.FEED, 0.72 * v_fin)
                        moved_stay_down = True

        if not moved_stay_down:
            _safe_retract()
            _push((sx, sy, z_safe_mm), C.SegmentKind.RAPID, None)
            z_appr = min(z_safe_mm, z_cut + 0.65)
            v_appr = _sweep_removes_or_updates_dexels(
                xs, ys, z_sim, x0_g, y0_g, pitch, cutter_radius_mm, z_min_s, z_max_s,
                (sx, sy, z_safe_mm), (sx, sy, z_appr), mutate=False,
            )
            _push((sx, sy, z_appr), C.SegmentKind.RAPID if v_appr <= 1e-7 else C.SegmentKind.FEED, None if v_appr <= 1e-7 else 0.65 * v_fin)
            _push((sx, sy, z_cut), C.SegmentKind.FEED, 0.70 * v_fin)

        for px, py in pre_pts[1:]:
            _push((px, py, z_cut), C.SegmentKind.FEED, v_fin)
        for k in range(1, len(loop)):
            _push((float(loop[k, 0]), float(loop[k, 1]), z_cut), C.SegmentKind.FEED, v_fin)
        for px, py in post_pts:
            _push((px, py, z_cut), C.SegmentKind.FEED, v_fin)

    def _move_to_entry_and_cut_2d(
        entry_xy: Tuple[float, float],
        lead_in_arc: Optional[Arc2D],
        loop_2d: ContourLoop2D,
        lead_out_arc: Optional[Arc2D],
        z_cut: float,
        sm: np.ndarray,
    ) -> None:
        sx, sy = entry_xy
        moved_stay_down = False
        if cur[2] < z_safe_mm - 0.2:
            d_xy = math.hypot(sx - cur[0], sy - cur[1])
            if (
                abs(cur[2] - z_cut) <= 1e-4
                and d_xy <= 3.0 * cutter_radius_mm + 2.0
                and _chord_in_safe((cur[0], cur[1]), (sx, sy), sm)
                and _holder_ok_at(sx, sy, z_cut)
            ):
                if (
                    _sweep_removes_or_updates_dexels(
                        xs, ys, z_sim, x0_g, y0_g, pitch, max(0.08, cutter_radius_mm - 0.02),
                        z_min_s, z_max_s, (cur[0], cur[1], z_cut), (sx, sy, z_cut), mutate=False,
                    )
                    <= 1e-6
                ):
                    _push((sx, sy, z_cut), C.SegmentKind.FEED, v_glide)
                    moved_stay_down = True
            if not moved_stay_down and cur[2] >= z_cut - 1e-4:
                z_gl = min(z_safe_mm - 0.35, max(cur[2], z_cut) + 0.30)
                if _chord_in_safe((cur[0], cur[1]), (sx, sy), sm) and _holder_ok_at(sx, sy, z_gl):
                    v_air_chk = _sweep_removes_or_updates_dexels(
                        xs, ys, z_sim, x0_g, y0_g, pitch, max(0.08, cutter_radius_mm - 0.02),
                        z_min_s, z_max_s, (cur[0], cur[1], z_gl), (sx, sy, z_gl), mutate=False,
                    )
                    if v_air_chk <= 1e-6:
                        if abs(cur[2] - z_gl) > 1e-5:
                            _push((cur[0], cur[1], z_gl), C.SegmentKind.FEED, v_glide)
                        _push((sx, sy, z_gl), C.SegmentKind.FEED, v_glide)
                        _push((sx, sy, z_cut), C.SegmentKind.FEED, 0.72 * v_fin)
                        moved_stay_down = True

        if not moved_stay_down:
            _safe_retract()
            _push((sx, sy, z_safe_mm), C.SegmentKind.RAPID, None)
            z_appr = min(z_safe_mm, z_cut + 0.65)
            v_appr = _sweep_removes_or_updates_dexels(
                xs, ys, z_sim, x0_g, y0_g, pitch, cutter_radius_mm, z_min_s, z_max_s,
                (sx, sy, z_safe_mm), (sx, sy, z_appr), mutate=False,
            )
            _push((sx, sy, z_appr), C.SegmentKind.RAPID if v_appr <= 1e-7 else C.SegmentKind.FEED, None if v_appr <= 1e-7 else 0.65 * v_fin)
            _push((sx, sy, z_cut), C.SegmentKind.FEED, 0.70 * v_fin)

        if lead_in_arc is not None:
            _push_arc((lead_in_arc.end[0], lead_in_arc.end[1], z_cut), lead_in_arc.center, lead_in_arc.cw, v_fin)
        for seg2d in loop_2d.segments:
            if isinstance(seg2d, Arc2D):
                _push_arc((seg2d.end[0], seg2d.end[1], z_cut), seg2d.center, seg2d.cw, v_fin)
            else:
                _push((seg2d.end[0], seg2d.end[1], z_cut), C.SegmentKind.FEED, v_fin)
        if lead_out_arc is not None:
            _push_arc((lead_out_arc.end[0], lead_out_arc.end[1], z_cut), lead_out_arc.center, lead_out_arc.cw, v_fin)

    def _orient_climb_polyline(pts_xy: np.ndarray, is_cl: bool, d_w: np.ndarray, z_w: float) -> np.ndarray:
        """Orient polyline so air is on LEFT and part solid is on RIGHT (climb milling)."""
        if len(pts_xy) < 3:
            return pts_xy
        # Sample left vs right normal of up to 12 edges against distance field d_w
        vecs = np.diff(pts_xy, axis=0)
        lens = np.hypot(vecs[:, 0], vecs[:, 1])
        order = np.argsort(lens)[::-1][: min(12, len(lens))]
        left_d = 0.0
        right_d = 0.0
        probe = max(0.35, 0.9 * pitch)
        for ei in order:
            ln = float(lens[ei])
            if ln <= 1e-5:
                continue
            tx, ty = float(vecs[ei, 0]) / ln, float(vecs[ei, 1]) / ln
            mx = 0.5 * float(pts_xy[ei, 0] + pts_xy[ei + 1, 0])
            my = 0.5 * float(pts_xy[ei, 1] + pts_xy[ei + 1, 1])
            lx, ly = mx - probe * ty, my + probe * tx
            rx, ry = mx + probe * ty, my - probe * tx
            ix_l = min(max(int(round((lx - x0_p) / pitch)), 0), nx_p - 1)
            iy_l = min(max(int(round((ly - y0_p) / pitch)), 0), ny_p - 1)
            ix_r = min(max(int(round((rx - x0_p) / pitch)), 0), nx_p - 1)
            iy_r = min(max(int(round((ry - y0_p) / pitch)), 0), ny_p - 1)
            left_d += float(d_w[ix_l, iy_l])
            right_d += float(d_w[ix_r, iy_r])
        if right_d > left_d + 1e-4:
            return pts_xy[::-1].copy()
        if abs(right_d - left_d) <= 1e-4 and is_cl:
            ring = pts_xy[:-1] if math.hypot(float(pts_xy[0, 0] - pts_xy[-1, 0]), float(pts_xy[0, 1] - pts_xy[-1, 1])) <= 0.05 else pts_xy
            area = 0.5 * float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]))
            if area > 0.0:
                return pts_xy[::-1].copy()
        return pts_xy

    def _overhang_safe(pts_2d: np.ndarray, z_cut: float) -> bool:
        """Check contour does not gouge overhanging part ledges above ``z_cut + 0.35``."""
        if len(pts_2d) < 2:
            return True
        r_ovh = max(0.05, cutter_radius_mm - 0.65 * pitch)
        for k_s in range(len(pts_2d) - 1):
            gv = _sweep_removes_or_updates_dexels(
                xs,
                ys,
                z_tgt_eff,
                x0_g,
                y0_g,
                pitch,
                r_ovh,
                z_min_s,
                z_max_s,
                (float(pts_2d[k_s, 0]), float(pts_2d[k_s, 1]), z_cut + 0.35),
                (float(pts_2d[k_s + 1, 0]), float(pts_2d[k_s + 1, 1]), z_cut + 0.35),
                mutate=False,
            )
            if gv > 1e-4:
                return False
        return True

    # 2. Finish each detected floor & its surrounding vertical/pocket walls top-down
    z_prev_f = z_hi
    for z_floor in true_floors:
        d_prt, sm = _get_dist_and_safe(z_floor)
        ipw_pad = np.full((nx_p, ny_p), -1e6, dtype=np.float64)
        ipw_pad[pad : pad + nx, pad : pad + ny] = z_sim
        ipw_rem = ipw_pad > (z_floor + 0.015)

        # 2a. Horizontal floor finishing skim passes ONLY over genuine horizontal part floors at z_floor
        #     (never skim open exterior carrier-hat air where z_tgt_eff is below z_floor - 0.12)
        part_floor_pad = np.zeros((nx_p, ny_p), dtype=bool)
        part_floor_pad[pad : pad + nx, pad : pad + ny] = np.abs(z_tgt_eff - z_floor) <= 0.10
        if np.any(part_floor_pad):
            near_part_floor = (distance_transform_edt(~part_floor_pad) * pitch) <= (cutter_radius_mm + 0.45)
        else:
            near_part_floor = np.zeros((nx_p, ny_p), dtype=bool)

        if np.any(ipw_rem & sm & near_part_floor):
            dist_ipw = distance_transform_edt(~(ipw_rem & sm & near_part_floor)) * pitch
            floor_act = sm & near_part_floor & (dist_ipw <= 0.75 * cutter_radius_mm)
            if int(np.count_nonzero(floor_act)) >= 4:
                d_in_f = distance_transform_edt(floor_act) * pitch
                d_max_f = float(np.max(d_in_f))
                if d_max_f > 0.25 * pitch:
                    iso_f: List[float] = [max(0.45 * pitch, min(0.35 * step_floor, 0.55 * d_max_f))]
                    lv_f = iso_f[0] + step_floor
                    while lv_f < d_max_f - 0.20 * pitch and len(iso_f) < 28:
                        iso_f.append(lv_f)
                        lv_f += step_floor
                    floor_loops: List[Tuple[np.ndarray, bool]] = []
                    for iv_f in reversed(iso_f):
                        for lp_f in trace_iso_contours_2d(xs_pad, ys_pad, d_in_f, iv_f, simplify_tol_mm=simp_floor):
                            is_clf = len(lp_f) >= 4 and math.hypot(float(lp_f[0, 0] - lp_f[-1, 0]), float(lp_f[0, 1] - lp_f[-1, 1])) <= closed_tol
                            if is_clf:
                                lp_f = np.vstack([lp_f[:-1], lp_f[0:1]])
                            if _loop_has_stock(lp_f, z_floor, dist_ipw):
                                floor_loops.append((lp_f, is_clf))
                    for lp_f, is_clf in floor_loops:
                        lp_r = _rotate_closed_loop_nearest(lp_f, (cur[0], cur[1])) if is_clf else lp_f
                        sx_f, sy_f = float(lp_r[0, 0]), float(lp_r[0, 1])
                        if _holder_ok_at(sx_f, sy_f, z_floor):
                            _move_to_entry_and_cut((sx_f, sy_f), [], lp_r, [], z_floor, sm)

        # 2b. Climb-milled wall finishing passes: exact CAD Line+Arc analytical offsets when mesh is available
        dz_wall = z_prev_f - z_floor
        _, _, is_vertical_wall = estimate_ipw_wall_stock_mm(
            xs, ys, z_tgt_eff, z_sim, cutter_radius_mm, z_prev_f, z_floor
        )
        fin_doc = max(float(doc_mm), 1.5)
        if not is_vertical_wall:
            fin_doc = min(fin_doc, max(1.5, 0.30 * 2.0 * cutter_radius_mm))
        n_w = (
            1
            if dz_wall <= fin_doc + 0.05
            else max(1, min(4, int(math.ceil(max(0.0, dz_wall - 0.05) / fin_doc))))
        )
        wall_zs = [
            z_floor if w_i == n_w - 1 else round(z_prev_f - ((w_i + 1) / n_w) * dz_wall, 4)
            for w_i in range(n_w)
        ]

        for z_w in wall_zs:
            d_w, sm_w = _get_dist_and_safe(z_w)
            ipw_w = np.full((nx_p, ny_p), -1e6, dtype=np.float64)
            ipw_w[pad : pad + nx, pad : pad + ny] = z_sim
            rem_w = ipw_w > (z_w + 0.015)
            if not np.any(rem_w):
                continue
            dist_ipw_w = distance_transform_edt(~rem_w) * pitch
            slice_segs_w = _get_slice_segs(z_w)

            cand_2d_loops: List[Tuple[ContourLoop2D, np.ndarray]] = []
            path_a_pts_list: List[np.ndarray] = []
            gx_chk = np.zeros_like(z_tgt_eff)
            gy_chk = np.zeros_like(z_tgt_eff)
            gx_chk[1:-1, :] = np.abs(z_tgt_eff[2:, :] - z_tgt_eff[:-2, :])
            gy_chk[:, 1:-1] = np.abs(z_tgt_eff[:, 2:] - z_tgt_eff[:, :-2])
            slope_lim_chk = max(0.20, 0.85 * pitch)
            z_tgt_flat_chk = np.where((gx_chk < slope_lim_chk) & (gy_chk < slope_lim_chk), z_tgt_eff, z_min_s)

            def _loop_dexel_safe(lp_chk: ContourLoop2D, z_chk: float, *, flat_only: bool = False) -> bool:
                """Verify every segment in ``lp_chk`` stays within gouge tolerance against ``z_tgt_eff``."""
                z_chk_eff = float(z_chk) + max(0.05, 0.16 * pitch) - 1e-4
                z_grid_chk = z_tgt_flat_chk if flat_only else z_tgt_eff
                for idx_chk, sg_c in enumerate(lp_chk.segments):
                    p0_c = (float(sg_c.start[0]), float(sg_c.start[1]), z_chk_eff)
                    p1_c = (float(sg_c.end[0]), float(sg_c.end[1]), z_chk_eff)
                    if isinstance(sg_c, Arc2D):
                        if math.hypot(p1_c[0] - p0_c[0], p1_c[1] - p0_c[1]) <= 1e-6 and not sg_c.full_circle:
                            continue
                        seg_t = C.Segment(
                            id=f"chk_a_{idx_chk}",
                            kind=C.SegmentKind.ARC,
                            start_mm=p0_c,
                            end_mm=p1_c,
                            duration_s=1.0,
                            feed_mm_s=10.0,
                            arc=C.ArcData(
                                centre_mm=(float(sg_c.center[0]), float(sg_c.center[1]), z_chk_eff),
                                plane=C.ArcPlane.XY,
                                direction=C.ArcDirection.CW if sg_c.cw else C.ArcDirection.CCW,
                            ),
                        )
                    else:
                        if math.dist(p0_c, p1_c) <= 1e-6:
                            continue
                        seg_t = C.Segment(
                            id=f"chk_l_{idx_chk}",
                            kind=C.SegmentKind.FEED,
                            start_mm=p0_c,
                            end_mm=p1_c,
                            duration_s=1.0,
                            feed_mm_s=10.0,
                        )
                    gv = _sweep_segment_dexels(
                        xs, ys, z_grid_chk, x0_g, y0_g, pitch, cutter_radius_mm, z_min_s, z_max_s, seg_t, mutate=False
                    )
                    if gv > 1e-4:
                        return False
                return True

            def _polyline_to_line_loop(pts_xy: np.ndarray, is_cl: bool) -> Optional[ContourLoop2D]:
                segs_l: List[Line2D] = []
                for idx_l in range(len(pts_xy) - 1):
                    p0_l = (float(pts_xy[idx_l, 0]), float(pts_xy[idx_l, 1]))
                    p1_l = (float(pts_xy[idx_l + 1, 0]), float(pts_xy[idx_l + 1, 1]))
                    if math.hypot(p1_l[0] - p0_l[0], p1_l[1] - p0_l[1]) > 1e-5:
                        segs_l.append(Line2D(start=p0_l, end=p1_l))
                if not segs_l:
                    return None
                return ContourLoop2D(segments=tuple(segs_l), closed=is_cl)

            def _covered_by_path_a(pts_xy: np.ndarray) -> bool:
                if not path_a_pts_list or len(pts_xy) < 2:
                    return False
                n_sample = min(24, len(pts_xy))
                idxs_s = np.linspace(0, len(pts_xy) - 1, n_sample, dtype=int)
                q_pts = pts_xy[idxs_s]
                all_a = np.vstack(path_a_pts_list)
                d2 = (q_pts[:, 0:1] - all_a[None, :, 0]) ** 2 + (q_pts[:, 1:2] - all_a[None, :, 1]) ** 2
                d_min = np.sqrt(np.min(d2, axis=1))
                return bool(
                    float(np.median(d_min)) <= max(0.75, 1.5 * pitch)
                    and float(np.percentile(d_min, 80)) <= max(1.25, 2.5 * pitch)
                )

            # Path A: Exact CAD Z-slice -> Line+Arc fitting -> analytical left offset
            if has_tris and mesh_triangles_mm is not None and len(slice_segs_w) > 0:
                raw_slice_polys = slice_mesh_to_polylines_2d(
                    mesh_triangles_mm,
                    float(z_w) + 0.015,
                    masked_holes_xy_r_z=masked_holes_xy_r_z,
                    z_cut_mm=float(z_w),
                    merge_tol_mm=0.03,
                )
                for sp_pts, sp_closed in raw_slice_polys:
                    if len(sp_pts) < 3 or _loop_in_masked_hole(sp_pts, z_w):
                        continue
                    sp_climb = _orient_climb_polyline(sp_pts, sp_closed, d_w, z_w)
                    fitted = fit_line_arc_loop_2d(
                        sp_climb,
                        sp_closed,
                        brep_cylinders=brep_cylinders,
                        z_plane_mm=float(z_w),
                        arc_fit_tol_mm=0.022,
                        line_tol_mm=0.0015,
                    )
                    if not fitted.segments:
                        continue
                    off_loop = offset_contour_loop_2d(
                        fitted,
                        r_fin + 0.0008,
                        slice_segs_ab=slice_segs_w,
                        min_wall_clearance_mm=max(0.05, cutter_radius_mm - max(0.06, 0.22 * pitch)),
                    )
                    if off_loop is None or not off_loop.segments:
                        continue
                    samp_pts = sample_contour_loop_points(off_loop, max_step_mm=0.25)
                    if len(samp_pts) < 3 or _loop_in_masked_hole(samp_pts, z_w):
                        continue
                    if not _loop_has_stock(samp_pts, z_w, dist_ipw_w):
                        continue
                    if not _overhang_safe(samp_pts, z_w) or not _loop_dexel_safe(off_loop, z_w, flat_only=True):
                        continue
                    cand_2d_loops.append((off_loop, samp_pts))
                    path_a_pts_list.append(samp_pts)

            # Path B: EDT iso-contour fallback for meshless fixtures, overhanging ledges, or uncovered loops
            r_seed_w = cutter_radius_mm + (max(0.02, 0.35 * pitch) if len(slice_segs_w) > 0 else max(0.025, 0.12 * pitch))
            raw_walls = trace_iso_contours_2d(xs_pad, ys_pad, d_w, r_seed_w, simplify_tol_mm=simp_wall)
            for lp_w in raw_walls:
                is_clw = len(lp_w) >= 4 and math.hypot(float(lp_w[0, 0] - lp_w[-1, 0]), float(lp_w[0, 1] - lp_w[-1, 1])) <= closed_tol
                if is_clw:
                    lp_w = np.vstack([lp_w[:-1], lp_w[0:1]])
                if _loop_in_masked_hole(lp_w, z_w) or _covered_by_path_a(lp_w):
                    continue
                if _loop_has_stock(lp_w, z_w, dist_ipw_w):
                    lp_exact = _project_wall_loop_exact(lp_w, z_w, slice_segs_w, is_clw)
                    lp_climb = _orient_climb_polyline(lp_exact, is_clw, d_w, z_w)
                    # Try safe Line+Arc fitting on uncovered EDT loop; fall back to exact polyline if any dexel gouges
                    chosen_fb: Optional[ContourLoop2D] = None
                    fitted_fb = fit_line_arc_loop_2d(
                        lp_climb,
                        is_clw,
                        brep_cylinders=(),
                        z_plane_mm=float(z_w),
                        arc_fit_tol_mm=min(0.015, 0.05 * pitch),
                        line_tol_mm=min(0.002, 0.01 * pitch),
                    )
                    if fitted_fb.segments and _loop_dexel_safe(fitted_fb, z_w):
                        chosen_fb = fitted_fb
                    else:
                        chosen_fb = _polyline_to_line_loop(lp_climb, is_clw)
                    if chosen_fb is not None and chosen_fb.segments:
                        samp_fb = sample_contour_loop_points(chosen_fb, max_step_mm=0.25)
                        cand_2d_loops.append((chosen_fb, samp_fb))

            def _lead_pt_safe(px: float, py: float) -> bool:
                ix = min(max(int(round((px - x0_p) / pitch)), 0), nx_p - 1)
                iy = min(max(int(round((py - y0_p) / pitch)), 0), ny_p - 1)
                if d_w[ix, iy] < r_fin - 0.12 * pitch or not _holder_ok_at(px, py, z_w):
                    return False
                if len(slice_segs_w) > 0:
                    _, d_ex = _closest_pts_on_segs_2d(np.array([[px, py]], dtype=np.float64), slice_segs_w)
                    if float(d_ex[0]) < cutter_radius_mm + 1e-3:
                        return False
                return True

            rem_w_loops = list(cand_2d_loops)
            while rem_w_loops:
                cur_xy_now = (cur[0], cur[1])

                def _w_dist_2d(item: Tuple[ContourLoop2D, np.ndarray]) -> float:
                    lp2, arr_w = item
                    if lp2.closed:
                        d2 = (arr_w[:, 0] - cur_xy_now[0]) ** 2 + (arr_w[:, 1] - cur_xy_now[1]) ** 2
                        return float(math.sqrt(float(np.min(d2))))
                    return math.hypot(float(arr_w[0, 0]) - cur_xy_now[0], float(arr_w[0, 1]) - cur_xy_now[1])

                best_idx = min(range(len(rem_w_loops)), key=lambda i: _w_dist_2d(rem_w_loops[i]))
                lp2_raw, _ = rem_w_loops.pop(best_idx)
                lp2_rot = rotate_contour_loop_nearest(lp2_raw, cur_xy_now) if lp2_raw.closed else lp2_raw
                leads = compute_arc_leads_2d(lp2_rot, cutter_radius_mm, _lead_pt_safe)
                if leads is not None:
                    lead_in_a, lead_out_a = leads
                    entry_pt = lead_in_a.start
                else:
                    lead_in_a, lead_out_a = None, None
                    entry_pt = lp2_rot.segments[0].start
                if _holder_ok_at(entry_pt[0], entry_pt[1], z_w):
                    _move_to_entry_and_cut_2d(entry_pt, lead_in_a, lp2_rot, lead_out_a, z_w, sm_w)

        z_prev_f = z_floor

    _safe_retract()
    _push((0.0, 0.0, z_safe_mm), C.SegmentKind.RAPID, None)
    return _make_motion_plan_from_segs(segs, z_safe_mm, rapid_mm_s, provenance="diffcam:contour_finish")


def build_3d_ball_scallop_motion_plan(
    xs: np.ndarray,
    ys: np.ndarray,
    z_target_safe: np.ndarray,
    regions: Sequence[BRepFreeformRegion],
    cutter_radius_mm: float,
    corner_radius_mm: float,
    *,
    stepover_mm: float,
    base_feed_mm_s: float,
    stock_leave_z_mm: float = 0.0,
    rapid_mm_s: float = 100.0,
    z_safe_mm: float = 6.0,
    z_ipw: Optional[np.ndarray] = None,
    z_min_clamp_mm: Optional[float] = None,
) -> C.MotionPlan:
    """Exact gouge-free 3D ball/bull-nose cutter-location (``z_CL``) scallop surfacing."""
    pitch = float(xs[1] - xs[0]) if len(xs) > 1 else 0.5
    nx, ny = z_target_safe.shape
    r_cut = float(cutter_radius_mm)
    r_tip = min(r_cut, max(0.0, float(corner_radius_mm)))

    # Precompute circular cutter-offset stencil delta_z(dx, dy) so tip never gouges 3D surface
    rad_cells = max(1, int(math.ceil(r_cut / pitch)))
    stencil: List[Tuple[int, int, float]] = []
    r_flat = max(0.0, r_cut - r_tip)
    for di in range(-rad_cells, rad_cells + 1):
        for dj in range(-rad_cells, rad_cells + 1):
            rr = math.hypot(di * pitch, dj * pitch)
            if rr <= r_cut + 1e-6:
                if rr <= r_flat or r_tip <= 1e-5:
                    dz_off = 0.0
                else:
                    u = min(r_tip, rr - r_flat)
                    dz_off = r_tip - math.sqrt(max(0.0, r_tip * r_tip - u * u))
                stencil.append((di, dj, -dz_off))

    segs: List[C.Segment] = []
    cur = (0.0, 0.0, z_safe_mm)
    sid = 0

    def _push(pt: Tuple[float, float, float], kind: C.SegmentKind, feed: Optional[float]) -> None:
        nonlocal cur, sid
        dist = math.dist(cur, pt)
        if dist <= 1e-6:
            return
        spd = rapid_mm_s if kind == C.SegmentKind.RAPID or feed is None else feed
        segs.append(
            C.Segment(
                id=f"sc{sid:05d}",
                kind=kind,
                start_mm=cur,
                end_mm=pt,
                feed_mm_s=None if kind == C.SegmentKind.RAPID else round(float(spd), 4),
                duration_s=dist / max(spd, 1e-6),
            )
        )
        cur = pt
        sid += 1

    ae = max(0.45, float(stepover_mm))
    for reg in regions:
        rx0, ry0 = reg.min_xy_mm
        rx1, ry1 = reg.max_xy_mm
        ix0 = max(0, int(math.floor((rx0 - xs[0]) / pitch)))
        ix1 = min(nx - 1, int(math.ceil((rx1 - xs[0]) / pitch)))
        iy0 = max(0, int(math.floor((ry0 - ys[0]) / pitch)))
        iy1 = min(ny - 1, int(math.ceil((ry1 - ys[0]) / pitch)))
        if ix1 <= ix0 + 1 or iy1 <= iy0 + 1:
            continue

        # Clamp z_target_safe floor to this sculptured region's Z range (and vise jaw limit) so
        # the ball cutter never plunges off curved exterior silhouettes or down through-bores!
        reg_floor = float(reg.z_min_mm) - 0.08
        if z_min_clamp_mm is not None:
            reg_floor = max(reg_floor, float(z_min_clamp_mm))
        z_surf_reg = np.maximum(z_target_safe, reg_floor)

        z_cl = z_surf_reg + stock_leave_z_mm
        for di, dj, neg_rise in stencil:
            ix_src0 = max(0, di)
            ix_src1 = min(nx, nx + di)
            iy_src0 = max(0, dj)
            iy_src1 = min(ny, ny + dj)
            ix_dst0 = ix_src0 - di
            ix_dst1 = ix_src1 - di
            iy_dst0 = iy_src0 - dj
            iy_dst1 = iy_src1 - dj
            if ix_src0 < ix_src1 and iy_src0 < iy_src1:
                z_cl[ix_dst0:ix_dst1, iy_dst0:iy_dst1] = np.maximum(
                    z_cl[ix_dst0:ix_dst1, iy_dst0:iy_dst1],
                    z_surf_reg[ix_src0:ix_src1, iy_src0:iy_src1] + neg_rise + stock_leave_z_mm,
                )

        n_lines = max(2, min(64, int(math.ceil((ys[iy1] - ys[iy0]) / ae)) + 1))
        iy_indices = np.unique(np.round(np.linspace(iy0, iy1, n_lines)).astype(int))
        ix_seq_full = np.arange(ix0, ix1 + 1, 1)

        first_line = True
        prev_iy = int(iy_indices[0])
        prev_ix_end = int(ix_seq_full[0])
        row_dir = 0
        for iy_c_np in iy_indices:
            iy_c = int(iy_c_np)
            # Trim exterior silhouette air margins outside the sculptured face
            on_face = z_target_safe[ix_seq_full, iy_c] >= (float(reg.z_min_mm) - 0.45)
            valid_pos = np.where(on_face)[0]
            if len(valid_pos) < 2:
                continue
            p0 = max(0, int(valid_pos[0]) - 1)
            p1 = min(len(ix_seq_full) - 1, int(valid_pos[-1]) + 1)
            ix_sub = ix_seq_full[p0 : p1 + 1]
            ix_seq = ix_sub if (row_dir % 2 == 0) else ix_sub[::-1]
            row_dir += 1

            y_val = float(ys[iy_c])
            ix_s0 = int(ix_seq[0])
            x_start = float(xs[ix_s0])
            z_start = float(z_cl[ix_s0, iy_c])
            if first_line or math.hypot(x_start - cur[0], y_val - cur[1]) > max(12.0, 5.0 * ae):
                if not first_line and cur[2] < z_safe_mm - 1e-5:
                    _push((cur[0], cur[1], z_safe_mm), C.SegmentKind.RAPID, None)
                _push((x_start, y_val, z_safe_mm), C.SegmentKind.RAPID, None)
                z_ipw_loc = z_start
                if z_ipw is not None:
                    rx_c = max(1, int(math.ceil((r_cut + pitch) / pitch)))
                    z_ipw_loc = float(
                        np.max(
                            z_ipw[
                                max(0, ix_s0 - rx_c) : min(nx, ix_s0 + rx_c + 1),
                                max(0, iy_c - rx_c) : min(ny, iy_c + rx_c + 1),
                            ]
                        )
                    )
                z_rap_to = min(z_safe_mm, max(z_start + 1.5, z_ipw_loc + 0.65))
                _push((x_start, y_val, z_rap_to), C.SegmentKind.RAPID, None)
                _push((x_start, y_val, z_start), C.SegmentKind.FEED, 0.70 * base_feed_mm_s)
                first_line = False
            else:
                ix_lo = max(0, min(prev_ix_end, ix_s0) - 1)
                ix_hi = min(nx, max(prev_ix_end, ix_s0) + 2)
                iy_lo = max(0, min(prev_iy, iy_c) - 1)
                iy_hi = min(ny, max(prev_iy, iy_c) + 2)
                z_link = max(cur[2], z_start, float(np.max(z_cl[ix_lo:ix_hi, iy_lo:iy_hi]))) + 0.45
                _push((cur[0], cur[1], z_link), C.SegmentKind.FEED, 0.90 * base_feed_mm_s)
                _push((x_start, y_val, z_link), C.SegmentKind.FEED, 0.90 * base_feed_mm_s)
                _push((x_start, y_val, z_start), C.SegmentKind.FEED, 0.70 * base_feed_mm_s)

            for ix_c in ix_seq[1:]:
                _push((float(xs[int(ix_c)]), y_val, float(z_cl[int(ix_c), iy_c])), C.SegmentKind.FEED, base_feed_mm_s)
            prev_iy = iy_c
            prev_ix_end = int(ix_seq[-1])

        if cur[2] < z_safe_mm - 1e-5:
            _push((cur[0], cur[1], z_safe_mm), C.SegmentKind.RAPID, None)

    _push((0.0, 0.0, z_safe_mm), C.SegmentKind.RAPID, None)
    return _make_motion_plan_from_segs(segs, z_safe_mm, rapid_mm_s, provenance="diffcam:3d_ball_scallop")


def build_helical_bore_motion_plan(
    bores: Sequence[Tuple[Tuple[float, float], float, float, float]],  # ((cx, cy), bore_diam, z_top, z_bot)
    cutter_radius_mm: float,
    *,
    doc_mm: float,
    woc_mm: float,
    base_feed_mm_s: float,
    rapid_mm_s: float = 100.0,
    z_safe_mm: float = 6.0,
) -> C.MotionPlan:
    """Helical ramp + radial spiral-out + circular finish pass for bores & counterbores."""
    segs: List[C.Segment] = []
    cur = (0.0, 0.0, z_safe_mm)
    sid = 0
    diam = 2.0 * cutter_radius_mm

    def _push(pt: Tuple[float, float, float], kind: C.SegmentKind, feed: Optional[float]) -> None:
        nonlocal cur, sid
        dist = math.dist(cur, pt)
        if dist <= 1e-6:
            return
        spd = rapid_mm_s if kind == C.SegmentKind.RAPID or feed is None else feed
        segs.append(
            C.Segment(
                id=f"hb{sid:05d}",
                kind=kind,
                start_mm=cur,
                end_mm=pt,
                feed_mm_s=None if kind == C.SegmentKind.RAPID else round(float(spd), 4),
                duration_s=dist / max(spd, 1e-6),
            )
        )
        cur = pt
        sid += 1

    for (cx, cy), bore_d, z_top, z_bot in bores:
        r_max_orbit = 0.5 * bore_d - cutter_radius_mm
        if r_max_orbit <= 0.04 or z_top <= z_bot + 0.05:
            continue
        r_helix = min(r_max_orbit, max(0.15, 0.36 * diam))
        pitch_rev = max(0.4, min(1.6, 0.28 * diam, doc_mm))
        z_entry = z_top + 0.5

        _push((cx + r_helix, cy, z_safe_mm), C.SegmentKind.RAPID, None)
        _push((cx + r_helix, cy, min(z_safe_mm, z_entry + 1.0)), C.SegmentKind.RAPID, None)

        # Stay-down helical bore + continuous Archimedean radial spiral per axial layer (zero mid-bore retracts)
        layer_step = min(max(doc_mm, 1.5), 1.25 * diam)
        n_z_layers = max(1, int(math.ceil((z_top - z_bot) / layer_step)))
        z_prev_layer = z_entry
        cur_ang = 0.0

        for lz_i in range(n_z_layers):
            z_layer = z_bot if lz_i == n_z_layers - 1 else (z_top - (lz_i + 1) * ((z_top - z_bot) / n_z_layers))
            if lz_i > 0:
                _push(
                    (cx + r_helix * math.cos(cur_ang), cy + r_helix * math.sin(cur_ang), z_prev_layer),
                    C.SegmentKind.FEED,
                    1.35 * base_feed_mm_s,
                )

            dz_l = max(0.05, z_prev_layer - z_layer)
            n_revs = max(1.0, dz_l / pitch_rev)
            n_helix_pts = max(12, int(math.ceil(n_revs * 16)))
            for k in range(1, n_helix_pts + 1):
                frac = k / n_helix_pts
                ang = cur_ang + 2.0 * math.pi * n_revs * frac
                zk = z_prev_layer - frac * dz_l
                _push((cx + r_helix * math.cos(ang), cy + r_helix * math.sin(ang), zk), C.SegmentKind.FEED, 0.72 * base_feed_mm_s)
            cur_ang += 2.0 * math.pi * n_revs

            if r_max_orbit > r_helix + 0.06:
                rad_step = max(woc_mm, 0.4)
                exp_turns = max(1.0, (r_max_orbit - r_helix) / rad_step)
                pts_turn = max(16, min(32, int(math.ceil(2.0 * math.pi * r_max_orbit / 1.2))))
                n_exp = max(16, int(math.ceil(exp_turns * pts_turn)))
                for s_i in range(1, n_exp + 1):
                    frac = s_i / n_exp
                    rk = r_helix + frac * (r_max_orbit - r_helix)
                    ang = cur_ang + 2.0 * math.pi * exp_turns * frac
                    _push((cx + rk * math.cos(ang), cy + rk * math.sin(ang), z_layer), C.SegmentKind.FEED, base_feed_mm_s)
                cur_ang += 2.0 * math.pi * exp_turns
                for c_i in range(1, pts_turn + 1):
                    ang = cur_ang + 2.0 * math.pi * (c_i / pts_turn)
                    _push((cx + r_max_orbit * math.cos(ang), cy + r_max_orbit * math.sin(ang), z_layer), C.SegmentKind.FEED, base_feed_mm_s)
                cur_ang += 2.0 * math.pi
            else:
                for c_i in range(1, 19):
                    ang = cur_ang + 2.0 * math.pi * (c_i / 18.0)
                    _push((cx + r_max_orbit * math.cos(ang), cy + r_max_orbit * math.sin(ang), z_layer), C.SegmentKind.FEED, base_feed_mm_s)
                cur_ang += 2.0 * math.pi

            z_prev_layer = z_layer

        # Lead to bore center before rapid retract so wall has zero dwell mark
        _push((cx, cy, cur[2]), C.SegmentKind.FEED, base_feed_mm_s)
        _push((cx, cy, z_safe_mm), C.SegmentKind.RAPID, None)

    _push((0.0, 0.0, z_safe_mm), C.SegmentKind.RAPID, None)
    return _make_motion_plan_from_segs(segs, z_safe_mm, rapid_mm_s, provenance="diffcam:helical_bore")


def build_countersink_motion_plan(
    holes: Sequence[BRepHoleFeature],
    tool_diameter_mm: float,
    tip_angle_deg: float,
    *,
    plunge_feed_mm_s: float,
    rapid_mm_s: float = 100.0,
    z_safe_mm: float = 6.0,
) -> C.MotionPlan:
    """Countersink plunge/circular chamfering for 82° / 90° countersunk holes."""
    segs: List[C.Segment] = []
    cur = (0.0, 0.0, z_safe_mm)
    sid = 0
    half_rad = math.radians(max(25.0, min(65.0, 0.5 * tip_angle_deg)))
    tan_h = math.tan(half_rad)

    def _push(pt: Tuple[float, float, float], kind: C.SegmentKind, feed: Optional[float]) -> None:
        nonlocal cur, sid
        dist = math.dist(cur, pt)
        if dist <= 1e-6:
            return
        spd = rapid_mm_s if kind == C.SegmentKind.RAPID or feed is None else feed
        segs.append(
            C.Segment(
                id=f"cs{sid:04d}",
                kind=kind,
                start_mm=cur,
                end_mm=pt,
                feed_mm_s=None if kind == C.SegmentKind.RAPID else round(float(spd), 4),
                duration_s=dist / max(spd, 1e-6),
            )
        )
        cur = pt
        sid += 1

    for hl in holes:
        cs_d = hl.countersink_diameter_mm or (hl.diameter_mm + 1.0)
        cx, cy = hl.center_xy_mm
        _push((cx, cy, z_safe_mm), C.SegmentKind.RAPID, None)
        _push((cx, cy, min(z_safe_mm, hl.z_top_mm + 1.0)), C.SegmentKind.RAPID, None)
        if cs_d <= tool_diameter_mm + 0.05:
            # Direct axial countersink plunge: z_tip = z_top - (0.5 * cs_d) / tan(theta/2)
            z_tip = max(hl.z_bottom_mm, hl.z_top_mm - (0.5 * cs_d) / max(tan_h, 0.25))
            _push((cx, cy, z_tip), C.SegmentKind.FEED, plunge_feed_mm_s)
        else:
            # Circular chamfer mill orbit when countersink mouth exceeds tool diameter
            tip_engage = 0.32 * tool_diameter_mm
            r_orbit = max(0.05, 0.5 * cs_d - tip_engage)
            z_tip = max(hl.z_bottom_mm, hl.z_top_mm - tip_engage / max(tan_h, 0.25))
            _push((cx, cy, z_tip), C.SegmentKind.FEED, plunge_feed_mm_s)
            for k in range(19):
                th = 2.0 * math.pi * (k / 18.0)
                _push((cx + r_orbit * math.cos(th), cy + r_orbit * math.sin(th), z_tip), C.SegmentKind.FEED, 1.5 * plunge_feed_mm_s)
            _push((cx, cy, z_tip), C.SegmentKind.FEED, 1.5 * plunge_feed_mm_s)
        _push((cx, cy, z_safe_mm), C.SegmentKind.RAPID, None)

    _push((0.0, 0.0, z_safe_mm), C.SegmentKind.RAPID, None)
    return _make_motion_plan_from_segs(segs, z_safe_mm, rapid_mm_s, provenance="diffcam:countersink")


def build_chamfer_contour_motion_plan(
    xs: np.ndarray,
    ys: np.ndarray,
    z_target_safe: np.ndarray,
    chamfers: Sequence[BRepChamferFeature],
    tool_diameter_mm: float,
    tip_angle_deg: float,
    *,
    base_feed_mm_s: float,
    rapid_mm_s: float = 100.0,
    z_safe_mm: float = 6.0,
    z_min_clamp_mm: Optional[float] = None,
) -> C.MotionPlan:
    """Collision-checked 45° perimeter/boss chamfer trace with flute-offset tip engagement."""
    pitch = float(xs[1] - xs[0]) if len(xs) > 1 else 0.5
    nx, ny = z_target_safe.shape
    half_rad = math.radians(max(30.0, min(60.0, 0.5 * tip_angle_deg)))
    tip_past = min(0.8, 0.18 * tool_diameter_mm)
    r_engage = tip_past * math.tan(half_rad)

    segs: List[C.Segment] = []
    cur = (0.0, 0.0, z_safe_mm)
    sid = 0

    def _push(pt: Tuple[float, float, float], kind: C.SegmentKind, feed: Optional[float]) -> None:
        nonlocal cur, sid
        dist = math.dist(cur, pt)
        if dist <= 1e-6:
            return
        spd = rapid_mm_s if kind == C.SegmentKind.RAPID or feed is None else feed
        segs.append(
            C.Segment(
                id=f"ch{sid:04d}",
                kind=kind,
                start_mm=cur,
                end_mm=pt,
                feed_mm_s=None if kind == C.SegmentKind.RAPID else round(float(spd), 4),
                duration_s=dist / max(spd, 1e-6),
            )
        )
        cur = pt
        sid += 1

    for cf in chamfers[:24]:
        if len(cf.polyline_xy_mm) < 2:
            continue
        p0 = np.asarray(cf.polyline_xy_mm[0], dtype=np.float64)
        p1 = np.asarray(cf.polyline_xy_mm[-1], dtype=np.float64)
        chord = p1 - p0
        clen = float(np.linalg.norm(chord))
        if clen < 0.8:
            continue
        tang = chord / clen
        n_cand_a = np.array([-tang[1], tang[0]])
        n_cand_b = -n_cand_a
        mid = 0.5 * (p0 + p1)

        # Pick normal pointing toward LOWER z_target_safe (away from higher solid boss!)
        def _sample_z(pt_xy: np.ndarray) -> float:
            ix = min(nx - 1, max(0, int(round((pt_xy[0] - xs[0]) / pitch))))
            iy = min(ny - 1, max(0, int(round((pt_xy[1] - ys[0]) / pitch))))
            return float(z_target_safe[ix, iy])

        za = _sample_z(mid + (r_engage + 0.8) * n_cand_a)
        zb = _sample_z(mid + (r_engage + 0.8) * n_cand_b)
        out_n = n_cand_a if za <= zb else n_cand_b
        z_tip = cf.z_bottom_mm - tip_past
        if z_min_clamp_mm is not None and z_tip < float(z_min_clamp_mm):
            continue

        # Verify cutter center along shifted segment stays clear of z_target_safe above z_tip
        q0 = p0 + r_engage * out_n
        q1 = p1 + r_engage * out_n
        safe_ok = True
        for alpha in (0.0, 0.5, 1.0):
            qm = q0 + alpha * (q1 - q0)
            if _sample_z(qm) > cf.z_bottom_mm + 0.15:
                safe_ok = False
                break
        if not safe_ok:
            continue

        _push((float(q0[0]), float(q0[1]), z_safe_mm), C.SegmentKind.RAPID, None)
        _push((float(q0[0]), float(q0[1]), min(z_safe_mm, cf.z_top_mm + 1.0)), C.SegmentKind.RAPID, None)
        _push((float(q0[0]), float(q0[1]), z_tip), C.SegmentKind.FEED, 0.65 * base_feed_mm_s)
        _push((float(q1[0]), float(q1[1]), z_tip), C.SegmentKind.FEED, base_feed_mm_s)
        _push((float(q1[0]), float(q1[1]), z_safe_mm), C.SegmentKind.RAPID, None)

    _push((0.0, 0.0, z_safe_mm), C.SegmentKind.RAPID, None)
    return _make_motion_plan_from_segs(segs, z_safe_mm, rapid_mm_s, provenance="diffcam:chamfer")


def build_thread_mill_motion_plan(
    holes: Sequence[BRepHoleFeature],
    tool_diameter_mm: float,
    entity_type: str,
    *,
    base_feed_mm_s: float,
    rapid_mm_s: float = 100.0,
    z_safe_mm: float = 6.0,
) -> C.MotionPlan:
    """Bottom-up climb helical internal thread milling (or synchronized rigid tap cycle)."""
    segs: List[C.Segment] = []
    cur = (0.0, 0.0, z_safe_mm)
    sid = 0
    is_tap = "tap" in entity_type.lower()

    def _push(pt: Tuple[float, float, float], kind: C.SegmentKind, feed: Optional[float]) -> None:
        nonlocal cur, sid
        dist = math.dist(cur, pt)
        if dist <= 1e-6:
            return
        spd = rapid_mm_s if kind == C.SegmentKind.RAPID or feed is None else feed
        segs.append(
            C.Segment(
                id=f"tm{sid:05d}",
                kind=kind,
                start_mm=cur,
                end_mm=pt,
                feed_mm_s=None if kind == C.SegmentKind.RAPID else round(float(spd), 4),
                duration_s=dist / max(spd, 1e-6),
            )
        )
        cur = pt
        sid += 1

    for hl in holes:
        cx, cy = hl.center_xy_mm
        maj_d = hl.thread_major_mm or (hl.diameter_mm + 1.0)
        pitch = hl.thread_pitch_mm or 1.0
        z_bot_th = max(hl.z_bottom_mm + 0.8, hl.z_top_mm - min(hl.z_top_mm - hl.z_bottom_mm - 0.5, 2.2 * maj_d))
        if z_bot_th >= hl.z_top_mm - 0.5:
            continue

        _push((cx, cy, z_safe_mm), C.SegmentKind.RAPID, None)
        _push((cx, cy, min(z_safe_mm, hl.z_top_mm + 1.5)), C.SegmentKind.RAPID, None)

        if is_tap or tool_diameter_mm >= maj_d - 0.05:
            # Synchronized rigid tap plunge & feed retract along hole axis
            _push((cx, cy, z_bot_th), C.SegmentKind.FEED, base_feed_mm_s)
            _push((cx, cy, min(z_safe_mm, hl.z_top_mm + 1.5)), C.SegmentKind.FEED, base_feed_mm_s)
            _push((cx, cy, z_safe_mm), C.SegmentKind.RAPID, None)
        else:
            # Bottom-up right-hand internal climb helical thread mill (CCW from bottom up!)
            r_orbit = max(0.05, 0.5 * (maj_d - tool_diameter_mm))
            _push((cx, cy, z_bot_th), C.SegmentKind.RAPID, None)
            # Radial lead-in to thread wall
            _push((cx + r_orbit, cy, z_bot_th), C.SegmentKind.FEED, 0.60 * base_feed_mm_s)
            n_revs = max(1.0, (hl.z_top_mm + 0.5 * pitch - z_bot_th) / max(pitch, 0.25))
            n_pts = max(16, int(math.ceil(n_revs * 18)))
            for k in range(1, n_pts + 1):
                frac = k / n_pts
                ang = 2.0 * math.pi * n_revs * frac
                zk = z_bot_th + frac * n_revs * pitch
                _push((cx + r_orbit * math.cos(ang), cy + r_orbit * math.sin(ang), zk), C.SegmentKind.FEED, base_feed_mm_s)
            # Return to hole centerline before Z retract so teeth clear internal threads!
            _push((cx, cy, cur[2]), C.SegmentKind.FEED, base_feed_mm_s)
            _push((cx, cy, z_safe_mm), C.SegmentKind.RAPID, None)

    _push((0.0, 0.0, z_safe_mm), C.SegmentKind.RAPID, None)
    return _make_motion_plan_from_segs(segs, z_safe_mm, rapid_mm_s, provenance="diffcam:thread_mill")


def build_wips_probe_motion_plan(
    stock_min_mm: Tuple[float, float, float],
    stock_max_mm: Tuple[float, float, float],
    stylus_radius_mm: float = 3.0,
    z_top_datum_mm: float = 0.0,
    probe_feed_mm_s: float = 25.0,
    rapid_mm_s: float = 100.0,
    z_safe_mm: float = 8.0,
) -> C.MotionPlan:
    """Spindle touch-probe (T99) top-Z + 4-side XY web WCS calibration cycle for 3D visualization."""
    x0, y0, _ = stock_min_mm
    x1, y1, _ = stock_max_mm
    z_side = z_top_datum_mm - 3.5
    clear = stylus_radius_mm + 4.0
    touch = stylus_radius_mm + 0.02

    segs: List[C.Segment] = []
    cur = (0.0, 0.0, z_safe_mm)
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

    # 1. Center Z datum touch
    _push((0.0, 0.0, z_top_datum_mm + 4.0), C.SegmentKind.RAPID, None)
    _push((0.0, 0.0, z_top_datum_mm + 0.02), C.SegmentKind.FEED, probe_feed_mm_s)
    _push((0.0, 0.0, z_safe_mm), C.SegmentKind.RAPID, None)
    # 2. -X / +X / -Y / +Y stock web touches
    for (ax, ay), (tx, ty) in (
        ((x0 - clear, 0.0), (x0 - touch, 0.0)),
        ((x1 + clear, 0.0), (x1 + touch, 0.0)),
        ((0.0, y0 - clear), (0.0, y0 - touch)),
        ((0.0, y1 + clear), (0.0, y1 + touch)),
    ):
        _push((ax, ay, z_safe_mm), C.SegmentKind.RAPID, None)
        _push((ax, ay, z_side), C.SegmentKind.RAPID, None)
        _push((tx, ty, z_side), C.SegmentKind.FEED, probe_feed_mm_s)
        _push((ax, ay, z_side), C.SegmentKind.FEED, probe_feed_mm_s)
        _push((ax, ay, z_safe_mm), C.SegmentKind.RAPID, None)

    _push((0.0, 0.0, z_safe_mm), C.SegmentKind.RAPID, None)
    return _make_motion_plan_from_segs(segs, z_safe_mm, rapid_mm_s, provenance="diffcam:wips_probe")


# ---------------------------------------------------------------------------
# 3. Persistent-IPW Differentiable CWE Trajectory Optimizer for Arbitrary CAD
# ---------------------------------------------------------------------------
def optimize_arbitrary_cwe_plan(
    nominal_plan: C.MotionPlan,
    xs: np.ndarray,
    ys: np.ndarray,
    z_ipw: np.ndarray,
    z_target_safe: np.ndarray,
    stock_min_mm: Tuple[float, float, float],
    stock_max_mm: Tuple[float, float, float],
    *,
    cutter_radius_mm: float,
    flutes: int,
    spindle_rpm: float,
    base_feed_mm_s: float,
    target_hex_mm: float,
    max_feed_mm_s: float = 65.0,
    mrr_limit_mm3_s: float = 450.0,
    opt_iters: int = 32,
    rapid_mm_s: float = 100.0,
    z_safe_mm: float = 6.0,
    naive_nominal_override: Optional[C.MotionPlan] = None,
    rapid_check_radius_mm: Optional[float] = None,
    is_finishing: bool = False,
    stock_material_id: str = "al_6061_t6",
    tool_material_id: str = "carbide_coated",
    cutter_spec: Optional[CutterGeometrySpec] = None,
    entity_type: str = "flat end mill",
    machine_profile: Optional[MachineEnvelopeSpec | MachineProfile] = None,
    strategy: str = MillingStrategy.ADAPTIVE_HSM,
    goal: str = OptimizationGoal.BALANCED,
    aggressiveness: float = 1.0,
    enforce_mechanistic_envelope: bool = True,
) -> Tuple[C.MotionPlan, C.MotionPlan, C.MotionPlan, float]:
    """Subdivide, shortcut verified air moves, and Adam-optimize per-segment chipload on persistent IPW.

    Mutates ``z_ipw`` in place to reflect the post-operation carved stock and returns
    ``(naive_plan, same_speed_plan, opt_chipload_plan, max_xy_shift_mm)``.
    """
    pitch = float(xs[1] - xs[0]) if len(xs) > 1 else 0.5
    cell_area = pitch * pitch
    x0_g, y0_g, z_min_s = stock_min_mm
    z_max_s = stock_max_mm[2]
    diam = 2.0 * cutter_radius_mm
    r_rapid_chk = max(cutter_radius_mm, float(rapid_check_radius_mm or cutter_radius_mm)) + 0.06
    max_sub_mm = max(1.0, min(3.0, 0.55 * diam))

    # 1. Subdivide long linear cutting segments for spatial CWE resolution (preserve ARC segments verbatim)
    sub_segs: List[C.Segment] = []
    sid = 0
    for seg in nominal_plan.segments:
        ln = seg.path_length_mm if seg.kind == C.SegmentKind.ARC else math.dist(seg.start_mm, seg.end_mm)
        if seg.kind in (C.SegmentKind.RAPID, C.SegmentKind.ARC) or ln <= max_sub_mm:
            sub_segs.append(
                dataclasses.replace(
                    seg,
                    id=f"s{sid:05d}",
                    feed_mm_s=None if seg.kind == C.SegmentKind.RAPID else float(seg.feed_mm_s or base_feed_mm_s),
                )
            )
            sid += 1
        else:
            n_k = max(2, int(math.ceil(ln / max_sub_mm)))
            pa, pb = seg.start_mm, seg.end_mm
            for k in range(n_k):
                a0, a1 = k / n_k, (k + 1) / n_k
                p0 = (pa[0] + a0 * (pb[0] - pa[0]), pa[1] + a0 * (pb[1] - pa[1]), pa[2] + a0 * (pb[2] - pa[2]))
                p1 = (pa[0] + a1 * (pb[0] - pa[0]), pa[1] + a1 * (pb[1] - pa[1]), pa[2] + a1 * (pb[2] - pa[2]))
                sub_segs.append(
                    C.Segment(
                        id=f"s{sid:05d}",
                        kind=C.SegmentKind.FEED,
                        start_mm=p0,
                        end_mm=p1,
                        feed_mm_s=float(seg.feed_mm_s or base_feed_mm_s),
                        duration_s=(ln / n_k) / max(base_feed_mm_s, 1e-6),
                    )
                )
                sid += 1

    base_sub_plan = _make_motion_plan_from_segs(
        [
            dataclasses.replace(s, feed_mm_s=None if s.kind == C.SegmentKind.RAPID else round(base_feed_mm_s, 4))
            for s in sub_segs
        ],
        z_safe_mm,
        rapid_mm_s,
        provenance="diffcam:naive_arbitrary",
    )
    if naive_nominal_override is not None and len(naive_nominal_override.segments) > 0:
        nv_segs: List[C.Segment] = []
        nsid = 0
        for seg in naive_nominal_override.segments:
            ln = seg.path_length_mm if seg.kind == C.SegmentKind.ARC else math.dist(seg.start_mm, seg.end_mm)
            if seg.kind in (C.SegmentKind.RAPID, C.SegmentKind.ARC) or ln <= max_sub_mm:
                nv_segs.append(
                    dataclasses.replace(
                        seg,
                        id=f"nv{nsid:05d}",
                        feed_mm_s=None if seg.kind == C.SegmentKind.RAPID else round(base_feed_mm_s, 4),
                    )
                )
                nsid += 1
            else:
                n_k = max(2, int(math.ceil(ln / max_sub_mm)))
                pa, pb = seg.start_mm, seg.end_mm
                for k in range(n_k):
                    a0, a1 = k / n_k, (k + 1) / n_k
                    p0 = (pa[0] + a0 * (pb[0] - pa[0]), pa[1] + a0 * (pb[1] - pa[1]), pa[2] + a0 * (pb[2] - pa[2]))
                    p1 = (pa[0] + a1 * (pb[0] - pa[0]), pa[1] + a1 * (pb[1] - pa[1]), pa[2] + a1 * (pb[2] - pa[2]))
                    nv_segs.append(
                        C.Segment(
                            id=f"nv{nsid:05d}",
                            kind=C.SegmentKind.FEED,
                            start_mm=p0,
                            end_mm=p1,
                            feed_mm_s=round(base_feed_mm_s, 4),
                            duration_s=(ln / n_k) / max(base_feed_mm_s, 1e-6),
                        )
                    )
                    nsid += 1
        naive_plan = _make_motion_plan_from_segs(nv_segs, z_safe_mm, rapid_mm_s, provenance="diffcam:naive_arbitrary")
    else:
        naive_plan = base_sub_plan

    if len(sub_segs) <= 1:
        return naive_plan, base_sub_plan, base_sub_plan, 0.0

    # 2. Simulate sequentially over z_ipw to measure exact per-segment CWE (rem_v, a_p, a_e)
    #    and convert any nominal rapid that approaches residual IPW stock into a safe feed move.
    z_work = z_ipw.copy()
    n_s = len(sub_segs)
    rem_vols = np.zeros(n_s, dtype=np.float64)
    ap_arr = np.zeros(n_s, dtype=np.float64)
    ae_arr = np.zeros(n_s, dtype=np.float64)
    len_arr = np.zeros(n_s, dtype=np.float64)
    is_feed = np.zeros(n_s, dtype=bool)
    had_rapid_upgrade = False

    for k, seg in enumerate(sub_segs):
        ln = seg.path_length_mm if seg.kind == C.SegmentKind.ARC else math.dist(seg.start_mm, seg.end_mm)
        len_arr[k] = ln
        if ln <= 1e-8:
            continue
        if seg.kind == C.SegmentKind.RAPID:
            rap_probe = _sweep_removes_or_updates_dexels(
                xs, ys, z_work, x0_g, y0_g, pitch, r_rapid_chk, z_min_s, z_max_s,
                seg.start_mm, seg.end_mm, mutate=False,
            )
            if rap_probe <= 1e-7:
                continue
            sub_segs[k] = dataclasses.replace(
                seg,
                kind=C.SegmentKind.FEED,
                feed_mm_s=round(base_feed_mm_s, 4),
                duration_s=ln / max(base_feed_mm_s, 1e-6),
            )
            seg = sub_segs[k]
            had_rapid_upgrade = True
        is_feed[k] = True
        z_before = z_work.copy()
        _sweep_segment_dexels(
            xs, ys, z_work, x0_g, y0_g, pitch, cutter_radius_mm, z_min_s, z_max_s, seg, mutate=True
        )
        dz = np.maximum(0.0, z_before - z_work)
        rv = float(np.sum(dz)) * cell_area
        rem_vols[k] = rv
        if rv > 1e-4:
            dz_pos = dz[dz > 1e-5]
            if dz_pos.size == 0:
                dz_pos = dz[dz > 0.0]
            if dz_pos.size > 0:
                ap_est = float(np.percentile(dz_pos, 80))
                len_xy = ln if seg.kind == C.SegmentKind.ARC else math.hypot(seg.end_mm[0] - seg.start_mm[0], seg.end_mm[1] - seg.start_mm[1])
                ae_est = min(diam, rv / max(ap_est * (len_xy + 0.60 * diam), 1e-6)) if len_xy > 0.12 else diam
                ap_arr[k] = ap_est
                ae_arr[k] = ae_est

    eff_max_feed = min(
        float(max_feed_mm_s),
        float(machine_profile.max_feed_mm_s) if machine_profile is not None else float(max_feed_mm_s),
    )
    eff_cutter = cutter_spec or CutterGeometrySpec(
        diameter_mm=diam,
        flutes=max(1, int(flutes)),
        flute_length_mm=max(6.0, 2.5 * diam),
        stickout_mm=max(10.0, 3.0 * diam),
        shank_diameter_mm=diam,
    )
    eff_machine: MachineEnvelopeSpec | MachineProfile = (
        machine_profile
        if machine_profile is not None
        else MachineEnvelopeSpec(max_feed_mm_s=eff_max_feed, rapid_xy_mm_s=float(rapid_mm_s))
    )
    eff_strategy = MillingStrategy.FINISHING if (is_finishing and strategy == MillingStrategy.ADAPTIVE_HSM) else strategy
    band_cache: Dict[Tuple[float, float, float], SegmentFeedEnvelope] = {}

    def _eval_band(ap_v: float, ae_v: float, arc_d: Optional[float] = None) -> SegmentFeedEnvelope:
        key = (round(max(0.05, float(ap_v)), 2), round(max(0.05, float(ae_v)), 2), round(float(arc_d or 0.0), 1))
        cached = band_cache.get(key)
        if cached is not None:
            return cached
        env = solve_segment_feed_band(
            stock_material_id=stock_material_id,
            tool_material_id=tool_material_id,
            cutter=eff_cutter,
            machine=eff_machine,
            spindle_rpm=float(spindle_rpm),
            doc_mm=key[0],
            woc_mm=key[1],
            entity_type=entity_type,
            strategy=eff_strategy,
            goal=goal,
            aggressiveness=aggressiveness,
            arc_dia_mm=arc_d if (arc_d is not None and arc_d > 0.0) else None,
            is_external_arc=False,
        )
        band_cache[key] = env
        return env

    v_native_safe = min(float(base_feed_mm_s), eff_max_feed)
    if enforce_mechanistic_envelope:
        sub_vmaxs: List[float] = []
        for k_nv in range(n_s):
            if is_feed[k_nv] and rem_vols[k_nv] > 1e-4 and ap_arr[k_nv] > 0.05 and ae_arr[k_nv] > 0.05:
                seg_k = sub_segs[k_nv]
                arc_d_k: Optional[float] = None
                if seg_k.kind == C.SegmentKind.ARC and seg_k.arc is not None:
                    arc_d_k = 2.0 * math.hypot(
                        seg_k.start_mm[0] - seg_k.arc.centre_mm[0],
                        seg_k.start_mm[1] - seg_k.arc.centre_mm[1],
                    )
                sub_vmaxs.append(_eval_band(ap_arr[k_nv], ae_arr[k_nv], arc_d_k).v_max_mm_s)
        if sub_vmaxs:
            worst_safe = (
                min(sub_vmaxs)
                if len(sub_vmaxs) <= 15
                else float(np.percentile(np.asarray(sub_vmaxs, dtype=np.float64), 2.0))
            )
            v_native_safe = max(0.5, min(float(base_feed_mm_s), eff_max_feed, worst_safe))

    if had_rapid_upgrade or abs(v_native_safe - float(base_feed_mm_s)) > 1e-4:
        base_sub_plan = _make_motion_plan_from_segs(
            [
                dataclasses.replace(s, feed_mm_s=None if s.kind == C.SegmentKind.RAPID else round(v_native_safe, 4))
                for s in sub_segs
            ],
            z_safe_mm,
            rapid_mm_s,
            provenance="diffcam:naive_arbitrary",
        )
        if naive_nominal_override is None:
            naive_plan = base_sub_plan
        elif abs(v_native_safe - float(base_feed_mm_s)) > 1e-4:
            naive_plan = _make_motion_plan_from_segs(
                [
                    dataclasses.replace(s, feed_mm_s=None if s.kind == C.SegmentKind.RAPID else round(v_native_safe, 4))
                    for s in naive_plan.segments
                ],
                z_safe_mm,
                rapid_mm_s,
                provenance="diffcam:naive_arbitrary",
            )

    # 3. Chronological stay-down greedy chord shortcutting across zero-engagement air-feed chains
    #    Disabled completely when is_finishing=True so finishing trajectory geometry stays 100% exact;
    #    when is_finishing=False, never shortcut any segment within 0.15 mm of the part surface!
    shortcut_segs: List[C.Segment] = []
    if is_finishing:
        shortcut_segs = list(sub_segs)
    else:
        z_chrono = z_ipw.copy()
        r_surf_guard = max(r_rapid_chk, cutter_radius_mm + 0.15)
        z_part_shell = z_target_safe + 0.15
        near_part = np.zeros(n_s, dtype=bool)
        for k_np in range(n_s):
            if sub_segs[k_np].kind == C.SegmentKind.ARC:
                near_part[k_np] = True
            elif is_feed[k_np] and rem_vols[k_np] <= 1e-4:
                near_v = _sweep_removes_or_updates_dexels(
                    xs, ys, z_part_shell, x0_g, y0_g, pitch, r_surf_guard, z_min_s, z_max_s,
                    sub_segs[k_np].start_mm, sub_segs[k_np].end_mm, mutate=False,
                )
                near_part[k_np] = near_v > 1e-7

        idx = 0
        while idx < n_s:
            if is_feed[idx] and rem_vols[idx] <= 1e-4 and not near_part[idx]:
                j = idx
                air_len = 0.0
                while j < n_s and is_feed[j] and rem_vols[j] <= 1e-4 and not near_part[j]:
                    air_len += len_arr[j]
                    j += 1
                if air_len >= 5.5:
                    z_guard_now = np.maximum(np.maximum(z_chrono, z_work), z_part_shell)
                    cur_m = idx
                    while cur_m < j:
                        best_end = cur_m
                        for prb_m in range(j - 1, cur_m, -1):
                            pa_c = sub_segs[cur_m].start_mm
                            pb_c = sub_segs[prb_m].end_mm
                            d_c = math.dist(pa_c, pb_c)
                            if d_c <= 1e-6:
                                best_end = prb_m
                                break
                            prb_v = _sweep_removes_or_updates_dexels(
                                xs, ys, z_guard_now, x0_g, y0_g, pitch, r_surf_guard, z_min_s, z_max_s,
                                pa_c, pb_c, mutate=False,
                            )
                            if prb_v <= 1e-7:
                                best_end = prb_m
                                break
                        pa_s = sub_segs[cur_m].start_mm
                        pb_s = sub_segs[best_end].end_mm
                        d_s = math.dist(pa_s, pb_s)
                        if best_end > cur_m and d_s <= 1e-6:
                            cur_m = best_end + 1
                        elif best_end > cur_m and d_s >= 4.5:
                            shortcut_segs.append(
                                C.Segment(
                                    id=f"sc_sd{cur_m:05d}",
                                    kind=C.SegmentKind.RAPID if max(pa_s[2], pb_s[2]) >= z_safe_mm - 0.1 else C.SegmentKind.FEED,
                                    start_mm=pa_s,
                                    end_mm=pb_s,
                                    feed_mm_s=None if max(pa_s[2], pb_s[2]) >= z_safe_mm - 0.1 else v_native_safe,
                                    duration_s=d_s / (rapid_mm_s if max(pa_s[2], pb_s[2]) >= z_safe_mm - 0.1 else max(v_native_safe, 1e-6)),
                                )
                            )
                            cur_m = best_end + 1
                        else:
                            shortcut_segs.append(sub_segs[cur_m])
                            cur_m += 1
                else:
                    for m_i in range(idx, j):
                        shortcut_segs.append(sub_segs[m_i])
                idx = j
            else:
                if is_feed[idx]:
                    _sweep_removes_or_updates_dexels(
                        xs, ys, z_chrono, x0_g, y0_g, pitch, cutter_radius_mm, z_min_s, z_max_s,
                        sub_segs[idx].start_mm, sub_segs[idx].end_mm, mutate=True,
                    )
                shortcut_segs.append(sub_segs[idx])
                idx += 1

    cand_same_plan = _make_motion_plan_from_segs(
        [
            dataclasses.replace(s, feed_mm_s=None if s.kind == C.SegmentKind.RAPID else round(v_native_safe, 4))
            for s in shortcut_segs
        ],
        z_safe_mm,
        rapid_mm_s,
        provenance="diffcam:same_speed_arbitrary",
    )
    if sum(s.duration_s for s in cand_same_plan.segments) <= sum(s.duration_s for s in base_sub_plan.segments) + 1e-6:
        same_speed_plan = cand_same_plan
    else:
        shortcut_segs = list(sub_segs)
        same_speed_plan = base_sub_plan

    # Re-measure exact CWE on shortcut_segs and advance persistent z_ipw
    m_sc = len(shortcut_segs)
    sc_len = np.zeros(m_sc, dtype=np.float64)
    sc_rem = np.zeros(m_sc, dtype=np.float64)
    sc_ap = np.zeros(m_sc, dtype=np.float64)
    sc_ae = np.zeros(m_sc, dtype=np.float64)
    sc_feed_mask = np.zeros(m_sc, dtype=bool)

    for k, seg in enumerate(shortcut_segs):
        ln = seg.path_length_mm if seg.kind == C.SegmentKind.ARC else math.dist(seg.start_mm, seg.end_mm)
        sc_len[k] = ln
        if seg.kind == C.SegmentKind.RAPID or ln <= 1e-8:
            continue
        sc_feed_mask[k] = True
        z_before = z_ipw.copy()
        _sweep_segment_dexels(
            xs, ys, z_ipw, x0_g, y0_g, pitch, cutter_radius_mm, z_min_s, z_max_s, seg, mutate=True
        )
        dz = np.maximum(0.0, z_before - z_ipw)
        rv = float(np.sum(dz)) * cell_area
        sc_rem[k] = rv
        if rv > 1e-4:
            dz_pos = dz[dz > 1e-5]
            if dz_pos.size == 0:
                dz_pos = dz[dz > 0.0]
            if dz_pos.size > 0:
                ap_e = float(np.percentile(dz_pos, 80))
                lxy = ln if seg.kind == C.SegmentKind.ARC else math.hypot(seg.end_mm[0] - seg.start_mm[0], seg.end_mm[1] - seg.start_mm[1])
                sc_ap[k] = ap_e
                sc_ae[k] = min(diam, rv / max(ap_e * (lxy + 0.60 * diam), 1e-6)) if lxy > 0.12 else diam

    # 4. Differentiable CWE Feed/Chipload Optimization via Adam over log-feed eta_k
    tooth_freq = max(1.0, (spindle_rpm / 60.0) * max(1, flutes))
    u_ae = np.clip(sc_ae / max(diam, 1e-6), 0.0, 1.0)
    # Radial chip-thinning effective sin(phi_eff): sqrt(1 - (1 - 2 u)^2) for u < 0.5, 1.0 for u >= 0.5
    sin_eff = np.ones(m_sc, dtype=np.float64)
    thin_mask = (u_ae > 1e-4) & (u_ae < 0.5)
    uu = 1.0 - 2.0 * u_ae[thin_mask]
    sin_eff[thin_mask] = np.maximum(0.32, np.sqrt(np.maximum(1.0 - uu * uu, 1e-6)))

    v_ref_feed = max(1.0, float(v_native_safe))
    v_lo = max(0.5, min(v_ref_feed, (0.72 if is_finishing else 0.45) * float(base_feed_mm_s)))
    v_hi_legacy = min(
        eff_max_feed,
        min(eff_max_feed, 1.15 * float(base_feed_mm_s))
        if is_finishing
        else max(float(base_feed_mm_s) * 1.40, 2.40 * float(base_feed_mm_s)),
    )
    v_air = min(eff_max_feed, max(v_lo, min(rapid_mm_s * 0.72, 2.8 * max(v_ref_feed, float(base_feed_mm_s)))))

    eng_mask = sc_feed_mask & (sc_rem > 1e-4)
    air_feed_mask = sc_feed_mask & (~eng_mask)

    v_min_arr = np.full(m_sc, v_lo, dtype=np.float64)
    v_max_arr = np.full(m_sc, v_air, dtype=np.float64)
    v_opt_arr = np.full(m_sc, v_air, dtype=np.float64)
    h_star_arr = np.full(m_sc, max(0.005, float(target_hex_mm)), dtype=np.float64)
    if enforce_mechanistic_envelope:
        for k_env in range(m_sc):
            if not eng_mask[k_env]:
                continue
            seg_e = shortcut_segs[k_env]
            arc_d_e: Optional[float] = None
            if seg_e.kind == C.SegmentKind.ARC and seg_e.arc is not None:
                arc_d_e = 2.0 * math.hypot(
                    seg_e.start_mm[0] - seg_e.arc.centre_mm[0],
                    seg_e.start_mm[1] - seg_e.arc.centre_mm[1],
                )
            env_k = _eval_band(max(0.15, sc_ap[k_env]), max(0.08, sc_ae[k_env]), arc_d_e)
            v_min_arr[k_env] = max(0.5, min(eff_max_feed, env_k.v_min_mm_s))
            v_max_arr[k_env] = max(v_min_arr[k_env], min(eff_max_feed, env_k.v_max_mm_s))
            v_opt_arr[k_env] = max(v_min_arr[k_env], min(v_max_arr[k_env], env_k.v_opt_mm_s))
            h_star_arr[k_env] = max(env_k.min_hex_mm, min(env_k.max_hex_mm, env_k.target_hex_mm))
    else:
        v_max_arr[eng_mask] = max(v_lo, v_hi_legacy)
        v_opt_arr[eng_mask] = max(v_lo, min(v_hi_legacy, float(base_feed_mm_s)))

    # Precompute exact start/end segment tangent vectors & effective lengths for G187/G64 blended timing gradient
    eps_l = C.BLENDED_EPS_LEN_MM
    eps_v = C.BLENDED_EPS_VEL_MM_S
    max_accel = 150.0
    inv_2a = 0.5 / max_accel
    u_in = np.zeros((m_sc, 3), dtype=np.float64)
    u_out = np.zeros((m_sc, 3), dtype=np.float64)
    eff_len = np.zeros(m_sc, dtype=np.float64)
    for k_t, seg_t in enumerate(shortcut_segs):
        if seg_t.kind == C.SegmentKind.ARC and seg_t.arc is not None:
            arc_t = seg_t.arc
            a2d_t = Arc2D(
                start=(seg_t.start_mm[0], seg_t.start_mm[1]),
                end=(seg_t.end_mm[0], seg_t.end_mm[1]),
                center=(arc_t.centre_mm[0], arc_t.centre_mm[1]),
                radius=math.hypot(seg_t.start_mm[0] - arc_t.centre_mm[0], seg_t.start_mm[1] - arc_t.centre_mm[1]),
                cw=(arc_t.direction == C.ArcDirection.CW),
            )
            tin = a2d_t.start_tangent()
            tout = a2d_t.end_tangent()
            u_in[k_t] = (tin[0], tin[1], 0.0)
            u_out[k_t] = (tout[0], tout[1], 0.0)
            eff_len[k_t] = float(seg_t.path_length_mm)
        else:
            dx_t = seg_t.end_mm[0] - seg_t.start_mm[0]
            dy_t = seg_t.end_mm[1] - seg_t.start_mm[1]
            dz_t = seg_t.end_mm[2] - seg_t.start_mm[2]
            n_eps = math.sqrt(dx_t * dx_t + dy_t * dy_t + dz_t * dz_t + eps_l * eps_l)
            eff_len[k_t] = n_eps - eps_l
            uv = (dx_t / n_eps, dy_t / n_eps, dz_t / n_eps)
            u_in[k_t] = uv
            u_out[k_t] = uv

    # Initialize eta at feasible station target v_opt_arr (and air sprint for non-cutting segments)
    eta = np.where(sc_feed_mask, np.log(np.maximum(v_opt_arr, 0.5) / v_ref_feed), 0.0)
    m_adam = np.zeros_like(eta)
    v_adam = np.zeros_like(eta)

    w_chip = 1.60 if is_finishing else 0.85
    w_overload = 3.5 if is_finishing else 3.0
    w_mrr = 2.8
    w_smooth = 0.28 if is_finishing else 0.04
    lr = 0.12

    for it in range(1, max(1, int(opt_iters)) + 1):
        spd_raw = np.where(sc_feed_mask, v_ref_feed * np.exp(eta), rapid_mm_s)
        spd_all = np.where(sc_feed_mask, np.clip(spd_raw, v_min_arr, v_max_arr), rapid_mm_s)

        # Exact d(T_blended) / d(spd_k) across all junctions (Haas G187 / RS274 G64)
        vel_in = spd_all[:, None] * u_in
        vel_out = spd_all[:, None] * u_out
        v_prev_out = np.zeros_like(vel_out)
        if m_sc > 1:
            v_prev_out[1:] = vel_out[:-1]
        dv = vel_in - v_prev_out
        dn = np.sqrt(np.sum(dv * dv, axis=1) + eps_v * eps_v)

        d_tblend_d_spd = -eff_len / np.maximum(spd_all * spd_all, 1e-9)
        d_tblend_d_spd += inv_2a * np.sum(dv * u_in, axis=1) / dn
        if m_sc > 1:
            d_tblend_d_spd[:-1] -= inv_2a * np.sum(dv[1:] * u_out[:-1], axis=1) / dn[1:]
        vn_last = math.sqrt(float(np.sum(vel_out[-1] * vel_out[-1])) + eps_v * eps_v)
        d_tblend_d_spd[-1] += inv_2a * float(np.sum(vel_out[-1] * u_out[-1])) / vn_last

        # Chain rule d/d(eta_k) = spd_k * d/d(spd_k)
        grad = np.zeros(m_sc, dtype=np.float64)
        grad[sc_feed_mask] = spd_all[sc_feed_mask] * d_tblend_d_spd[sc_feed_mask]

        if np.any(eng_mask):
            vk = spd_all[eng_mask]
            lk = sc_len[eng_mask]
            rk = sc_rem[eng_mask]
            sk = sin_eff[eng_mask]
            hk_star = h_star_arr[eng_mask]
            vmax_k = v_max_arr[eng_mask]

            # Asymmetric chipload tracking around local mechanistic target hk_star + feasibility soft barrier near vmax_k
            hex_k = (vk / tooth_freq) * sk
            diff_h = (hex_k - hk_star) / hk_star
            over_h = np.maximum(0.0, hex_k / (1.08 * hk_star) - 1.0)
            over_env = np.maximum(0.0, vk / np.maximum(0.97 * vmax_k, 0.5) - 1.0)
            g_chip = (
                w_chip * (lk / v_ref_feed) * 2.0 * diff_h * (hex_k / hk_star)
                + w_overload * (lk / v_ref_feed) * 2.0 * over_h * (hex_k / (1.08 * hk_star))
                + 4.0 * (lk / v_ref_feed) * 2.0 * over_env * (vk / np.maximum(0.97 * vmax_k, 0.5))
            )

            # MRR spindle-load cap (accounting for swept circular endcap length lk + 0.60 * D)
            mrr_k = (rk / np.maximum(lk + 0.60 * diam, 1e-6)) * vk
            over_mrr = np.maximum(0.0, mrr_k / max(mrr_limit_mm3_s, 1.0) - 1.0)
            g_mrr = w_mrr * 2.0 * over_mrr * (mrr_k / max(mrr_limit_mm3_s, 1.0))

            grad[eng_mask] += g_chip + g_mrr
        _ = air_feed_mask

        # Feed smoothness penalty along consecutive feed segments
        if m_sc >= 2:
            both_f = sc_feed_mask[:-1] & sc_feed_mask[1:]
            d_eta = (eta[1:] - eta[:-1]) * both_f
            grad[:-1] -= 2.0 * w_smooth * d_eta
            grad[1:] += 2.0 * w_smooth * d_eta

        m_adam = 0.9 * m_adam + 0.1 * grad
        v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
        mh = m_adam / (1.0 - 0.9 ** it)
        vh = v_adam / (1.0 - 0.999 ** it)
        eta = np.clip(
            eta - lr * mh / (np.sqrt(vh) + 1e-8),
            np.log(np.maximum(v_min_arr, 0.5) / v_ref_feed),
            np.log(np.maximum(v_max_arr, 0.5) / v_ref_feed),
        )

    # Exact feasibility projection onto [v_min_k, v_max_k] (and <= eff_max_feed)
    v_opt = np.clip(v_ref_feed * np.exp(eta), v_min_arr, v_max_arr)
    v_opt[sc_feed_mask] = np.minimum(v_opt[sc_feed_mask], eff_max_feed)

    opt_segs = [
        dataclasses.replace(
            s,
            feed_mm_s=None if s.kind == C.SegmentKind.RAPID else round(float(v_opt[k]), 4),
        )
        for k, s in enumerate(shortcut_segs)
    ]
    opt_plan = _make_motion_plan_from_segs(opt_segs, z_safe_mm, rapid_mm_s, provenance="diffcam:opt_chipload_arbitrary")
    if sum(s.duration_s for s in opt_plan.segments) > sum(s.duration_s for s in same_speed_plan.segments) + 1e-6:
        # Clamp each segment cleanly above v_native_safe if constant-engagement edge case favored lower eta
        clamped_segs = [
            dataclasses.replace(
                s,
                feed_mm_s=None
                if s.kind == C.SegmentKind.RAPID
                else round(float(min(v_max_arr[k], max(v_opt[k], min(v_native_safe, v_max_arr[k])))), 4),
            )
            for k, s in enumerate(shortcut_segs)
        ]
        cand_opt = _make_motion_plan_from_segs(clamped_segs, z_safe_mm, rapid_mm_s, provenance="diffcam:opt_chipload_arbitrary")
        if sum(s.duration_s for s in cand_opt.segments) <= sum(s.duration_s for s in same_speed_plan.segments) + 1e-6:
            opt_plan = cand_opt
        else:
            opt_plan = dataclasses.replace(same_speed_plan, provenance="diffcam:opt_chipload_arbitrary")
    _ = z_target_safe
    return naive_plan, same_speed_plan, opt_plan, 0.0
