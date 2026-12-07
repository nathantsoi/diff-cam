# SPDX-License-Identifier: MIT
"""Clean-room 2D Line+Arc contour slicing, circular fitting, analytical offsetting,
and tangential arc lead-in/lead-out synthesis (``cam.contour_arcs``).

Adapted cleanly from the MIT/Apache-2.0 clean-room CAM geometry kernels in
``rustcnc`` (``cam-clean-geom`` and ``cam-clean-strategies``) using only
Python stdlib and ``numpy``.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

EPS_DIST: float = 1e-9
EPS_ZERO: float = 1e-12
MIN_SEG_LEN: float = 1e-6


@dataclass(frozen=True)
class Line2D:
    """Directed 2D line segment in millimetres."""

    start: Tuple[float, float]
    end: Tuple[float, float]

    def start_tangent(self) -> Tuple[float, float]:
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        ln = math.hypot(dx, dy)
        return (0.0, 0.0) if ln <= EPS_ZERO else (dx / ln, dy / ln)

    def end_tangent(self) -> Tuple[float, float]:
        return self.start_tangent()

    def length(self) -> float:
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])

    def reversed(self) -> "Line2D":
        return Line2D(start=self.end, end=self.start)


@dataclass(frozen=True)
class Arc2D:
    """Directed 2D circular arc segment in millimetres."""

    start: Tuple[float, float]
    end: Tuple[float, float]
    center: Tuple[float, float]
    radius: float
    cw: bool
    full_circle: bool = False

    def sweep_rad(self) -> float:
        return arc_signed_sweep(self.start, self.end, self.center, self.cw, self.full_circle)

    def length(self) -> float:
        return abs(self.sweep_rad()) * self.radius

    def _tangent_at(self, pt: Tuple[float, float]) -> Tuple[float, float]:
        rx = pt[0] - self.center[0]
        ry = pt[1] - self.center[1]
        rn = math.hypot(rx, ry)
        if rn <= EPS_ZERO:
            return (0.0, 0.0)
        ux, uy = rx / rn, ry / rn
        # CW tangent is (+uy, -ux); CCW tangent is (-uy, +ux)
        return (uy, -ux) if self.cw else (-uy, ux)

    def start_tangent(self) -> Tuple[float, float]:
        return self._tangent_at(self.start)

    def end_tangent(self) -> Tuple[float, float]:
        return self._tangent_at(self.start if self.full_circle else self.end)

    def reversed(self) -> "Arc2D":
        return Arc2D(
            start=self.end,
            end=self.start,
            center=self.center,
            radius=self.radius,
            cw=not self.cw,
            full_circle=self.full_circle,
        )


Seg2D = Union[Line2D, Arc2D]


@dataclass(frozen=True)
class ContourLoop2D:
    """Ordered 2D contour composed of Line2D and Arc2D primitives."""

    segments: Tuple[Seg2D, ...]
    closed: bool = True


@dataclass(frozen=True)
class BRepCylinderWall:
    """Vertical cylindrical wall extracted from STEP/B-Rep CAD in G54/G55 mm."""

    center_xy_mm: Tuple[float, float]
    radius_mm: float
    inward_concave: bool
    z_min_mm: float
    z_max_mm: float


def _dist2(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _cross2(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _normalize2(v: Tuple[float, float]) -> Tuple[float, float]:
    ln = math.hypot(v[0], v[1])
    return (0.0, 0.0) if ln <= EPS_ZERO else (v[0] / ln, v[1] / ln)


def arc_signed_sweep(
    start: Tuple[float, float],
    end: Tuple[float, float],
    center: Tuple[float, float],
    cw: bool,
    full_circle: bool = False,
) -> float:
    """Signed sweep angle in radians (< 0 for CW, > 0 for CCW)."""
    if full_circle:
        return -2.0 * math.pi if cw else 2.0 * math.pi
    t0 = math.atan2(start[1] - center[1], start[0] - center[0])
    t1 = math.atan2(end[1] - center[1], end[0] - center[0])
    ccw = (t1 - t0) % (2.0 * math.pi)
    if not cw:
        return ccw if ccw > 1e-12 else 2.0 * math.pi
    cw_mag = (2.0 * math.pi - ccw) % (2.0 * math.pi)
    return -(cw_mag if cw_mag > 1e-12 else 2.0 * math.pi)


def eval_arc_point(arc: Arc2D, u: float) -> Tuple[float, float]:
    """Evaluate point along ``arc`` at parameter ``u in [0, 1]``."""
    u_c = max(0.0, min(1.0, float(u)))
    if u_c <= 0.0:
        return arc.start
    if u_c >= 1.0:
        return arc.end
    t0 = math.atan2(arc.start[1] - arc.center[1], arc.start[0] - arc.center[0])
    sweep = arc.sweep_rad()
    ang = t0 + u_c * sweep
    return (
        arc.center[0] + arc.radius * math.cos(ang),
        arc.center[1] + arc.radius * math.sin(ang),
    )


def sample_arc_points(
    arc: Arc2D,
    *,
    max_chord_err_mm: float = 0.01,
    max_step_mm: float = 0.25,
) -> np.ndarray:
    """Sample points ``(K, 2)`` along ``arc`` honoring chord error and step caps."""
    sweep = abs(arc.sweep_rad())
    r = max(arc.radius, 1e-6)
    if max_chord_err_mm > 0.0 and r > max_chord_err_mm:
        ang_chord = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - max_chord_err_mm / r)))
    else:
        ang_chord = 0.25
    ang_step = max_step_mm / r if max_step_mm > 0.0 else 0.25
    step_rad = max(1e-3, min(0.35, ang_chord, ang_step))
    n_seg = max(2, min(512, int(math.ceil(sweep / step_rad))))
    t0 = math.atan2(arc.start[1] - arc.center[1], arc.start[0] - arc.center[0])
    sw = arc.sweep_rad()
    ths = np.linspace(t0, t0 + sw, n_seg + 1)
    pts = np.column_stack(
        [
            arc.center[0] + arc.radius * np.cos(ths),
            arc.center[1] + arc.radius * np.sin(ths),
        ]
    )
    pts[0] = arc.start
    pts[-1] = arc.end
    return pts


def split_arc_minor(arc: Arc2D, max_sweep_rad: float = math.radians(150.0)) -> List[Arc2D]:
    """Split an arc exceeding ``max_sweep_rad`` into equal minor sub-arcs (< 180 deg)."""
    sw = arc.sweep_rad()
    abs_sw = abs(sw)
    if abs_sw <= max_sweep_rad + 1e-9 and not arc.full_circle:
        return [arc]
    n_parts = max(2 if arc.full_circle else 1, int(math.ceil(abs_sw / max_sweep_rad)))
    if n_parts == 1:
        return [arc]
    t0 = math.atan2(arc.start[1] - arc.center[1], arc.start[0] - arc.center[0])
    out: List[Arc2D] = []
    prev = arc.start
    for k in range(1, n_parts + 1):
        if k == n_parts:
            nxt = arc.start if arc.full_circle else arc.end
        else:
            ang = t0 + (k / n_parts) * sw
            nxt = (
                arc.center[0] + arc.radius * math.cos(ang),
                arc.center[1] + arc.radius * math.sin(ang),
            )
        out.append(
            Arc2D(
                start=prev,
                end=nxt,
                center=arc.center,
                radius=arc.radius,
                cw=arc.cw,
                full_circle=False,
            )
        )
        prev = nxt
    return out


def contour_signed_area(loop: ContourLoop2D) -> float:
    """Exact signed area of a closed ``ContourLoop2D`` (> 0 CCW, < 0 CW)."""
    if not loop.closed or not loop.segments:
        return 0.0
    area = 0.0
    for seg in loop.segments:
        s = seg.start
        e = seg.end
        area += 0.5 * (s[0] * e[1] - e[0] * s[1])
        if isinstance(seg, Arc2D):
            sw = seg.sweep_rad()
            area += 0.5 * seg.radius * seg.radius * (sw - math.sin(sw))
    return area


def _angle_on_arc(
    ang: float,
    start: Tuple[float, float],
    end: Tuple[float, float],
    center: Tuple[float, float],
    cw: bool,
    full_circle: bool,
) -> bool:
    if full_circle:
        return True
    t1 = math.atan2(start[1] - center[1], start[0] - center[0])
    sw = abs(arc_signed_sweep(start, end, center, cw, False))
    d = (t1 - ang) if cw else (ang - t1)
    d = d % (2.0 * math.pi)
    if d > 2.0 * math.pi - 1e-8:
        d = 0.0
    return d <= sw + 1e-6


def _intersect_line_arc_closest(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    arc: Arc2D,
    ref_pt: Tuple[float, float],
) -> Optional[Tuple[float, float]]:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    a = dx * dx + dy * dy
    if a <= EPS_ZERO * EPS_ZERO:
        return None
    fx = p0[0] - arc.center[0]
    fy = p0[1] - arc.center[1]
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - arc.radius * arc.radius
    disc = b * b - 4.0 * a * c
    if disc < -1e-7:
        return None
    sqrt_disc = math.sqrt(max(0.0, disc))
    best: Optional[Tuple[Tuple[float, float], float]] = None
    for t in ((-b - sqrt_disc) / (2.0 * a), (-b + sqrt_disc) / (2.0 * a)):
        if not (-0.35 <= t <= 1.35):
            continue
        pt = (p0[0] + t * dx, p0[1] + t * dy)
        ang = math.atan2(pt[1] - arc.center[1], pt[0] - arc.center[0])
        if _angle_on_arc(ang, arc.start, arc.end, arc.center, arc.cw, arc.full_circle):
            d = _dist2(pt, ref_pt)
            if best is None or d < best[1]:
                best = (pt, d)
    return None if best is None else best[0]


def _intersect_circle_circle_closest(
    c1: Tuple[float, float],
    r1: float,
    c2: Tuple[float, float],
    r2: float,
    ref_pt: Tuple[float, float],
) -> Optional[Tuple[float, float]]:
    d = _dist2(c1, c2)
    if d <= EPS_ZERO or d > r1 + r2 + 1e-6 or d < abs(r1 - r2) - 1e-6:
        return None
    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h = math.sqrt(max(0.0, r1 * r1 - a * a))
    ux = (c2[0] - c1[0]) / d
    uy = (c2[1] - c1[1]) / d
    mx = c1[0] + a * ux
    my = c1[1] + a * uy
    p1 = (mx - h * uy, my + h * ux)
    p2 = (mx + h * uy, my - h * ux)
    return p1 if _dist2(p1, ref_pt) <= _dist2(p2, ref_pt) else p2


def intersect_segments_extend(a: Seg2D, b: Seg2D) -> Optional[Tuple[float, float]]:
    """Find intersection point extending/trimming adjacent offset segments ``a`` and ``b``."""
    if isinstance(a, Line2D) and isinstance(b, Line2D):
        da = (a.end[0] - a.start[0], a.end[1] - a.start[1])
        db = (b.end[0] - b.start[0], b.end[1] - b.start[1])
        denom = _cross2(da, db)
        if abs(denom) <= EPS_ZERO:
            return None
        diff = (b.start[0] - a.start[0], b.start[1] - a.start[1])
        t = _cross2(diff, db) / denom
        u = _cross2(diff, da) / denom
        if -1e4 <= t <= 1e4 and -1e4 <= u <= 1e4:
            return (a.start[0] + t * da[0], a.start[1] + t * da[1])
        return None
    if isinstance(a, Line2D) and isinstance(b, Arc2D):
        return _intersect_line_arc_closest(a.start, a.end, b, a.end)
    if isinstance(a, Arc2D) and isinstance(b, Line2D):
        return _intersect_line_arc_closest(b.start, b.end, a, b.start)
    if isinstance(a, Arc2D) and isinstance(b, Arc2D):
        ref = (0.5 * (a.end[0] + b.start[0]), 0.5 * (a.end[1] + b.start[1]))
        hit = _intersect_circle_circle_closest(a.center, a.radius, b.center, b.radius, ref)
        if hit is not None:
            ang_a = math.atan2(hit[1] - a.center[1], hit[0] - a.center[0])
            ang_b = math.atan2(hit[1] - b.center[1], hit[0] - b.center[0])
            if _angle_on_arc(ang_a, a.start, a.end, a.center, a.cw, a.full_circle) and _angle_on_arc(
                ang_b, b.start, b.end, b.center, b.cw, b.full_circle
            ):
                return hit
        return None
    return None


# ---------------------------------------------------------------------------
# Exact Mesh Z-Slicing & Chaining (ported from rustcnc::mesh_slicer)
# ---------------------------------------------------------------------------
def slice_mesh_to_polylines_2d(
    mesh_triangles_mm: np.ndarray,
    z_plane_mm: float,
    masked_holes_xy_r_z: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    z_cut_mm: Optional[float] = None,
    merge_tol_mm: float = 0.03,
) -> List[Tuple[np.ndarray, bool]]:
    """Slice 3D triangles at ``Z = z_plane_mm`` and deterministically chain into 2D polylines.

    Returns list of ``(pts_xy (K, 2), is_closed)``. Closed loops terminate with ``pts[0]``.
    """
    tris = np.asarray(mesh_triangles_mm, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
        return []

    zv = tris[:, :, 2].copy()
    z_min = np.min(zv, axis=1)
    z_max = np.max(zv, axis=1)
    cross_mask = (z_min < z_plane_mm - 1e-7) & (z_max > z_plane_mm + 1e-7)
    if not np.any(cross_mask):
        return []

    ctris = tris[cross_mask]
    cz = zv[cross_mask]
    cz[np.abs(cz - z_plane_mm) <= 1e-8] += 1e-7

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
        return []

    ctris_v = ctris[valid]
    segs = np.hstack([ab_hits[valid, 0, :], ab_hits[valid, 1, :]])
    seg_len2 = (segs[:, 2] - segs[:, 0]) ** 2 + (segs[:, 3] - segs[:, 1]) ** 2
    keep_len = seg_len2 > 1e-10
    segs = segs[keep_len]
    ctris_v = ctris_v[keep_len]
    if len(segs) == 0:
        return []

    # Exclude triangles belonging to masked drilled/bored holes
    z_chk = z_plane_mm if z_cut_mm is None else float(z_cut_mm)
    if masked_holes_xy_r_z:
        mxs = 0.5 * (segs[:, 0] + segs[:, 2])
        mys = 0.5 * (segs[:, 1] + segs[:, 3])
        keep_m = np.ones(len(segs), dtype=bool)
        for cx, cy, mr, z_top_h in masked_holes_xy_r_z:
            if z_chk <= float(z_top_h) + 0.25:
                inside_h = ((mxs - float(cx)) ** 2 + (mys - float(cy)) ** 2) <= (float(mr) + 0.12) ** 2
                keep_m &= ~inside_h
        segs = segs[keep_m]
        ctris_v = ctris_v[keep_m]
        if len(segs) == 0:
            return []

    # Orient each segment consistently via (+Z x tri_normal) -> solid on RIGHT, air on LEFT
    e1 = ctris_v[:, 1] - ctris_v[:, 0]
    e2 = ctris_v[:, 2] - ctris_v[:, 0]
    nrm = np.cross(e1, e2)
    # tangent = (+Z x nrm) = (-nrm_y, +nrm_x)
    tang_x = -nrm[:, 1]
    tang_y = nrm[:, 0]
    seg_dx = segs[:, 2] - segs[:, 0]
    seg_dy = segs[:, 3] - segs[:, 1]
    flip = (seg_dx * tang_x + seg_dy * tang_y) < 0.0
    if np.any(flip):
        tmp = segs[flip].copy()
        segs[flip, 0:2] = tmp[:, 2:4]
        segs[flip, 2:4] = tmp[:, 0:2]

    # Spatial-hash deterministic chaining (mirrors mesh_slicer.rs)
    tol = max(1e-4, float(merge_tol_mm))
    tol_sq = tol * tol
    cell = tol

    def _cell(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (int(math.floor(pt[0] / cell)), int(math.floor(pt[1] / cell)))

    # Deduplicate overlapping segments
    mid_grid: Dict[Tuple[int, int], List[int]] = {}
    uniq_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for row in segs:
        pa = (float(row[0]), float(row[1]))
        pb = (float(row[2]), float(row[3]))
        mid = (0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]))
        cx, cy = _cell(mid)
        is_dup = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ei in mid_grid.get((cx + dx, cy + dy), ()):
                    ea, eb = uniq_segs[ei]
                    fwd = (pa[0] - ea[0]) ** 2 + (pa[1] - ea[1]) ** 2 <= tol_sq and (pb[0] - eb[0]) ** 2 + (pb[1] - eb[1]) ** 2 <= tol_sq
                    rev = (pa[0] - eb[0]) ** 2 + (pa[1] - eb[1]) ** 2 <= tol_sq and (pb[0] - ea[0]) ** 2 + (pb[1] - ea[1]) ** 2 <= tol_sq
                    if fwd or rev:
                        is_dup = True
                        break
                if is_dup:
                    break
            if is_dup:
                break
        if not is_dup:
            idx = len(uniq_segs)
            uniq_segs.append((pa, pb))
            mid_grid.setdefault((cx, cy), []).append(idx)

    if not uniq_segs:
        return []

    end_grid: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for idx, (pa, pb) in enumerate(uniq_segs):
        end_grid.setdefault(_cell(pa), []).append((idx, 0))
        end_grid.setdefault(_cell(pb), []).append((idx, 1))

    used = [False] * len(uniq_segs)

    def _find_match(target: Tuple[float, float]) -> Optional[Tuple[int, Tuple[float, float]]]:
        cx, cy = _cell(target)
        best: Optional[Tuple[float, int, Tuple[float, float]]] = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for s_idx, end_i in end_grid.get((cx + dx, cy + dy), ()):
                    if used[s_idx]:
                        continue
                    pair = uniq_segs[s_idx]
                    m_pt = pair[end_i]
                    o_pt = pair[1 - end_i]
                    d2 = (m_pt[0] - target[0]) ** 2 + (m_pt[1] - target[1]) ** 2
                    if d2 <= tol_sq:
                        if best is None or d2 < best[0] or (d2 == best[0] and s_idx < best[1]):
                            best = (d2, s_idx, o_pt)
        return None if best is None else (best[1], best[2])

    polylines: List[Tuple[np.ndarray, bool]] = []
    for s_i, (pa, pb) in enumerate(uniq_segs):
        if used[s_i]:
            continue
        used[s_i] = True
        chain: List[Tuple[float, float]] = [pa, pb]
        closed = False

        while True:
            tail = chain[-1]
            m = _find_match(tail)
            if m is None:
                break
            nxt_idx, nxt_pt = m
            used[nxt_idx] = True
            if (nxt_pt[0] - chain[0][0]) ** 2 + (nxt_pt[1] - chain[0][1]) ** 2 <= tol_sq and len(chain) >= 3:
                chain.append(chain[0])
                closed = True
                break
            if (nxt_pt[0] - tail[0]) ** 2 + (nxt_pt[1] - tail[1]) ** 2 > 1e-12:
                chain.append(nxt_pt)

        if not closed:
            prefix: List[Tuple[float, float]] = []
            while True:
                head = prefix[-1] if prefix else chain[0]
                m = _find_match(head)
                if m is None:
                    break
                prv_idx, prv_pt = m
                used[prv_idx] = True
                tail = chain[-1]
                if (prv_pt[0] - tail[0]) ** 2 + (prv_pt[1] - tail[1]) ** 2 <= tol_sq and (len(prefix) + len(chain)) >= 3:
                    prefix.append(tail)
                    closed = True
                    break
                if (prv_pt[0] - head[0]) ** 2 + (prv_pt[1] - head[1]) ** 2 > 1e-12:
                    prefix.append(prv_pt)
            if prefix:
                prefix.reverse()
                chain = prefix + chain

        if len(chain) >= 2:
            arr = np.asarray(chain, dtype=np.float64)
            if closed and len(arr) >= 4:
                arr[-1] = arr[0]
            polylines.append((arr, closed))

    return polylines


# ---------------------------------------------------------------------------
# Circular Arc Recognition + B-Rep Cylinder Snapping
# ---------------------------------------------------------------------------
def _fit_circle_kasa_centered(pts: np.ndarray) -> Optional[Tuple[Tuple[float, float], float, float]]:
    """Fit circle to ``pts (N, 2)`` via centered least squares -> ``(center, radius, max_radial_err)``."""
    if len(pts) < 3:
        return None
    m = np.mean(pts, axis=0)
    u = pts[:, 0] - m[0]
    v = pts[:, 1] - m[1]
    a_mat = np.column_stack([2.0 * u, 2.0 * v, np.ones(len(pts), dtype=np.float64)])
    b_vec = u * u + v * v
    try:
        sol, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    except np.linalg.LinAlgError:
        return None
    r2 = float(sol[2] + sol[0] * sol[0] + sol[1] * sol[1])
    if not math.isfinite(r2) or r2 <= 1e-8:
        return None
    cx = float(sol[0] + m[0])
    cy = float(sol[1] + m[1])
    r = math.sqrt(r2)
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(r)):
        return None
    errs = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
    return (cx, cy), r, float(np.max(errs))


def _dedup_polyline_verts(pts: np.ndarray, closed: bool, tol: float = 1e-5) -> np.ndarray:
    if len(pts) == 0:
        return pts
    keep: List[np.ndarray] = [pts[0]]
    for p in pts[1:]:
        if math.hypot(float(p[0] - keep[-1][0]), float(p[1] - keep[-1][1])) > tol:
            keep.append(p)
    if closed and len(keep) > 2:
        if math.hypot(float(keep[0][0] - keep[-1][0]), float(keep[0][1] - keep[-1][1])) <= tol:
            keep.pop()
    return np.vstack(keep) if keep else pts


def fit_line_arc_loop_2d(
    pts_xy: np.ndarray,
    closed: bool,
    *,
    brep_cylinders: Sequence[BRepCylinderWall] = (),
    z_plane_mm: Optional[float] = None,
    arc_fit_tol_mm: float = 0.02,
    line_tol_mm: float = 0.0015,
) -> ContourLoop2D:
    """Convert a 2D polyline into exact ``Line2D`` + ``Arc2D`` primitives.

    Preserves exact STEP B-Rep cylindrical arcs when available and recognizes
    faceted/mesh circular arcs via centered Kasa circle fitting with sagitta
    and straight-line protection.
    """
    arr = np.asarray(pts_xy, dtype=np.float64)
    if closed and len(arr) >= 2 and math.hypot(float(arr[0, 0] - arr[-1, 0]), float(arr[0, 1] - arr[-1, 1])) <= 0.03:
        arr = arr[:-1]
    # Collapse sub-0.025mm mesh-seam micro-slivers (caused by quad-diagonal z-plane intersections)
    pts = _dedup_polyline_verts(arr, closed=closed, tol=0.025)
    n = len(pts)
    if n < 2 or (closed and n < 3):
        return ContourLoop2D(segments=(), closed=closed)

    # Rotate closed ring to start at sharpest turning corner so no arc crosses the seam
    if closed and n >= 4:
        v_prev = pts - np.roll(pts, 1, axis=0)
        v_next = np.roll(pts, -1, axis=0) - pts
        l_prev = np.maximum(np.hypot(v_prev[:, 0], v_prev[:, 1]), 1e-12)
        l_next = np.maximum(np.hypot(v_next[:, 0], v_next[:, 1]), 1e-12)
        dots = (v_prev[:, 0] * v_next[:, 0] + v_prev[:, 1] * v_next[:, 1]) / (l_prev * l_next)
        turns = np.arccos(np.clip(dots, -1.0, 1.0))
        k0 = int(np.argmax(turns))
        if k0 > 0:
            pts = np.roll(pts, -k0, axis=0)

    pts_work = np.vstack([pts, pts[0:1]]) if closed else pts
    m_edges = n if closed else (n - 1)
    edge_vecs = np.diff(pts_work, axis=0)
    edge_lens = np.hypot(edge_vecs[:, 0], edge_vecs[:, 1])
    u_vecs = edge_vecs / np.maximum(edge_lens[:, None], 1e-12)

    # Compute vertex turning angles between consecutive edges
    vert_cross = np.zeros(m_edges + 1, dtype=np.float64)
    vert_ang = np.zeros(m_edges + 1, dtype=np.float64)
    for k in range(1, m_edges):
        vert_cross[k] = float(u_vecs[k - 1, 0] * u_vecs[k, 1] - u_vecs[k - 1, 1] * u_vecs[k, 0])
        vert_ang[k] = math.acos(max(-1.0, min(1.0, float(u_vecs[k - 1, 0] * u_vecs[k, 0] + u_vecs[k - 1, 1] * u_vecs[k, 1]))))

    # Whole-loop full circle fast check (when closed & no corners)
    if closed and n >= 8 and float(np.max(vert_ang[1:m_edges])) < math.radians(48.0):
        # Also verify wrap corner
        wrap_ang = math.acos(max(-1.0, min(1.0, float(u_vecs[-1, 0] * u_vecs[0, 0] + u_vecs[-1, 1] * u_vecs[0, 1]))))
        if wrap_ang < math.radians(48.0):
            c_fit = _fit_circle_kasa_centered(pts)
            if c_fit is not None:
                c_xy, rad, err = c_fit
                if err <= arc_fit_tol_mm and 0.35 <= rad <= 400.0:
                    area_ring = 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
                    cw_full = area_ring < 0.0
                    p0 = (float(pts[0, 0]), float(pts[0, 1]))
                    full_arc = Arc2D(start=p0, end=p0, center=c_xy, radius=rad, cw=cw_full, full_circle=True)
                    return ContourLoop2D(
                        segments=tuple(_stabilize_arc_for_post(sub_a) for sub_a in split_arc_minor(full_arc)),
                        closed=True,
                    )

    # Track assigned primitive spans over edge indices [0 .. m_edges - 1]
    assigned: List[Optional[Seg2D]] = [None] * m_edges
    span_end: List[int] = [0] * m_edges
    edge_claimed = [False] * m_edges

    # Pass 1: Exact STEP B-Rep cylindrical wall snapping
    if brep_cylinders:
        active_cyls: List[BRepCylinderWall] = []
        for cy in brep_cylinders:
            if z_plane_mm is not None and not (cy.z_min_mm - 0.15 <= z_plane_mm <= cy.z_max_mm + 0.15):
                continue
            if 0.35 <= cy.radius_mm <= 400.0:
                active_cyls.append(cy)

        for cy in active_cyls:
            cx, cy_y = cy.center_xy_mm
            r_c = cy.radius_mm
            tol_c = max(0.025, arc_fit_tol_mm)
            on_c = np.abs(np.hypot(pts_work[:, 0] - cx, pts_work[:, 1] - cy_y) - r_c) <= tol_c
            # Require contiguous runs of >= 3 edges (4 vertices) whose midpoints also lie on cylinder
            idx = 0
            while idx < m_edges:
                if edge_claimed[idx] or not (on_c[idx] and on_c[idx + 1]):
                    idx += 1
                    continue
                j = idx + 1
                while j < m_edges and not edge_claimed[j] and on_c[j + 1]:
                    if vert_ang[j] > math.radians(38.0):
                        break
                    j += 1
                if j - idx >= 3:
                    sub = pts_work[idx : j + 1]
                    mids = 0.5 * (sub[:-1] + sub[1:])
                    lens = edge_lens[idx:j]
                    exp_sag = np.maximum(0.0, r_c - np.sqrt(np.maximum(0.0, r_c * r_c - 0.25 * lens * lens)))
                    act_sag = np.abs(r_c - np.hypot(mids[:, 0] - cx, mids[:, 1] - cy_y))
                    cross_sum = float(np.sum(vert_cross[idx + 1 : j]))
                    if abs(cross_sum) > 1e-4 and float(np.max(np.abs(act_sag - exp_sag))) <= max(0.03, 1.5 * arc_fit_tol_mm):
                        cw_arc = cross_sum < 0.0
                        sw_est = abs(arc_signed_sweep(
                            (float(sub[0, 0]), float(sub[0, 1])),
                            (float(sub[-1, 0]), float(sub[-1, 1])),
                            (cx, cy_y),
                            cw_arc,
                        ))
                        tot_sag = r_c * (1.0 - math.cos(min(math.pi, 0.5 * sw_est)))
                        if sw_est >= math.radians(7.0) and tot_sag >= 0.02:
                            p_s = (float(sub[0, 0]), float(sub[0, 1]))
                            p_e = (float(sub[-1, 0]), float(sub[-1, 1]))
                            # Project endpoints cleanly onto exact radius while keeping chord continuity
                            # (Exact endpoints remain sub[0] / sub[-1] so chain stays watertight; center adjusts? No, keep vertex endpoints and check radius delta!)
                            r_s = _dist2(p_s, (cx, cy_y))
                            r_e = _dist2(p_e, (cx, cy_y))
                            if abs(r_s - r_e) <= 0.035:
                                # Re-center slightly only if endpoint radii differ slightly beyond 5e-4
                                c_use = (cx, cy_y)
                                r_use = 0.5 * (r_s + r_e)
                                if abs(r_s - r_e) > 5e-4:
                                    c_fit = _fit_circle_kasa_centered(sub)
                                    if c_fit is not None and c_fit[2] <= tol_c:
                                        c_use, r_use, _ = c_fit
                                        r_use = 0.5 * (_dist2(p_s, c_use) + _dist2(p_e, c_use))
                                assigned[idx] = Arc2D(start=p_s, end=p_e, center=c_use, radius=r_use, cw=cw_arc)
                                span_end[idx] = j
                                for k_e in range(idx, j):
                                    edge_claimed[k_e] = True
                                idx = j
                                continue
                idx += 1

    # Pass 2: Mark unmistakably long straight walls so circle fitting never steals a straight wall
    straight_edge = [False] * m_edges
    sig_lens = edge_lens[edge_lens >= 0.1]
    med_len = float(np.median(sig_lens)) if len(sig_lens) > 0 else 1.0
    for k in range(m_edges):
        if edge_claimed[k]:
            continue
        if edge_lens[k] > max(4.5, 3.5 * med_len):
            straight_edge[k] = True

    # Pass 3: General centered circle fit on remaining smooth curved edge chains
    i = 0
    while i < m_edges:
        if edge_claimed[i] or straight_edge[i]:
            i += 1
            continue
        best_arc: Optional[Tuple[int, Tuple[float, float], float, bool]] = None
        max_j = min(m_edges, i + 72)
        for j in range(i + 3, max_j + 1):
            if edge_claimed[j - 1] or straight_edge[j - 1]:
                break
            if j - 1 > i and vert_ang[j - 1] > math.radians(34.0):
                break
            sub = pts_work[i : j + 1]
            u_sub = u_vecs[i:j]
            lens = edge_lens[i:j]
            cross = u_sub[:-1, 0] * u_sub[1:, 1] - u_sub[:-1, 1] * u_sub[1:, 0]
            dots = np.clip(u_sub[:-1, 0] * u_sub[1:, 0] + u_sub[:-1, 1] * u_sub[1:, 1], -1.0, 1.0)
            angs = np.arccos(dots)
            if not (np.all(cross >= -1e-4) or np.all(cross <= 1e-4)):
                break
            cross_sum = float(np.sum(cross))
            if abs(cross_sum) < 1e-4:
                continue
            fit = _fit_circle_kasa_centered(sub)
            if fit is None:
                continue
            c_xy, rad, err = fit
            if err > arc_fit_tol_mm:
                if err > 4.0 * arc_fit_tol_mm:
                    break
                continue
            if not (0.35 <= rad <= 350.0):
                continue
            mids = 0.5 * (sub[:-1] + sub[1:])
            exp_sag = np.maximum(0.0, rad - np.sqrt(np.maximum(0.0, rad * rad - 0.25 * lens * lens)))
            act_sag = np.abs(rad - np.hypot(mids[:, 0] - c_xy[0], mids[:, 1] - c_xy[1]))
            sweep = float(np.sum(angs))
            tot_sag = rad * (1.0 - math.cos(min(math.pi, 0.5 * sweep)))
            if float(np.max(np.abs(act_sag - exp_sag))) <= max(0.025, 1.4 * arc_fit_tol_mm) and sweep >= math.radians(8.0) and tot_sag >= 0.02:
                best_arc = (j, c_xy, rad, cross_sum < 0.0)

        if best_arc is not None:
            j_end, c_xy, rad, cw_arc = best_arc
            p_s = (float(pts_work[i, 0]), float(pts_work[i, 1]))
            p_e = (float(pts_work[j_end, 0]), float(pts_work[j_end, 1]))
            assigned[i] = Arc2D(start=p_s, end=p_e, center=c_xy, radius=rad, cw=cw_arc)
            span_end[i] = j_end
            for k_e in range(i, j_end):
                edge_claimed[k_e] = True
            i = j_end
        else:
            i += 1

    # Pass 4: Assemble ordered segments, merging consecutive unclaimed collinear edges into Line2D
    segs: List[Seg2D] = []
    i = 0
    while i < m_edges:
        if assigned[i] is not None:
            seg_a = assigned[i]
            assert seg_a is not None
            if isinstance(seg_a, Arc2D):
                for sub_a in split_arc_minor(seg_a):
                    segs.append(_stabilize_arc_for_post(sub_a))
            else:
                segs.append(seg_a)
            i = span_end[i]
            continue

        # Merge unclaimed collinear edges [i .. j] without turning past corner fillets (> 1.5 deg)
        j = i + 1
        p0 = pts_work[i]
        u0 = u_vecs[i]
        cos_max_ang = math.cos(math.radians(1.5))
        while j < m_edges and not edge_claimed[j]:
            if vert_ang[j] > math.radians(1.5):
                break
            if float(u0[0] * u_vecs[j, 0] + u0[1] * u_vecs[j, 1]) < cos_max_ang:
                break
            p2 = pts_work[j + 1]
            v2 = p2 - p0
            l2 = float(math.hypot(float(v2[0]), float(v2[1])))
            if l2 <= 1e-7:
                j += 1
                continue
            sub_m = pts_work[i + 1 : j + 1]
            perp = np.abs((sub_m[:, 0] - p0[0]) * v2[1] - (sub_m[:, 1] - p0[1]) * v2[0]) / l2
            if float(np.max(perp)) <= line_tol_mm:
                j += 1
            else:
                break
        p_s = (float(pts_work[i, 0]), float(pts_work[i, 1]))
        p_e = (float(pts_work[j, 0]), float(pts_work[j, 1]))
        if _dist2(p_s, p_e) > MIN_SEG_LEN:
            segs.append(Line2D(start=p_s, end=p_e))
        i = j

    return ContourLoop2D(segments=tuple(segs), closed=closed)


# ---------------------------------------------------------------------------
# Analytical Line+Arc 2D Offsetting (ported from rustcnc::offset_planar_loop)
# ---------------------------------------------------------------------------
def _rotate_contour_segments(segs: Sequence[Seg2D], idx: int) -> List[Seg2D]:
    return list(segs[idx:]) + list(segs[:idx])


def _set_seg_start(seg: Seg2D, pt: Tuple[float, float]) -> Seg2D:
    if isinstance(seg, Line2D):
        return Line2D(start=pt, end=seg.end)
    return Arc2D(start=pt, end=seg.end, center=seg.center, radius=seg.radius, cw=seg.cw, full_circle=seg.full_circle)


def _set_seg_end(seg: Seg2D, pt: Tuple[float, float]) -> Seg2D:
    if isinstance(seg, Line2D):
        return Line2D(start=seg.start, end=pt)
    return Arc2D(start=seg.start, end=pt, center=seg.center, radius=seg.radius, cw=seg.cw, full_circle=seg.full_circle)


def _stabilize_arc_for_post(seg: Arc2D) -> Seg2D:
    """Ensure every emitted Arc2D is minor (<150 deg) and has exact equal endpoint radii."""
    chord = _dist2(seg.start, seg.end)
    if seg.radius < 0.12 or seg.radius > 400.0 or (not seg.full_circle and chord < 0.08):
        return Line2D(start=seg.start, end=seg.end)
    # Recompute exact center equidistant from start & end while keeping radius as close as possible
    mx = 0.5 * (seg.start[0] + seg.end[0])
    my = 0.5 * (seg.start[1] + seg.end[1])
    dx = seg.end[0] - seg.start[0]
    dy = seg.end[1] - seg.start[1]
    half_c = 0.5 * math.hypot(dx, dy)
    if half_c <= 1e-6:
        return Line2D(start=seg.start, end=seg.end)
    r_use = max(seg.radius, half_c + 1e-6)
    h = math.sqrt(max(0.0, r_use * r_use - half_c * half_c))
    # Normal direction from midpoint to center
    nx, ny = -dy / (2.0 * half_c), dx / (2.0 * half_c)
    c1 = (mx + h * nx, my + h * ny)
    c2 = (mx - h * nx, my - h * ny)
    c_new = c1 if _dist2(c1, seg.center) <= _dist2(c2, seg.center) else c2
    return Arc2D(start=seg.start, end=seg.end, center=c_new, radius=r_use, cw=seg.cw, full_circle=False)


def offset_contour_loop_2d(
    loop: ContourLoop2D,
    offset_left_mm: float,
    *,
    slice_segs_ab: Optional[np.ndarray] = None,
    min_wall_clearance_mm: Optional[float] = None,
) -> Optional[ContourLoop2D]:
    """Offset a ``ContourLoop2D`` to the LEFT of travel by ``offset_left_mm``.

    For climb-milled exterior contours (CW) or interior pockets (CCW), the air side
    is strictly on the LEFT of travel, so ``offset_left_mm = +r_fin`` shifts the
    cutter outward from exterior walls and inward from pocket walls, inserting
    exact rolling-ball ``Arc2D`` corners around convex vertices and trimming
    line/arc intersections at concave corners.

    Returns ``None`` if the loop collapses or a global bottleneck causes a gouge.
    """
    if not loop.segments:
        return None
    if abs(offset_left_mm) <= EPS_DIST:
        return loop

    orig_area = contour_signed_area(loop) if loop.closed else 0.0

    # Fast path for single full-circle contour
    if loop.closed and len(loop.segments) == 1 and isinstance(loop.segments[0], Arc2D) and loop.segments[0].full_circle:
        a0 = loop.segments[0]
        new_r = (a0.radius + offset_left_mm) if a0.cw else (a0.radius - offset_left_mm)
        if new_r <= 0.05:
            return None
        ux, uy = _normalize2((a0.start[0] - a0.center[0], a0.start[1] - a0.center[1]))
        p_new = (a0.center[0] + ux * new_r, a0.center[1] + uy * new_r)
        split_segs: List[Seg2D] = []
        for sub in split_arc_minor(Arc2D(start=p_new, end=p_new, center=a0.center, radius=new_r, cw=a0.cw, full_circle=True)):
            split_segs.append(_stabilize_arc_for_post(sub))
        return ContourLoop2D(segments=tuple(split_segs), closed=True)

    # 1. Offset each segment individually along its left normal
    raw: List[Tuple[Seg2D, Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = []
    for s in loop.segments:
        if isinstance(s, Line2D):
            t = s.start_tangent()
            if t == (0.0, 0.0):
                continue
            n_left = (-t[1], t[0])
            p0 = (s.start[0] + n_left[0] * offset_left_mm, s.start[1] + n_left[1] * offset_left_mm)
            p1 = (s.end[0] + n_left[0] * offset_left_mm, s.end[1] + n_left[1] * offset_left_mm)
            raw.append((Line2D(start=p0, end=p1), s.end, t, t))
        else:
            new_r = (s.radius + offset_left_mm) if s.cw else (s.radius - offset_left_mm)
            if new_r <= 0.05:
                continue
            u0 = _normalize2((s.start[0] - s.center[0], s.start[1] - s.center[1]))
            u1 = _normalize2((s.end[0] - s.center[0], s.end[1] - s.center[1]))
            p0 = (s.center[0] + u0[0] * new_r, s.center[1] + u0[1] * new_r)
            p1 = p0 if s.full_circle else (s.center[0] + u1[0] * new_r, s.center[1] + u1[1] * new_r)
            raw.append((
                Arc2D(start=p0, end=p1, center=s.center, radius=new_r, cw=s.cw, full_circle=s.full_circle),
                s.end,
                s.end_tangent(),
                s.start_tangent(),
            ))

    if not raw:
        return None

    # 2. Iteratively join adjacent segments & prune collapsed/inverted segments
    active = list(raw)
    final_segs: Optional[List[Seg2D]] = None
    for _pass in range(32):
        n = len(active)
        if n == 0:
            return None
        if n == 1:
            s_only = active[0][0]
            if isinstance(s_only, Arc2D):
                final_segs = [_stabilize_arc_for_post(sub) for sub in split_arc_minor(s_only)]
            else:
                final_segs = [s_only]
            break

        pairs = n if loop.closed else (n - 1)
        corners: List[Optional[Seg2D]] = [None] * pairs
        snap_starts: List[Optional[Tuple[float, float]]] = [None] * pairs
        hits: List[Optional[Tuple[float, float]]] = [None] * pairs

        for i in range(pairs):
            j = (i + 1) % n
            s_prev = active[i][0]
            s_next = active[j][0]
            gap = _dist2(s_prev.end, s_next.start)
            if gap <= 1e-6:
                snap_starts[i] = s_prev.end
                continue
            cross = _cross2(active[i][2], active[j][3])
            if cross * offset_left_mm < -1e-7:
                # Convex corner relative to air side: exact rolling-ball arc
                v_orig = active[i][1]
                r_roll = abs(offset_left_mm)
                cw_roll = offset_left_mm > 0.0
                corners[i] = Arc2D(start=s_prev.end, end=s_next.start, center=v_orig, radius=r_roll, cw=cw_roll)
            else:
                hit = intersect_segments_extend(s_prev, s_next)
                if hit is not None:
                    hits[i] = hit
                else:
                    corners[i] = Line2D(start=s_prev.end, end=s_next.start)

        for i in range(pairs):
            j = (i + 1) % n
            if snap_starts[i] is not None:
                active[j] = (_set_seg_start(active[j][0], snap_starts[i]), active[j][1], active[j][2], active[j][3])  # type: ignore[arg-type]
            elif hits[i] is not None:
                h_pt = hits[i]
                assert h_pt is not None
                active[i] = (_set_seg_end(active[i][0], h_pt), active[i][1], active[i][2], active[i][3])
                active[j] = (_set_seg_start(active[j][0], h_pt), active[j][1], active[j][2], active[j][3])

        # Drop inverted lines or zero-length segments
        keep: List[bool] = []
        trimmed = False
        for seg_cur, _, _, orig_st_t in active:
            if isinstance(seg_cur, Line2D):
                dx = seg_cur.end[0] - seg_cur.start[0]
                dy = seg_cur.end[1] - seg_cur.start[1]
                ln = math.hypot(dx, dy)
                valid = ln > 1e-5 and (dx * orig_st_t[0] + dy * orig_st_t[1]) > 0.0
            else:
                valid = seg_cur.length() > 1e-5
            keep.append(valid)
            if not valid:
                trimmed = True

        if trimmed:
            active = [item for item, k_ok in zip(active, keep) if k_ok]
            continue

        assembled: List[Seg2D] = []
        for i in range(n):
            seg_i = active[i][0]
            if seg_i.length() > MIN_SEG_LEN:
                if isinstance(seg_i, Arc2D):
                    for sub in split_arc_minor(seg_i):
                        assembled.append(_stabilize_arc_for_post(sub))
                else:
                    assembled.append(seg_i)
            if i < len(corners) and corners[i] is not None:
                c_seg = corners[i]
                assert c_seg is not None
                if c_seg.length() > MIN_SEG_LEN:
                    if isinstance(c_seg, Arc2D):
                        for sub in split_arc_minor(c_seg):
                            assembled.append(_stabilize_arc_for_post(sub))
                    else:
                        assembled.append(c_seg)
        final_segs = assembled
        break

    if not final_segs:
        return None

    # Snap consecutive endpoints strictly contiguous and absorb tiny (<0.04mm) tangent-bridge lines
    cleaned: List[Seg2D] = []
    for seg_c in final_segs:
        if isinstance(seg_c, Line2D) and seg_c.length() < 0.04 and cleaned:
            continue
        if cleaned:
            prev_end = cleaned[-1].end
            if _dist2(prev_end, seg_c.start) > 1e-9:
                if isinstance(cleaned[-1], Arc2D) and isinstance(seg_c, Line2D):
                    seg_c = _set_seg_start(seg_c, prev_end)
                elif isinstance(cleaned[-1], Line2D):
                    cleaned[-1] = _set_seg_end(cleaned[-1], seg_c.start)
                else:
                    seg_c = _set_seg_start(seg_c, prev_end)
        if isinstance(seg_c, Arc2D):
            seg_c = _stabilize_arc_for_post(seg_c)
        if seg_c.length() > MIN_SEG_LEN:
            cleaned.append(seg_c)
    if loop.closed and len(cleaned) >= 2:
        if _dist2(cleaned[-1].end, cleaned[0].start) > 1e-9:
            if isinstance(cleaned[-1], Line2D):
                cleaned[-1] = _set_seg_end(cleaned[-1], cleaned[0].start)
            else:
                cleaned[-1] = _set_seg_end(cleaned[-1], cleaned[0].start)
                if isinstance(cleaned[-1], Arc2D):
                    cleaned[-1] = _stabilize_arc_for_post(cleaned[-1])

    if not cleaned:
        return None

    out_loop = ContourLoop2D(segments=tuple(cleaned), closed=loop.closed)
    if loop.closed and abs(orig_area) > EPS_ZERO:
        new_area = contour_signed_area(out_loop)
        if new_area * orig_area <= 0.0:
            return None

    # 3. Global gouge check against slice segments (protects against non-adjacent self-intersection)
    if slice_segs_ab is not None and len(slice_segs_ab) > 0 and min_wall_clearance_mm is not None:
        pts_chk = sample_contour_loop_points(out_loop, max_step_mm=0.16)
        if len(pts_chk) > 0:
            a = slice_segs_ab[:, 0:2]
            ab = slice_segs_ab[:, 2:4] - a
            len2 = np.maximum(np.sum(ab * ab, axis=1), 1e-18)
            min_d = float("inf")
            for i0 in range(0, len(pts_chk), 128):
                p = pts_chk[i0 : min(len(pts_chk), i0 + 128)]
                diff = p[:, None, :] - a[None, :, :]
                t = np.clip(np.sum(diff * ab[None, :, :], axis=2) / len2[None, :], 0.0, 1.0)
                proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
                d2 = np.sum((p[:, None, :] - proj) ** 2, axis=2)
                min_d = min(min_d, float(math.sqrt(max(0.0, float(np.min(d2))))))
                if min_d < min_wall_clearance_mm:
                    return None

    return out_loop


def sample_contour_loop_points(loop: ContourLoop2D, max_step_mm: float = 0.25) -> np.ndarray:
    """Sample dense 2D points ``(M, 2)`` along all segments of ``loop``."""
    if not loop.segments:
        return np.zeros((0, 2), dtype=np.float64)
    chunks: List[np.ndarray] = []
    for idx, seg in enumerate(loop.segments):
        if isinstance(seg, Arc2D):
            pts = sample_arc_points(seg, max_chord_err_mm=0.008, max_step_mm=max_step_mm)
        else:
            ln = seg.length()
            n_sub = max(1, int(math.ceil(ln / max(max_step_mm, 0.05))))
            u = np.linspace(0.0, 1.0, n_sub + 1)
            pts = np.column_stack(
                [
                    seg.start[0] + u * (seg.end[0] - seg.start[0]),
                    seg.start[1] + u * (seg.end[1] - seg.start[1]),
                ]
            )
        chunks.append(pts if idx == 0 else pts[1:])
    return np.vstack(chunks)


def rotate_contour_loop_nearest(
    loop: ContourLoop2D,
    cur_xy: Tuple[float, float],
) -> ContourLoop2D:
    """Rotate a closed ``ContourLoop2D`` to start at a segment boundary nearest ``cur_xy``."""
    if not loop.closed or len(loop.segments) <= 1:
        return loop
    # Prefer starting on a Line2D or long Arc2D so lead-in/lead-out avoids micro-segments
    best_i = 0
    best_score = float("inf")
    for idx, seg in enumerate(loop.segments):
        d = _dist2(seg.start, cur_xy)
        pen = 0.0 if (isinstance(seg, Line2D) and seg.length() >= 1.0) else (2.5 if seg.length() >= 0.6 else 8.0)
        if d + pen < best_score:
            best_score = d + pen
            best_i = idx
    if best_i == 0:
        return loop
    return ContourLoop2D(segments=tuple(_rotate_contour_segments(loop.segments, best_i)), closed=True)


def compute_arc_leads_2d(
    loop: ContourLoop2D,
    cutter_radius_mm: float,
    point_safe_fn,
) -> Optional[Tuple[Arc2D, Optional[Arc2D]]]:
    """Compute tangential quarter-circle ``Arc2D`` lead-in and lead-out on left/air side.

    ``point_safe_fn(x, y) -> bool`` checks wall, dexel, and holder clearance.
    """
    if not loop.closed or not loop.segments:
        return None
    s0_seg = loop.segments[0]
    s_end_seg = loop.segments[-1]
    p_entry = s0_seg.start
    t_in = s0_seg.start_tangent()
    p_exit = s_end_seg.end
    t_out = s_end_seg.end_tangent()
    if t_in == (0.0, 0.0) or t_out == (0.0, 0.0):
        return None

    r_arc = min(0.42 * cutter_radius_mm, 1.25)
    if r_arc < 0.18:
        return None

    # Air side is on the LEFT of travel: n_left = (-ty, tx)
    nx_in, ny_in = -t_in[1], t_in[0]
    c_in = (p_entry[0] + r_arc * nx_in, p_entry[1] + r_arc * ny_in)
    p_lead_start = (c_in[0] - r_arc * t_in[0], c_in[1] - r_arc * t_in[1])
    # Moving from p_lead_start to p_entry along circle centered at c_in (left of entry) is CCW (cw=False)
    lead_in_arc = Arc2D(start=p_lead_start, end=p_entry, center=c_in, radius=r_arc, cw=False)
    for k in range(5):
        pt = eval_arc_point(lead_in_arc, k / 4.0)
        if not point_safe_fn(pt[0], pt[1]):
            return None

    nx_out, ny_out = -t_out[1], t_out[0]
    c_out = (p_exit[0] + r_arc * nx_out, p_exit[1] + r_arc * ny_out)
    p_lead_end = (c_out[0] + r_arc * t_out[0], c_out[1] + r_arc * t_out[1])
    lead_out_arc: Optional[Arc2D] = Arc2D(start=p_exit, end=p_lead_end, center=c_out, radius=r_arc, cw=False)
    for k in range(1, 5):
        pt = eval_arc_point(lead_out_arc, k / 4.0)
        if not point_safe_fn(pt[0], pt[1]):
            lead_out_arc = None
            break

    return lead_in_arc, lead_out_arc


__all__ = [
    "Arc2D",
    "BRepCylinderWall",
    "ContourLoop2D",
    "Line2D",
    "Seg2D",
    "arc_signed_sweep",
    "compute_arc_leads_2d",
    "contour_signed_area",
    "eval_arc_point",
    "fit_line_arc_loop_2d",
    "intersect_segments_extend",
    "offset_contour_loop_2d",
    "rotate_contour_loop_nearest",
    "sample_arc_points",
    "sample_contour_loop_points",
    "slice_mesh_to_polylines_2d",
    "split_arc_minor",
]
