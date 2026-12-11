# SPDX-License-Identifier: MIT
"""Unified mechanistic Kienzle cutting physics, constraint evaluation, and engagement optimizer.

Clean-room Python port of the unified machining mechanics model in
``feeds_and_speeds_app`` so that both Native/Naive CAM baselines and DiffCAM
trajectories share the same physical truth:
  1. Mechanistic helical-quadrature Kienzle cutting forces (``kc(h) = kc1.1 * h^-mc * w + ke``).
  2. 3-segment Euler-Bernoulli stepped-beam deflection, torsional shaft yield, and L/D chatter/critical RPM.
  3. Piecewise spindle power and torque curves with continuous duty derating.
  4. Hard rubbing-floor minimum chip thickness, gullet chip ceiling, circular-arc compensation,
     thermal surface speed ceiling with HSM arc-of-contact boost, Taylor tool life, and Ra roughness.
  5. Global ``(RPM, fz)`` fixed-cut solver, per-segment ``[v_min, v_max]`` feed band solver,
     and 2D ``(DOC, WOC)`` strategy/goal engagement optimizer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from cam.feeds_and_speeds import (
    CutterGeometrySpec,
    MachineEnvelopeSpec,
    MachineProfile,
    available_spindle_power_kw,
    available_spindle_torque_nm,
)

TWO_PI: float = 2.0 * math.pi


class MillingStrategy:
    ADAPTIVE_HSM = "adaptive_hsm"
    SIDE_CONTOUR = "side_contour"
    FULL_SLOT = "full_slot"
    FACING = "facing"
    FINISHING = "finishing"
    RAMP_HELICAL = "ramp_helical"
    THREAD_MILLING = "thread_milling"
    CHAMFERING = "chamfering"


class OptimizationGoal:
    MAX_MRR = "max_mrr"
    BALANCED = "balanced"
    GENTLE = "gentle"
    SURFACE_FINISH = "surface_finish"


ALL_GOALS: Tuple[str, ...] = (
    OptimizationGoal.MAX_MRR,
    OptimizationGoal.BALANCED,
    OptimizationGoal.GENTLE,
    OptimizationGoal.SURFACE_FINISH,
)


@dataclass(frozen=True)
class KienzleMaterialSpec:
    """ISO 513 machinability, Kienzle force, and Taylor tool-life constants."""

    id: str
    name: str
    iso_group: str
    hardness_hb: float
    kc11: float
    mc: float
    kr_ratio: float
    ka_ratio: float
    ke_edge: float
    base_vc_carbide: float
    base_vc_hss: float
    base_fz_carbide_ref: float
    base_fz_hss_ref: float
    taylor_n: float
    taylor_ref_life_min: float = 45.0
    work_hardening: bool = False
    flood_shock_risk_carbide: bool = False


KIENZLE_MATERIALS: Dict[str, KienzleMaterialSpec] = {
    "al_6061_t6": KienzleMaterialSpec(
        id="al_6061_t6",
        name="6061-T6 Aluminum",
        iso_group="N",
        hardness_hb=95.0,
        kc11=700.0,
        mc=0.23,
        kr_ratio=0.38,
        ka_ratio=0.22,
        ke_edge=12.0,
        base_vc_carbide=300.0,
        base_vc_hss=120.0,
        base_fz_carbide_ref=0.100,
        base_fz_hss_ref=0.080,
        taylor_n=0.38,
        taylor_ref_life_min=90.0,
    ),
    "al_7075_t6": KienzleMaterialSpec(
        id="al_7075_t6",
        name="7075-T6 Aluminum",
        iso_group="N",
        hardness_hb=150.0,
        kc11=790.0,
        mc=0.24,
        kr_ratio=0.40,
        ka_ratio=0.22,
        ke_edge=14.0,
        base_vc_carbide=270.0,
        base_vc_hss=105.0,
        base_fz_carbide_ref=0.095,
        base_fz_hss_ref=0.075,
        taylor_n=0.36,
        taylor_ref_life_min=80.0,
    ),
    "brass_c360": KienzleMaterialSpec(
        id="brass_c360",
        name="C360 Free-Machining Brass",
        iso_group="N",
        hardness_hb=120.0,
        kc11=720.0,
        mc=0.22,
        kr_ratio=0.35,
        ka_ratio=0.20,
        ke_edge=10.0,
        base_vc_carbide=260.0,
        base_vc_hss=100.0,
        base_fz_carbide_ref=0.095,
        base_fz_hss_ref=0.075,
        taylor_n=0.35,
        taylor_ref_life_min=90.0,
    ),
    "delrin_pom": KienzleMaterialSpec(
        id="delrin_pom",
        name="Delrin / Acetal (POM)",
        iso_group="O",
        hardness_hb=20.0,
        kc11=260.0,
        mc=0.20,
        kr_ratio=0.32,
        ka_ratio=0.18,
        ke_edge=6.0,
        base_vc_carbide=280.0,
        base_vc_hss=180.0,
        base_fz_carbide_ref=0.120,
        base_fz_hss_ref=0.100,
        taylor_n=0.42,
        taylor_ref_life_min=120.0,
    ),
    "steel_1018": KienzleMaterialSpec(
        id="steel_1018",
        name="1018 Low-Carbon Steel",
        iso_group="P",
        hardness_hb=130.0,
        kc11=1550.0,
        mc=0.25,
        kr_ratio=0.52,
        ka_ratio=0.28,
        ke_edge=22.0,
        base_vc_carbide=135.0,
        base_vc_hss=35.0,
        base_fz_carbide_ref=0.075,
        base_fz_hss_ref=0.050,
        taylor_n=0.25,
        taylor_ref_life_min=45.0,
        flood_shock_risk_carbide=True,
    ),
    "steel_4140": KienzleMaterialSpec(
        id="steel_4140",
        name="4140 Alloy Steel (28 HRC)",
        iso_group="P",
        hardness_hb=295.0,
        kc11=2250.0,
        mc=0.26,
        kr_ratio=0.60,
        ka_ratio=0.32,
        ke_edge=32.0,
        base_vc_carbide=78.0,
        base_vc_hss=16.0,
        base_fz_carbide_ref=0.055,
        base_fz_hss_ref=0.032,
        taylor_n=0.20,
        taylor_ref_life_min=35.0,
        flood_shock_risk_carbide=True,
    ),
    "ss_304": KienzleMaterialSpec(
        id="ss_304",
        name="304 Austenitic Stainless",
        iso_group="M",
        hardness_hb=200.0,
        kc11=2150.0,
        mc=0.26,
        kr_ratio=0.62,
        ka_ratio=0.32,
        ke_edge=34.0,
        base_vc_carbide=72.0,
        base_vc_hss=16.0,
        base_fz_carbide_ref=0.055,
        base_fz_hss_ref=0.034,
        taylor_n=0.19,
        taylor_ref_life_min=35.0,
        work_hardening=True,
    ),
    "ti_6al4v": KienzleMaterialSpec(
        id="ti_6al4v",
        name="Ti-6Al-4V (Grade 5 Titanium)",
        iso_group="S",
        hardness_hb=330.0,
        kc11=1650.0,
        mc=0.24,
        kr_ratio=0.65,
        ka_ratio=0.35,
        ke_edge=32.0,
        base_vc_carbide=48.0,
        base_vc_hss=10.0,
        base_fz_carbide_ref=0.052,
        base_fz_hss_ref=0.028,
        taylor_n=0.16,
        taylor_ref_life_min=30.0,
        work_hardening=True,
    ),
}


@dataclass(frozen=True)
class _ToolSubstratePhysics:
    modulus_mpa: float
    torsional_allowable_mpa: float
    edge_radius_mm: float
    speed_factor: float
    feed_factor: float
    is_carbide: bool
    is_coated: bool


_TOOL_SUBSTRATES: Dict[str, _ToolSubstratePhysics] = {
    "carbide_coated": _ToolSubstratePhysics(600000.0, 1450.0, 0.010, 1.0, 1.0, True, True),
    "carbide_uncoated": _ToolSubstratePhysics(600000.0, 1450.0, 0.008, 1.0, 1.0, True, False),
    "cobalt_m42": _ToolSubstratePhysics(215000.0, 720.0, 0.014, 1.15, 1.02, False, False),
    "hss_m2": _ToolSubstratePhysics(210000.0, 620.0, 0.015, 1.0, 1.0, False, False),
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _normalize_entity_type(entity_type: str) -> str:
    et = (entity_type or "flat end mill").strip().lower()
    if "ball" in et:
        return "ball_nose"
    if "bull" in et or "radius" in et:
        return "bull_nose"
    if "face" in et:
        return "face_mill"
    if "chamfer" in et or "countersink" in et:
        return "chamfer_mill"
    if "thread" in et:
        return "thread_mill"
    if "corner" in et and "round" in et:
        return "corner_rounding"
    return "flat_end_mill"


def _tool_type_params(entity_type: str, lead_angle_deg: Optional[float] = None) -> Tuple[str, float, float, float]:
    norm = _normalize_entity_type(entity_type)
    if norm == "bull_nose":
        return norm, 1.00, 1.05, 90.0 if lead_angle_deg is None else lead_angle_deg
    if norm == "ball_nose":
        return norm, 0.90, 0.85, 90.0 if lead_angle_deg is None else lead_angle_deg
    if norm == "face_mill":
        return norm, 1.10, 1.15, 45.0 if lead_angle_deg is None else lead_angle_deg
    if norm == "chamfer_mill":
        return norm, 0.95, 0.85, 45.0 if lead_angle_deg is None else lead_angle_deg
    if norm == "thread_mill":
        return norm, 0.90, 0.70, 90.0 if lead_angle_deg is None else lead_angle_deg
    if norm == "corner_rounding":
        return norm, 0.95, 0.85, 90.0 if lead_angle_deg is None else lead_angle_deg
    return norm, 1.00, 1.00, 90.0 if lead_angle_deg is None else lead_angle_deg


def _coating_speed_multiplier(is_coated: bool, iso_group: str) -> float:
    if not is_coated:
        return 1.0
    if iso_group in ("P", "K", "H"):
        return 1.35
    if iso_group in ("M", "S"):
        return 1.25
    if iso_group == "N":
        return 1.20
    return 1.15


def _coolant_speed_multiplier(coolant: str, iso_group: str, is_carbide: bool) -> float:
    c = (coolant or "flood").strip().lower()
    if iso_group == "H" and is_carbide and c in ("flood", "through_spindle"):
        return 0.85
    if c == "dry":
        return 0.85 if iso_group == "N" else (0.78 if iso_group in ("M", "S") else 0.95)
    if c == "air_blast":
        if iso_group in ("H", "K", "O"):
            return 1.05
        if iso_group == "N":
            return 0.98
        if iso_group in ("M", "S"):
            return 0.85
        return 1.02
    # Default: flood
    if iso_group in ("M", "S"):
        return 1.15
    if iso_group == "N":
        return 1.12
    if iso_group == "P":
        return 1.05
    return 1.00


def resolve_goal_for_aggressiveness(
    aggressiveness: float,
    explicit_goal: Optional[str] = None,
) -> str:
    if explicit_goal and explicit_goal in ALL_GOALS:
        return explicit_goal
    if aggressiveness <= 0.80:
        return OptimizationGoal.GENTLE
    if aggressiveness >= 1.18:
        return OptimizationGoal.MAX_MRR
    return OptimizationGoal.BALANCED


def strategy_and_goal_for_op_kind(
    op_kind: str,
    aggressiveness: float = 1.0,
    explicit_goal: Optional[str] = None,
) -> Tuple[str, str]:
    ok = (op_kind or "").strip().lower()
    if "finish" in ok and "rest" not in ok:
        strat = MillingStrategy.FINISHING
        default_goal = OptimizationGoal.SURFACE_FINISH
    elif "face" in ok or "facing" in ok:
        strat = MillingStrategy.FACING
        default_goal = OptimizationGoal.BALANCED
    elif "chamfer" in ok:
        strat = MillingStrategy.CHAMFERING
        default_goal = OptimizationGoal.BALANCED
    elif "thread" in ok:
        strat = MillingStrategy.THREAD_MILLING
        default_goal = OptimizationGoal.GENTLE
    elif "helical" in ok or "bore" in ok:
        strat = MillingStrategy.RAMP_HELICAL
        default_goal = OptimizationGoal.BALANCED
    elif "contour" in ok:
        strat = MillingStrategy.SIDE_CONTOUR
        default_goal = OptimizationGoal.BALANCED
    else:
        strat = MillingStrategy.ADAPTIVE_HSM
        default_goal = resolve_goal_for_aggressiveness(aggressiveness)
    if explicit_goal and explicit_goal in ALL_GOALS:
        return strat, explicit_goal
    return strat, resolve_goal_for_aggressiveness(aggressiveness, default_goal)


# ---------------------------------------------------------------------------
# Pure geometric & tool-life helpers
# ---------------------------------------------------------------------------
def effective_diameter_mm(
    cutter: CutterGeometrySpec,
    doc_mm: float,
    entity_type: str = "flat end mill",
    lead_angle_deg: Optional[float] = None,
) -> float:
    norm, _, _, lead = _tool_type_params(entity_type, lead_angle_deg)
    d = max(0.05, float(cutter.diameter_mm))
    z = max(0.0, float(doc_mm))
    r = _clamp(float(cutter.corner_radius_mm), 0.0, 0.5 * d)
    if norm == "corner_rounding":
        return d + r
    if norm == "chamfer_mill":
        half_rad = math.radians(_clamp(90.0 - lead, 1.0, 85.0))
        return max(0.1, d + 2.0 * z * math.tan(half_rad))
    if norm == "ball_nose":
        r_ball = 0.5 * d
        if z <= 0.0:
            return 0.1 * d
        if z >= r_ball:
            return d
        return max(0.1, 2.0 * math.sqrt(max(0.0, 2.0 * r_ball * z - z * z)))
    if norm == "bull_nose":
        if r > 1e-6 and z < r:
            chord = 2.0 * math.sqrt(max(0.0, 2.0 * r * z - z * z))
            return max(0.1, _clamp(d - 2.0 * r + chord, 0.1, d))
        return d
    if norm == "face_mill" and 5.0 < lead < 89.0:
        flare = 2.0 * z * math.tan(math.radians(90.0 - lead))
        return max(d, d + 0.5 * flare)
    return d


def engagement_angle_rad(d_eff_mm: float, woc_mm: float) -> float:
    if d_eff_mm <= 1e-9 or woc_mm <= 0.0:
        return 0.0
    if woc_mm >= d_eff_mm:
        return math.pi
    cos_phi = _clamp(1.0 - 2.0 * woc_mm / d_eff_mm, -1.0, 1.0)
    return math.acos(cos_phi)


def radial_thinning_factor(d_eff_mm: float, woc_mm: float) -> float:
    if d_eff_mm <= 1e-9 or woc_mm <= 0.0 or 2.0 * woc_mm >= d_eff_mm:
        return 1.0
    term = 1.0 - 2.0 * woc_mm / d_eff_mm
    sin_phi = math.sqrt(max(1e-9, 1.0 - term * term))
    return _clamp(1.0 / sin_phi, 1.0, 3.0)


def axial_thinning_factor(
    cutter: CutterGeometrySpec,
    doc_mm: float,
    entity_type: str = "flat end mill",
    lead_angle_deg: Optional[float] = None,
) -> float:
    norm, _, _, lead = _tool_type_params(entity_type, lead_angle_deg)
    if norm == "corner_rounding":
        return 1.0
    z = max(1e-6, float(doc_mm))
    r = (
        0.5 * float(cutter.diameter_mm)
        if norm == "ball_nose"
        else _clamp(float(cutter.corner_radius_mm), 0.0, 0.5 * float(cutter.diameter_mm))
    )
    if r > 1e-6 and z < r:
        term = 1.0 - z / r
        sin_kappa = math.sqrt(max(1e-9, 1.0 - term * term))
        return _clamp(1.0 / sin_kappa, 1.0, 5.0)
    if 5.0 < lead < 89.5:
        sin_lead = math.sin(math.radians(lead))
        return _clamp(1.0 / max(0.15, sin_lead), 1.0, 5.0)
    return 1.0


def circle_comp_factor(
    tool_dia_mm: float,
    arc_dia_mm: Optional[float] = None,
    is_external: bool = False,
) -> float:
    if arc_dia_mm is None or arc_dia_mm <= 0.0:
        return 1.0
    if is_external:
        return _clamp(1.0 + tool_dia_mm / arc_dia_mm, 1.0, 2.5)
    if arc_dia_mm <= tool_dia_mm:
        return 0.1
    return _clamp(1.0 - tool_dia_mm / arc_dia_mm, 0.1, 1.0)


def minimum_chip_thickness_mm(
    tool_material_id: str,
    stock_material_id: str,
) -> float:
    sub = _TOOL_SUBSTRATES.get(tool_material_id, _TOOL_SUBSTRATES["carbide_coated"])
    mat = KIENZLE_MATERIALS.get(stock_material_id, KIENZLE_MATERIALS["al_6061_t6"])
    wh_boost = 1.35 if mat.work_hardening else 1.0
    return _clamp(0.25 * sub.edge_radius_mm * wh_boost, 0.002, 0.030)


def baseline_vc_m_per_min(
    material: KienzleMaterialSpec,
    tool_material_id: str,
    entity_type: str = "flat end mill",
    coolant: str = "flood",
) -> float:
    sub = _TOOL_SUBSTRATES.get(tool_material_id, _TOOL_SUBSTRATES["carbide_coated"])
    _, spd_mult, _, _ = _tool_type_params(entity_type)
    base_mat_vc = material.base_vc_carbide if sub.is_carbide else material.base_vc_hss
    coat_mult = _coating_speed_multiplier(sub.is_coated, material.iso_group)
    cool_mult = _coolant_speed_multiplier(coolant, material.iso_group, sub.is_carbide)
    return base_mat_vc * spd_mult * sub.speed_factor * coat_mult * cool_mult


def hsm_speed_boost(d_eff_mm: float, woc_mm: float, enabled: bool) -> float:
    if not enabled or d_eff_mm <= 1e-9 or woc_mm <= 0.0:
        return 1.0
    phi = engagement_angle_rad(d_eff_mm, woc_mm)
    if phi >= 0.5 * math.pi:
        return 1.0
    return _clamp(math.sqrt(math.pi / max(0.18, phi)), 1.0, 2.2)


def baseline_fz_mm(
    material: KienzleMaterialSpec,
    tool_material_id: str,
    cutter: CutterGeometrySpec,
    entity_type: str = "flat end mill",
) -> float:
    sub = _TOOL_SUBSTRATES.get(tool_material_id, _TOOL_SUBSTRATES["carbide_coated"])
    _, _, feed_mult, _ = _tool_type_params(entity_type)
    base_ref = material.base_fz_carbide_ref if sub.is_carbide else material.base_fz_hss_ref
    d = max(0.4, float(cutter.diameter_mm))
    dia_scale = _clamp((d / 12.7) ** 0.78, 0.06, 2.4)
    helix_rad = math.radians(_clamp(float(cutter.helix_deg), 0.0, 55.0))
    helix_factor = 1.0 + 0.35 * (math.sin(helix_rad) - math.sin(math.radians(30.0)))
    return base_ref * dia_scale * helix_factor * feed_mult * sub.feed_factor


def effective_max_vc_m_per_min(
    material: KienzleMaterialSpec,
    tool_material_id: str,
    entity_type: str,
    d_eff_mm: float,
    woc_mm: float,
    strategy: str = MillingStrategy.ADAPTIVE_HSM,
    goal: str = OptimizationGoal.BALANCED,
    hsm_speed_enabled: bool = True,
    coolant: str = "flood",
) -> float:
    base_vc = baseline_vc_m_per_min(material, tool_material_id, entity_type, coolant)
    boost = hsm_speed_boost(
        d_eff_mm,
        woc_mm,
        enabled=bool(hsm_speed_enabled and strategy != MillingStrategy.FULL_SLOT),
    )
    if goal == OptimizationGoal.SURFACE_FINISH:
        goal_fac = 1.05
    elif goal == OptimizationGoal.GENTLE:
        goal_fac = 0.85
    elif goal == OptimizationGoal.MAX_MRR:
        goal_fac = 1.18
    else:
        goal_fac = 1.00
    return base_vc * boost * goal_fac


def nominal_target_fz_mm(
    material: KienzleMaterialSpec,
    tool_material_id: str,
    cutter: CutterGeometrySpec,
    doc_mm: float,
    woc_mm: float,
    entity_type: str = "flat end mill",
    goal: str = OptimizationGoal.BALANCED,
    chip_thinning_enabled: bool = True,
    arc_dia_mm: Optional[float] = None,
    is_external_arc: bool = False,
) -> float:
    d_eff = effective_diameter_mm(cutter, doc_mm, entity_type)
    base_fz = baseline_fz_mm(material, tool_material_id, cutter, entity_type)
    rad_thin = radial_thinning_factor(d_eff, woc_mm) if chip_thinning_enabled else 1.0
    ax_thin = axial_thinning_factor(cutter, doc_mm, entity_type) if chip_thinning_enabled else 1.0
    c_circ = circle_comp_factor(cutter.diameter_mm, arc_dia_mm, is_external_arc)
    slot_penalty = 0.82 if woc_mm >= d_eff * 0.85 else 1.0
    if goal == OptimizationGoal.SURFACE_FINISH:
        goal_scale = 0.72
    elif goal == OptimizationGoal.GENTLE:
        goal_scale = 0.85
    elif goal == OptimizationGoal.MAX_MRR:
        goal_scale = 1.20
    else:
        goal_scale = 1.00
    return base_fz * rad_thin * ax_thin * c_circ * slot_penalty * goal_scale


def estimate_tool_life_minutes(
    material: KienzleMaterialSpec,
    tool_material_id: str,
    cutter: CutterGeometrySpec,
    entity_type: str,
    vc_m_min: float,
    actual_chip_mm: float,
    engagement_angle_rad_val: float,
    doc_ratio: float = 1.0,
    coolant: str = "flood",
) -> float:
    if vc_m_min <= 1e-6 or actual_chip_mm <= 1e-6:
        return 0.0
    vc_ref = baseline_vc_m_per_min(material, tool_material_id, entity_type, coolant)
    h_ref = baseline_fz_mm(material, tool_material_id, cutter, entity_type)
    duty_fac = _clamp((0.5 * math.pi) / engagement_angle_rad_val, 0.75, 2.6) if engagement_angle_rad_val > 0.05 else 2.6
    n = _clamp(material.taylor_n, 0.12, 0.50)
    speed_term = (vc_ref / vc_m_min) ** (1.0 / n)
    chip_term = _clamp((h_ref / actual_chip_mm) ** 0.38, 0.45, 2.2)
    doc_term = _clamp(doc_ratio, 0.2, 3.0) ** (-0.15)
    return _clamp(material.taylor_ref_life_min * duty_fac * speed_term * chip_term * doc_term, 0.5, 999.0)


def theoretical_ra_um(fz_mm: float, nose_radius_mm: float) -> float:
    r = max(0.05, float(nose_radius_mm))
    ra_mm = (fz_mm * fz_mm) / (31.2 * r)
    return _clamp(ra_mm * 1000.0, 0.05, 50.0)


def cusp_height_mm(radius_mm: float, stepover_mm: float) -> float:
    if radius_mm <= 1e-9 or stepover_mm <= 0.0:
        return 0.0
    half_step = min(0.5 * stepover_mm, radius_mm)
    return radius_mm - math.sqrt(max(0.0, radius_mm * radius_mm - half_step * half_step))


def active_cross_section_area_mm2(
    cutter: CutterGeometrySpec,
    doc_mm: float,
    woc_mm: float,
    entity_type: str = "flat end mill",
) -> float:
    doc = max(0.0, float(doc_mm))
    woc = max(0.0, float(woc_mm))
    if doc <= 0.0 or woc <= 0.0:
        return 0.0
    norm, _, _, _ = _tool_type_params(entity_type)
    d = max(0.05, float(cutter.diameter_mm))
    if norm == "ball_nose":
        r = 0.5 * d
        w_eff = effective_diameter_mm(cutter, doc, entity_type)
        w_act = min(woc, w_eff)
        if doc <= r:
            seg_area = r * r * math.acos(_clamp((r - doc) / r, -1.0, 1.0)) - (r - doc) * math.sqrt(
                max(0.0, 2.0 * r * doc - doc * doc)
            )
            return seg_area * (w_act / max(1e-6, w_eff))
        hemi = 0.5 * math.pi * r * r
        upper = (doc - r) * d
        return (hemi + upper) * (w_act / d)
    if norm == "bull_nose":
        r = _clamp(float(cutter.corner_radius_mm), 0.0, 0.5 * d)
        if r > 1e-6 and doc < r:
            w_eff = effective_diameter_mm(cutter, doc, entity_type)
            return doc * min(woc, w_eff) * 0.85
        return doc * min(woc, d)
    if norm == "chamfer_mill":
        d_top = effective_diameter_mm(cutter, doc, entity_type)
        avg_w = 0.5 * (d + d_top)
        return doc * min(woc, avg_w)
    d_eff = effective_diameter_mm(cutter, doc, entity_type)
    return doc * min(woc, d_eff)


# ---------------------------------------------------------------------------
# Mechanistic Helical-Quadrature Kienzle Forces & 3-Segment Stepped Beam
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KienzleForceResult:
    peak_resultant_force_n: float
    peak_radial_xy_force_n: float
    peak_axial_force_n: float
    peak_torque_nm: float
    avg_torque_nm: float
    avg_power_kw: float
    specific_cutting_force_mpa: float
    avg_chip_thickness_mm: float
    max_chip_thickness_mm: float


@dataclass(frozen=True)
class ToolMechanicsResult:
    deflection_mm: float
    max_allowable_deflection_mm: float
    tool_max_torque_nm: float
    critical_rpm: float
    ld_ratio: float
    chatter_risk: str


def kienzle_kc_mpa(mat: KienzleMaterialSpec, chip_thickness_mm: float, wear_factor: float = 1.20) -> float:
    h = max(0.004, float(chip_thickness_mm))
    return mat.kc11 * (h ** (-mat.mc)) * wear_factor


def evaluate_kienzle_milling(
    material: KienzleMaterialSpec,
    cutter: CutterGeometrySpec,
    rpm: float,
    fz_mm: float,
    doc_mm: float,
    woc_mm: float,
    *,
    entity_type: str = "flat end mill",
    circle_factor: float = 1.0,
    high_res: bool = False,
) -> KienzleForceResult:
    """Evaluate milling cutting forces, torque, and power via helical quadrature."""
    d = max(0.1, float(cutter.diameter_mm))
    flutes = max(1, int(cutter.flutes))
    ap = max(0.0, float(doc_mm))
    ae = max(0.0, float(woc_mm))
    fz_edge = max(0.0, float(fz_mm) / max(0.1, float(circle_factor)))

    d_eff = effective_diameter_mm(cutter, ap, entity_type)
    rad_thin = radial_thinning_factor(d_eff, ae)
    ax_thin = axial_thinning_factor(cutter, ap, entity_type)
    denom_chip = max(1e-9, rad_thin * ax_thin * max(0.1, circle_factor))
    h_max = max(0.0, float(fz_mm) / denom_chip)

    phi = engagement_angle_rad(d_eff, ae)
    if phi > 1e-9 and d_eff > 1e-9:
        h_avg = max(0.0, (fz_edge * (2.0 * ae) / (d_eff * phi)) / max(1.0, ax_thin))
    else:
        h_avg = 0.0

    if ap <= 1e-6 or ae <= 1e-6 or fz_edge <= 1e-6 or rpm <= 0.0:
        return KienzleForceResult(
            peak_resultant_force_n=0.0,
            peak_radial_xy_force_n=0.0,
            peak_axial_force_n=0.0,
            peak_torque_nm=0.0,
            avg_torque_nm=0.0,
            avg_power_kw=0.0,
            specific_cutting_force_mpa=kienzle_kc_mpa(material, max(0.01, h_avg)),
            avg_chip_thickness_mm=h_avg,
            max_chip_thickness_mm=h_max,
        )

    norm, _, _, lead_deg = _tool_type_params(entity_type)
    n_slices = 16 if high_res else 6
    n_angles = max(60, round(360 / flutes)) if high_res else 20
    dz = ap / n_slices
    r_nom = 0.5 * d
    rc = r_nom if norm == "ball_nose" else _clamp(float(cutter.corner_radius_mm), 0.0, r_nom)
    helix_rad = math.radians(_clamp(float(cutter.helix_deg), 0.0, 60.0))
    lead_rad = math.radians(_clamp(lead_deg, 5.0, 90.0))
    tan_helix = math.tan(helix_rad)
    tan_flare = math.tan(math.radians(_clamp(90.0 - lead_deg, 0.0, 85.0)))

    slices: List[Tuple[float, float, float, float, float]] = []
    for m in range(n_slices):
        zm = (m + 0.5) * dz
        if norm == "corner_rounding" and rc > 1e-6:
            zc = min(zm, rc)
            th = math.asin(_clamp(zc / rc, 0.0, 1.0))
            rm = r_nom + rc * (1.0 - math.cos(th))
            sin_k = max(0.20, math.cos(th))
        elif norm == "chamfer_mill":
            rm = r_nom + zm * tan_flare
            sin_k = max(0.15, math.sin(lead_rad))
        elif rc > 1e-6 and zm < rc:
            core_r = max(0.0, r_nom - rc)
            chord_half = math.sqrt(max(0.0, 2.0 * rc * zm - zm * zm))
            rm = core_r + chord_half
            sin_k = _clamp(chord_half / rc, 0.15, 1.0)
        elif norm == "face_mill" and lead_deg < 89.0:
            rm = r_nom + max(0.0, zm - rc) * tan_flare
            sin_k = max(0.20, math.sin(lead_rad))
        else:
            rm = r_nom
            sin_k = 1.0

        if rm <= 1e-4:
            continue
        wm = min(ae, 2.0 * rm)
        phi_m = math.acos(_clamp(1.0 - wm / rm, -1.0, 1.0))
        if phi_m <= 1e-6:
            continue
        lag = (zm * tan_helix / rm) % TWO_PI
        db = dz / sin_k
        slices.append((rm, phi_m, lag, sin_k, db))

    if not slices:
        return KienzleForceResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, kienzle_kc_mpa(material, max(0.01, h_avg)), h_avg, h_max)

    tooth_step = TWO_PI / flutes
    d_theta = tooth_step / n_angles
    kc11 = material.kc11
    mc = material.mc
    kr = material.kr_ratio
    ka = material.ka_ratio
    ke = material.ke_edge

    max_xy2 = 0.0
    max_res2 = 0.0
    max_fz_abs = 0.0
    max_t = 0.0
    sum_t = 0.0

    for k in range(n_angles):
        theta_k = k * d_theta
        fx = 0.0
        fy = 0.0
        fz_sum = 0.0
        t_sum = 0.0
        for j in range(flutes):
            flute_base = theta_k + j * tooth_step
            for rm, phi_m, lag, sin_k, db in slices:
                alpha = (flute_base - lag) % TWO_PI
                if alpha > phi_m or alpha <= 0.0:
                    continue
                sin_a = math.sin(alpha)
                if sin_a <= 0.0:
                    continue
                cos_a = math.cos(alpha)
                h_loc = fz_edge * sin_a * sin_k
                kc = kc11 * (max(0.004, h_loc) ** (-mc)) * 1.20
                d_ft = kc * h_loc * db + ke * db
                d_fr = kc * kr * h_loc * db + 0.5 * ke * db
                d_fa = kc * ka * h_loc * db
                fx += -d_ft * cos_a - d_fr * sin_a
                fy += d_ft * sin_a - d_fr * cos_a
                fz_sum += d_fa
                t_sum += d_ft * rm * 0.001

        xy2 = fx * fx + fy * fy
        res2 = xy2 + fz_sum * fz_sum
        if xy2 > max_xy2:
            max_xy2 = xy2
        if res2 > max_res2:
            max_res2 = res2
        if abs(fz_sum) > max_fz_abs:
            max_fz_abs = abs(fz_sum)
        if t_sum > max_t:
            max_t = t_sum
        sum_t += t_sum

    avg_t = sum_t / n_angles
    avg_power_kw = avg_t * TWO_PI * rpm / 60000.0
    ref_kc = kienzle_kc_mpa(material, max(0.01, h_avg))
    return KienzleForceResult(
        peak_resultant_force_n=math.sqrt(max_res2),
        peak_radial_xy_force_n=math.sqrt(max_xy2),
        peak_axial_force_n=max_fz_abs,
        peak_torque_nm=max_t,
        avg_torque_nm=avg_t,
        avg_power_kw=avg_power_kw,
        specific_cutting_force_mpa=ref_kc,
        avg_chip_thickness_mm=h_avg,
        max_chip_thickness_mm=h_max,
    )


def _circular_shaft_limit_nm(d_mm: float, tau_allow_mpa: float) -> float:
    d = max(0.1, float(d_mm))
    return (math.pi / 16.0) * tau_allow_mpa * (d * d * d) / 1000.0


def evaluate_tool_mechanics_milling(
    cutter: CutterGeometrySpec,
    tool_material_id: str,
    machine: MachineEnvelopeSpec | MachineProfile,
    doc_mm: float,
    radial_force_n: float,
    *,
    goal: str = OptimizationGoal.BALANCED,
    strategy: str = MillingStrategy.ADAPTIVE_HSM,
    workholding_rigidity: float = 1.0,
) -> ToolMechanicsResult:
    """3-segment stepped-beam bending deflection, torsional shaft strength, and whirling critical RPM."""
    sub = _TOOL_SUBSTRATES.get(tool_material_id, _TOOL_SUBSTRATES["carbide_coated"])
    d = max(0.1, float(cutter.diameter_mm))
    d_sh = max(0.1, float(cutter.shank_diameter_mm))
    l_total = max(d, float(cutter.stickout_mm))
    lf = _clamp(float(cutter.flute_length_mm), 0.1, l_total)
    ls = lf
    lc = max(0.0, l_total - ls)
    lb = 0.0
    ap = _clamp(float(doc_mm), 1e-4, lf)
    e = sub.modulus_mpa

    core_ratio = _clamp(0.52 + 0.045 * int(cutter.flutes), 0.55, 0.78)
    i_flute = math.pi * ((core_ratio * d) ** 4) / 64.0
    d_neck = max(0.1, 0.5 * (d + d_sh))
    i_neck = math.pi * (d_neck ** 4) / 64.0
    i_shank = math.pi * (d_sh ** 4) / 64.0

    f = max(0.0, float(radial_force_n))
    delta_mm = 0.0
    if f > 0.0:
        rem = lf - ap
        delta_flute = (
            (f / ap) * (3.0 * (lf ** 4) - 4.0 * (rem ** 3) * lf + (rem ** 4)) / (24.0 * e * i_flute)
        )
        delta_shank = (
            (f * (lc ** 3)) / (3.0 * e * i_shank)
            + (f * ls * lc * lc) / (2.0 * e * i_shank)
            + (f * lc * lc * ls) / (2.0 * e * i_shank)
            + (f * ls * ls * lc) / (e * i_shank)
        )
        delta_neck = 0.0 if lb <= 0.0 else (
            (f * (lb ** 3)) / (3.0 * e * i_neck)
            + (f * lf * lb * lb) / (2.0 * e * i_neck)
            + (f * lb * lb * lf) / (2.0 * e * i_neck)
            + (f * lf * lf * lb) / (e * i_neck)
        )
        delta_mm = delta_flute + delta_shank + delta_neck

    tau = sub.torsional_allowable_mpa
    raw_torque = min(
        _circular_shaft_limit_nm(d_sh, tau),
        _circular_shaft_limit_nm(d, tau),
        _circular_shaft_limit_nm(core_ratio * d, tau),
    )
    tool_max_torque_nm = (raw_torque / 2.5) * (float(cutter.max_torque_pct) / 100.0)

    rigidity = float(getattr(machine, "rigidity_factor", 0.85))
    default_allow_mm = (
        _clamp(0.008 * min(d, d_sh) + 0.0005 * l_total, 0.008, 0.12)
        * (0.6 + 0.4 * rigidity)
        * _clamp(workholding_rigidity, 0.4, 1.0)
        * (float(cutter.max_deflection_pct) / 100.0)
    )
    if strategy == MillingStrategy.FINISHING or goal == OptimizationGoal.SURFACE_FINISH:
        default_allow_mm = min(0.025, 0.65 * default_allow_mm)

    ld_ratio = l_total / min(d, d_sh)
    stiffness_scale = math.sqrt(e / 600000.0)
    crit_rpm = _clamp(2.4e6 * min(d, d_sh) * stiffness_scale / (l_total * l_total), 3000.0, 120000.0)
    chatter_risk = "High" if (ld_ratio >= 6.0 or (ld_ratio >= 4.5 and rigidity < 0.7)) else ("Moderate" if ld_ratio >= 4.0 else "Low")

    return ToolMechanicsResult(
        deflection_mm=delta_mm,
        max_allowable_deflection_mm=default_allow_mm,
        tool_max_torque_nm=tool_max_torque_nm,
        critical_rpm=crit_rpm,
        ld_ratio=ld_ratio,
        chatter_risk=chatter_risk,
    )


# ---------------------------------------------------------------------------
# Full Point Evaluator, Fixed-Cut Solver, & 2D Engagement Optimizer
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MechanisticCutSolution:
    is_feasible: bool
    rpm: float
    vc_m_min: float
    feed_mm_s: float
    feed_mm_min: float
    fz_mm: float
    doc_mm: float
    woc_mm: float
    woc_pct: float
    engagement_angle_deg: float
    max_chip_thickness_mm: float
    avg_chip_thickness_mm: float
    min_chip_thickness_mm: float
    max_safe_chip_mm: float
    mrr_mm3_s: float
    mrr_cm3_min: float
    power_kw: float
    available_power_kw: float
    power_utilization_pct: float
    torque_nm: float
    avg_torque_nm: float
    available_torque_nm: float
    spindle_torque_utilization_pct: float
    tool_max_torque_nm: float
    tool_torque_utilization_pct: float
    peak_force_n: float
    available_force_n: float
    force_utilization_pct: float
    deflection_mm: float
    max_deflection_mm: float
    deflection_utilization_pct: float
    specific_cutting_force_mpa: float
    tool_life_min: float
    estimated_ra_um: float
    cusp_height_mm: float
    chatter_risk: str
    ld_ratio: float
    critical_rpm: float
    binding_constraint: str
    max_violation_pct: float
    warnings: Tuple[str, ...] = ()


def evaluate_milling_point(
    *,
    stock_material_id: str,
    tool_material_id: str,
    cutter: CutterGeometrySpec,
    machine: MachineEnvelopeSpec | MachineProfile,
    rpm: float,
    fz_mm: float,
    doc_mm: float,
    woc_mm: float,
    entity_type: str = "flat end mill",
    strategy: str = MillingStrategy.ADAPTIVE_HSM,
    goal: str = OptimizationGoal.BALANCED,
    arc_dia_mm: Optional[float] = None,
    is_external_arc: bool = False,
    coolant: str = "flood",
    target_ra_um: Optional[float] = None,
    high_res: bool = False,
    check_rubbing: bool = True,
) -> MechanisticCutSolution:
    mat = KIENZLE_MATERIALS.get(stock_material_id, KIENZLE_MATERIALS["al_6061_t6"])
    doc_c = _clamp(float(doc_mm), 0.01, max(0.1, float(cutter.flute_length_mm)))
    d_eff = effective_diameter_mm(cutter, doc_c, entity_type)
    woc_c = _clamp(float(woc_mm), 0.01, max(0.01, d_eff))
    c_circ = circle_comp_factor(cutter.diameter_mm, arc_dia_mm, is_external_arc)

    ftp = evaluate_kienzle_milling(
        material=mat,
        cutter=cutter,
        rpm=float(rpm),
        fz_mm=float(fz_mm),
        doc_mm=doc_c,
        woc_mm=woc_c,
        entity_type=entity_type,
        circle_factor=c_circ,
        high_res=high_res,
    )
    mech = evaluate_tool_mechanics_milling(
        cutter=cutter,
        tool_material_id=tool_material_id,
        machine=machine,
        doc_mm=doc_c,
        radial_force_n=ftp.peak_radial_xy_force_n,
        goal=goal,
        strategy=strategy,
    )

    flutes = max(1, int(cutter.flutes))
    feed_mm_min = float(rpm) * flutes * float(fz_mm)
    feed_mm_s = feed_mm_min / 60.0
    vc = math.pi * d_eff * float(rpm) / 1000.0
    area_mm2 = active_cross_section_area_mm2(cutter, doc_c, woc_c, entity_type)
    mrr_mm3_s = area_mm2 * feed_mm_s
    mrr_cm3_min = (area_mm2 * feed_mm_min) / 1000.0

    phi_rad = engagement_angle_rad(d_eff, woc_c)
    phi_deg = math.degrees(phi_rad)
    derate = _clamp(float(getattr(machine, "safety_derating_pct", 85.0)) / 100.0, 0.1, 1.0)
    avail_power = available_spindle_power_kw(machine, rpm)
    avail_torque = available_spindle_torque_nm(machine, rpm)
    avail_force = float(machine.max_cutting_force_n) * derate
    min_chip = minimum_chip_thickness_mm(tool_material_id, stock_material_id)
    max_safe_chip = baseline_fz_mm(mat, tool_material_id, cutter, entity_type) * 1.85
    max_safe_vc = (
        effective_max_vc_m_per_min(
            mat, tool_material_id, entity_type, d_eff, woc_c, strategy=strategy, goal=goal, coolant=coolant
        )
        * 1.15
    )

    norm, _, _, _ = _tool_type_params(entity_type)
    nose_r = (
        0.5 * cutter.diameter_mm
        if norm == "ball_nose"
        else max(0.2, cutter.corner_radius_mm if cutter.corner_radius_mm > 0.0 else 0.15 * cutter.diameter_mm)
    )
    ra_um = theoretical_ra_um(float(fz_mm), nose_r)
    cusp_mm = (
        cusp_height_mm(0.5 * cutter.diameter_mm if norm == "ball_nose" else max(0.2, cutter.corner_radius_mm), woc_c)
        if norm in ("ball_nose", "bull_nose")
        else 0.0
    )

    # Evaluate constraints cleanly
    constraints: List[Tuple[str, float, bool]] = []
    warnings: List[str] = []

    def _add_upper(label: str, actual: float, limit: float) -> float:
        safe_lim = 1e-9 if limit <= 1e-9 else limit
        util = (actual / safe_lim) * 100.0
        viol = (actual > 0.0) if limit <= 1e-9 else (actual > limit * 1.0001)
        constraints.append((label, util, viol))
        return util

    rpm_ceil = min(float(machine.max_rpm), float(cutter.max_rpm), mech.critical_rpm)
    _add_upper("Spindle / Tool Max RPM", float(rpm), rpm_ceil)
    if float(rpm) < float(machine.min_rpm) - 1e-3:
        constraints.append(("Spindle Min RPM", (float(machine.min_rpm) / max(1e-6, rpm)) * 100.0, True))
    _add_upper("Machine Max Feed", feed_mm_s, float(machine.max_feed_mm_s))
    _add_upper("Thermal Speed Ceiling", vc, max_safe_vc)
    if avail_power <= 1e-9:
        power_util = 999.0
        constraints.append(("Spindle Power Curve", 999.0, True))
    else:
        power_util = _add_upper("Spindle Power", ftp.avg_power_kw, avail_power)
    torque_util = _add_upper("Spindle Torque", ftp.peak_torque_nm, avail_torque)
    force_util = _add_upper("Cutting Force", ftp.peak_resultant_force_n, avail_force)
    defl_util = _add_upper("Tool Deflection", mech.deflection_mm, mech.max_allowable_deflection_mm)
    tool_torque_util = _add_upper("Tool Torque", ftp.peak_torque_nm, mech.tool_max_torque_nm)
    _add_upper("Max Chip Load (Gullet)", ftp.max_chip_thickness_mm, max_safe_chip)

    if check_rubbing and min_chip > 0.0:
        is_rub = ftp.max_chip_thickness_mm < min_chip * 0.999
        rub_util = (min_chip / max(1e-9, ftp.max_chip_thickness_mm)) * 100.0
        constraints.append(("Min Chip Thickness (No Rubbing)", rub_util, is_rub))
        if is_rub:
            warnings.append(
                f"Rubbing zone: h_max={ftp.max_chip_thickness_mm:.4f} mm < h_min={min_chip:.4f} mm."
            )

    if target_ra_um is not None and target_ra_um > 0.0:
        _add_upper("Surface Roughness (Ra)", ra_um, target_ra_um)

    violated = [c for c in constraints if c[2]]
    is_feasible = len(violated) == 0
    if violated:
        violated.sort(key=lambda item: item[1], reverse=True)
        binding = violated[0][0]
        max_viol = violated[0][1]
    else:
        constraints.sort(key=lambda item: item[1], reverse=True)
        binding = constraints[0][0] if constraints else "Optimal Chipload"
        max_viol = 0.0

    life_min = estimate_tool_life_minutes(
        material=mat,
        tool_material_id=tool_material_id,
        cutter=cutter,
        entity_type=entity_type,
        vc_m_min=vc,
        actual_chip_mm=max(1e-4, ftp.max_chip_thickness_mm),
        engagement_angle_rad_val=phi_rad,
        doc_ratio=doc_c / max(0.5, cutter.diameter_mm),
        coolant=coolant,
    )

    return MechanisticCutSolution(
        is_feasible=is_feasible,
        rpm=float(rpm),
        vc_m_min=vc,
        feed_mm_s=feed_mm_s,
        feed_mm_min=feed_mm_min,
        fz_mm=float(fz_mm),
        doc_mm=doc_c,
        woc_mm=woc_c,
        woc_pct=(woc_c / max(1e-9, d_eff)) * 100.0,
        engagement_angle_deg=phi_deg,
        max_chip_thickness_mm=ftp.max_chip_thickness_mm,
        avg_chip_thickness_mm=ftp.avg_chip_thickness_mm,
        min_chip_thickness_mm=min_chip,
        max_safe_chip_mm=max_safe_chip,
        mrr_mm3_s=mrr_mm3_s,
        mrr_cm3_min=mrr_cm3_min,
        power_kw=ftp.avg_power_kw,
        available_power_kw=avail_power,
        power_utilization_pct=power_util,
        torque_nm=ftp.peak_torque_nm,
        avg_torque_nm=ftp.avg_torque_nm,
        available_torque_nm=avail_torque,
        spindle_torque_utilization_pct=torque_util,
        tool_max_torque_nm=mech.tool_max_torque_nm,
        tool_torque_utilization_pct=tool_torque_util,
        peak_force_n=ftp.peak_resultant_force_n,
        available_force_n=avail_force,
        force_utilization_pct=force_util,
        deflection_mm=mech.deflection_mm,
        max_deflection_mm=mech.max_allowable_deflection_mm,
        deflection_utilization_pct=defl_util,
        specific_cutting_force_mpa=ftp.specific_cutting_force_mpa,
        tool_life_min=life_min,
        estimated_ra_um=ra_um,
        cusp_height_mm=cusp_mm,
        chatter_risk=mech.chatter_risk,
        ld_ratio=mech.ld_ratio,
        critical_rpm=mech.critical_rpm,
        binding_constraint=binding,
        max_violation_pct=max_viol,
        warnings=tuple(warnings),
    )


def score_solution(sol: MechanisticCutSolution, goal: str) -> float:
    mrr = max(1e-6, sol.mrr_cm3_min)
    life = _clamp(sol.tool_life_min, 0.5, 240.0)
    if goal == OptimizationGoal.MAX_MRR:
        return mrr + 1e-4 * life
    if goal == OptimizationGoal.GENTLE:
        defl_factor = 1.15 - 0.35 * _clamp(sol.deflection_utilization_pct / 100.0, 0.0, 1.0)
        return mrr * ((life / 45.0) ** 0.72) * defl_factor
    if goal == OptimizationGoal.SURFACE_FINISH:
        return (1.0 / max(0.15, sol.estimated_ra_um)) * (1.0 / max(0.002, sol.deflection_mm + 0.002)) * (mrr ** 0.22)
    return mrr * ((life / 45.0) ** 0.38)


def _candidate_rpms(
    machine: MachineEnvelopeSpec | MachineProfile,
    cutter: CutterGeometrySpec,
    d_eff_mm: float,
    target_vc_m_min: float,
    crit_rpm: float,
    locked_rpm: Optional[float] = None,
) -> List[float]:
    if locked_rpm is not None and locked_rpm > 0.0:
        return [_clamp(float(locked_rpm), 1.0, 200000.0)]

    min_r = max(1.0, float(machine.min_rpm))
    upper = max(min_r, min(float(machine.max_rpm), float(cutter.max_rpm), crit_rpm))
    target_r = _clamp((1000.0 * target_vc_m_min) / (math.pi * max(1e-6, d_eff_mm)), min_r, upper)

    cands = {min_r, upper, target_r}
    for pt in tuple(getattr(machine, "power_curve", ()) or ()):
        r_pt = float(pt[0])
        if min_r <= r_pt <= upper:
            cands.add(r_pt)
    n_samples = 12
    for i in range(n_samples + 1):
        cands.add(min_r + (i / n_samples) * (upper - min_r))
    return sorted(cands)


def solve_fixed_cut_milling(
    *,
    stock_material_id: str,
    tool_material_id: str,
    cutter: CutterGeometrySpec,
    machine: MachineEnvelopeSpec | MachineProfile,
    doc_mm: float,
    woc_mm: float,
    entity_type: str = "flat end mill",
    strategy: str = MillingStrategy.ADAPTIVE_HSM,
    goal: str = OptimizationGoal.BALANCED,
    arc_dia_mm: Optional[float] = None,
    is_external_arc: bool = False,
    coolant: str = "flood",
    target_ra_um: Optional[float] = None,
    locked_rpm: Optional[float] = None,
    high_res_final: bool = True,
) -> MechanisticCutSolution:
    """Solve globally optimal ``(RPM, fz)`` over spindle power curve and full physical constraints."""
    mat = KIENZLE_MATERIALS.get(stock_material_id, KIENZLE_MATERIALS["al_6061_t6"])
    d_eff = effective_diameter_mm(cutter, doc_mm, entity_type)
    mech_base = evaluate_tool_mechanics_milling(
        cutter=cutter,
        tool_material_id=tool_material_id,
        machine=machine,
        doc_mm=doc_mm,
        radial_force_n=0.0,
        goal=goal,
        strategy=strategy,
    )
    target_vc = effective_max_vc_m_per_min(
        mat, tool_material_id, entity_type, d_eff, woc_mm, strategy=strategy, goal=goal, coolant=coolant
    )
    rpms = _candidate_rpms(machine, cutter, d_eff, target_vc, mech_base.critical_rpm, locked_rpm=locked_rpm)

    nom_fz = nominal_target_fz_mm(
        mat,
        tool_material_id,
        cutter,
        doc_mm,
        woc_mm,
        entity_type=entity_type,
        goal=goal,
        arc_dia_mm=arc_dia_mm,
        is_external_arc=is_external_arc,
    )
    rad_all = radial_thinning_factor(d_eff, woc_mm)
    ax_all = axial_thinning_factor(cutter, doc_mm, entity_type)
    c_circ = circle_comp_factor(cutter.diameter_mm, arc_dia_mm, is_external_arc)
    min_chip = minimum_chip_thickness_mm(tool_material_id, stock_material_id)
    fz_floor = max(1e-4, min_chip * rad_all * ax_all * c_circ * 1.02)
    goal_mult = (
        0.85 if goal == OptimizationGoal.SURFACE_FINISH
        else (0.90 if goal == OptimizationGoal.GENTLE else (1.55 if goal == OptimizationGoal.MAX_MRR else 1.15))
    )
    flutes = max(1, int(cutter.flutes))
    max_feed_mm_min = float(machine.max_feed_mm_s) * 60.0

    best_feasible: Optional[MechanisticCutSolution] = None
    best_score = -float("inf")
    least_violated: Optional[MechanisticCutSolution] = None
    lowest_viol = float("inf")

    for rpm in rpms:
        max_feed_fz = max_feed_mm_min / (rpm * flutes)
        fz_ceil = _clamp(min(nom_fz * goal_mult, max_feed_fz), 1e-4, 2.0)

        lo_probe = evaluate_milling_point(
            stock_material_id=stock_material_id,
            tool_material_id=tool_material_id,
            cutter=cutter,
            machine=machine,
            rpm=rpm,
            fz_mm=fz_floor,
            doc_mm=doc_mm,
            woc_mm=woc_mm,
            entity_type=entity_type,
            strategy=strategy,
            goal=goal,
            arc_dia_mm=arc_dia_mm,
            is_external_arc=is_external_arc,
            coolant=coolant,
            target_ra_um=target_ra_um,
            high_res=False,
        )
        if not lo_probe.is_feasible:
            if lo_probe.max_violation_pct < lowest_viol:
                lowest_viol = lo_probe.max_violation_pct
                least_violated = lo_probe
            continue

        lo = fz_floor
        hi = max(lo, fz_ceil)
        best_at_rpm = lo_probe
        hi_probe = evaluate_milling_point(
            stock_material_id=stock_material_id,
            tool_material_id=tool_material_id,
            cutter=cutter,
            machine=machine,
            rpm=rpm,
            fz_mm=hi,
            doc_mm=doc_mm,
            woc_mm=woc_mm,
            entity_type=entity_type,
            strategy=strategy,
            goal=goal,
            arc_dia_mm=arc_dia_mm,
            is_external_arc=is_external_arc,
            coolant=coolant,
            target_ra_um=target_ra_um,
            high_res=False,
        )
        if hi_probe.is_feasible:
            best_at_rpm = hi_probe
        else:
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                mid_sol = evaluate_milling_point(
                    stock_material_id=stock_material_id,
                    tool_material_id=tool_material_id,
                    cutter=cutter,
                    machine=machine,
                    rpm=rpm,
                    fz_mm=mid,
                    doc_mm=doc_mm,
                    woc_mm=woc_mm,
                    entity_type=entity_type,
                    strategy=strategy,
                    goal=goal,
                    arc_dia_mm=arc_dia_mm,
                    is_external_arc=is_external_arc,
                    coolant=coolant,
                    target_ra_um=target_ra_um,
                    high_res=False,
                )
                if mid_sol.is_feasible:
                    lo = mid
                    best_at_rpm = mid_sol
                else:
                    hi = mid

        chosen_at_rpm = best_at_rpm
        best_rpm_score = score_solution(best_at_rpm, goal)
        if goal != OptimizationGoal.MAX_MRR and best_at_rpm.fz_mm > lo * 1.1:
            for frac in (0.25, 0.55, 0.80):
                cand_fz = lo + frac * (best_at_rpm.fz_mm - lo)
                cand_sol = evaluate_milling_point(
                    stock_material_id=stock_material_id,
                    tool_material_id=tool_material_id,
                    cutter=cutter,
                    machine=machine,
                    rpm=rpm,
                    fz_mm=cand_fz,
                    doc_mm=doc_mm,
                    woc_mm=woc_mm,
                    entity_type=entity_type,
                    strategy=strategy,
                    goal=goal,
                    arc_dia_mm=arc_dia_mm,
                    is_external_arc=is_external_arc,
                    coolant=coolant,
                    target_ra_um=target_ra_um,
                    high_res=False,
                )
                if cand_sol.is_feasible:
                    sc = score_solution(cand_sol, goal)
                    if sc > best_rpm_score:
                        best_rpm_score = sc
                        chosen_at_rpm = cand_sol

        if best_rpm_score > best_score:
            best_score = best_rpm_score
            best_feasible = chosen_at_rpm

    winner = best_feasible if best_feasible is not None else least_violated
    assert winner is not None
    if not high_res_final:
        return winner

    hi_res_sol = evaluate_milling_point(
        stock_material_id=stock_material_id,
        tool_material_id=tool_material_id,
        cutter=cutter,
        machine=machine,
        rpm=winner.rpm,
        fz_mm=winner.fz_mm,
        doc_mm=doc_mm,
        woc_mm=woc_mm,
        entity_type=entity_type,
        strategy=strategy,
        goal=goal,
        arc_dia_mm=arc_dia_mm,
        is_external_arc=is_external_arc,
        coolant=coolant,
        target_ra_um=target_ra_um,
        high_res=True,
    )
    if winner.is_feasible and not hi_res_sol.is_feasible:
        lo = fz_floor
        hi = winner.fz_mm
        lo_hi = evaluate_milling_point(
            stock_material_id=stock_material_id,
            tool_material_id=tool_material_id,
            cutter=cutter,
            machine=machine,
            rpm=winner.rpm,
            fz_mm=lo,
            doc_mm=doc_mm,
            woc_mm=woc_mm,
            entity_type=entity_type,
            strategy=strategy,
            goal=goal,
            arc_dia_mm=arc_dia_mm,
            is_external_arc=is_external_arc,
            coolant=coolant,
            target_ra_um=target_ra_um,
            high_res=True,
        )
        if lo_hi.is_feasible:
            polished = lo_hi
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                mid_sol = evaluate_milling_point(
                    stock_material_id=stock_material_id,
                    tool_material_id=tool_material_id,
                    cutter=cutter,
                    machine=machine,
                    rpm=winner.rpm,
                    fz_mm=mid,
                    doc_mm=doc_mm,
                    woc_mm=woc_mm,
                    entity_type=entity_type,
                    strategy=strategy,
                    goal=goal,
                    arc_dia_mm=arc_dia_mm,
                    is_external_arc=is_external_arc,
                    coolant=coolant,
                    target_ra_um=target_ra_um,
                    high_res=True,
                )
                if mid_sol.is_feasible:
                    lo = mid
                    polished = mid_sol
                else:
                    hi = mid
            return polished
    return hi_res_sol


@dataclass(frozen=True)
class SegmentFeedEnvelope:
    """Feasible feed band ``[v_min_mm_s, v_max_mm_s]`` and optimal target at a local station."""

    v_min_mm_s: float
    v_opt_mm_s: float
    v_max_mm_s: float
    target_hex_mm: float
    min_hex_mm: float
    max_hex_mm: float
    is_feasible: bool
    rubbing_forced: bool
    binding_constraint: str
    solution: MechanisticCutSolution


def solve_segment_feed_band(
    *,
    stock_material_id: str,
    tool_material_id: str,
    cutter: CutterGeometrySpec,
    machine: MachineEnvelopeSpec | MachineProfile,
    spindle_rpm: float,
    doc_mm: float,
    woc_mm: float,
    entity_type: str = "flat end mill",
    strategy: str = MillingStrategy.ADAPTIVE_HSM,
    goal: str = OptimizationGoal.BALANCED,
    aggressiveness: float = 1.0,
    arc_dia_mm: Optional[float] = None,
    is_external_arc: bool = False,
    coolant: str = "flood",
) -> SegmentFeedEnvelope:
    """Solve per-station ``[v_min, v_opt, v_max]`` at fixed spindle RPM."""
    mat = KIENZLE_MATERIALS.get(stock_material_id, KIENZLE_MATERIALS["al_6061_t6"])
    doc_c = _clamp(float(doc_mm), 0.05, max(0.1, float(cutter.flute_length_mm)))
    d_eff = effective_diameter_mm(cutter, doc_c, entity_type)
    woc_c = _clamp(float(woc_mm), 0.05, max(0.05, d_eff))
    rpm = max(float(machine.min_rpm), min(float(machine.max_rpm), float(cutter.max_rpm), float(spindle_rpm)))
    flutes = max(1, int(cutter.flutes))
    tooth_freq = (rpm * flutes) / 60.0

    rad_all = radial_thinning_factor(d_eff, woc_c)
    ax_all = axial_thinning_factor(cutter, doc_c, entity_type)
    c_circ = circle_comp_factor(cutter.diameter_mm, arc_dia_mm, is_external_arc)
    min_chip = minimum_chip_thickness_mm(tool_material_id, stock_material_id)
    max_safe_chip = baseline_fz_mm(mat, tool_material_id, cutter, entity_type) * 1.85
    fz_floor = max(1e-4, min_chip * rad_all * ax_all * c_circ * 1.02)

    nom_fz = nominal_target_fz_mm(
        mat,
        tool_material_id,
        cutter,
        doc_c,
        woc_c,
        entity_type=entity_type,
        goal=goal,
        arc_dia_mm=arc_dia_mm,
        is_external_arc=is_external_arc,
    )
    aggr = _clamp(float(aggressiveness), 0.4, 2.0)
    max_feed_s = float(machine.max_feed_mm_s)
    max_feed_fz = (max_feed_s * 60.0) / (rpm * flutes)
    fz_upper_cap = min(max_feed_fz, max(nom_fz * max(1.35, 1.55 * aggr), max_safe_chip * rad_all * ax_all * c_circ))
    fz_upper_cap = max(fz_floor, fz_upper_cap)

    target_ra = 1.6 if (strategy == MillingStrategy.FINISHING or goal == OptimizationGoal.SURFACE_FINISH) else None

    # 1. Check whether rubbing-floor feed is mechanically feasible
    lo_probe = evaluate_milling_point(
        stock_material_id=stock_material_id,
        tool_material_id=tool_material_id,
        cutter=cutter,
        machine=machine,
        rpm=rpm,
        fz_mm=fz_floor,
        doc_mm=doc_c,
        woc_mm=woc_c,
        entity_type=entity_type,
        strategy=strategy,
        goal=goal,
        arc_dia_mm=arc_dia_mm,
        is_external_arc=is_external_arc,
        coolant=coolant,
        target_ra_um=target_ra,
        high_res=False,
        check_rubbing=True,
    )
    rubbing_forced = False
    if lo_probe.is_feasible:
        # Bisect for maximum physically feasible fz up to fz_upper_cap
        lo = fz_floor
        hi = fz_upper_cap
        best_max_sol = lo_probe
        hi_probe = evaluate_milling_point(
            stock_material_id=stock_material_id,
            tool_material_id=tool_material_id,
            cutter=cutter,
            machine=machine,
            rpm=rpm,
            fz_mm=hi,
            doc_mm=doc_c,
            woc_mm=woc_c,
            entity_type=entity_type,
            strategy=strategy,
            goal=goal,
            arc_dia_mm=arc_dia_mm,
            is_external_arc=is_external_arc,
            coolant=coolant,
            target_ra_um=target_ra,
            high_res=False,
            check_rubbing=True,
        )
        if hi_probe.is_feasible:
            best_max_sol = hi_probe
        else:
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                m_sol = evaluate_milling_point(
                    stock_material_id=stock_material_id,
                    tool_material_id=tool_material_id,
                    cutter=cutter,
                    machine=machine,
                    rpm=rpm,
                    fz_mm=mid,
                    doc_mm=doc_c,
                    woc_mm=woc_c,
                    entity_type=entity_type,
                    strategy=strategy,
                    goal=goal,
                    arc_dia_mm=arc_dia_mm,
                    is_external_arc=is_external_arc,
                    coolant=coolant,
                    target_ra_um=target_ra,
                    high_res=False,
                    check_rubbing=True,
                )
                if m_sol.is_feasible:
                    lo = mid
                    best_max_sol = m_sol
                else:
                    hi = mid

        v_min = _clamp(fz_floor * tooth_freq, 0.05, max_feed_s)
        v_max = _clamp(best_max_sol.feed_mm_s, v_min, max_feed_s)
        # Goal-optimal feed inside [v_min, v_max]
        fz_goal = _clamp(nom_fz * (0.75 + 0.25 * aggr), fz_floor, best_max_sol.fz_mm)
        opt_sol = evaluate_milling_point(
            stock_material_id=stock_material_id,
            tool_material_id=tool_material_id,
            cutter=cutter,
            machine=machine,
            rpm=rpm,
            fz_mm=fz_goal,
            doc_mm=doc_c,
            woc_mm=woc_c,
            entity_type=entity_type,
            strategy=strategy,
            goal=goal,
            arc_dia_mm=arc_dia_mm,
            is_external_arc=is_external_arc,
            coolant=coolant,
            target_ra_um=target_ra,
            high_res=False,
            check_rubbing=True,
        )
        if not opt_sol.is_feasible:
            opt_sol = best_max_sol
        v_opt = _clamp(opt_sol.feed_mm_s, v_min, v_max)
        target_hex = max(min_chip, opt_sol.max_chip_thickness_mm)
        return SegmentFeedEnvelope(
            v_min_mm_s=round(v_min, 4),
            v_opt_mm_s=round(v_opt, 4),
            v_max_mm_s=round(v_max, 4),
            target_hex_mm=round(target_hex, 6),
            min_hex_mm=round(min_chip, 6),
            max_hex_mm=round(max_safe_chip, 6),
            is_feasible=True,
            rubbing_forced=False,
            binding_constraint=opt_sol.binding_constraint,
            solution=opt_sol,
        )

    # Fallback: rubbing floor exceeds mechanical strength (heavy full-slot or long stickout).
    # Bisect [0.0005, fz_floor] without rubbing gate so mechanical safety (deflection/torque/power <= 100%) holds!
    rubbing_forced = True
    lo_f = 0.0005
    hi_f = fz_floor
    best_safe: Optional[MechanisticCutSolution] = None
    for _ in range(12):
        mid = 0.5 * (lo_f + hi_f)
        m_sol = evaluate_milling_point(
            stock_material_id=stock_material_id,
            tool_material_id=tool_material_id,
            cutter=cutter,
            machine=machine,
            rpm=rpm,
            fz_mm=mid,
            doc_mm=doc_c,
            woc_mm=woc_c,
            entity_type=entity_type,
            strategy=strategy,
            goal=goal,
            arc_dia_mm=arc_dia_mm,
            is_external_arc=is_external_arc,
            coolant=coolant,
            target_ra_um=None,
            high_res=False,
            check_rubbing=False,
        )
        if m_sol.is_feasible:
            lo_f = mid
            best_safe = m_sol
        else:
            hi_f = mid

    if best_safe is None:
        best_safe = evaluate_milling_point(
            stock_material_id=stock_material_id,
            tool_material_id=tool_material_id,
            cutter=cutter,
            machine=machine,
            rpm=rpm,
            fz_mm=0.0005,
            doc_mm=doc_c,
            woc_mm=woc_c,
            entity_type=entity_type,
            strategy=strategy,
            goal=goal,
            arc_dia_mm=arc_dia_mm,
            is_external_arc=is_external_arc,
            coolant=coolant,
            target_ra_um=None,
            high_res=False,
            check_rubbing=False,
        )
    v_safe = _clamp(best_safe.feed_mm_s, 0.05, max_feed_s)
    return SegmentFeedEnvelope(
        v_min_mm_s=round(0.5 * v_safe if v_safe > 1.0 else v_safe, 4),
        v_opt_mm_s=round(v_safe, 4),
        v_max_mm_s=round(v_safe, 4),
        target_hex_mm=round(max(min_chip, best_safe.max_chip_thickness_mm), 6),
        min_hex_mm=round(min_chip, 6),
        max_hex_mm=round(max_safe_chip, 6),
        is_feasible=best_safe.is_feasible,
        rubbing_forced=rubbing_forced,
        binding_constraint=lo_probe.binding_constraint,
        solution=best_safe,
    )


@dataclass(frozen=True)
class OptimizedEngagementResult:
    """Optimal operation-level ``(DOC, WOC, RPM, feed)`` chosen by constrained search."""

    doc_mm: float
    woc_mm: float
    spindle_rpm: float
    feed_mm_s: float
    target_hex_mm: float
    min_hex_mm: float
    max_hex_mm: float
    strategy: str
    goal: str
    solution: MechanisticCutSolution


def optimize_milling_engagement(
    *,
    stock_material_id: str,
    tool_material_id: str,
    cutter: CutterGeometrySpec,
    machine: MachineEnvelopeSpec | MachineProfile,
    entity_type: str = "flat end mill",
    strategy: str = MillingStrategy.ADAPTIVE_HSM,
    goal: Optional[str] = None,
    aggressiveness: float = 1.0,
    max_doc_mm: Optional[float] = None,
    max_woc_mm: Optional[float] = None,
    locked_doc_mm: Optional[float] = None,
    locked_woc_mm: Optional[float] = None,
    arc_dia_mm: Optional[float] = None,
    is_external_arc: bool = False,
    coolant: str = "flood",
) -> OptimizedEngagementResult:
    """Optimize ``(DOC, WOC, RPM, fz)`` jointly over strategy engagement grid & machine power curve."""
    eff_goal = resolve_goal_for_aggressiveness(aggressiveness, goal)
    d = max(0.2, float(cutter.diameter_mm))
    lf = max(0.2, float(cutter.flute_length_mm))
    doc_cap = min(lf * 0.90, float(max_doc_mm)) if max_doc_mm is not None else lf * 0.85
    woc_cap = min(d, float(max_woc_mm)) if max_woc_mm is not None else d
    target_ra = 1.6 if (strategy == MillingStrategy.FINISHING or eff_goal == OptimizationGoal.SURFACE_FINISH) else None

    if locked_doc_mm is not None:
        doc_cands = [_clamp(float(locked_doc_mm), 0.10, max(0.10, lf))]
    else:
        strat_doc_cap = {
            MillingStrategy.ADAPTIVE_HSM: 1.8 * d,
            MillingStrategy.FINISHING: 1.2 * d,
            MillingStrategy.SIDE_CONTOUR: 0.95 * d,
            MillingStrategy.FULL_SLOT: 0.65 * d,
            MillingStrategy.FACING: 2.5,
            MillingStrategy.RAMP_HELICAL: 0.60 * d,
            MillingStrategy.THREAD_MILLING: 1.5 * d,
            MillingStrategy.CHAMFERING: 0.35 * d,
        }.get(strategy, 1.0 * d)
        upper_doc = max(0.15, min(doc_cap, strat_doc_cap))
        # Keep roughing DOC practical so clearing doesn't fragment into dozens of micro Z-levels
        min_doc_frac = 0.25 if strategy in (MillingStrategy.ADAPTIVE_HSM, MillingStrategy.SIDE_CONTOUR) else 0.20
        lower_doc = min(upper_doc, max(0.25, min_doc_frac * d))
        if strategy == MillingStrategy.FACING and upper_doc <= min(2.5, 0.55 * lf):
            doc_cands = [upper_doc]
        else:
            doc_cands = sorted(
                {
                    round(lower_doc, 4),
                    round(lower_doc + 0.35 * (upper_doc - lower_doc), 4),
                    round(lower_doc + 0.70 * (upper_doc - lower_doc), 4),
                    round(upper_doc, 4),
                }
            )

    if locked_woc_mm is not None:
        woc_cands = [_clamp(float(locked_woc_mm), 0.05, d)]
    elif strategy == MillingStrategy.FULL_SLOT:
        woc_cands = [min(woc_cap, d)]
    else:
        w_min_f, w_max_f = {
            MillingStrategy.ADAPTIVE_HSM: (0.14, 0.36),
            MillingStrategy.SIDE_CONTOUR: (0.18, 0.48),
            MillingStrategy.FACING: (0.45, 0.72),
            MillingStrategy.FINISHING: (0.06, 0.22),
            MillingStrategy.RAMP_HELICAL: (0.28, 0.55),
            MillingStrategy.CHAMFERING: (0.15, 0.40),
            MillingStrategy.THREAD_MILLING: (0.12, 0.30),
        }.get(strategy, (0.14, 0.35))
        upper_woc = min(woc_cap, d * w_max_f)
        lower_woc = min(upper_woc, d * w_min_f)
        woc_cands = sorted(
            {
                round(lower_woc, 4),
                round(lower_woc + 0.35 * (upper_woc - lower_woc), 4),
                round(lower_woc + 0.70 * (upper_woc - lower_woc), 4),
                round(upper_woc, 4),
            }
        )

    best_feasible: Optional[MechanisticCutSolution] = None
    best_score = -float("inf")
    fallback_sol: Optional[MechanisticCutSolution] = None
    lowest_viol = float("inf")

    for doc_val in doc_cands:
        for woc_val in woc_cands:
            sol = solve_fixed_cut_milling(
                stock_material_id=stock_material_id,
                tool_material_id=tool_material_id,
                cutter=cutter,
                machine=machine,
                doc_mm=doc_val,
                woc_mm=woc_val,
                entity_type=entity_type,
                strategy=strategy,
                goal=eff_goal,
                arc_dia_mm=arc_dia_mm,
                is_external_arc=is_external_arc,
                coolant=coolant,
                target_ra_um=target_ra,
                high_res_final=False,
            )
            if sol.is_feasible:
                sc = score_solution(sol, eff_goal)
                # Prefer full-depth facing when facing stock depth fits cleanly in one pass
                if strategy == MillingStrategy.FACING and doc_val >= doc_cands[-1] - 1e-4:
                    sc *= 1.15
                if sc > best_score:
                    best_score = sc
                    best_feasible = sol
            elif sol.max_violation_pct < lowest_viol:
                lowest_viol = sol.max_violation_pct
                fallback_sol = sol

    chosen = best_feasible if best_feasible is not None else fallback_sol
    assert chosen is not None
    final_sol = solve_fixed_cut_milling(
        stock_material_id=stock_material_id,
        tool_material_id=tool_material_id,
        cutter=cutter,
        machine=machine,
        doc_mm=chosen.doc_mm,
        woc_mm=chosen.woc_mm,
        entity_type=entity_type,
        strategy=strategy,
        goal=eff_goal,
        arc_dia_mm=arc_dia_mm,
        is_external_arc=is_external_arc,
        coolant=coolant,
        target_ra_um=target_ra,
        high_res_final=True,
    )
    # Apply aggressiveness scaling gently around goal-optimal feed if explicitly requested (< or > 1.0)
    # while remaining strictly feasible.
    feed_mm_s = final_sol.feed_mm_s
    if not final_sol.is_feasible:
        # Soft backoff via solve_segment_feed_band to guarantee mechanical safety if tool/feature is extreme
        band = solve_segment_feed_band(
            stock_material_id=stock_material_id,
            tool_material_id=tool_material_id,
            cutter=cutter,
            machine=machine,
            spindle_rpm=final_sol.rpm,
            doc_mm=final_sol.doc_mm,
            woc_mm=final_sol.woc_mm,
            entity_type=entity_type,
            strategy=strategy,
            goal=eff_goal,
            aggressiveness=aggressiveness,
            arc_dia_mm=arc_dia_mm,
            is_external_arc=is_external_arc,
            coolant=coolant,
        )
        final_sol = band.solution
        feed_mm_s = band.v_opt_mm_s

    mat = KIENZLE_MATERIALS.get(stock_material_id, KIENZLE_MATERIALS["al_6061_t6"])
    min_h = minimum_chip_thickness_mm(tool_material_id, stock_material_id)
    max_h = baseline_fz_mm(mat, tool_material_id, cutter, entity_type) * 1.85
    target_h = _clamp(final_sol.max_chip_thickness_mm, min_h, max_h)
    return OptimizedEngagementResult(
        doc_mm=round(final_sol.doc_mm, 4),
        woc_mm=round(final_sol.woc_mm, 4),
        spindle_rpm=round(final_sol.rpm, 1),
        feed_mm_s=round(min(float(machine.max_feed_mm_s), feed_mm_s), 4),
        target_hex_mm=round(target_h, 6),
        min_hex_mm=round(min_h, 6),
        max_hex_mm=round(max_h, 6),
        strategy=strategy,
        goal=eff_goal,
        solution=final_sol,
    )
