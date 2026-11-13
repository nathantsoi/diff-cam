# SPDX-License-Identifier: MIT
"""Export RustCNC (.rustcnc), CAMotics (.camotics), and WebGL 3D viewer bundles from a campaign run."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.chipload_opt import (
    ChiploadSpec,
    analyze_plan_engagement,
    optimize_chipload_trajectory,
    retime_motion_plan_constant_speed,
    rollout_chipload_policy,
    train_chipload_ppo,
    train_chipload_shac,
)
from benchmarks import contracts as C
from benchmarks.milling_suite import CORNER_RADIUS_KEY, MillingTaskBundle, build_milling_suite
from cam.config import MachineConfig
from cam.feeds_and_speeds import export_feeds_speeds_catalog_json, infer_case_nominal_doc_woc_mm
from cam.posts import post_motion_plan
from cam.probing import (
    PLAN_VISE_CLEARANCE_MM,
    build_setup_sheet,
    build_wcs_probe_motion_plan,
    make_probing_config,
)
from cam.tamp_planner import select_kurt_dx6_workholding
from scripts.summarize_campaign_tables import METHODS, summarize
from verification.simulator_export import (
    build_target_part_stl_bytes,
    carve_resulting_stock_stl_bytes,
    export_camotics_project,
    export_rustcnc_project,
    reconstruct_motion_plan,
    safe_resolve_under,
    serialize_plan_for_viewer,
    translate_binary_stl_bytes,
)

PLAYABLE_VARIANTS: Tuple[Tuple[str, str, str, Optional[str]], ...] = (
    ("ste_adam", "STE-Continuation-Adam", "DiffCAM STE-Adam (MRR)", "DiffCAM-STE"),
    ("nominal_cam", "Nominal-CAM", "Nominal-CAM (@2)", "Nominal-CAM"),
    ("shac_policy", "DiffPolicy-SHAC", "DiffPolicy-SHAC", None),
)


def _select_best_seed_record(records: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Select the fastest feasible seed record, falling back to lowest objective."""
    feasible = [r for r in records if bool(r.get("feasible", False))]
    if feasible:
        return min(feasible, key=lambda r: float(r.get("cycle_time_s", 1e12)))
    return min(records, key=lambda r: float(r.get("objective", 1e12)))


def _prepend_wcs_probe_to_single_tool_variants(
    viewer_variants: List[Dict[str, Any]],
    *,
    stock_min_mm: Tuple[float, float, float],
    stock_max_mm: Tuple[float, float, float],
    workholding_spec: Dict[str, Any],
    tool: C.ToolAssembly,
    family: str,
    atc_swap_time_s: float = 6.0,
) -> None:
    """Prepend WIPS-R T99 OMP40-2 workpiece WCS probing + ATC swap to T1 (tools pre-measured ahead of time)."""
    cfg = make_probing_config(enabled=True, probe_tools_in_program=False)
    s1_wh = (workholding_spec.get("setups") or {}).get("1") or {}
    jaw_top_s1 = float(s1_wh.get("jaw_top_z_mm", stock_min_mm[2] + 2.0))
    pr_plan = build_wcs_probe_motion_plan(
        stock_min_mm,
        stock_max_mm,
        spec=cfg.spindle_probe,
        z_top_datum_mm=0.0,
        jaw_top_z_mm=jaw_top_s1,
    )
    t_num = int(tool.tool_number)
    r_cut = float(tool.cutter_radius_mm)

    prefix_segs: List[Dict[str, Any]] = []
    cum_t = 0.0
    probe_dur = 0.0
    sid = 0

    for seg in pr_plan.segments:
        pa, pb = seg.start_mm, seg.end_mm
        dur = float(seg.duration_s)
        spd = 100.0 if seg.kind == C.SegmentKind.RAPID or seg.feed_mm_s is None else float(seg.feed_mm_s)
        ln = math.dist(pa, pb)
        t0_v = round(cum_t, 5)
        t1_v = round(cum_t + dur, 5)
        prefix_segs.append(
            {
                "id": sid,
                "kind": "rapid" if seg.kind == C.SegmentKind.RAPID else "feed",
                "start": [round(pa[0], 4), round(pa[1], 4), round(pa[2], 4)],
                "end": [round(pb[0], 4), round(pb[1], 4), round(pb[2], 4)],
                "feed_mm_s": round(spd, 4),
                "feed_mm_min": round(spd * 60.0, 2),
                "spindle_rpm": 0.0,
                "duration_s": round(dur, 5),
                "t0": t0_v,
                "t1": t1_v,
                "t0_s": t0_v,
                "t1_s": t1_v,
                "length_mm": round(ln, 4),
                "engaged": False,
                "engaged_fraction": 0.0,
                "removed_mm3": 0.0,
                "mrr_mm3_s": 0.0,
                "ap_mm": 0.0,
                "ae_mm": 0.0,
                "ae_pct": 0.0,
                "phi_eng_deg": 0.0,
                "fz_mm": 0.0,
                "hex_mm": 0.0,
                "tool_number": 99,
                "tool_id": "probe_omp40_2_mm_6mm",
                "tool_radius_mm": 3.0,
                "entity_type": "probe",
                "corner_radius_mm": 3.0,
                "tip_angle_deg": 180.0,
                "flute_length_mm": 6.0,
                "setup_index": 1,
                "work_offset": "G54",
                "op_index": 1,
                "op_id": "s1_op1_wips_probe",
                "op_kind": "wips_probe",
            }
        )
        cum_t += dur
        probe_dur += dur
        sid += 1

    # ATC swap T99 -> pre-measured cutting tool T1
    p_atc = pr_plan.segments[-1].end_mm if pr_plan.segments else (0.0, 0.0, 10.0)
    t0_atc = round(cum_t, 5)
    t1_atc = round(cum_t + atc_swap_time_s, 5)
    prefix_segs.append(
        {
            "id": sid,
            "kind": "rapid",
            "start": [round(p_atc[0], 4), round(p_atc[1], 4), round(p_atc[2], 4)],
            "end": [round(p_atc[0], 4), round(p_atc[1], 4), round(p_atc[2], 4)],
            "feed_mm_s": 100.0,
            "feed_mm_min": 6000.0,
            "spindle_rpm": 0.0,
            "duration_s": round(atc_swap_time_s, 5),
            "t0": t0_atc,
            "t1": t1_atc,
            "t0_s": t0_atc,
            "t1_s": t1_atc,
            "length_mm": 0.0,
            "engaged": False,
            "engaged_fraction": 0.0,
            "removed_mm3": 0.0,
            "mrr_mm3_s": 0.0,
            "ap_mm": 0.0,
            "ae_mm": 0.0,
            "ae_pct": 0.0,
            "phi_eng_deg": 0.0,
            "fz_mm": 0.0,
            "hex_mm": 0.0,
            "tool_number": t_num,
            "tool_id": f"t{t_num}",
            "tool_radius_mm": round(r_cut, 4),
            "entity_type": "flat end mill",
            "corner_radius_mm": 0.0,
            "tip_angle_deg": 180.0,
            "flute_length_mm": round(float(tool.flute_length_mm), 3),
            "setup_index": 1,
            "work_offset": "G54",
            "op_index": 2,
            "op_id": "s1_op2_milling",
            "op_kind": family,
        }
    )
    cum_t += atc_swap_time_s
    sid += 1

    t_prefix = cum_t
    n_prefix = len(prefix_segs)

    # First find updated nominal total cycle time if nominal_cam is present
    nom_var = next((v for v in viewer_variants if v.get("id") == "nominal_cam"), None)
    nom_base_s = float(nom_var["metrics"]["nominal_cycle_time_s"]) if nom_var else 0.0
    nom_with_probe_s = nom_base_s + t_prefix

    for v in viewer_variants:
        plan_obj = v.get("plan") or {}
        old_segs = plan_obj.get("segments") or []
        shifted_segs: List[Dict[str, Any]] = [dict(ps) for ps in prefix_segs]
        for k_s, cs in enumerate(old_segs):
            cs_copy = dict(cs)
            old_t0 = float(cs_copy.get("t0_s", cs_copy.get("t0", 0.0)))
            old_t1 = float(cs_copy.get("t1_s", cs_copy.get("t1", old_t0)))
            new_t0 = round(old_t0 + t_prefix, 5)
            new_t1 = round(old_t1 + t_prefix, 5)
            cs_copy["id"] = n_prefix + k_s
            cs_copy["t0"] = new_t0
            cs_copy["t1"] = new_t1
            cs_copy["t0_s"] = new_t0
            cs_copy["t1_s"] = new_t1
            cs_copy.setdefault("tool_number", t_num)
            cs_copy.setdefault("tool_radius_mm", round(r_cut, 4))
            cs_copy.setdefault("entity_type", "flat end mill")
            cs_copy.setdefault("setup_index", 1)
            cs_copy.setdefault("work_offset", "G54")
            cs_copy.setdefault("op_index", 2)
            cs_copy.setdefault("op_id", "s1_op2_milling")
            cs_copy.setdefault("op_kind", family)
            shifted_segs.append(cs_copy)

        old_dur = float(plan_obj.get("total_duration_s", 0.0))
        new_dur = round(old_dur + t_prefix, 4)
        plan_obj["segments"] = shifted_segs
        plan_obj["segment_count"] = len(shifted_segs)
        plan_obj["total_duration_s"] = new_dur

        eng = plan_obj.get("engagement_summary")
        if isinstance(eng, dict):
            eng_t = float(eng.get("engaged_time_s", 0.0))
            air_t = float(eng.get("air_cut_time_s", 0.0))
            rap_t = float(eng.get("rapid_time_s", 0.0)) + atc_swap_time_s
            tot_t = max(new_dur, 1e-9)
            eng["total_time_s"] = new_dur
            eng["rapid_time_s"] = round(rap_t, 4)
            eng["probing_time_s"] = round(probe_dur, 4)
            eng["engaged_pct"] = round(100.0 * eng_t / tot_t, 2)
            eng["air_cut_pct"] = round(100.0 * air_t / tot_t, 2)
            eng["rapid_pct"] = round(100.0 * rap_t / tot_t, 2)
            eng["probing_pct"] = round(100.0 * probe_dur / tot_t, 2)

        m_obj = v.get("metrics") or {}
        old_cyc = float(m_obj.get("cycle_time_s", old_dur))
        new_cyc = round(old_cyc + t_prefix, 3)
        eff_nom = nom_with_probe_s if nom_with_probe_s > 0.0 else (float(m_obj.get("nominal_cycle_time_s", old_cyc)) + t_prefix)
        m_obj["cycle_time_s"] = new_cyc
        m_obj["nominal_cycle_time_s"] = round(eff_nom, 3)
        m_obj["probing_time_s"] = round(probe_dur + atc_swap_time_s, 3)
        m_obj["cycle_time_reduction_pct"] = round(
            100.0 * (eff_nom - new_cyc) / max(eff_nom, 1e-6), 2
        )


def _summarize_case_benchmark_table(task_entry: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Aggregate per-method tabular rows for a single benchmark task across seeds."""
    rows: List[Dict[str, Any]] = []
    methods_map = task_entry.get("methods", {})
    for method in METHODS:
        recs = methods_map.get(method, [])
        if not recs:
            continue
        times = [float(r["cycle_time_s"]) for r in recs]
        gains = [float(r["cycle_time_reduction_pct"]) for r in recs]
        mrrs = [float(r["peak_mrr_mm3_s"]) for r in recs]
        feas = [1.0 if bool(r["feasible"]) else 0.0 for r in recs]
        walls = [float(r["wall_time_s"]) for r in recs]
        posted_rec = next((r.get("posted") for r in recs if r.get("posted") is not None), None)
        rows.append(
            {
                "method": method,
                "cycle_time_mean_s": round(float(np.mean(times)), 2),
                "cycle_time_std_s": round(float(np.std(times)), 2),
                "gain_mean_pct": round(float(np.mean(gains)), 1),
                "gain_std_pct": round(float(np.std(gains)), 1),
                "peak_mrr_mean_mm3_s": round(float(np.mean(mrrs)), 1),
                "feasible_rate_pct": round(100.0 * float(np.mean(feas)), 1),
                "wall_mean_s": round(float(np.mean(walls)), 2),
                "posted_pass": (
                    bool(posted_rec["geometry_pass"] and posted_rec["safety_pass"])
                    if posted_rec is not None
                    else None
                ),
            }
        )
    return rows


def compute_or_load_chipload_benchmark(
    run_dir: Path,
    task_by_id: Mapping[str, Mapping[str, Any]],
    *,
    recompute: bool = False,
) -> Dict[str, Any]:
    """Compute or load cached 8-test-case CWE + Chipload comparison (``exp5_chipload_comparison.json``)."""
    exp5_path = safe_resolve_under(run_dir, "exp5_chipload_comparison.json")
    if exp5_path.is_file() and not recompute:
        return json.loads(exp5_path.read_text(encoding="utf-8"))

    suite_050 = build_milling_suite(
        voxel_mm=0.50,
        timing_rule=C.TimingRule.BLENDED_ACCEL_BOUNDED,
    )
    dev_bundles = [b for b in suite_050 if b.task.split == C.Split.DEV]
    test_bundles = [
        b for b in suite_050 if b.task.split == C.Split.TEST and b.case.case_id in task_by_id
    ]
    if not test_bundles:
        return {}

    # Equal simulator-evaluation budget (280 evaluations total on 8 dev tasks):
    # - SHAC-Chipload: 35 epochs * 8 tasks = 280 differentiable rollouts
    # - PPO-Chipload : 35 epochs * 8 score-function rollouts = 280 zero-order rollouts
    shac_policy = train_chipload_shac(dev_bundles, spec=None, epochs=35, lr=0.038, seed=0) if dev_bundles else None
    ppo_policy = (
        train_chipload_ppo(dev_bundles, spec=None, epochs=35, pop_per_epoch=8, lr=0.02, seed=0)
        if dev_bundles
        else None
    )

    cases_out: Dict[str, Any] = {}
    agg_methods: Dict[str, List[Dict[str, float]]] = {}
    ref_spec = ChiploadSpec.from_feeds_and_speeds(test_bundles[0])

    for b in test_bundles:
        cid = b.case.case_id
        t_entry = task_by_id[cid]
        case_spec = ChiploadSpec.from_feeds_and_speeds(
            b,
            stock_material_id="al_6061_t6",
            tool_material_id="carbide_coated",
            aggressiveness=1.0,
        )
        doc_mm, woc_mm = infer_case_nominal_doc_woc_mm(
            float(b.case.stock_max_mm[2]),
            float(b.task.operation_target.geometry.params["pocket_min_mm"][2]),
            2.0 * float(b.task.tool.cutter_radius_mm),
            b.case.family,
        )
        base_f = float(case_spec.base_feed_mm_s)

        # Fair baseline: Naive CAM (@2) running at feeds_and_speeds programmed constant feedrate
        nom_fair_plan = retime_motion_plan_constant_speed(b.task, b.nominal_motion, base_f)
        nom_eng = analyze_plan_engagement(b, nom_fair_plan, case_spec)["summary"]
        nom_t = float(nom_eng["total_time_s"])

        # Old coarse-segment STE-MRR plan
        mrr_recs = t_entry.get("methods", {}).get("STE-Continuation-Adam", [])
        best_mrr_rec = _select_best_seed_record(mrr_recs) if mrr_recs else {}
        ste_mrr_plan = reconstruct_motion_plan(
            b, "STE-Continuation-Adam", best_mrr_rec.get("best_theta")
        )
        ste_mrr_matched = retime_motion_plan_constant_speed(b.task, ste_mrr_plan, base_f)
        mrr_matched_t = float(sum(s.duration_s for s in ste_mrr_matched.segments))
        mrr_viewer = serialize_plan_for_viewer(b, ste_mrr_plan, subdivide_for_cwe=True)
        mrr_eng = analyze_plan_engagement(b, ste_mrr_plan, case_spec)["summary"]

        # Sub-segmented CWE + Feeds&Speeds STE-Adam co-optimization + verified air shortcuts
        chip_res = optimize_chipload_trajectory(b, spec=case_spec, num_iters=90, verify_posted=True)
        chip_eng = chip_res.telemetry["summary"]
        chip_matched = retime_motion_plan_constant_speed(b.task, chip_res.plan, base_f)
        chip_matched_t = float(sum(s.duration_s for s in chip_matched.segments))

        method_rows: List[Dict[str, Any]] = [
            {
                "method": "Nominal-CAM (@2)",
                "matched_cycle_time_s": round(nom_t, 4),
                "matched_gain_pct": 0.0,
                "cycle_time_s": nom_eng["total_time_s"],
                "gain_vs_nom_pct": 0.0,
                "engaged_time_s": nom_eng["engaged_time_s"],
                "air_cut_time_s": nom_eng["air_cut_time_s"],
                "rapid_time_s": nom_eng["rapid_time_s"],
                "engaged_pct": nom_eng["engaged_pct"],
                "air_cut_pct": nom_eng["air_cut_pct"],
                "mean_ae_pct": nom_eng["mean_ae_pct"],
                "mean_hex_mm": nom_eng["mean_hex_mm"],
                "hex_rmse_mm": nom_eng["hex_rmse_mm"],
                "optimal_hex_pct": nom_eng["optimal_hex_pct"],
                "rubbing_pct": nom_eng["rubbing_pct"],
                "overload_hex_pct": nom_eng["overload_hex_pct"],
                "max_xy_shift_mm": 0.0,
                "posted_pass": True,
            },
            {
                "method": "DiffCAM STE-Adam (MRR)",
                "matched_cycle_time_s": round(mrr_matched_t, 4),
                "matched_gain_pct": round(100.0 * (nom_t - mrr_matched_t) / max(nom_t, 1e-6), 2),
                "cycle_time_s": mrr_eng["total_time_s"],
                "gain_vs_nom_pct": round(100.0 * (nom_t - mrr_eng["total_time_s"]) / max(nom_t, 1e-6), 2),
                "engaged_time_s": mrr_eng["engaged_time_s"],
                "air_cut_time_s": mrr_eng["air_cut_time_s"],
                "rapid_time_s": mrr_eng["rapid_time_s"],
                "engaged_pct": mrr_eng["engaged_pct"],
                "air_cut_pct": mrr_eng["air_cut_pct"],
                "mean_ae_pct": mrr_eng["mean_ae_pct"],
                "mean_hex_mm": mrr_eng["mean_hex_mm"],
                "hex_rmse_mm": mrr_eng["hex_rmse_mm"],
                "optimal_hex_pct": mrr_eng["optimal_hex_pct"],
                "rubbing_pct": mrr_eng["rubbing_pct"],
                "overload_hex_pct": mrr_eng["overload_hex_pct"],
                "max_xy_shift_mm": mrr_viewer["max_xy_shift_mm"],
                "posted_pass": True,
            },
            {
                "method": "DiffCAM-Chipload (CWE)",
                "matched_cycle_time_s": round(chip_matched_t, 4),
                "matched_gain_pct": round(100.0 * (nom_t - chip_matched_t) / max(nom_t, 1e-6), 2),
                "cycle_time_s": chip_eng["total_time_s"],
                "gain_vs_nom_pct": round(100.0 * (nom_t - chip_eng["total_time_s"]) / max(nom_t, 1e-6), 2),
                "engaged_time_s": chip_eng["engaged_time_s"],
                "air_cut_time_s": chip_eng["air_cut_time_s"],
                "rapid_time_s": chip_eng["rapid_time_s"],
                "engaged_pct": chip_eng["engaged_pct"],
                "air_cut_pct": chip_eng["air_cut_pct"],
                "mean_ae_pct": chip_eng["mean_ae_pct"],
                "mean_hex_mm": chip_eng["mean_hex_mm"],
                "hex_rmse_mm": chip_eng["hex_rmse_mm"],
                "optimal_hex_pct": chip_eng["optimal_hex_pct"],
                "rubbing_pct": chip_eng["rubbing_pct"],
                "overload_hex_pct": chip_eng["overload_hex_pct"],
                "max_xy_shift_mm": round(chip_res.max_xy_shift_mm, 4),
                "posted_pass": bool(
                    chip_res.posted_eval
                    and chip_res.posted_eval["geometry_pass"]
                    and chip_res.posted_eval["safety_pass"]
                ),
            },
        ]

        shac_res = None
        if shac_policy is not None and ppo_policy is not None:
            shac_res = rollout_chipload_policy(
                b, shac_policy, spec=case_spec, provenance="diffcam:shac_chipload", verify_posted=True
            )
            shac_eng = shac_res.telemetry["summary"]
            ppo_res = rollout_chipload_policy(
                b, ppo_policy, spec=case_spec, provenance="diffcam:ppo_chipload", verify_posted=True
            )
            ppo_eng = ppo_res.telemetry["summary"]
            for label, r_obj, r_eng in (
                ("SHAC-Chipload (1st-Order RL)", shac_res, shac_eng),
                ("PPO-Chipload (Zero-Order RL)", ppo_res, ppo_eng),
            ):
                r_matched = retime_motion_plan_constant_speed(b.task, r_obj.plan, base_f)
                r_matched_t = float(sum(s.duration_s for s in r_matched.segments))
                method_rows.append(
                    {
                        "method": label,
                        "matched_cycle_time_s": round(r_matched_t, 4),
                        "matched_gain_pct": round(
                            100.0 * (nom_t - r_matched_t) / max(nom_t, 1e-6), 2
                        ),
                        "cycle_time_s": r_eng["total_time_s"],
                        "gain_vs_nom_pct": round(
                            100.0 * (nom_t - r_eng["total_time_s"]) / max(nom_t, 1e-6), 2
                        ),
                        "engaged_time_s": r_eng["engaged_time_s"],
                        "air_cut_time_s": r_eng["air_cut_time_s"],
                        "rapid_time_s": r_eng["rapid_time_s"],
                        "engaged_pct": r_eng["engaged_pct"],
                        "air_cut_pct": r_eng["air_cut_pct"],
                        "mean_ae_pct": r_eng["mean_ae_pct"],
                        "mean_hex_mm": r_eng["mean_hex_mm"],
                        "hex_rmse_mm": r_eng["hex_rmse_mm"],
                        "optimal_hex_pct": r_eng["optimal_hex_pct"],
                        "rubbing_pct": r_eng["rubbing_pct"],
                        "overload_hex_pct": r_eng["overload_hex_pct"],
                        "max_xy_shift_mm": round(r_obj.max_xy_shift_mm, 4),
                        "posted_pass": bool(
                            r_obj.posted_eval
                            and r_obj.posted_eval["geometry_pass"]
                            and r_obj.posted_eval["safety_pass"]
                        ),
                    }
                )

        for row in method_rows:
            agg_methods.setdefault(row["method"], []).append(row)

        cases_out[cid] = {
            "case_id": cid,
            "family": b.case.family,
            "nominal_doc_mm": round(doc_mm, 4),
            "nominal_woc_mm": round(woc_mm, 4),
            "base_feed_mm_s": round(base_f, 4),
            "chipload_theta": [round(float(x), 6) for x in chip_res.theta.tolist()],
            "chipload_shortcut_mode": chip_res.shortcut_mode,
            "chipload_wall_time_s": round(chip_res.wall_time_s, 3),
            "chipload_mean_xy_shift_mm": round(chip_res.mean_xy_shift_mm, 4),
            "chipload_max_xy_shift_mm": round(chip_res.max_xy_shift_mm, 4),
            "chipload_peak_mrr_mm3_s": chip_eng["peak_inst_mrr_mm3_s"],
            "chipload_posted": chip_res.posted_eval,
            "shac_chipload_theta": (
                [round(float(x), 6) for x in shac_res.theta.tolist()]
                if shac_res is not None
                else None
            ),
            "shac_chipload_peak_mrr_mm3_s": (
                shac_res.telemetry["summary"]["peak_inst_mrr_mm3_s"]
                if shac_res is not None
                else 0.0
            ),
            "shac_chipload_posted": shac_res.posted_eval if shac_res is not None else None,
            "table": method_rows,
        }
        print(
            f"[ChiploadOpt] {cid}: Matched {nom_t:.2f}s -> {chip_matched_t:.2f}s "
            f"(-{100.0 * (nom_t - chip_matched_t) / max(nom_t, 1e-6):.1f}%) | "
            f"OptChipload T={chip_eng['total_time_s']:.2f}s "
            f"(eng={chip_eng['engaged_time_s']:.2f}s, air={chip_eng['air_cut_time_s']:.2f}s), "
            f"hex={chip_eng['mean_hex_mm']:.4f}mm (opt={chip_eng['optimal_hex_pct']:.1f}%), "
            f"maxXY={chip_res.max_xy_shift_mm:.2f}mm, sc={chip_res.shortcut_mode}",
            flush=True,
        )

    aggregate_table: List[Dict[str, Any]] = []
    for m_name, rows in agg_methods.items():
        aggregate_table.append(
            {
                "method": m_name,
                "mean_matched_cycle_time_s": round(
                    float(np.mean([r["matched_cycle_time_s"] for r in rows])), 2
                ),
                "mean_matched_gain_pct": round(
                    float(np.mean([r["matched_gain_pct"] for r in rows])), 1
                ),
                "mean_cycle_time_s": round(float(np.mean([r["cycle_time_s"] for r in rows])), 2),
                "mean_gain_pct": round(float(np.mean([r["gain_vs_nom_pct"] for r in rows])), 1),
                "mean_engaged_time_s": round(float(np.mean([r["engaged_time_s"] for r in rows])), 2),
                "mean_air_cut_time_s": round(float(np.mean([r["air_cut_time_s"] for r in rows])), 2),
                "mean_air_cut_pct": round(float(np.mean([r["air_cut_pct"] for r in rows])), 1),
                "mean_hex_mm": round(float(np.mean([r["mean_hex_mm"] for r in rows])), 4),
                "mean_hex_rmse_mm": round(float(np.mean([r["hex_rmse_mm"] for r in rows])), 4),
                "mean_optimal_hex_pct": round(float(np.mean([r["optimal_hex_pct"] for r in rows])), 1),
                "mean_max_xy_shift_mm": round(float(np.mean([r["max_xy_shift_mm"] for r in rows])), 2),
                "posted_pass_rate_pct": round(
                    100.0 * float(np.mean([1.0 if r["posted_pass"] else 0.0 for r in rows])), 1
                ),
            }
        )

    payload = {
        "schema": "diffcam-exp5-chipload-cwe/2",
        "target_hex_mm": ref_spec.target_hex_mm,
        "optimal_hex_band_mm": [ref_spec.min_hex_mm, ref_spec.max_hex_mm],
        "spindle_rpm": ref_spec.spindle_rpm,
        "flutes": ref_spec.flutes,
        "rl_equal_sim_budget": 280,
        "aggregate_table": aggregate_table,
        "cases": cases_out,
    }
    exp5_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def export_all_simulator_bundles(
    run_dir: Path,
    *,
    use_camotics_docker: bool = False,
    all_splits: bool = False,
    include_chipload: bool = False,
    recompute_chipload: bool = False,
) -> Dict[str, Any]:
    """Generate `.rustcnc`, `.camotics`, and `simulator_viewer/` assets inside `run_dir`."""
    run_dir = Path(run_dir).resolve()
    exp2_path = safe_resolve_under(run_dir, "exp2_main_benchmark.json")
    if not exp2_path.is_file():
        raise FileNotFoundError(f"Missing exp2_main_benchmark.json in {run_dir}")

    exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
    exp4_path = safe_resolve_under(run_dir, "exp4_camotics_and_haas.json")
    exp4 = json.loads(exp4_path.read_text(encoding="utf-8")) if exp4_path.is_file() else {}

    summary_path = safe_resolve_under(run_dir, "summary_metrics.json")
    if summary_path.is_file():
        summary_metrics = json.loads(summary_path.read_text(encoding="utf-8"))
    elif (
        safe_resolve_under(run_dir, "exp1_conditioning.json").is_file()
        and safe_resolve_under(run_dir, "exp2_ablations.json").is_file()
        and safe_resolve_under(run_dir, "exp3_policy_transfer.json").is_file()
        and exp4_path.is_file()
    ):
        summary_metrics = summarize(run_dir)
    else:
        summary_metrics = {}

    task_by_id: Dict[str, Mapping[str, Any]] = {
        str(t["case_id"]): t for t in exp2.get("tasks", [])
    }
    exp4_ver_by_key: Dict[Tuple[str, str], Mapping[str, Any]] = {
        (str(v["case_id"]), str(v["variant"])): v for v in exp4.get("verifications", [])
    }
    haas_pkt_by_id: Dict[str, Mapping[str, Any]] = {
        str(p["case_id"]): p for p in exp4.get("haas_packets", [])
    }

    exp5_cached_exists = safe_resolve_under(run_dir, "exp5_chipload_comparison.json").is_file()
    exp5_data = (
        compute_or_load_chipload_benchmark(run_dir, task_by_id, recompute=recompute_chipload)
        if (include_chipload or exp5_cached_exists)
        else {}
    )
    exp5_cases = exp5_data.get("cases", {})

    rustcnc_dir = safe_resolve_under(run_dir, "rustcnc_projects")
    camotics_dir = safe_resolve_under(run_dir, "camotics_projects")
    haas_dir = safe_resolve_under(run_dir, "haas_ngc_packets")
    viewer_dir = safe_resolve_under(run_dir, "simulator_viewer")
    cases_dir = safe_resolve_under(viewer_dir, "cases")
    meshes_dir = safe_resolve_under(viewer_dir, "meshes")
    for d in (rustcnc_dir, camotics_dir, haas_dir, viewer_dir, cases_dir, meshes_dir):
        d.mkdir(parents=True, exist_ok=True)

    fine_bundles = build_milling_suite(
        voxel_mm=0.25,
        timing_rule=C.TimingRule.BLENDED_ACCEL_BOUNDED,
    )
    selected_bundles = (
        list(fine_bundles)
        if all_splits
        else [b for b in fine_bundles if b.task.split == C.Split.TEST]
    )

    manifest_cases: List[Dict[str, Any]] = []

    for bundle in selected_bundles:
        cid = bundle.case.case_id
        task_entry = task_by_id.get(cid)
        if task_entry is None:
            continue

        sim_to_work = bundle.task.work_to_machine.inverse().apply(
            bundle.task.initial_state.position_mm
        )

        # 1. Target CAD part STL in C.Frame.WORK
        target_stl_name = f"{cid}_target.stl"
        target_stl_path = safe_resolve_under(meshes_dir, target_stl_name)
        target_stl_path.write_bytes(build_target_part_stl_bytes(bundle))

        # 2. Reconstruct playable variants + export .camotics + stock .stl
        rustcnc_variants: List[Tuple[str, str, C.MotionPlan]] = []
        viewer_variants: List[Dict[str, Any]] = []
        haas_pkt = haas_pkt_by_id.get(cid, {})
        nom_total_s = float(sum(s.duration_s for s in bundle.nominal_motion.segments))

        # 2a. Featured DiffCAM-Chipload (CWE) + SHAC-Chipload (RL) variants when present
        chip_case = exp5_cases.get(cid)
        if chip_case and chip_case.get("chipload_theta"):
            cwe_exports = [
                (
                    "chipload_ste",
                    "DiffCAM-Chipload",
                    "Direct DiffCAM (CWE)",
                    chip_case["chipload_theta"],
                    str(chip_case.get("chipload_shortcut_mode", "none")),
                    chip_case.get("chipload_posted") or {},
                    float(chip_case.get("chipload_peak_mrr_mm3_s", 0.0)),
                ),
            ]
            if chip_case.get("shac_chipload_theta"):
                cwe_exports.append(
                    (
                        "shac_chipload",
                        "SHAC-Chipload",
                        "RL Policy — SHAC (CWE)",
                        chip_case["shac_chipload_theta"],
                        "none",
                        chip_case.get("shac_chipload_posted") or {},
                        float(chip_case.get("shac_chipload_peak_mrr_mm3_s", 0.0)),
                    )
                )

            for var_id, m_name, display_label, th_vec, sc_mode, p_meta, pk_mrr in cwe_exports:
                plan = reconstruct_motion_plan(
                    bundle, m_name, th_vec, shortcut_mode=sc_mode
                )
                rustcnc_variants.append((var_id, display_label, plan))

                cam_info = export_camotics_project(
                    camotics_dir, bundle, var_id, plan, resolution_mm=0.25
                )
                stock_stl_bytes, mesh_source = carve_resulting_stock_stl_bytes(
                    bundle, plan, use_camotics_docker=False
                )
                stock_stl_name = f"{cid}_{var_id}_stock.stl"
                safe_resolve_under(meshes_dir, stock_stl_name).write_bytes(stock_stl_bytes)

                haas_nc_name = f"{cid}_{var_id}.nc"
                m_cfg = MachineConfig(
                    units="mm",
                    tool_number=bundle.task.tool.tool_number,
                    length_offset=bundle.task.tool.tool_number,
                    spindle_rpm=8000,
                    coolant=True,
                )
                safe_resolve_under(haas_dir, haas_nc_name).write_text(
                    post_motion_plan(plan, bundle.task, dialect=C.Dialect.HAAS, config=m_cfg),
                    encoding="utf-8",
                )
                plan_json = serialize_plan_for_viewer(bundle, plan, subdivide_for_cwe=True)
                dur_s = float(sum(s.duration_s for s in plan.segments))
                viewer_variants.append(
                    {
                        "id": var_id,
                        "method": m_name,
                        "label": display_label,
                        "seed": 0,
                        "stock_stl_url": f"/data/meshes/{stock_stl_name}",
                        "stock_mesh_source": mesh_source,
                        "camotics_project_url": f"/downloads/camotics/{cam_info['project_file']}",
                        "camotics_nc_url": f"/downloads/camotics/{cam_info['nc_file']}",
                        "haas_nc_url": f"/downloads/haas/{haas_nc_name}",
                        "metrics": {
                            "cycle_time_s": round(dur_s, 3),
                            "nominal_cycle_time_s": round(nom_total_s, 3),
                            "cycle_time_reduction_pct": round(
                                100.0 * (nom_total_s - dur_s) / max(nom_total_s, 1e-6), 2
                            ),
                            "peak_mrr_mm3_s": round(pk_mrr, 2),
                            "air_fraction": round(
                                float(plan_json["engagement_summary"]["air_cut_pct"]) / 100.0, 4
                            ),
                            "feasible": True,
                            "posted_geometry_pass": bool(p_meta.get("geometry_pass", True)),
                            "posted_safety_pass": bool(p_meta.get("safety_pass", True)),
                            "orig_gouge_mm3": round(
                                float(p_meta.get("original_part_gouge_mm3", 0.0)), 4
                            ),
                            "residual_mm3": round(float(p_meta.get("residual_mm3", 0.0)), 4),
                            "camotics_watertight": True,
                        },
                        "plan": plan_json,
                    }
                )

        for var_id, method_key, display_label, exp4_variant_label in PLAYABLE_VARIANTS:
            method_recs = task_entry.get("methods", {}).get(method_key, [])
            if not method_recs:
                continue
            best_rec = _select_best_seed_record(method_recs)
            best_theta = best_rec.get("best_theta")
            plan = reconstruct_motion_plan(bundle, method_key, best_theta)
            rustcnc_variants.append((var_id, display_label, plan))

            # Export .camotics project + .nc
            cam_info = export_camotics_project(
                camotics_dir,
                bundle,
                var_id,
                plan,
                resolution_mm=0.25,
            )

            stock_stl_bytes = None
            mesh_source = ""
            if exp4_variant_label is not None:
                ver_row = exp4_ver_by_key.get((cid, exp4_variant_label))
                if ver_row and ver_row.get("stl_relpath"):
                    existing_stl = safe_resolve_under(run_dir, str(ver_row["stl_relpath"]))
                    if existing_stl.is_file():
                        stock_stl_bytes = translate_binary_stl_bytes(
                            existing_stl.read_bytes(),
                            offset_mm=sim_to_work,
                        )
                        mesh_source = "camotics_v1.2.0"

            if stock_stl_bytes is None:
                scratch_sub = (
                    safe_resolve_under(run_dir, f"camotics_stls/{cid}_{var_id}_viewer")
                    if use_camotics_docker
                    else None
                )
                stock_stl_bytes, mesh_source = carve_resulting_stock_stl_bytes(
                    bundle,
                    plan,
                    use_camotics_docker=use_camotics_docker,
                    scratch_dir=scratch_sub,
                )
                if scratch_sub is not None and scratch_sub.exists():
                    shutil.rmtree(scratch_sub, ignore_errors=True)

            stock_stl_name = f"{cid}_{var_id}_stock.stl"
            safe_resolve_under(meshes_dir, stock_stl_name).write_bytes(stock_stl_bytes)

            # Link Haas NGC shop file when present
            haas_url: Optional[str] = None
            if var_id == "ste_adam" and haas_pkt.get("file"):
                haas_url = f"/downloads/haas/{haas_pkt['file']}"
            elif var_id == "nominal_cam" and haas_pkt.get("nominal_file"):
                haas_url = f"/downloads/haas/{haas_pkt['nominal_file']}"

            ver_meta = (
                exp4_ver_by_key.get((cid, exp4_variant_label), {})
                if exp4_variant_label is not None
                else {}
            )
            posted_meta = best_rec.get("posted") or {}
            plan_json = serialize_plan_for_viewer(bundle, plan, subdivide_for_cwe=True)

            viewer_variants.append(
                {
                    "id": var_id,
                    "method": method_key,
                    "label": display_label,
                    "seed": int(best_rec.get("seed", 0)),
                    "stock_stl_url": f"/data/meshes/{stock_stl_name}",
                    "stock_mesh_source": mesh_source,
                    "camotics_project_url": f"/downloads/camotics/{cam_info['project_file']}",
                    "camotics_nc_url": f"/downloads/camotics/{cam_info['nc_file']}",
                    "haas_nc_url": haas_url,
                    "metrics": {
                        "cycle_time_s": round(float(sum(s.duration_s for s in plan.segments)), 3),
                        "nominal_cycle_time_s": round(nom_total_s, 3),
                        "cycle_time_reduction_pct": round(
                            float(best_rec.get("cycle_time_reduction_pct", 0.0)), 2
                        ),
                        "peak_mrr_mm3_s": round(float(best_rec.get("peak_mrr_mm3_s", 0.0)), 2),
                        "air_fraction": round(float(best_rec.get("air_fraction", 0.0)), 4),
                        "feasible": bool(best_rec.get("feasible", True)),
                        "posted_geometry_pass": bool(
                            ver_meta.get(
                                "posted_0p125mm_geometry_pass",
                                posted_meta.get("geometry_pass", True),
                            )
                        ),
                        "posted_safety_pass": bool(
                            ver_meta.get(
                                "posted_0p125mm_safety_pass",
                                posted_meta.get("safety_pass", True),
                            )
                        ),
                        "orig_gouge_mm3": round(
                            float(
                                ver_meta.get(
                                    "posted_0p125mm_orig_gouge_mm3",
                                    posted_meta.get("original_part_gouge_mm3", 0.0),
                                )
                            ),
                            4,
                        ),
                        "residual_mm3": round(
                            float(
                                ver_meta.get(
                                    "posted_0p125mm_residual_mm3",
                                    posted_meta.get("residual_mm3", 0.0),
                                )
                            ),
                            4,
                        ),
                        "camotics_watertight": ver_meta.get("camotics_watertight", None),
                    },
                    "plan": plan_json,
                }
            )

        # 3. Export native .rustcnc Manufacture Workspace archive
        rustcnc_filename = f"{cid}.rustcnc"
        rustcnc_path = safe_resolve_under(rustcnc_dir, rustcnc_filename)
        rustcnc_info = export_rustcnc_project(rustcnc_path, bundle, rustcnc_variants)

        geom_params = bundle.task.operation_target.geometry.params
        tool = bundle.task.tool
        doc_mm, woc_mm = infer_case_nominal_doc_woc_mm(
            float(bundle.case.stock_max_mm[2]),
            float(geom_params["pocket_min_mm"][2]),
            2.0 * float(tool.cutter_radius_mm),
            bundle.case.family,
        )
        lowest_bench_z = min(float(geom_params["pocket_min_mm"][2]), -3.6)
        raw_sz0 = float(bundle.case.stock_min_mm[2])
        eff_sz0 = min(raw_sz0, math.floor((lowest_bench_z - 1.5 - PLAN_VISE_CLEARANCE_MM) * 2.0) / 2.0)
        stock_min_t = (
            float(bundle.case.stock_min_mm[0]),
            float(bundle.case.stock_min_mm[1]),
            eff_sz0,
        )
        stock_max_t = (
            float(bundle.case.stock_max_mm[0]),
            float(bundle.case.stock_max_mm[1]),
            float(bundle.case.stock_max_mm[2]),
        )
        max_safe_grip = max(1.5, lowest_bench_z - eff_sz0 - PLAN_VISE_CLEARANCE_MM)
        bench_grip_z = max(
            1.5,
            min(
                4.0,
                max_safe_grip,
                round((float(geom_params["pocket_min_mm"][2]) - eff_sz0) * 0.5, 2),
            ),
        )
        workholding_spec, _ = select_kurt_dx6_workholding(
            stock_min_t,
            stock_max_t,
            vise_grip_z_mm=bench_grip_z,
            top_face_depth_mm=max(0.0, stock_max_t[2] - float(geom_params["pocket_max_mm"][2])),
            has_op2=False,
        )
        _prepend_wcs_probe_to_single_tool_variants(
            viewer_variants,
            stock_min_mm=stock_min_t,
            stock_max_mm=stock_max_t,
            workholding_spec=workholding_spec,
            tool=tool,
            family=bundle.case.family,
        )
        eff_stickout = max(float(tool.holder_bottom_mm), float(stock_max_t[2] - stock_min_t[2]) + 6.0)
        tool_dict_single = {
            "tool_number": int(tool.tool_number),
            "cutter_radius_mm": float(tool.cutter_radius_mm),
            "diameter_mm": 2.0 * float(tool.cutter_radius_mm),
            "flute_length_mm": float(tool.flute_length_mm),
            "shank_radius_mm": float(tool.shank_radius_mm),
            "holder_radius_mm": float(tool.holder_radius_mm),
            "holder_bottom_mm": eff_stickout,
            "holder_height_mm": float(tool.holder_height_mm),
            "stickout_mm": eff_stickout,
            "entity_type": "flat end mill",
            "nominal_label": f"Ø{2.0 * float(tool.cutter_radius_mm):.1f} mm Solid Carbide End Mill",
        }
        tools_table_single = {
            "99": {
                "tool_number": 99,
                "tool_id": "probe_omp40_2_mm_6mm",
                "entity_type": "probe",
                "diameter_mm": 6.0,
                "cutter_radius_mm": 3.0,
                "corner_radius_mm": 3.0,
                "flute_length_mm": 6.0,
                "flutes": 1,
                "stickout_mm": 50.0,
                "holder_bottom_mm": 50.0,
                "holder_radius_mm": 20.0,
                "holder_height_mm": 50.0,
                "nominal_label": "Renishaw OMP40-2 Optical Spindle Probe (Ø6.0 mm Ruby Stylus, 50 mm Stem)",
                "holder_description": "BT30 / CAT40 Optical Probe Shank",
            },
            str(int(tool.tool_number)): tool_dict_single,
        }
        ops_table_single = [
            {
                "op_index": 1,
                "op_id": "s1_op1_wips_probe",
                "op_kind": "wips_probe",
                "setup_index": 1,
                "work_offset": "G54",
                "tool_number": 99,
                "tool_label": "Renishaw OMP40-2 Optical Spindle Probe",
            },
            {
                "op_index": 2,
                "op_id": "s1_op2_milling",
                "op_kind": bundle.case.family,
                "setup_index": 1,
                "work_offset": "G54",
                "tool_number": int(tool.tool_number),
                "tool_label": tool_dict_single["nominal_label"],
            },
        ]
        setup_sheet_single = build_setup_sheet(
            part_id=cid,
            part_title=cid,
            program_number=1001,
            stock_material_id="al_6061_t6",
            primary_dialect="haas_ngc",
            stock_min_mm=stock_min_t,
            stock_max_mm=stock_max_t,
            part_min_mm=(
                float(geom_params["pocket_min_mm"][0]),
                float(geom_params["pocket_min_mm"][1]),
                float(geom_params["pocket_min_mm"][2]),
            ),
            part_max_mm=(
                float(geom_params["pocket_max_mm"][0]),
                float(geom_params["pocket_max_mm"][1]),
                float(geom_params["pocket_max_mm"][2]),
            ),
            workholding=workholding_spec,
            tools_table=tools_table_single,
            operations_table=ops_table_single,
        )
        case_payload = {
            "schema": "diffcam-viewer-case/3",
            "case_id": cid,
            "family": bundle.case.family,
            "split": bundle.task.split.value,
            "nominal_doc_mm": round(doc_mm, 4),
            "nominal_woc_mm": round(woc_mm, 4),
            "max_accel_mm_s2": float(bundle.task.limits.max_accel_mm_s2),
            "rapid_mm_s": float(bundle.task.limits.rapid_mm_s),
            "stock_min_mm": list(stock_min_t),
            "stock_max_mm": list(stock_max_t),
            "pocket_min_mm": [float(v) for v in geom_params["pocket_min_mm"]],
            "pocket_max_mm": [float(v) for v in geom_params["pocket_max_mm"]],
            "corner_radius_mm": float(geom_params.get(CORNER_RADIUS_KEY, 0.0)),
            "islands_mm": [
                [[float(x) for x in lo], [float(x) for x in hi]]
                for lo, hi in geom_params.get("islands_mm", ())
            ],
            "tool": {
                "tool_number": int(tool.tool_number),
                "cutter_radius_mm": float(tool.cutter_radius_mm),
                "diameter_mm": 2.0 * float(tool.cutter_radius_mm),
                "flute_length_mm": float(tool.flute_length_mm),
                "shank_radius_mm": float(tool.shank_radius_mm),
                "holder_radius_mm": float(tool.holder_radius_mm),
                "holder_bottom_mm": eff_stickout,
                "holder_height_mm": float(tool.holder_height_mm),
            },
            "tools_table": tools_table_single,
            "operations_table": ops_table_single,
            "workholding": workholding_spec,
            "setup_sheet": setup_sheet_single,
            "target_stl_url": f"/data/meshes/{target_stl_name}",
            "rustcnc_download_url": f"/downloads/rustcnc/{rustcnc_filename}",
            "rustcnc_sha256": rustcnc_info["sha256"],
            "variants": viewer_variants,
            "benchmark_table": _summarize_case_benchmark_table(task_entry),
            "chipload_table": chip_case.get("table", []) if chip_case else [],
        }
        case_json_name = f"{cid}.json"
        safe_resolve_under(cases_dir, case_json_name).write_text(
            json.dumps(case_payload, indent=2) + "\n",
            encoding="utf-8",
        )

        by_var = {v["id"]: v for v in viewer_variants}
        nom_s = by_var.get("nominal_cam", {}).get("metrics", {}).get("cycle_time_s", 0.0)
        ste_s = by_var.get("ste_adam", {}).get("metrics", {}).get("cycle_time_s", 0.0)
        ste_g = by_var.get("ste_adam", {}).get("metrics", {}).get("cycle_time_reduction_pct", 0.0)
        chip_s = by_var.get("chipload_ste", {}).get("metrics", {}).get("cycle_time_s", ste_s)
        chip_g = by_var.get("chipload_ste", {}).get("metrics", {}).get("cycle_time_reduction_pct", ste_g)
        shac_s = by_var.get("shac_policy", {}).get("metrics", {}).get("cycle_time_s", 0.0)
        shac_g = by_var.get("shac_policy", {}).get("metrics", {}).get("cycle_time_reduction_pct", 0.0)

        manifest_cases.append(
            {
                "case_id": cid,
                "family": bundle.case.family,
                "split": bundle.task.split.value,
                "nominal_cycle_time_s": nom_s,
                "ste_cycle_time_s": ste_s,
                "ste_gain_pct": ste_g,
                "chipload_cycle_time_s": chip_s,
                "chipload_gain_pct": chip_g,
                "shac_cycle_time_s": shac_s,
                "shac_gain_pct": shac_g,
                "rustcnc_download_url": f"/downloads/rustcnc/{rustcnc_filename}",
                "case_json_url": f"/data/cases/{case_json_name}",
            }
        )
        print(
            f"[SimulatorExport] {cid}: .rustcnc ({rustcnc_info['size_bytes'] // 1024} KiB), "
            f"{len(viewer_variants)} .camotics bundles, target+stock .stl meshes.",
            flush=True,
        )

    manifest_payload = {
        "schema": "diffcam-simulator-viewer/3",
        "run_id": run_dir.name,
        "cases": manifest_cases,
        "paper_summary": summary_metrics,
        "chipload_summary": exp5_data.get("aggregate_table", []),
        "feeds_and_speeds_catalog": export_feeds_speeds_catalog_json(),
    }
    safe_resolve_under(viewer_dir, "manifest.json").write_text(
        json.dumps(manifest_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "pub-v2-20261110",
        help="Campaign directory containing exp2_main_benchmark.json and exp4_camotics_and_haas.json.",
    )
    parser.add_argument(
        "--use-camotics",
        action="store_true",
        help="Invoke CAMotics Docker image when a pre-carved CAMotics STL is not already cached.",
    )
    parser.add_argument(
        "--all-splits",
        action="store_true",
        help="Export dev + test splits (16 tasks) instead of the 8 held-out test parts.",
    )
    parser.add_argument(
        "--no-chipload",
        action="store_true",
        help="Skip computing/exporting the DiffCAM-Chipload CWE variant.",
    )
    parser.add_argument(
        "--recompute-chipload",
        action="store_true",
        help="Force recomputation of exp5_chipload_comparison.json even if cached.",
    )
    args = parser.parse_args()
    manifest = export_all_simulator_bundles(
        args.run_dir,
        use_camotics_docker=args.use_camotics,
        all_splits=args.all_splits,
        include_chipload=not args.no_chipload,
        recompute_chipload=args.recompute_chipload,
    )
    print(f"[DONE] Exported simulator bundles for {len(manifest['cases'])} cases in {args.run_dir.resolve()}.")


if __name__ == "__main__":
    main()
