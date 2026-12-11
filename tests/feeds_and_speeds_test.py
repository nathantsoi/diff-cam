# SPDX-License-Identifier: MIT
"""Unit tests for the clean-room feeds, speeds, chip-load, and limit solver."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from cam.feeds_and_speeds import (
    DEFAULT_MACHINE_PROFILE_ID,
    INCH_MM,
    MACHINE_PRESETS,
    STOCK_MATERIALS,
    TOOL_MATERIALS,
    CutterGeometrySpec,
    MachineEnvelopeSpec,
    available_spindle_power_kw,
    available_spindle_torque_nm,
    compute_feeds_and_speeds,
    compute_nominal_base_ipt_in,
    export_feeds_speeds_catalog_json,
    lookup_endmill_reference_ipt_in,
    radial_chip_thinning_multiplier,
    resolve_machine_profile,
)
from cam.physics_optimizer import (
    MillingStrategy,
    OptimizationGoal,
    evaluate_milling_point,
    optimize_milling_engagement,
    solve_segment_feed_band,
)
from cam.probing import make_probing_config, recommend_standard_parallel


def test_worked_baseline_example_parity() -> None:
    """Verify exact numerical match against Section 5 worked baseline example."""
    # Solid uncoated carbide end mill, D = 0.25 in (6.35 mm), 30-deg helix,
    # Mild Steel / A36 (ipt_carbide = 0.00276 in/tooth).
    cutter = CutterGeometrySpec(
        diameter_mm=0.25 * INCH_MM,
        flutes=4,
        helix_deg=30.0,
        slot_ipt_factor=0.80,
        stickout_mm=16.0,
        shank_diameter_mm=0.25 * INCH_MM,
    )
    stock = STOCK_MATERIALS["steel_1018"]
    tool = TOOL_MATERIALS["carbide_uncoated"]

    assert lookup_endmill_reference_ipt_in(0.25) == pytest.approx(0.00130, rel=1e-12)
    assert lookup_endmill_reference_ipt_in(0.50) == pytest.approx(0.00285, rel=1e-12)

    # Non-slotting WOC = 0.1 D -> slot_factor = 1.0
    woc_light_mm = 0.10 * cutter.diameter_mm
    fz_base_in, slot_fac = compute_nominal_base_ipt_in(stock, tool, cutter, woc_light_mm)
    assert slot_fac == pytest.approx(1.0, rel=1e-12)
    assert fz_base_in == pytest.approx(0.001258947368, rel=1e-9)

    r_thin = radial_chip_thinning_multiplier(woc_light_mm, cutter.diameter_mm)
    assert r_thin == pytest.approx(1.6666666667, rel=1e-9)
    assert fz_base_in * r_thin == pytest.approx(0.002098245614, rel=1e-9)

    # Full slotting WOC = 1.0 D -> slot_ipt_factor = 0.80
    fz_slot_in, slot_full = compute_nominal_base_ipt_in(
        stock, tool, cutter, cutter.diameter_mm
    )
    assert slot_full == pytest.approx(0.80, rel=1e-12)
    assert fz_slot_in == pytest.approx(0.001007157895, rel=1e-9)


def test_aggressiveness_material_and_tool_scaling() -> None:
    """Verify cutting speed responds monotonically to aggressiveness, material, and tool."""
    cutter = CutterGeometrySpec(diameter_mm=5.0, flutes=3, stickout_mm=14.0)
    machine = MachineEnvelopeSpec(max_rpm=8000.0, max_feed_mm_s=60.0)

    r_low = compute_feeds_and_speeds(
        "al_6061_t6", "carbide_coated", cutter, machine, doc_mm=3.0, woc_mm=1.75, aggressiveness=0.5
    )
    r_nom = compute_feeds_and_speeds(
        "al_6061_t6", "carbide_coated", cutter, machine, doc_mm=3.0, woc_mm=1.75, aggressiveness=1.0
    )
    r_high = compute_feeds_and_speeds(
        "al_6061_t6", "carbide_coated", cutter, machine, doc_mm=3.0, woc_mm=1.75, aggressiveness=1.5
    )
    assert r_low.feed_mm_s < r_nom.feed_mm_s < r_high.feed_mm_s
    assert 0.025 <= r_nom.chip_thickness_mm <= 0.055

    # Harder / tougher alloys command lower RPM and chip load than 6061-T6
    r_steel = compute_feeds_and_speeds(
        "steel_1018", "carbide_coated", cutter, machine, doc_mm=3.0, woc_mm=1.0, aggressiveness=1.0
    )
    r_ti = compute_feeds_and_speeds(
        "ti_6al4v", "carbide_coated", cutter, machine, doc_mm=3.0, woc_mm=0.8, aggressiveness=1.0
    )
    assert r_ti.spindle_rpm < r_steel.spindle_rpm <= r_nom.spindle_rpm
    assert r_ti.chip_thickness_mm < r_steel.chip_thickness_mm < r_nom.chip_thickness_mm

    # HSS runs slower than Coated Carbide on the same steel workpiece
    r_hss = compute_feeds_and_speeds(
        "steel_1018", "hss_m2", cutter, machine, doc_mm=3.0, woc_mm=1.0, aggressiveness=1.0
    )
    assert r_hss.spindle_rpm < r_steel.spindle_rpm
    assert r_hss.feed_mm_s < r_steel.feed_mm_s


def test_deflection_and_doc_load_constraints_bind_under_heavy_stickout() -> None:
    """Deep axial DOC + long stickout should trigger Tool Deflection clamping."""
    long_cutter = CutterGeometrySpec(diameter_mm=5.0, flutes=3, flute_length_mm=20.0, stickout_mm=32.0)
    res = compute_feeds_and_speeds(
        "steel_4140",
        "carbide_coated",
        long_cutter,
        doc_mm=6.0,
        woc_mm=3.5,
        aggressiveness=1.6,
    )
    assert res.constraint_feed_scale < 1.0
    assert res.active_limit == "Tool Deflection"
    assert res.deflection_mm <= res.max_deflection_mm

    catalog = export_feeds_speeds_catalog_json()
    assert len(catalog["stock_materials"]) == 8
    assert len(catalog["tool_materials"]) == 4


def test_python_and_viewer_js_feeds_speeds_exact_parity() -> None:
    """Verify exact numerical parity between Python cam/feeds_and_speeds.py and viewer/app.js."""
    import json
    import shutil
    import subprocess
    from dataclasses import asdict
    from pathlib import Path

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")

    app_js = Path(__file__).resolve().parents[1] / "viewer" / "app.js"
    probes = [
        ("al_6061_t6", "carbide_coated", 3.0, 0.60, 1.00, 14.0),
        ("al_6061_t6", "carbide_coated", 3.0, 5.00, 1.00, 14.0),
        ("delrin_pom", "carbide_uncoated", 4.0, 2.25, 1.65, 14.0),
        ("steel_1018", "cobalt_m42", 2.5, 1.20, 0.85, 14.0),
        ("ss_304", "hss_m2", 2.0, 0.75, 0.60, 14.0),
        ("ti_6al4v", "carbide_coated", 2.5, 0.50, 1.25, 14.0),
        ("steel_4140", "carbide_coated", 6.0, 3.50, 1.60, 32.0),
    ]

    js_script = """
    const fsMod = require(process.argv[1]);
    const probes = JSON.parse(process.argv[2]);
    const results = probes.map((p) =>
      fsMod.computeFeedsAndSpeeds({
        stock_material_id: p.stock,
        tool_material_id: p.tool,
        cutter: p.cutter,
        doc_mm: p.doc_mm,
        woc_mm: p.woc_mm,
        aggressiveness: p.aggr,
      })
    );
    const samplePlan = {
      segments: [
        { kind: "cut", engaged: false, hex_mm: 0.0, feed_mm_s: 35.0, start: [0, 0, 0], end: [5, 0, 0] },
        { kind: "cut", engaged: true, hex_mm: 0.024, feed_mm_s: 14.0, start: [5, 0, 0], end: [10, 0, 0] },
        { kind: "cut", engaged: true, hex_mm: 0.041, feed_mm_s: 19.0, start: [10, 0, 0], end: [15, 0, 0] },
      ],
    };
    const tight = fsMod.computeTightColorRange([samplePlan], "chipload");
    const tubeThin = fsMod.buildThickPathTubeGeometry(samplePlan.segments, false, 0.12, () => [1, 0, 0]);
    const tubeWide = fsMod.buildThickPathTubeGeometry(samplePlan.segments, false, 0.36, () => [1, 0, 0]);
    console.log(JSON.stringify({
      results,
      tight,
      thinMaxY: Math.max(...Array.from(tubeThin.positions.filter((_, i) => i % 3 === 1))),
      wideMaxY: Math.max(...Array.from(tubeWide.positions.filter((_, i) => i % 3 === 1))),
      totalVerts: tubeWide.totalVerts,
    }));
    """

    req_payload = []
    py_results = []
    for stock_id, tool_id, doc_mm, woc_mm, aggr, stickout_mm in probes:
        cutter = CutterGeometrySpec(
            diameter_mm=5.0,
            flutes=3,
            flute_length_mm=max(12.0, doc_mm + 4.0),
            stickout_mm=stickout_mm,
        )
        py_results.append(
            compute_feeds_and_speeds(
                stock_id, tool_id, cutter=cutter, doc_mm=doc_mm, woc_mm=woc_mm, aggressiveness=aggr
            )
        )
        req_payload.append(
            {
                "stock": stock_id,
                "tool": tool_id,
                "cutter": asdict(cutter),
                "doc_mm": doc_mm,
                "woc_mm": woc_mm,
                "aggr": aggr,
            }
        )

    proc = subprocess.run(
        ["node", "-e", js_script, str(app_js), json.dumps(req_payload)],
        check=True,
        capture_output=True,
        text=True,
    )
    js_out = json.loads(proc.stdout)

    for py_r, js_r in zip(py_results, js_out["results"]):
        assert js_r["spindle_rpm"] == pytest.approx(py_r.spindle_rpm, abs=1e-4)
        assert js_r["feed_mm_s"] == pytest.approx(py_r.feed_mm_s, abs=1e-4)
        assert js_r["chip_thickness_mm"] == pytest.approx(py_r.chip_thickness_mm, abs=1e-6)
        assert js_r["deflection_mm"] == pytest.approx(py_r.deflection_mm, abs=1e-5)
        assert js_r["active_limit"] == py_r.active_limit

    # Tight color range excludes unengaged 0.0 air segments so [0.024, 0.041] spans [0, 1]
    assert js_out["tight"]["min"] == pytest.approx(0.024, abs=1e-6)
    assert js_out["tight"]["max"] == pytest.approx(0.041, abs=1e-6)
    assert js_out["tight"]["constant"] is False
    # Thick 3D path tube scales physical width 3x from 0.12mm to 0.36mm
    assert js_out["totalVerts"] == 3 * 24
    assert js_out["wideMaxY"] == pytest.approx(3.0 * js_out["thinMaxY"], rel=1e-5)


def test_machine_profile_presets_validation_and_5000rpm_parity() -> None:
    """Verify 5000 RPM Haas Mini Mill cap, validation rejections, and Python/JS parity."""
    import json
    import shutil
    import subprocess
    from dataclasses import asdict
    from pathlib import Path

    assert DEFAULT_MACHINE_PROFILE_ID == "haas_mini_mill_5000"
    haas5k = MACHINE_PRESETS["haas_mini_mill_5000"]
    assert haas5k.max_rpm == 5000.0
    assert haas5k.tool_changer_capacity == 10
    assert haas5k.probe_tool_number == 10

    for d_in in (0.5, 0.125):
        cutter = CutterGeometrySpec(diameter_mm=d_in * INCH_MM, flutes=3, stickout_mm=24.0)
        r_5k = compute_feeds_and_speeds(
            "al_6061_t6",
            "carbide_coated",
            cutter,
            haas5k.to_envelope(),
            doc_mm=1.5,
            woc_mm=0.35 * d_in * INCH_MM,
        )
        r_8k = compute_feeds_and_speeds(
            "al_6061_t6",
            "carbide_coated",
            cutter,
            MACHINE_PRESETS["haas_mini_mill_8000"].to_envelope(),
            doc_mm=1.5,
            woc_mm=0.35 * d_in * INCH_MM,
        )
        assert r_5k.spindle_rpm == 5000.0
        assert r_8k.spindle_rpm > 5000.0
        assert r_5k.feed_mm_s < r_8k.feed_mm_s

    custom_prof = resolve_machine_profile("custom", {"max_rpm": 4500, "tool_changer_capacity": 8})
    assert custom_prof.id == "custom"
    assert custom_prof.max_rpm == 4500.0
    assert custom_prof.tool_changer_capacity == 8

    for bad_pid, bad_cfg in (
        ("nonexistent_mill", None),
        ("haas_mini_mill_5000", {"max_rpm": True}),
        ("haas_mini_mill_5000", {"max_rpm": float("nan")}),
        ("haas_mini_mill_5000", {"max_rpm": 999999}),
        ("haas_mini_mill_5000", {"min_rpm": 5000, "max_rpm": 5000}),
        ("haas_mini_mill_5000", {"travel_xyz_mm": [10.0, 300.0, 250.0]}),
        ("haas_mini_mill_5000", {"probe_tool_number": 0}),
        ("haas_mini_mill_5000", {"probe_tool_number": 100}),
        ("haas_mini_mill_5000", {"probe_tool_number": True}),
        ("haas_mini_mill_5000", {"unknown_field": 123}),
    ):
        with pytest.raises(ValueError):
            resolve_machine_profile(bad_pid, bad_cfg)

    assert make_probing_config(probe_tool_number=haas5k.probe_tool_number).spindle_probe.tool_number == 10
    for bad_prb in (0, 100, True, 1.5):
        with pytest.raises(ValueError):
            make_probing_config(probe_tool_number=bad_prb)  # type: ignore[arg-type]

    par_rec = recommend_standard_parallel(42.45, 44.45, 12.5)
    assert par_rec["recommended_parallel_in_label"] == '1-5/8"'
    assert par_rec["recommended_parallel_mm_label"] == "42 mm"
    assert par_rec["recommended_parallel_grip_in_mm"] == pytest.approx(44.45 - 1.625 * INCH_MM, abs=1e-2)
    assert par_rec["recommended_parallel_stickout_in_mm"] == pytest.approx(12.5 - (44.45 - 1.625 * INCH_MM), abs=1e-2)

    catalog = export_feeds_speeds_catalog_json()
    assert catalog["default_machine_profile_id"] == "haas_mini_mill_5000"
    assert any(p["id"] == "haas_mini_mill_5000" for p in catalog["machine_presets"])

    if shutil.which("node") is not None:
        app_js = Path(__file__).resolve().parents[1] / "viewer" / "app.js"
        cutter = CutterGeometrySpec(diameter_mm=12.7, flutes=3, stickout_mm=33.66, shank_diameter_mm=12.7)
        py_5k = compute_feeds_and_speeds(
            "al_6061_t6", "carbide_coated", cutter, haas5k.to_envelope(), doc_mm=1.5, woc_mm=8.255
        )
        js_code = """
        const fsMod = require(process.argv[1]);
        const args = JSON.parse(process.argv[2]);
        console.log(JSON.stringify(fsMod.computeFeedsAndSpeeds(args)));
        """
        payload = {
            "stock_material_id": "al_6061_t6",
            "tool_material_id": "carbide_coated",
            "cutter": asdict(cutter),
            "machine": asdict(haas5k.to_envelope()),
            "doc_mm": 1.5,
            "woc_mm": 8.255,
            "aggressiveness": 1.0,
        }
        proc = subprocess.run(
            ["node", "-e", js_code, str(app_js), json.dumps(payload)],
            check=True,
            capture_output=True,
            text=True,
        )
        js_5k = json.loads(proc.stdout)
        assert js_5k["spindle_rpm"] == pytest.approx(5000.0, abs=1e-4)
        assert js_5k["spindle_rpm"] == pytest.approx(py_5k.spindle_rpm, abs=1e-4)
        assert js_5k["feed_mm_s"] == pytest.approx(py_5k.feed_mm_s, abs=1e-4)


def test_mechanistic_kienzle_power_curve_rubbing_and_engagement_optimizer() -> None:
    """Verify piecewise spindle curve, Kienzle monotonicity, deflection, rubbing floor, and engagement optimizer."""
    vf2 = resolve_machine_profile("haas_vf2_8100")
    p_low = available_spindle_power_kw(vf2, 500.0)
    p_knee = available_spindle_power_kw(vf2, 1800.0)
    t_low = available_spindle_torque_nm(vf2, 500.0)
    t_high = available_spindle_torque_nm(vf2, 8100.0)
    assert 0.0 < p_low < p_knee
    assert t_low > t_high

    cutter_short = CutterGeometrySpec(diameter_mm=12.7, flutes=3, flute_length_mm=22.0, stickout_mm=30.0, shank_diameter_mm=12.7)
    cutter_long = CutterGeometrySpec(diameter_mm=12.7, flutes=3, flute_length_mm=22.0, stickout_mm=60.0, shank_diameter_mm=12.7)

    sol_al = evaluate_milling_point(
        stock_material_id="al_6061_t6", tool_material_id="carbide_coated", cutter=cutter_short,
        machine=vf2, rpm=6000.0, fz_mm=0.06, doc_mm=4.0, woc_mm=3.0,
    )
    sol_al_hi_fz = evaluate_milling_point(
        stock_material_id="al_6061_t6", tool_material_id="carbide_coated", cutter=cutter_short,
        machine=vf2, rpm=6000.0, fz_mm=0.12, doc_mm=4.0, woc_mm=3.0,
    )
    sol_ti = evaluate_milling_point(
        stock_material_id="ti_6al4v", tool_material_id="carbide_coated", cutter=cutter_short,
        machine=vf2, rpm=1500.0, fz_mm=0.06, doc_mm=4.0, woc_mm=3.0,
    )
    sol_long = evaluate_milling_point(
        stock_material_id="al_6061_t6", tool_material_id="carbide_coated", cutter=cutter_long,
        machine=vf2, rpm=6000.0, fz_mm=0.06, doc_mm=4.0, woc_mm=3.0,
    )
    assert sol_al_hi_fz.power_kw > sol_al.power_kw
    assert sol_al_hi_fz.peak_force_n > sol_al.peak_force_n
    assert sol_ti.peak_force_n > sol_al.peak_force_n
    assert sol_long.deflection_mm > 3.0 * sol_al.deflection_mm

    rub_sol = evaluate_milling_point(
        stock_material_id="steel_1018", tool_material_id="carbide_coated", cutter=cutter_short,
        machine=vf2, rpm=3000.0, fz_mm=0.001, doc_mm=3.0, woc_mm=2.0, check_rubbing=True,
    )
    assert not rub_sol.is_feasible
    assert "Rubbing" in rub_sol.binding_constraint

    for stock_id in ("al_6061_t6", "steel_1018", "ti_6al4v"):
        for strat, goal in (
            (MillingStrategy.ADAPTIVE_HSM, OptimizationGoal.BALANCED),
            (MillingStrategy.FINISHING, OptimizationGoal.SURFACE_FINISH),
        ):
            opt = optimize_milling_engagement(
                stock_material_id=stock_id, tool_material_id="carbide_coated",
                cutter=cutter_short, machine=vf2, strategy=strat, goal=goal,
                max_doc_mm=12.0, max_woc_mm=16.0,
            )
            assert opt.solution.is_feasible
            assert opt.doc_mm > 0.0 and opt.woc_mm > 0.0 and opt.feed_mm_s > 0.0


def test_mechanistic_python_and_js_parity() -> None:
    """Assert numerical parity between Python physics_optimizer and viewer/app.js mechanistic solver."""
    if shutil.which("node") is None:
        pytest.skip("node not available")
    app_js = Path(__file__).resolve().parents[1] / "viewer" / "app.js"
    haas5k = resolve_machine_profile("haas_mini_mill_5000")

    cases = [
        {
            "stock_material_id": "al_6061_t6", "tool_material_id": "carbide_coated",
            "cutter": CutterGeometrySpec(diameter_mm=12.7, flutes=2, flute_length_mm=25.4, stickout_mm=36.0, shank_diameter_mm=12.7, corner_radius_mm=0.0),
            "entity_type": "flat end mill", "strategy": "adaptive_hsm", "goal": "balanced",
            "rpm": 5000.0, "fz_mm": 0.075, "doc_mm": 6.0, "woc_mm": 3.2, "arc_dia_mm": None,
        },
        {
            "stock_material_id": "al_6061_t6", "tool_material_id": "carbide_coated",
            "cutter": CutterGeometrySpec(diameter_mm=6.35, flutes=2, flute_length_mm=14.287, stickout_mm=18.7, shank_diameter_mm=6.35, corner_radius_mm=0.0),
            "entity_type": "flat end mill", "strategy": "finishing", "goal": "surface_finish",
            "rpm": 5000.0, "fz_mm": 0.0022, "doc_mm": 5.0, "woc_mm": 1.9234, "arc_dia_mm": 7.3418,
        },
        {
            "stock_material_id": "steel_1018", "tool_material_id": "carbide_coated",
            "cutter": CutterGeometrySpec(diameter_mm=10.0, flutes=4, flute_length_mm=20.0, stickout_mm=28.0, shank_diameter_mm=10.0, corner_radius_mm=1.0),
            "entity_type": "bull nose end mill", "strategy": "adaptive_hsm", "goal": "gentle",
            "rpm": 3200.0, "fz_mm": 0.045, "doc_mm": 4.0, "woc_mm": 2.0, "arc_dia_mm": 16.0,
        },
        {
            "stock_material_id": "ti_6al4v", "tool_material_id": "carbide_coated",
            "cutter": CutterGeometrySpec(diameter_mm=8.0, flutes=4, flute_length_mm=16.0, stickout_mm=24.0, shank_diameter_mm=8.0, corner_radius_mm=0.5),
            "entity_type": "bull nose end mill", "strategy": "adaptive_hsm", "goal": "balanced",
            "rpm": 2200.0, "fz_mm": 0.032, "doc_mm": 2.5, "woc_mm": 1.2, "arc_dia_mm": None,
        },
    ]

    js_script = """
    const fsMod = require(process.argv[1]);
    const payload = JSON.parse(process.argv[2]);
    const mach = payload.machine;
    const out = payload.cases.map((c) => {
      const pt = fsMod.evaluateMillingPointJs(Object.assign({}, c, { machine: mach, high_res: false, check_rubbing: true }));
      const env = fsMod.solveSegmentFeedEnvelopeJs(Object.assign({}, c, { machine: mach, spindle_rpm: c.rpm }));
      return { pt, env };
    });
    console.log(JSON.stringify(out));
    """
    proc = subprocess.run(
        ["node", "-e", js_script, str(app_js), json.dumps({"machine": asdict(haas5k.to_envelope()), "cases": [{**c, "cutter": asdict(c["cutter"])} for c in cases]})],
        check=True, capture_output=True, text=True,
    )
    js_results = json.loads(proc.stdout)

    for c, js_res in zip(cases, js_results):
        py_pt = evaluate_milling_point(
            stock_material_id=c["stock_material_id"], tool_material_id=c["tool_material_id"],
            cutter=c["cutter"], machine=haas5k, rpm=c["rpm"], fz_mm=c["fz_mm"],
            doc_mm=c["doc_mm"], woc_mm=c["woc_mm"], entity_type=c["entity_type"],
            strategy=c["strategy"], goal=c["goal"], arc_dia_mm=c["arc_dia_mm"],
            high_res=False, check_rubbing=True,
        )
        py_env = solve_segment_feed_band(
            stock_material_id=c["stock_material_id"], tool_material_id=c["tool_material_id"],
            cutter=c["cutter"], machine=haas5k, spindle_rpm=c["rpm"],
            doc_mm=c["doc_mm"], woc_mm=c["woc_mm"], entity_type=c["entity_type"],
            strategy=c["strategy"], goal=c["goal"], arc_dia_mm=c["arc_dia_mm"],
        )
        js_pt = js_res["pt"]
        js_env = js_res["env"]
        assert js_pt["power_kw"] == pytest.approx(py_pt.power_kw, abs=1e-3)
        assert js_pt["torque_nm"] == pytest.approx(py_pt.torque_nm, abs=1e-3)
        assert js_pt["peak_force_n"] == pytest.approx(py_pt.peak_force_n, abs=1e-3)
        assert js_pt["deflection_mm"] == pytest.approx(py_pt.deflection_mm, abs=1e-3)
        assert js_pt["tool_life_min"] == pytest.approx(py_pt.tool_life_min, abs=1e-3)
        assert js_env["v_min_mm_s"] == pytest.approx(py_env.v_min_mm_s, abs=1e-3)
        assert js_env["v_opt_mm_s"] == pytest.approx(py_env.v_opt_mm_s, abs=1e-3)
        assert js_env["v_max_mm_s"] == pytest.approx(py_env.v_max_mm_s, abs=1e-3)


