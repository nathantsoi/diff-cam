# SPDX-License-Identifier: MIT
"""Unit and integration tests for clean-room tool library, TAMP multi-tool CAM, and test-time overfitting."""

from __future__ import annotations

import pytest

from algorithms.chipload_opt import (
    SubsegmentedCWEModel,
    optimize_chipload_trajectory,
    rollout_chipload_policy,
    train_chipload_shac,
)
from benchmarks.milling_suite import build_milling_suite
from cam.feeds_and_speeds import compute_holemaking_feeds_and_speeds
from cam.tamp_planner import (
    KURT_DX6_JAW_HEIGHT_MM,
    KURT_DX6_JAW_WIDTH_MM,
    HoleBlueprint,
    PocketBlueprint,
    PrismaticPartBlueprint,
    StockSizingError,
    build_stl_from_blueprint,
    execute_tamp_pipeline,
    export_tamp_result_to_viewer_bundle,
    load_stl_mesh,
    recognize_part_from_stl,
    select_kurt_dx6_workholding,
)
from cam.tool_library import DEFAULT_TOOL_LIBRARY


def test_cleanroom_tool_library_completeness_and_presets() -> None:
    summary = DEFAULT_TOOL_LIBRARY.summary()
    assert summary["license"] == "MIT"
    assert int(summary["library_groups"]) == 15
    assert int(summary["entity_types"]) == 32
    assert int(summary["total_records"]) >= 600
    assert int(summary["holder_records"]) == 72

    # Check metric & inch drill matching and endmill querying
    d5 = DEFAULT_TOOL_LIBRARY.match_drill(5.0, hole_depth_mm=10.0)
    assert d5 is not None
    assert abs(d5.diameter_mm - 5.0) <= 0.05
    preset_d5 = DEFAULT_TOOL_LIBRARY.compute_tool_preset(d5, "al_6061_t6", "drill", doc_mm=15.0)
    assert preset_d5["peck_required"] is True
    assert preset_d5["num_pecks"] >= 2

    em_list = DEFAULT_TOOL_LIBRARY.query_endmills(min_diameter_mm=3.0, max_diameter_mm=10.0)
    assert len(em_list) >= 5
    asm = em_list[0].to_tool_assembly(tool_number=2)
    assert asm.tool_number == 2
    assert asm.cutter_radius_mm == pytest.approx(0.5 * em_list[0].diameter_mm, rel=1e-4)


def test_holemaking_feeds_and_speeds_physics() -> None:
    shallow = compute_holemaking_feeds_and_speeds(
        "al_6061_t6", "carbide_coated", diameter_mm=6.0, hole_depth_mm=8.0, operation_kind="drill"
    )
    deep = compute_holemaking_feeds_and_speeds(
        "al_6061_t6", "carbide_coated", diameter_mm=6.0, hole_depth_mm=24.0, operation_kind="drill"
    )
    ti = compute_holemaking_feeds_and_speeds(
        "ti_6al4v", "carbide_coated", diameter_mm=6.0, hole_depth_mm=18.0, operation_kind="drill"
    )
    assert shallow.peck_required is False
    assert deep.peck_required is True
    assert deep.num_pecks >= 3
    assert ti.plunge_feed_mm_s < deep.plunge_feed_mm_s


def test_stl_loader_rejects_invalid_and_roundtrips_multifeature_part() -> None:
    with pytest.raises(ValueError):
        load_stl_mesh(b"not an stl")

    bp = PrismaticPartBlueprint(
        part_id="test-bracket",
        title="Test Multi-Tool Bracket",
        outer_min_mm=(-18.0, -14.0, -8.0),
        outer_max_mm=(18.0, 14.0, 0.0),
        stock_top_margin_mm=1.0,
        vise_grip_z_mm=2.0,
        pockets=(
            PocketBlueprint(
                min_xy_mm=(-12.0, -9.0),
                max_xy_mm=(12.0, 9.0),
                floor_z_mm=-3.0,
                corner_fillet_mm=2.0,
                islands_xy_mm=(((-2.5, -2.5), (2.5, 2.5)),),
            ),
        ),
        holes=(
            HoleBlueprint(center_xy_mm=(-15.0, -10.5), diameter_mm=4.0, z_top_mm=0.0, z_bottom_mm=-6.0),
            HoleBlueprint(center_xy_mm=(15.0, 10.5), diameter_mm=4.0, z_top_mm=0.0, z_bottom_mm=-6.0),
        ),
    )
    stl_bytes = build_stl_from_blueprint(bp, pitch_mm=0.25)
    mesh = load_stl_mesh(stl_bytes)
    assert mesh.triangle_count > 100
    assert mesh.signed_volume_mm3 > 1000.0

    feats = recognize_part_from_stl(stl_bytes, stock_top_margin_mm=1.0, vise_grip_z_mm=2.0, pitch_mm=0.25)
    assert feats.top_face_depth_mm == pytest.approx(1.0, abs=0.05)
    assert len(feats.pockets) == 1
    assert len(feats.holes) == 2
    assert all(abs(h.diameter_mm - 4.0) <= 0.5 for h in feats.holes)


def test_end_to_end_tamp_multitool_pipeline_and_haas_gcode() -> None:
    bp = PrismaticPartBlueprint(
        part_id="tamp-unit-00",
        title="Unit TAMP Housing",
        outer_min_mm=(-17.0, -13.0, -7.0),
        outer_max_mm=(17.0, 13.0, 0.0),
        stock_top_margin_mm=1.0,
        vise_grip_z_mm=2.0,
        pockets=(
            PocketBlueprint(
                min_xy_mm=(-11.0, -8.5),
                max_xy_mm=(11.0, 8.5),
                floor_z_mm=-2.5,
                corner_fillet_mm=2.0,
            ),
        ),
        holes=(
            HoleBlueprint(center_xy_mm=(-14.0, 0.0), diameter_mm=4.0, z_top_mm=0.0, z_bottom_mm=-6.0),
            HoleBlueprint(center_xy_mm=(14.0, 0.0), diameter_mm=4.0, z_top_mm=0.0, z_bottom_mm=-6.0),
        ),
    )
    stl_bytes = build_stl_from_blueprint(bp, pitch_mm=0.25)
    res = execute_tamp_pipeline(
        stl_bytes,
        part_id="tamp-unit-00",
        title="Unit TAMP Housing",
        program_number=2099,
        stock_material_id="al_6061_t6",
        opt_iters_per_op=20,
    )
    assert res.unique_tools_used >= 3  # Rough/Face Endmill + Rest Endmill (or Endmill) + Spot Drill + Twist Drill
    assert res.safety_pass is True
    assert res.gouge_volume_mm3 <= 0.5
    assert res.vise_collision is False
    assert res.min_vise_clearance_mm >= 1.27  # >= 0.050 in minimum clearance to Kurt DX6 jaws + parallels
    assert any(op.op_kind == "wips_probe" for op in res.operations)
    assert not any(op.op_kind == "ots_tool_set" for op in res.operations)
    assert res.viewer_variants["chipload_ste"]["engagement"]["probing_time_s"] > 2.5
    assert res.holder_collision is False
    assert res.rapid_collision is False
    assert res.same_speed_total_time_s <= res.naive_total_time_s + 0.05
    assert res.opt_chipload_total_time_s < res.naive_total_time_s
    assert "T1 M6" in res.haas_ngc_program
    assert "T2 M6" in res.haas_ngc_program
    assert "T3 M6" in res.haas_ngc_program
    assert "G187 P2 E0.05" in res.haas_ngc_program


def test_shac_warmstart_fast_inference_trajectory_overfitting() -> None:
    suite = build_milling_suite(voxel_mm=0.50)
    dev_face = [b for b in suite if b.case.split == "dev" and b.case.family == "facing_open_boss"]
    test_face = [b for b in suite if b.case.split == "test" and b.case.family == "facing_open_boss"][0]

    policy = train_chipload_shac(dev_face, epochs=12, seed=0)
    zs = rollout_chipload_policy(test_face, policy, verify_posted=False)
    mdl = SubsegmentedCWEModel(test_face)
    init_theta, _ = policy.map_to_model_theta(mdl)
    overfit = optimize_chipload_trajectory(
        test_face, num_iters=10, verify_posted=True, initial_theta=init_theta
    )
    assert overfit.posted_eval is not None and overfit.posted_eval["geometry_pass"] is True
    assert overfit.telemetry["summary"]["optimal_hex_pct"] > zs.telemetry["summary"]["optimal_hex_pct"]


def test_kurt_dx6_workholding_selection_and_viewer_export(tmp_path) -> None:
    # 1. Standard Y-axis interior jaw clamping with parallels and Op2 G55 soft jaws
    wh_std, jaws_std = select_kurt_dx6_workholding(
        (-50.0, -25.0, -23.0),
        (50.0, 25.0, 0.0),
        part_min_mm=(-49.5, -24.5, -21.0),
        part_max_mm=(49.5, 24.5, -1.5),
        vise_grip_z_mm=2.0,
        top_face_depth_mm=1.5,
        has_op2=True,
    )
    assert wh_std["vise_model"] == "kurt_dx6_6in"
    assert wh_std["jaw_width_mm"] == pytest.approx(KURT_DX6_JAW_WIDTH_MM)
    assert wh_std["jaw_height_mm"] == pytest.approx(KURT_DX6_JAW_HEIGHT_MM)
    assert wh_std["clamping_axis"] == "Y"
    assert wh_std["jaw_mounting"] == "standard_interior"
    assert wh_std["has_op2_soft_jaws"] is True
    s1 = wh_std["setups"]["1"]
    s2 = wh_std["setups"]["2"]
    assert s1["jaw_opening_mm"] == pytest.approx(50.0)
    assert s1["parallel_height_mm"] == pytest.approx(KURT_DX6_JAW_HEIGHT_MM - 2.0)
    assert s1["jaw_top_z_mm"] == pytest.approx(-21.0)
    assert s2["jaw_type"] == "machined_6061_soft_jaws"
    assert s2["jaw_opening_mm"] == pytest.approx(49.0)
    assert s2["jaw_top_z_mm"] < -2.0  # safely below G55 Op2 carrier-hat facing plane
    assert len(jaws_std) == 2

    # 2. Automatic 90-deg X-axis rotation when Y exceeds 9.0" (228.6 mm) but X fits standard interior jaws
    wh_x, _ = select_kurt_dx6_workholding((-80.0, -130.0, -20.0), (80.0, 130.0, 0.0))
    assert wh_x["clamping_axis"] == "X"
    assert wh_x["jaw_mounting"] == "standard_interior"
    assert wh_x["setups"]["1"]["jaw_opening_mm"] == pytest.approx(160.0)

    # 3. Reversed exterior jaw mode when both X and Y exceed 228.6 mm
    wh_rev, _ = select_kurt_dx6_workholding((-130.0, -125.0, -20.0), (130.0, 125.0, 0.0))
    assert wh_rev["jaw_mounting"] == "reversed_exterior"

    # 4. End-to-end TAMP bundle export embeds Kurt DX6 workholding & per-segment op metadata
    bp = PrismaticPartBlueprint(
        part_id="tamp-dx6-00",
        title="Kurt DX6 Export Test",
        outer_min_mm=(-16.0, -12.0, -7.0),
        outer_max_mm=(16.0, 12.0, 0.0),
        stock_top_margin_mm=1.0,
        vise_grip_z_mm=2.0,
        pockets=(PocketBlueprint(min_xy_mm=(-10.0, -7.0), max_xy_mm=(10.0, 7.0), floor_z_mm=-2.5, corner_fillet_mm=2.0),),
        holes=(HoleBlueprint(center_xy_mm=(0.0, 0.0), diameter_mm=4.0, z_top_mm=0.0, z_bottom_mm=-6.0),),
    )
    stl_bytes = build_stl_from_blueprint(bp, pitch_mm=0.25)
    res = execute_tamp_pipeline(stl_bytes, part_id="tamp-dx6-00", opt_iters_per_op=8)
    case_json, _ = export_tamp_result_to_viewer_bundle(res, tmp_path / "dx6_run")
    assert case_json["workholding"]["vise_model"] == "kurt_dx6_6in"
    assert "Kurt DX6" in case_json["cad_metadata"]["workholding_summary"]
    segs = case_json["variants"][0]["plan"]["segments"]
    assert len(segs) > 5
    assert all("op_id" in s and "op_kind" in s and "op_index" in s for s in segs)


def test_tamp_pocket_rough_stock_to_leave_and_contour_finish_and_inch_post(tmp_path) -> None:
    from cam.multi_dialect_post import SUPPORTED_MULTI_DIALECTS

    # Pocket large enough (> 2*D + 1 mm) so roughing leaves 0.254 mm (0.010 in) stock and runs contour_finish
    bp = PrismaticPartBlueprint(
        part_id="tamp-finish-in-00",
        title="Pocket Contour Finish & Inch Post Test",
        outer_min_mm=(-24.0, -18.0, -9.0),
        outer_max_mm=(24.0, 18.0, 0.0),
        stock_top_margin_mm=1.0,
        vise_grip_z_mm=2.0,
        pockets=(PocketBlueprint(min_xy_mm=(-16.0, -11.0), max_xy_mm=(16.0, 11.0), floor_z_mm=-3.0, corner_fillet_mm=2.5),),
        holes=(HoleBlueprint(center_xy_mm=(0.0, 0.0), diameter_mm=4.0, z_top_mm=0.0, z_bottom_mm=-6.0),),
    )
    stl_bytes = build_stl_from_blueprint(bp, pitch_mm=0.25)

    # Decoupled: metric cutting tools + INCH G20 CNC output!
    res = execute_tamp_pipeline(
        stl_bytes,
        part_id="tamp-finish-in-00",
        title="Finish & G20 Post",
        unit_system="millimeters",
        output_units="inch",
        opt_iters_per_op=8,
    )
    assert res.safety_pass is True
    assert res.gouge_volume_mm3 == pytest.approx(0.0, abs=1e-6)
    assert res.output_units == "inch"

    op_kinds = [op.op_kind for op in res.operations]
    assert "contour_finish" in op_kinds, f"expected contour_finish op, got {op_kinds}"
    rough_idxs = [
        i
        for i, k in enumerate(op_kinds)
        if k in ("levelset_rough", "levelset_rest_finish", "pocket_rough", "pocket_adaptive", "pocket_rest_finish")
    ]
    finish_idx = op_kinds.index("contour_finish")
    assert rough_idxs and max(rough_idxs) < finish_idx, f"contour_finish must run after roughing: {op_kinds}"

    # Verify roughing/rest cuts leave ~0.010 in (0.254 mm) radial & axial stock before contour_finish cleans to nominal
    opt_segs = res.viewer_variants["chipload_ste"]["segments"]
    rough_pocket_feeds = [
        s
        for s in opt_segs
        if s.get("op_kind") in ("levelset_rough", "levelset_rest_finish", "pocket_rough", "pocket_rest_finish")
        and s.get("kind") == "feed"
        and s["end"][2] < -2.0
        and abs(s["end"][0]) < 16.5
    ]
    fin_pocket_feeds = [
        s
        for s in opt_segs
        if s.get("op_kind") == "contour_finish"
        and s.get("kind") == "feed"
        and s["end"][2] < -2.0
        and abs(s["end"][0]) < 16.5
    ]
    assert rough_pocket_feeds, "expected pocket roughing/rest feed segments"
    assert fin_pocket_feeds, "expected pocket contour_finish feed segments"

    rough_min_z = min(s["end"][2] for s in rough_pocket_feeds)
    fin_min_z = min(s["end"][2] for s in fin_pocket_feeds)
    assert rough_min_z >= fin_min_z + 0.20, (
        f"expected roughing min Z ({rough_min_z:.3f}) to leave ~0.254 mm axial stock above finish floor ({fin_min_z:.3f})"
    )

    rough_max_x = max(abs(s["end"][0]) for s in rough_pocket_feeds)
    fin_max_x = max(abs(s["end"][0]) for s in fin_pocket_feeds)
    assert fin_max_x >= rough_max_x + 0.20, (
        f"expected contour_finish ({fin_max_x:.3f}) to step outward past roughing radial stock ({rough_max_x:.3f})"
    )

    # Primary posted program uses G20 inch mode (with E0.002 HSM smoothing and no G21)
    assert "G20" in res.haas_ngc_program
    assert "G187 P2 E0.002" in res.haas_ngc_program
    assert "G21" not in res.haas_ngc_program

    # Dual-unit 6-dialect G-code bundles pre-compiled for live GUI switching
    assert "mm" in res.gcode_by_units and "inch" in res.gcode_by_units
    assert "G21" in res.gcode_by_units["mm"]["haas_ngc"]["text"]
    assert "G187 P2 E0.05" in res.gcode_by_units["mm"]["haas_ngc"]["text"]
    for dial in SUPPORTED_MULTI_DIALECTS:
        in_txt = res.gcode_by_units["inch"][dial]["text"]
        mm_txt = res.gcode_by_units["mm"][dial]["text"]
        assert "G20" in in_txt, f"{dial} inch post missing G20"
        assert "G21" in mm_txt, f"{dial} mm post missing G21"
    assert "G64 P0.002" in res.gcode_by_units["inch"]["rs274"]["text"]

    # Viewer export writes both _mm.nc and _in.nc and exposes unit URLs
    bundle_dir = tmp_path / "finish_in_run"
    case_json, _ = export_tamp_result_to_viewer_bundle(res, bundle_dir)
    assert case_json["output_units"] == "inch"
    assert case_json["haas_nc_mm_url"].endswith("_mm.nc")
    assert case_json["haas_nc_inch_url"].endswith("_in.nc")
    opt_v = next(v for v in case_json["variants"] if v["id"] == "chipload_ste")
    assert "mm" in opt_v["gcode_by_units"] and "inch" in opt_v["gcode_by_units"]

    mm_rel = case_json["haas_nc_mm_url"].lstrip("/")
    in_rel = case_json["haas_nc_inch_url"].lstrip("/")
    # URL paths map under downloads/haas_ngc/ -> haas_ngc_packets/ in run_dir
    mm_file = bundle_dir / "haas_ngc_packets" / mm_rel.split("/")[-1]
    in_file = bundle_dir / "haas_ngc_packets" / in_rel.split("/")[-1]
    assert mm_file.is_file() and "G21" in mm_file.read_text(encoding="utf-8")
    assert in_file.is_file() and "G20" in in_file.read_text(encoding="utf-8")


def test_custom_stock_sizing_op1_op2_and_validation(tmp_path) -> None:
    # Prismatic part: 40x30x12 mm with a through-pocket so Op2 flip is triggered when forced
    bp = PrismaticPartBlueprint(
        part_id="tamp-cust-stock-00",
        title="Custom Stock Sizing & Op2 Test",
        outer_min_mm=(-20.0, -15.0, -12.0),
        outer_max_mm=(20.0, 15.0, 0.0),
        stock_top_margin_mm=1.5,
        vise_grip_z_mm=3.0,
        pockets=(
            PocketBlueprint(
                min_xy_mm=(-10.0, -7.0),
                max_xy_mm=(10.0, 7.0),
                floor_z_mm=-12.0,
                corner_fillet_mm=2.5,
            ),
        ),
        holes=(HoleBlueprint(center_xy_mm=(14.0, 0.0), diameter_mm=4.0, z_top_mm=0.0, z_bottom_mm=-8.0),),
    )
    stl_bytes = build_stl_from_blueprint(bp, pitch_mm=0.35)

    # 1. Auto baseline records tight auto_stock_dims_mm and has_custom_stock=False
    res_auto = execute_tamp_pipeline(stl_bytes, part_id="tamp-cust-auto", opt_iters_per_op=4)
    assert res_auto.safety_pass is True
    assert res_auto.cad_metadata["has_custom_stock"] is False
    assert res_auto.cad_metadata["stock_mode"] == "auto"
    assert res_auto.cad_metadata["stock_dims_mm"] == res_auto.cad_metadata["auto_stock_dims_mm"]
    auto_x, auto_y, auto_z = res_auto.cad_metadata["auto_stock_dims_mm"]
    assert auto_x >= 40.0 and auto_y >= 30.0 and auto_z >= 12.0

    # 2. Undersized stock dimensions raise StockSizingError (fail fast)
    with pytest.raises(StockSizingError, match="smaller than the minimum required"):
        execute_tamp_pipeline(stl_bytes, part_id="tamp-bad-x", custom_stock_dims_mm=(35.0, 45.0, 22.0), opt_iters_per_op=0)
    with pytest.raises(StockSizingError, match="smaller than the minimum required"):
        execute_tamp_pipeline(stl_bytes, part_id="tamp-bad-y", custom_stock_dims_mm=(55.0, 25.0, 22.0), opt_iters_per_op=0)
    with pytest.raises(StockSizingError, match="smaller than the minimum required"):
        execute_tamp_pipeline(stl_bytes, part_id="tamp-bad-z", custom_stock_dims_mm=(65.0, 50.0, 10.0), opt_iters_per_op=0)

    # 3. Larger bar stock (64 x 50 x 25.4 mm with 2.0 mm top margin) succeeds cleanly with 0 gouge & Op2 clearance
    res_cust = execute_tamp_pipeline(
        stl_bytes,
        part_id="tamp-cust-large",
        custom_stock_dims_mm=(64.0, 50.0, 25.4),
        stock_top_margin_mm=2.0,
        opt_iters_per_op=4,
    )
    assert res_cust.safety_pass is True
    assert res_cust.gouge_volume_mm3 == pytest.approx(0.0, abs=1e-6)
    assert res_cust.min_vise_clearance_mm >= 1.27
    assert res_cust.cad_metadata["has_custom_stock"] is True
    assert res_cust.cad_metadata["stock_mode"] == "custom"
    assert res_cust.cad_metadata["stock_dims_mm"] == pytest.approx([64.0, 50.0, 25.4], abs=1e-3)
    assert res_cust.cad_metadata["auto_stock_dims_mm"] == pytest.approx([auto_x, auto_y, auto_z], abs=0.5)
    assert res_cust.cad_metadata["stock_top_margin_mm"] == pytest.approx(2.0, abs=1e-3)
    assert res_cust.setup_sheet["stock_dims_mm"] == pytest.approx([64.0, 50.0, 25.4], abs=1e-3)
    assert res_cust.setup_sheet["auto_stock_dims_mm"] == pytest.approx([auto_x, auto_y, auto_z], abs=0.5)
    assert res_cust.setup_sheet["has_custom_stock"] is True
    assert res_cust.features.stock_max_mm == pytest.approx((32.0, 25.0, 0.0), abs=1e-3)
    assert res_cust.features.stock_min_mm == pytest.approx((-32.0, -25.0, -25.4), abs=1e-3)
    assert res_cust.features.part_max_mm[2] == pytest.approx(-2.0, abs=1e-3)

    case_json, _ = export_tamp_result_to_viewer_bundle(res_cust, tmp_path / "cust_run")
    assert case_json["cad_metadata"]["has_custom_stock"] is True
    assert case_json["cad_metadata"]["stock_dims_mm"] == pytest.approx([64.0, 50.0, 25.4], abs=1e-3)
    assert case_json["stock_max_mm"] == pytest.approx([32.0, 25.0, 0.0], abs=1e-3)
    assert case_json["stock_min_mm"] == pytest.approx([-32.0, -25.0, -25.4], abs=1e-3)
