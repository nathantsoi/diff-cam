# SPDX-License-Identifier: MIT
"""End-to-end unit, physics, and security tests for Arbitrary STEP/STL CAD, Tool Cribs,
6-Dialect Multi-Tool G-code, 3D Tool/Holder Visualization Metadata, and Interactive Upload Server.
"""

from __future__ import annotations

import base64
import http.client
import http.cookies
import json
import os
import stat
import sys
import threading
from pathlib import Path
from typing import Dict, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
EXAMPLE_PARTS_DIR = WORKSPACE_ROOT / "example_parts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cam.feeds_and_speeds import resolve_machine_profile
from cam.multi_dialect_post import SUPPORTED_MULTI_DIALECTS
from cam.step_brep import (
    is_step_payload,
    load_step_brep,
    reconstruct_brep_from_mesh,
    triangles_to_binary_stl_bytes,
)
from cam.tamp_planner import (
    _validate_operations_against_machine,
    execute_tamp_pipeline,
    export_tamp_result_to_viewer_bundle,
    inspect_unmatched_cad_drills,
    load_cad_part,
    plan_tamp_operations,
)
from cam.tool_library import DEFAULT_TOOL_LIBRARY
from scripts.serve_simulator import SlidingWindowRateLimiter, SimulatorHTTPServer


def test_step_brep_ingests_titan_prismatic_op2_freeform_and_threads() -> None:
    m1 = load_step_brep(EXAMPLE_PARTS_DIR / "Titan-M1.step")
    assert m1.source_unit == "inch"
    assert m1.oriented_triangles_mm.shape[0] > 100
    dx1 = float(m1.oriented_bounds_max_mm[0] - m1.oriented_bounds_min_mm[0])
    dy1 = float(m1.oriented_bounds_max_mm[1] - m1.oriented_bounds_min_mm[1])
    dz1 = float(m1.oriented_bounds_max_mm[2] - m1.oriented_bounds_min_mm[2])
    assert dx1 == pytest.approx(101.6, abs=1.5)
    assert dy1 == pytest.approx(48.26, abs=1.5)
    assert dz1 == pytest.approx(19.05, abs=1.0)
    assert len(m1.op1_holes) >= 5
    assert any(h.thread_spec is not None for h in m1.op1_holes)

    m4 = load_step_brep(EXAMPLE_PARTS_DIR / "Titan-M4.step")
    assert m4.requires_op2_flip is True

    m9 = load_step_brep(EXAMPLE_PARTS_DIR / "Titan-M9.step")
    assert len(m9.op1_freeform) >= 1

    m10 = load_step_brep(EXAMPLE_PARTS_DIR / "Titan-M10.step")
    assert len(m10.op1_freeform) + len(m10.op2_freeform) >= 1
    assert len(m10.op1_holes) + len(m10.op2_holes) >= 1


def test_tamp_us_vs_metric_library_and_restricted_tool_crib() -> None:
    # 1. US Imperial library -> G20 inch G-code + strictly US inch catalog tools
    res_us = execute_tamp_pipeline(
        EXAMPLE_PARTS_DIR / "Titan-M1.step",
        part_id="test-m1-us",
        title="TITAN-1M US",
        unit_system="inches",
        opt_iters_per_op=8,
    )
    assert res_us.safety_pass is True
    assert res_us.gouge_volume_mm3 == pytest.approx(0.0, abs=1e-6)
    assert res_us.opt_chipload_total_time_s < res_us.naive_total_time_s
    us_kinds = [op.op_kind for op in res_us.operations]
    assert "contour_finish" in us_kinds, f"expected contour_finish in Titan-M1 ops: {us_kinds}"
    assert max(i for i, k in enumerate(us_kinds) if "levelset_rough" in k or "rest_finish" in k) < us_kinds.index("contour_finish")
    # Verify stay-down depth-first clearing avoids excessive Z-safe lifts on roughing & rest-finishing
    m1_segs = res_us.viewer_variants["chipload_ste"]["segments"]
    rough_lifts = sum(
        1
        for s in m1_segs
        if "levelset_rough" in s["op_id"] and s["end"][2] > s["start"][2] + 1.0 and s["end"][2] >= 5.5
    )
    rest_lifts = sum(
        1
        for s in m1_segs
        if "rest_finish" in s["op_id"] and s["end"][2] > s["start"][2] + 1.0 and s["end"][2] >= 5.5
    )
    assert rough_lifts <= 15, f"expected stay-down roughing on Titan-M1, got {rough_lifts} Z-lifts"
    assert rest_lifts <= 35, f"expected stay-down rest-finishing on Titan-M1, got {rest_lifts} Z-lifts"
    for op in res_us.operations:
        if op.tool_record.entity_type != "probe":
            assert op.tool_record.unit_system == "inches"
    assert "G20" in res_us.gcode_by_dialect["haas_ngc"]["text"]

    # 2. Metric library -> G21 mm G-code + strictly Metric catalog tools
    res_mm = execute_tamp_pipeline(
        EXAMPLE_PARTS_DIR / "Titan-M1.step",
        part_id="test-m1-mm",
        title="TITAN-1M Metric",
        unit_system="millimeters",
        opt_iters_per_op=8,
    )
    assert res_mm.safety_pass is True
    for op in res_mm.operations:
        if op.tool_record.entity_type != "probe":
            assert op.tool_record.unit_system == "millimeters"
    assert "G21" in res_mm.gcode_by_dialect["haas_ngc"]["text"]

    # 3. Restricted custom 3-tool shop crib (no twist drills!) -> strictly uses allowed_tool_ids
    mill_10 = next(
        t.tool_id
        for t in DEFAULT_TOOL_LIBRARY.tools
        if t.unit_system == "millimeters" and t.entity_type == "flat end mill" and 9.5 <= t.diameter_mm <= 10.5
    )
    mill_4 = next(
        t.tool_id
        for t in DEFAULT_TOOL_LIBRARY.tools
        if t.unit_system == "millimeters" and t.entity_type == "flat end mill" and 3.8 <= t.diameter_mm <= 4.2
    )
    chamfer_6 = next(
        t.tool_id
        for t in DEFAULT_TOOL_LIBRARY.tools
        if t.unit_system == "millimeters" and t.entity_type in ("chamfer mill", "spot drill")
    )
    allowed_crib = [mill_10, mill_4, chamfer_6]
    res_crib = execute_tamp_pipeline(
        EXAMPLE_PARTS_DIR / "Titan-M1.step",
        part_id="test-m1-crib",
        title="TITAN-1M Restricted Crib",
        unit_system="millimeters",
        allowed_tool_ids=allowed_crib,
        enable_threading=False,
        opt_iters_per_op=8,
    )
    assert res_crib.safety_pass is True
    assert res_crib.operations[0].op_kind == "wips_probe"
    assert res_crib.operations[0].tool_number == 10
    used_ids = {op.tool_record.tool_id for op in res_crib.operations if op.tool_record.entity_type != "probe"}
    assert used_ids.issubset(set(allowed_crib))
    assert any(op.op_kind == "helical_bore" for op in res_crib.operations)


def test_probing_dual_setup_6_dialects_and_3d_ball_scallop() -> None:
    # Dual-setup G54 + M00 Flip + G55 + T10 WIPS-R (OMP40-2 + OTS) probing across all 6 CNC controller dialects
    res_op2 = execute_tamp_pipeline(
        EXAMPLE_PARTS_DIR / "Titan-M4.step",
        part_id="test-m4-dual",
        title="TITAN-4M Op1+Op2+Probe",
        unit_system="inches",
        setup_mode="dual_op1_op2",
        opt_iters_per_op=8,
    )
    assert res_op2.safety_pass is True
    assert res_op2.vise_collision is False
    assert res_op2.min_vise_clearance_mm >= 1.27  # >= 0.050 in clearance across G54 & G55!
    # Step 1 is OMP40-2 workpiece probing on G54; cutting tools are pre-measured ahead of time (no per-tool probing ops)
    assert res_op2.operations[0].op_kind == "wips_probe"
    assert not any(op.op_kind == "ots_tool_set" for op in res_op2.operations)
    assert res_op2.viewer_variants["chipload_ste"]["engagement"]["probing_time_s"] > 5.0
    assert res_op2.operations[0].setup_index == 1
    assert res_op2.operations[0].work_offset == "G54"
    assert res_op2.operations[0].tool_number == 10
    # First operation after M00 part flip (Setup 2) is OMP40-2 re-probing on G55!
    op2_ops = [op for op in res_op2.operations if op.setup_index == 2]
    assert len(op2_ops) >= 2
    assert op2_ops[0].op_kind == "wips_probe"
    assert op2_ops[0].work_offset == "G55"
    assert op2_ops[0].tool_number == 10
    assert "10" in res_op2.tools_table
    assert res_op2.tools_table["10"]["entity_type"] == "probe"
    assert "omp40_2" in res_op2.tools_table["10"]["tool_id"]
    if any(op.op_kind == "op2_levelset_rough" for op in res_op2.operations):
        assert any(op.op_kind == "op2_contour_finish" for op in res_op2.operations)

    # Verify Setup Sheet metadata for webapp (both G54 initial & G55 post-flip + pre-measured OTS tool schedule)
    sheet = res_op2.setup_sheet
    assert sheet["schema"] == "diffcam-setup-sheet/1"
    assert sheet["probing_enabled"] is True
    assert sheet["probe_after_flip"] is True
    assert sheet["ots_enabled"] is True
    assert sheet["probe_tools_in_program"] is False
    assert sheet["probe_package"]["profile_id"] == "haas_wips_r"
    assert len(sheet["setups"]) == 2
    assert sheet["setups"][0]["work_offset"] == "G54"
    assert sheet["setups"][1]["work_offset"] == "G55"
    assert sheet["setups"][0]["side_touch_z_mm"] - sheet["setups"][0]["jaw_top_z_mm"] >= 1.27
    assert sheet["setups"][1]["side_touch_z_mm"] - sheet["setups"][1]["jaw_top_z_mm"] >= 1.27
    assert "ots_position" in sheet
    assert sheet["ots_position"]["clearance_from_vise_x_mm"] >= 50.0
    assert sheet["tools_schedule"][0]["tool_number"] == 10
    assert any(t["ots_mode"] == "ots_length_and_diameter" for t in sheet["tools_schedule"])
    cutting_sched = [t for t in sheet["tools_schedule"] if t["tool_number"] != 10]
    assert cutting_sched
    for trow in cutting_sched:
        assert trow["holder_taper"] == "CAT40"
        assert "CAT40" in trow["holder_label"]
        assert trow["flutes"] >= 1
        assert trow["flute_length_mm"] > 0
        assert trow["exposed_shank_mm"] >= 0
        assert trow["shank_diameter_mm"] > 0
        assert trow["overall_length_mm"] >= trow["stickout_mm"]

    opt_segs = res_op2.viewer_variants["chipload_ste"]["segments"]
    for dialect in SUPPORTED_MULTI_DIALECTS:
        assert dialect in res_op2.gcode_by_dialect
        gdoc = res_op2.gcode_by_dialect[dialect]
        txt = gdoc["text"]
        line_count = len(txt.splitlines())
        seg_map = gdoc["viewer_segment_to_line"]
        assert "G54" in txt
        assert "G55" in txt
        assert "M00" in txt or "M0" in txt
        assert len(seg_map) == len(opt_segs)
        assert all(1 <= ln <= line_count for ln in seg_map)

    # Haas WIPS-R probes ONLY the workpiece (G54 & G55 OMP40-2 Rectangle Block); pre-measured tools are NOT probed in-program
    haas_txt = res_op2.gcode_by_dialect["haas_ngc"]["text"]
    assert "G65 P9995 A0." not in haas_txt
    assert "G65 P9832" not in haas_txt and "G65 P9833" not in haas_txt
    assert "G65 P9810" not in haas_txt and "G65 P9811" not in haas_txt and "G65 P9812" not in haas_txt
    assert "G65 P9995 W54. A20. H-" in haas_txt
    assert "G65 P9995 W54. A13. D" in haas_txt and "#5083 - #5043" in haas_txt
    assert "G65 P9995 W55. A20. H-" in haas_txt
    assert "G65 P9995 W55. A13. D" in haas_txt
    # RS274 uses G38.2 touch probe + G10 L20 on workpiece (no G10 L1 per-tool probing)
    assert "G38.2" in res_op2.gcode_by_dialect["rs274"]["text"]
    assert "G10 L1" not in res_op2.gcode_by_dialect["rs274"]["text"]

    # 3D sculptured B-spline ball-endmill scallop surfacing on Titan-M9
    res_3d = execute_tamp_pipeline(
        EXAMPLE_PARTS_DIR / "Titan-M9.step",
        part_id="test-m9-3d",
        title="TITAN-9M 3D Scallop",
        unit_system="inches",
        opt_iters_per_op=8,
    )
    assert res_3d.safety_pass is True
    assert res_3d.min_vise_clearance_mm >= 1.27
    assert res_3d.operations[0].op_kind == "wips_probe"
    assert not any(op.op_kind == "ots_tool_set" for op in res_3d.operations)
    assert any(op.op_kind == "3d_ball_scallop" for op in res_3d.operations)
    assert any(t["entity_type"] == "ball end mill" for t in res_3d.tools_table.values())

    # Verify workpiece probing + T10 ATC swap are strictly accounted for in total cycle time
    res_no_probe = execute_tamp_pipeline(
        EXAMPLE_PARTS_DIR / "Titan-M1.step",
        part_id="test-m1-no-probe",
        title="TITAN-1M No Probe",
        enable_probing=False,
        opt_iters_per_op=0,
    )
    res_with_probe = execute_tamp_pipeline(
        EXAMPLE_PARTS_DIR / "Titan-M1.step",
        part_id="test-m1-with-probe",
        title="TITAN-1M With Probe",
        enable_probing=True,
        opt_iters_per_op=0,
    )
    assert res_with_probe.min_vise_clearance_mm >= 1.27
    probe_dur = res_with_probe.viewer_variants["chipload_ste"]["engagement"]["probing_time_s"]
    assert probe_dur > 2.5
    assert res_with_probe.opt_chipload_total_time_s >= res_no_probe.opt_chipload_total_time_s + probe_dur - 0.1


def test_flexible_custom_probing_driver_registration() -> None:
    from cam.probing import PROBING_DRIVERS, HaasWipsRDriver, ProbingConfig, SpindleProbeSpec, register_probing_driver

    class CustomShopProbeDriver(HaasWipsRDriver):
        profile_id = "custom_shop_probe_test"
        package_label = "Custom Shop Spindle Probe + Laser Setter"

        def default_config(self) -> ProbingConfig:
            return ProbingConfig(
                profile_id=self.profile_id,
                spindle_probe=SpindleProbeSpec(
                    model_id="custom_omp60",
                    label="Custom OMP60 Probe",
                    tool_number=98,
                    stylus_diameter_mm=6.0,
                    stylus_length_mm=60.0,
                ),
            )

    register_probing_driver(CustomShopProbeDriver())
    try:
        res = execute_tamp_pipeline(
            EXAMPLE_PARTS_DIR / "Titan-M1.step",
            part_id="test-custom-probe",
            title="Custom Probe Driver Test",
            probing_profile="custom_shop_probe_test",
            opt_iters_per_op=4,
        )
        assert res.safety_pass is True
        assert res.operations[0].op_kind == "wips_probe"
        assert res.operations[0].tool_number == 98
        assert "T98 M6" in res.haas_ngc_program
        assert res.setup_sheet["probe_package"]["profile_id"] == "custom_shop_probe_test"
    finally:
        PROBING_DRIVERS.pop("custom_shop_probe_test", None)


def _start_test_server(tmp_path: Path) -> Tuple[SimulatorHTTPServer, int, threading.Thread]:
    viewer_root = PROJECT_ROOT / "viewer"
    run_dir = tmp_path / "run_srv"
    sim_dir = run_dir / "simulator_viewer"
    (sim_dir / "cases").mkdir(parents=True)
    (sim_dir / "meshes").mkdir(parents=True)
    for sub in ("rustcnc_projects", "camotics_projects", "haas_ngc_packets", "tamp_shop_packets"):
        (run_dir / sub).mkdir(parents=True)
    (sim_dir / "manifest.json").write_text(
        json.dumps({"format": "diffcam_simulator_viewer_v2", "cases": []}),
        encoding="utf-8",
    )
    srv = SimulatorHTTPServer(
        ("127.0.0.1", 0),
        viewer_root=viewer_root,
        run_dir=run_dir,
        rate_limiter=SlidingWindowRateLimiter(max_requests=500, window_s=10.0),
        compute_rate_limiter=SlidingWindowRateLimiter(max_requests=50, window_s=60.0),
        example_parts_dir=EXAMPLE_PARTS_DIR,
    )
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, port, th


def _get_session_and_csrf(port: int, extra_headers: Dict[str, str] | None = None) -> Tuple[str, str, Dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request("GET", "/api/session", headers=extra_headers or {})
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        set_cookie = resp.getheader("Set-Cookie") or ""
        assert resp.status == 200
        assert "HttpOnly" in set_cookie
        assert "SameSite=Strict" in set_cookie
        jar = http.cookies.SimpleCookie()
        jar.load(set_cookie)
        cookie_pair = next(f"{k}={m.value}" for k, m in jar.items())
        return cookie_pair, body["csrf_token"], body
    finally:
        conn.close()


def test_interactive_upload_replan_and_csrf_security(tmp_path: Path) -> None:
    srv, port, th = _start_test_server(tmp_path)
    try:
        # 1. Session endpoint + HTTPS __Host- cookie upgrade verification
        cookie_hdr, csrf_tok, sess_payload = _get_session_and_csrf(port)
        assert len(csrf_tok) == 64
        assert len(sess_payload["tool_catalog"]["tools"]) >= 600
        assert len(sess_payload["example_parts"]) == 10

        tls_cookie_hdr, _, _ = _get_session_and_csrf(port, {"X-Forwarded-Proto": "https"})
        assert tls_cookie_hdr.startswith("__Host-diffcam_sid=")

        # 2. Method allow-lists: GET /api/machine-part -> 405; POST /data/manifest.json -> 405
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        conn.request("GET", "/api/machine-part")
        r_m1 = conn.getresponse()
        r_m1.read()
        assert r_m1.status == 405
        assert r_m1.getheader("Allow") == "POST"

        conn.request("POST", "/data/manifest.json", body=b"{}", headers={"Content-Type": "application/json"})
        r_m2 = conn.getresponse()
        r_m2.read()
        assert r_m2.status == 405
        assert r_m2.getheader("Allow") == "GET, HEAD"
        conn.close()

        def _post_machine(payload: Dict, *, headers_override: Dict[str, str] | None = None) -> Tuple[int, Dict]:
            raw = json.dumps(payload).encode("utf-8")
            hdrs = {
                "Content-Type": "application/json",
                "Cookie": cookie_hdr,
                "X-CSRF-Token": csrf_tok,
                "Origin": f"http://127.0.0.1:{port}",
            }
            if headers_override is not None:
                hdrs.update(headers_override)
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            try:
                c.request("POST", "/api/machine-part", body=raw, headers=hdrs)
                resp = c.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                return resp.status, data
            finally:
                c.close()

        # 3. Missing/wrong CSRF token & Cross-Origin Origin header -> 403 Forbidden
        st_bad_csrf, _ = _post_machine({"source_mode": "example", "example_id": "titan-m1"}, headers_override={"X-CSRF-Token": "0" * 64})
        assert st_bad_csrf == 403

        st_cross_origin, _ = _post_machine(
            {"source_mode": "example", "example_id": "titan-m1"},
            headers_override={"Origin": "https://evil.example"},
        )
        assert st_cross_origin == 403

        # 4. Spoofed STEP magic bytes & disallowed extension -> 400 Bad Request
        spoof_b64 = base64.b64encode(b"<script>alert(1)</script>").decode("ascii")
        st_spoof, _ = _post_machine(
            {"source_mode": "upload", "filename": "evil.step", "cad_base64": spoof_b64}
        )
        assert st_spoof == 400

        st_ext, _ = _post_machine(
            {"source_mode": "upload", "filename": "payload.svg", "cad_base64": spoof_b64}
        )
        assert st_ext == 400

        # 5. Valid CAD Upload (.step) -> quarantined outside web roots with 0o600 permissions + full plan generated
        step_bytes = (EXAMPLE_PARTS_DIR / "Titan-M2.step").read_bytes()
        step_b64 = base64.b64encode(step_bytes).decode("ascii")
        st_up, res_up = _post_machine(
            {
                "source_mode": "upload",
                "filename": "Titan-M2.step",
                "cad_base64": step_b64,
                "part_title": "Uploaded TITAN-2M",
                "unit_system": "inches",
                "crib_mode": "all_unit",
                "stock_material_id": "al_6061_t6",
                "tool_material_id": "carbide_coated",
                "controller_dialect": "fanuc",
                "enable_probing": True,
                "opt_iters": 6,
            }
        )
        assert st_up == 200, res_up
        assert res_up["ok"] is True
        case_entry = res_up["case_entry"]
        new_cid = case_entry["case_id"]

        # Verify quarantine directory & file permissions (0o700 dir, 0o600 UUID file, unroutable over HTTP)
        q_files = list(srv.quarantine_root.iterdir())
        assert len(q_files) == 1
        q_mode = stat.S_IMODE(os.stat(q_files[0]).st_mode)
        assert q_mode == 0o600
        assert "Titan-M2" not in q_files[0].name

        c_check = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c_check.request("GET", f"/uploads_quarantine/{q_files[0].name}")
        r_q = c_check.getresponse()
        r_q.read()
        assert r_q.status == 404

        # Fetch newly generated case JSON via HTTP
        case_url = res_up["case_json_url"] if res_up["case_json_url"].startswith("/") else f"/{res_up['case_json_url']}"
        c_check.request("GET", case_url)
        r_case = c_check.getresponse()
        case_doc = json.loads(r_case.read().decode("utf-8"))
        c_check.close()
        assert r_case.status == 200
        assert "tools_table" in case_doc
        opt_var = next(v for v in case_doc["variants"] if v["id"] == "chipload_ste")
        assert "fanuc" in opt_var["gcode_by_dialect"]

        # 6. Re-plan same case with Metric Starter Shop Crib + Inch G20 Output Post!
        cribs_val = sess_payload["tool_catalog"]["starter_cribs"]
        cribs_iter = cribs_val.values() if isinstance(cribs_val, dict) else cribs_val
        metric_crib = next(c["tool_ids"] for c in cribs_iter if c["unit_system"] == "millimeters")
        st_re, res_re = _post_machine(
            {
                "source_mode": "replan_case",
                "case_id": new_cid,
                "source_cad_id": case_entry["source_cad_id"],
                "unit_system": "millimeters",
                "output_units": "inch",
                "crib_mode": "selected_crib",
                "allowed_tool_ids": metric_crib,
                "controller_dialect": "mazak",
                "opt_iters": 6,
            }
        )
        assert st_re == 200, res_re
        assert res_re["ok"] is True

        # Fetch updated case JSON and confirm G20 inch + G21 mm exports both exist on disk
        re_case_url = res_re["case_json_url"] if res_re["case_json_url"].startswith("/") else f"/{res_re['case_json_url']}"
        c_re = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            c_re.request("GET", re_case_url)
            r_re_case = c_re.getresponse()
            re_case_doc = json.loads(r_re_case.read().decode("utf-8"))
            assert r_re_case.status == 200
            assert re_case_doc["output_units"] == "inch"
            in_nc_url = re_case_doc["haas_nc_inch_url"]
            mm_nc_url = re_case_doc["haas_nc_mm_url"]
            c_re.request("GET", in_nc_url if in_nc_url.startswith("/") else f"/{in_nc_url}")
            r_in = c_re.getresponse()
            in_nc_body = r_in.read().decode("utf-8")
            assert r_in.status == 200 and "G20" in in_nc_body
            c_re.request("GET", mm_nc_url if mm_nc_url.startswith("/") else f"/{mm_nc_url}")
            r_mm = c_re.getresponse()
            mm_nc_body = r_mm.read().decode("utf-8")
            assert r_mm.status == 200 and "G21" in mm_nc_body
        finally:
            c_re.close()

        # Invalid output_units value rejected with HTTP 400
        st_bad_u, _ = _post_machine(
            {
                "source_mode": "replan_case",
                "case_id": new_cid,
                "source_cad_id": case_entry["source_cad_id"],
                "unit_system": "millimeters",
                "output_units": "bad_unit",
            }
        )
        assert st_bad_u == 400

        # 7. Re-plan with custom oversize billet via HTTP API (2.0 mm top margin) + validation checks
        st_cust, res_cust = _post_machine(
            {
                "source_mode": "replan_case",
                "case_id": new_cid,
                "source_cad_id": case_entry["source_cad_id"],
                "unit_system": "inches",
                "output_units": "inch",
                "crib_mode": "full_unit_library",
                "stock_mode": "custom",
                "stock_dims_mm": [139.7, 76.2, 31.75],
                "stock_top_margin_mm": 2.0,
                "opt_iters": 4,
            }
        )
        assert st_cust == 200, res_cust
        cust_case_url = res_cust["case_json_url"] if res_cust["case_json_url"].startswith("/") else f"/{res_cust['case_json_url']}"
        c_cust = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            c_cust.request("GET", cust_case_url)
            r_cc = c_cust.getresponse()
            cust_doc = json.loads(r_cc.read().decode("utf-8"))
            assert r_cc.status == 200
            assert cust_doc["cad_metadata"]["has_custom_stock"] is True
            assert cust_doc["cad_metadata"]["stock_mode"] == "custom"
            assert cust_doc["cad_metadata"]["stock_dims_mm"] == pytest.approx([139.7, 76.2, 31.75], abs=1e-2)
            assert cust_doc["cad_metadata"]["auto_stock_dims_mm"][0] < 139.7
            assert cust_doc["setup_sheet"]["stock_dims_mm"] == pytest.approx([139.7, 76.2, 31.75], abs=1e-2)
        finally:
            c_cust.close()

        # Reset back to auto stock
        st_rst, res_rst = _post_machine(
            {
                "source_mode": "replan_case",
                "case_id": new_cid,
                "source_cad_id": case_entry["source_cad_id"],
                "unit_system": "inches",
                "stock_mode": "auto",
                "opt_iters": 4,
            }
        )
        assert st_rst == 200, res_rst
        rst_case_url = res_rst["case_json_url"] if res_rst["case_json_url"].startswith("/") else f"/{res_rst['case_json_url']}"
        c_rst = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            c_rst.request("GET", rst_case_url)
            rst_doc = json.loads(c_rst.getresponse().read().decode("utf-8"))
            assert rst_doc["cad_metadata"]["has_custom_stock"] is False
            assert rst_doc["cad_metadata"]["stock_dims_mm"] == pytest.approx(
                rst_doc["cad_metadata"]["auto_stock_dims_mm"], abs=1e-2
            )
        finally:
            c_rst.close()

        # Invalid stock payloads -> HTTP 400; undersized fitting part -> HTTP 422
        for bad_stock_payload in (
            {"stock_mode": "giant"},
            {"stock_mode": "custom", "stock_dims_mm": [True, 50.0, 20.0]},
            {"stock_mode": "custom", "stock_dims_mm": [50.0, 50.0]},
            {"stock_mode": "custom", "stock_dims_mm": [500.0, 50.0, 20.0]},
            {"stock_mode": "custom", "stock_dims_mm": [80.0, 60.0, 25.0], "stock_top_margin_mm": -1.0},
        ):
            p = {
                "source_mode": "replan_case",
                "case_id": new_cid,
                "source_cad_id": case_entry["source_cad_id"],
                "unit_system": "millimeters",
            }
            p.update(bad_stock_payload)
            st_b, _ = _post_machine(p)
            assert st_b == 400, f"expected 400 for {bad_stock_payload}, got {st_b}"

        st_small, res_small = _post_machine(
            {
                "source_mode": "replan_case",
                "case_id": new_cid,
                "source_cad_id": case_entry["source_cad_id"],
                "unit_system": "millimeters",
                "stock_mode": "custom",
                "stock_dims_mm": [10.0, 10.0, 5.0],
                "opt_iters": 4,
            }
        )
        assert st_small == 422, res_small
        assert "smaller than" in res_small.get("error", "").lower()
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5.0)


def test_levelset_clearing_depth_first_stay_down_two_pockets() -> None:
    """Verify two disconnected multi-depth pockets are cleared depth-first stay-down (<= 3 Z-safe lifts)."""
    import numpy as np
    from cam.arbitrary_cad_ops import build_levelset_clearing_motion_plan

    xs = np.linspace(-30.0, 30.0, 121)
    ys = np.linspace(-15.0, 15.0, 61)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    z_tgt = np.zeros_like(gx)
    # Pocket A on left (x in [-24, -6]) and Pocket B on right (x in [6, 24]), both 9.0 mm deep
    pck_a = (gx >= -24.0) & (gx <= -6.0) & (gy >= -9.0) & (gy <= 9.0)
    pck_b = (gx >= 6.0) & (gx <= 24.0) & (gy >= -9.0) & (gy <= 9.0)
    z_tgt[pck_a] = -9.0
    z_tgt[pck_b] = -9.0
    z_ipw = np.zeros_like(gx)

    plan = build_levelset_clearing_motion_plan(
        xs,
        ys,
        z_tgt,
        z_ipw,
        cutter_radius_mm=3.0,
        z_top_start_mm=0.0,
        z_bottom_limit_mm=-9.0,
        doc_mm=3.0,
        woc_mm=2.0,
        base_feed_mm_s=15.0,
        z_safe_mm=6.0,
    )
    z_lifts = [
        s
        for s in plan.segments
        if s.end_mm[2] > s.start_mm[2] + 1.0 and s.end_mm[2] >= 5.5
    ]
    # Only 2 Z-safe retracts needed (1 after finishing all 3 depths of Pocket A, 1 after finishing Pocket B)!
    assert len(z_lifts) <= 3, f"expected depth-first stay-down clearing, got {len(z_lifts)} Z-lifts"

    # Confirm sign of X does not flip-flop across Z-levels: all cuts on first pocket finish before second pocket starts
    cut_sides = [
        -1 if 0.5 * (s.start_mm[0] + s.end_mm[0]) < 0.0 else 1
        for s in plan.segments
        if max(s.start_mm[2], s.end_mm[2]) < -0.5
    ]
    side_switches = sum(1 for a, b in zip(cut_sides, cut_sides[1:]) if a != b)
    assert side_switches == 1, f"expected 1 pocket-to-pocket transition (depth-first), got {side_switches}"


def test_step_custom_stock_replanning_with_larger_billet() -> None:
    # Verify real STEP geometry (Titan-M1) plans cleanly inside a larger custom bar billet (4.5" x 2.5" x 1.0")
    res = execute_tamp_pipeline(
        EXAMPLE_PARTS_DIR / "Titan-M1.step",
        part_id="test-m1-custom-bar",
        title="TITAN-1M Custom Bar",
        unit_system="inches",
        output_units="inch",
        custom_stock_dims_mm=(114.3, 63.5, 25.4),
        stock_top_margin_mm=2.0,
        opt_iters_per_op=4,
    )
    assert res.safety_pass is True
    assert res.gouge_volume_mm3 == pytest.approx(0.0, abs=1e-6)
    assert res.min_vise_clearance_mm >= 1.27
    assert res.cad_metadata["has_custom_stock"] is True
    assert res.cad_metadata["stock_dims_mm"] == pytest.approx([114.3, 63.5, 25.4], abs=1e-2)
    assert res.cad_metadata["auto_stock_dims_mm"][0] < 114.3
    assert res.setup_sheet["has_custom_stock"] is True
    assert res.setup_sheet["stock_dims_mm"] == pytest.approx([114.3, 63.5, 25.4], abs=1e-2)
    assert res.setup_sheet["auto_stock_dims_mm"][0] < 114.3


def test_no_false_threads_on_plain_holes_and_us_crib_complete_drills() -> None:
    from cam.step_brep import _match_tap_drill

    # 1. Plain unchamfered / uncounterbored through-holes without explicit STEP thread metadata must NOT match threads
    for dia_mm in (3.208, 3.250, 4.20, 5.10, 6.35):
        assert _match_tap_drill(dia_mm, "inch", is_through=True, has_lead_relief=False, has_explicit_thread=False) == (None, None, None)
        assert _match_tap_drill(dia_mm, "mm", is_through=True, has_lead_relief=False, has_explicit_thread=False) == (None, None, None)

    # Explicit STEP thread token or chamfered/lead-relieved tapped hole DOES match genuine threads
    spec_unf, _, _ = _match_tap_drill(4.01, "inch", is_through=True, has_lead_relief=False, has_explicit_thread=True)
    assert spec_unf == "#10-32 UNF"
    spec_unc, _, _ = _match_tap_drill(3.80, "inch", is_through=True, has_lead_relief=False, has_explicit_thread=True)
    assert spec_unc == "#10-24 UNC"
    spec_lr, _, _ = _match_tap_drill(5.10, "inch", is_through=True, has_lead_relief=True, has_explicit_thread=False)
    assert spec_lr == "1/4-20 UNC"

    # Real Titan threads stay detected; quarantine custom part has 0 false threads if present on disk
    m4 = load_step_brep(EXAMPLE_PARTS_DIR / "Titan-M4.step")
    assert any(h.thread_spec for h in m4.op1_holes)
    q_step = PROJECT_ROOT / "runs" / "pub-v2-20261110" / "uploads_quarantine" / "dd90c6a5961a4c08b3f13dfb972f7f6c.step"
    if q_step.is_file():
        q_res = load_step_brep(q_step)
        assert len(q_res.op1_holes) == 4
        assert not any(h.thread_spec for h in (*q_res.op1_holes, *q_res.op2_holes))

    # 2. US Tool Crib preset enables all 48 fractional (1/64"..3/4"), 80 wire gauge (#1..#80), and 26 letter (A..Z) drills
    us_ids = set(DEFAULT_TOOL_LIBRARY.get_starter_cribs()["us_haas_10t"]["tool_ids"])
    for n in range(1, 49):
        assert f"hole_in_drill_{n}_64" in us_ids
    for g in range(1, 81):
        assert f"hole_in_drill_num_{g:02d}" in us_ids
    for code in range(ord("A"), ord("Z") + 1):
        assert f"hole_in_drill_ltr_{chr(code)}" in us_ids


def test_holes_drilled_not_bored_exact_contour_and_op2_back_finish() -> None:
    import math
    import numpy as np
    from cam.arbitrary_cad_ops import _closest_pts_on_segs_2d, _slice_mesh_boundary_segments_2d
    from cam.tamp_planner import (
        HoleBlueprint,
        PocketBlueprint,
        PrismaticPartBlueprint,
        build_stl_from_blueprint,
        load_stl_mesh,
    )

    us_crib = list(DEFAULT_TOOL_LIBRARY.get_starter_cribs()["us_haas_10t"]["tool_ids"])
    # Flange through-hole Ø3.175 (1/8") + pocket-floor hole Ø6.35 (1/4") + taller carrier-hat stock for Op2
    bp = PrismaticPartBlueprint(
        part_id="exact-fin-drill-op2",
        title="Exact Finish + Drill Only + Op2 Back Finish",
        outer_min_mm=(-22.0, -16.0, -9.0),
        outer_max_mm=(22.0, 16.0, 0.0),
        stock_top_margin_mm=1.0,
        vise_grip_z_mm=2.0,
        pockets=(
            PocketBlueprint(min_xy_mm=(-10.0, -8.0), max_xy_mm=(14.0, 8.0), floor_z_mm=-4.0, corner_fillet_mm=2.5),
        ),
        holes=(
            HoleBlueprint(center_xy_mm=(-16.0, 0.0), diameter_mm=3.175, z_top_mm=0.0, z_bottom_mm=-9.0),
            HoleBlueprint(center_xy_mm=(2.0, 0.0), diameter_mm=6.35, z_top_mm=-4.0, z_bottom_mm=-9.0),
        ),
    )
    stl_bytes = build_stl_from_blueprint(bp, pitch_mm=0.25)

    res = execute_tamp_pipeline(
        stl_bytes,
        part_id="exact-fin-drill-op2",
        title="Exact Finish + Drill Only + Op2 Back Finish",
        unit_system="inches",
        output_units="inch",
        allowed_tool_ids=us_crib,
        setup_mode="auto",
        custom_stock_dims_mm=(44.0, 32.0, 20.0),
        stock_top_margin_mm=1.0,
        opt_iters_per_op=6,
    )
    assert res.safety_pass is True
    assert res.gouge_volume_mm3 == pytest.approx(0.0, abs=1e-6)

    # Drillable holes use spot + peck_drill, NEVER helical_bore
    assert not any(op.op_kind == "helical_bore" for op in res.operations)
    peck_ops = [op for op in res.operations if op.op_kind == "peck_drill"]
    assert sum(len(op.brep_holes_spec) for op in peck_ops) == 2

    # 2.5D milling & contour_finish never enter the sealed flange hole cylinder (-16.0, 0.0)
    milling_kinds = {"levelset_rough", "levelset_rest_finish", "contour_finish"}
    opt_segs = res.viewer_variants["chipload_ste"]["segments"]
    same_segs = res.viewer_variants["shac_chipload"]["segments"]
    for seg in opt_segs:
        if seg.get("op_kind") in milling_kinds and seg.get("kind") != "rapid":
            for pt in (seg["start"], seg["end"]):
                if math.hypot(pt[0] - (-16.0), pt[1] - 0.0) < 0.5 * 3.175 + 0.15:
                    assert pt[2] >= -0.35

    # Op2 setup is enabled in auto mode for carrier hat, including rough facing + dedicated op2_face_finish
    assert any(op.setup_index == 2 and op.op_kind == "op2_hat_facing" for op in res.operations)
    assert any(op.setup_index == 2 and op.op_kind == "op2_face_finish" for op in res.operations)
    assert any(op.op_kind == "contour_finish" for op in res.operations)

    # Finishing ops have 0 XY shift and identical segment geometry between same-speed and chipload-opt
    fin_kinds = {"contour_finish", "op2_face_finish"}
    for m in res.per_op_metrics:
        if m["op_kind"] in fin_kinds:
            assert m["max_xy_shift_mm"] == 0.0
            assert m["opt_chipload_time_s"] <= m["same_speed_time_s"] + 1e-6

    opt_fin = [s for s in opt_segs if s.get("op_kind") in fin_kinds]
    same_fin = [s for s in same_segs if s.get("op_kind") in fin_kinds]
    assert len(opt_fin) == len(same_fin) and len(opt_fin) > 10
    for s_o, s_s in zip(opt_fin, same_fin):
        assert s_o["start"] == pytest.approx(s_s["start"], abs=1e-6)
        assert s_o["end"] == pytest.approx(s_s["end"], abs=1e-6)

    # Exact pocket-wall contour verification against true shifted CAD triangles at wall cut elevation (z = -5.0 mm)
    assert res.features.target_stl_bytes is not None
    tris = load_stl_mesh(res.features.target_stl_bytes).triangles_mm
    slice_segs = _slice_mesh_boundary_segments_2d(
        tris,
        -5.0 + 0.015,
        [(2.0, 0.0, 0.5 * 6.5 + 0.12, -5.0)],
        -5.0,
    )
    from cam.contour_arcs import Arc2D, sample_arc_points

    cf_op = next(op for op in res.operations if op.op_kind == "contour_finish")
    r_cut_cf = float(cf_op.tool_assembly.cutter_radius_mm)
    wall_verts = []
    for s in opt_segs:
        if s.get("op_kind") == "contour_finish" and s.get("kind") != "rapid":
            if abs(s["start"][2] - (-5.0)) <= 1e-3 and abs(s["end"][2] - (-5.0)) <= 1e-3:
                if s.get("kind") == "arc" and s.get("arc"):
                    arc_m = s["arc"]
                    r_a = math.hypot(s["start"][0] - arc_m["center"][0], s["start"][1] - arc_m["center"][1])
                    pts_a = sample_arc_points(
                        Arc2D(
                            start=(s["start"][0], s["start"][1]),
                            end=(s["end"][0], s["end"][1]),
                            center=(arc_m["center"][0], arc_m["center"][1]),
                            radius=r_a,
                            cw=(str(arc_m["direction"]).upper() == "CW"),
                        ),
                        max_chord_err_mm=0.05,
                    )
                    for px_a, py_a in pts_a:
                        if -12.0 <= px_a <= 16.0 and -10.0 <= py_a <= 10.0:
                            wall_verts.append([float(px_a), float(py_a)])
                else:
                    for pt in (s["start"], s["end"]):
                        if -12.0 <= pt[0] <= 16.0 and -10.0 <= pt[1] <= 10.0:
                            wall_verts.append([pt[0], pt[1]])
    assert len(wall_verts) >= 20
    _, d_wall = _closest_pts_on_segs_2d(np.asarray(wall_verts, dtype=np.float64), slice_segs)
    on_wall = np.abs(d_wall - r_cut_cf) <= 0.01
    assert int(np.sum(on_wall)) >= 20
    assert float(np.max(np.abs(d_wall[on_wall] - r_cut_cf))) <= 0.002


def test_http_drill_tolerance_prompt_and_ui_modal_security(tmp_path: Path) -> None:
    import re
    from cam.tamp_planner import (
        HoleBlueprint,
        PocketBlueprint,
        PrismaticPartBlueprint,
        build_stl_from_blueprint,
    )

    us_crib = list(DEFAULT_TOOL_LIBRARY.get_starter_cribs()["us_haas_10t"]["tool_ids"])
    # Ø5.00 mm hole lies between #9 (4.9784 mm) and #8 (5.0546 mm): diff = 0.0216 mm > 0.0127 mm exact tol
    bp = PrismaticPartBlueprint(
        part_id="http-drill-tol-00",
        title="Drill Tol HTTP Test",
        outer_min_mm=(-20.0, -15.0, -8.0),
        outer_max_mm=(20.0, 15.0, 0.0),
        stock_top_margin_mm=1.0,
        vise_grip_z_mm=2.0,
        pockets=(PocketBlueprint(min_xy_mm=(-11.0, -8.0), max_xy_mm=(11.0, 8.0), floor_z_mm=-3.0, corner_fillet_mm=2.5),),
        holes=(HoleBlueprint(center_xy_mm=(0.0, 0.0), diameter_mm=5.0, z_top_mm=-3.0, z_bottom_mm=-8.0),),
    )
    stl_b64 = base64.b64encode(build_stl_from_blueprint(bp, pitch_mm=0.25)).decode("ascii")

    srv, port, _thread = _start_test_server(tmp_path)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.request("GET", "/api/session")
        r_sess = conn.getresponse()
        sess = json.loads(r_sess.read().decode("utf-8"))
        assert r_sess.status == 200
        cookie_hdr = r_sess.getheader("Set-Cookie") or ""
        jar = http.cookies.SimpleCookie()
        jar.load(cookie_hdr)
        sid_cookie = f"diffcam_sid={jar['diffcam_sid'].value}"
        csrf = sess["csrf_token"]
        headers = {
            "Content-Type": "application/json",
            "Cookie": sid_cookie,
            "X-CSRF-Token": csrf,
        }

        base_req = {
            "source_mode": "upload",
            "filename": "drill_tol_part.stl",
            "cad_base64": stl_b64,
            "part_title": "Drill Tol HTTP Test",
            "unit_system": "inches",
            "output_units": "inch",
            "crib_mode": "selected_crib",
            "allowed_tool_ids": us_crib,
            "setup_mode": "auto",
            "opt_iters": 4,
            "prompt_drill_tolerance": True,
        }

        # 1. Upload with prompt_drill_tolerance=True triggers interactive drill tolerance prompt
        conn.request("POST", "/api/machine-part", body=json.dumps(base_req).encode("utf-8"), headers=headers)
        r_prompt = conn.getresponse()
        d_prompt = json.loads(r_prompt.read().decode("utf-8"))
        assert r_prompt.status == 200
        assert d_prompt["ok"] is False
        assert d_prompt["needs_drill_tolerance"] is True
        src_cad_id = d_prompt["source_cad_id"]
        assert src_cad_id.startswith("cad-")
        assert len(d_prompt["unmatched_holes"]) == 1
        assert d_prompt["unmatched_holes"][0]["diameter_mm"] == pytest.approx(5.0, abs=1e-2)

        # 2. Invalid tolerance/flag values are rejected with 400 Bad Request
        for bad_patch in (
            {"drill_tolerance_mm": True},
            {"drill_tolerance_mm": -0.05},
            {"drill_tolerance_mm": 6.0},
            {"drill_tolerance_mm": "bad"},
            {"prompt_drill_tolerance": "yes"},
        ):
            bad_req = dict(base_req, **bad_patch)
            conn.request("POST", "/api/machine-part", body=json.dumps(bad_req).encode("utf-8"), headers=headers)
            r_bad = conn.getresponse()
            _ = r_bad.read()
            assert r_bad.status == 400

        # 3. Replan using returned source_cad_id (even with empty case_id) & drill_tolerance_mm=0.05 succeeds
        replan_req = dict(
            base_req,
            source_mode="replan_case",
            source_cad_id=src_cad_id,
            case_id="",
            cad_base64="",
            prompt_drill_tolerance=False,
            drill_tolerance_mm=0.05,
        )
        conn.request("POST", "/api/machine-part", body=json.dumps(replan_req).encode("utf-8"), headers=headers)
        r_ok = conn.getresponse()
        d_ok = json.loads(r_ok.read().decode("utf-8"))
        assert r_ok.status == 200
        assert d_ok["ok"] is True

        conn.request("GET", d_ok["case_json_url"])
        r_case = conn.getresponse()
        case_data = json.loads(r_case.read().decode("utf-8"))
        assert r_case.status == 200
        op_kinds = [op["op_kind"] for op in case_data["operations_table"]]
        assert "peck_drill" in op_kinds
        assert "helical_bore" not in op_kinds
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()

    # 4. Frontend XSS / unsafe sink scan + presence of #drill-tol-modal & Op2 Back Finish label
    html_txt = (PROJECT_ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    css_txt = (PROJECT_ROOT / "viewer" / "styles.css").read_text(encoding="utf-8")
    app_txt = (PROJECT_ROOT / "viewer" / "app.js").read_text(encoding="utf-8")
    assert 'id="drill-tol-modal"' in html_txt
    assert ".drill-tol-list" in css_txt
    assert "openDrillToleranceModal" in app_txt
    assert "confirmDrillToleranceModal" in app_txt
    assert 'op2_face_finish: "Op2 Back Finish"' in app_txt
    for forbidden_pat in (
        r"\binnerHTML\b",
        r"\bouterHTML\b",
        r"\binsertAdjacentHTML\b",
        r"\bdocument\.write\b",
        r"\bwindow\.prompt\b",
        r"\bwindow\.alert\b",
        r"\bwindow\.confirm\b",
        r"\blocalStorage\b",
        r"\bsessionStorage\b",
        r"\.style\.",
    ):
        assert not re.search(forbidden_pat, html_txt), f"Forbidden sink {forbidden_pat} found in viewer/index.html"
    # Strip single-line comments before scanning JS for forbidden sinks (ignoring header security note)
    app_code_only = "\n".join(ln for ln in app_txt.splitlines() if not ln.lstrip().startswith("//"))
    for forbidden_pat in (
        r"\binnerHTML\b",
        r"\bouterHTML\b",
        r"\binsertAdjacentHTML\b",
        r"\bdocument\.write\b",
        r"\bwindow\.prompt\b",
        r"\bwindow\.alert\b",
        r"\bwindow\.confirm\b",
        r"\blocalStorage\b",
        r"\bsessionStorage\b",
        r"\.style\.",
    ):
        assert not re.search(forbidden_pat, app_code_only), f"Forbidden sink {forbidden_pat} found in viewer/app.js"
    assert not re.search(r"\bstyle\s*=|\bon[a-z]+\s*=", html_txt, flags=re.IGNORECASE)


def test_titan_m1_step_watertight_symmetric_x_walls_no_diagonal_cut() -> None:
    import numpy as np

    step_path = EXAMPLE_PARTS_DIR / "Titan-M1.step"
    m1 = load_step_brep(step_path)

    # 1. Verify 2-manifold watertightness (0 boundary edges across all faces)
    verts = m1.oriented_triangles_mm.reshape(-1, 3)
    q = np.round(verts * 100.0).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    fv = inv.reshape(-1, 3)
    maxv = int(np.max(inv)) + 1
    ea = np.concatenate([fv[:, 0], fv[:, 1], fv[:, 2]])
    eb = np.concatenate([fv[:, 1], fv[:, 2], fv[:, 0]])
    ek = np.minimum(ea, eb) * np.int64(maxv) + np.maximum(ea, eb)
    _, edge_counts = np.unique(ek, return_counts=True)
    assert int(np.sum(edge_counts != 2)) == 0

    # 2. Verify full planar triangulation area of top (#1117) and bottom (#1116) faces
    f1117 = next(f for f in m1.faces if f.face_id == 1117)
    f1116 = next(f for f in m1.faces if f.face_id == 1116)
    assert f1117.area_mm2 == pytest.approx(2179.79, abs=1.0)
    assert f1116.area_mm2 == pytest.approx(4880.27, abs=1.0)

    # 3. Verify symmetric -X and +X rim heights in G54 target heightfield
    feats = load_cad_part(step_path)
    ym = (feats.ys_mm >= -15.0) & (feats.ys_mm <= 15.0)
    neg_xm = (feats.xs_mm >= -50.0) & (feats.xs_mm <= -46.5)
    pos_xm = (feats.xs_mm >= 46.5) & (feats.xs_mm <= 50.0)
    z_neg = feats.z_target_grid_mm[np.ix_(neg_xm, ym)]
    z_pos = feats.z_target_grid_mm[np.ix_(pos_xm, ym)]
    assert float(np.max(z_pos)) == pytest.approx(-1.5, abs=0.05)
    assert float(np.min(z_pos)) == pytest.approx(-1.5, abs=0.05)
    assert float(np.mean(z_pos)) == pytest.approx(float(np.mean(z_neg)), abs=0.25)

    # 4. Verify end-to-end machining never cuts diagonally through the +X solid rim wall
    res = execute_tamp_pipeline(step_path, part_id="test-m1-xwall", opt_iters_per_op=4)
    assert res.safety_pass is True
    assert res.gouge_volume_mm3 == 0.0
    segs = res.viewer_variants["chipload_ste"]["segments"]
    t_vals = np.linspace(0.0, 1.0, 25)
    for seg in segs:
        if seg.get("setup_index") != 1 or seg.get("kind") != "feed":
            continue
        if seg.get("op_kind") not in ("levelset_rough", "contour_finish"):
            continue
        p0 = np.asarray(seg["start"], dtype=np.float64)
        p1 = np.asarray(seg["end"], dtype=np.float64)
        r_tool = float(seg["tool_radius_mm"])
        pts = p0[None, :] + t_vals[:, None] * (p1 - p0)[None, :]
        # Solid +X web spans X in [43.5, 50.4] over Y in [-10, 10] with top at Z = -1.5 mm
        cuts_pos_x_web = (
            (pts[:, 2] < -1.65)
            & (pts[:, 1] >= -10.0)
            & (pts[:, 1] <= 10.0)
            & (pts[:, 0] - r_tool + 0.20 < 50.4)
            & (pts[:, 0] + r_tool - 0.20 > 43.5)
        )
        assert not np.any(cuts_pos_x_web), f"Segment overlaps +X wall: {seg}"


def test_stl_import_feature_recognition_parity_with_step_and_http_upload(tmp_path: Path) -> None:
    import numpy as np

    # Security checks on malformed mesh inputs
    with pytest.raises(ValueError):
        reconstruct_brep_from_mesh(np.zeros((0, 3, 3), dtype=np.float64))
    with pytest.raises(ValueError):
        bad_tris = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, float("nan"), 0.0]]], dtype=np.float64)
        reconstruct_brep_from_mesh(bad_tris)

    m1_step = load_step_brep(EXAMPLE_PARTS_DIR / "Titan-M1.step", auto_orient=True)
    m4_step = load_step_brep(EXAMPLE_PARTS_DIR / "Titan-M4.step", auto_orient=True)
    m9_step = load_step_brep(EXAMPLE_PARTS_DIR / "Titan-M9.step", auto_orient=True)

    m1_stl_bytes = m1_step.stl_bytes
    m4_stl_bytes = m4_step.stl_bytes
    m9_stl_bytes = m9_step.stl_bytes
    assert not is_step_payload(m1_stl_bytes[:2048])

    # 1. Titan-M1 STL parity: exact holes, c-bores, c-sinks, #2-56 UNC threads, units, Op2 flip
    f_step = load_cad_part(EXAMPLE_PARTS_DIR / "Titan-M1.step")
    f_stl = load_cad_part(m1_stl_bytes, filename_hint="Titan-M1.stl")
    assert f_stl.is_step_cad is False
    assert f_stl.has_cad_brep_features is True
    assert f_stl.source_unit == "inch"
    assert f_stl.requires_op2_flip is True
    assert len(f_stl.brep_op1_holes) == len(f_step.brep_op1_holes) == 7
    assert sum(1 for h in f_stl.brep_op1_holes if h.counterbore_diameter_mm) == 7
    assert sum(1 for h in f_stl.brep_op1_holes if h.countersink_diameter_mm) == 7
    assert sum(1 for h in f_stl.brep_op1_holes if h.thread_spec == "#2-56 UNC") == 7
    diams_step = sorted(h.diameter_mm for h in f_step.brep_op1_holes)
    diams_stl = sorted(h.diameter_mm for h in f_stl.brep_op1_holes)
    for ds, dl in zip(diams_step, diams_stl):
        assert abs(ds - dl) < 0.02

    # Unquantized 2.057 mm holes are properly flagged against a metric crib
    drill_chk = inspect_unmatched_cad_drills(m1_stl_bytes, filename_hint="Titan-M1.stl", unit_system="millimeters")
    assert drill_chk["has_unmatched"] is True

    # 2. Rotated Y-up STL auto-orients into +Z setup
    rot_z_to_y = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    yup_stl = triangles_to_binary_stl_bytes(m1_step.oriented_triangles_mm @ rot_z_to_y.T)
    f_yup = load_cad_part(yup_stl, filename_hint="Titan-M1_yup.stl", auto_orient=True)
    assert f_yup.setup_axis_label == "+Y->+Z"
    assert len(f_yup.brep_op1_holes) == 7

    # 3. Titan-M4 STL chamfers + Op2 + Titan-M9 STL 3D B-spline freeform
    f_m4_stl = load_cad_part(m4_stl_bytes, filename_hint="Titan-M4.stl")
    assert len(f_m4_stl.brep_op1_chamfers) == 6
    assert len(f_m4_stl.brep_op2_chamfers) == 3
    assert f_m4_stl.requires_op2_flip is True
    m4_ops = plan_tamp_operations(f_m4_stl)
    m4_op_kinds = [op.op_kind for op in m4_ops]
    assert "chamfer_contour" in m4_op_kinds
    assert "thread_mill" in m4_op_kinds
    assert any(op.op_kind == "chamfer_contour" and op.setup_index == 2 for op in m4_ops)

    f_m9_stl = load_cad_part(m9_stl_bytes, filename_hint="Titan-M9.stl")
    assert len(f_m9_stl.brep_op1_freeform) >= 1
    assert len(f_m9_stl.brep_op1_holes) == 5
    assert "3d_ball_scallop" in [op.op_kind for op in plan_tamp_operations(f_m9_stl)]

    # 4. Loopback 127.0.0.1 HTTP /api/machine-part upload on Titan-M1.stl
    srv, port, _thread = _start_test_server(tmp_path)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("GET", "/api/session")
        r_sess = conn.getresponse()
        sess = json.loads(r_sess.read().decode("utf-8"))
        assert r_sess.status == 200
        cookie_hdr = r_sess.getheader("Set-Cookie") or ""
        jar = http.cookies.SimpleCookie()
        jar.load(cookie_hdr)
        sid_cookie = f"diffcam_sid={jar['diffcam_sid'].value}"
        headers = {
            "Content-Type": "application/json",
            "Cookie": sid_cookie,
            "X-CSRF-Token": sess["csrf_token"],
        }
        upload_req = {
            "source_mode": "upload",
            "filename": "Titan-M1.stl",
            "cad_base64": base64.b64encode(m1_stl_bytes).decode("ascii"),
            "part_title": "Titan-M1 STL Upload",
            "unit_system": "inches",
            "output_units": "inch",
            "crib_mode": "all_unit",
            "setup_mode": "auto",
            "opt_iters": 3,
            "prompt_drill_tolerance": False,
        }
        conn.request("POST", "/api/machine-part", body=json.dumps(upload_req).encode("utf-8"), headers=headers)
        r_up = conn.getresponse()
        d_up = json.loads(r_up.read().decode("utf-8"))
        assert r_up.status == 200
        assert d_up["ok"] is True

        conn.request("GET", d_up["case_json_url"])
        r_case = conn.getresponse()
        case_data = json.loads(r_case.read().decode("utf-8"))
        assert r_case.status == 200
        op_kinds = [op["op_kind"] for op in case_data["operations_table"]]
        step_op_kinds = [op.op_kind for op in plan_tamp_operations(f_step, unit_system="inches")]
        assert op_kinds == step_op_kinds
        for expected_op in (
            "levelset_rough",
            "contour_finish",
            "helical_bore",
            "countersink",
            "op2_hat_facing",
            "op2_face_finish",
        ):
            assert expected_op in op_kinds
        feats_sum = case_data["cad_metadata"]["features_summary"]
        assert "c-bores" in feats_sum
        assert "c-sinks" in feats_sum
        assert "threads" in feats_sum
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_delete_uploaded_part_lifecycle_persistence_and_security(tmp_path: Path) -> None:
    import shutil
    import subprocess

    m1_stl_bytes = load_step_brep(EXAMPLE_PARTS_DIR / "Titan-M1.step", auto_orient=True).stl_bytes

    def _post_json(port: int, path: str, payload: Dict, cookie: str, csrf: str, *, headers_override: Dict[str, str] | None = None) -> Tuple[int, Dict]:
        hdrs = {
            "Content-Type": "application/json",
            "Cookie": cookie,
            "X-CSRF-Token": csrf,
            "Origin": f"http://127.0.0.1:{port}",
        }
        if headers_override:
            hdrs.update(headers_override)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            conn.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            data = json.loads(raw) if raw.strip() else {}
            return resp.status, data
        finally:
            conn.close()

    srv, port, _th = _start_test_server(tmp_path)
    run_dir = srv.run_dir
    try:
        cookie_hdr, csrf_tok, _ = _get_session_and_csrf(port)

        # 1. HTTP method allow-list checks for /api/delete-part
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        try:
            for verb in ("GET", "DELETE"):
                conn.request(verb, "/api/delete-part")
                r_m = conn.getresponse()
                r_m.read()
                assert r_m.status == 405
                assert r_m.getheader("Allow") == "POST"
        finally:
            conn.close()

        # 2. CSRF, Origin, Sec-Fetch-Site, traversal, built-in protection, and 404 checks
        st_no_csrf, _ = _post_json(port, "/api/delete-part", {"case_id": "custom-missing-9999"}, cookie_hdr, "")
        assert st_no_csrf == 403
        st_bad_csrf, _ = _post_json(port, "/api/delete-part", {"case_id": "custom-missing-9999"}, cookie_hdr, "f" * 64)
        assert st_bad_csrf == 403
        st_bad_orig, _ = _post_json(
            port,
            "/api/delete-part",
            {"case_id": "custom-missing-9999"},
            cookie_hdr,
            csrf_tok,
            headers_override={"Origin": "https://evil.example"},
        )
        assert st_bad_orig == 403
        st_cross_fetch, _ = _post_json(
            port,
            "/api/delete-part",
            {"case_id": "custom-missing-9999"},
            cookie_hdr,
            csrf_tok,
            headers_override={"Sec-Fetch-Site": "cross-site"},
        )
        assert st_cross_fetch == 403

        for bad_cid in ("", "../etc/passwd", "custom-../../bad"):
            st_bad_id, _ = _post_json(port, "/api/delete-part", {"case_id": bad_cid}, cookie_hdr, csrf_tok)
            assert st_bad_id == 400

        for builtin_cid in ("titan-m1", "pocket-test-00"):
            st_builtin, _ = _post_json(port, "/api/delete-part", {"case_id": builtin_cid}, cookie_hdr, csrf_tok)
            assert st_builtin == 403

        st_missing, _ = _post_json(port, "/api/delete-part", {"case_id": "custom-missing-9999"}, cookie_hdr, csrf_tok)
        assert st_missing == 404

        # 3. Upload STL part -> verify artifacts, manifest sync, and private quarantine index
        st_up, res_up = _post_json(
            port,
            "/api/machine-part",
            {
                "source_mode": "upload",
                "filename": "Titan-M1.stl",
                "cad_base64": base64.b64encode(m1_stl_bytes).decode("ascii"),
                "part_title": "Delete Test STL",
                "unit_system": "inches",
                "output_units": "inch",
                "crib_mode": "all_unit",
                "opt_iters": 3,
                "prompt_drill_tolerance": False,
            },
            cookie_hdr,
            csrf_tok,
        )
        assert st_up == 200, res_up
        entry = res_up["case_entry"]
        cid = entry["case_id"]
        src_cad_id = entry["source_cad_id"]
        assert entry["deletable"] is True

        q_files = list(srv.quarantine_root.iterdir())
        assert len(q_files) == 1
        assert srv.quarantine_index_path.is_file()
        assert srv.quarantine_index_path.parent == srv.run_dir
        assert stat.S_IMODE(os.stat(srv.quarantine_index_path).st_mode) == 0o600

        conn_q = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn_q.request("GET", "/.quarantine_index.json")
            r_idx = conn_q.getresponse()
            r_idx.read()
            assert r_idx.status in (403, 404)
        finally:
            conn_q.close()

        case_json = srv.sim_data_root / "cases" / f"{cid}.json"
        meshes_dir = srv.sim_data_root / "meshes"
        manifest_file = srv.sim_data_root / "manifest.json"
        assert case_json.is_file()
        part_stls = [p for p in meshes_dir.glob(f"{cid}_*.stl") if not p.name.startswith(f"{cid}__softjaws_")]
        sj_stls = list(meshes_dir.glob(f"{cid}__softjaws_*.stl"))
        assert len(part_stls) == 4
        assert len(sj_stls) == 4
        assert (srv.sim_data_root / "cases" / f"{cid}__softjaws.json").is_file()
        assert len(list(srv.haas_root.glob(f"O*_{cid}*.nc"))) >= 1
        assert any(c["case_id"] == cid for c in json.loads(manifest_file.read_text(encoding="utf-8"))["cases"])
    finally:
        srv.shutdown()
        srv.server_close()

    # 4. Restart server on the same run_dir -> confirm persistence, replan via restored index, then full delete
    srv2 = SimulatorHTTPServer(
        ("127.0.0.1", 0),
        viewer_root=PROJECT_ROOT / "viewer",
        run_dir=run_dir,
        rate_limiter=SlidingWindowRateLimiter(max_requests=500, window_s=10.0),
        compute_rate_limiter=SlidingWindowRateLimiter(max_requests=50, window_s=60.0),
        example_parts_dir=EXAMPLE_PARTS_DIR,
    )
    port2 = int(srv2.server_address[1])
    th2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    th2.start()
    try:
        cookie2, csrf2, sess2 = _get_session_and_csrf(port2)
        assert any(
            c["case_id"] == cid and c.get("deletable") is True and c.get("has_soft_jaw_fixture") is True
            for c in sess2["dynamic_cases"]
        )
        assert not any(c["case_id"].endswith("__softjaws") for c in sess2["dynamic_cases"])

        # Re-plan across server restart to prove .quarantine_index.json restored source CAD mapping
        st_re, res_re = _post_json(
            port2,
            "/api/machine-part",
            {
                "source_mode": "replan_case",
                "case_id": cid,
                "source_cad_id": src_cad_id,
                "unit_system": "inches",
                "output_units": "inch",
                "crib_mode": "all_unit",
                "opt_iters": 3,
                "prompt_drill_tolerance": False,
            },
            cookie2,
            csrf2,
        )
        assert st_re == 200, res_re
        assert len(list(srv2.haas_root.glob(f"O*_{cid}*.nc"))) >= 2

        st_del, res_del = _post_json(port2, "/api/delete-part", {"case_id": cid}, cookie2, csrf2)
        assert st_del == 200, res_del
        assert res_del["ok"] is True
        assert res_del["deleted_case_id"] == cid
        assert res_del["dynamic_cases"] == []

        assert not (srv2.sim_data_root / "cases" / f"{cid}.json").exists()
        assert not (srv2.sim_data_root / "cases" / f"{cid}__softjaws.json").exists()
        assert list((srv2.sim_data_root / "meshes").glob(f"{cid}_*.stl")) == []
        assert list(srv2.haas_root.glob(f"O*_{cid}*.nc")) == []
        assert list(srv2.quarantine_root.iterdir()) == []
        manifest_after = json.loads((srv2.sim_data_root / "manifest.json").read_text(encoding="utf-8"))
        assert not any(c["case_id"] == cid for c in manifest_after["cases"])

        conn_chk = http.client.HTTPConnection("127.0.0.1", port2, timeout=10)
        try:
            conn_chk.request("GET", f"/data/cases/{cid}.json")
            r_gone = conn_chk.getresponse()
            r_gone.read()
            assert r_gone.status == 404
        finally:
            conn_chk.close()

        # 5. External example CAD safety: deleting custom case from source_mode='example' must NOT unlink Titan-M1.step
        ex_step = EXAMPLE_PARTS_DIR / "Titan-M1.step"
        assert ex_step.is_file()
        st_ex, res_ex = _post_json(
            port2,
            "/api/machine-part",
            {
                "source_mode": "example",
                "example_id": "titan-m1",
                "part_title": "Temp Example Plan",
                "unit_system": "inches",
                "output_units": "inch",
                "crib_mode": "all_unit",
                "opt_iters": 3,
                "prompt_drill_tolerance": False,
            },
            cookie2,
            csrf2,
        )
        assert st_ex == 200, res_ex
        ex_cid = res_ex["case_entry"]["case_id"]
        st_del_ex, res_del_ex = _post_json(port2, "/api/delete-part", {"case_id": ex_cid}, cookie2, csrf2)
        assert st_del_ex == 200, res_del_ex
        assert ex_step.is_file()
        assert not (srv2.sim_data_root / "cases" / f"{ex_cid}.json").exists()
        assert list((srv2.sim_data_root / "meshes").glob(f"{ex_cid}_*.stl")) == []
        assert list(srv2.haas_root.glob(f"O*_{ex_cid}*.nc")) == []
    finally:
        srv2.shutdown()
        srv2.server_close()

    # 6. Viewer DOM elements & JS helper unit check
    html_txt = (PROJECT_ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    for req_id in ('id="btn-delete-current"', 'id="uploaded-parts-box"', 'id="delete-part-modal"'):
        assert req_id in html_txt

    node_bin = shutil.which("node")
    if node_bin:
        app_js = str((PROJECT_ROOT / "viewer" / "app.js").resolve())
        proc = subprocess.run(
            [
                node_bin,
                "-e",
                (
                    f"const assert = require('assert');\n"
                    f"const app = require({json.dumps(app_js)});\n"
                    f"assert.strictEqual(app.isDeletableCustomCase({{ case_id: 'custom-part-1234' }}), true);\n"
                    f"assert.strictEqual(app.isDeletableCustomCase({{ case_id: 'titan-m1' }}), false);\n"
                    f"assert.strictEqual(app.isDeletableCustomCase({{ case_id: 'custom-part-1234', deletable: false }}), false);\n"
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0


def test_soft_jaw_companion_fixture_toolpath_and_cleanup(tmp_path: Path) -> None:
    import numpy as np

    step_path = EXAMPLE_PARTS_DIR / "Titan-M1.step"

    res_single = execute_tamp_pipeline(
        step_path,
        part_id="titan-single",
        unit_system="inches",
        setup_mode="single_op1",
        opt_iters_per_op=3,
    )
    assert res_single.soft_jaw_result is None
    assert res_single.cad_metadata.get("soft_jaw_summary") is None

    res_dual = execute_tamp_pipeline(
        step_path,
        part_id="titan-dual",
        title="TITAN-1M Dual",
        program_number=2001,
        unit_system="inches",
        setup_mode="dual_op1_op2",
        output_units="inch",
        opt_iters_per_op=4,
    )
    sj = res_dual.soft_jaw_result
    assert sj is not None
    assert sj.part_id == "titan-dual__softjaws"
    assert sj.stock_material_id == "al_6061_t6"
    assert sj.features.is_soft_jaw_fixture is True
    assert sj.safety_pass is True
    assert sj.rapid_collision is False
    assert sj.holder_collision is False
    assert sj.vise_collision is False
    assert sj.gouge_volume_mm3 <= 8.0

    assert all(op.work_offset == "G56" and op.setup_index == 1 for op in sj.operations)
    assert sj.operations[0].op_kind == "wips_probe"
    assert sj.operations[0].tool_number == 10
    assert {"levelset_rough", "contour_finish"}.issubset({op.op_kind for op in sj.operations})

    assert "G56" in sj.haas_ngc_program
    assert "P9812" in sj.haas_ngc_program
    assert "S3." in sj.haas_ngc_program

    for unit_key in ("mm", "inch"):
        unit_dialects = sj.gcode_by_units[unit_key]
        for dialect in SUPPORTED_MULTI_DIALECTS:
            assert dialect in unit_dialects
            txt = unit_dialects[dialect]["text"]
            assert any(tok in txt for tok in ("G56", "G506", "Q339=+3", "$P_UIFR[3]"))
    assert "G21" in sj.gcode_by_units["mm"]["haas_ngc"]["text"]
    assert "G20" in sj.gcode_by_units["inch"]["haas_ngc"]["text"]

    assert sj.setup_sheet["setups"][0]["work_offset"] == "G56"
    assert {"GAP_NEG", "GAP_POS"}.issubset(
        {tp["id"] for tp in sj.setup_sheet["setups"][0]["touch_points_mm"]}
    )

    bundle_dir = tmp_path / "sj_bundle"
    case_doc, manifest_doc = export_tamp_result_to_viewer_bundle(
        res_dual,
        bundle_dir,
        program_number=2001,
        split_name="tamp",
    )
    assert case_doc["has_soft_jaw_fixture"] is True
    assert manifest_doc["has_soft_jaw_fixture"] is True
    assert case_doc["soft_jaw_case_id"] == "titan-dual__softjaws"

    sj_json = json.loads(
        (bundle_dir / "simulator_viewer" / "cases" / "titan-dual__softjaws.json").read_text(encoding="utf-8")
    )
    assert sj_json["is_soft_jaw_fixture"] is True
    assert sj_json["deletable"] is False
    assert sj_json["can_replan"] is False
    assert len(sj_json["stock_boxes_mm"]) == 2
    assert sj_json["spacer_box_mm"] is not None

    haas_dir = bundle_dir / "haas_ngc_packets"
    for fname in (
        "O02101_titan-dual_softjaws.nc",
        "O02101_titan-dual_softjaws_mm.nc",
        "O02101_titan-dual_softjaws_in.nc",
    ):
        assert (haas_dir / fname).is_file(), f"Missing soft-jaw packet {fname}"

    meshes_dir = bundle_dir / "simulator_viewer" / "meshes"
    for stl_path in (
        meshes_dir / "titan-dual__softjaws_target.stl",
        meshes_dir / "titan-dual__softjaws_chipload_ste_stock.stl",
    ):
        stl_bytes = stl_path.read_bytes()
        assert len(stl_bytes) >= 84
        count = int.from_bytes(stl_bytes[80:84], byteorder="little", signed=False)
        assert count > 0
        assert len(stl_bytes) == 84 + 50 * count
        stl_dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
        recs = np.frombuffer(stl_bytes, dtype=stl_dtype, count=count, offset=84)
        verts = np.round(recs["vertices"], 4)
        directed_edges = set()
        for tri in verts:
            for i in range(3):
                u = tuple(tri[i].tolist())
                v = tuple(tri[(i + 1) % 3].tolist())
                directed_edges.add((u, v))
        for u, v in directed_edges:
            assert (v, u) in directed_edges

    res_m9 = execute_tamp_pipeline(
        EXAMPLE_PARTS_DIR / "Titan-M9.step",
        part_id="titan-m9-sj",
        title="TITAN-9M Contoured Jaws",
        unit_system="inches",
        setup_mode="dual_op1_op2",
        opt_iters_per_op=2,
    )
    sj_m9 = res_m9.soft_jaw_result
    assert sj_m9 is not None
    assert sj_m9.safety_pass is True
    assert sj_m9.gouge_volume_mm3 <= 8.0
    assert sj_m9.cad_metadata["inward_relief_mm"] >= 0.5

    ys_m9 = sj_m9.features.ys_mm
    p_mask_pos = (
        (sj_m9.features.z_target_grid_mm < -0.5)
        & sj_m9.features.stock_mask_2d
        & (ys_m9[None, :] > 0.0)
    )
    occ_cols = np.where(np.any(p_mask_pos, axis=1))[0]
    assert len(occ_cols) >= 10
    col_max_y = [float(ys_m9[np.where(p_mask_pos[ix])[0][-1]]) for ix in occ_cols]
    assert max(col_max_y) - min(col_max_y) >= 3.0


def test_http_machine_configuration_presets_validation_and_rpm_cap(tmp_path: Path) -> None:
    """Verify /api/session machine presets, /api/machine-part 5000/4500 RPM clamping, and 400 validation."""
    import re
    import shutil
    import subprocess

    def _post(port_num: int, path: str, body: dict, cookie: str, csrf: str) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", port_num, timeout=60)
        try:
            conn.request(
                "POST",
                path,
                body=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Cookie": cookie, "X-CSRF-Token": csrf},
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw.strip() else {})
        finally:
            conn.close()

    m1_stl_bytes = triangles_to_binary_stl_bytes(
        load_step_brep(EXAMPLE_PARTS_DIR / "Titan-M1.step").oriented_triangles_mm
    )
    srv, port, _thread = _start_test_server(tmp_path)
    try:
        cookie_hdr, csrf_tok, sess = _get_session_and_csrf(port)
        assert sess.get("default_machine_profile_id") == "haas_mini_mill_5000"
        presets = sess.get("machine_presets")
        assert isinstance(presets, list)
        assert any(
            p["id"] == "haas_mini_mill_5000" and p["max_rpm"] == 5000.0 and p.get("probe_tool_number") == 10
            for p in presets
        )

        # Reject malformed machine_profile_id and machine_config with HTTP 400
        base_req = {
            "source_mode": "upload",
            "filename": "Titan-M1.stl",
            "cad_base64": base64.b64encode(m1_stl_bytes).decode("ascii"),
            "part_title": "Machine Cfg Validation",
            "unit_system": "inches",
            "output_units": "inch",
            "crib_mode": "all_unit",
            "opt_iters": 3,
            "prompt_drill_tolerance": False,
        }
        for bad_patch in (
            {"machine_profile_id": "unknown_machine"},
            {"machine_config": "not_an_object"},
            {"machine_config": {"max_rpm": 999999}},
            {"machine_config": {"max_rpm": True}},
            {"machine_config": {"min_rpm": 5000, "max_rpm": 5000}},
            {"machine_config": {"probe_tool_number": 0}},
            {"machine_config": {"probe_tool_number": 100}},
            {"machine_config": {"probe_tool_number": True}},
        ):
            st_bad, _ = _post(port, "/api/machine-part", dict(base_req, **bad_patch), cookie_hdr, csrf_tok)
            assert st_bad == 400

        # Run with custom 4500 RPM + T15 probe machine configuration
        st_ok, res_ok = _post(
            port,
            "/api/machine-part",
            dict(
                base_req,
                machine_profile_id="haas_mini_mill_5000",
                machine_config={"max_rpm": 4500, "tool_changer_capacity": 10, "probe_tool_number": 15},
            ),
            cookie_hdr,
            csrf_tok,
        )
        assert st_ok == 200, res_ok
        cid = res_ok["case_entry"]["case_id"]
        case_doc = json.loads((srv.sim_data_root / "cases" / f"{cid}.json").read_text(encoding="utf-8"))
        assert case_doc["machine_config"]["max_rpm"] == 4500.0
        assert case_doc["machine_config"]["probe_tool_number"] == 15
        assert case_doc["setup_sheet"]["machine"]["max_rpm"] == 4500.0
        assert case_doc["setup_sheet"]["machine"]["probe_tool_number"] == 15
        assert "15" in case_doc["tools_table"]
        assert "99" not in case_doc["tools_table"]

        nc_files = list(srv.haas_root.glob(f"O*_{cid}*.nc"))
        assert len(nc_files) >= 1
        for nc_path in nc_files:
            nc_txt = nc_path.read_text(encoding="utf-8")
            rpms = [int(m.group(1)) for m in re.finditer(r"(?m)^S(\d+)\b", nc_txt)]
            assert rpms, f"Expected S commands in {nc_path.name}"
            assert max(rpms) <= 4500, f"Found RPM > 4500 in {nc_path.name}: {rpms}"
            if "_softjaws" not in nc_path.name:
                assert "T15 M6" in nc_txt, f"Expected T15 M6 probe call in {nc_path.name}"
                assert "G43 H15" in nc_txt, f"Expected G43 H15 probe offset in {nc_path.name}"
                assert "T99 M6" not in nc_txt, f"Unexpected T99 M6 in {nc_path.name}"
    finally:
        srv.shutdown()
        srv.server_close()

    # Validate travel envelope and ATC pocket count warnings
    step_res = execute_tamp_pipeline(
        EXAMPLE_PARTS_DIR / "Titan-M1.step",
        part_id="titan-warn-check",
        unit_system="inches",
        opt_iters_per_op=2,
        machine_profile=resolve_machine_profile("haas_mini_mill_5000"),
    )
    tight_machine = resolve_machine_profile(
        "custom",
        {"max_rpm": 5000, "travel_xyz_mm": [80.0, 60.0, 50.0], "tool_changer_capacity": 2},
    )
    warn_list: list[str] = []
    _validate_operations_against_machine(step_res.operations, (105.0, 52.0, 22.0), tight_machine, warn_list)
    assert any("X-axis travel" in w for w in warn_list)
    assert any("ATC capacity" in w for w in warn_list)

    # Check UI elements & client-side G-code RPM clamping
    html_txt = (PROJECT_ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    for req_id in (
        'id="machine-preset-select"',
        'id="bar-max-rpm"',
        'id="bar-probe-tool"',
        'id="mach-machine-preset"',
        'id="mach-max-rpm"',
        'id="mach-probe-tool"',
    ):
        assert req_id in html_txt
    node_bin = shutil.which("node")
    if node_bin:
        app_js = str((PROJECT_ROOT / "viewer" / "app.js").resolve())
        proc = subprocess.run(
            [
                node_bin,
                "-e",
                (
                    f"const assert = require('assert');\n"
                    f"const app = require({json.dumps(app_js)});\n"
                    f"const v = {{ label: 'Test', plan: {{ segments: [{{ kind: 'cut', start: [0,0,0], end: [5,0,0], feed_mm_s: 10, tool_number: 1, spindle_rpm: 8000 }}] }} }};\n"
                    f"const g = app.synthesizeClientGcode({{ case_id: 't1', tools_table: {{ '1': {{ nominal_label: 'EM', diameter_mm: 6.35 }} }} }}, v, 'haas_ngc', 'inch', {{ maxSpindleRpm: 5000, defaultSpindleRpm: 5000, probeToolNumber: 10 }});\n"
                    f"assert(g.text.includes('S5000 M03'), g.text);\n"
                    f"assert(!g.text.includes('S8000'), g.text);\n"
                    f"assert(g.text.includes('T10 M06'), g.text);\n"
                    f"assert(!g.text.includes('T99 M06'), g.text);\n"
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0


def test_preview_part_endpoint_auto_stock_min_dims_and_used_tools(tmp_path: Path) -> None:
    """Verify preview_cad_part_setup and POST /api/preview-part return auto/min stock & used tools."""
    from cam.tamp_planner import preview_cad_part_setup

    prev = preview_cad_part_setup(
        EXAMPLE_PARTS_DIR / "Titan-M1.step",
        filename_hint="Titan-M1.step",
        unit_system="inches",
        setup_mode="auto",
        stock_top_margin_mm=1.5,
        machine_profile=resolve_machine_profile("haas_mini_mill_5000"),
    )
    assert prev["ok"] is True
    assert len(prev["part_dims_mm"]) == 3
    assert len(prev["auto_stock_dims_mm"]) == 3
    assert len(prev["min_stock_dims_mm"]) == 3
    for a, m, p in zip(prev["auto_stock_dims_mm"], prev["min_stock_dims_mm"], prev["part_dims_mm"]):
        assert a + 1e-6 >= m
        assert m + 1e-6 >= p
    assert len(prev["used_tool_ids"]) >= 1
    assert len(prev["used_tools"]) == len(prev["used_tool_ids"])

    srv, port, _thread = _start_test_server(tmp_path)
    try:
        cookie_hdr, csrf_tok, _ = _get_session_and_csrf(port)

        def _post_preview(body: dict, csrf: str) -> tuple[int, dict]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            try:
                conn.request(
                    "POST",
                    "/api/preview-part",
                    body=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Cookie": cookie_hdr, "X-CSRF-Token": csrf},
                )
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8")
                return resp.status, (json.loads(raw) if raw.strip() else {})
            finally:
                conn.close()

        st_forbidden, _ = _post_preview({"source_mode": "example", "example_id": "titan-m1"}, "")
        assert st_forbidden == 403

        st_ok, res_ok = _post_preview(
            {
                "source_mode": "example",
                "example_id": "titan-m1",
                "unit_system": "inches",
                "setup_mode": "auto",
                "stock_top_margin_mm": 1.5,
                "machine_profile_id": "haas_mini_mill_5000",
            },
            csrf_tok,
        )
        assert st_ok == 200, res_ok
        assert res_ok["ok"] is True
        assert res_ok["used_tool_ids"] == prev["used_tool_ids"]
        assert res_ok["auto_stock_dims_mm"] == prev["auto_stock_dims_mm"]
        assert res_ok["min_stock_dims_mm"] == prev["min_stock_dims_mm"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_default_2_flutes_and_configurable_flute_overrides(tmp_path: Path) -> None:
    """Verify 2-flute default catalog and per-tool / global / subset flute configurability end-to-end."""
    from cam.tool_library import DEFAULT_TOOL_LIBRARY

    t_half = DEFAULT_TOOL_LIBRARY.tool_by_id["mill_in_flat_1_2"]
    t_eighth = DEFAULT_TOOL_LIBRARY.tool_by_id["mill_in_flat_1_8"]
    t_mm6 = DEFAULT_TOOL_LIBRARY.tool_by_id["mill_mm_flat_6p0"]
    assert t_half.flutes == 2
    assert t_eighth.flutes == 2
    assert t_mm6.flutes == 2

    sub_lib = DEFAULT_TOOL_LIBRARY.subset(
        unit_system="inches",
        allowed_tool_ids=["mill_in_flat_1_2", "mill_in_flat_1_8"],
        default_flutes=4,
        tool_flute_overrides={"mill_in_flat_1_8": 2},
    )
    assert sub_lib.tool_by_id["mill_in_flat_1_2"].flutes == 4
    assert sub_lib.tool_by_id["mill_in_flat_1_8"].flutes == 2
    probes = [t for t in sub_lib.tools if t.entity_type == "probe"]
    assert probes and all(p.flutes == 1 for p in probes)

    res = execute_tamp_pipeline(
        EXAMPLE_PARTS_DIR / "Titan-M1.step",
        part_id="test-m1-flutes",
        title="TITAN-M1 Custom Flutes",
        program_number=2901,
        unit_system="inches",
        allowed_tool_ids=["mill_in_flat_1_2", "mill_in_flat_1_8"],
        default_flutes=4,
        tool_flute_overrides={"mill_in_flat_1_8": 2},
        tool_geometry_overrides={"mill_in_flat_1_2": {"flute_length_mm": 19.05, "stickout_mm": 25.4}},
        opt_iters_per_op=4,
        machine_profile=resolve_machine_profile("haas_mini_mill_5000"),
    )
    plan_opts = res.cad_metadata["plan_options"]
    assert plan_opts["default_flutes"] == 4
    assert plan_opts["tool_flute_overrides"] == {"mill_in_flat_1_8": 2}
    assert plan_opts["tool_geometry_overrides"] == {"mill_in_flat_1_2": {"flute_length_mm": 19.05, "stickout_mm": 25.4}}
    tools_by_id = {rec["tool_id"]: rec for rec in res.tools_table.values()}
    assert tools_by_id["mill_in_flat_1_2"]["flutes"] == 4
    assert tools_by_id["mill_in_flat_1_2"]["flute_length_mm"] == 19.05
    assert tools_by_id["mill_in_flat_1_2"]["stickout_mm"] == 25.4
    sched_by_id = {row["tool_id"]: row for row in res.setup_sheet["tools_schedule"]}
    assert sched_by_id["mill_in_flat_1_2"]["flutes"] == 4
    assert sched_by_id["mill_in_flat_1_2"]["stickout_mm"] == 25.4
    haas_prog = res.gcode_by_dialect["haas_ngc"]["text"]
    assert "G43 H" in haas_prog
    assert "G65 P9995 A0." not in haas_prog

    srv, port, _thread = _start_test_server(tmp_path)
    try:
        cookie_hdr, csrf_tok, _ = _get_session_and_csrf(port)

        def _post_preview(body: dict) -> tuple[int, dict]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            try:
                conn.request(
                    "POST",
                    "/api/preview-part",
                    body=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Cookie": cookie_hdr, "X-CSRF-Token": csrf_tok},
                )
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8")
                return resp.status, (json.loads(raw) if raw.strip() else {})
            finally:
                conn.close()

        st_bad, _ = _post_preview(
            {
                "source_mode": "example",
                "example_id": "titan-m1",
                "unit_system": "inches",
                "default_flutes": 99,
            }
        )
        assert st_bad == 400

        st_prev, res_prev = _post_preview(
            {
                "source_mode": "example",
                "example_id": "titan-m1",
                "unit_system": "inches",
                "default_flutes": 3,
                "tool_flute_overrides": {"mill_in_flat_1_8": 2},
            }
        )
        assert st_prev == 200, res_prev
        assert any(t["flutes"] == 3 for t in res_prev["used_tools"])
    finally:
        srv.shutdown()
        srv.server_close()




