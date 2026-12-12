# SPDX-License-Identifier: MIT
"""Unit and security verification tests for RustCNC/CAMotics/WebGL simulator exports & server."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import re
import shutil
import struct
import subprocess
import sys
import threading
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks import contracts as C
from benchmarks.milling_suite import build_milling_suite
from scripts.export_simulator_bundles import export_all_simulator_bundles
from scripts.serve_simulator import SimulatorHTTPServer, validate_loopback_host
from verification.simulator_export import (
    RUSTCNC_CACHE_FORMAT,
    RUSTCNC_CAM_FORMAT,
    RUSTCNC_CONTAINER_FORMAT,
    RUSTCNC_DESIGN_FORMAT,
    RUSTCNC_TOOL_LIB_FORMAT,
    RUSTCNC_TOOLPATH_FORMAT,
    RUSTCNC_VIEW_FORMAT,
    build_target_part_stl_bytes,
    carve_resulting_stock_stl_bytes,
    compute_rustcnc_op_stamp_hex,
    export_camotics_project,
    export_rustcnc_project,
    narrow_uuid_u64,
    reconstruct_motion_plan,
    safe_resolve_under,
    serialize_plan_for_viewer,
)


@pytest.fixture(scope="module")
def sample_test_bundle():
    bundles = build_milling_suite(
        voxel_mm=0.5,
        timing_rule=C.TimingRule.BLENDED_ACCEL_BOUNDED,
    )
    return next(b for b in bundles if b.case.case_id == "pocket-test-00")


def test_safe_resolve_under_blocks_traversal_and_sibling_prefix(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    sibling = tmp_path / "sandbox-evil"
    sandbox.mkdir()
    sibling.mkdir()
    (sibling / "secret.txt").write_text("nope", encoding="utf-8")

    ok = safe_resolve_under(sandbox, "nested/part.stl")
    assert str(ok).startswith(str(sandbox.resolve()) + "/")

    for bad in (
        "",
        "../sandbox-evil/secret.txt",
        "nested/../../sandbox-evil/secret.txt",
        "/etc/passwd",
        "nested\\evil.stl",
        "bad\x00name.stl",
        ".",
        "..",
    ):
        with pytest.raises(ValueError):
            safe_resolve_under(sandbox, bad)


def test_export_rustcnc_container_matches_rustcnc_cam_contract(
    tmp_path: Path, sample_test_bundle
) -> None:
    out_rustcnc = tmp_path / "pocket-test-00.rustcnc"
    ste_plan = reconstruct_motion_plan(sample_test_bundle, "STE-Continuation-Adam", None)
    nom_plan = reconstruct_motion_plan(sample_test_bundle, "Nominal-CAM", None)
    shac_plan = reconstruct_motion_plan(sample_test_bundle, "DiffPolicy-SHAC", None)

    meta = export_rustcnc_project(
        out_rustcnc,
        sample_test_bundle,
        [
            ("ste_adam", "DiffCAM STE-Adam", ste_plan),
            ("nominal_cam", "Nominal-CAM (@2)", nom_plan),
            ("shac_policy", "DiffPolicy-SHAC", shac_plan),
        ],
    )
    raw_zip = out_rustcnc.read_bytes()
    assert hashlib.sha256(raw_zip).hexdigest() == meta["sha256"]
    # RustCNC zip.rs rejects ZIP64 locator / EOCD records
    assert b"PK\x06\x06" not in raw_zip
    assert b"PK\x06\x07" not in raw_zip

    with zipfile.ZipFile(out_rustcnc, "r") as zf:
        names = zf.namelist()
        assert len(names) == len(set(names))
        for name in names:
            if name not in ("document.json", "container.json"):
                assert (
                    name == "cam.json"
                    or name.startswith("cam/")
                    or name.startswith("cache/")
                ), f"Disallowed RustCNC extension entry: {name}"

        container = json.loads(zf.read("container.json"))
        assert container == {"format": RUSTCNC_CONTAINER_FORMAT}

        doc_bytes = zf.read("document.json")
        doc = json.loads(doc_bytes)
        assert doc["format"] == RUSTCNC_DESIGN_FORMAT
        assert doc["units"] == "mm"
        # pocket-test-00 has BilletEnvelope + MachinedCavity + RetainedFeature1 + 4x(CornerBlock+CornerFillet)
        feature_types = [f["type"] for f in doc["features"]]
        assert "box" in feature_types
        assert "cylinder" in feature_types

        tools = json.loads(zf.read("cam/tools.json"))
        assert tools["format"] == RUSTCNC_TOOL_LIB_FORMAT
        assert len(tools["tools"]) == 1
        tool_uuid = uuid.UUID(tools["tools"][0]["id"])

        cam_bytes = zf.read("cam.json")
        cam_doc = json.loads(cam_bytes)
        assert cam_doc["format"] == RUSTCNC_CAM_FORMAT
        assert len(cam_doc["setups"]) == 3

        view_doc = json.loads(zf.read("cam/view.json"))
        assert view_doc["format"] == RUSTCNC_VIEW_FORMAT
        assert view_doc["active_setup"] == cam_doc["setups"][0]["id"]

        manifest = json.loads(zf.read("cache/cam/manifest.json"))
        assert manifest["format"] == RUSTCNC_CACHE_FORMAT
        assert len(manifest["entries"]) == 3

        expected_design_sha = hashlib.sha256(doc_bytes).hexdigest()
        expected_cam_sha = hashlib.sha256(cam_bytes).hexdigest()

        for setup, entry in zip(cam_doc["setups"], manifest["entries"]):
            stock_body = setup["stock"]["body"]
            assert stock_body["mode"] == "fixed_box"
            assert stock_body["x_mode"] == "model"
            assert stock_body["y_mode"] == "model"
            assert stock_body["z_mode"] == "model"
            assert stock_body["ground_at_model_origin"] is True
            assert "override_expr" in stock_body["x_offset"]
            assert "override_expr" in stock_body["z_offset"]

            op = setup["operations"][0]
            assert entry["id"] == op["id"]
            assert entry["inputs"]["design"] == expected_design_sha
            assert entry["inputs"]["cam"] == expected_cam_sha
            assert entry["inputs"]["op"] == compute_rustcnc_op_stamp_hex(setup, op)

            tp_part = entry["outputs"][0]
            tp_doc = json.loads(zf.read(tp_part))
            assert tp_doc["format"] == RUSTCNC_TOOLPATH_FORMAT
            assert tp_doc["op"] == op["id"]
            assert tp_doc["tool_id"] == narrow_uuid_u64(tool_uuid)
            move_recs = [r["Move"] for r in tp_doc["records"] if "Move" in r]
            assert len(move_recs) > 20


def test_export_camotics_and_watertight_binary_stl(tmp_path: Path, sample_test_bundle) -> None:
    cam_meta = export_camotics_project(
        tmp_path,
        sample_test_bundle,
        "ste_adam",
        sample_test_bundle.nominal_motion,
        resolution_mm=0.25,
    )
    proj = json.loads((tmp_path / cam_meta["project_file"]).read_text(encoding="utf-8"))
    nc_text = (tmp_path / cam_meta["nc_file"]).read_text(encoding="utf-8")
    assert proj["units"] == "metric"
    assert proj["files"] == [cam_meta["nc_file"]]
    assert "G10 L2 P1" in nc_text

    target_stl = build_target_part_stl_bytes(sample_test_bundle)
    stock_stl, source = carve_resulting_stock_stl_bytes(
        sample_test_bundle,
        sample_test_bundle.nominal_motion,
        use_camotics_docker=False,
    )
    assert source == "reference_voxel_0.25mm"

    for stl_bytes in (target_stl, stock_stl):
        count = struct.unpack_from("<I", stl_bytes, 80)[0]
        assert count > 0
        assert len(stl_bytes) == 84 + 50 * count
        # Verify edge manifold watertightness: every directed edge (u -> v) has matching (v -> u)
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


def test_serialize_plan_for_viewer_includes_cwe_and_chipload_telemetry(sample_test_bundle) -> None:
    plan_json = serialize_plan_for_viewer(sample_test_bundle, sample_test_bundle.nominal_motion)
    eng = plan_json["engagement_summary"]
    assert eng["engaged_time_s"] > 0.0
    assert eng["air_cut_time_s"] > 0.0
    assert eng["rapid_time_s"] > 0.0
    assert eng["removed_volume_mm3"] > 1000.0
    assert eng["engaged_pct"] + eng["air_cut_pct"] + eng["rapid_pct"] == pytest.approx(100.0, abs=0.05)
    assert len(plan_json["segments"]) == len(sample_test_bundle.nominal_motion.segments)
    cut_segs = [s for s in plan_json["segments"] if s["kind"] == "cut" and s["engaged"]]
    assert len(cut_segs) > 10
    assert all(s["hex_mm"] > 0.0 and s["ae_pct"] > 0.0 for s in cut_segs)


def test_viewer_frontend_has_zero_unsafe_dom_or_storage_sinks() -> None:
    viewer_dir = PROJECT_ROOT / "viewer"
    html_src = (viewer_dir / "index.html").read_text(encoding="utf-8")
    js_src = (viewer_dir / "app.js").read_text(encoding="utf-8")

    # Strip JS comments before checking executable code for forbidden sinks
    js_code_only = re.sub(r"//.*", "", js_src)
    forbidden_patterns = (
        r"\binnerHTML\b",
        r"\bouterHTML\b",
        r"\binsertAdjacentHTML\b",
        r"\bdocument\.write\b",
        r"\beval\s*\(",
        r"\blocalStorage\b",
        r"\bsessionStorage\b",
        r"\balert\s*\(",
        r"\bconfirm\s*\(",
        r"\bprompt\s*\(",
        r"\.style\.",
    )
    for pat in forbidden_patterns:
        assert re.search(pat, js_code_only) is None, f"Forbidden sink matched in app.js: {pat}"
    assert "onclick=" not in html_src.lower()
    assert "style=" not in html_src.lower()
    for required_id in (
        'id="speed-policy-select"',
        'value="matched" selected="selected"',
        'id="aggressiveness-slider"',
        'id="stock-mat-select"',
        'id="tool-mat-select"',
        'id="path-width-slider"',
        'id="layout-sbs"',
        'id="chk-vise"',
        'id="op-bar"',
        'id="op-pills-strip"',
        'id="op-timeline-mount"',
        'value="operation"',
        'id="unit-mm-btn"',
        'id="unit-in-btn"',
        'id="mach-output-units"',
    ):
        assert required_id in html_src


def test_kurt_dx6_vise_mesh_and_multi_operation_js_helpers() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node runtime not installed")

    app_js = str((PROJECT_ROOT / "viewer" / "app.js").resolve())
    js_test = """
const assert = require("assert");
const app = require(process.argv[1]);

const dualCase = {
  case_id: "unit-dual-op",
  stock_min_mm: [-50.0, -25.0, -23.0],
  stock_max_mm: [50.0, 25.0, 0.0],
  pocket_min_mm: [-48.0, -23.0, -19.0],
  pocket_max_mm: [48.0, 23.0, -1.5],
  cad_metadata: { has_op2_flip: true, part_dims_mm: [99.0, 49.0, 19.0] },
  operations_table: [
    { op_index: 1, op_id: "s1_op1_probe_g54", op_kind: "wips_probe", setup_index: 1, work_offset: "G54", tool_number: 99, tool_label: "OMP40-2 Spindle Probe" },
    { op_index: 2, op_id: "s1_op2_face", op_kind: "facing", setup_index: 1, work_offset: "G54", tool_number: 1, tool_label: "Face Mill" },
    { op_index: 3, op_id: "s1_op3_rough", op_kind: "pocket_adaptive", setup_index: 1, work_offset: "G54", tool_number: 2, tool_label: "Rough Endmill" },
    { op_index: 4, op_id: "s2_op4_probe_g55", op_kind: "wips_probe", setup_index: 2, work_offset: "G55", tool_number: 99, tool_label: "OMP40-2 Spindle Probe" },
    { op_index: 5, op_id: "s2_op5_hat", op_kind: "op2_hat_facing", setup_index: 2, work_offset: "G55", tool_number: 1, tool_label: "Face Mill" },
  ],
};

// 1. Kurt DX6 workholding resolution + Setup 1 (G54 Hard Jaws + Parallels) & Setup 2 (G55 Soft Jaws) 3D meshes
const wh = app.resolveCaseWorkholding(dualCase);
assert.strictEqual(wh.vise_model, "kurt_dx6_6in");
assert.strictEqual(wh.jaw_width_mm, 152.4);
assert.strictEqual(wh.clamping_axis, "Y");
assert(dualCase.pocket_min_mm[2] - wh.setups["1"].jaw_top_z_mm >= 1.27, "G54 jaw must clear lowest cut by >= 0.050 in");

const mesh1 = app.buildKurtDx6ViseMesh(dualCase, 1);
const mesh2 = app.buildKurtDx6ViseMesh(dualCase, 2);
assert(mesh1.vertexCount >= 300, "Setup 1 DX6 vise should have rich 3D geometry");
assert(mesh2.vertexCount >= 300, "Setup 2 DX6 soft-jaw vise should have rich 3D geometry");
assert.strictEqual(mesh1.positions.length, mesh1.vertexCount * 3);
assert.strictEqual(mesh1.normals.length, mesh1.vertexCount * 3);
assert.strictEqual(mesh1.colors.length, mesh1.vertexCount * 3);
for (let i = 0; i < mesh1.positions.length; i++) {
  assert(Number.isFinite(mesh1.positions[i]), "non-finite position in mesh1");
  assert(Number.isFinite(mesh1.normals[i]), "non-finite normal in mesh1");
}
for (let i = 0; i < mesh2.positions.length; i++) {
  assert(Number.isFinite(mesh2.positions[i]), "non-finite position in mesh2");
}

// 1b. Table-mounted Renishaw OTS 3D mesh + 5-point OMP40-2 ruby touch beacons (Setup 1 & Setup 2)
const otsPos1 = app.computeOtsTablePositionMm(dualCase, wh, 1);
assert(otsPos1.clearance_from_vise_x_mm >= 50.0, "OTS must sit safely clear on +X table");
const otsMesh1 = app.buildRenishawOtsMesh(dualCase, 1);
const otsMesh2 = app.buildRenishawOtsMesh(dualCase, 2);
assert(otsMesh1.vertexCount >= 200 && otsMesh2.vertexCount >= 200, "3D OTS mesh must render body + carbide disc");
for (let i = 0; i < otsMesh1.positions.length; i++) {
  assert(Number.isFinite(otsMesh1.positions[i]), "non-finite position in OTS mesh");
}
const probePts1 = app.buildProbeTouchMarkersMesh(dualCase, 1);
const probePts2 = app.buildProbeTouchMarkersMesh(dualCase, 2);
assert.strictEqual(probePts1.touchPoints.length, 5, "G54 must build 5 ruby touch beacons");
assert.strictEqual(probePts2.touchPoints.length, 5, "G55 post-flip must build 5 ruby touch beacons");
assert(probePts1.vertexCount >= 300 && probePts2.vertexCount >= 300);

// 2. Multi-operation extraction & selective multi-op ribbon filtering (workpiece probing only, tools pre-measured)
const variant = {
  id: "chipload_ste",
  metrics: { cycle_time_s: 0, peak_mrr_mm3_s: 0 },
  plan: {
    mean_cut_feed_mm_s: 15.0,
    segments: [
      { id: 0, kind: "feed", start: [0, 0, 4.0], end: [0, 0, 0.02], length_mm: 3.98, feed_mm_s: 15.0, duration_s: 0.30, t0_s: 0.0, t1_s: 0.30, setup_index: 1, work_offset: "G54", tool_number: 99, entity_type: "probe", op_id: "s1_op1_probe_g54", op_kind: "wips_probe", engaged: false },
      { id: 1, kind: "cut", start: [-45, -20, -1.5], end: [45, -20, -1.5], length_mm: 90.0, feed_mm_s: 20.0, duration_s: 4.5, t0_s: 0.30, t1_s: 4.80, setup_index: 1, work_offset: "G54", tool_number: 1, op_id: "s1_op2_face", op_kind: "facing", engaged: true, engaged_fraction: 1.0, removed_mm3: 270.0, ap_mm: 1.5, ae_mm: 2.0 },
      { id: 2, kind: "rapid", start: [45, -20, 5.0], end: [-30, 0, 5.0], length_mm: 77.6, feed_mm_s: 100.0, duration_s: 0.80, t0_s: 4.80, t1_s: 5.60, setup_index: 1, work_offset: "G54", tool_number: 2, op_id: "s1_op3_rough", op_kind: "pocket_adaptive", engaged: false },
      { id: 3, kind: "cut", start: [-30, 0, -8.0], end: [30, 0, -8.0], length_mm: 60.0, feed_mm_s: 18.0, duration_s: 3.33, t0_s: 5.60, t1_s: 8.93, setup_index: 1, work_offset: "G54", tool_number: 2, op_id: "s1_op3_rough", op_kind: "pocket_adaptive", engaged: true, engaged_fraction: 1.0, removed_mm3: 360.0, ap_mm: 3.0, ae_mm: 2.0 },
      { id: 4, kind: "feed", start: [0, 0, 4.0], end: [0, 0, 0.02], length_mm: 3.98, feed_mm_s: 15.0, duration_s: 0.30, t0_s: 8.93, t1_s: 9.23, setup_index: 2, work_offset: "G55", tool_number: 99, entity_type: "probe", op_id: "s2_op4_probe_g55", op_kind: "wips_probe", engaged: false },
      { id: 5, kind: "cut", start: [-45, 0, -2.0], end: [45, 0, -2.0], length_mm: 90.0, feed_mm_s: 20.0, duration_s: 4.5, t0_s: 9.23, t1_s: 13.73, setup_index: 2, work_offset: "G55", tool_number: 1, op_id: "s2_op5_hat", op_kind: "op2_hat_facing", engaged: true, engaged_fraction: 1.0, removed_mm3: 360.0, ap_mm: 2.0, ae_mm: 2.0 },
    ],
  },
};
const ops = app.deriveCaseOperations(dualCase, variant);
assert.strictEqual(ops.length, 5);
assert.strictEqual(ops[0].opId, "s1_op1_probe_g54");
assert.strictEqual(ops[3].setupIndex, 2);
assert.strictEqual(ops[3].workOffset, "G55");
assert(!ops.some((o) => o.kind === "ots_tool_set"), "Pre-measured tools must not emit per-tool probing ops");

// Op2 and Op5 share T1, but color-by-operation assigns distinct RGB colors!
const opColorMap = new Map(ops.map((o) => [o.key, o.colorIdx]));
const cOp2 = app.cutSegmentColorRgb(variant.plan.segments[1], "operation", null, opColorMap);
const cOp5 = app.cutSegmentColorRgb(variant.plan.segments[5], "operation", null, opColorMap);
assert.notDeepStrictEqual(cOp2, cOp5);

// Multi-select filter: select s1_op2_face + s2_op5_hat simultaneously
const selected = new Set(["s1_op2_face", "s2_op5_hat"]);
const allCuts = app.buildThickPathTubeGeometry(variant.plan.segments, false, 0.28, () => [1, 1, 1], -23.0);
const filteredCuts = app.buildThickPathTubeGeometry(
  variant.plan.segments,
  false,
  0.28,
  () => [1, 1, 1],
  -23.0,
  (s) => selected.has(s.op_id)
);
assert.deepStrictEqual(allCuts.segIndices, [0, 1, 3, 4, 5]);
assert.deepStrictEqual(filteredCuts.segIndices, [1, 5]);

// 2b. Verify workpiece probing is included in cycle time and keeps fixed metrology feedrates across aggressiveness
const baseFs = app.computeFeedsAndSpeeds(
  {
    stock_material_id: "al_6061_t6",
    tool_material_id: "carbide_coated",
    cutter: { diameter_mm: 6.0, flutes: 3, flute_length_mm: 18.0, stickout_mm: 24.0, entity_type: "flat end mill" },
    doc_mm: 2.0,
    woc_mm: 2.0,
    aggressiveness: 1.0,
  },
  app.DEFAULT_FS_CATALOG
);
app.evaluateVariantUnderPolicy(
  variant,
  dualCase,
  { stockMaterialId: "al_6061_t6", toolMaterialId: "carbide_coated", aggressiveness: 0.7, speedPolicy: "optimal_chipload" },
  baseFs,
  app.DEFAULT_FS_CATALOG
);
const probeTLow = variant.plan.engagement_summary.probing_time_s;
const cycLow = variant.metrics.cycle_time_s;
assert(probeTLow > 0.4, "Workpiece probing time must be tracked positively");
assert.strictEqual(variant.plan.engagement_summary.air_cut_time_s, 0.0, "Workpiece probe moves must not pollute air-cut time");
assert(
  Math.abs(
    variant.plan.engagement_summary.engaged_pct +
      variant.plan.engagement_summary.air_cut_pct +
      variant.plan.engagement_summary.rapid_pct +
      variant.plan.engagement_summary.probing_pct -
      100.0
  ) <= 0.15
);
app.evaluateVariantUnderPolicy(
  variant,
  dualCase,
  { stockMaterialId: "al_6061_t6", toolMaterialId: "carbide_coated", aggressiveness: 1.5, speedPolicy: "optimal_chipload" },
  baseFs,
  app.DEFAULT_FS_CATALOG
);
assert.strictEqual(variant.plan.segments[0].feed_mm_s, 15.0, "G54 OMP40-2 touch feed must stay invariant under aggressiveness");
assert.strictEqual(variant.plan.segments[4].feed_mm_s, 15.0, "G55 OMP40-2 touch feed must stay invariant under aggressiveness");
assert(Math.abs(variant.plan.engagement_summary.probing_time_s - probeTLow) < 0.01, "Probing duration stays constant within corner blend");
assert(variant.metrics.cycle_time_s < cycLow, "Higher aggressiveness shortens cutting time while retaining full probing time");

// 3. Haas WIPS-R Setup Sheet (pre-measured tools + workpiece-only probing) & >= 0.050 in (1.27 mm) Vise Clearance
const sheet = app.resolveCaseSetupSheet(dualCase, variant);
assert.strictEqual(sheet.schema, "diffcam-setup-sheet/1");
assert.strictEqual(sheet.probe_tools_in_program, false);
assert.strictEqual(sheet.probe_package.profile_id, "haas_wips_r");
assert.strictEqual(sheet.setups.length, 2, "Dual-op case must generate G54 and G55 setup sheets");
assert.strictEqual(sheet.setups[0].work_offset, "G54");
assert.strictEqual(sheet.setups[1].work_offset, "G55");
assert(sheet.setups[0].side_touch_z_mm - sheet.setups[0].jaw_top_z_mm >= 1.27);
assert(sheet.setups[1].side_touch_z_mm - sheet.setups[1].jaw_top_z_mm >= 1.27);
assert.strictEqual(sheet.tools_schedule[0].tool_number, 99);
const sheetWithCutting = app.resolveCaseSetupSheet(
  Object.assign({}, dualCase, {
    machine_config: { spindle_taper: "CT40", probe_tool_number: 10 },
    tools_table: {
      "1": {
        tool_number: 1,
        tool_id: "test_em_1_4",
        entity_type: "flat end mill",
        diameter_mm: 6.35,
        flutes: 3,
        flute_length_mm: 19.05,
        stickout_mm: 32.0,
        shank_diameter_mm: 6.35,
        overall_length_mm: 63.5,
        nominal_label: "1/4 in 3FL Carbide End Mill",
      },
    },
  }),
  variant
);
const cuttingSched = sheetWithCutting.tools_schedule.find((t) => Number(t.tool_number) === 1);
assert(cuttingSched, "Cutting tool entry must exist in tools_schedule");
assert.strictEqual(cuttingSched.flutes, 3);
assert.strictEqual(cuttingSched.flute_length_mm, 19.05);
assert.strictEqual(cuttingSched.exposed_shank_mm, 12.95);
assert.strictEqual(cuttingSched.shank_diameter_mm, 6.35);
assert.strictEqual(cuttingSched.overall_length_mm, 63.5);
assert(String(cuttingSched.holder_label || "").includes("CAT40"), "Default CT40 holder fallback must report CAT40");
const md = app.formatSetupSheetMarkdown(sheetWithCutting);
assert(md.includes("OMP40-2") && md.includes("G54") && md.includes("G55") && md.includes("OTS"));
assert(md.includes("3FL") && md.includes("LOC ") && md.includes("Exposed Shaft ") && md.includes("OAL ") && md.includes("CAT40"));
const mdIn = app.formatSetupSheetMarkdown(sheetWithCutting, "inch");
assert(mdIn.includes("G20 INCH") && mdIn.includes(" in") && !mdIn.includes("100.0 × 50.0"));

// 4. GUI mm <-> inch formatting helpers & client-side G20 vs G21 multi-dialect G-code synthesis
assert.strictEqual(app.normalizeDisplayUnits("inches"), "inch");
assert.strictEqual(app.normalizeDisplayUnits("mm"), "mm");
assert.strictEqual(app.formatCoord(25.4, "inch"), "1.0000 in");
assert.strictEqual(app.formatCoord(25.4, "mm"), "25.400 mm");
assert.strictEqual(app.formatFeedRate(25.4 / 60.0, "inch"), "1.0 IPM");
assert.strictEqual(app.formatChipLoad(0.0254, "inch"), "0.0010 IPT");
assert.strictEqual(app.formatShortOpKind("contour_finish"), "Contour Finish");
assert.strictEqual(app.formatShortOpKind("op2_contour_finish"), "Op2 Finish");

const gIn = app.synthesizeClientGcode(dualCase, variant, "haas_ngc", "inch", {});
assert(gIn.text.includes("G20") && !gIn.text.includes("G21"), "inch client G-code must emit G20");
assert(gIn.text.includes("G187 P2 E0.002"), "inch Haas smoothing must emit E0.002");
assert(gIn.text.includes("X1.7717"), "45.0 mm coordinate must scale to X1.7717 in inch mode");

const gMm = app.synthesizeClientGcode(dualCase, variant, "haas_ngc", "mm", {});
assert(gMm.text.includes("G21") && !gMm.text.includes("G20"), "mm client G-code must emit G21");
assert(gMm.text.includes("G187 P2 E0.05"), "mm Haas smoothing must emit E0.05");
assert(gMm.text.includes("X45.000"), "45.0 mm coordinate must remain X45.000 in mm mode");

// 5. Stock sizing & unit input helpers
const stockInfoAuto = app.resolveCaseStockInfo(
  {
    stock_min_mm: [-50, -25, -20],
    stock_max_mm: [50, 25, 1.5],
    cad_metadata: {
      has_custom_stock: true,
      stock_mode: "custom",
      stock_dims_mm: [120, 70, 25],
      auto_stock_dims_mm: [104, 54, 22],
      part_dims_mm: [100, 50, 20],
      stock_top_margin_mm: 2.0,
    },
  },
  null
);
assert.strictEqual(stockInfoAuto.hasCustomStock, true);
assert.deepStrictEqual(stockInfoAuto.stockDimsMm, [120, 70, 25]);
assert.deepStrictEqual(stockInfoAuto.autoStockDimsMm, [104, 54, 22]);
assert.deepStrictEqual(stockInfoAuto.partDimsMm, [100, 50, 20]);
assert.strictEqual(stockInfoAuto.topMarginMm, 2.0);
assert.strictEqual(app.formatStockInputValue(25.4, "inch"), "1.000");
assert.strictEqual(app.formatStockInputValue(100.0, "mm"), "100.00");
const parsedIn = app.parseStockInputsToMm("4.000", "2.000", "1.000", "inch");
assert.strictEqual(parsedIn.ok, true);
assert.deepStrictEqual(parsedIn.dimsMm, [101.6, 50.8, 25.4]);
const parsedBad = app.parseStockInputsToMm("-5", "20", "10", "mm");
assert.strictEqual(parsedBad.ok, false);
const parsedOver = app.parseStockInputsToMm("500", "50", "20", "mm");
assert.strictEqual(parsedOver.ok, false);

// 6. Companion 6061-T6 soft-jaw (G56) fallback synthesis, probing beacons, vise mesh, G-code & delete guard
const sjOwner = Object.assign({}, dualCase, {
  case_id: "titan-dual",
  part_title: "Titan Dual",
  has_op2_exec: true,
  part_min_mm: [-50, -25, -20],
  part_max_mm: [50, 25, 0],
  stock_min_mm: [-52, -27, -21],
  stock_max_mm: [52, 27, 1],
  variants: [variant],
});
assert.strictEqual(app.caseHasCompanionSoftJaws(sjOwner), true);
assert.strictEqual(
  app.caseHasCompanionSoftJaws({
    case_id: "single-op",
    has_op2_exec: false,
    setup_sheet: { setups: [{ work_offset: "G54" }] },
    variants: [{ id: "v", plan: { segments: [{ setup_index: 1, work_offset: "G54" }] } }],
  }),
  false
);
const sjFallback = app.buildFallbackSoftJawCase(sjOwner);
assert(sjFallback && sjFallback.is_soft_jaw_fixture === true);
assert.strictEqual(app.caseHasCompanionSoftJaws(sjFallback), false);
assert.strictEqual(sjFallback.case_id, "titan-dual__softjaws");
assert.strictEqual(sjFallback.cad_metadata.work_offset, "G56");
assert(sjFallback.cad_metadata.spacer_gap_mm >= 19.05);
assert.strictEqual(sjFallback.cad_metadata.dogbone_count, 4);
assert(sjFallback.inline_target_mesh && sjFallback.inline_target_mesh.positions.length > 0);
assert.strictEqual(
  sjFallback.inline_target_mesh.positions.length,
  sjFallback.inline_target_mesh.normals.length
);
const sjVise = app.buildKurtDx6ViseMesh(sjFallback, 1);
assert(sjVise.vertexCount > 0);
for (let i = 0; i < sjVise.positions.length; i++) {
  assert(Number.isFinite(sjVise.positions[i]), "non-finite vertex in soft-jaw vise mesh");
}
const sjProbePts = app.buildProbeTouchMarkersMesh(sjFallback, 1);
assert.strictEqual(sjProbePts.touchPoints.length, 5);
const sjTouchIds = sjProbePts.touchPoints.map((p) => p.id);
assert(sjTouchIds.includes("GAP_NEG") && sjTouchIds.includes("GAP_POS"));
const sjGcode = app.synthesizeClientGcode(sjFallback, sjFallback.variants[0], "haas_ngc", "mm", {});
assert(sjGcode.text.includes("G56"), "Soft-jaw client G-code must emit G56");
assert(sjGcode.text.includes("S3."), "Soft-jaw client G-code must probe G56 via S3.");
assert(sjGcode.text.includes("P9812"), "Soft-jaw client G-code must probe preload gap with G65 P9812");
assert(sjGcode.text.includes("T10 M06"), "Default Haas Mini Mill soft-jaw probe must emit T10 M06");
const sheetHaas10 = app.resolveCaseSetupSheet(Object.assign({}, dualCase, { machine_config: { probe_tool_number: 10 }, operations_table: [] }), null);
assert.strictEqual(sheetHaas10.tools_schedule[0].tool_number, 10);
assert.strictEqual(sheetHaas10.probe_package.spindle_probe.tool_number, 10);
assert.strictEqual(app.isDeletableCustomCase({ case_id: "custom-x__softjaws" }), false);
assert.strictEqual(app.isDeletableCustomCase({ case_id: "custom-x", is_soft_jaw_fixture: true }), false);
assert.strictEqual(app.isDeletableCustomCase({ case_id: "custom-x" }), true);

// 7. Part-contoured soft jaws & inward-curve relief on concave hourglass 3D mesh
const hourglassPosArr = [];
function halfYHourglass(x) {
  const u = Math.min(1.0, Math.abs(x) / 25.0);
  return 10.0 + 8.0 * u * u;
}
for (let i = 0; i < 50; i++) {
  const x0 = -25.0 + (50.0 * i) / 50;
  const x1 = -25.0 + (50.0 * (i + 1)) / 50;
  const y0 = halfYHourglass(x0);
  const y1 = halfYHourglass(x1);
  hourglassPosArr.push(x0, -y0, 0.0, x1, -y1, 0.0, x1, y1, 0.0);
  hourglassPosArr.push(x0, -y0, 0.0, x1, y1, 0.0, x0, y0, 0.0);
}
const hourglassPos = new Float32Array(hourglassPosArr);
const curvedCase = {
  case_id: "unit-curved-waist",
  part_title: "Hourglass Waist",
  has_op2_exec: true,
  part_min_mm: [-25.0, -18.0, -12.0],
  part_max_mm: [25.0, 18.0, 0.0],
  stock_min_mm: [-26.0, -19.0, -14.0],
  stock_max_mm: [26.0, 19.0, 1.0],
  operations_table: [{ op_kind: "op2_hat_facing", setup_index: 2, work_offset: "G55" }],
};
const curvedProf = app.computeContouredSoftJawProfile(curvedCase, hourglassPos);
function maxPocketVAtU(prof, uTarget) {
  const iu = Math.round((uTarget - prof.us[0]) / prof.pStep);
  let maxV = 0.0;
  for (let iv = 0; iv < prof.nv; iv++) {
    if (prof.pocketMask[iu * prof.nv + iv]) {
      maxV = Math.max(maxV, Math.abs(prof.vs[iv]));
    }
  }
  return maxV;
}
const vWaist = maxPocketVAtU(curvedProf, 0.0);
const vLobe = maxPocketVAtU(curvedProf, 24.0);
assert(vLobe - vWaist >= 5.0, "Contoured soft-jaw pocket must follow waist rather than bounding square");
assert(curvedProf.inwardReliefMaxMm >= 0.5, "Inward curve must trigger watershed clamping relief >= 0.5 mm");
assert(vWaist >= 10.475, "Waist pocket boundary must be relieved beyond 10.0 + 0.025 + 0.45 mm");
const curvedVise2 = app.buildKurtDx6ViseMesh(curvedCase, 2, hourglassPos);
assert(curvedVise2.vertexCount > 1000, "Setup 2 G55 vise mesh must render contoured soft jaws");
for (let i = 0; i < curvedVise2.positions.length; i++) {
  assert(Number.isFinite(curvedVise2.positions[i]), "non-finite vertex in contoured Setup 2 vise mesh");
}
const curvedSj = app.buildFallbackSoftJawCase(curvedCase, hourglassPos);
assert(curvedSj.inline_target_mesh.vertexCount > 1000);
assert(curvedSj.variants[0].plan.segments.length > 25, "Contoured rough+finish paths must emit > 25 segments");

// 8. Re-planning progress stage & elapsed formatting helper
assert.strictEqual(app.computeReplanProgressState(500, false).stageIndex, 0);
assert.strictEqual(app.computeReplanProgressState(5000, false).stageIndex, 1);
assert.strictEqual(app.computeReplanProgressState(15000, false).stageIndex, 2);
const finalProg = app.computeReplanProgressState(18000, true);
assert.strictEqual(finalProg.stageIndex, 3);
assert.strictEqual(finalProg.elapsedText, "18.0s");

// 9. Workholding clamping face height, stock stickout above vise, and standard parallel recommendation
const whm = app.computeSetupWorkholdingMetrics(
  { stock_dims_mm: [44.0, 33.0, 12.5] },
  { setup_index: 1, jaw_height_mm: 44.45, grip_z_mm: 2.0, parallel_height_mm: 42.45, jaw_top_z_mm: -10.5 }
);
assert.strictEqual(whm.jawHeightMm, 44.45);
assert.strictEqual(whm.stockAboveViseMm, 10.5);
assert.strictEqual(whm.recInLabel, '1-5/8"');
assert.strictEqual(whm.recMmLabel, "42 mm");
assert(md.includes("Clamping Face (Jaw Height)") && md.includes("Stock Top Above Vise Top") && md.includes("Abs. Min Above Vise (0-Margin)") && md.includes("Recommended Parallels"));
const whmCutMin = app.computeSetupWorkholdingMetrics(
  { stock_dims_mm: [66.04, 38.1, 12.7], probe_package: { stylus_diameter_mm: 6.0 } },
  { setup_index: 1, work_offset: "G54", clamping_axis: "Y", jaw_opening_mm: 38.1, side_touch_z_mm: -3.5 },
  {
    caseData: { tools_table: { "1": { tool_number: 1, diameter_mm: 12.7 }, "5": { tool_number: 5, diameter_mm: 6.35 } } },
    variant: {
      plan: {
        segments: [
          { setup_index: 1, work_offset: "G54", tool_number: 1, start: [0, 15.0, -6.579], end: [0, 16.0, -6.579] },
          { setup_index: 1, work_offset: "G54", tool_number: 5, start: [0, 0.0, 0.0], end: [0, 0.0, -8.48] },
        ],
      },
    },
  }
);
assert.strictEqual(whmCutMin.absMinAboveViseMm, 6.579);
assert.strictEqual(whmCutMin.absMinLimiter, "T1");
assert.strictEqual(whmCutMin.deepestJawCutTool, "T1");
const whmProbeMin = app.computeSetupWorkholdingMetrics(
  { stock_dims_mm: [66.04, 38.1, 12.7], probe_package: { stylus_diameter_mm: 6.0 } },
  { setup_index: 2, work_offset: "G55", clamping_axis: "Y", jaw_opening_mm: 32.97, side_touch_z_mm: -3.5 },
  {
    caseData: { tools_table: { "1": { tool_number: 1, diameter_mm: 12.7 } } },
    variant: {
      plan: {
        segments: [
          { setup_index: 2, work_offset: "G55", tool_number: 1, start: [0, 15.0, -6.121], end: [0, 16.0, -6.121] },
        ],
      },
    },
  }
);
assert.strictEqual(whmProbeMin.absMinAboveViseMm, 6.5);
assert.strictEqual(whmProbeMin.absMinLimiter, "Probe");

// 10. Filtered G-code export by G54, G55, Both, or individual toolpath
const expBoth = app.buildFilteredGcodeExport(dualCase, variant, "haas_ngc", "inch", { scope: "all", probeToolNumber: 10 });
assert.strictEqual(expBoth.ok, true);
assert(expBoth.text.includes("G54") && expBoth.text.includes("G55") && expBoth.text.includes("M00"));
const expG54 = app.buildFilteredGcodeExport(dualCase, variant, "haas_ngc", "inch", { scope: "g54", probeToolNumber: 10 });
assert.strictEqual(expG54.ok, true);
assert(expG54.filename.endsWith("_diffcam_same-speed_g54_in.nc"), expG54.filename);
assert(expG54.text.includes("G65 P9995 W54. A20. H-"), "Haas G54 export must use P9995 A20. Z probe");
assert(
  expG54.text.includes("G65 P9995 W54. A13. D") && expG54.text.includes("#5083 - #5043"),
  "Haas G54 export must use P9995 A13. Rectangle Block XY probe"
);
assert(
  !expG54.text.includes("G65 P9832") &&
    !expG54.text.includes("G65 P9833") &&
    !expG54.text.includes("G65 P9811") &&
    !expG54.text.includes("G65 P9812"),
  "Haas Rectangle Block probing must not wrap P9995 in P9832/P9833 or mix P9811/P9812"
);
assert(!expG54.text.includes("Z0.0200") && !expG54.text.includes("Z0.0008"), "Raw probe animation moves must not be emitted");
const expNaiveOpt = app.buildFilteredGcodeExport(
  dualCase,
  Object.assign({}, variant, { id: "nominal_cam", label: "Nominal CAM" }),
  "haas_ngc",
  "mm",
  { scope: "all", speedPolicy: "optimal_chipload", aggressiveness: 1.2, probeToolNumber: 10 }
);
assert.strictEqual(expNaiveOpt.ok, true);
assert(expNaiveOpt.filename.endsWith("_naive_opt-chipload-120pct_mm.nc"), expNaiveOpt.filename);
assert(expG54.text.includes("G54") && !expG54.text.includes("G55") && !expG54.text.includes("M00"));
const expG55 = app.buildFilteredGcodeExport(dualCase, variant, "haas_ngc", "inch", { scope: "g55", probeToolNumber: 10 });
assert.strictEqual(expG55.ok, true);
assert(expG55.filename.endsWith("_g55_in.nc"));
assert(expG55.text.includes("G55") && !expG55.text.includes("G54") && !expG55.text.includes("M00"));
assert(expG55.text.includes("G65 P9995 W55. A20. H-") && expG55.text.includes("G65 P9995 W55. A13. D"));
assert(
  !expG55.text.includes("G65 P9832") &&
    !expG55.text.includes("G65 P9833") &&
    !expG55.text.includes("G65 P9811") &&
    !expG55.text.includes("G65 P9812")
);
const oG54Match = /^O(\\d{5})\\b/m.exec(expG54.text);
const oG55Match = /^O(\\d{5})\\b/m.exec(expG55.text);
assert(oG54Match && oG55Match && oG54Match[1] !== oG55Match[1], "G54 and G55 exports must use distinct O-numbers");
const expSingleOp = app.buildFilteredGcodeExport(dualCase, variant, "haas_ngc", "inch", {
  scope: "custom",
  selectedOpKeys: ["s1_op3_rough"],
  includeAutoProbe: false,
  probeToolNumber: 10,
});
assert.strictEqual(expSingleOp.ok, true);
assert(expSingleOp.filename.includes("s1_op3_rough"));
assert(expSingleOp.text.includes("T2 M06") && !expSingleOp.text.includes("T1 M06") && !expSingleOp.text.includes("T10 M06"));
assert.strictEqual(
  app.buildFilteredGcodeExport(dualCase, variant, "haas_ngc", "inch", { scope: "custom", selectedOpKeys: [] }).ok,
  false
);
assert.strictEqual(app.formatTime(0), "0.0s");
assert.strictEqual(app.formatTime(-3), "0.0s");
assert.strictEqual(app.formatTime(NaN), "0.0s");
assert.strictEqual(app.formatTime(12.34), "12.3s");
assert.strictEqual(app.formatTime(59.96), "1m 00s");
assert.strictEqual(app.formatTime(60), "1m 00s");
assert.strictEqual(app.formatTime(125.4), "2m 05s");
assert.strictEqual(app.formatTime(3661), "1h 01m 01s");
assert(typeof app.formatTime(expBoth.totalDurationS) === "string" && app.formatTime(expBoth.totalDurationS).length > 0);

// 11. Part-first URL parsing & building (?part=<case_id>)
assert.strictEqual(app.parsePartIdFromSearch("?part=custom-tool-fc3d04"), "custom-tool-fc3d04");
assert.strictEqual(app.parsePartIdFromSearch("?part=custom-tool-fc3d04__softjaws"), "custom-tool-fc3d04");
assert.strictEqual(app.parsePartIdFromSearch("?part=<script>alert(1)</script>"), "");
assert.strictEqual(app.parsePartIdFromSearch(""), "");
assert.strictEqual(app.buildPartUrl("/", "", "custom-tool-fc3d04"), "/?part=custom-tool-fc3d04");
assert.strictEqual(app.buildPartUrl("/", "?part=custom-tool-fc3d04", ""), "/");
assert.strictEqual(app.buildPartUrl("/", "?foo=1&part=titan-m1", ""), "/?foo=1");

// 12. Minimum stock validation against CAD bounds
const minReq = [101.6, 50.8, 22.0];
assert.strictEqual(app.validateStockAgainstMinMm([104.0, 54.0, 23.5], minReq, "inch").ok, true);
const badX = app.validateStockAgainstMinMm([99.0, 54.0, 23.5], minReq, "inch");
assert.strictEqual(badX.ok, false);
assert.strictEqual(badX.axis, "X");
assert(badX.error.includes("too small"));
const badY = app.validateStockAgainstMinMm([104.0, 48.0, 23.5], minReq, "mm");
assert.strictEqual(badY.ok, false);
assert.strictEqual(badY.axis, "Y");
const badZ = app.validateStockAgainstMinMm([104.0, 54.0, 19.0], minReq, "mm");
assert.strictEqual(badZ.ok, false);
assert.strictEqual(badZ.axis, "Z");

// 13. Configurable tool flute counts & LOC/stickout overrides
assert.strictEqual(app.getEffectiveToolFlutes({ tool_id: "mill_in_flat_1_2", entity_type: "flat end mill", flutes: 2 }), 2);
assert.strictEqual(app.getEffectiveToolFlutes({ tool_id: "probe_omp40_2", entity_type: "probe", flutes: 1 }), 1);
app.setToolFlutesForAll(4);
assert.strictEqual(app.getEffectiveToolFlutes({ tool_id: "mill_in_flat_1_2", entity_type: "flat end mill" }), 4);
assert.deepStrictEqual(app.buildFlutePayloadFields(), { default_flutes: 4, tool_flute_overrides: {}, tool_geometry_overrides: {} });
app.setToolFlutesForSubset(["mill_in_flat_1_8", "mill_in_flat_1_4"], 2);
assert.strictEqual(app.getEffectiveToolFlutes({ tool_id: "mill_in_flat_1_8", entity_type: "flat end mill" }), 2);
assert.strictEqual(app.getEffectiveToolFlutes({ tool_id: "mill_in_flat_1_2", entity_type: "flat end mill" }), 4);
app.setToolFlutesForSingle("mill_in_flat_1_8", 3);
app.setToolGeometryOverride("mill_in_flat_1_2", { flute_length_mm: 15.875, stickout_mm: 22.0 });
const gHalf = app.getEffectiveToolGeometry({ tool_id: "mill_in_flat_1_2", entity_type: "flat end mill", flute_length_mm: 28.575, stickout_mm: 33.655 });
assert.strictEqual(gHalf.flute_length_mm, 15.875);
assert.strictEqual(gHalf.stickout_mm, 22.0);
assert.strictEqual(gHalf.exposed_shank_mm, 6.125);
assert.deepStrictEqual(app.buildFlutePayloadFields(), {
  default_flutes: 4,
  tool_flute_overrides: { mill_in_flat_1_8: 3, mill_in_flat_1_4: 2 },
  tool_geometry_overrides: { mill_in_flat_1_2: { flute_length_mm: 15.875, stickout_mm: 22 } },
});
app.clearToolGeometryOverride("mill_in_flat_1_2");
app.setToolFlutesForAll(2);
assert.deepStrictEqual(app.buildFlutePayloadFields(), { default_flutes: 2, tool_flute_overrides: {}, tool_geometry_overrides: {} });

// 14. One-time WIPS OTS Tool Measure (.nc) export + default G43 H# usage in G54/G55 machining G-code
const otsExpCase = Object.assign({}, dualCase, {
  machine_config: { spindle_taper: "CT40", probe_tool_number: 10 },
  tools_table: {
    "1": { tool_number: 1, tool_id: "mill_in_flat_1_2", entity_type: "flat end mill", diameter_mm: 12.7, flutes: 2, flute_length_mm: 19.05, stickout_mm: 25.4, nominal_label: '1/2" Flat End Mill' },
    "2": { tool_number: 2, tool_id: "mill_in_flat_1_8", entity_type: "flat end mill", diameter_mm: 3.175, flutes: 2, flute_length_mm: 9.525, stickout_mm: 14.0, nominal_label: '1/8" Flat End Mill' },
  },
});
const otsIn = app.buildOtsToolMeasureGcodeExport(otsExpCase, "haas_ngc", "inch", {});
assert.strictEqual(otsIn.ok, true);
assert(otsIn.filename.includes("_wips_ots_measure_in.nc"));
assert.strictEqual(otsIn.toolCount, 2, "Probe must be excluded from OTS tool measure export");
assert(otsIn.text.includes("G20") && otsIn.text.includes("T1 M06") && otsIn.text.includes("T2 M06"));
assert(otsIn.text.includes("G65 P9995 A0. B3. C2. T1. E1.000 D0.5000"));
assert(otsIn.text.includes("G65 P9995 A0. B3. C2. T2. E0.551 D0.1250"));
const otsFanuc = app.buildOtsToolMeasureGcodeExport(otsExpCase, "fanuc", "mm", { selectedToolNumbers: [1] });
assert.strictEqual(otsFanuc.ok, true);
assert.strictEqual(otsFanuc.toolCount, 1);
assert(otsFanuc.text.includes("G65 P9832") && otsFanuc.text.includes("G65 P9857 B3. T1."));
const otsG55Scoped = app.buildOtsToolMeasureGcodeExport(otsExpCase, "haas_ngc", "inch", {
  selectedToolNumbers: [2],
  scopeSlug: "_g55",
  setupLabelSuffix: "Setup 2 (G55)",
});
assert.strictEqual(otsG55Scoped.ok, true);
assert.strictEqual(otsG55Scoped.toolCount, 1);
assert(otsG55Scoped.filename.endsWith("_wips_ots_measure_g55_in.nc"), otsG55Scoped.filename);
assert(!otsG55Scoped.text.includes("T1 M06") && otsG55Scoped.text.includes("T2 M06"));
assert(otsG55Scoped.setupLabel.includes("Setup 2 (G55)"));
// Default G54/G55 machining export calls G43 H# and does NOT re-run P9995 A0. OTS measurement
assert(expBoth.text.includes("G43 H1") && expBoth.text.includes("G43 H2") && !expBoth.text.includes("G65 P9995 A0."));

// 15. el() boolean disabled handling must set .disabled property and NEVER setAttribute("disabled", "false")
global.document = {
  createElement: (tag) => {
    const attrs = {};
    return {
      tagName: tag.toUpperCase(),
      attrs,
      disabled: false,
      setAttribute: (k, v) => { attrs[k] = v; },
      appendChild: () => {},
    };
  },
  createTextNode: (t) => ({ text: t }),
};
try {
  const btnEnabled = app.el("button", { type: "button", disabled: false, text: "Click Me" });
  assert.strictEqual(btnEnabled.disabled, false);
  assert.strictEqual(Object.prototype.hasOwnProperty.call(btnEnabled.attrs, "disabled"), false);
  assert.strictEqual(btnEnabled.attrs.type, "button");
  const btnDisabled = app.el("button", { type: "button", disabled: true });
  assert.strictEqual(btnDisabled.disabled, true);
} finally {
  delete global.document;
}

// 16. Setup-sheet popout URL helpers & latest toolpathed version lookup
assert.strictEqual(app.parseViewModeFromSearch("?part=titan-1m&view=setup-sheet"), "setup-sheet");
assert.strictEqual(app.parseViewModeFromSearch("?part=titan-1m&view=other"), "simulator");
assert.strictEqual(app.parseUnitsFromSearch("?units=mm"), "mm");
assert.strictEqual(app.parseUnitsFromSearch("?units=inch"), "inch");
assert.strictEqual(app.parseUnitsFromSearch("?units=bad"), "");
assert.strictEqual(app.parseFixtureFromSearch("?fixture=soft_jaws"), "soft_jaws");
assert.strictEqual(app.parseFixtureFromSearch("?fixture=part"), "part");
assert.strictEqual(
  app.buildSetupSheetUrl("/", "custom-bolttool-a78b37__softjaws", { units: "mm", fixture: "soft_jaws" }),
  "/?part=custom-bolttool-a78b37&view=setup-sheet&units=mm&fixture=soft_jaws"
);
assert.strictEqual(
  app.buildSetupSheetUrl("/", "titan-1m", { units: "inch", variant: "chipload_ste", policy: "optimal_chipload", aggr: 1.25 }),
  "/?part=titan-1m&view=setup-sheet&units=inch&variant=chipload_ste&policy=optimal_chipload&aggr=1.25"
);
assert.strictEqual(app.parseVariantFromSearch("?part=titan-1m&variant=nominal_cam"), "nominal_cam");
assert.strictEqual(app.parseVariantFromSearch("?part=titan-1m&variant=../bad"), "");
assert.strictEqual(app.parsePolicyFromSearch("?policy=optimal_chipload"), "optimal_chipload");
assert.strictEqual(app.parsePolicyFromSearch("?policy=matched"), "matched");
assert.strictEqual(app.parsePolicyFromSearch("?policy=invalid"), "");
assert.strictEqual(app.parseAggrFromSearch("?aggr=1.25"), 1.25);
assert.strictEqual(app.parseAggrFromSearch("?aggr=9.9"), 1.8);
assert.strictEqual(app.parseAggrFromSearch(""), null);
const vpDiffSame = app.formatVariantPolicySummary({ id: "chipload_ste" }, "matched", 1.0);
assert.strictEqual(vpDiffSame.variantSlug, "diffcam");
assert.strictEqual(vpDiffSame.policySlug, "same-speed");
assert.strictEqual(vpDiffSame.badgeText, "DiffCAM (Optimal Chipload) \u00b7 Same Speed (100%)");
assert.strictEqual(app.buildSetupSheetUrl("/", "../etc/passwd", { units: "inch" }), "/");
const latestMatch = app.findLatestToolpathedCaseForExample(
  "bolttool",
  [{ case_id: "bolttool", case_json_url: "/data/cases/bolttool.json" }],
  [
    { case_id: "custom-bolttool-old", source_cad_id: "bolttool", updated_at: 100 },
    { case_id: "custom-bolttool-new", source_cad_id: "bolttool", updated_at: 200 },
    { case_id: "custom-bolttool-new__softjaws", source_cad_id: "bolttool", is_soft_jaw_fixture: true, updated_at: 300 },
  ]
);
assert.strictEqual(latestMatch && latestMatch.case_id, "custom-bolttool-new");
const manifestFallback = app.findLatestToolpathedCaseForExample(
  "titan-1m",
  [{ case_id: "titan-1m", case_json_url: "/data/cases/titan-1m.json" }],
  []
);
assert.strictEqual(manifestFallback && manifestFallback.case_id, "titan-1m");

// 17. End-to-end renderStandaloneSetupSheetPage smoke test (must invoke buildSetupSheetDiagramSvg at top scope)
const makeMockEl = (tag) => {
  const classes = new Set();
  const children = [];
  const attrs = {};
  const node = {
    tagName: String(tag || "").toUpperCase(),
    attrs,
    children,
    className: "",
    textContent: "",
    disabled: false,
    classList: {
      add: (...cs) => cs.forEach((c) => classes.add(c)),
      remove: (...cs) => cs.forEach((c) => classes.delete(c)),
      contains: (c) => classes.has(c),
      toggle: (c, force) => {
        if (force === undefined ? !classes.has(c) : Boolean(force)) classes.add(c);
        else classes.delete(c);
      },
    },
    setAttribute: (k, v) => { attrs[k] = v; },
    addEventListener: () => {},
    appendChild: (c) => { if (c) children.push(c); return c; },
    replaceChildren: (...cs) => {
      children.length = 0;
      for (const c of cs) {
        if (c) children.push(c);
      }
    },
  };
  return node;
};
const standaloneRoot = makeMockEl("main");
standaloneRoot.classList.add("hidden");
const mockBody = makeMockEl("body");
const mockDocEl = makeMockEl("html");
global.document = {
  body: mockBody,
  documentElement: mockDocEl,
  title: "",
  createElement: (tag) => makeMockEl(tag),
  createElementNS: (_ns, tag) => makeMockEl(tag),
  createTextNode: (t) => ({ text: String(t), children: [] }),
  getElementById: (id) => (id === "standalone-setup-sheet" ? standaloneRoot : null),
};
const naiveVariant = Object.assign({}, variant, { id: "nominal_cam", label: "Nominal CAM" });
try {
  app.renderStandaloneSetupSheetPage(Object.assign({}, otsExpCase, { variants: [naiveVariant, variant] }), {
    ownerPartId: "unit-dual-op",
    units: "inch",
  });
  assert.strictEqual(mockDocEl.classList.contains("setup-sheet-standalone"), true);
  assert.strictEqual(mockBody.classList.contains("setup-sheet-standalone"), true);
  assert.strictEqual(standaloneRoot.classList.contains("hidden"), false);
  assert(standaloneRoot.children.length >= 3, "Standalone setup sheet should render toolbar, summary & setup cards");
  const hasSvg = (n) =>
    Boolean(n && (n.tagName === "SVG" || (Array.isArray(n.children) && n.children.some(hasSvg))));
  assert.strictEqual(hasSvg(standaloneRoot), true, "Standalone setup sheet must include rendered setup SVG");
  const hasNodeId = (n, id) =>
    Boolean(n && ((n.attrs && n.attrs.id === id) || (Array.isArray(n.children) && n.children.some((c) => hasNodeId(c, id)))));
  const findNodeById = (n, id) => {
    if (!n) return null;
    if (n.attrs && n.attrs.id === id) return n;
    if (Array.isArray(n.children)) {
      for (const c of n.children) {
        const hit = findNodeById(c, id);
        if (hit) return hit;
      }
    }
    return null;
  };
  const findHeadById = (n, id) => {
    if (!n) return null;
    if (String(n.className || "").split(/\\s+/).includes("standalone-card-head") && hasNodeId(n, id)) {
      return n;
    }
    if (Array.isArray(n.children)) {
      for (const c of n.children) {
        const hit = findHeadById(c, id);
        if (hit) return hit;
      }
    }
    return null;
  };
  assert.strictEqual(
    hasNodeId(standaloneRoot, "btn-standalone-download-nc"),
    true,
    "Standalone setup sheet must include Download .nc button at top"
  );
  const collectText = (n) => {
    if (!n) return "";
    let out = String(n.textContent || n.text || "");
    if (Array.isArray(n.children)) {
      for (const c of n.children) out += " " + collectText(c);
    }
    return out;
  };
  const defText = collectText(standaloneRoot);
  assert(defText.includes("DiffCAM (Optimal Chipload) \u00b7 Same Speed (100%)"), defText.slice(0, 300));
  assert(hasNodeId(standaloneRoot, "standalone-variant-select"));
  assert(hasNodeId(standaloneRoot, "standalone-policy-select"));

  const findNode = (n, pred) => {
    if (!n) return null;
    if (pred(n)) return n;
    if (Array.isArray(n.children)) {
      for (const c of n.children) {
        const hit = findNode(c, pred);
        if (hit) return hit;
      }
    }
    return null;
  };
  const findSetupSection = (n, wcs) =>
    findNode(n, (node) => node.attrs && node.attrs["data-work-offset"] === wcs);

  const g54LinkIn = findNodeById(standaloneRoot, "dl-standalone-nc-g54");
  const g55LinkIn = findNodeById(standaloneRoot, "dl-standalone-nc-g55");
  const otsLinkIn = findNodeById(standaloneRoot, "dl-standalone-nc-ots");
  const otsG54LinkIn = findNodeById(standaloneRoot, "dl-standalone-nc-ots-g54");
  const otsG55LinkIn = findNodeById(standaloneRoot, "dl-standalone-nc-ots-g55");
  assert(
    g54LinkIn && g55LinkIn && otsLinkIn && otsG54LinkIn && otsG55LinkIn,
    "Standalone sheet must render G54, G55, All-Tools OTS, and per-setup OTS download links"
  );
  assert.strictEqual(g54LinkIn.tagName, "A");
  assert.strictEqual(g55LinkIn.tagName, "A");
  assert.strictEqual(otsLinkIn.tagName, "A");
  assert.strictEqual(otsG54LinkIn.tagName, "A");
  assert.strictEqual(otsG55LinkIn.tagName, "A");
  assert(String(g54LinkIn.className || "").includes("no-print") && g54LinkIn.attrs.href);
  assert(String(g55LinkIn.className || "").includes("no-print") && g55LinkIn.attrs.href);
  assert(String(otsLinkIn.className || "").includes("no-print") && otsLinkIn.attrs.href);
  assert(String(otsG54LinkIn.className || "").includes("no-print") && otsG54LinkIn.attrs.href);
  assert(String(otsG55LinkIn.className || "").includes("no-print") && otsG55LinkIn.attrs.href);
  assert.strictEqual(g54LinkIn.attrs["data-export-scope"], "g54");
  assert.strictEqual(g55LinkIn.attrs["data-export-scope"], "g55");
  assert.strictEqual(otsLinkIn.attrs["data-export-scope"], "ots_measure");
  assert.strictEqual(otsG54LinkIn.attrs["data-export-scope"], "ots_measure");
  assert.strictEqual(otsG55LinkIn.attrs["data-export-scope"], "ots_measure");
  assert(String(g54LinkIn.attrs.download || "").endsWith("_diffcam_same-speed_g54_in.nc"), g54LinkIn.attrs.download);
  assert(String(g55LinkIn.attrs.download || "").endsWith("_diffcam_same-speed_g55_in.nc"), g55LinkIn.attrs.download);
  assert(String(otsLinkIn.attrs.download || "").endsWith("_wips_ots_measure_in.nc"), otsLinkIn.attrs.download);
  assert(String(otsG54LinkIn.attrs.download || "").endsWith("_wips_ots_measure_g54_in.nc"), otsG54LinkIn.attrs.download);
  assert(String(otsG55LinkIn.attrs.download || "").endsWith("_wips_ots_measure_g55_in.nc"), otsG55LinkIn.attrs.download);
  assert(collectText(findHeadById(standaloneRoot, "dl-standalone-nc-g54")).includes("Setup 1 (G54)"));
  assert(collectText(findHeadById(standaloneRoot, "dl-standalone-nc-g55")).includes("Setup 2 (G55)"));

  const secG54 = findSetupSection(standaloneRoot, "G54");
  const secG55 = findSetupSection(standaloneRoot, "G55");
  assert(secG54 && secG55, "Standalone sheet must render separate G54 and G55 setup cards");
  assert(hasNodeId(secG54, "dl-standalone-nc-g54") && hasNodeId(secG54, "dl-standalone-nc-ots-g54"));
  assert(hasNodeId(secG55, "dl-standalone-nc-g55") && hasNodeId(secG55, "dl-standalone-nc-ots-g55"));
  const g54HeadRight = findNode(findHeadById(secG54, "dl-standalone-nc-g54"), (n) =>
    String(n.className || "").split(/\\s+/).includes("standalone-card-head-right")
  );
  const g55HeadRight = findNode(findHeadById(secG55, "dl-standalone-nc-g55"), (n) =>
    String(n.className || "").split(/\\s+/).includes("standalone-card-head-right")
  );
  const g54HeadIds = (g54HeadRight ? g54HeadRight.children : []).map((c) => c && c.attrs && c.attrs.id).filter(Boolean);
  const g55HeadIds = (g55HeadRight ? g55HeadRight.children : []).map((c) => c && c.attrs && c.attrs.id).filter(Boolean);
  assert.deepStrictEqual(g54HeadIds, ["dl-standalone-nc-ots-g54", "dl-standalone-nc-g54"]);
  assert.deepStrictEqual(g55HeadIds, ["dl-standalone-nc-ots-g55", "dl-standalone-nc-g55"]);
  const secG54Text = collectText(secG54);
  const secG55Text = collectText(secG55);
  assert(secG54Text.includes("PART ZERO SET") && secG54Text.includes("[POSITION]"), secG54Text);
  assert(secG54Text.toLowerCase().includes("manually probe") && secG54Text.includes("Do NOT use [PART ZERO SET] for Z"), secG54Text);
  assert(secG54Text.includes("Abs. Min Above Vise (0-Margin)"), secG54Text);
  assert(secG55Text.includes("PART ZERO SET") && secG55Text.includes("[POSITION]"), secG55Text);
  assert(secG55Text.toLowerCase().includes("manually probe") && secG55Text.includes("Do NOT use [PART ZERO SET] for Z"), secG55Text);
  assert(secG55Text.includes("Abs. Min Above Vise (0-Margin)"), secG55Text);
  const findAllNodes = (n, pred, out = []) => {
    if (!n) return out;
    if (pred(n)) out.push(n);
    if (Array.isArray(n.children)) {
      for (const c of n.children) findAllNodes(c, pred, out);
    }
    return out;
  };
  const g54Tables = findAllNodes(secG54, (n) => n.tagName === "TABLE");
  const g55Tables = findAllNodes(secG55, (n) => n.tagName === "TABLE");
  assert.strictEqual(g54Tables.length, 2, "G54 section should have tool table + ops table");
  assert.strictEqual(g55Tables.length, 2, "G55 section should have tool table + ops table");
  const getTbodyRowFirstCells = (tbl) => {
    const tbody = findNode(tbl, (n) => n.tagName === "TBODY");
    return (tbody ? tbody.children : []).map((tr) => collectText(tr.children[0]).trim().split(/\\s+/)[0]);
  };
  const g54ToolIds = getTbodyRowFirstCells(g54Tables[0]);
  const g54OpIds = getTbodyRowFirstCells(g54Tables[1]);
  const g55ToolIds = getTbodyRowFirstCells(g55Tables[0]);
  const g55OpIds = getTbodyRowFirstCells(g55Tables[1]);
  assert(secG54Text.includes("Setup 1 (G54) Tool List & WIPS-R Length Measurement"), secG54Text);
  assert(secG54Text.includes("Setup 1 (G54) Toolpaths"), secG54Text);
  assert(g54ToolIds.includes("T1") && g54ToolIds.includes("T2"), "G54 tool table should include T1 and T2: " + g54ToolIds.join(","));
  assert.deepStrictEqual(g54OpIds, ["Op1", "Op2", "Op3"]);
  assert(secG55Text.includes("Setup 2 (G55) Tool List & WIPS-R Length Measurement"), secG55Text);
  assert(secG55Text.includes("Setup 2 (G55) Toolpaths"), secG55Text);
  assert(g55ToolIds.includes("T1") && !g55ToolIds.includes("T2"), "G55 tool table should only include G55 tools (T1, not T2): " + g55ToolIds.join(","));
  assert.deepStrictEqual(g55OpIds, ["Op4", "Op5"]);

  app.renderStandaloneSetupSheetPage(Object.assign({}, otsExpCase, { variants: [naiveVariant, variant] }), {
    ownerPartId: "unit-dual-op",
    units: "mm",
    variantId: "nominal_cam",
    policy: "optimal_chipload",
  });
  const naiveText = collectText(standaloneRoot);
  assert(naiveText.includes("Naive (Nominal CAM) \u00b7 Optimal Chipload (100%)"), naiveText.slice(0, 300));
  const g54LinkMm = findNodeById(standaloneRoot, "dl-standalone-nc-g54");
  const g55LinkMm = findNodeById(standaloneRoot, "dl-standalone-nc-g55");
  const otsLinkMm = findNodeById(standaloneRoot, "dl-standalone-nc-ots");
  const otsG54LinkMm = findNodeById(standaloneRoot, "dl-standalone-nc-ots-g54");
  const otsG55LinkMm = findNodeById(standaloneRoot, "dl-standalone-nc-ots-g55");
  assert(g54LinkMm && String(g54LinkMm.attrs.download || "").endsWith("_naive_opt-chipload_g54_mm.nc"));
  assert(g55LinkMm && String(g55LinkMm.attrs.download || "").endsWith("_naive_opt-chipload_g55_mm.nc"));
  assert(otsLinkMm && String(otsLinkMm.attrs.download || "").endsWith("_wips_ots_measure_mm.nc"));
  assert(otsG54LinkMm && String(otsG54LinkMm.attrs.download || "").endsWith("_wips_ots_measure_g54_mm.nc"));
  assert(otsG55LinkMm && String(otsG55LinkMm.attrs.download || "").endsWith("_wips_ots_measure_g55_mm.nc"));

  // Setup filter tab (setupIdx: 2) renders only Setup 2 (G55)
  app.renderStandaloneSetupSheetPage(Object.assign({}, otsExpCase, { variants: [naiveVariant, variant] }), {
    ownerPartId: "unit-dual-op",
    units: "inch",
    setupIdx: 2,
  });
  assert.strictEqual(Boolean(findSetupSection(standaloneRoot, "G54")), false);
  assert.strictEqual(Boolean(findSetupSection(standaloneRoot, "G55")), true);
} finally {
  delete global.document;
}

// 18. DiffCAM vs Naive / Native CAM (Optimization Mode) URL helpers, comparison engine, SVG charts, and standalone page
assert.strictEqual(app.parseViewModeFromSearch("", "/compare"), "compare");
assert.strictEqual(app.parseViewModeFromSearch("?part=titan-m1", "/compare/"), "compare");
assert.strictEqual(app.parseViewModeFromSearch("?view=compare&part=titan-m1", "/"), "compare");
assert.strictEqual(app.parseSafeCatalogIdFromSearch("?stock=al_6061_t6&tool=carbide_coated", "stock"), "al_6061_t6");
assert.strictEqual(app.parseSafeCatalogIdFromSearch("?stock=../bad", "stock"), "");
assert.strictEqual(
  app.buildCompareUrl("/compare", "titan-m1__softjaws", {
    units: "inch",
    fixture: "soft_jaws",
    aggr: 1.25,
    stock: "al_6061_t6",
    tool: "carbide_coated",
  }),
  "/compare?part=titan-m1&units=inch&fixture=soft_jaws&aggr=1.25&stock=al_6061_t6&tool=carbide_coated"
);
assert.strictEqual(app.buildCompareUrl("/compare", "../etc/passwd", { units: "mm" }), "/compare");

const cmpCase = {
  case_id: "unit-cmp-pocket",
  part_title: "Unit Compare Pocket",
  family: "pocket_test",
  stock_material_id: "al_6061_t6",
  nominal_doc_mm: 3.0,
  nominal_woc_mm: 1.75,
  rapid_mm_s: 120.0,
  max_accel_mm_s2: 1500.0,
  tools_table: {
    "1": {
      tool_number: 1,
      diameter_mm: 6.35,
      flutes: 3,
      flute_length_mm: 16.0,
      stickout_mm: 24.0,
      shank_diameter_mm: 6.35,
      entity_type: "flat end mill",
      nominal_label: "1/4 in 3FL Flat End Mill",
    },
  },
  variants: [
    {
      id: "nominal_cam",
      label: "Naive CAM (@2)",
      metrics: { posted_geometry_pass: true, posted_safety_pass: true, orig_gouge_mm3: 0.0, residual_mm3: 12.0 },
      plan: {
        mean_cut_feed_mm_s: 15.0,
        max_xy_shift_mm: 0.0,
        segments: [
          { id: 1, kind: "feed", op_index: 1, op_id: "op1_rough", op_kind: "pocket_rough", setup_index: 1, work_offset: "G54", tool_number: 1, start: [0, 0, -3], end: [15, 0, -3], length_mm: 15, duration_s: 1.0, engaged: true, engaged_fraction: 1.0, ap_mm: 3.0, ae_mm: 5.5, ae_pct: 86.6, phi_eng_deg: 138.0, removed_mm3: 247.5, feed_mm_s: 15.0 },
          { id: 2, kind: "feed", op_index: 1, op_id: "op1_rough", op_kind: "pocket_rough", setup_index: 1, work_offset: "G54", tool_number: 1, start: [15, 0, -3], end: [135, 0, -3], length_mm: 120, duration_s: 8.0, engaged: true, engaged_fraction: 1.0, ap_mm: 3.0, ae_mm: 0.5, ae_pct: 7.9, phi_eng_deg: 32.0, removed_mm3: 180.0, feed_mm_s: 15.0 },
          { id: 3, kind: "feed", op_index: 1, op_id: "op1_rough", op_kind: "pocket_rough", setup_index: 1, work_offset: "G54", tool_number: 1, start: [135, 0, -3], end: [225, 0, -3], length_mm: 90, duration_s: 6.0, engaged: false, engaged_fraction: 0.0, ap_mm: 3.0, ae_mm: 0.0, ae_pct: 0.0, removed_mm3: 0.0, feed_mm_s: 15.0 },
        ],
      },
    },
    {
      id: "chipload_ste",
      label: "Direct DiffCAM (CWE)",
      metrics: { posted_geometry_pass: true, posted_safety_pass: true, orig_gouge_mm3: 0.0, residual_mm3: 10.0 },
      plan: {
        mean_cut_feed_mm_s: 22.0,
        max_xy_shift_mm: 1.25,
        segments: [
          { id: 1, kind: "feed", op_index: 1, op_id: "op1_rough", op_kind: "pocket_rough", setup_index: 1, work_offset: "G54", tool_number: 1, start: [0, 0, -3], end: [15, 0, -3], length_mm: 15, duration_s: 1.0, engaged: true, engaged_fraction: 1.0, ap_mm: 3.0, ae_mm: 5.5, ae_pct: 86.6, phi_eng_deg: 138.0, removed_mm3: 247.5, feed_mm_s: 15.0 },
          { id: 2, kind: "feed", op_index: 1, op_id: "op1_rough", op_kind: "pocket_rough", setup_index: 1, work_offset: "G54", tool_number: 1, start: [15, 0, -3], end: [135, 0, -3], length_mm: 120, duration_s: 3.0, engaged: true, engaged_fraction: 1.0, ap_mm: 3.0, ae_mm: 0.5, ae_pct: 7.9, phi_eng_deg: 32.0, removed_mm3: 180.0, feed_mm_s: 40.0 },
          { id: 3, kind: "feed", op_index: 1, op_id: "op1_rough", op_kind: "pocket_rough", setup_index: 1, work_offset: "G54", tool_number: 1, start: [135, 0, -3], end: [225, 0, -3], length_mm: 90, duration_s: 2.0, engaged: false, engaged_fraction: 0.0, ap_mm: 3.0, ae_mm: 0.0, ae_pct: 0.0, removed_mm3: 0.0, feed_mm_s: 45.0 },
        ],
      },
    },
  ],
};

const cmpRes = app.computeDiffcamVsNaiveComparison(cmpCase, {
  stockMaterialId: "al_6061_t6",
  toolMaterialId: "carbide_coated",
  aggressiveness: 1.0,
  machineConfig: { max_rpm: 6000, max_feed_mm_s: 50.0, spindle_power_kw: 5.6, max_machine_torque_nm: 45.0, max_cutting_force_n: 1200.0 },
});
assert(Number.isFinite(cmpRes.naive.totalTimeS) && Number.isFinite(cmpRes.diffcam.totalTimeS));
assert(cmpRes.diffcam.totalTimeS < cmpRes.naive.totalTimeS, "DiffCAM should reduce machine time in Optimization Mode");
assert(cmpRes.diffcam.localOptFeedPct > cmpRes.naive.localOptFeedPct, "DiffCAM must have higher local feed optimality");
assert(cmpRes.diffcam.feedMapePct < cmpRes.naive.feedMapePct, "DiffCAM must have lower feed MAPE");
assert(cmpRes.diffcam.overLimitTimePct === 0.0, "DiffCAM must stay within mechanical limits");
assert(cmpRes.naive.overLimitTimePct === 0.0, "Safe-optimal Native baseline must stay within mechanical limits");
const cmpNomBaseline = app.computeDiffcamVsNaiveComparison(cmpCase, {
  stockMaterialId: "al_6061_t6",
  toolMaterialId: "carbide_coated",
  aggressiveness: 1.0,
  nativeBaselineMode: "nominal_cut",
  machineConfig: { max_rpm: 6000, max_feed_mm_s: 50.0, spindle_power_kw: 5.6, max_machine_torque_nm: 45.0, max_cutting_force_n: 1200.0 },
});
assert(cmpNomBaseline.naive.overLimitTimePct > 0.0 || cmpNomBaseline.naive.peakDeflPct > cmpNomBaseline.diffcam.peakDeflPct, "Nominal-cut Native should exceed or stress deflection on heavy slot");
assert.strictEqual(cmpRes.operations.length, 1);
assert.strictEqual(cmpRes.tools.length, 1);
assert.strictEqual(cmpRes.series.byProgress.diffcam.length, 120);
assert.strictEqual(cmpRes.series.byTime.diffcam.length, 120);
assert(cmpRes.diffcam.score.total > cmpRes.naive.score.total, "DiffCAM composite score must beat Naive");
const mdReport = app.formatCompareReportMarkdown(cmpRes, "mm");
assert(mdReport.includes("DiffCAM vs Naive / Native CAM") && mdReport.includes("unit-cmp-pocket"));

const compareRoot = makeMockEl("main");
compareRoot.classList.add("hidden");
const cmpMockBody = makeMockEl("body");
const cmpMockDocEl = makeMockEl("html");
global.document = {
  body: cmpMockBody,
  documentElement: cmpMockDocEl,
  title: "",
  createElement: (tag) => makeMockEl(tag),
  createElementNS: (_ns, tag) => makeMockEl(tag),
  createTextNode: (t) => ({ text: String(t), children: [] }),
  getElementById: (id) => (id === "standalone-compare-page" ? compareRoot : null),
};
try {
  const suiteSvg = app.buildCompareSuiteBarSvg([
    { case_id: "unit-cmp-pocket", nominal_cycle_time_s: cmpRes.naive.totalTimeS, chipload_cycle_time_s: cmpRes.diffcam.totalTimeS },
  ]);
  assert.strictEqual(suiteSvg.tagName, "SVG");
  app.renderStandaloneComparePage(cmpCase, {
    ownerPartId: "unit-cmp-pocket",
    units: "inch",
    aggr: 1.0,
    stockMaterialId: "al_6061_t6",
    toolMaterialId: "carbide_coated",
  });
  assert.strictEqual(cmpMockDocEl.classList.contains("compare-standalone"), true);
  assert.strictEqual(cmpMockBody.classList.contains("compare-standalone"), true);
  assert.strictEqual(compareRoot.classList.contains("hidden"), false);
  const hasSvgCmp = (n) =>
    Boolean(n && (n.tagName === "SVG" || (Array.isArray(n.children) && n.children.some(hasSvgCmp))));
  assert.strictEqual(hasSvgCmp(compareRoot), true, "Standalone compare page must render SVG charts");
  const hasCmpId = (n, id) =>
    Boolean(n && ((n.attrs && n.attrs.id === id) || (Array.isArray(n.children) && n.children.some((c) => hasCmpId(c, id)))));
  assert.strictEqual(hasCmpId(compareRoot, "compare-part-select"), true);
  assert.strictEqual(hasCmpId(compareRoot, "compare-stock-select"), true);
  assert.strictEqual(hasCmpId(compareRoot, "compare-aggr-slider"), true);
  const collectCmpText = (n) => {
    if (!n) return "";
    let out = String(n.textContent || n.text || "");
    if (Array.isArray(n.children)) {
      for (const c of n.children) out += " " + collectCmpText(c);
    }
    return out;
  };
  const cmpText = collectCmpText(compareRoot);
  assert(cmpText.includes("Unit Compare Pocket"), cmpText.slice(0, 300));
  assert(cmpText.includes("Full Physics & Optimality Comparison Matrix"), "Missing matrix card");
  const tipKeys = Object.keys(app.COMPARE_TOOLTIPS);
  assert(tipKeys.length >= 45, "Expected >= 45 compare tooltips, got " + tipKeys.length);
  for (const k of tipKeys) {
    const t = app.COMPARE_TOOLTIPS[k];
    assert(t && t.title && t.english && t.latex, "Tooltip incomplete: " + k);
    const mNode = app.buildLatexMathMl(t.latex);
    assert.strictEqual(mNode.tagName, "MATH", "Invalid MathML root for " + k);
  }
  const hasTag = (n, tag) =>
    Boolean(n && (n.tagName === tag || (Array.isArray(n.children) && n.children.some((c) => hasTag(c, tag)))));
  const sampleMath = app.buildLatexMathMl("\\\\frac{T_{\\\\text{naive}} - T_{\\\\text{diffcam}}}{T_{\\\\text{naive}}} \\\\times 100\\\\%");
  assert.strictEqual(hasTag(sampleMath, "MFRAC"), true, "Expected mfrac in MathML");
  assert.strictEqual(hasTag(sampleMath, "MSUB"), true, "Expected msub in MathML");
  const countTips = (n) => {
    if (!n) return 0;
    let cnt = typeof n.className === "string" && n.className.includes("cmp-tip-popover") ? 1 : 0;
    if (Array.isArray(n.children)) {
      for (const c of n.children) cnt += countTips(c);
    }
    return cnt;
  };
  assert(countTips(compareRoot) >= 40, "Expected >= 40 rendered tooltips on compare page");
  assert(cmpText.includes("LaTeX:"), "Expected LaTeX source inside rendered tooltips");
} finally {
  delete global.document;
}
"""
    proc = subprocess.run(
        [node_bin, "-e", js_test, app_js],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node JS helper test failed:\n{proc.stderr}\n{proc.stdout}"


def test_soft_jaw_viewer_html_controls_and_css_security() -> None:
    viewer_dir = Path(__file__).resolve().parents[1] / "viewer"
    html = (viewer_dir / "index.html").read_text(encoding="utf-8")
    for required_id in (
        "dl-softjaws-nc",
        "fixture-mode-group",
        "btn-mode-part",
        "btn-mode-softjaws",
        "replan-progress-overlay",
        "replan-progress-title",
        "replan-progress-elapsed",
        "replan-stage-list",
        "mach-modal-progress",
        "export-nc-modal",
        "btn-export-scope-all",
        "btn-export-scope-g54",
        "btn-export-scope-g55",
        "btn-export-scope-custom",
        "export-nc-ops-list",
        "btn-confirm-export-nc",
        "btn-new-part",
        "crib-picker-modal",
        "crib-modal-list",
        "btn-crib-modal-used",
        "mach-stock-min-note",
        "mach-stock-error",
        "standalone-setup-sheet",
        "standalone-compare-page",
        "btn-open-compare-page",
        "btn-modal-open-compare",
        "example-resume-bar",
        "example-resume-link",
    ):
        assert f'id="{required_id}"' in html, f"Missing {required_id} in viewer/index.html"
    for removed_id in ("picker-existing-box", "picker-case-select", "btn-picker-open-case"):
        assert f'id="{removed_id}"' not in html, f"Unexpected {removed_id} in viewer/index.html"
    css = (viewer_dir / "styles.css").read_text(encoding="utf-8").lower()
    assert "html.setup-sheet-standalone" in css
    assert "html.compare-standalone" in css
    assert ":not(#export-nc-modal)" in css
    assert "expression(" not in css
    assert "javascript:" not in css


def test_loopback_server_security_headers_method_allowlist_and_traversal(
    tmp_path: Path, sample_test_bundle
) -> None:
    assert validate_loopback_host("127.0.0.1") == "127.0.0.1"
    assert validate_loopback_host("localhost") == "localhost"
    assert validate_loopback_host("::1") == "::1"
    for forbidden_host in ("0.0.0.0", "::", "192.168.1.5", "0.0.0.0:8000", "example.com"):
        with pytest.raises(ValueError):
            validate_loopback_host(forbidden_host)

    # Create a minimal synthetic run directory and export bundles
    run_dir = tmp_path / "mini_run"
    run_dir.mkdir()
    nom_t = float(sum(s.duration_s for s in sample_test_bundle.nominal_motion.segments))
    fake_exp2 = {
        "schema": "diffcam-pub-exp2-main/1",
        "tasks": [
            {
                "case_id": sample_test_bundle.case.case_id,
                "family": sample_test_bundle.case.family,
                "split": "test",
                "methods": {
                    m: [
                        {
                            "method": m,
                            "seed": 0,
                            "cycle_time_s": nom_t,
                            "cycle_time_reduction_pct": 0.0,
                            "peak_mrr_mm3_s": 42.0,
                            "air_fraction": 0.2,
                            "feasible": True,
                            "wall_time_s": 0.5,
                            "best_theta": None,
                        }
                    ]
                    for m in ("Nominal-CAM", "STE-Continuation-Adam", "DiffPolicy-SHAC")
                },
            }
        ],
    }
    (run_dir / "exp2_main_benchmark.json").write_text(json.dumps(fake_exp2), encoding="utf-8")
    export_all_simulator_bundles(run_dir, use_camotics_docker=False)

    srv = SimulatorHTTPServer(
        ("127.0.0.1", 0),
        viewer_root=PROJECT_ROOT / "viewer",
        run_dir=run_dir,
    )
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)

        # 1. Valid GET / checks CSP and security headers
        conn.request("GET", "/")
        resp = conn.getresponse()
        body = resp.read()
        assert resp.status == 200
        assert b"DiffCAM Manufacture Simulator" in body
        csp = resp.getheader("Content-Security-Policy") or ""
        assert "default-src 'self'" in csp
        assert "unsafe-inline" not in csp
        assert "unsafe-eval" not in csp
        assert resp.getheader("X-Content-Type-Options") == "nosniff"
        assert resp.getheader("X-Frame-Options") == "DENY"
        assert resp.getheader("Cache-Control") == "no-store"

        # 1b. Valid GET /compare serves viewer shell with strict CSP and security headers
        conn.request("GET", "/compare")
        r_cmp = conn.getresponse()
        cmp_body = r_cmp.read()
        assert r_cmp.status == 200
        assert b"standalone-compare-page" in cmp_body
        cmp_csp = r_cmp.getheader("Content-Security-Policy") or ""
        assert "default-src 'self'" in cmp_csp
        assert "unsafe-inline" not in cmp_csp
        assert r_cmp.getheader("X-Content-Type-Options") == "nosniff"
        assert r_cmp.getheader("X-Frame-Options") == "DENY"

        # 2. Download .rustcnc sets attachment Content-Disposition
        cid = sample_test_bundle.case.case_id
        conn.request("GET", f"/downloads/rustcnc/{cid}.rustcnc")
        r_dl = conn.getresponse()
        dl_bytes = r_dl.read()
        assert r_dl.status == 200
        assert len(dl_bytes) > 1024
        assert f'filename="{cid}.rustcnc"' in (r_dl.getheader("Content-Disposition") or "")

        # 3. Non-GET/HEAD verbs rejected with 405 Method Not Allowed
        for verb in ("POST", "PUT", "DELETE", "TRACE"):
            conn.request(verb, "/data/manifest.json")
            r_m = conn.getresponse()
            _ = r_m.read()
            assert r_m.status == 405
            assert r_m.getheader("Allow") == "GET, HEAD"
        conn.request("POST", "/compare")
        r_cmp_post = conn.getresponse()
        _ = r_cmp_post.read()
        assert r_cmp_post.status == 405

        # 4. Path traversal probes rejected
        for probe in (
            "/../../etc/passwd",
            "/compare/../../etc/passwd",
            "/data/cases/..%2f..%2fexp2_main_benchmark.json",
            "/downloads/rustcnc/..\\secret.rustcnc",
        ):
            conn.request("GET", probe)
            r_p = conn.getresponse()
            _ = r_p.read()
            assert r_p.status in (400, 403, 404)

        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_compare_multi_op_safe_optimal_zero_overload() -> None:
    """Verify JS /compare evaluator delivers 0% mechanical overload in safe_optimal mode and catches nominal_cut overloads."""
    if shutil.which("node") is None:
        pytest.skip("node not available")
    app_js = PROJECT_ROOT / "viewer" / "app.js"

    # Multi-op synthetic case: Op1 light facing + Op2 roughing with one heavy full-slot corner
    base_segs = [
        {
            "id": 0, "kind": "line", "start": [0.0, 0.0, 0.0], "end": [80.0, 0.0, 0.0],
            "feed_mm_s": 20.0, "duration_s": 4.0, "length_mm": 80.0, "engaged": True, "engaged_fraction": 1.0,
            "removed_mm3": 100.0, "ap_mm": 1.0, "ae_mm": 8.0, "ae_pct": 63.0, "spindle_rpm": 5000.0,
            "tool_number": 1, "op_index": 1, "op_id": "s1_op1_facing", "op_kind": "facing",
        },
        {
            "id": 1, "kind": "line", "start": [80.0, 0.0, 0.0], "end": [120.0, 0.0, -5.0],
            "feed_mm_s": 20.0, "duration_s": 2.0, "length_mm": 40.0, "engaged": True, "engaged_fraction": 1.0,
            "removed_mm3": 300.0, "ap_mm": 5.0, "ae_mm": 1.5, "ae_pct": 23.6, "spindle_rpm": 5000.0,
            "tool_number": 2, "op_index": 2, "op_id": "s1_op2_rough", "op_kind": "levelset_rough",
        },
        {
            "id": 2, "kind": "line", "start": [120.0, 0.0, -5.0], "end": [128.0, 0.0, -5.0],
            "feed_mm_s": 20.0, "duration_s": 0.4, "length_mm": 8.0, "engaged": True, "engaged_fraction": 1.0,
            "removed_mm3": 254.0, "ap_mm": 5.0, "ae_mm": 6.35, "ae_pct": 100.0, "spindle_rpm": 5000.0,
            "tool_number": 2, "op_index": 2, "op_id": "s1_op2_rough", "op_kind": "levelset_rough",
        },
    ]
    case_doc = {
        "case_id": "multi_op_fair_test",
        "stock_material_id": "al_6061_t6",
        "nominal_doc_mm": 1.0,
        "nominal_woc_mm": 8.0,
        "rapid_mm_s": 150.0,
        "max_accel_mm_s2": 1500.0,
        "tool": {"tool_number": 1, "diameter_mm": 12.7, "flutes": 2, "flute_length_mm": 25.4, "stickout_mm": 35.0, "shank_diameter_mm": 12.7, "entity_type": "flat end mill"},
        "tools_table": {
            "1": {"tool_number": 1, "diameter_mm": 12.7, "flutes": 2, "flute_length_mm": 25.4, "stickout_mm": 35.0, "shank_diameter_mm": 12.7, "entity_type": "flat end mill", "max_rpm": 24000.0},
            "2": {"tool_number": 2, "diameter_mm": 6.35, "flutes": 2, "flute_length_mm": 14.3, "stickout_mm": 22.0, "shank_diameter_mm": 6.35, "entity_type": "flat end mill", "max_rpm": 24000.0},
        },
        "operations_table": [
            {"op_index": 1, "op_id": "s1_op1_facing", "op_kind": "facing", "tool_number": 1},
            {"op_index": 2, "op_id": "s1_op2_rough", "op_kind": "levelset_rough", "tool_number": 2},
        ],
        "variants": [
            {"id": "chipload_ste", "label": "DiffCAM", "plan": {"segments": base_segs}},
            {"id": "nominal_cam", "label": "Native CAM", "plan": {"segments": base_segs}},
        ],
    }
    js_code = """
    const m = require(process.argv[1]);
    const c = JSON.parse(process.argv[2]);
    const safe = m.computeDiffcamVsNaiveComparison(c, { nativeBaselineMode: "safe_optimal", optimizationGoal: "auto" });
    const nom = m.computeDiffcamVsNaiveComparison(c, { nativeBaselineMode: "nominal_cut", optimizationGoal: "auto" });
    console.log(JSON.stringify({ safe, nom }));
    """
    proc = subprocess.run(["node", "-e", js_code, str(app_js), json.dumps(case_doc)], check=True, capture_output=True, text=True)
    res = json.loads(proc.stdout)
    safe_cmp = res["safe"]
    nom_cmp = res["nom"]
    assert safe_cmp["naive"]["overLimitTimePct"] == pytest.approx(0.0, abs=1e-6)
    assert safe_cmp["diffcam"]["overLimitTimePct"] == pytest.approx(0.0, abs=1e-6)
    assert safe_cmp["diffcam"]["totalTimeS"] < safe_cmp["naive"]["totalTimeS"]
    assert nom_cmp["naive"]["peakDeflPct"] > 100.5
    assert nom_cmp["diffcam"]["overLimitTimePct"] == pytest.approx(0.0, abs=1e-6)


def test_evaluate_physics_endpoint_security_and_results(tmp_path: Path, sample_test_bundle) -> None:
    """Verify POST /api/evaluate-physics enforces method allowlist, CSRF, input validation, and 0% overload in safe_optimal mode."""
    run_dir = tmp_path / "phys_run"
    run_dir.mkdir()
    nom_t = float(sum(s.duration_s for s in sample_test_bundle.nominal_motion.segments))
    fake_exp2 = {
        "schema": "diffcam-pub-exp2-main/1",
        "tasks": [
            {
                "case_id": sample_test_bundle.case.case_id,
                "family": sample_test_bundle.case.family,
                "split": "test",
                "methods": {
                    m: [
                        {
                            "method": m, "seed": 0, "cycle_time_s": nom_t,
                            "cycle_time_reduction_pct": 0.0, "peak_mrr_mm3_s": 42.0,
                            "air_fraction": 0.2, "feasible": True, "wall_time_s": 0.5, "best_theta": None,
                        }
                    ]
                    for m in ("Nominal-CAM", "STE-Continuation-Adam", "DiffPolicy-SHAC")
                },
            }
        ],
    }
    (run_dir / "exp2_main_benchmark.json").write_text(json.dumps(fake_exp2), encoding="utf-8")
    export_all_simulator_bundles(run_dir, use_camotics_docker=False)

    srv = SimulatorHTTPServer(("127.0.0.1", 0), viewer_root=PROJECT_ROOT / "viewer", run_dir=run_dir)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)

        # 1. GET rejected with 405 Allow: POST
        conn.request("GET", "/api/evaluate-physics")
        r_get = conn.getresponse()
        _ = r_get.read()
        assert r_get.status == 405
        assert r_get.getheader("Allow") == "POST"

        # 2. POST without CSRF / session rejected with 403
        conn.request(
            "POST",
            "/api/evaluate-physics",
            body=json.dumps({"case_id": sample_test_bundle.case.case_id}),
            headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
        )
        r_nocsrf = conn.getresponse()
        _ = r_nocsrf.read()
        assert r_nocsrf.status == 403

        # Obtain valid session cookie & CSRF token
        conn.request("GET", "/api/session")
        r_sess = conn.getresponse()
        sess_doc = json.loads(r_sess.read())
        assert r_sess.status == 200
        cookie_hdr = r_sess.getheader("Set-Cookie") or ""
        sid_pair = cookie_hdr.split(";", 1)[0]
        csrf = sess_doc["csrf_token"]
        auth_headers = {
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{port}",
            "Cookie": sid_pair,
            "X-CSRF-Token": csrf,
        }

        # 3. Invalid case_id rejected with 400
        conn.request("POST", "/api/evaluate-physics", body=json.dumps({"case_id": "../bad"}), headers=auth_headers)
        r_bad = conn.getresponse()
        _ = r_bad.read()
        assert r_bad.status == 400

        # 4. Valid case_id returns 200, no-store, and 0% overload in safe_optimal mode
        conn.request(
            "POST",
            "/api/evaluate-physics",
            body=json.dumps({
                "case_id": sample_test_bundle.case.case_id,
                "native_mode": "safe_optimal",
                "optimization_goal": "auto",
            }),
            headers=auth_headers,
        )
        r_ok = conn.getresponse()
        ok_doc = json.loads(r_ok.read())
        assert r_ok.status == 200
        assert r_ok.getheader("Cache-Control") == "no-store"
        assert ok_doc["ok"] is True
        assert ok_doc["native"]["over_limit_time_pct"] == pytest.approx(0.0, abs=1e-6)
        assert ok_doc["diffcam"]["over_limit_time_pct"] == pytest.approx(0.0, abs=1e-6)
        assert ok_doc["diffcam"]["total_time_s"] > 0.0
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_preview_part_upload_step_and_validation(tmp_path: Path) -> None:
    """Verify POST /api/preview-part handles uploaded STEP payloads cleanly and rejects invalid CAD with HTTP 400."""
    step_path = PROJECT_ROOT.parent / "example_parts" / "Titan-M3.step"
    if not step_path.is_file():
        pytest.skip(f"Missing sample STEP fixture: {step_path}")

    run_dir = tmp_path / "preview_run"
    sim_dir = run_dir / "simulator_viewer"
    sim_dir.mkdir(parents=True)
    (sim_dir / "manifest.json").write_text(json.dumps({"cases": []}), encoding="utf-8")

    srv = SimulatorHTTPServer(("127.0.0.1", 0), viewer_root=PROJECT_ROOT / "viewer", run_dir=run_dir)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)

        conn.request("GET", "/api/session")
        r_sess = conn.getresponse()
        sess_doc = json.loads(r_sess.read())
        assert r_sess.status == 200
        cookie_hdr = r_sess.getheader("Set-Cookie") or ""
        sid_pair = cookie_hdr.split(";", 1)[0]
        auth_headers = {
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{port}",
            "Cookie": sid_pair,
            "X-CSRF-Token": sess_doc["csrf_token"],
        }

        # 1. Valid STEP upload returns 200 with auto stock & tool preview
        step_b64 = base64.b64encode(step_path.read_bytes()).decode("ascii")
        conn.request(
            "POST",
            "/api/preview-part",
            body=json.dumps({
                "source_mode": "upload",
                "filename": "Titan-M3.step",
                "cad_base64": step_b64,
                "unit_system": "inches",
            }),
            headers=auth_headers,
        )
        r_ok = conn.getresponse()
        ok_doc = json.loads(r_ok.read())
        assert r_ok.status == 200
        assert ok_doc["ok"] is True
        assert str(ok_doc["source_cad_id"]).startswith("cad-")
        assert ok_doc["filename"] == "Titan-M3.step"
        assert len(ok_doc["auto_stock_dims_mm"]) == 3
        assert len(ok_doc["used_tool_ids"]) > 0

        # 2. Invalid STEP content returns 400 JSON error (never drops the connection)
        bad_b64 = base64.b64encode(b"not a step file").decode("ascii")
        conn.request(
            "POST",
            "/api/preview-part",
            body=json.dumps({
                "source_mode": "upload",
                "filename": "bad.step",
                "cad_base64": bad_b64,
            }),
            headers=auth_headers,
        )
        r_bad = conn.getresponse()
        bad_doc = json.loads(r_bad.read())
        assert r_bad.status == 400
        assert "error" in bad_doc
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
