# SPDX-License-Identifier: MIT
"""End-to-end tests for DiffCAM -> RustCNC editable ``.sc`` export & shared SSOT bridges."""

from __future__ import annotations

import json
import struct
import subprocess
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

from cam.sc_export import (
    build_handoff_spec,
    export_sc_project,
    find_rustcnc_cli,
    narrow_id,
    try_rustcnc_diff_opt,
    try_rustcnc_plan_contour_finish,
)
from scripts.serve_simulator import SimulatorHTTPServer


def _make_sample_case_doc(case_id: str = "custom-test_part", *, has_freeform: bool = False) -> dict:
    # Includes Op1 G54 adaptive + multi-height contour (with floor + wall passes) + Op2 G55 flip
    contour_segs = [
        {
            "id": 20,
            "kind": "feed",
            "op_index": 2,
            "start": [-12.0, -8.0, -6.0],
            "end": [12.0, -8.0, -6.0],
            "feed_mm_s": 18.0,
            "feed_mm_min": 1080.0,
            "length_mm": 24.0,
        },
        {
            "id": 21,
            "kind": "feed",
            "op_index": 2,
            "start": [12.0, -8.0, -6.0],
            "end": [12.0, 8.0, -6.0],
            "feed_mm_s": 18.0,
            "feed_mm_min": 1080.0,
            "length_mm": 16.0,
        },
        {
            "id": 22,
            "kind": "arc",
            "op_index": 2,
            "start": [12.0, 8.0, -6.0],
            "end": [-12.0, 8.0, -6.0],
            "feed_mm_s": 18.0,
            "feed_mm_min": 1080.0,
            "length_mm": 37.7,
            "arc": {"center": [0.0, 8.0, -6.0], "plane": "XY", "direction": "CCW", "radius_mm": 12.0, "sweep_rad": 3.14159},
        },
        # Multi-height floor skim passes at Z = -12.0
        {
            "id": 23,
            "kind": "feed",
            "op_index": 2,
            "start": [-12.0, -8.0, -12.0],
            "end": [12.0, -8.0, -12.0],
            "feed_mm_s": 16.0,
            "feed_mm_min": 960.0,
            "length_mm": 24.0,
        },
        {
            "id": 24,
            "kind": "feed",
            "op_index": 2,
            "start": [12.0, -8.0, -12.0],
            "end": [12.0, 8.0, -12.0],
            "feed_mm_s": 16.0,
            "feed_mm_min": 960.0,
            "length_mm": 16.0,
        },
        {
            "id": 25,
            "kind": "feed",
            "op_index": 2,
            "start": [12.0, 8.0, -12.0],
            "end": [-12.0, 8.0, -12.0],
            "feed_mm_s": 16.0,
            "feed_mm_min": 960.0,
            "length_mm": 24.0,
        },
    ]
    return {
        "schema": "diffcam-viewer-case/4",
        "case_id": case_id,
        "part_title": "Test Bracket",
        "source_cad_id": case_id,
        "deletable": True,
        "stock_material_id": "al_6061_t6",
        "stock_min_mm": [-22.0, -16.0, -14.0],
        "stock_max_mm": [22.0, 16.0, 0.5],
        "nominal_doc_mm": 2.5,
        "nominal_woc_mm": 2.0,
        "machine_config": {"id": "haas_mini_mill_5000"},
        "cad_metadata": {
            "features_summary": "2 pockets, 3D B-spline regions" if has_freeform else "2 pockets",
            "part_bounds_mm": [[-20.0, -14.0, -12.0], [20.0, 14.0, 0.0]],
            "part_to_g54_transform": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            "feature_hints": {
                "pockets": [{"xy_bounds": [[-14.0, -10.0], [14.0, 10.0]], "floor_z_mm": -6.0}],
                "contour_bottom_z_mm": -12.0,
                "holes": [[[0.0, 0.0], 3.0, 12.0]],
                "has_freeform": has_freeform,
            },
        },
        "tools_table": {
            "1": {
                "tool_number": 1,
                "entity_type": "flat end mill",
                "diameter_mm": 6.35,
                "corner_radius_mm": 0.0,
                "flute_length_mm": 19.05,
                "holder_bottom_mm": 25.0,
                "spindle_rpm": 8000.0,
                "feed_mm_min": 1200.0,
            }
        },
        "operations_table": [
            {
                "op_index": 1,
                "op_id": "pocket_rough",
                "op_kind": "pocket_rough",
                "setup_index": 1,
                "work_offset": "G54",
                "tool_number": 1,
                "spindle_rpm": 8000.0,
                "base_feed_mm_s": 20.0,
                "doc_mm": 2.5,
                "woc_mm": 2.0,
                "strategy": "adaptive2d",
                "naive_cycle_s": 12.0,
                "opt_cycle_s": 9.5,
            },
            {
                "op_index": 2,
                "op_id": "contour_finish",
                "op_kind": "contour_finish",
                "setup_index": 2,
                "work_offset": "G55",
                "tool_number": 1,
                "spindle_rpm": 9000.0,
                "base_feed_mm_s": 18.0,
                "doc_mm": 6.0,
                "woc_mm": 0.254,
                "strategy": "contour_finish",
                "naive_cycle_s": 8.0,
                "opt_cycle_s": 6.8,
            },
        ],
        "variants": [
            {
                "id": "chipload_ste",
                "metrics": {"cycle_time_s": 16.3, "nominal_cycle_time_s": 20.0, "cycle_time_reduction_pct": 18.5, "air_fraction": 0.12, "feasible": True},
                "plan": {
                    "max_xy_shift_mm": 0.65,
                    "segments": [
                        {"id": 1, "kind": "rapid", "op_index": 1, "start": [0.0, 0.0, 5.0], "end": [-8.0, 0.0, 5.0], "feed_mm_s": 100.0},
                        {"id": 2, "kind": "feed", "op_index": 1, "start": [-8.0, 0.0, 5.0], "end": [-8.0, 0.0, -3.0], "feed_mm_s": 8.0, "feed_mm_min": 480.0},
                        {"id": 3, "kind": "feed", "op_index": 1, "start": [-8.0, 0.0, -3.0], "end": [8.0, 0.0, -3.0], "feed_mm_s": 22.0, "feed_mm_min": 1320.0},
                        *contour_segs,
                    ],
                },
            }
        ],
        "has_soft_jaw_fixture": True,
        "soft_jaw_case_id": f"{case_id}__softjaws",
        "sc_download_url": f"/downloads/sc/{case_id}.sc",
        "haas_nc_url": f"/downloads/haas/O02001_{case_id}.nc",
    }


def _make_soft_jaw_doc(parent_id: str) -> dict:
    return {
        "schema": "diffcam-viewer-case/4",
        "case_id": f"{parent_id}__softjaws",
        "is_soft_jaw_fixture": True,
        "stock_material_id": "al_6061_t6",
        "stock_min_mm": [-76.0, -25.0, -25.0],
        "stock_max_mm": [76.0, 25.0, 0.0],
        "tools_table": _make_sample_case_doc(parent_id)["tools_table"],
        "operations_table": [
            {
                "op_index": 1,
                "op_id": "sj_pocket",
                "op_kind": "pocket_rough",
                "setup_index": 1,
                "work_offset": "G56",
                "tool_number": 1,
                "spindle_rpm": 8500.0,
                "base_feed_mm_s": 16.0,
                "doc_mm": 2.0,
                "woc_mm": 2.0,
                "strategy": "pocket2d",
            }
        ],
        "variants": [
            {
                "id": "chipload_ste",
                "metrics": {"cycle_time_s": 12.0, "nominal_cycle_time_s": 14.0, "cycle_time_reduction_pct": 14.3, "air_fraction": 0.1, "feasible": True},
                "plan": {
                    "segments": [
                        {"id": 1, "kind": "feed", "op_index": 1, "start": [-15.0, 0.0, -2.0], "end": [15.0, 0.0, -2.0], "feed_mm_s": 16.0, "feed_mm_min": 960.0}
                    ]
                },
            }
        ],
    }


def _write_minimal_stl(path: Path) -> None:
    # 12 triangles forming a box [-10,10]^2 x [-5,0]
    p0 = (-10.0, -10.0, -5.0)
    p1 = (10.0, -10.0, -5.0)
    p2 = (10.0, 10.0, -5.0)
    p3 = (-10.0, 10.0, -5.0)
    p4 = (-10.0, -10.0, 0.0)
    p5 = (10.0, -10.0, 0.0)
    p6 = (10.0, 10.0, 0.0)
    p7 = (-10.0, 10.0, 0.0)
    tris = [
        (p0, p2, p1), (p0, p3, p2),
        (p4, p5, p6), (p4, p6, p7),
        (p0, p1, p5), (p0, p5, p4),
        (p2, p3, p7), (p2, p7, p6),
        (p0, p4, p7), (p0, p7, p3),
        (p1, p2, p6), (p1, p6, p5),
    ]
    buf = bytearray(b"minimal box".ljust(80, b" "))
    buf.extend(struct.pack("<I", len(tris)))
    for a, b, c in tris:
        buf.extend(struct.pack("<3f3f3f3fH", 0.0, 0.0, 1.0, *a, *b, *c, 0))
    path.write_bytes(bytes(buf))


def _assert_valid_sc_archive(sc_path: Path, *, expected_setups: int, min_ops: int) -> None:
    assert sc_path.is_file()
    with zipfile.ZipFile(sc_path, "r") as zf:
        names = set(zf.namelist())
        assert "container.json" in names
        assert "document.json" in names
        assert "cam.json" in names
        assert "cam/tools.json" in names
        assert "cam/view.json" in names
        assert "cache/cam/manifest.json" in names
        assert any(n.startswith("cache/cam/") and n.endswith(".toolpath") for n in names)

        container = json.loads(zf.read("container.json").decode("utf-8"))
        assert "generator" not in container
        assert container["format"] == "rustcnc-container/1"

        doc = json.loads(zf.read("document.json").decode("utf-8"))
        assert "io.diffcam" in (doc.get("metadata") or {})

        cam = json.loads(zf.read("cam.json").decode("utf-8"))
        assert len(cam["setups"]) == expected_setups
        total_ops = sum(len(s["operations"]) for s in cam["setups"])
        assert total_ops >= min_ops
        assert all(op["strategy"] == op["strategy"].lower() for s in cam["setups"] for op in s["operations"])


def test_handoff_splits_3d_contour_finish_vs_prismatic() -> None:
    spec_prismatic = build_handoff_spec(_make_sample_case_doc(has_freeform=False))
    strats_p = [op["strategy"] for op in spec_prismatic["operations"]]
    assert "contour2d" in strats_p
    assert "horizontal" not in strats_p

    spec_3d = build_handoff_spec(_make_sample_case_doc(has_freeform=True))
    strats_3d = [op["strategy"] for op in spec_3d["operations"]]
    assert "horizontal" in strats_3d
    assert "contour3d" in strats_3d


def test_export_sc_python_fallback_stl_and_soft_jaws(tmp_path: Path) -> None:
    stl_path = tmp_path / "part.stl"
    _write_minimal_stl(stl_path)
    case_doc = _make_sample_case_doc()
    sj_doc = _make_soft_jaw_doc(case_doc["case_id"])

    out_main = tmp_path / "part.sc"
    export_sc_project(
        case_doc,
        out_main,
        variant_id="chipload_ste",
        include_soft_jaws=True,
        target_stl_path=stl_path,
        soft_jaw_doc=sj_doc,
        allow_cli=False,
    )
    _assert_valid_sc_archive(out_main, expected_setups=3, min_ops=3)

    with zipfile.ZipFile(out_main, "r") as zf:
        cam = json.loads(zf.read("cam.json").decode("utf-8"))
        s2 = cam["setups"][1]
        assert s2["uses_previous_setup"] is True
        assert s2["wcs"]["axis_z"]["direction"] == [0.0, 0.0, -1.0]
        assert cam["setups"][2]["program"]["work_offset"] == 3
        tp_names = [n for n in zf.namelist() if n.endswith(".toolpath")]
        arcs = [
            rec["Move"]["arc"]
            for n in tp_names
            for rec in json.loads(zf.read(n).decode("utf-8"))["records"]
            if "Move" in rec and rec["Move"].get("arc") is not None
        ]
        assert len(arcs) >= 1

    # Also verify fallback standalone soft-jaw export works cleanly.
    out_sj = tmp_path / "part__softjaws.sc"
    export_sc_project(sj_doc, out_sj, allow_cli=False)
    _assert_valid_sc_archive(out_sj, expected_setups=1, min_ops=1)

    # Also verify Python-fallback `.sc` opens via rustcnc-cli eval when binary exists.
    cli = find_rustcnc_cli()
    if cli is not None:
        proc = subprocess.run([str(cli), "eval", str(out_main)], capture_output=True, text=True, timeout=30, check=False)
        assert proc.returncode == 0, proc.stderr


def test_rustcnc_cli_pack_sc_diff_opt_and_contour_finish(tmp_path: Path) -> None:
    cli = find_rustcnc_cli()
    if cli is None:
        pytest.skip("rustcnc-cli binary not built")

    cf_resp = try_rustcnc_plan_contour_finish(
        {
            "machine_preset_id": "haas_mini_mill_5000",
            "material_id": "al_6061_t6",
            "tool_diameter_mm": 6.35,
            "tool_flute_length_mm": 19.05,
            "tool_stickout_mm": 25.0,
            "tool_flutes": 3,
            "wall_height_mm": 10.0,
            "wall_woc_mm": 0.254,
            "is_vertical_wall": True,
        }
    )
    assert cf_resp is not None
    assert cf_resp["num_passes"] == 1

    do_resp = try_rustcnc_diff_opt(
        {
            "stock_min_mm": [-20.0, -20.0, -10.0],
            "stock_max_mm": [20.0, 20.0, 0.0],
            "tool_diameter_mm": 6.35,
            "tool_flute_length_mm": 19.05,
            "tool_corner_radius_mm": 0.0,
            "tool_flutes": 3,
            "spindle_rpm": 8000.0,
            "nominal_feed_mm_min": 1200.0,
            "moves": [
                {"class": "rapid", "start": [0.0, 0.0, 5.0], "end": [-8.0, 0.0, 5.0], "pass": 1},
                {"class": "cutting", "start": [-8.0, 0.0, -3.0], "end": [8.0, 0.0, -3.0], "feed_mm_min": 1200.0, "pass": 1},
            ],
        }
    )
    assert do_resp is not None
    assert do_resp["report"]["verified_safe"] is True

    stl_path = tmp_path / "part.stl"
    _write_minimal_stl(stl_path)
    case_doc = _make_sample_case_doc(has_freeform=True)
    sj_doc = _make_soft_jaw_doc(case_doc["case_id"])
    out_sc = tmp_path / "cli_packed.sc"

    export_sc_project(
        case_doc,
        out_sc,
        variant_id="chipload_ste",
        include_soft_jaws=True,
        target_stl_path=stl_path,
        soft_jaw_doc=sj_doc,
        allow_cli=True,
    )
    _assert_valid_sc_archive(out_sc, expected_setups=3, min_ops=4)
    with zipfile.ZipFile(out_sc, "r") as zf:
        cam = json.loads(zf.read("cam.json").decode("utf-8"))
        manifest = json.loads(zf.read("cache/cam/manifest.json").decode("utf-8"))
        assert len(manifest["entries"]) >= 3
        first_op = cam["setups"][0]["operations"][0]
        assert first_op["diff_opt"]["enabled"] is True
        expected_tp_prefix = f"cache/cam/{narrow_id(__import__('uuid').UUID(first_op['id']))}."
        assert any(n.startswith(expected_tp_prefix) for n in zf.namelist())

    proc = subprocess.run([str(cli), "eval", str(out_sc)], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr


def test_serve_simulator_sc_download_route_and_traversal_guard(tmp_path: Path) -> None:
    viewer_root = tmp_path / "viewer"
    viewer_root.mkdir()
    (viewer_root / "index.html").write_text("<html></html>", encoding="utf-8")

    run_dir = tmp_path / "run"
    cases_dir = run_dir / "simulator_viewer" / "cases"
    meshes_dir = run_dir / "simulator_viewer" / "meshes"
    cases_dir.mkdir(parents=True)
    meshes_dir.mkdir(parents=True)
    (run_dir / "simulator_viewer" / "manifest.json").write_text('{"cases":[]}', encoding="utf-8")

    cid = "custom-srv_part"
    case_doc = _make_sample_case_doc(cid)
    sj_doc = _make_soft_jaw_doc(cid)
    (cases_dir / f"{cid}.json").write_text(json.dumps(case_doc), encoding="utf-8")
    (cases_dir / f"{cid}__softjaws.json").write_text(json.dumps(sj_doc), encoding="utf-8")
    _write_minimal_stl(meshes_dir / f"{cid}_target.stl")
    _write_minimal_stl(meshes_dir / f"{cid}__softjaws_target.stl")

    srv = SimulatorHTTPServer(("127.0.0.1", 0), viewer_root, run_dir)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/downloads/sc/{cid}.sc?variant=chipload_ste&include_soft_jaws=1"
        with urllib.request.urlopen(url, timeout=30) as resp:
            assert resp.status == 200
            cd = resp.headers.get("Content-Disposition") or ""
            assert "attachment" in cd
            data = resp.read()
        downloaded = tmp_path / "dl.sc"
        downloaded.write_bytes(data)
        _assert_valid_sc_archive(downloaded, expected_setups=3, min_ops=3)

        head_req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head_req, timeout=10) as head_resp:
            assert head_resp.status == 200
            assert int(head_resp.headers.get("Content-Length") or 0) == len(data)

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/downloads/sc/../../secret.sc", timeout=5)
        assert exc_info.value.code in (400, 403, 404)
    finally:
        srv.shutdown()
        srv.server_close()
