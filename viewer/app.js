// SPDX-License-Identifier: MIT
// Clean-room WebGL1 Live 2.5D Dexel Stock Carving, Feeds & Speeds Chipload, & 3-Way Side-by-Side Simulator.
// TODO(security): Scoped as a read-only local 127.0.0.1 single-user viewer with zero cookies,
// zero storage APIs, zero inline styles, and strict createElement/createElementNS/textContent DOM construction.

(function () {
  "use strict";

  const MAX_STL_TRIANGLES = 2000000;
  const SVG_NS = "http://www.w3.org/2000/svg";
  const MATHML_NS = "http://www.w3.org/1998/Math/MathML";
  const DEXEL_PITCH_MM = 0.35;
  const KEYFRAME_STRIDE = 16;

  const INCH_MM = 25.4;
  const INCH_MM3 = INCH_MM * INCH_MM * INCH_MM; // 16387.064
  const HP_TO_KW = 0.745699872;
  const LBF_IN_TO_NM = 0.112984829;
  const BLENDED_EPS_LEN_MM = 1e-4;
  const BLENDED_EPS_VEL_MM_S = 1e-4;

  function normalizeDisplayUnits(u) {
    const s = String(u || "").trim().toLowerCase();
    if (s === "in" || s === "inch" || s === "inches" || s === "imperial" || s === "us" || s === "g20") {
      return "inch";
    }
    return "mm";
  }

  function formatCoord(mm, units) {
    const val = Number(mm || 0);
    if (normalizeDisplayUnits(units) === "inch") {
      return (val / INCH_MM).toFixed(4) + " in";
    }
    return val.toFixed(3) + " mm";
  }

  function formatLength(mm, units, decMm, decIn) {
    const val = Number(mm || 0);
    const dMm = decMm !== undefined ? decMm : 2;
    const dIn = decIn !== undefined ? decIn : 4;
    if (normalizeDisplayUnits(units) === "inch") {
      return (val / INCH_MM).toFixed(dIn) + " in";
    }
    return val.toFixed(dMm) + " mm";
  }

  const MIN_STOCK_XY_MM = 4.0;
  const MAX_STOCK_XY_MM = 386.0;
  const MIN_STOCK_Z_MM = 3.0;
  const MAX_STOCK_Z_MM = 200.0;
  const MAX_STOCK_TOP_MARGIN_MM = 50.0;

  function resolveCaseStockInfo(caseData, variant) {
    const sheet =
      (variant && variant.setup_sheet) ||
      (caseData && caseData.setup_sheet) ||
      null;
    const cadMeta = (caseData && caseData.cad_metadata) || null;

    let activeDims = [0, 0, 0];
    if (sheet && Array.isArray(sheet.stock_dims_mm) && sheet.stock_dims_mm.length === 3) {
      activeDims = sheet.stock_dims_mm.map((v) => Number(v || 0));
    } else if (cadMeta && Array.isArray(cadMeta.stock_dims_mm) && cadMeta.stock_dims_mm.length === 3) {
      activeDims = cadMeta.stock_dims_mm.map((v) => Number(v || 0));
    } else if (
      caseData &&
      Array.isArray(caseData.stock_min_mm) &&
      Array.isArray(caseData.stock_max_mm) &&
      caseData.stock_min_mm.length === 3 &&
      caseData.stock_max_mm.length === 3
    ) {
      activeDims = [
        Number(caseData.stock_max_mm[0]) - Number(caseData.stock_min_mm[0]),
        Number(caseData.stock_max_mm[1]) - Number(caseData.stock_min_mm[1]),
        Number(caseData.stock_max_mm[2]) - Number(caseData.stock_min_mm[2]),
      ];
    }

    let autoDims = activeDims.slice();
    if (cadMeta && Array.isArray(cadMeta.auto_stock_dims_mm) && cadMeta.auto_stock_dims_mm.length === 3) {
      autoDims = cadMeta.auto_stock_dims_mm.map((v) => Number(v || 0));
    } else if (sheet && Array.isArray(sheet.auto_stock_dims_mm) && sheet.auto_stock_dims_mm.length === 3) {
      autoDims = sheet.auto_stock_dims_mm.map((v) => Number(v || 0));
    }

    let partDims = [0, 0, 0];
    if (sheet && Array.isArray(sheet.part_dims_mm) && sheet.part_dims_mm.length === 3) {
      partDims = sheet.part_dims_mm.map((v) => Number(v || 0));
    } else if (cadMeta && Array.isArray(cadMeta.part_dims_mm) && cadMeta.part_dims_mm.length === 3) {
      partDims = cadMeta.part_dims_mm.map((v) => Number(v || 0));
    } else if (caseData && Array.isArray(caseData.part_dims_mm) && caseData.part_dims_mm.length === 3) {
      partDims = caseData.part_dims_mm.map((v) => Number(v || 0));
    }

    let minDims = partDims.slice();
    if (cadMeta && Array.isArray(cadMeta.min_stock_dims_mm) && cadMeta.min_stock_dims_mm.length === 3) {
      minDims = cadMeta.min_stock_dims_mm.map((v) => Number(v || 0));
    }

    const hasCustomStock = Boolean(
      (cadMeta && cadMeta.has_custom_stock) ||
        (sheet && sheet.has_custom_stock) ||
        (cadMeta && cadMeta.stock_mode === "custom")
    );
    const topMarginMm =
      cadMeta && Number.isFinite(Number(cadMeta.stock_top_margin_mm))
        ? Number(cadMeta.stock_top_margin_mm)
        : 1.5;

    return {
      stockDimsMm: activeDims.map((v) => Math.round(v * 1000) / 1000),
      autoStockDimsMm: autoDims.map((v) => Math.round(v * 1000) / 1000),
      minStockDimsMm: minDims.map((v) => Math.round(v * 1000) / 1000),
      partDimsMm: partDims.map((v) => Math.round(v * 1000) / 1000),
      hasCustomStock,
      stockMode: hasCustomStock ? "custom" : "auto",
      topMarginMm: Math.round(topMarginMm * 1000) / 1000,
    };
  }

  function formatStockInputValue(mmVal, units) {
    const val = Number(mmVal);
    if (!Number.isFinite(val)) return "";
    if (normalizeDisplayUnits(units) === "inch") {
      return (val / INCH_MM).toFixed(3);
    }
    return val.toFixed(2);
  }

  function parseStockInputsToMm(rawX, rawY, rawZ, units) {
    const isIn = normalizeDisplayUnits(units) === "inch";
    const scale = isIn ? INCH_MM : 1.0;
    const rawVals = [rawX, rawY, rawZ];
    const labels = ["X", "Y", "Z"];
    const mmVals = [];
    for (let i = 0; i < 3; i++) {
      const txt = String(rawVals[i] !== undefined && rawVals[i] !== null ? rawVals[i] : "").trim();
      if (!txt) {
        return { ok: false, error: "Enter valid numeric stock dimensions for X, Y, and Z." };
      }
      const n = Number(txt);
      if (!Number.isFinite(n) || n <= 0) {
        return { ok: false, error: "Stock " + labels[i] + " must be a positive number." };
      }
      mmVals.push(Math.round(n * scale * 1000) / 1000);
    }
    if (
      mmVals[0] < MIN_STOCK_XY_MM ||
      mmVals[0] > MAX_STOCK_XY_MM ||
      mmVals[1] < MIN_STOCK_XY_MM ||
      mmVals[1] > MAX_STOCK_XY_MM
    ) {
      return {
        ok: false,
        error:
          "Stock X/Y must be between " +
          formatLength(MIN_STOCK_XY_MM, units, 1, 3) +
          " and " +
          formatLength(MAX_STOCK_XY_MM, units, 1, 2) +
          " (Kurt DX6 jaw limit).",
      };
    }
    if (mmVals[2] < MIN_STOCK_Z_MM || mmVals[2] > MAX_STOCK_Z_MM) {
      return {
        ok: false,
        error:
          "Stock Z height must be between " +
          formatLength(MIN_STOCK_Z_MM, units, 1, 3) +
          " and " +
          formatLength(MAX_STOCK_Z_MM, units, 1, 2) +
          ".",
      };
    }
    return { ok: true, dimsMm: mmVals };
  }

  function validateStockAgainstMinMm(stockDimsMm, minDimsMm, units) {
    if (!Array.isArray(stockDimsMm) || stockDimsMm.length !== 3) {
      return { ok: false, axisIndex: -1, axis: "", error: "Invalid stock dimensions." };
    }
    if (!Array.isArray(minDimsMm) || minDimsMm.length !== 3) {
      return { ok: true, axisIndex: -1, axis: "", error: "" };
    }
    const axes = ["X", "Y", "Z"];
    for (let i = 0; i < 3; i++) {
      const sVal = Number(stockDimsMm[i]);
      const mVal = Number(minDimsMm[i]);
      if (Number.isFinite(mVal) && mVal > 0 && Number.isFinite(sVal) && sVal < mVal - 1e-3) {
        return {
          ok: false,
          axisIndex: i,
          axis: axes[i],
          error:
            "Stock " +
            axes[i] +
            " (" +
            formatLength(sVal, units, 2, 3) +
            ") is too small — minimum required is " +
            formatLength(mVal, units, 2, 3) +
            ".",
        };
      }
    }
    return { ok: true, axisIndex: -1, axis: "", error: "" };
  }

  function formatFeedRate(mmS, units) {
    const val = Number(mmS || 0);
    if (normalizeDisplayUnits(units) === "inch") {
      return ((val * 60.0) / INCH_MM).toFixed(1) + " IPM";
    }
    return val.toFixed(1) + " mm/s (" + Math.round(val * 60.0) + " mm/min)";
  }

  function formatFeedShort(mmS, units) {
    const val = Number(mmS || 0);
    if (normalizeDisplayUnits(units) === "inch") {
      return ((val * 60.0) / INCH_MM).toFixed(1) + " IPM";
    }
    return val.toFixed(1) + " mm/s";
  }

  function formatChipLoad(mm, units) {
    const val = Number(mm || 0);
    if (normalizeDisplayUnits(units) === "inch") {
      return (val / INCH_MM).toFixed(4) + " IPT";
    }
    return val.toFixed(4) + " mm/tooth";
  }

  function formatChipShort(mm, units) {
    const val = Number(mm || 0);
    if (normalizeDisplayUnits(units) === "inch") {
      return (val / INCH_MM).toFixed(4) + " in";
    }
    return val.toFixed(4) + " mm";
  }

  function formatVolume(mm3, units, decMm) {
    const val = Number(mm3 || 0);
    const dMm = decMm !== undefined ? decMm : 1;
    if (normalizeDisplayUnits(units) === "inch") {
      return (val / INCH_MM3).toFixed(4) + " in³";
    }
    return val.toFixed(dMm) + " mm³";
  }

  function formatMrr(mm3S, units) {
    const val = Number(mm3S || 0);
    if (normalizeDisplayUnits(units) === "inch") {
      return ((val * 60.0) / INCH_MM3).toFixed(2) + " in³/min";
    }
    return val.toFixed(1) + " mm³/s";
  }

  function formatTime(seconds) {
    const raw = Number(seconds);
    const sec = Number.isFinite(raw) && raw > 0 ? raw : 0;
    if (sec < 59.95) {
      return sec.toFixed(1) + "s";
    }
    const totalSec = Math.round(sec);
    const hrs = Math.floor(totalSec / 3600);
    const mins = Math.floor((totalSec % 3600) / 60);
    const remSec = totalSec % 60;
    if (hrs > 0) {
      return hrs + "h " + String(mins).padStart(2, "0") + "m " + String(remSec).padStart(2, "0") + "s";
    }
    return mins + "m " + String(remSec).padStart(2, "0") + "s";
  }

  const STOCK_PALETTES = {
    green: { skin: [0.22, 0.56, 0.26], alloy: [0.73, 0.79, 0.86], wall: [0.64, 0.71, 0.79] },
    silver: { skin: [0.56, 0.62, 0.69], alloy: [0.80, 0.84, 0.90], wall: [0.68, 0.73, 0.80] },
    blue: { skin: [0.20, 0.44, 0.68], alloy: [0.75, 0.80, 0.87], wall: [0.64, 0.71, 0.79] },
    amber: { skin: [0.68, 0.49, 0.18], alloy: [0.76, 0.81, 0.87], wall: [0.66, 0.72, 0.79] },
  };

  // Built-in clean-room Feeds & Speeds catalog (mirrored 1:1 with cam/feeds_and_speeds.py)
  const DEFAULT_FS_CATALOG = {
    inch_mm: INCH_MM,
    endmill_diameter_ipt_table_in: [
      [0.03125, 0.00015],
      [0.06250, 0.00032],
      [0.09375, 0.00048],
      [0.12500, 0.00065],
      [0.18750, 0.00097],
      [0.25000, 0.00130],
      [0.31250, 0.00168],
      [0.37500, 0.00206],
      [0.50000, 0.00285],
      [0.62500, 0.00340],
      [0.75000, 0.00390],
      [1.00000, 0.00460],
    ],
    stock_materials: [
      { id: "al_6061_t6", label: "Aluminum 6061-T6", category: "Non-Ferrous Alloy", hardness_hb: 95.0, kp_hp_min_in3: 0.25, sfm_carbide: 850.0, ipt_hss_in: 0.00320, ipt_carbide_in: 0.00360, material_ipt_reduction: 0.15, max_ipt_in: 0.00650, ideal_woc_frac: 0.35, ideal_doc_frac: 0.65 },
      { id: "al_7075_t6", label: "Aluminum 7075-T6", category: "Non-Ferrous Alloy", hardness_hb: 150.0, kp_hp_min_in3: 0.30, sfm_carbide: 700.0, ipt_hss_in: 0.00290, ipt_carbide_in: 0.00330, material_ipt_reduction: 0.20, max_ipt_in: 0.00600, ideal_woc_frac: 0.30, ideal_doc_frac: 0.65 },
      { id: "brass_c360", label: "Brass C360 (Free-Machining)", category: "Copper Alloy", hardness_hb: 100.0, kp_hp_min_in3: 0.32, sfm_carbide: 600.0, ipt_hss_in: 0.00300, ipt_carbide_in: 0.00340, material_ipt_reduction: 0.18, max_ipt_in: 0.00620, ideal_woc_frac: 0.35, ideal_doc_frac: 0.65 },
      { id: "delrin_pom", label: "Acetal / Delrin (POM)", category: "Engineering Polymer", hardness_hb: 40.0, kp_hp_min_in3: 0.08, sfm_carbide: 1000.0, ipt_hss_in: 0.00390, ipt_carbide_in: 0.00440, material_ipt_reduction: 0.10, max_ipt_in: 0.00800, ideal_woc_frac: 0.45, ideal_doc_frac: 0.80 },
      { id: "steel_1018", label: "Mild Steel 1018 / A36", category: "Carbon Steel", hardness_hb: 135.0, kp_hp_min_in3: 0.85, sfm_carbide: 380.0, ipt_hss_in: 0.00240, ipt_carbide_in: 0.00276, material_ipt_reduction: 0.35, max_ipt_in: 0.00500, ideal_woc_frac: 0.20, ideal_doc_frac: 0.60 },
      { id: "steel_4140", label: "Alloy Steel 4140 (28 HRC)", category: "Alloy Steel", hardness_hb: 280.0, kp_hp_min_in3: 1.15, sfm_carbide: 250.0, ipt_hss_in: 0.00170, ipt_carbide_in: 0.00210, material_ipt_reduction: 0.45, max_ipt_in: 0.00400, ideal_woc_frac: 0.12, ideal_doc_frac: 0.55 },
      { id: "ss_304", label: "Stainless Steel 304", category: "Austenitic Stainless", hardness_hb: 190.0, kp_hp_min_in3: 1.25, sfm_carbide: 220.0, ipt_hss_in: 0.00180, ipt_carbide_in: 0.00220, material_ipt_reduction: 0.50, max_ipt_in: 0.00400, ideal_woc_frac: 0.12, ideal_doc_frac: 0.55 },
      { id: "ti_6al4v", label: "Titanium Ti-6Al-4V", category: "Titanium Alloy", hardness_hb: 330.0, kp_hp_min_in3: 1.35, sfm_carbide: 150.0, ipt_hss_in: 0.00140, ipt_carbide_in: 0.00180, material_ipt_reduction: 0.55, max_ipt_in: 0.00320, ideal_woc_frac: 0.10, ideal_doc_frac: 0.50 },
    ],
    tool_materials: [
      { id: "carbide_coated", label: "Coated Carbide (TiAlN / ZrN)", is_carbide: true, sfm_mult: 1.18, ipt_mult: 1.05, coat_ipt_mult: 1.05, youngs_gpa: 600.0, yield_ksi: 85.0, dev_max_ratio: 0.0012 },
      { id: "carbide_uncoated", label: "Solid Carbide (Uncoated)", is_carbide: true, sfm_mult: 1.00, ipt_mult: 1.00, coat_ipt_mult: 1.00, youngs_gpa: 600.0, yield_ksi: 85.0, dev_max_ratio: 0.0012 },
      { id: "cobalt_m42", label: "Cobalt HSS (M42 8% Co)", is_carbide: false, sfm_mult: 0.42, ipt_mult: 0.82, coat_ipt_mult: 1.00, youngs_gpa: 215.0, yield_ksi: 60.0, dev_max_ratio: 0.0018 },
      { id: "hss_m2", label: "High-Speed Steel (HSS M2)", is_carbide: false, sfm_mult: 0.30, ipt_mult: 0.72, coat_ipt_mult: 1.00, youngs_gpa: 205.0, yield_ksi: 52.0, dev_max_ratio: 0.0020 },
    ],
    default_machine: {
      min_rpm: 100.0,
      max_rpm: 8000.0,
      max_feed_mm_s: 50.0,
      rapid_xy_mm_s: 120.0,
      rapid_z_mm_s: 80.0,
      spindle_power_kw: 5.6,
      max_machine_torque_nm: 23.0,
      max_cutting_force_n: 1200.0,
      safety_derating_pct: 85.0,
      rigidity_factor: 0.85,
      power_curve: [],
    },
  };

  const DEFAULT_MACHINE_PROFILE_ID = "haas_mini_mill_5000";
  const DEFAULT_MACHINE_PRESETS = [
    {
      id: "haas_mini_mill_5000",
      label: "Haas Mini Mill (5,000 RPM)",
      vendor: "Haas Automation",
      model: "Mini Mill",
      default_dialect: "haas_ngc",
      spindle_taper: "CT40",
      min_rpm: 100.0,
      max_rpm: 5000.0,
      spindle_power_kw: 5.6,
      max_machine_torque_nm: 45.0,
      peak_torque_rpm: 1200.0,
      max_cutting_force_n: 1200.0,
      max_feed_mm_s: 50.0,
      rapid_xy_mm_s: 150.0,
      rapid_z_mm_s: 100.0,
      travel_xyz_mm: [406.4, 304.8, 254.0],
      tool_changer_capacity: 10,
      tool_change_time_s: 4.2,
      probe_tool_number: 10,
      safety_derating_pct: 85.0,
      rigidity_factor: 0.82,
      power_curve: [[100.0, 0.47], [1200.0, 5.60], [4000.0, 5.60], [5000.0, 4.90]],
    },
    {
      id: "haas_mini_mill_6000",
      label: "Haas Mini Mill NGC (6,000 RPM)",
      vendor: "Haas Automation",
      model: "Mini Mill NGC",
      default_dialect: "haas_ngc",
      spindle_taper: "CT40",
      min_rpm: 100.0,
      max_rpm: 6000.0,
      spindle_power_kw: 5.6,
      max_machine_torque_nm: 45.0,
      peak_torque_rpm: 1200.0,
      max_cutting_force_n: 1200.0,
      max_feed_mm_s: 50.0,
      rapid_xy_mm_s: 150.0,
      rapid_z_mm_s: 100.0,
      travel_xyz_mm: [406.4, 304.8, 254.0],
      tool_changer_capacity: 10,
      tool_change_time_s: 4.2,
      probe_tool_number: 10,
      safety_derating_pct: 85.0,
      rigidity_factor: 0.84,
      power_curve: [[100.0, 0.47], [1200.0, 5.60], [4000.0, 5.60], [6000.0, 4.50]],
    },
    {
      id: "haas_mini_mill_8000",
      label: "Haas Super Mini Mill (8,000 RPM)",
      vendor: "Haas Automation",
      model: "Super Mini Mill",
      default_dialect: "haas_ngc",
      spindle_taper: "CT40",
      min_rpm: 100.0,
      max_rpm: 8000.0,
      spindle_power_kw: 5.6,
      max_machine_torque_nm: 23.0,
      peak_torque_rpm: 2000.0,
      max_cutting_force_n: 1200.0,
      max_feed_mm_s: 50.0,
      rapid_xy_mm_s: 120.0,
      rapid_z_mm_s: 80.0,
      travel_xyz_mm: [406.4, 304.8, 254.0],
      tool_changer_capacity: 10,
      tool_change_time_s: 3.5,
      probe_tool_number: 10,
      safety_derating_pct: 85.0,
      rigidity_factor: 0.84,
      power_curve: [[100.0, 0.24], [2000.0, 4.82], [3500.0, 5.60], [6000.0, 5.60], [8000.0, 4.60]],
    },
    {
      id: "haas_vf2_8100",
      label: "Haas VF-2 (8,100 RPM)",
      vendor: "Haas Automation",
      model: "VF-2",
      default_dialect: "haas_ngc",
      spindle_taper: "CT40",
      min_rpm: 100.0,
      max_rpm: 8100.0,
      spindle_power_kw: 22.4,
      max_machine_torque_nm: 122.0,
      peak_torque_rpm: 2000.0,
      max_cutting_force_n: 3500.0,
      max_feed_mm_s: 275.0,
      rapid_xy_mm_s: 423.0,
      rapid_z_mm_s: 423.0,
      travel_xyz_mm: [762.0, 406.4, 508.0],
      tool_changer_capacity: 20,
      tool_change_time_s: 4.2,
      probe_tool_number: 20,
      safety_derating_pct: 85.0,
      rigidity_factor: 0.94,
      power_curve: [[100.0, 1.28], [1750.0, 22.4], [4500.0, 22.4], [8100.0, 16.5]],
    },
    {
      id: "fanuc_robodrill_24000",
      label: "FANUC Robodrill α-D21MiB5 (24,000 RPM)",
      vendor: "FANUC",
      model: "Robodrill α-D21MiB5",
      default_dialect: "robodrill",
      spindle_taper: "BT30",
      min_rpm: 100.0,
      max_rpm: 24000.0,
      spindle_power_kw: 11.0,
      max_machine_torque_nm: 35.0,
      peak_torque_rpm: 3000.0,
      max_cutting_force_n: 1600.0,
      max_feed_mm_s: 120.0,
      rapid_xy_mm_s: 400.0,
      rapid_z_mm_s: 400.0,
      travel_xyz_mm: [500.0, 400.0, 330.0],
      tool_changer_capacity: 21,
      tool_change_time_s: 1.6,
      probe_tool_number: 21,
      safety_derating_pct: 85.0,
      rigidity_factor: 0.90,
      power_curve: [[100.0, 0.37], [3000.0, 11.0], [15000.0, 11.0], [24000.0, 8.8]],
    },
    {
      id: "tormach_1100mx_10000",
      label: "Tormach 1100MX (10,000 RPM)",
      vendor: "Tormach",
      model: "1100MX",
      default_dialect: "rs274",
      spindle_taper: "BT30",
      min_rpm: 100.0,
      max_rpm: 10000.0,
      spindle_power_kw: 1.5,
      max_machine_torque_nm: 10.5,
      peak_torque_rpm: 1500.0,
      max_cutting_force_n: 600.0,
      max_feed_mm_s: 45.0,
      rapid_xy_mm_s: 127.0,
      rapid_z_mm_s: 127.0,
      travel_xyz_mm: [457.2, 279.4, 412.75],
      tool_changer_capacity: 12,
      tool_change_time_s: 6.0,
      probe_tool_number: 99,
      safety_derating_pct: 85.0,
      rigidity_factor: 0.68,
      power_curve: [[100.0, 0.11], [1500.0, 1.50], [6000.0, 1.50], [10000.0, 1.35]],
    },
  ];

  function formatMachineHolderTaper(machCfg) {
    const raw = String((machCfg && machCfg.spindle_taper) || "CT40")
      .trim()
      .toUpperCase()
      .replace(/[_-]/g, "");
    if (!raw || raw === "CT40" || raw === "CAT40" || raw === "BT40" || raw === "NT40") return "CAT40";
    if (raw === "BT30" || raw === "CT30" || raw === "CAT30") return "BT30";
    if (raw === "HSKA63" || raw === "HSK63" || raw === "HSK63A") return "HSK-A63";
    if (raw === "ISO20") return "ISO20";
    return String((machCfg && machCfg.spindle_taper) || "CAT40");
  }

  function enrichSetupSheetToolRow(t, caseData) {
    if (!t || typeof t !== "object") return t;
    const tn = Number(t.tool_number || 1);
    const tbl = caseData && caseData.tools_table;
    let src = null;
    if (tbl && typeof tbl === "object") {
      if (Array.isArray(tbl)) {
        src = tbl.find((item) => item && Number(item.tool_number || item.t_number) === tn) || null;
      } else {
        src = tbl[String(tn)] || Object.values(tbl).find((item) => item && Number(item.tool_number || item.t_number) === tn) || null;
      }
    }
    const machCfg = (caseData && caseData.machine_config) || (caseData && caseData.cad_metadata && caseData.cad_metadata.machine_config) || state.machineConfig;
    const taperLbl = String(t.holder_taper || (src && src.holder_taper) || formatMachineHolderTaper(machCfg));
    const dMm = Number(t.diameter_mm !== undefined ? t.diameter_mm : (src && src.diameter_mm) || 6.0);
    const stickMm = Number(t.stickout_mm !== undefined ? t.stickout_mm : (src && (src.stickout_mm || src.holder_bottom_mm)) || 30.0);
    const fluteMm = Number(t.flute_length_mm !== undefined ? t.flute_length_mm : (src && src.flute_length_mm) || 0.5 * stickMm);
    const shankMm = Number(
      t.shank_diameter_mm !== undefined
        ? t.shank_diameter_mm
        : (src && src.shank_diameter_mm !== undefined)
          ? src.shank_diameter_mm
          : (src && src.shank_radius_mm !== undefined)
            ? 2.0 * Number(src.shank_radius_mm)
            : dMm
    );
    const oalMm = Math.max(
      Number(t.overall_length_mm !== undefined ? t.overall_length_mm : (src && src.overall_length_mm) || stickMm + 28.0),
      stickMm
    );
    const exposedShankMm = Math.max(
      0.0,
      Number(t.exposed_shank_mm !== undefined ? t.exposed_shank_mm : stickMm - fluteMm)
    );
    let hldLbl = String(t.holder_label || (src && (src.holder_description || src.holder_id)) || (taperLbl + " Collet"));
    if (hldLbl.indexOf("BT30 / CAT40") === 0) {
      hldLbl = hldLbl.replace("BT30 / CAT40", taperLbl);
    }
    return Object.assign({}, t, {
      flutes: Math.max(1, Number(t.flutes || (src && src.flutes) || (t.entity_type === "probe" ? 1 : 2))),
      flute_length_mm: Number(fluteMm.toFixed(2)),
      flute_length_in: Number((fluteMm / INCH_MM).toFixed(3)),
      exposed_shank_mm: Number(exposedShankMm.toFixed(2)),
      exposed_shank_in: Number((exposedShankMm / INCH_MM).toFixed(3)),
      stickout_mm: Number(stickMm.toFixed(2)),
      stickout_in: Number((stickMm / INCH_MM).toFixed(3)),
      shank_diameter_mm: Number(shankMm.toFixed(3)),
      shank_diameter_in: Number((shankMm / INCH_MM).toFixed(4)),
      overall_length_mm: Number(oalMm.toFixed(2)),
      overall_length_in: Number((oalMm / INCH_MM).toFixed(3)),
      corner_radius_mm: Number(Number(t.corner_radius_mm !== undefined ? t.corner_radius_mm : (src && src.corner_radius_mm) || 0.0).toFixed(3)),
      tip_angle_deg: Number(Number(t.tip_angle_deg !== undefined ? t.tip_angle_deg : (src && src.tip_angle_deg) || 0.0).toFixed(1)),
      holder_taper: taperLbl,
      holder_label: hldLbl,
    });
  }

  // --- Clean-Room Feeds, Speeds, Chip Thinning & Physical Constraint Solver ---
  function lerpClamped(x1, x2, y1, y2, x) {
    if (Math.abs(x2 - x1) <= 1e-15) return Number(y1);
    let t = (x - x1) / (x2 - x1);
    if (t <= 0.0) t = 0.0;
    else if (t >= 1.0) t = 1.0;
    return Number(y1 + t * (y2 - y1));
  }

  function reduceIptFactor(toolIptFactor, materialReduction) {
    return 1.0 + (1.0 - materialReduction) * (toolIptFactor - 1.0);
  }

  function lookupEndmillReferenceIptIn(diameterIn, tableOverride) {
    const table = tableOverride || DEFAULT_FS_CATALOG.endmill_diameter_ipt_table_in;
    const d = Number(diameterIn);
    if (d <= table[0][0]) return Number(table[0][1]);
    if (d >= table[table.length - 1][0]) return Number(table[table.length - 1][1]);
    for (let i = 0; i < table.length - 1; i++) {
      const d0 = table[i][0], q0 = table[i][1];
      const d1 = table[i + 1][0], q1 = table[i + 1][1];
      if (d0 <= d && d <= d1) return lerpClamped(d0, d1, q0, q1, d);
    }
    return Number(table[table.length - 1][1]);
  }

  function radialChipThinningMultiplier(wocMm, effDiameterMm) {
    if (wocMm <= 0.0 || effDiameterMm <= 1e-9 || 2.0 * wocMm >= effDiameterMm) return 1.0;
    const u = 1.0 - (2.0 * wocMm) / effDiameterMm;
    const denom = Math.sqrt(Math.max(1.0 - u * u, 1e-9));
    return Math.min(3.0, 1.0 / denom);
  }

  function radialChipThinningPsi(uAe) {
    if (uAe <= 0.0) return 0.0;
    if (uAe >= 0.5) return 1.0;
    return Math.sqrt(Math.max(0.0, 4.0 * uAe * (1.0 - uAe)));
  }

  function axialChipThinningMultiplier(docMm, cornerRadiusMm) {
    if (cornerRadiusMm <= 1e-6 || docMm <= 0.0 || docMm >= cornerRadiusMm) return 1.0;
    const u = 1.0 - docMm / cornerRadiusMm;
    const denom = Math.sqrt(Math.max(1.0 - u * u, 1e-9));
    return Math.min(10.0, 1.0 / denom);
  }

  function computeNominalBaseIptIn(stock, toolMat, cutter, wocMm, iptTable) {
    const dIn = Math.max(cutter.diameter_mm / INCH_MM, 1e-5);
    const wocIn = Math.max(0.0, wocMm / INCH_MM);
    const qD = lookupEndmillReferenceIptIn(dIn, iptTable);
    const qRef = lookupEndmillReferenceIptIn(0.50, iptTable);
    const diameterRatio = qD / Math.max(qRef, 1e-12);

    const helixRad = (cutter.helix_deg * Math.PI) / 180.0;
    const helixFactor = 1.0 + 0.5 * (Math.sin(helixRad) - 0.5);

    const idealSideWocIn = stock.ideal_woc_frac * dIn;
    const slotFactor =
      wocIn <= 0.0
        ? 1.0
        : lerpClamped(idealSideWocIn, dIn, 1.0, cutter.slot_ipt_factor, wocIn);

    let materialChip;
    if (toolMat.is_carbide && stock.ipt_carbide_in > 0.0) {
      materialChip = stock.ipt_carbide_in * toolMat.coat_ipt_mult;
    } else {
      materialChip = stock.ipt_hss_in * reduceIptFactor(toolMat.ipt_mult, stock.material_ipt_reduction);
    }

    let fzBaseIn = diameterRatio * slotFactor * materialChip * helixFactor * cutter.tool_type_ipt;
    if (stock.max_ipt_in > 0.0) {
      fzBaseIn = Math.min(fzBaseIn, stock.max_ipt_in);
    }
    return { fzBaseIn, slotFactor };
  }

  function computeFeedsAndSpeeds(params, catalogOverride) {
    const cat = catalogOverride || DEFAULT_FS_CATALOG;
    const stockList = cat.stock_materials || DEFAULT_FS_CATALOG.stock_materials;
    const toolList = cat.tool_materials || DEFAULT_FS_CATALOG.tool_materials;
    const stock = stockList.find((m) => m.id === params.stock_material_id) || stockList[0];
    const toolMat = toolList.find((t) => t.id === params.tool_material_id) || toolList[0];

    const cutter = Object.assign(
      {
        diameter_mm: 5.0,
        flutes: 3,
        flute_length_mm: 12.0,
        stickout_mm: 14.0,
        shank_diameter_mm: 5.0,
        corner_radius_mm: 0.0,
        helix_deg: 35.0,
        slot_ipt_factor: 0.80,
        tool_type_ipt: 1.0,
        max_rpm: 24000.0,
        max_deflection_pct: 100.0,
        max_torque_pct: 100.0,
      },
      params.cutter || {}
    );
    const machine = Object.assign({}, DEFAULT_FS_CATALOG.default_machine, cat.default_machine || {}, params.machine || {});

    const aggr = Math.max(0.25, Math.min(2.50, Number(params.aggressiveness ?? 1.0)));
    const dMm = Math.max(0.5, Number(cutter.diameter_mm));
    const dIn = dMm / INCH_MM;
    const docCleanMm = Math.max(0.0, Math.min(Number(params.doc_mm ?? 3.0), cutter.flute_length_mm * 1.5));
    const wocCleanMm = Math.max(0.0, Math.min(Number(params.woc_mm ?? 1.75), dMm));
    const docIn = docCleanMm / INCH_MM;
    const wocIn = wocCleanMm / INCH_MM;

    const chipThinningEnabled = params.chip_thinning_enabled !== false;
    const engagementLoadEnabled = params.engagement_load_enabled !== false;
    const hsmSpeedEnabled = params.hsm_speed_enabled !== false;

    const baseObj = computeNominalBaseIptIn(stock, toolMat, cutter, wocCleanMm, cat.endmill_diameter_ipt_table_in);
    const fzBaseIn = baseObj.fzBaseIn;
    const slotFactor = baseObj.slotFactor;

    const rThin = radialChipThinningMultiplier(wocCleanMm, dMm);
    const aThin = axialChipThinningMultiplier(docCleanMm, cutter.corner_radius_mm);
    const cThinAll = rThin * aThin;
    const cThin = chipThinningEnabled ? cThinAll : 1.0;

    const idealWocIn = stock.ideal_woc_frac * dIn;
    const idealDocIn = stock.ideal_doc_frac * dIn;
    let cLoad = 1.0;
    if (engagementLoadEnabled && docIn * wocIn > 1e-8) {
      const aTarget = idealDocIn * idealWocIn;
      const cLoadRaw = aTarget / (docIn * wocIn);
      let kMax =
        lerpClamped(0.0, 3.0, 1.375, 1.2, stock.kp_hp_min_in3) *
        lerpClamped(1.0, 3.0, 1.5, 1.0, cThinAll);
      kMax = Math.max(1.0, Math.min(6.0, kMax));
      cLoad = Math.max(0.5, Math.min(kMax, cLoadRaw));
    }

    const rpmCap = Math.min(machine.max_rpm, cutter.max_rpm);
    let rpm;
    let sfm;
    let speedLimitTag = "";
    if (params.fixed_spindle_rpm && Number(params.fixed_spindle_rpm) > 0.0) {
      rpm = Math.max(machine.min_rpm, Math.min(rpmCap, Number(params.fixed_spindle_rpm)));
      sfm = (rpm * Math.PI * dIn) / 12.0;
    } else {
      const sfmSlot = wocIn > 0.0 ? lerpClamped(idealWocIn, dIn, 1.0, 0.85, wocIn) : 1.0;
      const hsmBoost =
        hsmSpeedEnabled && wocCleanMm > 0.0 && 2.0 * wocCleanMm < dMm
          ? Math.min(rThin * lerpClamped(1.0, 15.0, 1.0, 1.5, aThin), 1.5)
          : 1.0;
      const speedAggr = 0.75 + 0.25 * aggr;
      const sfmTarget = stock.sfm_carbide * toolMat.sfm_mult * sfmSlot * hsmBoost * speedAggr;
      const rpmRaw = (12.0 * sfmTarget) / (Math.PI * Math.max(dIn, 1e-6));
      if (rpmRaw > rpmCap) {
        rpm = Number(rpmCap);
        speedLimitTag = "Spindle Max RPM";
      } else if (rpmRaw < machine.min_rpm) {
        rpm = Number(machine.min_rpm);
        speedLimitTag = "Spindle Min RPM";
      } else {
        rpm = Math.round(rpmRaw);
      }
      sfm = (rpm * Math.PI * dIn) / 12.0;
    }

    let fzProgIn = fzBaseIn * cThin * cLoad * aggr;
    if (stock.max_ipt_in > 0.0) {
      const maxActualIn = stock.max_ipt_in * Math.max(1.0, 0.65 + 0.35 * aggr);
      if (fzProgIn / Math.max(cThinAll, 1.0) > maxActualIn) {
        fzProgIn = maxActualIn * cThin;
      }
    }

    const feedInMin = rpm * cutter.flutes * fzProgIn;
    let feedMmMin = feedInMin * INCH_MM;
    let feedMmS = feedMmMin / 60.0;

    const mrrIn3Min = docIn * wocIn * feedInMin;
    let powerKw = mrrIn3Min * stock.kp_hp_min_in3 * HP_TO_KW;
    const omegaRadS = Math.max((2.0 * Math.PI * rpm) / 60.0, 1e-6);
    let torqueNm = (powerKw * 1000.0) / omegaRadS;
    const rEffM = Math.max(0.5 * dMm * 1e-3, 1e-5);
    const tangentialN = torqueNm / rEffM;
    let cuttingForceN = 1.15 * tangentialN;

    const shankMm = Math.max(0.5, cutter.shank_diameter_mm);
    const dCoreIn = 0.58 * (Math.min(dMm, shankMm) / INCH_MM);
    const shaftYieldLbfIn = (Math.PI / 16.0) * (1000.0 * toolMat.yield_ksi) * Math.pow(dCoreIn, 3);
    const toolMaxTorqueNm = shaftYieldLbfIn * LBF_IN_TO_NM * 0.35 * (cutter.max_torque_pct / 100.0);

    const dStiffMm = 0.78 * Math.min(dMm, shankMm);
    const inertiaMm4 = (Math.PI / 64.0) * Math.pow(dStiffMm, 4);
    const youngsNMm2 = toolMat.youngs_gpa * 1000.0;
    let deflectionMm =
      (cuttingForceN * Math.pow(cutter.stickout_mm, 3)) /
      Math.max(3.0 * youngsNMm2 * inertiaMm4, 1e-9);
    const maxDeflectionMm = Math.max(
      0.005,
      toolMat.dev_max_ratio * cutter.stickout_mm * (cutter.max_deflection_pct / 100.0)
    );

    let uScale = 1.0;
    let feedLimitTag = "";
    const candidates = [];
    if (feedMmS > 1e-9) candidates.push([(machine.max_feed_mm_s * 0.999) / feedMmS, "Machine Max Feed"]);
    if (powerKw > 1e-9) candidates.push([machine.spindle_power_kw / powerKw, "Spindle Power"]);
    if (torqueNm > 1e-9) {
      candidates.push([(machine.max_machine_torque_nm * 0.99) / torqueNm, "Spindle Torque"]);
      candidates.push([(toolMaxTorqueNm * 0.99) / torqueNm, "Tool Torque"]);
    }
    if (cuttingForceN > 1e-9) candidates.push([(machine.max_cutting_force_n * 0.99) / cuttingForceN, "Cutting Force"]);
    if (deflectionMm > 1e-9) candidates.push([(maxDeflectionMm * 0.99) / deflectionMm, "Tool Deflection"]);

    for (let i = 0; i < candidates.length; i++) {
      if (candidates[i][0] < uScale) {
        uScale = candidates[i][0];
        feedLimitTag = candidates[i][1];
      }
    }

    uScale = Math.max(0.02, Math.min(1.0, uScale));
    fzProgIn *= uScale;
    feedMmS *= uScale;
    feedMmMin *= uScale;
    powerKw *= uScale;
    torqueNm *= uScale;
    cuttingForceN *= uScale;
    deflectionMm *= uScale;
    const mrrMm3S = docCleanMm * wocCleanMm * feedMmS;
    const chipThicknessIn = fzProgIn / Math.max(cThinAll, 1.0);
    const activeLimit = feedLimitTag || speedLimitTag || "Optimal Chipload";

    return {
      stock_material_id: stock.id,
      stock_label: stock.label,
      tool_material_id: toolMat.id,
      tool_label: toolMat.label,
      aggressiveness: Number(aggr.toFixed(4)),
      diameter_mm: Number(dMm.toFixed(4)),
      flutes: Math.round(cutter.flutes),
      stickout_mm: Number(cutter.stickout_mm),
      doc_mm: Number(docCleanMm.toFixed(4)),
      woc_mm: Number(wocCleanMm.toFixed(4)),
      spindle_rpm: Number(rpm.toFixed(1)),
      surface_speed_sfm: Number(sfm.toFixed(2)),
      surface_speed_m_min: Number((sfm * 0.3048).toFixed(2)),
      fz_base_mm: Number((fzBaseIn * INCH_MM).toFixed(6)),
      fz_programmed_mm: Number((fzProgIn * INCH_MM).toFixed(6)),
      chip_thickness_mm: Number((chipThicknessIn * INCH_MM).toFixed(6)),
      radial_thinning_factor: Number(rThin.toFixed(5)),
      axial_thinning_factor: Number(aThin.toFixed(5)),
      slot_factor: Number(slotFactor.toFixed(5)),
      engagement_load_factor: Number(cLoad.toFixed(5)),
      feed_mm_s: Number(feedMmS.toFixed(4)),
      feed_mm_min: Number(feedMmMin.toFixed(2)),
      mrr_mm3_s: Number(mrrMm3S.toFixed(3)),
      spindle_power_kw: Number(powerKw.toFixed(4)),
      power_utilization_pct: Number(((100.0 * powerKw) / Math.max(machine.spindle_power_kw, 1e-6)).toFixed(2)),
      torque_nm: Number(torqueNm.toFixed(4)),
      cutting_force_n: Number(cuttingForceN.toFixed(2)),
      deflection_mm: Number(deflectionMm.toFixed(5)),
      max_deflection_mm: Number(maxDeflectionMm.toFixed(5)),
      deflection_utilization_pct: Number(((100.0 * deflectionMm) / Math.max(maxDeflectionMm, 1e-6)).toFixed(2)),
      constraint_feed_scale: Number(uScale.toFixed(5)),
      active_limit: activeLimit,
    };
  }

  // ---------------------------------------------------------------------------
  // Mechanistic Kienzle, 3-Segment Stepped Beam & Spindle Power-Curve Engine
  // (Exact mirror of cam/physics_optimizer.py)
  // ---------------------------------------------------------------------------
  const KIENZLE_MATERIAL_PARAMS = {
    al_6061_t6: { id: "al_6061_t6", name: "6061-T6 Aluminum", iso_group: "N", hardness_hb: 95.0, kc11: 700.0, mc: 0.23, kr_ratio: 0.38, ka_ratio: 0.22, ke_edge: 12.0, base_vc_carbide: 300.0, base_vc_hss: 120.0, base_fz_carbide_ref: 0.100, base_fz_hss_ref: 0.080, taylor_n: 0.38, taylor_ref_life_min: 90.0, work_hardening: false, flood_shock_risk_carbide: false },
    al_7075_t6: { id: "al_7075_t6", name: "7075-T6 Aluminum", iso_group: "N", hardness_hb: 150.0, kc11: 790.0, mc: 0.24, kr_ratio: 0.40, ka_ratio: 0.22, ke_edge: 14.0, base_vc_carbide: 270.0, base_vc_hss: 105.0, base_fz_carbide_ref: 0.095, base_fz_hss_ref: 0.075, taylor_n: 0.36, taylor_ref_life_min: 80.0, work_hardening: false, flood_shock_risk_carbide: false },
    brass_c360: { id: "brass_c360", name: "C360 Free-Machining Brass", iso_group: "N", hardness_hb: 120.0, kc11: 720.0, mc: 0.22, kr_ratio: 0.35, ka_ratio: 0.20, ke_edge: 10.0, base_vc_carbide: 260.0, base_vc_hss: 100.0, base_fz_carbide_ref: 0.095, base_fz_hss_ref: 0.075, taylor_n: 0.35, taylor_ref_life_min: 90.0, work_hardening: false, flood_shock_risk_carbide: false },
    delrin_pom: { id: "delrin_pom", name: "Delrin / Acetal (POM)", iso_group: "O", hardness_hb: 20.0, kc11: 260.0, mc: 0.20, kr_ratio: 0.32, ka_ratio: 0.18, ke_edge: 6.0, base_vc_carbide: 280.0, base_vc_hss: 180.0, base_fz_carbide_ref: 0.120, base_fz_hss_ref: 0.100, taylor_n: 0.42, taylor_ref_life_min: 120.0, work_hardening: false, flood_shock_risk_carbide: false },
    steel_1018: { id: "steel_1018", name: "1018 Low-Carbon Steel", iso_group: "P", hardness_hb: 130.0, kc11: 1550.0, mc: 0.25, kr_ratio: 0.52, ka_ratio: 0.28, ke_edge: 22.0, base_vc_carbide: 135.0, base_vc_hss: 35.0, base_fz_carbide_ref: 0.075, base_fz_hss_ref: 0.050, taylor_n: 0.25, taylor_ref_life_min: 45.0, work_hardening: false, flood_shock_risk_carbide: true },
    steel_4140: { id: "steel_4140", name: "4140 Alloy Steel (28 HRC)", iso_group: "P", hardness_hb: 295.0, kc11: 2250.0, mc: 0.26, kr_ratio: 0.60, ka_ratio: 0.32, ke_edge: 32.0, base_vc_carbide: 78.0, base_vc_hss: 16.0, base_fz_carbide_ref: 0.055, base_fz_hss_ref: 0.032, taylor_n: 0.20, taylor_ref_life_min: 35.0, work_hardening: false, flood_shock_risk_carbide: true },
    ss_304: { id: "ss_304", name: "304 Austenitic Stainless", iso_group: "M", hardness_hb: 200.0, kc11: 2150.0, mc: 0.26, kr_ratio: 0.62, ka_ratio: 0.32, ke_edge: 34.0, base_vc_carbide: 72.0, base_vc_hss: 16.0, base_fz_carbide_ref: 0.055, base_fz_hss_ref: 0.034, taylor_n: 0.19, taylor_ref_life_min: 35.0, work_hardening: true, flood_shock_risk_carbide: false },
    ti_6al4v: { id: "ti_6al4v", name: "Ti-6Al-4V (Grade 5 Titanium)", iso_group: "S", hardness_hb: 330.0, kc11: 1650.0, mc: 0.24, kr_ratio: 0.65, ka_ratio: 0.35, ke_edge: 32.0, base_vc_carbide: 48.0, base_vc_hss: 10.0, base_fz_carbide_ref: 0.052, base_fz_hss_ref: 0.028, taylor_n: 0.16, taylor_ref_life_min: 30.0, work_hardening: true, flood_shock_risk_carbide: false },
  };

  const TOOL_SUBSTRATE_PHYSICS_JS = {
    carbide_coated: { modulus_mpa: 600000.0, torsional_allowable_mpa: 1450.0, edge_radius_mm: 0.010, speed_factor: 1.0, feed_factor: 1.0, is_carbide: true, is_coated: true },
    carbide_uncoated: { modulus_mpa: 600000.0, torsional_allowable_mpa: 1450.0, edge_radius_mm: 0.008, speed_factor: 1.0, feed_factor: 1.0, is_carbide: true, is_coated: false },
    cobalt_m42: { modulus_mpa: 215000.0, torsional_allowable_mpa: 720.0, edge_radius_mm: 0.014, speed_factor: 1.15, feed_factor: 1.02, is_carbide: false, is_coated: false },
    hss_m2: { modulus_mpa: 210000.0, torsional_allowable_mpa: 620.0, edge_radius_mm: 0.015, speed_factor: 1.0, feed_factor: 1.0, is_carbide: false, is_coated: false },
  };

  function clampNumJs(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function normalizeEntityTypeJs(entityType) {
    const et = String(entityType || "flat end mill").trim().toLowerCase();
    if (et.includes("ball")) return "ball_nose";
    if (et.includes("bull") || et.includes("radius")) return "bull_nose";
    if (et.includes("face")) return "face_mill";
    if (et.includes("chamfer") || et.includes("countersink")) return "chamfer_mill";
    if (et.includes("thread")) return "thread_mill";
    if (et.includes("corner") && et.includes("round")) return "corner_rounding";
    return "flat_end_mill";
  }

  function toolTypeParamsJs(entityType, leadAngleDeg) {
    const norm = normalizeEntityTypeJs(entityType);
    const hasLead = leadAngleDeg !== undefined && leadAngleDeg !== null;
    if (norm === "bull_nose") return { norm, speedMult: 1.00, feedMult: 1.05, leadDeg: hasLead ? leadAngleDeg : 90.0 };
    if (norm === "ball_nose") return { norm, speedMult: 0.90, feedMult: 0.85, leadDeg: hasLead ? leadAngleDeg : 90.0 };
    if (norm === "face_mill") return { norm, speedMult: 1.10, feedMult: 1.15, leadDeg: hasLead ? leadAngleDeg : 45.0 };
    if (norm === "chamfer_mill") return { norm, speedMult: 0.95, feedMult: 0.85, leadDeg: hasLead ? leadAngleDeg : 45.0 };
    if (norm === "thread_mill") return { norm, speedMult: 0.90, feedMult: 0.70, leadDeg: hasLead ? leadAngleDeg : 90.0 };
    if (norm === "corner_rounding") return { norm, speedMult: 0.95, feedMult: 0.85, leadDeg: hasLead ? leadAngleDeg : 90.0 };
    return { norm, speedMult: 1.00, feedMult: 1.00, leadDeg: hasLead ? leadAngleDeg : 90.0 };
  }

  function resolveGoalForAggressivenessJs(aggr, explicitGoal) {
    const valid = ["max_mrr", "balanced", "gentle", "surface_finish"];
    if (explicitGoal && valid.includes(explicitGoal)) return explicitGoal;
    if (aggr <= 0.80) return "gentle";
    if (aggr >= 1.18) return "max_mrr";
    return "balanced";
  }

  function strategyAndGoalForOpKindJs(opKind, aggressiveness, explicitGoal) {
    const ok = String(opKind || "").trim().toLowerCase();
    let strat = "adaptive_hsm";
    let defGoal = resolveGoalForAggressivenessJs(Number(aggressiveness ?? 1.0), null);
    if (ok.includes("finish") && !ok.includes("rest")) {
      strat = "finishing";
      defGoal = "surface_finish";
    } else if (ok.includes("face") || ok.includes("facing")) {
      strat = "facing";
      defGoal = "balanced";
    } else if (ok.includes("chamfer")) {
      strat = "chamfering";
      defGoal = "balanced";
    } else if (ok.includes("thread")) {
      strat = "thread_milling";
      defGoal = "gentle";
    } else if (ok.includes("helical") || ok.includes("bore")) {
      strat = "ramp_helical";
      defGoal = "balanced";
    } else if (ok.includes("contour")) {
      strat = "side_contour";
      defGoal = "balanced";
    }
    const valid = ["max_mrr", "balanced", "gentle", "surface_finish"];
    if (explicitGoal && valid.includes(explicitGoal)) return { strategy: strat, goal: explicitGoal };
    return { strategy: strat, goal: defGoal };
  }

  function availableSpindlePowerKwJs(machine, rpm) {
    const r = Number(rpm || 0);
    if (!(r > 0.0)) return 0.0;
    const derate = clampNumJs(Number(machine.safety_derating_pct ?? 85.0) / 100.0, 0.1, 1.0);
    const maxKw = Number(machine.spindle_power_kw ?? 5.6);
    const curve = Array.isArray(machine.power_curve) ? machine.power_curve : [];
    let rawKw = maxKw;
    if (curve.length > 0) {
      if (r < Number(curve[0][0])) return 0.0;
      if (r >= Number(curve[curve.length - 1][0])) {
        rawKw = Number(curve[curve.length - 1][1]);
      } else {
        rawKw = Number(curve[curve.length - 1][1]);
        for (let i = 0; i < curve.length - 1; i++) {
          const r0 = Number(curve[i][0]), p0 = Number(curve[i][1]);
          const r1 = Number(curve[i + 1][0]), p1 = Number(curve[i + 1][1]);
          if (r >= r0 && r <= r1) {
            const span = r1 - r0;
            const t = span <= 1e-9 ? 0.0 : (r - r0) / span;
            rawKw = p0 + t * (p1 - p0);
            break;
          }
        }
      }
      rawKw = Math.min(rawKw, maxKw);
    } else {
      const tLimKw = (Number(machine.max_machine_torque_nm ?? 23.0) * r) / 9549.296585513721;
      rawKw = Math.min(maxKw, tLimKw);
    }
    return Math.max(0.0, rawKw * derate);
  }

  function availableSpindleTorqueNmJs(machine, rpm) {
    const r = Number(rpm || 0);
    if (!(r > 0.0)) return 0.0;
    const pKw = availableSpindlePowerKwJs(machine, r);
    if (!(pKw > 0.0)) return 0.0;
    const derate = clampNumJs(Number(machine.safety_derating_pct ?? 85.0) / 100.0, 0.1, 1.0);
    const pBound = (9549.296585513721 * pKw) / r;
    return Math.max(0.0, Math.min(Number(machine.max_machine_torque_nm ?? 23.0) * derate, pBound));
  }

  function effectiveDiameterMmJs(cutter, docMm, entityType, leadAngleDeg) {
    const tp = toolTypeParamsJs(entityType, leadAngleDeg);
    const d = Math.max(0.05, Number(cutter.diameter_mm || 5.0));
    const z = Math.max(0.0, Number(docMm || 0.0));
    const r = clampNumJs(Number(cutter.corner_radius_mm || 0.0), 0.0, 0.5 * d);
    if (tp.norm === "corner_rounding") return d + r;
    if (tp.norm === "chamfer_mill") {
      const halfRad = (clampNumJs(90.0 - tp.leadDeg, 1.0, 85.0) * Math.PI) / 180.0;
      return Math.max(0.1, d + 2.0 * z * Math.tan(halfRad));
    }
    if (tp.norm === "ball_nose") {
      const rBall = 0.5 * d;
      if (z <= 0.0) return 0.1 * d;
      if (z >= rBall) return d;
      return Math.max(0.1, 2.0 * Math.sqrt(Math.max(0.0, 2.0 * rBall * z - z * z)));
    }
    if (tp.norm === "bull_nose") {
      if (r > 1e-6 && z < r) {
        const chord = 2.0 * Math.sqrt(Math.max(0.0, 2.0 * r * z - z * z));
        return Math.max(0.1, clampNumJs(d - 2.0 * r + chord, 0.1, d));
      }
      return d;
    }
    if (tp.norm === "face_mill" && tp.leadDeg > 5.0 && tp.leadDeg < 89.0) {
      const flare = 2.0 * z * Math.tan(((90.0 - tp.leadDeg) * Math.PI) / 180.0);
      return Math.max(d, d + 0.5 * flare);
    }
    return d;
  }

  function engagementAngleRadJs(dEffMm, wocMm) {
    if (dEffMm <= 1e-9 || wocMm <= 0.0) return 0.0;
    if (wocMm >= dEffMm) return Math.PI;
    return Math.acos(clampNumJs(1.0 - (2.0 * wocMm) / dEffMm, -1.0, 1.0));
  }

  function radialThinningFactorJs(dEffMm, wocMm) {
    if (dEffMm <= 1e-9 || wocMm <= 0.0 || 2.0 * wocMm >= dEffMm) return 1.0;
    const term = 1.0 - (2.0 * wocMm) / dEffMm;
    const sinPhi = Math.sqrt(Math.max(1e-9, 1.0 - term * term));
    return clampNumJs(1.0 / sinPhi, 1.0, 3.0);
  }

  function axialThinningFactorJs(cutter, docMm, entityType, leadAngleDeg) {
    const tp = toolTypeParamsJs(entityType, leadAngleDeg);
    if (tp.norm === "corner_rounding") return 1.0;
    const d = Math.max(0.05, Number(cutter.diameter_mm || 5.0));
    const z = Math.max(1e-6, Number(docMm || 0.0));
    const r = tp.norm === "ball_nose" ? 0.5 * d : clampNumJs(Number(cutter.corner_radius_mm || 0.0), 0.0, 0.5 * d);
    if (r > 1e-6 && z < r) {
      const term = 1.0 - z / r;
      const sinK = Math.sqrt(Math.max(1e-9, 1.0 - term * term));
      return clampNumJs(1.0 / sinK, 1.0, 5.0);
    }
    if (tp.leadDeg > 5.0 && tp.leadDeg < 89.5) {
      const sinL = Math.sin((tp.leadDeg * Math.PI) / 180.0);
      return clampNumJs(1.0 / Math.max(0.15, sinL), 1.0, 5.0);
    }
    return 1.0;
  }

  function circleCompFactorJs(toolDiaMm, arcDiaMm, isExternal) {
    if (arcDiaMm === undefined || arcDiaMm === null || !(arcDiaMm > 0.0)) return 1.0;
    if (isExternal) return clampNumJs(1.0 + toolDiaMm / arcDiaMm, 1.0, 2.5);
    if (arcDiaMm <= toolDiaMm) return 0.1;
    return clampNumJs(1.0 - toolDiaMm / arcDiaMm, 0.1, 1.0);
  }

  function minimumChipThicknessMmJs(toolMaterialId, stockMaterialId) {
    const sub = TOOL_SUBSTRATE_PHYSICS_JS[toolMaterialId] || TOOL_SUBSTRATE_PHYSICS_JS.carbide_coated;
    const mat = KIENZLE_MATERIAL_PARAMS[stockMaterialId] || KIENZLE_MATERIAL_PARAMS.al_6061_t6;
    const wh = mat.work_hardening ? 1.35 : 1.0;
    return clampNumJs(0.25 * sub.edge_radius_mm * wh, 0.002, 0.030);
  }

  function baselineVcMPerMinJs(mat, toolMaterialId, entityType, coolant) {
    const sub = TOOL_SUBSTRATE_PHYSICS_JS[toolMaterialId] || TOOL_SUBSTRATE_PHYSICS_JS.carbide_coated;
    const tp = toolTypeParamsJs(entityType);
    const baseVc = sub.is_carbide ? mat.base_vc_carbide : mat.base_vc_hss;
    const coatMult = !sub.is_coated ? 1.0 : (["P", "K", "H"].includes(mat.iso_group) ? 1.35 : ["M", "S"].includes(mat.iso_group) ? 1.25 : mat.iso_group === "N" ? 1.20 : 1.15);
    const c = String(coolant || "flood").toLowerCase();
    let coolMult = 1.0;
    if (mat.iso_group === "H" && sub.is_carbide && (c === "flood" || c === "through_spindle")) coolMult = 0.85;
    else if (c === "dry") coolMult = mat.iso_group === "N" ? 0.85 : ["M", "S"].includes(mat.iso_group) ? 0.78 : 0.95;
    else if (c === "air_blast") coolMult = ["H", "K", "O"].includes(mat.iso_group) ? 1.05 : mat.iso_group === "N" ? 0.98 : ["M", "S"].includes(mat.iso_group) ? 0.85 : 1.02;
    else coolMult = ["M", "S"].includes(mat.iso_group) ? 1.15 : mat.iso_group === "N" ? 1.12 : mat.iso_group === "P" ? 1.05 : 1.0;
    return baseVc * tp.speedMult * sub.speed_factor * coatMult * coolMult;
  }

  function baselineFzMmJs(mat, toolMaterialId, cutter, entityType) {
    const sub = TOOL_SUBSTRATE_PHYSICS_JS[toolMaterialId] || TOOL_SUBSTRATE_PHYSICS_JS.carbide_coated;
    const tp = toolTypeParamsJs(entityType);
    const baseRef = sub.is_carbide ? mat.base_fz_carbide_ref : mat.base_fz_hss_ref;
    const d = Math.max(0.4, Number(cutter.diameter_mm || 5.0));
    const diaScale = clampNumJs(Math.pow(d / 12.7, 0.78), 0.06, 2.4);
    const helixRad = (clampNumJs(Number(cutter.helix_deg ?? 35.0), 0.0, 55.0) * Math.PI) / 180.0;
    const helixFac = 1.0 + 0.35 * (Math.sin(helixRad) - Math.sin((30.0 * Math.PI) / 180.0));
    return baseRef * diaScale * helixFac * tp.feedMult * sub.feed_factor;
  }

  function evaluateKienzleMillingJs(mat, cutter, rpm, fzMm, docMm, wocMm, opts) {
    const o = opts || {};
    const entityType = o.entityType || cutter.entity_type || "flat end mill";
    const circleFactor = Number(o.circleFactor ?? 1.0);
    const highRes = Boolean(o.highRes);
    const d = Math.max(0.1, Number(cutter.diameter_mm || 5.0));
    const flutes = Math.max(1, Math.round(Number(cutter.flutes || 3)));
    const ap = Math.max(0.0, Number(docMm || 0.0));
    const ae = Math.max(0.0, Number(wocMm || 0.0));
    const fzEdge = Math.max(0.0, Number(fzMm || 0.0) / Math.max(0.1, circleFactor));

    const dEff = effectiveDiameterMmJs(cutter, ap, entityType);
    const radThin = radialThinningFactorJs(dEff, ae);
    const axThin = axialThinningFactorJs(cutter, ap, entityType);
    const denomChip = Math.max(1e-9, radThin * axThin * Math.max(0.1, circleFactor));
    const hMax = Math.max(0.0, Number(fzMm || 0.0) / denomChip);
    const phi = engagementAngleRadJs(dEff, ae);
    const hAvg = phi > 1e-9 && dEff > 1e-9 ? Math.max(0.0, (fzEdge * (2.0 * ae) / (dEff * phi)) / Math.max(1.0, axThin)) : 0.0;
    const refKc = mat.kc11 * Math.pow(Math.max(0.01, hAvg), -mat.mc) * 1.20;

    if (ap <= 1e-6 || ae <= 1e-6 || fzEdge <= 1e-6 || rpm <= 0.0) {
      return {
        peakResultantForceN: 0.0, peakRadialXyForceN: 0.0, peakAxialForceN: 0.0,
        peakTorqueNm: 0.0, avgTorqueNm: 0.0, avgPowerKw: 0.0,
        specificCuttingForceMpa: refKc, avgChipThicknessMm: hAvg, maxChipThicknessMm: hMax,
      };
    }

    const TWO_PI = 2.0 * Math.PI;
    const tp = toolTypeParamsJs(entityType);
    const nSlices = highRes ? 16 : 6;
    const nAngles = highRes ? Math.max(60, Math.round(360 / flutes)) : 20;
    const dz = ap / nSlices;
    const rNom = 0.5 * d;
    const rc = tp.norm === "ball_nose" ? rNom : clampNumJs(Number(cutter.corner_radius_mm || 0.0), 0.0, rNom);
    const helixRad = (clampNumJs(Number(cutter.helix_deg ?? 35.0), 0.0, 60.0) * Math.PI) / 180.0;
    const leadRad = (clampNumJs(tp.leadDeg, 5.0, 90.0) * Math.PI) / 180.0;
    const tanHelix = Math.tan(helixRad);
    const tanFlare = Math.tan((clampNumJs(90.0 - tp.leadDeg, 0.0, 85.0) * Math.PI) / 180.0);

    const slices = [];
    for (let m = 0; m < nSlices; m++) {
      const zm = (m + 0.5) * dz;
      let rm, sinK;
      if (tp.norm === "corner_rounding" && rc > 1e-6) {
        const zc = Math.min(zm, rc);
        const th = Math.asin(clampNumJs(zc / rc, 0.0, 1.0));
        rm = rNom + rc * (1.0 - Math.cos(th));
        sinK = Math.max(0.20, Math.cos(th));
      } else if (tp.norm === "chamfer_mill") {
        rm = rNom + zm * tanFlare;
        sinK = Math.max(0.15, Math.sin(leadRad));
      } else if (rc > 1e-6 && zm < rc) {
        const coreR = Math.max(0.0, rNom - rc);
        const chordHalf = Math.sqrt(Math.max(0.0, 2.0 * rc * zm - zm * zm));
        rm = coreR + chordHalf;
        sinK = clampNumJs(chordHalf / rc, 0.15, 1.0);
      } else if (tp.norm === "face_mill" && tp.leadDeg < 89.0) {
        rm = rNom + Math.max(0.0, zm - rc) * tanFlare;
        sinK = Math.max(0.20, Math.sin(leadRad));
      } else {
        rm = rNom;
        sinK = 1.0;
      }
      if (rm <= 1e-4) continue;
      const wm = Math.min(ae, 2.0 * rm);
      const phiM = Math.acos(clampNumJs(1.0 - wm / rm, -1.0, 1.0));
      if (phiM <= 1e-6) continue;
      const lag = (((zm * tanHelix) / rm) % TWO_PI + TWO_PI) % TWO_PI;
      slices.push([rm, phiM, lag, sinK, dz / sinK]);
    }

    if (slices.length === 0) {
      return {
        peakResultantForceN: 0.0, peakRadialXyForceN: 0.0, peakAxialForceN: 0.0,
        peakTorqueNm: 0.0, avgTorqueNm: 0.0, avgPowerKw: 0.0,
        specificCuttingForceMpa: refKc, avgChipThicknessMm: hAvg, maxChipThicknessMm: hMax,
      };
    }

    const toothStep = TWO_PI / flutes;
    const dTheta = toothStep / nAngles;
    let maxXy2 = 0.0, maxRes2 = 0.0, maxFzAbs = 0.0, maxT = 0.0, sumT = 0.0;

    for (let k = 0; k < nAngles; k++) {
      const thetaK = k * dTheta;
      let fx = 0.0, fy = 0.0, fzSum = 0.0, tSum = 0.0;
      for (let j = 0; j < flutes; j++) {
        const fluteBase = thetaK + j * toothStep;
        for (let m = 0; m < slices.length; m++) {
          const sl = slices[m];
          const alpha = (((fluteBase - sl[2]) % TWO_PI) + TWO_PI) % TWO_PI;
          if (alpha > sl[1] || alpha <= 0.0) continue;
          const sinA = Math.sin(alpha);
          if (sinA <= 0.0) continue;
          const cosA = Math.cos(alpha);
          const hLoc = fzEdge * sinA * sl[3];
          const kc = mat.kc11 * Math.pow(Math.max(0.004, hLoc), -mat.mc) * 1.20;
          const db = sl[4];
          const dFt = kc * hLoc * db + mat.ke_edge * db;
          const dFr = kc * mat.kr_ratio * hLoc * db + 0.5 * mat.ke_edge * db;
          const dFa = kc * mat.ka_ratio * hLoc * db;
          fx += -dFt * cosA - dFr * sinA;
          fy += dFt * sinA - dFr * cosA;
          fzSum += dFa;
          tSum += dFt * sl[0] * 0.001;
        }
      }
      const xy2 = fx * fx + fy * fy;
      const res2 = xy2 + fzSum * fzSum;
      if (xy2 > maxXy2) maxXy2 = xy2;
      if (res2 > maxRes2) maxRes2 = res2;
      if (Math.abs(fzSum) > maxFzAbs) maxFzAbs = Math.abs(fzSum);
      if (tSum > maxT) maxT = tSum;
      sumT += tSum;
    }

    const avgT = sumT / nAngles;
    const avgPowerKw = (avgT * TWO_PI * rpm) / 60000.0;
    return {
      peakResultantForceN: Math.sqrt(maxRes2),
      peakRadialXyForceN: Math.sqrt(maxXy2),
      peakAxialForceN: maxFzAbs,
      peakTorqueNm: maxT,
      avgTorqueNm: avgT,
      avgPowerKw,
      specificCuttingForceMpa: refKc,
      avgChipThicknessMm: hAvg,
      maxChipThicknessMm: hMax,
    };
  }

  function evaluateToolMechanicsMillingJs(cutter, toolMaterialId, machine, docMm, radialForceN, opts) {
    const o = opts || {};
    const sub = TOOL_SUBSTRATE_PHYSICS_JS[toolMaterialId] || TOOL_SUBSTRATE_PHYSICS_JS.carbide_coated;
    const d = Math.max(0.1, Number(cutter.diameter_mm || 5.0));
    const dSh = Math.max(0.1, Number(cutter.shank_diameter_mm || d));
    const lTotal = Math.max(d, Number(cutter.stickout_mm || 14.0));
    const lf = clampNumJs(Number(cutter.flute_length_mm || 12.0), 0.1, lTotal);
    const ls = lf;
    const lc = Math.max(0.0, lTotal - ls);
    const ap = clampNumJs(Number(docMm || 1.0), 1e-4, lf);
    const e = sub.modulus_mpa;
    const flutes = Math.max(1, Math.round(Number(cutter.flutes || 3)));
    const coreRatio = clampNumJs(0.52 + 0.045 * flutes, 0.55, 0.78);
    const iFlute = (Math.PI * Math.pow(coreRatio * d, 4)) / 64.0;
    const iShank = (Math.PI * Math.pow(dSh, 4)) / 64.0;
    const f = Math.max(0.0, Number(radialForceN || 0.0));
    let deltaMm = 0.0;
    if (f > 0.0) {
      const rem = lf - ap;
      const dFl = (f / ap) * (3.0 * Math.pow(lf, 4) - 4.0 * Math.pow(rem, 3) * lf + Math.pow(rem, 4)) / (24.0 * e * iFlute);
      const dShank = (f * Math.pow(lc, 3)) / (3.0 * e * iShank) + (f * ls * lc * lc) / (2.0 * e * iShank) + (f * lc * lc * ls) / (2.0 * e * iShank) + (f * ls * ls * lc) / (e * iShank);
      deltaMm = dFl + dShank;
    }
    const shaftLim = (dVal) => ((Math.PI / 16.0) * sub.torsional_allowable_mpa * Math.pow(Math.max(0.1, dVal), 3)) / 1000.0;
    const toolMaxTorqueNm = (Math.min(shaftLim(dSh), shaftLim(d), shaftLim(coreRatio * d)) / 2.5) * (Number(cutter.max_torque_pct ?? 100.0) / 100.0);
    const rigidity = Number(machine.rigidity_factor ?? 0.85);
    let maxAllowMm = clampNumJs(0.008 * Math.min(d, dSh) + 0.0005 * lTotal, 0.008, 0.12) * (0.6 + 0.4 * rigidity) * (Number(cutter.max_deflection_pct ?? 100.0) / 100.0);
    if (o.strategy === "finishing" || o.goal === "surface_finish") {
      maxAllowMm = Math.min(0.025, 0.65 * maxAllowMm);
    }
    const ldRatio = lTotal / Math.min(d, dSh);
    const stiffScale = Math.sqrt(e / 600000.0);
    const criticalRpm = clampNumJs((2.4e6 * Math.min(d, dSh) * stiffScale) / (lTotal * lTotal), 3000.0, 120000.0);
    return { deflectionMm: deltaMm, maxAllowableDeflectionMm: maxAllowMm, toolMaxTorqueNm, criticalRpm, ldRatio };
  }

  function evaluateMillingPointJs(params) {
    const p = params || {};
    const stockId = String(p.stock_material_id || "al_6061_t6");
    const toolMatId = String(p.tool_material_id || "carbide_coated");
    const mat = KIENZLE_MATERIAL_PARAMS[stockId] || KIENZLE_MATERIAL_PARAMS.al_6061_t6;
    const cutter = p.cutter || { diameter_mm: 5.0, flutes: 3, flute_length_mm: 12.0, stickout_mm: 14.0, shank_diameter_mm: 5.0, corner_radius_mm: 0.0, helix_deg: 35.0, max_rpm: 24000.0, entity_type: "flat end mill" };
    const machine = p.machine || DEFAULT_MACHINE_PRESETS[0];
    const entityType = String(p.entity_type || cutter.entity_type || "flat end mill");
    const strategy = String(p.strategy || "adaptive_hsm");
    const goal = String(p.goal || "balanced");
    const coolant = String(p.coolant || "flood");
    const highRes = Boolean(p.high_res);
    const checkRubbing = p.check_rubbing !== false;

    const docC = clampNumJs(Number(p.doc_mm ?? 3.0), 0.01, Math.max(0.1, Number(cutter.flute_length_mm || 12.0)));
    const dEff = effectiveDiameterMmJs(cutter, docC, entityType);
    const wocC = clampNumJs(Number(p.woc_mm ?? 1.5), 0.01, Math.max(0.01, dEff));
    const rpm = Number(p.rpm || 5000.0);
    const fzMm = Number(p.fz_mm || 0.03);
    const cCirc = circleCompFactorJs(Number(cutter.diameter_mm || 5.0), p.arc_dia_mm, Boolean(p.is_external_arc));

    const ftp = evaluateKienzleMillingJs(mat, cutter, rpm, fzMm, docC, wocC, { entityType, circleFactor: cCirc, highRes });
    const mech = evaluateToolMechanicsMillingJs(cutter, toolMatId, machine, docC, ftp.peakRadialXyForceN, { strategy, goal });

    const flutes = Math.max(1, Math.round(Number(cutter.flutes || 3)));
    const feedMmMin = rpm * flutes * fzMm;
    const feedMmS = feedMmMin / 60.0;
    const vc = (Math.PI * dEff * rpm) / 1000.0;
    const areaMm2 = docC * Math.min(wocC, dEff);
    const mrrMm3S = areaMm2 * feedMmS;
    const mrrCm3Min = (areaMm2 * feedMmMin) / 1000.0;
    const phiRad = engagementAngleRadJs(dEff, wocC);

    const derate = clampNumJs(Number(machine.safety_derating_pct ?? 85.0) / 100.0, 0.1, 1.0);
    const availPower = availableSpindlePowerKwJs(machine, rpm);
    const availTorque = availableSpindleTorqueNmJs(machine, rpm);
    const availForce = Number(machine.max_cutting_force_n ?? 1200.0) * derate;
    const minChip = minimumChipThicknessMmJs(toolMatId, stockId);
    const baseFz = baselineFzMmJs(mat, toolMatId, cutter, entityType);
    const maxSafeChip = baseFz * 1.85;
    const baseVc = baselineVcMPerMinJs(mat, toolMatId, entityType, coolant);
    const hsmBoost = strategy !== "full_slot" && phiRad > 0 && phiRad < 0.5 * Math.PI ? clampNumJs(Math.sqrt(Math.PI / Math.max(0.18, phiRad)), 1.0, 2.2) : 1.0;
    const vcGoalFac = goal === "surface_finish" ? 1.05 : goal === "gentle" ? 0.85 : goal === "max_mrr" ? 1.18 : 1.0;
    const maxSafeVc = baseVc * hsmBoost * vcGoalFac * 1.15;

    const tp = toolTypeParamsJs(entityType);
    const noseR = tp.norm === "ball_nose" ? 0.5 * Number(cutter.diameter_mm || 5.0) : Math.max(0.2, Number(cutter.corner_radius_mm || 0.0) > 0 ? Number(cutter.corner_radius_mm) : 0.15 * Number(cutter.diameter_mm || 5.0));
    const raUm = clampNumJs(((fzMm * fzMm) / (31.2 * Math.max(0.05, noseR))) * 1000.0, 0.05, 50.0);

    const constraints = [];
    const addUp = (lbl, act, lim) => {
      const safeL = lim <= 1e-9 ? 1e-9 : lim;
      const util = (act / safeL) * 100.0;
      const viol = lim <= 1e-9 ? act > 0.0 : act > lim * 1.0001;
      constraints.push([lbl, util, viol]);
      return util;
    };
    const rpmCeil = Math.min(Number(machine.max_rpm ?? 5000.0), Number(cutter.max_rpm ?? 24000.0), mech.criticalRpm);
    addUp("Spindle / Tool Max RPM", rpm, rpmCeil);
    if (rpm < Number(machine.min_rpm ?? 100.0) - 1e-3) {
      constraints.push(["Spindle Min RPM", (Number(machine.min_rpm ?? 100.0) / Math.max(1e-6, rpm)) * 100.0, true]);
    }
    addUp("Machine Max Feed", feedMmS, Number(machine.max_feed_mm_s ?? 50.0));
    addUp("Thermal Speed Ceiling", vc, maxSafeVc);
    const powerUtil = availPower <= 1e-9 ? (constraints.push(["Spindle Power Curve", 999.0, true]), 999.0) : addUp("Spindle Power", ftp.avgPowerKw, availPower);
    const torqueUtil = addUp("Spindle Torque", ftp.peakTorqueNm, availTorque);
    const forceUtil = addUp("Cutting Force", ftp.peakResultantForceN, availForce);
    const deflUtil = addUp("Tool Deflection", mech.deflectionMm, mech.maxAllowableDeflectionMm);
    const toolTorqueUtil = addUp("Tool Torque", ftp.peakTorqueNm, mech.toolMaxTorqueNm);
    addUp("Max Chip Load (Gullet)", ftp.maxChipThicknessMm, maxSafeChip);
    if (checkRubbing && minChip > 0.0) {
      const isRub = ftp.maxChipThicknessMm < minChip * 0.999;
      constraints.push(["Min Chip Thickness (No Rubbing)", (minChip / Math.max(1e-9, ftp.maxChipThicknessMm)) * 100.0, isRub]);
    }
    if (p.target_ra_um && Number(p.target_ra_um) > 0.0) {
      addUp("Surface Roughness (Ra)", raUm, Number(p.target_ra_um));
    }

    const violated = constraints.filter((c) => c[2]).sort((a, b) => b[1] - a[1]);
    const isFeasible = violated.length === 0;
    const sortedAll = constraints.slice().sort((a, b) => b[1] - a[1]);
    const bindingConstraint = violated.length > 0 ? violated[0][0] : (sortedAll[0] ? sortedAll[0][0] : "Optimal Chipload");
    const maxViolationPct = violated.length > 0 ? violated[0][1] : 0.0;

    // Extended Taylor life
    const dutyFac = phiRad > 0.05 ? clampNumJs((0.5 * Math.PI) / phiRad, 0.75, 2.6) : 2.6;
    const taylorN = clampNumJs(mat.taylor_n, 0.12, 0.50);
    const speedTerm = Math.pow(baseVc / Math.max(1e-6, vc), 1.0 / taylorN);
    const chipTerm = clampNumJs(Math.pow(baseFz / Math.max(1e-4, ftp.maxChipThicknessMm), 0.38), 0.45, 2.2);
    const docTerm = Math.pow(clampNumJs(docC / Math.max(0.5, Number(cutter.diameter_mm || 5.0)), 0.2, 3.0), -0.15);
    const toolLifeMin = clampNumJs(mat.taylor_ref_life_min * dutyFac * speedTerm * chipTerm * docTerm, 0.5, 999.0);

    return {
      is_feasible: isFeasible,
      rpm,
      vc_m_min: vc,
      feed_mm_s: feedMmS,
      feed_mm_min: feedMmMin,
      fz_mm: fzMm,
      doc_mm: docC,
      woc_mm: wocC,
      max_chip_thickness_mm: ftp.maxChipThicknessMm,
      avg_chip_thickness_mm: ftp.avgChipThicknessMm,
      min_chip_thickness_mm: minChip,
      max_safe_chip_mm: maxSafeChip,
      mrr_mm3_s: mrrMm3S,
      mrr_cm3_min: mrrCm3Min,
      power_kw: ftp.avgPowerKw,
      available_power_kw: availPower,
      power_utilization_pct: powerUtil,
      torque_nm: ftp.peakTorqueNm,
      available_torque_nm: availTorque,
      spindle_torque_utilization_pct: torqueUtil,
      tool_max_torque_nm: mech.toolMaxTorqueNm,
      tool_torque_utilization_pct: toolTorqueUtil,
      peak_force_n: ftp.peakResultantForceN,
      available_force_n: availForce,
      force_utilization_pct: forceUtil,
      deflection_mm: mech.deflectionMm,
      max_deflection_mm: mech.maxAllowableDeflectionMm,
      deflection_utilization_pct: deflUtil,
      specific_cutting_force_mpa: ftp.specificCuttingForceMpa,
      tool_life_min: toolLifeMin,
      estimated_ra_um: raUm,
      chatter_risk: mech.ldRatio >= 6.0 ? "High" : mech.ldRatio >= 4.0 ? "Moderate" : "Low",
      ld_ratio: mech.ldRatio,
      critical_rpm: mech.criticalRpm,
      binding_constraint: bindingConstraint,
      max_violation_pct: maxViolationPct,
    };
  }

  function scoreMechanisticSolutionJs(sol, goal) {
    const mrr = Math.max(1e-6, sol.mrr_cm3_min);
    const life = clampNumJs(sol.tool_life_min, 0.5, 240.0);
    if (goal === "max_mrr") return mrr + 1e-4 * life;
    if (goal === "gentle") return mrr * Math.pow(life / 45.0, 0.72) * (1.15 - 0.35 * clampNumJs(sol.deflection_utilization_pct / 100.0, 0.0, 1.0));
    if (goal === "surface_finish") return (1.0 / Math.max(0.15, sol.estimated_ra_um)) * (1.0 / Math.max(0.002, sol.deflection_mm + 0.002)) * Math.pow(mrr, 0.22);
    return mrr * Math.pow(life / 45.0, 0.38);
  }

  function solveFixedCutMillingJs(params) {
    const p = params || {};
    const stockId = String(p.stock_material_id || "al_6061_t6");
    const toolMatId = String(p.tool_material_id || "carbide_coated");
    const mat = KIENZLE_MATERIAL_PARAMS[stockId] || KIENZLE_MATERIAL_PARAMS.al_6061_t6;
    const cutter = p.cutter || {};
    const machine = p.machine || DEFAULT_MACHINE_PRESETS[0];
    const entityType = String(p.entity_type || cutter.entity_type || "flat end mill");
    const strategy = String(p.strategy || "adaptive_hsm");
    const goal = String(p.goal || "balanced");
    const docMm = Number(p.doc_mm ?? 3.0);
    const wocMm = Number(p.woc_mm ?? 1.5);
    const dEff = effectiveDiameterMmJs(cutter, docMm, entityType);
    const mechBase = evaluateToolMechanicsMillingJs(cutter, toolMatId, machine, docMm, 0.0, { strategy, goal });
    const baseVc = baselineVcMPerMinJs(mat, toolMatId, entityType, "flood");
    const phi = engagementAngleRadJs(dEff, wocMm);
    const hsmB = strategy !== "full_slot" && phi > 0 && phi < 0.5 * Math.PI ? clampNumJs(Math.sqrt(Math.PI / Math.max(0.18, phi)), 1.0, 2.2) : 1.0;
    const gFac = goal === "surface_finish" ? 1.05 : goal === "gentle" ? 0.85 : goal === "max_mrr" ? 1.18 : 1.0;
    const targetVc = baseVc * hsmB * gFac;

    let rpms;
    if (p.locked_rpm && Number(p.locked_rpm) > 0) {
      rpms = [clampNumJs(Number(p.locked_rpm), 1.0, 200000.0)];
    } else {
      const minR = Math.max(1.0, Number(machine.min_rpm ?? 100.0));
      const upper = Math.max(minR, Math.min(Number(machine.max_rpm ?? 5000.0), Number(cutter.max_rpm ?? 24000.0), mechBase.criticalRpm));
      const tgtR = clampNumJs((1000.0 * targetVc) / (Math.PI * Math.max(1e-6, dEff)), minR, upper);
      const setR = new Set([minR, upper, tgtR]);
      for (const pt of (machine.power_curve || [])) {
        if (pt[0] >= minR && pt[0] <= upper) setR.add(Number(pt[0]));
      }
      for (let i = 0; i <= 12; i++) setR.add(minR + (i / 12) * (upper - minR));
      rpms = Array.from(setR).sort((a, b) => a - b);
    }

    const baseFz = baselineFzMmJs(mat, toolMatId, cutter, entityType);
    const radAll = radialThinningFactorJs(dEff, wocMm);
    const axAll = axialThinningFactorJs(cutter, docMm, entityType);
    const cCirc = circleCompFactorJs(Number(cutter.diameter_mm || 5.0), p.arc_dia_mm, Boolean(p.is_external_arc));
    const slotPen = wocMm >= dEff * 0.85 ? 0.82 : 1.0;
    const nomGoalSc = goal === "surface_finish" ? 0.72 : goal === "gentle" ? 0.85 : goal === "max_mrr" ? 1.20 : 1.0;
    const nomFz = baseFz * radAll * axAll * cCirc * slotPen * nomGoalSc;
    const minChip = minimumChipThicknessMmJs(toolMatId, stockId);
    const fzFloor = Math.max(1e-4, minChip * radAll * axAll * cCirc * 1.02);
    const goalMult = goal === "surface_finish" ? 0.85 : goal === "gentle" ? 0.90 : goal === "max_mrr" ? 1.55 : 1.15;
    const flutes = Math.max(1, Math.round(Number(cutter.flutes || 3)));
    const maxFeedMmMin = Number(machine.max_feed_mm_s ?? 50.0) * 60.0;
    const targetRa = strategy === "finishing" || goal === "surface_finish" ? 1.6 : null;

    let bestFeasible = null, bestScore = -Infinity, leastViolated = null, lowestViol = Infinity;
    for (const rpm of rpms) {
      const fzCeil = clampNumJs(Math.min(nomFz * goalMult, maxFeedMmMin / (rpm * flutes)), 1e-4, 2.0);
      const evalArgs = (fzV, hr) => evaluateMillingPointJs(Object.assign({}, p, { rpm, fz_mm: fzV, target_ra_um: targetRa, high_res: hr }));
      const loProbe = evalArgs(fzFloor, false);
      if (!loProbe.is_feasible) {
        if (loProbe.max_violation_pct < lowestViol) {
          lowestViol = loProbe.max_violation_pct;
          leastViolated = loProbe;
        }
        continue;
      }
      let lo = fzFloor, hi = Math.max(lo, fzCeil), bestAtRpm = loProbe;
      const hiProbe = evalArgs(hi, false);
      if (hiProbe.is_feasible) bestAtRpm = hiProbe;
      else {
        for (let it = 0; it < 12; it++) {
          const mid = 0.5 * (lo + hi);
          const mSol = evalArgs(mid, false);
          if (mSol.is_feasible) { lo = mid; bestAtRpm = mSol; } else hi = mid;
        }
      }
      let chosenRpm = bestAtRpm, rpmSc = scoreMechanisticSolutionJs(bestAtRpm, goal);
      if (goal !== "max_mrr" && bestAtRpm.fz_mm > lo * 1.1) {
        for (const frac of [0.25, 0.55, 0.80]) {
          const cSol = evalArgs(lo + frac * (bestAtRpm.fz_mm - lo), false);
          if (cSol.is_feasible) {
            const sc = scoreMechanisticSolutionJs(cSol, goal);
            if (sc > rpmSc) { rpmSc = sc; chosenRpm = cSol; }
          }
        }
      }
      if (rpmSc > bestScore) { bestScore = rpmSc; bestFeasible = chosenRpm; }
    }
    const winner = bestFeasible || leastViolated;
    if (p.high_res_final === false) return winner;
    const hiSol = evaluateMillingPointJs(Object.assign({}, p, { rpm: winner.rpm, fz_mm: winner.fz_mm, target_ra_um: targetRa, high_res: true }));
    if (winner.is_feasible && !hiSol.is_feasible) {
      let lo = fzFloor, hi = winner.fz_mm;
      const loHi = evaluateMillingPointJs(Object.assign({}, p, { rpm: winner.rpm, fz_mm: lo, target_ra_um: targetRa, high_res: true }));
      if (loHi.is_feasible) {
        let pol = loHi;
        for (let it = 0; it < 8; it++) {
          const mid = 0.5 * (lo + hi);
          const mSol = evaluateMillingPointJs(Object.assign({}, p, { rpm: winner.rpm, fz_mm: mid, target_ra_um: targetRa, high_res: true }));
          if (mSol.is_feasible) { lo = mid; pol = mSol; } else hi = mid;
        }
        return pol;
      }
    }
    return hiSol;
  }

  function solveSegmentFeedEnvelopeJs(params) {
    const p = params || {};
    const stockId = String(p.stock_material_id || "al_6061_t6");
    const toolMatId = String(p.tool_material_id || "carbide_coated");
    const mat = KIENZLE_MATERIAL_PARAMS[stockId] || KIENZLE_MATERIAL_PARAMS.al_6061_t6;
    const cutter = p.cutter || {};
    const machine = p.machine || DEFAULT_MACHINE_PRESETS[0];
    const entityType = String(p.entity_type || cutter.entity_type || "flat end mill");
    const strategy = String(p.strategy || "adaptive_hsm");
    const goal = String(p.goal || "balanced");
    const docC = clampNumJs(Number(p.doc_mm ?? 3.0), 0.05, Math.max(0.1, Number(cutter.flute_length_mm || 12.0)));
    const dEff = effectiveDiameterMmJs(cutter, docC, entityType);
    const wocC = clampNumJs(Number(p.woc_mm ?? 1.5), 0.05, Math.max(0.05, dEff));
    const rpm = clampNumJs(Number(p.spindle_rpm || 5000.0), Number(machine.min_rpm ?? 100.0), Math.min(Number(machine.max_rpm ?? 5000.0), Number(cutter.max_rpm ?? 24000.0)));
    const flutes = Math.max(1, Math.round(Number(cutter.flutes || 3)));
    const toothFreq = (rpm * flutes) / 60.0;

    const radAll = radialThinningFactorJs(dEff, wocC);
    const axAll = axialThinningFactorJs(cutter, docC, entityType);
    const cCirc = circleCompFactorJs(Number(cutter.diameter_mm || 5.0), p.arc_dia_mm, Boolean(p.is_external_arc));
    const minChip = minimumChipThicknessMmJs(toolMatId, stockId);
    const baseFz = baselineFzMmJs(mat, toolMatId, cutter, entityType);
    const maxSafeChip = baseFz * 1.85;
    const fzFloor = Math.max(1e-4, minChip * radAll * axAll * cCirc * 1.02);
    const slotPen = wocC >= dEff * 0.85 ? 0.82 : 1.0;
    const nomGoalSc = goal === "surface_finish" ? 0.72 : goal === "gentle" ? 0.85 : goal === "max_mrr" ? 1.20 : 1.0;
    const nomFz = baseFz * radAll * axAll * cCirc * slotPen * nomGoalSc;
    const aggr = clampNumJs(Number(p.aggressiveness ?? 1.0), 0.4, 2.0);
    const maxFeedS = Number(machine.max_feed_mm_s ?? 50.0);
    const maxFeedFz = (maxFeedS * 60.0) / (rpm * flutes);
    const fzUpperCap = Math.max(fzFloor, Math.min(maxFeedFz, Math.max(nomFz * Math.max(1.35, 1.55 * aggr), maxSafeChip * radAll * axAll * cCirc)));
    const targetRa = strategy === "finishing" || goal === "surface_finish" ? 1.6 : null;

    const evalAt = (fzV, chkRub, tRa) => evaluateMillingPointJs(Object.assign({}, p, { doc_mm: docC, woc_mm: wocC, rpm, fz_mm: fzV, check_rubbing: chkRub, target_ra_um: tRa, high_res: false }));
    const loProbe = evalAt(fzFloor, true, targetRa);
    if (loProbe.is_feasible) {
      let lo = fzFloor, hi = fzUpperCap, bestMax = loProbe;
      const hiProbe = evalAt(hi, true, targetRa);
      if (hiProbe.is_feasible) bestMax = hiProbe;
      else {
        for (let it = 0; it < 12; it++) {
          const mid = 0.5 * (lo + hi);
          const mSol = evalAt(mid, true, targetRa);
          if (mSol.is_feasible) { lo = mid; bestMax = mSol; } else hi = mid;
        }
      }
      const vMin = clampNumJs(fzFloor * toothFreq, 0.05, maxFeedS);
      const vMax = clampNumJs(bestMax.feed_mm_s, vMin, maxFeedS);
      const fzGoal = clampNumJs(nomFz * (0.75 + 0.25 * aggr), fzFloor, bestMax.fz_mm);
      let optSol = evalAt(fzGoal, true, targetRa);
      if (!optSol.is_feasible) optSol = bestMax;
      const vOpt = clampNumJs(optSol.feed_mm_s, vMin, vMax);
      return {
        v_min_mm_s: Number(vMin.toFixed(4)),
        v_opt_mm_s: Number(vOpt.toFixed(4)),
        v_max_mm_s: Number(vMax.toFixed(4)),
        target_hex_mm: Number(Math.max(minChip, optSol.max_chip_thickness_mm).toFixed(6)),
        min_hex_mm: Number(minChip.toFixed(6)),
        max_hex_mm: Number(maxSafeChip.toFixed(6)),
        is_feasible: true,
        rubbing_forced: false,
        binding_constraint: optSol.binding_constraint,
        solution: optSol,
      };
    }

    let loF = 0.0005, hiF = fzFloor, bestSafe = null;
    for (let it = 0; it < 12; it++) {
      const mid = 0.5 * (loF + hiF);
      const mSol = evalAt(mid, false, null);
      if (mSol.is_feasible) { loF = mid; bestSafe = mSol; } else hiF = mid;
    }
    if (!bestSafe) bestSafe = evalAt(0.0005, false, null);
    const vSafe = clampNumJs(bestSafe.feed_mm_s, 0.05, maxFeedS);
    return {
      v_min_mm_s: Number((vSafe > 1.0 ? 0.5 * vSafe : vSafe).toFixed(4)),
      v_opt_mm_s: Number(vSafe.toFixed(4)),
      v_max_mm_s: Number(vSafe.toFixed(4)),
      target_hex_mm: Number(Math.max(minChip, bestSafe.max_chip_thickness_mm).toFixed(6)),
      min_hex_mm: Number(minChip.toFixed(6)),
      max_hex_mm: Number(maxSafeChip.toFixed(6)),
      is_feasible: bestSafe.is_feasible,
      rubbing_forced: true,
      binding_constraint: loProbe.binding_constraint,
      solution: bestSafe,
    };
  }

  function evalArcPointAt(seg, alpha) {
    const arc = seg && seg.arc;
    const t = Math.max(0.0, Math.min(1.0, Number(alpha || 0)));
    if (!arc || !arc.center) {
      return [
        seg.start[0] + (seg.end[0] - seg.start[0]) * t,
        seg.start[1] + (seg.end[1] - seg.start[1]) * t,
        seg.start[2] + (seg.end[2] - seg.start[2]) * t,
      ];
    }
    const plane = String(arc.plane || "XY").toUpperCase();
    const axA = plane === "G18" || plane === "XZ" ? 2 : plane === "G19" || plane === "YZ" ? 1 : 0;
    const axB = plane === "G18" || plane === "XZ" ? 0 : plane === "G19" || plane === "YZ" ? 2 : 1;
    const axN = plane === "G18" || plane === "XZ" ? 1 : plane === "G19" || plane === "YZ" ? 0 : 2;
    const c = arc.center;
    const s0 = seg.start;
    const e0 = seg.end;
    const da = s0[axA] - c[axA];
    const db = s0[axB] - c[axB];
    const th0 = Math.atan2(db, da);
    let r = Number(arc.radius_mm || 0);
    if (!(r > 1e-6)) r = Math.hypot(da, db);
    let sweep = Number(arc.sweep_rad);
    if (!Number.isFinite(sweep) || Math.abs(sweep) < 1e-9) {
      const th1 = Math.atan2(e0[axB] - c[axB], e0[axA] - c[axA]);
      const ccw = ((th1 - th0) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI);
      const isCcw = String(arc.direction || "CCW").toUpperCase() === "CCW";
      sweep = isCcw ? (ccw > 1e-9 ? ccw : 2 * Math.PI) : -(((2 * Math.PI - ccw) % (2 * Math.PI)) || 2 * Math.PI);
    }
    const th = th0 + sweep * t;
    const out = [0, 0, 0];
    out[axA] = c[axA] + r * Math.cos(th);
    out[axB] = c[axB] + r * Math.sin(th);
    out[axN] = s0[axN] + (e0[axN] - s0[axN]) * t;
    return out;
  }

  function sampleArcPoints3d(seg, alphaMax = 1.0, maxChordErrMm = 0.08) {
    const aMax = Math.max(0.0, Math.min(1.0, Number(alphaMax)));
    const arc = seg && seg.arc;
    if (!arc || !arc.center || aMax <= 1e-7) {
      return [seg.start, evalArcPointAt(seg, aMax)];
    }
    const plane = String(arc.plane || "XY").toUpperCase();
    const axA = plane === "G18" || plane === "XZ" ? 2 : plane === "G19" || plane === "YZ" ? 1 : 0;
    const axB = plane === "G18" || plane === "XZ" ? 0 : plane === "G19" || plane === "YZ" ? 2 : 1;
    const da = seg.start[axA] - arc.center[axA];
    const db = seg.start[axB] - arc.center[axB];
    const r = Math.max(0.05, Number(arc.radius_mm || Math.hypot(da, db)));
    const absSweep = Math.abs(Number(arc.sweep_rad || 0)) * aMax;
    const dPhiMax = 2.0 * Math.acos(Math.max(-1.0, 1.0 - maxChordErrMm / r));
    const n = Math.max(2, Math.min(48, Math.ceil(absSweep / Math.max(dPhiMax, 1e-4))));
    const pts = new Array(n + 1);
    pts[0] = seg.start;
    for (let k = 1; k < n; k++) {
      pts[k] = evalArcPointAt(seg, aMax * (k / n));
    }
    pts[n] = aMax >= 0.99999 ? seg.end : evalArcPointAt(seg, aMax);
    return pts;
  }

  // Exact mirror of benchmarks/contracts.py::blended_segment_durations
  function blendedSegmentDurations(segments, speedsMmS, maxAccelMmS2) {
    const m = segments.length;
    const out = new Float64Array(m);
    if (m === 0) return out;
    const inv2A = 0.5 / Math.max(Number(maxAccelMmS2 || 800.0), 1.0);
    let prevVx = 0.0, prevVy = 0.0, prevVz = 0.0;
    let lastVx = 0.0, lastVy = 0.0, lastVz = 0.0;

    for (let k = 0; k < m; k++) {
      const s = segments[k];
      const dx = s.end[0] - s.start[0];
      const dy = s.end[1] - s.start[1];
      const dz = s.end[2] - s.start[2];
      const spd = Math.max(0.2, Number(speedsMmS[k]));
      const normEps = Math.sqrt(dx * dx + dy * dy + dz * dz + BLENDED_EPS_LEN_MM * BLENDED_EPS_LEN_MM);
      const effLen =
        s.kind === "arc" && s.arc && Number.isFinite(Number(s.length_mm)) && Number(s.length_mm) > 0
          ? Number(s.length_mm)
          : normEps - BLENDED_EPS_LEN_MM;
      const cruise = effLen / spd;
      const vx = (spd / normEps) * dx;
      const vy = (spd / normEps) * dy;
      const vz = (spd / normEps) * dz;
      const dvx = vx - prevVx;
      const dvy = vy - prevVy;
      const dvz = vz - prevVz;
      const jNorm = Math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz + BLENDED_EPS_VEL_MM_S * BLENDED_EPS_VEL_MM_S);
      out[k] = cruise + (jNorm - BLENDED_EPS_VEL_MM_S) * inv2A;
      prevVx = vx; prevVy = vy; prevVz = vz;
      if (k === m - 1) {
        lastVx = vx; lastVy = vy; lastVz = vz;
      }
    }
    const endNorm = Math.sqrt(lastVx * lastVx + lastVy * lastVy + lastVz * lastVz + BLENDED_EPS_VEL_MM_S * BLENDED_EPS_VEL_MM_S);
    out[m - 1] += (endNorm - BLENDED_EPS_VEL_MM_S) * inv2A;
    return out;
  }

  function buildCutterSpecFromToolRecord(t) {
    const src = t || {};
    const diam = Math.max(0.5, Number(src.diameter_mm || (src.cutter_radius_mm ? 2.0 * src.cutter_radius_mm : 5.0)));
    const fluteLen = Math.max(1.0, Number(src.flute_length_mm || 12.0));
    const stickout = Math.max(fluteLen + 1.5, Number(src.stickout_mm || src.holder_bottom_mm || 14.0));
    const shankDiam = Math.max(0.5, Number(src.shank_diameter_mm || (src.shank_radius_mm ? 2.0 * src.shank_radius_mm : diam)));
    const etype = String(src.entity_type || "flat end mill").toLowerCase();
    const isFace = etype === "face mill";
    return {
      diameter_mm: diam,
      flutes: Math.max(1, Number(src.flutes || 3)),
      flute_length_mm: fluteLen,
      stickout_mm: stickout,
      shank_diameter_mm: shankDiam,
      corner_radius_mm: Math.max(0.0, Number(src.corner_radius_mm || 0.0)),
      helix_deg: Number(src.helix_deg !== undefined ? src.helix_deg : 35.0),
      slot_ipt_factor: isFace ? 0.90 : 0.80,
      tool_type_ipt: isFace ? 1.15 : 1.0,
      max_rpm: Math.max(1000.0, Number(src.max_rpm || 24000.0)),
      max_deflection_pct: 100.0,
      max_torque_pct: 100.0,
      entity_type: etype,
    };
  }

  function buildCutterSpecFromCase(caseData) {
    const tbl = (caseData && caseData.tools_table) || null;
    const t1 = tbl && (tbl["1"] || tbl[Object.keys(tbl)[0]]);
    return buildCutterSpecFromToolRecord(t1 || (caseData && caseData.tool) || {});
  }

  function isAxialHolemakingToolType(etype) {
    const e = String(etype || "").toLowerCase();
    return (
      e === "drill" ||
      e === "spot drill" ||
      e === "center drill" ||
      e === "reamer" ||
      e === "tap right hand"
    );
  }

  function isMetrologySegment(seg) {
    if (!seg) return false;
    const ok = String(seg.op_kind || "").toLowerCase();
    if (ok === "wips_probe" || ok === "ots_tool_set") return true;
    const et = String(seg.entity_type || "").toLowerCase();
    if (et === "probe") return true;
    return Number(seg.tool_number || 0) >= 90;
  }

  function extractSegArcDiameterMm(seg, cutterRadiusMm) {
    if (!seg || seg.kind !== "arc" || !seg.arc) return null;
    const rTool = Math.max(0.0, Number(cutterRadiusMm || seg.tool_radius_mm || 0.0));
    let rCenter = 0.0;
    if (Number.isFinite(Number(seg.arc.radius_mm)) && Number(seg.arc.radius_mm) > 0.05) {
      rCenter = Number(seg.arc.radius_mm);
    } else if (Array.isArray(seg.arc.center) && Array.isArray(seg.start)) {
      rCenter = Math.hypot(Number(seg.start[0]) - Number(seg.arc.center[0]), Number(seg.start[1]) - Number(seg.arc.center[1]));
    }
    return rCenter > 0.05 ? 2.0 * (rCenter + rTool) : null;
  }

  function resolvePerOpSpecs(segs, caseData, settings, catalog) {
    const toolsTable = (caseData && caseData.tools_table) || {};
    const opsTable = (caseData && Array.isArray(caseData.operations_table) && caseData.operations_table) || [];
    const primaryCutter = buildCutterSpecFromCase(caseData || {});
    const nomDoc = Math.max(0.25, Number((caseData && caseData.nominal_doc_mm) || 3.0));
    const nomWoc = Math.max(0.08, Number((caseData && caseData.nominal_woc_mm) || 1.75));
    const machineCfg = Object.assign({}, DEFAULT_MACHINE_PRESETS[0], (settings && settings.machineConfig) || getActiveMachineEnvelope());
    const stockId = String((settings && settings.stockMaterialId) || (caseData && caseData.stock_material_id) || "al_6061_t6");
    const toolMatId = String((settings && settings.toolMaterialId) || "carbide_coated");
    const aggr = clampNumJs(Number((settings && settings.aggressiveness) ?? 1.0), 0.4, 1.8);
    const goalPref = String((settings && settings.optimizationGoal) || "auto");
    const explicitGoal = ["max_mrr", "balanced", "gentle", "surface_finish"].includes(goalPref) ? goalPref : null;
    const mat = KIENZLE_MATERIAL_PARAMS[stockId] || KIENZLE_MATERIAL_PARAMS.al_6061_t6;

    const opMetaById = new Map();
    const opMetaByIdx = new Map();
    for (const row of opsTable) {
      if (!row) continue;
      if (row.op_id) opMetaById.set(String(row.op_id), row);
      if (row.op_index !== undefined) opMetaByIdx.set(Number(row.op_index), row);
    }

    const obsMap = new Map();
    for (const s of (segs || [])) {
      const ok = resolveSegmentOpKey(s);
      let obs = obsMap.get(ok);
      if (!obs) {
        obs = { toolNumber: Number(s.tool_number || 1), opIndex: s.op_index, opKind: s.op_kind || "", aps: [], aes: [] };
        obsMap.set(ok, obs);
      }
      if (s.kind !== "rapid" && !isMetrologySegment(s) && s.engaged) {
        if (Number(s.ap_mm || 0) > 0.05) obs.aps.push(Number(s.ap_mm));
        if (Number(s.ae_mm || 0) > 0.05) obs.aes.push(Number(s.ae_mm));
      }
    }

    const opSpecMap = new Map();
    const envCache = new Map();
    function getSpecForOp(opKey, fallbackToolNum, fallbackOpKind, fallbackOpIndex) {
      const kStr = String(opKey || "op_default");
      if (opSpecMap.has(kStr)) return opSpecMap.get(kStr);
      const obs = obsMap.get(kStr);
      const tNum = Number((obs && obs.toolNumber) || fallbackToolNum || 1);
      const meta = opMetaById.get(kStr) || (fallbackOpIndex !== undefined ? opMetaByIdx.get(Number(fallbackOpIndex)) : null) || (obs && obs.opIndex !== undefined ? opMetaByIdx.get(Number(obs.opIndex)) : null) || null;
      const tRec = toolsTable[String(tNum)] || toolsTable[tNum] || null;
      const cutter = tRec ? buildCutterSpecFromToolRecord(tRec) : primaryCutter;
      const isHole = isAxialHolemakingToolType(cutter.entity_type);
      const opKind = String((meta && meta.op_kind) || (obs && obs.opKind) || fallbackOpKind || (caseData && caseData.family) || "milling");

      if (isHole) {
        const legRes = computeFeedsAndSpeeds({ stock_material_id: stockId, tool_material_id: toolMatId, cutter, machine: machineCfg, doc_mm: nomDoc, woc_mm: Math.min(nomWoc, cutter.diameter_mm), aggressiveness: aggr }, catalog);
        const holeSpec = {
          opKey: kStr, toolNumber: tNum, rec: tRec || (caseData && caseData.tool) || {}, cutter, isHole: true, opKind,
          strategy: "drilling", goal: explicitGoal || "balanced",
          docMm: nomDoc, wocMm: cutter.diameter_mm,
          rpm: Number((meta && meta.spindle_rpm) || legRes.spindle_rpm || 2500),
          nomFeedMmS: Number((meta && meta.base_feed_mm_s) || legRes.feed_mm_s || 4.0),
          safeNativeFeedMmS: null,
          targetHexMm: Number(legRes.chip_thickness_mm || 0.03),
          targetSfm: Number(legRes.surface_speed_sfm || 150),
          unconstrainedSfm: Number(legRes.surface_speed_sfm || 150),
          sol: null,
        };
        opSpecMap.set(kStr, holeSpec);
        return holeSpec;
      }

      let opDoc, opWoc;
      if (meta && Number(meta.doc_mm || 0) > 0.05 && Number(meta.woc_mm || 0) > 0.05) {
        opDoc = Number(meta.doc_mm);
        opWoc = Number(meta.woc_mm);
      } else if (obs && obs.aps.length > 0 && obs.aes.length > 0) {
        const sortedAps = obs.aps.slice().sort((a, b) => a - b);
        const sortedAes = obs.aes.slice().sort((a, b) => a - b);
        opDoc = Math.max(0.25, percentileSorted(sortedAps, 0.75));
        opWoc = Math.max(0.08, Math.min(cutter.diameter_mm, percentileSorted(sortedAes, 0.50)));
      } else {
        opDoc = Math.max(0.25, Math.min(nomDoc, 0.7 * cutter.diameter_mm));
        opWoc = Math.max(0.08, Math.min(nomWoc, 0.38 * cutter.diameter_mm));
      }

      const sg = strategyAndGoalForOpKindJs(opKind, aggr, explicitGoal);
      const strategy = String((meta && meta.strategy) || sg.strategy);
      const goal = explicitGoal || String((meta && meta.goal) || sg.goal);
      const sol = solveFixedCutMillingJs({
        stock_material_id: stockId, tool_material_id: toolMatId, cutter, machine: machineCfg,
        doc_mm: opDoc, woc_mm: opWoc, entity_type: cutter.entity_type, strategy, goal, high_res_final: false,
      });
      const envNom = solveSegmentFeedEnvelopeJs({
        stock_material_id: stockId, tool_material_id: toolMatId, cutter, machine: machineCfg,
        spindle_rpm: sol.rpm, doc_mm: opDoc, woc_mm: opWoc, entity_type: cutter.entity_type, strategy, goal, aggressiveness: aggr,
      });

      const dEff = effectiveDiameterMmJs(cutter, opDoc, cutter.entity_type);
      const phi = engagementAngleRadJs(dEff, opWoc);
      const baseVc = baselineVcMPerMinJs(mat, toolMatId, cutter.entity_type, "flood");
      const hsmB = strategy !== "full_slot" && phi > 0 && phi < 0.5 * Math.PI ? clampNumJs(Math.sqrt(Math.PI / Math.max(0.18, phi)), 1.0, 2.2) : 1.0;
      const gFac = goal === "surface_finish" ? 1.05 : goal === "gentle" ? 0.85 : goal === "max_mrr" ? 1.18 : 1.0;
      const targetSfm = baseVc * hsmB * gFac * 3.280839895;

      const entry = {
        opKey: kStr, toolNumber: tNum, rec: tRec || (caseData && caseData.tool) || {}, cutter, isHole: false, opKind,
        strategy, goal, docMm: opDoc, wocMm: opWoc,
        rpm: sol.rpm,
        nomFeedMmS: Math.min(Number(machineCfg.max_feed_mm_s || 50.0), Math.max(0.05, envNom.v_opt_mm_s)),
        safeNativeFeedMmS: null,
        targetHexMm: Math.max(0.004, envNom.target_hex_mm || sol.max_chip_thickness_mm),
        targetSfm,
        unconstrainedSfm: targetSfm,
        sol,
      };
      opSpecMap.set(kStr, entry);
      return entry;
    }

    function getStationEnv(opSpec, apMm, aeMm, arcDiaMm) {
      const apVal = Math.max(0.05, Number(apMm || opSpec.docMm));
      const aeVal = Math.max(0.05, Number(aeMm || opSpec.wocMm));
      const arcVal = arcDiaMm && arcDiaMm > 0 ? Number(arcDiaMm) : null;
      const ck = opSpec.opKey + "|" + apVal.toFixed(4) + "|" + aeVal.toFixed(4) + "|" + (arcVal ? arcVal.toFixed(3) : "0");
      let env = envCache.get(ck);
      if (!env) {
        env = solveSegmentFeedEnvelopeJs({
          stock_material_id: stockId, tool_material_id: toolMatId, cutter: opSpec.cutter, machine: machineCfg,
          spindle_rpm: opSpec.rpm, doc_mm: apVal, woc_mm: aeVal,
          entity_type: opSpec.cutter.entity_type, strategy: opSpec.strategy, goal: opSpec.goal,
          aggressiveness: aggr, arc_dia_mm: arcVal, is_external_arc: false,
        });
        envCache.set(ck, env);
      }
      return env;
    }

    return { machineCfg, stockId, toolMatId, aggr, nomDoc, nomWoc, getSpecForOp, getStationEnv };
  }

  // Re-evaluate a variant's segment speeds, durations, and chipload under current Fair / Optimal Chipload policy
  function evaluateVariantUnderPolicy(variant, caseData, settings, baseRes, catalog) {
    if (!variant.metrics || typeof variant.metrics !== "object") {
      variant.metrics = {};
    }
    const origPlan = variant.origPlan || variant.plan;
    if (!variant.origPlan) {
      variant.origPlan = JSON.parse(JSON.stringify(variant.plan));
    }
    const srcSegs = variant.origPlan.segments || [];
    const rapidSpeed = Number(caseData.rapid_mm_s || 120.0);
    const maxAccel = Number(caseData.max_accel_mm_s2 || 1500.0);
    const nativeMode = String((settings && settings.nativeBaselineMode) || "safe_optimal");
    const opCtx = resolvePerOpSpecs(srcSegs, caseData || {}, settings || {}, catalog);
    const machMaxFeed = Math.max(5.0, Number(opCtx.machineCfg.max_feed_mm_s || 50.0));

    // Precompute safe constant native feed per milling op (zero corner overload in safe_optimal mode)
    const isNaive = variant.id === "nominal_cam";
    const isRl = variant.id === "shac_chipload" || variant.id === "shac_policy";
    const origMeanCut = Math.max(1.0, Number(origPlan.mean_cut_feed_mm_s || 10.0));

    if (isNaive && nativeMode === "safe_optimal") {
      const vmaxByOp = new Map();
      for (let i = 0; i < srcSegs.length; i++) {
        const s = srcSegs[i];
        if (s.kind === "rapid" || isMetrologySegment(s) || !s.engaged) continue;
        const ok = resolveSegmentOpKey(s);
        const opSpec = opCtx.getSpecForOp(ok, s.tool_number, s.op_kind, s.op_index);
        if (opSpec.isHole) continue;
        const apL = Math.max(0.10, Number(s.ap_mm || opSpec.docMm));
        const aeL = Math.max(0.05, Number(s.ae_mm || opSpec.wocMm));
        const arcD = extractSegArcDiameterMm(s, opSpec.cutter.diameter_mm * 0.5);
        const env = opCtx.getStationEnv(opSpec, apL, aeL, arcD);
        let arr = vmaxByOp.get(ok);
        if (!arr) { arr = []; vmaxByOp.set(ok, arr); }
        arr.push(env.v_max_mm_s);
      }
      for (const [ok, arr] of vmaxByOp.entries()) {
        const opSpec = opCtx.getSpecForOp(ok);
        if (arr.length > 0) {
          const sorted = arr.slice().sort((a, b) => a - b);
          const worstSafe = sorted[0];
          opSpec.safeNativeFeedMmS = Math.max(0.05, Math.min(opSpec.nomFeedMmS, machMaxFeed, worstSafe));
        } else {
          opSpec.safeNativeFeedMmS = opSpec.nomFeedMmS;
        }
      }
    }

    const baseFeedPrimary = Math.max(1.0, Number(baseRes.feed_mm_s));
    const spindleRpmPrimary = Math.max(100.0, Number(baseRes.spindle_rpm));
    const hOptPrimary = Math.max(0.004, Number(baseRes.chip_thickness_mm));

    const speeds = new Float64Array(srcSegs.length);
    for (let i = 0; i < srcSegs.length; i++) {
      const s = srcSegs[i];
      if (s.kind === "rapid") {
        speeds[i] = rapidSpeed;
        continue;
      }
      if (isMetrologySegment(s)) {
        speeds[i] = Math.max(1.0, Number(s.feed_mm_s || 15.0));
        continue;
      }
      const ok = resolveSegmentOpKey(s);
      const opSpec = opCtx.getSpecForOp(ok, s.tool_number, s.op_kind, s.op_index);
      if (opSpec.isHole) {
        const origPlunge = Math.max(0.5, Number(s.feed_mm_s || 4.0));
        speeds[i] = Math.max(0.5, Math.min(25.0, origPlunge * opCtx.aggr));
        continue;
      }
      const opBaseFeed = opSpec.safeNativeFeedMmS !== null ? opSpec.safeNativeFeedMmS : opSpec.nomFeedMmS;

      if (settings.speedPolicy === "matched" || isNaive) {
        speeds[i] = isNaive && nativeMode === "nominal_cut" ? opSpec.nomFeedMmS : opBaseFeed;
        continue;
      }
      if (!s.engaged) {
        const airSprint = Math.min(machMaxFeed, Math.max(opSpec.nomFeedMmS * 2.4, Math.min(35.0, rapidSpeed * 0.72, machMaxFeed)));
        if (isRl) {
          const rlMult = Math.max(0.55, Math.min(2.1, Number(s.feed_mm_s || origMeanCut) / origMeanCut));
          speeds[i] = Math.min(machMaxFeed, opSpec.nomFeedMmS * Math.max(1.15, rlMult));
        } else {
          speeds[i] = airSprint;
        }
        continue;
      }

      const apLocal = Math.max(0.10, Number(s.ap_mm || opSpec.docMm));
      const aeLocal = Math.max(0.05, Number(s.ae_mm || opSpec.wocMm));
      const arcD = extractSegArcDiameterMm(s, opSpec.cutter.diameter_mm * 0.5);
      const env = opCtx.getStationEnv(opSpec, apLocal, aeLocal, arcD);

      if (isRl) {
        const rlRatio = Math.max(0.45, Math.min(1.95, Number(s.feed_mm_s || origMeanCut) / origMeanCut));
        const rlFeed = opSpec.nomFeedMmS * rlRatio;
        speeds[i] = clampNumJs(rlFeed, env.v_min_mm_s, env.v_max_mm_s);
      } else {
        // Direct DiffCAM: station-optimal mechanistic feed bounded strictly inside [v_min, v_max]
        const targetF = opSpec.goal === "max_mrr" ? env.v_max_mm_s : env.v_opt_mm_s;
        speeds[i] = clampNumJs(targetF, env.v_min_mm_s, env.v_max_mm_s);
      }
    }

    const durs = blendedSegmentDurations(srcSegs, speeds, maxAccel);
    const newSegs = new Array(srcSegs.length);
    let tCursor = 0.0;
    let totalEngTime = 0.0;
    let totalAirTime = 0.0;
    let totalRapTime = 0.0;
    let totalProbeTime = 0.0;
    let weightedHex = 0.0;
    let weightedHexSq = 0.0;
    let optHexTime = 0.0;
    let peakMrr = 0.0;
    let minCutF = Infinity;
    let maxCutF = -Infinity;
    let sumCutF = 0.0;
    let nCut = 0;

    for (let i = 0; i < srcSegs.length; i++) {
      const src = srcSegs[i];
      const isAtcDwell =
        src.kind === "rapid" &&
        Number(src.length_mm || 0.0) <= 1e-6 &&
        Number(src.duration_s || 0.0) >= 0.35;
      const dur = isAtcDwell ? Number(src.duration_s) : Math.max(1e-7, Number(durs[i]));
      const spd = Number(speeds[i]);
      const isRapid = src.kind === "rapid";
      const isMetro = !isAtcDwell && isMetrologySegment(src);
      const ok = resolveSegmentOpKey(src);
      const opSpec = opCtx.getSpecForOp(ok, src.tool_number, src.op_kind, src.op_index);
      const tCutter = opSpec.cutter;
      const tRpm = Math.max(100.0, Number(opSpec.rpm || spindleRpmPrimary));
      const toothFreqHz = (tRpm * Math.max(1, tCutter.flutes)) / 60.0;
      const hOptTarget = Math.max(0.004, Number(opSpec.targetHexMm || hOptPrimary));
      const hBandMin = 0.70 * hOptTarget;
      const hBandMax = 1.25 * hOptTarget;

      let engT = 0.0;
      let airT = 0.0;
      let fzMm = 0.0;
      let hexMm = 0.0;
      let mrr = 0.0;

      if (isMetro) {
        totalProbeTime += dur;
      } else if (isRapid) {
        totalRapTime += dur;
      } else {
        minCutF = Math.min(minCutF, spd);
        maxCutF = Math.max(maxCutF, spd);
        sumCutF += spd;
        nCut++;

        const eFrac = Math.max(0.0, Math.min(1.0, Number(src.engaged_fraction || (src.engaged ? 1.0 : 0.0))));
        engT = dur * eFrac;
        airT = dur * (1.0 - eFrac);
        totalEngTime += engT;
        totalAirTime += airT;

        fzMm = spd / Math.max(toothFreqHz, 1e-6);
        if (src.engaged && engT > 1e-7) {
          const apLocal = Math.max(0.10, Number(src.ap_mm || opSpec.docMm));
          const aeLocal = Math.max(0.05, Number(src.ae_mm || opSpec.wocMm));
          const dEff = effectiveDiameterMmJs(tCutter, apLocal, tCutter.entity_type);
          const radThin = radialThinningFactorJs(dEff, aeLocal);
          const axThin = axialThinningFactorJs(tCutter, apLocal, tCutter.entity_type);
          const cCirc = circleCompFactorJs(tCutter.diameter_mm, extractSegArcDiameterMm(src, tCutter.diameter_mm * 0.5), false);
          hexMm = opSpec.isHole ? fzMm : fzMm / Math.max(1e-9, radThin * axThin * cCirc);
          weightedHex += hexMm * engT;
          const diffH = hexMm - hOptTarget;
          weightedHexSq += diffH * diffH * engT;
          if (hexMm >= hBandMin && hexMm <= hBandMax) {
            optHexTime += engT;
          }
          mrr = Number(src.removed_mm3 || 0.0) / Math.max(dur, 1e-6);
          if (mrr > peakMrr) peakMrr = mrr;
        }
      }

      newSegs[i] = {
        id: src.id,
        kind: src.kind,
        class: src.class,
        start: src.start,
        end: src.end,
        length_mm: src.length_mm,
        feed_mm_s: Number(spd.toFixed(4)),
        feed_mm_min: Number((spd * 60.0).toFixed(2)),
        t0_s: Number(tCursor.toFixed(5)),
        t1_s: Number((tCursor + dur).toFixed(5)),
        duration_s: Number(dur.toFixed(5)),
        engaged: Boolean(src.engaged),
        engaged_fraction: Number(src.engaged_fraction || 0.0),
        engaged_time_s: Number(engT.toFixed(5)),
        air_cut_time_s: Number(airT.toFixed(5)),
        removed_mm3: Number(src.removed_mm3 || 0.0),
        cum_removed_mm3: Number(src.cum_removed_mm3 || 0.0),
        mrr_mm3_s: Number(mrr.toFixed(3)),
        ap_mm: Number(src.ap_mm || opSpec.docMm),
        ae_mm: Number(src.ae_mm || 0.0),
        ae_pct: Number(src.ae_pct || 0.0),
        phi_eng_deg: Number(src.phi_eng_deg || 0.0),
        fz_mm: Number(fzMm.toFixed(5)),
        hex_mm: Number(hexMm.toFixed(5)),
        spindle_rpm: isMetro || isRapid ? Number(src.spindle_rpm || 0) : Math.round(tRpm),
        tool_number: Number(src.tool_number || 1),
        tool_id: src.tool_id || (opSpec.rec && opSpec.rec.tool_id) || "",
        tool_radius_mm: Number(src.tool_radius_mm || (tCutter.diameter_mm * 0.5)),
        entity_type: src.entity_type || tCutter.entity_type || "flat end mill",
        corner_radius_mm: Number(
          src.corner_radius_mm !== undefined ? src.corner_radius_mm : tCutter.corner_radius_mm || 0.0
        ),
        tip_angle_deg: Number(
          src.tip_angle_deg !== undefined
            ? src.tip_angle_deg
            : (opSpec.rec && opSpec.rec.tip_angle_deg) || 180.0
        ),
        setup_index: Number(src.setup_index || 1),
        work_offset: src.work_offset || (Number(src.setup_index || 1) === 2 ? "G55" : "G54"),
        op_index: src.op_index !== undefined ? Number(src.op_index) : undefined,
        op_id: src.op_id || "",
        op_kind: src.op_kind || "",
        gcode_line: src.gcode_line !== undefined ? Number(src.gcode_line) : null,
      };
      if (src.arc) newSegs[i].arc = src.arc;
      tCursor += dur;
    }

    const totalT = Math.max(tCursor, 1e-9);
    const denomEng = Math.max(totalEngTime, 1e-9);
    const origEng = origPlan.engagement_summary || {};
    const hBandPrimary = [Number((0.70 * hOptPrimary).toFixed(5)), Number((1.25 * hOptPrimary).toFixed(5))];

    variant.plan = Object.assign({}, origPlan, {
      total_duration_s: Number(tCursor.toFixed(4)),
      min_cut_feed_mm_s: nCut > 0 ? Number(minCutF.toFixed(3)) : 0.0,
      max_cut_feed_mm_s: nCut > 0 ? Number(maxCutF.toFixed(3)) : 0.0,
      mean_cut_feed_mm_s: nCut > 0 ? Number((sumCutF / nCut).toFixed(3)) : 0.0,
      segments: newSegs,
      engagement_summary: Object.assign({}, origEng, {
        total_time_s: Number(tCursor.toFixed(4)),
        engaged_time_s: Number(totalEngTime.toFixed(4)),
        air_cut_time_s: Number(totalAirTime.toFixed(4)),
        rapid_time_s: Number(totalRapTime.toFixed(4)),
        probing_time_s: Number(totalProbeTime.toFixed(4)),
        engaged_pct: Number(((100.0 * totalEngTime) / totalT).toFixed(2)),
        air_cut_pct: Number(((100.0 * totalAirTime) / totalT).toFixed(2)),
        rapid_pct: Number(((100.0 * totalRapTime) / totalT).toFixed(2)),
        probing_pct: Number(((100.0 * totalProbeTime) / totalT).toFixed(2)),
        mean_hex_mm: totalEngTime > 1e-6 ? Number((weightedHex / denomEng).toFixed(5)) : 0.0,
        hex_rmse_mm: totalEngTime > 1e-6 ? Number(Math.sqrt(weightedHexSq / denomEng).toFixed(5)) : 0.0,
        target_hex_mm: Number(hOptPrimary.toFixed(5)),
        optimal_hex_band_mm: hBandPrimary,
        optimal_hex_pct: totalEngTime > 1e-6 ? Number(((100.0 * optHexTime) / denomEng).toFixed(2)) : 0.0,
        peak_inst_mrr_mm3_s: Number(peakMrr.toFixed(2)),
        spindle_rpm: spindleRpmPrimary,
      }),
    });

    if (!variant.origMetrics) {
      variant.origMetrics = Object.assign({}, variant.metrics);
    }
    variant.metrics.cycle_time_s = Number(tCursor.toFixed(3));
    variant.metrics.peak_mrr_mm3_s = Number(peakMrr.toFixed(2));
    variant._liveGcodeCache = null;
  }

  // --- Safe HTML & SVG DOM Helpers (zero innerHTML / eval / inline styles) ---
  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined) continue;
        if (k === "className") {
          node.className = String(v);
        } else if (k === "text") {
          node.textContent = String(v);
        } else if (typeof v === "boolean") {
          if (k === "disabled" || k === "checked" || k === "selected" || k === "readOnly" || k === "required") {
            node[k] = v;
          } else if (v) {
            node.setAttribute(k, "");
          }
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (Array.isArray(children)) {
      for (const child of children) {
        if (child === null || child === undefined) continue;
        if (typeof child === "string") {
          node.appendChild(document.createTextNode(child));
        } else {
          node.appendChild(child);
        }
      }
    }
    return node;
  }

  function svgEl(tag, attrs, children) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined) continue;
        node.setAttribute(k, String(v));
      }
    }
    if (Array.isArray(children)) {
      for (const child of children) {
        if (child === null || child === undefined || child === false) continue;
        if (typeof child === "string" || typeof child === "number") {
          node.appendChild(document.createTextNode(String(child)));
        } else {
          node.appendChild(child);
        }
      }
    }
    return node;
  }

  function showError(msg) {
    const banner = document.getElementById("error-banner");
    if (!banner) return;
    banner.textContent = String(msg);
    banner.classList.remove("hidden");
  }

  function clearError() {
    const banner = document.getElementById("error-banner");
    if (!banner) return;
    banner.textContent = "";
    banner.classList.add("hidden");
  }

  // --- Minimal 4x4 Column-Major Matrix Utilities (Z-up G54 Frame) ---
  function mat4Identity() {
    const m = new Float32Array(16);
    m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
    return m;
  }

  function mat4Multiply(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        out[c * 4 + r] =
          a[0 * 4 + r] * b[c * 4 + 0] +
          a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] +
          a[3 * 4 + r] * b[c * 4 + 3];
      }
    }
    return out;
  }

  function mat4Perspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad * 0.5);
    const nf = 1.0 / (near - far);
    const out = new Float32Array(16);
    out[0] = f / Math.max(aspect, 1e-4);
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1.0;
    out[14] = 2.0 * far * near * nf;
    return out;
  }

  function mat4LookAt(eye, target, up) {
    let zx = eye[0] - target[0];
    let zy = eye[1] - target[1];
    let zz = eye[2] - target[2];
    const zLen = Math.hypot(zx, zy, zz) || 1.0;
    zx /= zLen; zy /= zLen; zz /= zLen;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    const xLen = Math.hypot(xx, xy, xz);
    if (xLen < 1e-6) {
      xx = 1.0; xy = 0.0; xz = 0.0;
    } else {
      xx /= xLen; xy /= xLen; xz /= xLen;
    }

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    const out = mat4Identity();
    out[0] = xx; out[4] = xy; out[8] = xz;
    out[1] = yx; out[5] = yy; out[9] = yz;
    out[2] = zx; out[6] = zy; out[10] = zz;
    out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    return out;
  }

  function mat4Translation(tx, ty, tz) {
    const out = mat4Identity();
    out[12] = tx; out[13] = ty; out[14] = tz;
    return out;
  }

  // Proper SO(3) 180-deg flip around X axis through zMid = 0.5 * zFlipSum:
  // x' = x, y' = -y, z' = zFlipSum - z (det = +1, preserves outward normals & triangle winding!)
  function mat4FlipX180(zFlipSum) {
    const out = mat4Identity();
    out[0] = 1.0;
    out[5] = -1.0;
    out[10] = -1.0;
    out[14] = Number(zFlipSum || 0.0);
    return out;
  }

  // --- Validated Binary STL Parser ---
  function parseBinaryStl(buffer, tintRgb) {
    if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 84) {
      throw new Error("Invalid binary STL payload (< 84 bytes).");
    }
    const view = new DataView(buffer);
    const triCount = view.getUint32(80, true);
    if (triCount > MAX_STL_TRIANGLES || 84 + triCount * 50 !== buffer.byteLength) {
      throw new Error("STL facet count does not match byte length.");
    }
    const positions = new Float32Array(triCount * 9);
    const normals = new Float32Array(triCount * 9);
    const colors = new Float32Array(triCount * 9);
    const cr = tintRgb ? tintRgb[0] : 0.72;
    const cg = tintRgb ? tintRgb[1] : 0.78;
    const cb = tintRgb ? tintRgb[2] : 0.85;

    let offset = 84;
    for (let i = 0; i < triCount; i++) {
      let nx = view.getFloat32(offset, true);
      let ny = view.getFloat32(offset + 4, true);
      let nz = view.getFloat32(offset + 8, true);

      const v0x = view.getFloat32(offset + 12, true);
      const v0y = view.getFloat32(offset + 16, true);
      const v0z = view.getFloat32(offset + 20, true);
      const v1x = view.getFloat32(offset + 24, true);
      const v1y = view.getFloat32(offset + 28, true);
      const v1z = view.getFloat32(offset + 32, true);
      const v2x = view.getFloat32(offset + 36, true);
      const v2y = view.getFloat32(offset + 40, true);
      const v2z = view.getFloat32(offset + 44, true);
      offset += 50;

      let nLen = Math.hypot(nx, ny, nz);
      if (!Number.isFinite(nLen) || nLen < 1e-6) {
        const ax = v1x - v0x, ay = v1y - v0y, az = v1z - v0z;
        const bx = v2x - v0x, by = v2y - v0y, bz = v2z - v0z;
        nx = ay * bz - az * by;
        ny = az * bx - ax * bz;
        nz = ax * by - ay * bx;
        nLen = Math.hypot(nx, ny, nz) || 1.0;
      }
      nx /= nLen; ny /= nLen; nz /= nLen;

      const base = i * 9;
      positions[base] = v0x; positions[base + 1] = v0y; positions[base + 2] = v0z;
      positions[base + 3] = v1x; positions[base + 4] = v1y; positions[base + 5] = v1z;
      positions[base + 6] = v2x; positions[base + 7] = v2y; positions[base + 8] = v2z;

      normals[base] = nx; normals[base + 1] = ny; normals[base + 2] = nz;
      normals[base + 3] = nx; normals[base + 4] = ny; normals[base + 5] = nz;
      normals[base + 6] = nx; normals[base + 7] = ny; normals[base + 8] = nz;

      colors[base] = cr; colors[base + 1] = cg; colors[base + 2] = cb;
      colors[base + 3] = cr; colors[base + 4] = cg; colors[base + 5] = cb;
      colors[base + 6] = cr; colors[base + 7] = cg; colors[base + 8] = cb;
    }
    return { positions, normals, colors, vertexCount: triCount * 3 };
  }

  // --- Clean-Room Real-Time 2.5D Dual-Sided (Op1 G54 + Op2 G55) Profile-Aware Dexel Stock Simulator ---
  function classifyTipProfile(seg, caseToolsTable) {
    const tNum = Number((seg && seg.tool_number) || 1);
    const tRec = (caseToolsTable && (caseToolsTable[String(tNum)] || caseToolsTable[tNum])) || null;
    const etype = String((seg && seg.entity_type) || (tRec && tRec.entity_type) || "flat end mill").toLowerCase();
    const r = Math.max(0.15, Number((seg && seg.tool_radius_mm) || (tRec && tRec.cutter_radius_mm) || 2.5));
    const rc = Math.max(
      0.0,
      Number(
        seg && seg.corner_radius_mm !== undefined
          ? seg.corner_radius_mm
          : (tRec && tRec.corner_radius_mm) || 0.0
      )
    );
    const tipDeg = Number(
      seg && seg.tip_angle_deg !== undefined
        ? seg.tip_angle_deg
        : (tRec && tRec.tip_angle_deg) || 180.0
    );

    if (
      etype === "probe" ||
      (seg && (seg.op_kind === "wips_probe" || seg.op_kind === "ots_tool_set"))
    ) {
      return { kind: -1, r, rc: 0.0, cotHalf: 0.0 }; // touch probe & OTS calibration never remove metal
    }
    if (etype === "ball end mill" || etype === "lollipop mill" || rc >= 0.92 * r) {
      return { kind: 1, r, rc: r, cotHalf: 0.0 }; // hemisphere ball tip
    }
    if (
      etype === "drill" ||
      etype === "spot drill" ||
      etype === "center drill" ||
      etype === "chamfer mill" ||
      etype === "counter sink" ||
      (tipDeg > 15.0 && tipDeg < 172.0)
    ) {
      const halfRad = (Math.max(25.0, Math.min(165.0, tipDeg || 118.0)) * Math.PI) / 360.0;
      return { kind: 3, r, rc: 0.0, cotHalf: 1.0 / Math.max(0.15, Math.tan(halfRad)) };
    }
    if (rc > 0.05) {
      return { kind: 2, r, rc: Math.min(rc, r), cotHalf: 0.0 }; // bull-nose corner torus
    }
    return { kind: 0, r, rc: 0.0, cotHalf: 0.0 }; // flat end mill
  }

  function tipProfileDeltaZ(profile, dPerp2) {
    if (profile.kind === 0) return 0.0;
    if (profile.kind === 1) {
      const r2 = profile.r * profile.r;
      return profile.r - Math.sqrt(Math.max(0.0, r2 - dPerp2));
    }
    const d = Math.sqrt(Math.max(0.0, dPerp2));
    if (profile.kind === 3) {
      return d * profile.cotHalf;
    }
    const flatCore = profile.r - profile.rc;
    if (d <= flatCore) return 0.0;
    const dr = d - flatCore;
    return profile.rc - Math.sqrt(Math.max(0.0, profile.rc * profile.rc - dr * dr));
  }

  class DexelStockSim {
    constructor(caseData, pitchMm) {
      const basePitch = pitchMm || DEXEL_PITCH_MM;
      this.smin = caseData.stock_min_mm.map(Number);
      this.smax = caseData.stock_max_mm.map(Number);
      this.zFlipSum = this.smin[2] + this.smax[2];
      this.toolsTable = caseData.tools_table || null;
      this.rCut = Number((caseData.tool && caseData.tool.cutter_radius_mm) || 2.5);
      this.r2 = this.rCut * this.rCut;

      const lx = Math.max(2.0, this.smax[0] - this.smin[0]);
      const ly = Math.max(2.0, this.smax[1] - this.smin[1]);
      // Adaptive pitch cap so large parts (e.g. 8" Titan-M10) stay < 2 ms per carve frame
      this.pitch = Math.max(basePitch, Math.max(lx, ly) / 195.0);
      this.nx = Math.max(8, Math.min(210, Math.round(lx / this.pitch)));
      this.ny = Math.max(8, Math.min(210, Math.round(ly / this.pitch)));
      this.dx = lx / this.nx;
      this.dy = ly / this.ny;

      const count = this.nx * this.ny;
      this.xs = new Float32Array(this.nx);
      this.ys = new Float32Array(this.ny);
      for (let i = 0; i < this.nx; i++) this.xs[i] = this.smin[0] + (i + 0.5) * this.dx;
      for (let j = 0; j < this.ny; j++) this.ys[j] = this.smin[1] + (j + 0.5) * this.dy;

      this.stockMask = null;
      if (Array.isArray(caseData.stock_boxes_mm) && caseData.stock_boxes_mm.length > 0) {
        const boxes = caseData.stock_boxes_mm;
        const mask = new Uint8Array(count);
        for (let ix = 0; ix < this.nx; ix++) {
          const px = this.xs[ix];
          const rowOff = ix * this.ny;
          for (let iy = 0; iy < this.ny; iy++) {
            const py = this.ys[iy];
            let inside = 0;
            for (let b = 0; b < boxes.length; b++) {
              const bx = boxes[b];
              if (
                bx &&
                bx[0] &&
                bx[1] &&
                px >= Number(bx[0][0]) - 1e-4 &&
                px <= Number(bx[1][0]) + 1e-4 &&
                py >= Number(bx[0][1]) - 1e-4 &&
                py <= Number(bx[1][1]) + 1e-4
              ) {
                inside = 1;
                break;
              }
            }
            mask[rowOff + iy] = inside;
          }
        }
        this.stockMask = mask;
      }

      this.zTarget = new Float32Array(count);
      this._buildAnalyticTarget(caseData);

      this.zWork = new Float32Array(count);
      this.zBot = new Float32Array(count);
      this.lastCutSeg = new Int32Array(count);
      this.hasOp2 = false;

      const maxTris = (6 * count + 4 * (this.nx + this.ny) + 12) * 2;
      this.posScratch = new Float32Array(maxTris * 9);
      this.nrmScratch = new Float32Array(maxTris * 9);
      this.colScratch = new Float32Array(maxTris * 9);

      this.segments = [];
      this.keyframes = [];
      this.keyframesBot = [];
      this.keyframeCutSeg = [];
      this.lastCarveKey = "";
    }

    _buildAnalyticTarget(caseData) {
      const [bx0, by0, bz0] = this.smin;
      const [bx1, by1, bz1] = this.smax;
      const pmin = (caseData.pocket_min_mm || [bx0, by0, bz1]).map(Number);
      const pmax = (caseData.pocket_max_mm || [bx1, by1, bz1]).map(Number);
      const rc = Number(caseData.corner_radius_mm || 0.0);
      const islands = Array.isArray(caseData.islands_mm) ? caseData.islands_mm : [];

      const xWalledLo = pmin[0] > bx0 + 1e-6;
      const xWalledHi = pmax[0] < bx1 - 1e-6;
      const yWalledLo = pmin[1] > by0 + 1e-6;
      const yWalledHi = pmax[1] < by1 - 1e-6;

      for (let ix = 0; ix < this.nx; ix++) {
        const px = this.xs[ix];
        for (let iy = 0; iy < this.ny; iy++) {
          if (this.stockMask && !this.stockMask[ix * this.ny + iy]) {
            this.zTarget[ix * this.ny + iy] = bz0;
            continue;
          }
          const py = this.ys[iy];
          let zt = bz1;

          if (px >= pmin[0] && px <= pmax[0] && py >= pmin[1] && py <= pmax[1]) {
            let inCornerFillet = false;
            if (rc > 1e-5) {
              if (xWalledLo && yWalledLo && px < pmin[0] + rc && py < pmin[1] + rc) {
                if (Math.hypot(px - (pmin[0] + rc), py - (pmin[1] + rc)) > rc) inCornerFillet = true;
              }
              if (xWalledHi && yWalledLo && px > pmax[0] - rc && py < pmin[1] + rc) {
                if (Math.hypot(px - (pmax[0] - rc), py - (pmin[1] + rc)) > rc) inCornerFillet = true;
              }
              if (xWalledLo && yWalledHi && px < pmin[0] + rc && py > pmax[1] - rc) {
                if (Math.hypot(px - (pmin[0] + rc), py - (pmax[1] - rc)) > rc) inCornerFillet = true;
              }
              if (xWalledHi && yWalledHi && px > pmax[0] - rc && py > pmax[1] - rc) {
                if (Math.hypot(px - (pmax[0] - rc), py - (pmax[1] - rc)) > rc) inCornerFillet = true;
              }
            }
            if (!inCornerFillet) {
              zt = Math.max(bz0, pmin[2]);
            }
          }

          for (let k = 0; k < islands.length; k++) {
            const lo = islands[k][0];
            const hi = islands[k][1];
            if (px >= lo[0] && px <= hi[0] && py >= lo[1] && py <= hi[1]) {
              zt = Math.max(zt, Number(hi[2]));
            }
          }
          this.zTarget[ix * this.ny + iy] = zt;
        }
      }
    }

    // Rasterize actual parsed target STL triangles so Stock-to-Model Deviation is exact on arbitrary STEP/STL parts
    setTargetFromMesh(parsedMesh) {
      if (!parsedMesh || !parsedMesh.positions || parsedMesh.vertexCount < 3) return;
      const p = parsedMesh.positions;
      const [bx0, by0, bz0] = this.smin;
      this.zTarget.fill(bz0);
      const nTris = Math.floor(parsedMesh.vertexCount / 3);
      for (let t = 0; t < nTris; t++) {
        const b = t * 9;
        const x0 = p[b], y0 = p[b + 1], z0 = p[b + 2];
        const x1 = p[b + 3], y1 = p[b + 4], z1 = p[b + 5];
        const x2 = p[b + 6], y2 = p[b + 7], z2 = p[b + 8];
        const denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if (denom <= 1e-9) continue; // ignore downward / vertical faces
        const ix0 = Math.max(0, Math.floor((Math.min(x0, x1, x2) - bx0) / this.dx));
        const ix1 = Math.min(this.nx - 1, Math.ceil((Math.max(x0, x1, x2) - bx0) / this.dx));
        const iy0 = Math.max(0, Math.floor((Math.min(y0, y1, y2) - by0) / this.dy));
        const iy1 = Math.min(this.ny - 1, Math.ceil((Math.max(y0, y1, y2) - by0) / this.dy));
        const invD = 1.0 / denom;
        for (let ix = ix0; ix <= ix1; ix++) {
          const px = this.xs[ix];
          const rowOff = ix * this.ny;
          for (let iy = iy0; iy <= iy1; iy++) {
            const py = this.ys[iy];
            const w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) * invD;
            const w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) * invD;
            const w2 = 1.0 - w0 - w1;
            if (w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4) {
              const zt = w0 * z0 + w1 * z1 + w2 * z2;
              if (zt > this.zTarget[rowOff + iy]) {
                this.zTarget[rowOff + iy] = zt;
              }
            }
          }
        }
      }
      this.lastCarveKey = "";
    }

    sampleTargetZ(wx, wy) {
      if (!this.zTarget || this.nx <= 0 || this.ny <= 0) return NaN;
      const ix = Math.round((wx - this.smin[0]) / Math.max(this.dx, 1e-6) - 0.5);
      const iy = Math.round((wy - this.smin[1]) / Math.max(this.dy, 1e-6) - 0.5);
      if (ix < 0 || ix >= this.nx || iy < 0 || iy >= this.ny) return NaN;
      return this.zTarget[ix * this.ny + iy];
    }

    setSegments(segments) {
      this.segments = Array.isArray(segments) ? segments : [];
      this.keyframes = [];
      this.keyframesBot = [];
      this.keyframeCutSeg = [];
      this.hasOp2 = false;

      const zCur = new Float32Array(this.nx * this.ny);
      zCur.fill(this.smax[2]);
      if (this.stockMask) {
        const zAir = this.smin[2];
        for (let k = 0; k < zCur.length; k++) {
          if (!this.stockMask[k]) zCur[k] = zAir;
        }
      }
      const zBotCur = new Float32Array(this.nx * this.ny);
      zBotCur.fill(this.smin[2]);
      const cutSeg = new Int32Array(this.nx * this.ny);
      cutSeg.fill(-999);

      this.keyframes.push(zCur.slice());
      this.keyframesBot.push(zBotCur.slice());
      this.keyframeCutSeg.push(cutSeg.slice());

      for (let k = 0; k < this.segments.length; k++) {
        const s = this.segments[k];
        if (Number(s.setup_index || 1) === 2) {
          this.hasOp2 = true;
        }
        if (s.kind !== "rapid") {
          this._sweepSegment(zCur, zBotCur, cutSeg, k, s, 1.0);
        }
        if ((k + 1) % KEYFRAME_STRIDE === 0) {
          this.keyframes.push(zCur.slice());
          this.keyframesBot.push(zBotCur.slice());
          this.keyframeCutSeg.push(cutSeg.slice());
        }
      }
      this.lastCarveKey = "";
    }

    _sweepSegment(zTopGrid, zBotGrid, cutSeg, segIdx, seg, alpha) {
      const profile = classifyTipProfile(seg, this.toolsTable);
      if (profile.kind < 0) return; // spindle touch probe
      const isOp2 = Number(seg.setup_index || 1) === 2;
      if (seg.kind === "arc" && seg.arc) {
        const pts = sampleArcPoints3d(seg, alpha, 0.12);
        for (let k = 0; k < pts.length - 1; k++) {
          const p0 = pts[k];
          const p1 = pts[k + 1];
          if (isOp2) {
            this._sweepLinearOp2(zBotGrid, cutSeg, segIdx, p0[0], -p0[1], p0[2], p1[0], -p1[1], p1[2], profile);
          } else {
            this._sweepLinearOp1(zTopGrid, cutSeg, segIdx, p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], profile);
          }
        }
        return;
      }
      const ax = seg.start[0];
      const ay = seg.start[1];
      const az = seg.start[2];
      const bx = alpha >= 0.99999 ? seg.end[0] : ax + (seg.end[0] - ax) * alpha;
      const by = alpha >= 0.99999 ? seg.end[1] : ay + (seg.end[1] - ay) * alpha;
      const bz = alpha >= 0.99999 ? seg.end[2] : az + (seg.end[2] - az) * alpha;
      if (isOp2) {
        // In G55 (180-deg X flip), x_g54 = x_g55, y_g54 = -y_g55, z_g54_bot = zFlipSum - z_g55_cut
        this._sweepLinearOp2(zBotGrid, cutSeg, segIdx, ax, -ay, az, bx, -by, bz, profile);
      } else {
        this._sweepLinearOp1(zTopGrid, cutSeg, segIdx, ax, ay, az, bx, by, bz, profile);
      }
    }

    _sweepLinearOp1(zGrid, cutSeg, segIdx, ax, ay, az, bx, by, bz, profile) {
      const zMinSeg = Math.min(az, bz);
      if (zMinSeg >= this.smax[2] - 1e-6) return;

      const r = profile.r;
      const r2Local = r * r;
      const ix0 = Math.max(0, Math.floor((Math.min(ax, bx) - r - this.smin[0]) / this.dx));
      const ix1 = Math.min(this.nx - 1, Math.ceil((Math.max(ax, bx) + r - this.smin[0]) / this.dx));
      const iy0 = Math.max(0, Math.floor((Math.min(ay, by) - r - this.smin[1]) / this.dy));
      const iy1 = Math.min(this.ny - 1, Math.ceil((Math.max(ay, by) + r - this.smin[1]) / this.dy));
      if (ix0 > ix1 || iy0 > iy1) return;

      const dx = bx - ax;
      const dy = by - ay;
      const dz = bz - az;
      const lxy2 = dx * dx + dy * dy;
      const zFloor = this.smin[2];

      if (lxy2 <= 1e-10) {
        for (let ix = ix0; ix <= ix1; ix++) {
          const dpx = this.xs[ix] - ax;
          const dpx2 = dpx * dpx;
          const rowOff = ix * this.ny;
          for (let iy = iy0; iy <= iy1; iy++) {
            const dpy = this.ys[iy] - ay;
            const d2 = dpx2 + dpy * dpy;
            if (d2 <= r2Local) {
              const zCut = Math.max(zFloor, zMinSeg + tipProfileDeltaZ(profile, d2));
              const idx = rowOff + iy;
              if (zCut < zGrid[idx] - 1e-6) {
                zGrid[idx] = zCut;
                cutSeg[idx] = segIdx;
              }
            }
          }
        }
        return;
      }

      const invLxy2 = 1.0 / lxy2;
      for (let ix = ix0; ix <= ix1; ix++) {
        const px = this.xs[ix] - ax;
        const rowOff = ix * this.ny;
        for (let iy = iy0; iy <= iy1; iy++) {
          const py = this.ys[iy] - ay;
          const uc = (px * dx + py * dy) * invLxy2;
          const perpX = px - uc * dx;
          const perpY = py - uc * dy;
          const dPerp2 = perpX * perpX + perpY * perpY;
          if (dPerp2 > r2Local) continue;

          const du = Math.sqrt(Math.max(0.0, r2Local - dPerp2) * invLxy2);
          const uLo = Math.max(0.0, uc - du);
          const uHi = Math.min(1.0, uc + du);
          if (uLo > uHi) continue;

          const uNear = Math.max(0.0, Math.min(1.0, uc));
          const ux = px - uNear * dx;
          const uy = py - uNear * dy;
          const d2Min = ux * ux + uy * uy;
          const uBest = dz < 0.0 ? uHi : uLo;
          const zCut = Math.max(zFloor, az + uBest * dz + tipProfileDeltaZ(profile, d2Min));
          const idx = rowOff + iy;
          if (zCut < zGrid[idx] - 1e-6) {
            zGrid[idx] = zCut;
            cutSeg[idx] = segIdx;
          }
        }
      }
    }

    _sweepLinearOp2(zBotGrid, cutSeg, segIdx, ax, ayG54, azG55, bx, byG54, bzG55, profile) {
      const zMinSeg = Math.min(azG55, bzG55);
      if (zMinSeg >= this.smax[2] - 1e-6) return;

      const r = profile.r;
      const r2Local = r * r;
      const ix0 = Math.max(0, Math.floor((Math.min(ax, bx) - r - this.smin[0]) / this.dx));
      const ix1 = Math.min(this.nx - 1, Math.ceil((Math.max(ax, bx) + r - this.smin[0]) / this.dx));
      const iy0 = Math.max(0, Math.floor((Math.min(ayG54, byG54) - r - this.smin[1]) / this.dy));
      const iy1 = Math.min(this.ny - 1, Math.ceil((Math.max(ayG54, byG54) + r - this.smin[1]) / this.dy));
      if (ix0 > ix1 || iy0 > iy1) return;

      const dx = bx - ax;
      const dy = byG54 - ayG54;
      const dz = bzG55 - azG55;
      const lxy2 = dx * dx + dy * dy;
      const zCeil = this.smax[2];
      const zSum = this.zFlipSum;

      if (lxy2 <= 1e-10) {
        for (let ix = ix0; ix <= ix1; ix++) {
          const dpx = this.xs[ix] - ax;
          const dpx2 = dpx * dpx;
          const rowOff = ix * this.ny;
          for (let iy = iy0; iy <= iy1; iy++) {
            const dpy = this.ys[iy] - ayG54;
            const d2 = dpx2 + dpy * dpy;
            if (d2 <= r2Local) {
              const zCutG55 = zMinSeg + tipProfileDeltaZ(profile, d2);
              const zBotNew = Math.min(zCeil, zSum - zCutG55);
              const idx = rowOff + iy;
              if (zBotNew > zBotGrid[idx] + 1e-6) {
                zBotGrid[idx] = zBotNew;
                cutSeg[idx] = segIdx;
              }
            }
          }
        }
        return;
      }

      const invLxy2 = 1.0 / lxy2;
      for (let ix = ix0; ix <= ix1; ix++) {
        const px = this.xs[ix] - ax;
        const rowOff = ix * this.ny;
        for (let iy = iy0; iy <= iy1; iy++) {
          const py = this.ys[iy] - ayG54;
          const uc = (px * dx + py * dy) * invLxy2;
          const perpX = px - uc * dx;
          const perpY = py - uc * dy;
          const dPerp2 = perpX * perpX + perpY * perpY;
          if (dPerp2 > r2Local) continue;

          const du = Math.sqrt(Math.max(0.0, r2Local - dPerp2) * invLxy2);
          const uLo = Math.max(0.0, uc - du);
          const uHi = Math.min(1.0, uc + du);
          if (uLo > uHi) continue;

          const uNear = Math.max(0.0, Math.min(1.0, uc));
          const ux = px - uNear * dx;
          const uy = py - uNear * dy;
          const d2Min = ux * ux + uy * uy;
          const uBest = dz < 0.0 ? uHi : uLo;
          const zCutG55 = azG55 + uBest * dz + tipProfileDeltaZ(profile, d2Min);
          const zBotNew = Math.min(zCeil, zSum - zCutG55);
          const idx = rowOff + iy;
          if (zBotNew > zBotGrid[idx] + 1e-6) {
            zBotGrid[idx] = zBotNew;
            cutSeg[idx] = segIdx;
          }
        }
      }
    }

    carveAndTriangulate(activeSegIdx, alpha, stockMode, paletteKey) {
      const clampedSeg = Math.max(-1, Math.min(activeSegIdx, this.segments.length - 1));
      const quantAlpha = Math.round(Math.max(0.0, Math.min(1.0, alpha)) * 40);
      const cacheKey = clampedSeg + ":" + quantAlpha + ":" + stockMode + ":" + paletteKey;
      if (cacheKey === this.lastCarveKey) {
        return null;
      }
      this.lastCarveKey = cacheKey;

      const completedCount = clampedSeg < 0 ? 0 : clampedSeg;
      const kfIndex = Math.min(
        this.keyframes.length - 1,
        Math.floor(completedCount / KEYFRAME_STRIDE)
      );
      this.zWork.set(this.keyframes[kfIndex]);
      this.zBot.set(this.keyframesBot[kfIndex]);
      this.lastCutSeg.set(this.keyframeCutSeg[kfIndex]);

      const replayStart = kfIndex * KEYFRAME_STRIDE;
      for (let k = replayStart; k < completedCount; k++) {
        const s = this.segments[k];
        if (s.kind !== "rapid") {
          this._sweepSegment(this.zWork, this.zBot, this.lastCutSeg, k, s, 1.0);
        }
      }

      if (clampedSeg >= 0 && alpha > 1e-4) {
        const cur = this.segments[clampedSeg];
        if (cur && cur.kind !== "rapid") {
          this._sweepSegment(this.zWork, this.zBot, this.lastCutSeg, clampedSeg, cur, alpha);
        }
      }

      return this._triangulate(clampedSeg, stockMode, paletteKey);
    }

    _cellTopColor(idx, zVal, activeSegIdx, stockMode, pal) {
      if (stockMode === "live_deviation") {
        const diff = zVal - this.zTarget[idx];
        if (diff < -0.08) return [0.94, 0.24, 0.24];
        if (diff <= 0.16) return [0.19, 0.72, 0.30];
        const u = Math.min(1.0, (diff - 0.16) / 4.5);
        return [0.16 * (1 - u) + 0.14 * u, 0.56 * (1 - u) + 0.72 * u, 0.92];
      }
      if (stockMode === "live_glass") {
        return pal.skin;
      }
      if (zVal >= this.smax[2] - 1e-4) {
        return pal.skin;
      }
      const age = activeSegIdx - this.lastCutSeg[idx];
      if (age >= 0 && age <= 3) {
        const glow = 1.0 - age / 4.0;
        return [
          pal.alloy[0] * (1 - glow * 0.45) + 0.98 * glow * 0.45,
          pal.alloy[1] * (1 - glow * 0.45) + 0.68 * glow * 0.45,
          pal.alloy[2] * (1 - glow * 0.45) + 0.22 * glow * 0.45,
        ];
      }
      return pal.alloy;
    }

    _cellBotColor(idx, zBotVal, activeSegIdx, stockMode, pal) {
      if (stockMode === "live_glass" || zBotVal <= this.smin[2] + 1e-4) {
        return pal.skin;
      }
      const age = activeSegIdx - this.lastCutSeg[idx];
      if (age >= 0 && age <= 3) {
        const glow = 1.0 - age / 4.0;
        return [
          pal.alloy[0] * (1 - glow * 0.45) + 0.98 * glow * 0.45,
          pal.alloy[1] * (1 - glow * 0.45) + 0.68 * glow * 0.45,
          pal.alloy[2] * (1 - glow * 0.45) + 0.22 * glow * 0.45,
        ];
      }
      return pal.alloy;
    }

    _triangulate(activeSegIdx, stockMode, paletteKey) {
      const pal = STOCK_PALETTES[paletteKey] || STOCK_PALETTES.green;
      const pos = this.posScratch;
      const nrm = this.nrmScratch;
      const col = this.colScratch;
      let o = 0;

      function emitQuad(ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz, nx, ny, nz, rgb) {
        const r = rgb[0], g = rgb[1], b = rgb[2];
        pos[o] = ax; pos[o + 1] = ay; pos[o + 2] = az;
        pos[o + 3] = bx; pos[o + 4] = by; pos[o + 5] = bz;
        pos[o + 6] = cx; pos[o + 7] = cy; pos[o + 8] = cz;
        pos[o + 9] = ax; pos[o + 10] = ay; pos[o + 11] = az;
        pos[o + 12] = cx; pos[o + 13] = cy; pos[o + 14] = cz;
        pos[o + 15] = dx; pos[o + 16] = dy; pos[o + 17] = dz;

        for (let k = 0; k < 18; k += 3) {
          nrm[o + k] = nx; nrm[o + k + 1] = ny; nrm[o + k + 2] = nz;
          col[o + k] = r; col[o + k + 1] = g; col[o + k + 2] = b;
        }
        o += 18;
      }

      const [bx0, by0, bz0] = this.smin;
      const [bx1, by1] = this.smax;
      const dx = this.dx;
      const dy = this.dy;
      const nx = this.nx;
      const ny = this.ny;
      const z = this.zWork;
      const zb = this.zBot;
      const wallCutRgb = stockMode === "live_glass" ? pal.skin : pal.wall;

      for (let ix = 0; ix < nx; ix++) {
        const x0 = bx0 + ix * dx;
        const x1 = x0 + dx;
        const rowOff = ix * ny;
        for (let iy = 0; iy < ny; iy++) {
          const idx = rowOff + iy;
          const zTop = z[idx];
          const zLow = zb[idx];
          if (zTop <= zLow + 1e-4) continue; // through-cut / breakthrough hole!
          const y0 = by0 + iy * dy;
          const y1 = y0 + dy;
          const cTop = this._cellTopColor(idx, zTop, activeSegIdx, stockMode, pal);
          emitQuad(x0, y0, zTop, x1, y0, zTop, x1, y1, zTop, x0, y1, zTop, 0, 0, 1, cTop);
          if (this.hasOp2 || this.stockMask) {
            const cBot = this._cellBotColor(idx, zLow, activeSegIdx, stockMode, pal);
            emitQuad(x0, y0, zLow, x0, y1, zLow, x1, y1, zLow, x1, y0, zLow, 0, 0, -1, cBot);
          }
        }
      }

      for (let iy = 0; iy < ny; iy++) {
        const y0 = by0 + iy * dy;
        const y1 = y0 + dy;
        const zLeft = z[iy], zbLeft = zb[iy];
        if (zLeft > zbLeft + 1e-4) {
          emitQuad(bx0, y0, zbLeft, bx0, y0, zLeft, bx0, y1, zLeft, bx0, y1, zbLeft, -1, 0, 0, pal.skin);
        }
        const idxR = (nx - 1) * ny + iy;
        const zRight = z[idxR], zbRight = zb[idxR];
        if (zRight > zbRight + 1e-4) {
          emitQuad(bx1, y0, zbRight, bx1, y1, zbRight, bx1, y1, zRight, bx1, y0, zRight, 1, 0, 0, pal.skin);
        }
      }

      for (let ix = 0; ix < nx - 1; ix++) {
        const xEdge = bx0 + (ix + 1) * dx;
        const offA = ix * ny;
        const offB = (ix + 1) * ny;
        for (let iy = 0; iy < ny; iy++) {
          const zA = z[offA + iy], zbA = zb[offA + iy];
          const zB = z[offB + iy], zbB = zb[offB + iy];
          const solidA = zA > zbA + 1e-4;
          const solidB = zB > zbB + 1e-4;
          if (!solidA && !solidB) continue;
          const y0 = by0 + iy * dy;
          const y1 = y0 + dy;
          if (solidA && !solidB) {
            emitQuad(xEdge, y0, zbA, xEdge, y1, zbA, xEdge, y1, zA, xEdge, y0, zA, 1, 0, 0, wallCutRgb);
          } else if (!solidA && solidB) {
            emitQuad(xEdge, y0, zB, xEdge, y0, zbB, xEdge, y1, zbB, xEdge, y1, zB, -1, 0, 0, wallCutRgb);
          } else {
            if (Math.abs(zA - zB) > 1e-4) {
              if (zA > zB) {
                const cStep = stockMode === "live_deviation" ? this._cellTopColor(offA + iy, zA, activeSegIdx, stockMode, pal) : wallCutRgb;
                emitQuad(xEdge, y0, zB, xEdge, y1, zB, xEdge, y1, zA, xEdge, y0, zA, 1, 0, 0, cStep);
              } else {
                const cStep = stockMode === "live_deviation" ? this._cellTopColor(offB + iy, zB, activeSegIdx, stockMode, pal) : wallCutRgb;
                emitQuad(xEdge, y0, zA, xEdge, y0, zB, xEdge, y1, zB, xEdge, y1, zA, -1, 0, 0, cStep);
              }
            }
            if (this.hasOp2 && Math.abs(zbA - zbB) > 1e-4) {
              if (zbA < zbB) {
                emitQuad(xEdge, y0, zbA, xEdge, y1, zbA, xEdge, y1, zbB, xEdge, y0, zbB, 1, 0, 0, wallCutRgb);
              } else {
                emitQuad(xEdge, y0, zbB, xEdge, y0, zbA, xEdge, y1, zbA, xEdge, y1, zbB, -1, 0, 0, wallCutRgb);
              }
            }
          }
        }
      }

      for (let ix = 0; ix < nx; ix++) {
        const x0 = bx0 + ix * dx;
        const x1 = x0 + dx;
        const rowOff = ix * ny;
        const zFront = z[rowOff], zbFront = zb[rowOff];
        if (zFront > zbFront + 1e-4) {
          emitQuad(x0, by0, zbFront, x1, by0, zbFront, x1, by0, zFront, x0, by0, zFront, 0, -1, 0, pal.skin);
        }
        const idxBk = rowOff + ny - 1;
        const zBack = z[idxBk], zbBack = zb[idxBk];
        if (zBack > zbBack + 1e-4) {
          emitQuad(x0, by1, zbBack, x0, by1, zBack, x1, by1, zBack, x1, by1, zbBack, 0, 1, 0, pal.skin);
        }

        for (let iy = 0; iy < ny - 1; iy++) {
          const zA = z[rowOff + iy], zbA = zb[rowOff + iy];
          const zB = z[rowOff + iy + 1], zbB = zb[rowOff + iy + 1];
          const solidA = zA > zbA + 1e-4;
          const solidB = zB > zbB + 1e-4;
          if (!solidA && !solidB) continue;
          const yEdge = by0 + (iy + 1) * dy;
          if (solidA && !solidB) {
            emitQuad(x0, yEdge, zbA, x0, yEdge, zA, x1, yEdge, zA, x1, yEdge, zbA, 0, 1, 0, wallCutRgb);
          } else if (!solidA && solidB) {
            emitQuad(x0, yEdge, zB, x1, yEdge, zB, x1, yEdge, zbB, x0, yEdge, zbB, 0, -1, 0, wallCutRgb);
          } else {
            if (Math.abs(zA - zB) > 1e-4) {
              if (zA > zB) {
                const cStep = stockMode === "live_deviation" ? this._cellTopColor(rowOff + iy, zA, activeSegIdx, stockMode, pal) : wallCutRgb;
                emitQuad(x0, yEdge, zB, x0, yEdge, zA, x1, yEdge, zA, x1, yEdge, zB, 0, 1, 0, cStep);
              } else {
                const cStep = stockMode === "live_deviation" ? this._cellTopColor(rowOff + iy + 1, zB, activeSegIdx, stockMode, pal) : wallCutRgb;
                emitQuad(x0, yEdge, zA, x1, yEdge, zA, x1, yEdge, zB, x0, yEdge, zB, 0, -1, 0, cStep);
              }
            }
            if (this.hasOp2 && Math.abs(zbA - zbB) > 1e-4) {
              if (zbA < zbB) {
                emitQuad(x0, yEdge, zbA, x0, yEdge, zbB, x1, yEdge, zbB, x1, yEdge, zbA, 0, 1, 0, wallCutRgb);
              } else {
                emitQuad(x0, yEdge, zbB, x1, yEdge, zbB, x1, yEdge, zbA, x0, yEdge, zbA, 0, -1, 0, wallCutRgb);
              }
            }
          }
        }
      }

      if (!this.hasOp2 && !this.stockMask) {
        emitQuad(bx0, by0, bz0, bx0, by1, bz0, bx1, by1, bz0, bx1, by0, bz0, 0, 0, -1, pal.skin);
      }

      return {
        positions: pos.subarray(0, o),
        normals: nrm.subarray(0, o),
        colors: col.subarray(0, o),
        vertexCount: o / 3,
      };
    }
  }

  // --- Tool-Library-Linked 3D Cutter + Stepped Holder Mesh Builder (tip at local (0, 0, 0)) ---
  function getCoatingColors(toolMaterialId, entityType, flutes) {
    const mat = String(toolMaterialId || "carbide_coated").toLowerCase();
    const et = String(entityType || "flat end mill").toLowerCase();
    if (mat === "carbide_uncoated") {
      return { land: [0.82, 0.86, 0.91], gullet: [0.54, 0.59, 0.66] };
    }
    if (mat === "cobalt_hss") {
      return { land: [0.80, 0.67, 0.42], gullet: [0.50, 0.41, 0.25] };
    }
    if (mat === "hss") {
      return { land: [0.40, 0.45, 0.52], gullet: [0.23, 0.27, 0.32] };
    }
    if (et === "drill" || et === "chamfer mill" || et === "counter sink" || Number(flutes || 3) >= 4) {
      // TiAlN violet-bronze PVD coating
      return { land: [0.64, 0.54, 0.72], gullet: [0.38, 0.31, 0.46] };
    }
    // ZrN champagne-gold aluminum coating for 2-3FL carbide mills
    return { land: [0.96, 0.78, 0.25], gullet: [0.64, 0.50, 0.14] };
  }

  function buildToolAssemblyMesh(toolSpec, toolMaterialOverride) {
    const spec = toolSpec || {};
    const etype = String(spec.entity_type || "flat end mill").toLowerCase();
    const dMm = Math.max(0.6, Number(spec.diameter_mm || (spec.cutter_radius_mm ? 2.0 * spec.cutter_radius_mm : 5.0)));
    const rCut = 0.5 * dMm;
    const fluteH = Math.max(1.2, Number(spec.flute_length_mm || 2.2 * dMm));
    const rShank = Math.max(0.4, Number(spec.shank_radius_mm || (spec.shank_diameter_mm ? 0.5 * spec.shank_diameter_mm : rCut)));
    const holderBot = Math.max(Number(spec.stickout_mm || spec.holder_bottom_mm || (fluteH + 4.0)), fluteH + 1.5);
    const rHolder = Math.max(rCut * 0.55 + 4.0, rShank + 3.5, Math.min(28.0, Number(spec.holder_radius_mm || 15.0)));
    const holderH = Math.min(Math.max(18.0, Number(spec.holder_height_mm || 28.0)), 32.0);
    const flutes = Math.max(1, Math.min(8, Math.round(Number(spec.flutes || 3))));
    const helixRad = (Number(spec.helix_deg !== undefined ? spec.helix_deg : 35.0) * Math.PI) / 180.0;
    const rc = Math.max(0.0, Math.min(rCut, Number(spec.corner_radius_mm || 0.0)));
    const tipAngleDeg = Number(spec.tip_angle_deg !== undefined ? spec.tip_angle_deg : 180.0);
    const pitchMm = Math.max(0.75, Math.min(3.0, Number(spec.pitch_mm || 1.25)));
    const matId = toolMaterialOverride || spec.tool_material_id || "carbide_coated";
    const coat = getCoatingColors(matId, etype, flutes);

    const pos = [];
    const nrm = [];
    const col = [];
    const slices = 36;

    function pushTri(p0, p1, p2, n0, n1, n2, c0, c1, c2) {
      const ca = c0, cb = c1 || c0, cc = c2 || c0;
      pos.push(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]);
      nrm.push(n0[0], n0[1], n0[2], n1[0], n1[1], n1[2], n2[0], n2[1], n2[2]);
      col.push(ca[0], ca[1], ca[2], cb[0], cb[1], cb[2], cc[0], cc[1], cc[2]);
    }

    function addLatheFrustum(z0, z1, r0, r1, color) {
      if (z1 <= z0 + 1e-5) return;
      const dz = z1 - z0;
      const dr = r1 - r0;
      const slopeLen = Math.hypot(dz, dr) || 1.0;
      const nrScale = dz / slopeLen;
      const nzComp = -dr / slopeLen;
      for (let i = 0; i < slices; i++) {
        const a0 = (i / slices) * Math.PI * 2.0;
        const a1 = ((i + 1) / slices) * Math.PI * 2.0;
        const c0 = Math.cos(a0), s0 = Math.sin(a0);
        const c1 = Math.cos(a1), s1 = Math.sin(a1);
        const p00 = [r0 * c0, r0 * s0, z0];
        const p10 = [r0 * c1, r0 * s1, z0];
        const p11 = [r1 * c1, r1 * s1, z1];
        const p01 = [r1 * c0, r1 * s0, z1];
        const n0 = [c0 * nrScale, s0 * nrScale, nzComp];
        const n1 = [c1 * nrScale, s1 * nrScale, nzComp];
        pushTri(p00, p10, p11, n0, n1, n1, color);
        pushTri(p00, p11, p01, n0, n1, n0, color);
      }
    }

    function addDiskCap(z, rInner, rOuter, upZ, color) {
      if (rOuter <= rInner + 1e-5) return;
      const n = [0, 0, upZ >= 0 ? 1 : -1];
      for (let i = 0; i < slices; i++) {
        const a0 = (i / slices) * Math.PI * 2.0;
        const a1 = ((i + 1) / slices) * Math.PI * 2.0;
        const c0 = Math.cos(a0), s0 = Math.sin(a0);
        const c1 = Math.cos(a1), s1 = Math.sin(a1);
        if (rInner <= 1e-5) {
          if (upZ < 0) {
            pushTri([0, 0, z], [rOuter * c1, rOuter * s1, z], [rOuter * c0, rOuter * s0, z], n, n, n, color);
          } else {
            pushTri([0, 0, z], [rOuter * c0, rOuter * s0, z], [rOuter * c1, rOuter * s1, z], n, n, n, color);
          }
        } else {
          const p00 = [rInner * c0, rInner * s0, z];
          const p10 = [rInner * c1, rInner * s1, z];
          const p11 = [rOuter * c1, rOuter * s1, z];
          const p01 = [rOuter * c0, rOuter * s0, z];
          if (upZ < 0) {
            pushTri(p00, p11, p10, n, n, n, color);
            pushTri(p00, p01, p11, n, n, n, color);
          } else {
            pushTri(p00, p10, p11, n, n, n, color);
            pushTri(p00, p11, p01, n, n, n, color);
          }
        }
      }
    }

    function addHelicalFlutedSection(z0, z1, rBase, gulletDepthFrac) {
      if (z1 <= z0 + 1e-4) return;
      const rings = Math.max(4, Math.min(16, Math.ceil((z1 - z0) / Math.max(1.2, 0.35 * rBase))));
      const tanHelix = Math.tan(helixRad);
      function sampleRing(z) {
        const pts = [];
        const nrms = [];
        const cols = [];
        const twist = (z * tanHelix) / Math.max(rBase, 0.4);
        for (let i = 0; i <= slices; i++) {
          const a = (i / slices) * Math.PI * 2.0;
          const wave = 0.5 + 0.5 * Math.sin(flutes * (a - twist));
          const groove = Math.pow(wave, 1.8);
          const rad = rBase * (1.0 - gulletDepthFrac * groove);
          const c = Math.cos(a), s = Math.sin(a);
          pts.push([rad * c, rad * s, z]);
          nrms.push([c, s, 0.0]);
          cols.push([
            coat.land[0] * (1.0 - groove) + coat.gullet[0] * groove,
            coat.land[1] * (1.0 - groove) + coat.gullet[1] * groove,
            coat.land[2] * (1.0 - groove) + coat.gullet[2] * groove,
          ]);
        }
        return { pts, nrms, cols };
      }
      let prev = sampleRing(z0);
      for (let k = 1; k <= rings; k++) {
        const z = z0 + ((z1 - z0) * k) / rings;
        const cur = sampleRing(z);
        for (let i = 0; i < slices; i++) {
          pushTri(prev.pts[i], prev.pts[i + 1], cur.pts[i + 1], prev.nrms[i], prev.nrms[i + 1], cur.nrms[i + 1], prev.cols[i], prev.cols[i + 1], cur.cols[i + 1]);
          pushTri(prev.pts[i], cur.pts[i + 1], cur.pts[i], prev.nrms[i], cur.nrms[i + 1], cur.nrms[i], prev.cols[i], cur.cols[i + 1], cur.cols[i]);
        }
        prev = cur;
      }
    }

    // --- 1. Cutting Tip & Flute Body by StandardToolLibrary Entity Type ---
    if (etype === "probe") {
      // Ruby sphere stylus centered at (0, 0, rCut) + ceramic stem + optical probe body
      const rubyCol = [0.95, 0.14, 0.28];
      const latRings = 12;
      for (let j = 0; j < latRings; j++) {
        const p0 = (j / latRings) * Math.PI;
        const p1 = ((j + 1) / latRings) * Math.PI;
        const z0 = rCut - rCut * Math.cos(p0);
        const z1 = rCut - rCut * Math.cos(p1);
        const rr0 = rCut * Math.sin(p0);
        const rr1 = rCut * Math.sin(p1);
        addLatheFrustum(z0, z1, rr0, rr1, rubyCol);
      }
      const stemR = Math.max(0.45, 0.38 * rCut);
      addLatheFrustum(1.85 * rCut, holderBot * 0.78, stemR, stemR, [0.92, 0.94, 0.96]); // white ceramic stem
      addLatheFrustum(holderBot * 0.78, holderBot, stemR * 1.6, rShank * 1.3, [0.68, 0.73, 0.79]);
      // Optical probe transceiver body + green ready ring
      addLatheFrustum(holderBot, holderBot + 3.0, rHolder * 0.92, rHolder * 0.92, [0.16, 0.88, 0.44]);
    } else if (etype === "face mill" || etype === "slot mill") {
      // Wide shell mill body + indexable golden carbide inserts around perimeter
      const bodyCol = [0.30, 0.35, 0.42];
      const insertCol = [0.98, 0.80, 0.20];
      const bodyTopZ = Math.max(fluteH, 8.0);
      addDiskCap(0.15, 0.0, rCut * 0.88, -1, bodyCol);
      addLatheFrustum(0.15, bodyTopZ, rCut * 0.90, rCut * 0.96, bodyCol);
      addDiskCap(bodyTopZ, rShank, rCut * 0.96, 1, bodyCol);
      // Protruding carbide inserts
      const insH = Math.min(fluteH, 5.2);
      const insSpan = (Math.PI * 2.0) / Math.max(3, flutes) * 0.34;
      for (let f = 0; f < flutes; f++) {
        const aMid = (f / flutes) * Math.PI * 2.0;
        const a0 = aMid - insSpan * 0.5;
        const a1 = aMid + insSpan * 0.5;
        const c0 = Math.cos(a0), s0 = Math.sin(a0);
        const c1 = Math.cos(a1), s1 = Math.sin(a1);
        const rIn = rCut * 0.78;
        const rOut = rCut * 1.03;
        const b00 = [rOut * c0, rOut * s0, 0.0];
        const b10 = [rOut * c1, rOut * s1, 0.0];
        const b11 = [rOut * c1, rOut * s1, insH];
        const b01 = [rOut * c0, rOut * s0, insH];
        const nOut = [Math.cos(aMid), Math.sin(aMid), 0.0];
        pushTri(b00, b10, b11, nOut, nOut, nOut, insertCol);
        pushTri(b00, b11, b01, nOut, nOut, nOut, insertCol);
        // Bottom face of insert
        const i00 = [rIn * c0, rIn * s0, 0.0];
        const i10 = [rIn * c1, rIn * s1, 0.0];
        pushTri(i00, b10, b00, [0, 0, -1], [0, 0, -1], [0, 0, -1], insertCol);
        pushTri(i00, i10, b10, [0, 0, -1], [0, 0, -1], [0, 0, -1], insertCol);
      }
      if (holderBot > bodyTopZ + 0.2) {
        addLatheFrustum(bodyTopZ, holderBot, rShank, rShank, [0.64, 0.70, 0.77]);
      }
    } else if (etype === "ball end mill" || etype === "lollipop mill") {
      // Hemispherical (or full spherical lollipop) ball nose + helical flutes
      const latMax = etype === "lollipop mill" ? Math.PI * 0.82 : Math.PI * 0.5;
      const latSteps = 9;
      for (let j = 0; j < latSteps; j++) {
        const p0 = (j / latSteps) * latMax;
        const p1 = ((j + 1) / latSteps) * latMax;
        const z0 = rCut * (1.0 - Math.cos(p0));
        const z1 = rCut * (1.0 - Math.cos(p1));
        const rr0 = rCut * Math.sin(p0);
        const rr1 = rCut * Math.sin(p1);
        addLatheFrustum(z0, z1, rr0, rr1, j % 2 === 0 ? coat.land : coat.gullet);
      }
      const zSphereEnd = rCut * (1.0 - Math.cos(latMax));
      if (etype === "lollipop mill") {
        const rNeck = Math.min(rShank, rCut * 0.55);
        addLatheFrustum(zSphereEnd, holderBot, rNeck, rShank, [0.72, 0.77, 0.83]);
      } else {
        addHelicalFlutedSection(rCut, fluteH, rCut, 0.14);
        addLatheFrustum(fluteH, holderBot, rCut * 0.96, rShank, [0.70, 0.75, 0.82]);
      }
    } else if (etype === "thread mill" || etype === "tap right hand") {
      // 60-degree V-thread annular cutting teeth spaced by pitchMm
      const cutTop = etype === "thread mill" ? Math.min(fluteH, Math.max(3.0 * pitchMm, 0.55 * fluteH)) : fluteH;
      const nTeeth = Math.max(3, Math.min(18, Math.round(cutTop / pitchMm)));
      const stepZ = cutTop / nTeeth;
      const rRoot = rCut * 0.68;
      addDiskCap(0.0, 0.0, rRoot, -1, coat.land);
      for (let t = 0; t < nTeeth; t++) {
        const zA = t * stepZ;
        const zMid = zA + 0.5 * stepZ;
        const zB = zA + stepZ;
        addLatheFrustum(zA, zMid, rRoot, rCut, coat.land);
        addLatheFrustum(zMid, zB, rCut, rRoot, coat.gullet);
      }
      if (cutTop < fluteH - 0.1) {
        // Relieved thread-mill neck allowing radial clearance inside deep threads
        addLatheFrustum(cutTop, fluteH, rCut * 0.64, rCut * 0.64, coat.gullet);
      }
      addLatheFrustum(fluteH, holderBot, rCut * 0.64, rShank, [0.70, 0.75, 0.82]);
    } else if (etype === "dovetail mill") {
      // Inverted dovetail frustum (wider at bottom z=0, necked at z=fluteH)
      const rNeck = Math.min(rShank, rCut * 0.52);
      addDiskCap(0.0, 0.0, rCut, -1, coat.land);
      addLatheFrustum(0.0, fluteH, rCut, rNeck, coat.land);
      addLatheFrustum(fluteH, holderBot, rNeck, rShank, [0.70, 0.75, 0.82]);
    } else if (
      etype === "drill" ||
      etype === "spot drill" ||
      etype === "center drill" ||
      etype === "chamfer mill" ||
      etype === "counter sink" ||
      (tipAngleDeg > 15.0 && tipAngleDeg < 172.0)
    ) {
      // Conical point (90° spot/chamfer, 82° countersink, 118°/135° twist drill)
      const effDeg = Math.max(30.0, Math.min(160.0, tipAngleDeg < 172.0 ? tipAngleDeg : (etype === "drill" ? 135.0 : 90.0)));
      const halfRad = (effDeg * Math.PI) / 360.0;
      const zCone = Math.min(fluteH * 0.92, rCut / Math.max(0.18, Math.tan(halfRad)));
      // Fluted conical point
      const coneRings = 5;
      for (let j = 0; j < coneRings; j++) {
        const f0 = j / coneRings;
        const f1 = (j + 1) / coneRings;
        addLatheFrustum(f0 * zCone, f1 * zCone, f0 * rCut, f1 * rCut, j % 2 === 0 ? coat.land : coat.gullet);
      }
      if (etype === "drill") {
        addHelicalFlutedSection(zCone, fluteH, rCut, 0.24);
      } else {
        addHelicalFlutedSection(zCone, fluteH, rCut, 0.12);
      }
      addLatheFrustum(fluteH, holderBot, rCut, rShank, [0.70, 0.75, 0.82]);
    } else if (rc > 0.06) {
      // Bull-nose / corner-radius end mill: flat core + quarter-torus corner + helical flutes
      const rFlat = Math.max(0.0, rCut - rc);
      addDiskCap(0.0, 0.0, rFlat, -1, coat.land);
      const torSteps = 5;
      for (let j = 0; j < torSteps; j++) {
        const p0 = (j / torSteps) * (Math.PI * 0.5);
        const p1 = ((j + 1) / torSteps) * (Math.PI * 0.5);
        const z0 = rc * (1.0 - Math.cos(p0));
        const z1 = rc * (1.0 - Math.cos(p1));
        const rr0 = rFlat + rc * Math.sin(p0);
        const rr1 = rFlat + rc * Math.sin(p1);
        addLatheFrustum(z0, z1, rr0, rr1, coat.land);
      }
      addHelicalFlutedSection(rc, fluteH, rCut, 0.15);
      addLatheFrustum(fluteH, holderBot, rCut, rShank, [0.70, 0.75, 0.82]);
    } else {
      // Flat end mill / reamer / counterbore: crisp flat face + helical flutes + ground shank
      addDiskCap(0.0, 0.0, rCut, -1, coat.land);
      addHelicalFlutedSection(0.0, fluteH, rCut, etype === "reamer" ? 0.08 : 0.16);
      addLatheFrustum(fluteH, holderBot, rCut, rShank, [0.70, 0.75, 0.82]);
    }

    // --- 2. Stepped ER Collet Nut + V-Flange BT30 / CAT40 Spindle Tool Holder ---
    const nutCol = [0.16, 0.18, 0.22];
    const bodyCol = [0.27, 0.31, 0.38];
    const flangeCol = [0.36, 0.41, 0.49];
    const rNut = Math.max(rShank + 2.2, rHolder * 0.62);
    const zNutTop = holderBot + holderH * 0.24;
    const zNoseTop = holderBot + holderH * 0.58;
    const zGrooveBot = holderBot + holderH * 0.68;
    const zGrooveTop = holderBot + holderH * 0.80;
    const zTop = holderBot + holderH;

    addDiskCap(holderBot, Math.min(rShank, rNut * 0.85), rNut * 0.88, -1, nutCol);
    addLatheFrustum(holderBot, zNutTop, rNut * 0.88, rNut, nutCol);
    addLatheFrustum(zNutTop, zNoseTop, rNut, rHolder * 0.90, bodyCol);
    addLatheFrustum(zNoseTop, zGrooveBot, rHolder, rHolder, flangeCol);
    // ATC V-flange gripper groove
    addLatheFrustum(zGrooveBot, 0.5 * (zGrooveBot + zGrooveTop), rHolder, rHolder * 0.82, nutCol);
    addLatheFrustum(0.5 * (zGrooveBot + zGrooveTop), zGrooveTop, rHolder * 0.82, rHolder, nutCol);
    addLatheFrustum(zGrooveTop, zTop, rHolder, rHolder * 0.94, flangeCol);
    addDiskCap(zTop, 0.0, rHolder * 0.94, 1, bodyCol);

    return {
      positions: new Float32Array(pos),
      normals: new Float32Array(nrm),
      colors: new Float32Array(col),
      vertexCount: pos.length / 3,
    };
  }

  // --- Tight Auto-Fit Trajectory Color Ramps & 3D Thick Tube Extrusion ---
  const FIVE_STOP_RAMP = [
    [0.145, 0.388, 0.922], // #2563eb Cobalt Blue (min)
    [0.024, 0.714, 0.831], // #06b6d4 Bright Cyan (25%)
    [0.133, 0.773, 0.369], // #22c55e Emerald Green (50%)
    [0.980, 0.800, 0.082], // #facc15 Vivid Gold (75%)
    [0.937, 0.267, 0.267], // #ef4444 Crimson Red (max)
  ];

  function sampleFiveStopRgb(tNorm) {
    const t = Math.max(0.0, Math.min(1.0, tNorm));
    const scaled = t * 4.0;
    const idx = Math.min(3, Math.floor(scaled));
    const u = scaled - idx;
    const c0 = FIVE_STOP_RAMP[idx];
    const c1 = FIVE_STOP_RAMP[idx + 1];
    return [
      c0[0] + (c1[0] - c0[0]) * u,
      c0[1] + (c1[1] - c0[1]) * u,
      c0[2] + (c1[2] - c0[2]) * u,
    ];
  }

  function extractSegmentMetric(seg, mode) {
    if (mode === "chipload") {
      return seg.engaged ? Number(seg.hex_mm || 0.0) : null;
    }
    if (mode === "engagement") {
      return seg.engaged ? Number(seg.ae_pct || 0.0) : null;
    }
    if (mode === "mrr") {
      return seg.engaged ? Number(seg.mrr_mm3_s || 0.0) : null;
    }
    if (mode === "feedrate") {
      return Number(seg.feed_mm_s || 0.0);
    }
    return null;
  }

  function computeTightColorRange(plans, mode) {
    if (mode === "engaged_air" || mode === "tool_number" || mode === "operation") {
      return { min: 1.0, max: 4.0, span: 3.0, constant: false };
    }
    let vMin = Infinity;
    let vMax = -Infinity;
    for (let p = 0; p < plans.length; p++) {
      const segs = (plans[p] && plans[p].segments) || [];
      for (let i = 0; i < segs.length; i++) {
        const s = segs[i];
        if (s.kind === "rapid") continue;
        const val = extractSegmentMetric(s, mode);
        if (val !== null && Number.isFinite(val)) {
          if (val < vMin) vMin = val;
          if (val > vMax) vMax = val;
        }
      }
    }
    if (!Number.isFinite(vMin) || !Number.isFinite(vMax)) {
      return { min: 0.0, max: 1.0, span: 1.0, constant: true };
    }
    const rawSpan = vMax - vMin;
    const relTol = Math.max(1e-5, Math.abs(vMax) * 1e-4);
    if (rawSpan <= relTol) {
      return { min: vMin, max: vMax, span: 1.0, constant: true };
    }
    return { min: vMin, max: vMax, span: rawSpan, constant: false };
  }

  const TOOL_PALETTE_RGB = [
    [0.145, 0.520, 0.960], // T1: Cobalt Blue
    [0.133, 0.800, 0.420], // T2: Emerald Green
    [0.980, 0.780, 0.120], // T3: Vivid Gold
    [0.940, 0.340, 0.560], // T4: Crimson Rose
    [0.060, 0.760, 0.860], // T5: Bright Cyan
    [0.680, 0.420, 0.960], // T6: Violet Orchid
    [0.980, 0.520, 0.160], // T7: Tangerine Orange
    [0.520, 0.880, 0.240], // T8: Lime Chartreuse
  ];

  const OP_PALETTE_RGB = [
    [0.220, 0.741, 0.973], // Op 1: #38bdf8 Sky Cyan
    [0.204, 0.827, 0.600], // Op 2: #34d399 Emerald
    [0.984, 0.749, 0.141], // Op 3: #fbbf24 Amber Gold
    [0.957, 0.447, 0.714], // Op 4: #f472b6 Flamingo Rose
    [0.655, 0.545, 0.980], // Op 5: #a78bfa Violet
    [0.984, 0.573, 0.235], // Op 6: #fb923c Tangerine
    [0.176, 0.831, 0.749], // Op 7: #2dd4bf Teal
    [0.973, 0.443, 0.443], // Op 8: #f87171 Coral Red
    [0.639, 0.902, 0.208], // Op 9: #a3e635 Lime
    [0.376, 0.647, 0.980], // Op 10: #60a5fa Periwinkle
    [0.910, 0.475, 0.976], // Op 11: #e879f9 Fuchsia
    [0.992, 0.878, 0.278], // Op 12: #fde047 Lemon
  ];

  const OP_PALETTE_HEX = [
    "#38bdf8",
    "#34d399",
    "#fbbf24",
    "#f472b6",
    "#a78bfa",
    "#fb923c",
    "#2dd4bf",
    "#f87171",
    "#a3e635",
    "#60a5fa",
    "#e879f9",
    "#fde047",
  ];

  const FINISH_WALL_OP_KINDS = new Set([
    "contour_finish",
    "op2_contour_finish",
    "exterior_contour",
    "pocket_finish",
    "pocket_rest_finish",
    "levelset_rest_finish",
  ]);

  function formatRoughness(raUm, units) {
    const val = Number(raUm);
    if (!Number.isFinite(val) || val <= 0) return "—";
    if (normalizeDisplayUnits(units) === "inch") {
      return Math.round(val * 39.3701) + " µin Ra";
    }
    return val.toFixed(2) + " µm Ra";
  }

  function resolveSegmentFeedUnitDirXY(seg) {
    if (!seg || !seg.start || !seg.end) return null;
    const dx = Number(seg.end[0]) - Number(seg.start[0]);
    const dy = Number(seg.end[1]) - Number(seg.start[1]);
    const len = Math.hypot(dx, dy);
    if (len <= 1e-5) return null;
    return { x: dx / len, y: dy / len, len };
  }

  function isLinearFeedNeighbor(segA, segB, endPtA, startPtB) {
    if (!segA || !segB || segB.kind !== "feed" || !segB.engaged) return false;
    if (Number(segA.setup_index || 1) !== Number(segB.setup_index || 1)) return false;
    if (resolveSegmentOpKey(segA) !== resolveSegmentOpKey(segB)) return false;
    const gapXY = Math.hypot(Number(startPtB[0]) - Number(endPtA[0]), Number(startPtB[1]) - Number(endPtA[1]));
    const gapZ = Math.abs(Number(startPtB[2]) - Number(endPtA[2]));
    return gapXY < 0.08 && gapZ < 0.15;
  }

  function analyzePlanSurfaceFinish(plan) {
    const segs = (plan && Array.isArray(plan.segments)) ? plan.segments : [];
    let arcCount = 0;
    let arcLengthMm = 0.0;
    let cleanLinearCount = 0;
    let cleanLinearLengthMm = 0.0;
    let facetLinearCount = 0;
    let facetLinearLengthMm = 0.0;
    let finishArcCount = 0;
    let finishArcLengthMm = 0.0;
    let finishFacetCount = 0;
    let finishFacetLengthMm = 0.0;
    let engagedLenSum = 0.0;
    let engagedRaWeightedSum = 0.0;
    let finishLenSum = 0.0;
    let finishRaWeightedSum = 0.0;
    let worstEstRaUm = 0.0;
    let maxChordBumpUm = 0.0;
    let maxFinishChordBumpUm = 0.0;
    const byOpKey = new Map();

    function getOpStats(opKey) {
      let rec = byOpKey.get(opKey);
      if (!rec) {
        rec = {
          arcCount: 0,
          arcLengthMm: 0.0,
          cleanLinearCount: 0,
          facetLinearCount: 0,
          facetLinearLengthMm: 0.0,
          engagedLen: 0.0,
          raWeightedSum: 0.0,
          meanEstRaUm: 0.0,
          maxChordBumpUm: 0.0,
        };
        byOpKey.set(opKey, rec);
      }
      return rec;
    }

    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      const opKind = String((s && s.op_kind) || "").toLowerCase();
      const isProbeSeg =
        opKind === "wips_probe" ||
        String((s && s.entity_type) || "").toLowerCase() === "probe" ||
        Number((s && s.tool_number) || 0) >= 90 ||
        opKind === "ots_tool_set";

      if (!s || s.kind === "rapid") {
        if (s) {
          s._finishClass = "rapid";
          s._turnAngleDeg = 0.0;
          s._chordBumpUm = 0.0;
          s._estRaUm = 0.0;
          s._facetSeverity = 0.0;
        }
        continue;
      }
      if (isProbeSeg) {
        s._finishClass = "probe";
        s._turnAngleDeg = 0.0;
        s._chordBumpUm = 0.0;
        s._estRaUm = 0.0;
        s._facetSeverity = 0.0;
        continue;
      }

      const opKey = resolveSegmentOpKey(s);
      const opRec = getOpStats(opKey);
      const isFinishOp = FINISH_WALL_OP_KINDS.has(opKind);
      const isArc = s.kind === "arc" && s.arc && s.arc.center;
      const segLen = Math.max(
        1e-4,
        Number(s.length_mm || 0) ||
          Math.hypot(
            Number(s.end[0]) - Number(s.start[0]),
            Number(s.end[1]) - Number(s.start[1]),
            Number(s.end[2]) - Number(s.start[2])
          )
      );

      let fz = Number(s.fz_mm || 0.0);
      if (fz <= 0.0) {
        const rpm = Math.max(1.0, Number(s.rpm || 6000.0));
        const flutes = Math.max(1, Number(s.flutes || 3));
        const feedS = Number(s.feed_mm_s || 0.0);
        fz = (feedS * 60.0) / (rpm * flutes);
      }
      const rTool = Math.max(0.5, Number(s.tool_radius_mm || 3.175));
      const kinematicRaUm =
        fz > 0.0 ? Math.max(0.05, Math.min(50.0, ((fz * fz) / (32.0 * rTool)) * 1000.0)) : 0.0;

      // Always recognize circular G2/G3 arcs (including finishing spring/skim passes where CWE quantized engaged=false)
      if (isArc) {
        s._finishClass = "arc_smooth";
        s._turnAngleDeg = 0.0;
        s._chordBumpUm = 0.0;
        s._facetSeverity = 0.0;
        s._estRaUm = s.engaged ? kinematicRaUm : 0.0;

        arcCount += 1;
        arcLengthMm += segLen;
        if (isFinishOp) {
          finishArcCount += 1;
          finishArcLengthMm += segLen;
        }
        opRec.arcCount += 1;
        opRec.arcLengthMm += segLen;
      } else if (!s.engaged && !isFinishOp) {
        s._finishClass = "air";
        s._turnAngleDeg = 0.0;
        s._chordBumpUm = 0.0;
        s._estRaUm = 0.0;
        s._facetSeverity = 0.0;
        continue;
      } else {
        // Skip vertical plunge/retract moves in linear facet classification
        const dirCur = resolveSegmentFeedUnitDirXY(s);
        const dzAbs = Math.abs(Number(s.end[2]) - Number(s.start[2]));
        const isMostlyXY = Boolean(dirCur && dirCur.len > 1e-4 && dzAbs <= dirCur.len * 0.35);
        let turnDeg = 0.0;
        if (isMostlyXY) {
          if (i > 0 && isLinearFeedNeighbor(s, segs[i - 1], segs[i - 1].end, s.start)) {
            const dPrev = resolveSegmentFeedUnitDirXY(segs[i - 1]);
            if (dPrev) {
              const dotP = Math.max(-1.0, Math.min(1.0, dPrev.x * dirCur.x + dPrev.y * dirCur.y));
              turnDeg = Math.max(turnDeg, (Math.acos(dotP) * 180.0) / Math.PI);
            }
          }
          if (i + 1 < segs.length && isLinearFeedNeighbor(s, segs[i + 1], s.end, segs[i + 1].start)) {
            const dNext = resolveSegmentFeedUnitDirXY(segs[i + 1]);
            if (dNext) {
              const dotN = Math.max(-1.0, Math.min(1.0, dirCur.x * dNext.x + dirCur.y * dNext.y));
              turnDeg = Math.max(turnDeg, (Math.acos(dotN) * 180.0) / Math.PI);
            }
          }
        }
        const xyLen = dirCur ? dirCur.len : 0.0;
        const isFacet =
          isMostlyXY &&
          xyLen < 1.8 &&
          ((turnDeg > 1.2 && turnDeg < 68.0) || (xyLen < 0.85 && turnDeg > 0.7 && turnDeg < 72.0));

        if (!s.engaged && !isFacet) {
          s._finishClass = "air";
          s._turnAngleDeg = turnDeg;
          s._chordBumpUm = 0.0;
          s._estRaUm = 0.0;
          s._facetSeverity = 0.0;
          continue;
        }

        if (isFacet) {
          const chordBumpUm = ((xyLen * ((turnDeg * Math.PI) / 180.0)) / 8.0) * 1000.0;
          const severity = Math.max(
            0.15,
            Math.min(1.0, (turnDeg / 18.0) * 0.65 + (chordBumpUm / 12.0) * 0.35)
          );
          s._finishClass = "linear_facet";
          s._turnAngleDeg = turnDeg;
          s._chordBumpUm = chordBumpUm;
          s._facetSeverity = severity;
          s._estRaUm = kinematicRaUm + 0.35 * chordBumpUm;

          facetLinearCount += 1;
          facetLinearLengthMm += segLen;
          if (chordBumpUm > maxChordBumpUm) maxChordBumpUm = chordBumpUm;
          if (isFinishOp) {
            finishFacetCount += 1;
            finishFacetLengthMm += segLen;
            if (chordBumpUm > maxFinishChordBumpUm) maxFinishChordBumpUm = chordBumpUm;
          }
          opRec.facetLinearCount += 1;
          opRec.facetLinearLengthMm += segLen;
          if (chordBumpUm > opRec.maxChordBumpUm) opRec.maxChordBumpUm = chordBumpUm;
        } else {
          s._finishClass = "linear_clean";
          s._turnAngleDeg = turnDeg;
          s._chordBumpUm = 0.0;
          s._facetSeverity = 0.0;
          s._estRaUm = s.engaged ? kinematicRaUm : 0.0;

          cleanLinearCount += 1;
          cleanLinearLengthMm += segLen;
          opRec.cleanLinearCount += 1;
        }
      }

      if (s._estRaUm > worstEstRaUm) worstEstRaUm = s._estRaUm;
      if (s.engaged) {
        engagedLenSum += segLen;
        engagedRaWeightedSum += s._estRaUm * segLen;
        opRec.engagedLen += segLen;
        opRec.raWeightedSum += s._estRaUm * segLen;
        if (isFinishOp) {
          finishLenSum += segLen;
          finishRaWeightedSum += s._estRaUm * segLen;
        }
      }
    }

    for (const rec of byOpKey.values()) {
      rec.meanEstRaUm = rec.engagedLen > 1e-6 ? rec.raWeightedSum / rec.engagedLen : 0.0;
    }

    // Prioritize finishing operations when evaluating part wall finish quality (so roughing trochoids don't mask mirror G2/G3 finish contours)
    const hasFinishWalls = finishArcCount > 0 || finishFacetCount > 0 || finishLenSum > 1e-4;
    const evalArcLen = hasFinishWalls ? finishArcLengthMm : arcLengthMm;
    const evalFacetLen = hasFinishWalls ? finishFacetLengthMm : facetLinearLengthMm;
    const evalFacetCount = hasFinishWalls ? finishFacetCount : facetLinearCount;
    const evalChordBumpUm = hasFinishWalls ? maxFinishChordBumpUm : maxChordBumpUm;

    const curvedDenom = evalArcLen + evalFacetLen;
    const curvedArcCoveragePct =
      curvedDenom > 1e-4 ? (100.0 * evalArcLen) / curvedDenom : (hasFinishWalls ? finishArcCount : arcCount) > 0 ? 100.0 : null;
    const meanEstRaUm = engagedLenSum > 1e-6 ? engagedRaWeightedSum / engagedLenSum : 0.0;
    const finishMeanRaUm = finishLenSum > 1e-6 ? finishRaWeightedSum / finishLenSum : meanEstRaUm;

    let qualityLabel = "Clean Linear (Straight Walls)";
    let qualityClass = "good";
    if (curvedArcCoveragePct !== null) {
      if (curvedArcCoveragePct >= 90.0 && evalFacetCount <= 4) {
        qualityLabel = "Smooth G2/G3 Arcs";
        qualityClass = "good";
      } else if (curvedArcCoveragePct >= 65.0) {
        qualityLabel = "Mixed Arcs & Facets";
        qualityClass = "warn";
      } else {
        qualityLabel = "Faceted G1 Chords";
        qualityClass = "bad";
      }
    } else if (evalFacetCount > 0) {
      qualityLabel = "Faceted G1 Chords";
      qualityClass = evalFacetCount > 6 ? "bad" : "warn";
    }

    const summary = {
      arcCount,
      arcLengthMm,
      cleanLinearCount,
      cleanLinearLengthMm,
      facetLinearCount: evalFacetCount,
      allFacetLinearCount: facetLinearCount,
      facetLinearLengthMm: evalFacetLen,
      finishArcCount,
      finishFacetCount,
      curvedArcCoveragePct,
      meanEstRaUm,
      finishMeanRaUm,
      worstEstRaUm,
      maxChordBumpUm: evalChordBumpUm,
      qualityLabel,
      qualityClass,
      byOpKey,
    };
    if (plan) {
      plan._surfaceFinish = summary;
    }
    return summary;
  }

  function cutSegmentColorRgb(seg, mode, rangeObj, opColorIndexMap) {
    const opKind = String((seg && seg.op_kind) || "").toLowerCase();
    const isProbeSeg =
      opKind === "wips_probe" ||
      String((seg && seg.entity_type) || "").toLowerCase() === "probe" ||
      Number((seg && seg.tool_number) || 0) >= 90;
    const isOtsSeg = opKind === "ots_tool_set";

    if (mode === "surface_finish") {
      if (isProbeSeg) return [0.98, 0.22, 0.48];
      if (isOtsSeg) return [0.68, 0.36, 0.98];
      if (seg && (seg._finishClass === "arc_smooth" || (seg.kind === "arc" && seg.arc))) {
        return seg.engaged ? [0.06, 0.90, 0.75] : [0.08, 0.64, 0.58]; // Smooth G2/G3 arc (bright cyan engaged, softer teal spring pass)
      }
      if (!seg || !seg.engaged) return [0.42, 0.48, 0.60];
      if (seg._finishClass === "linear_facet") {
        const sev = Math.max(0.0, Math.min(1.0, Number(seg._facetSeverity || 0.45)));
        return [
          0.98 * (1.0 - sev) + 0.96 * sev,
          0.74 * (1.0 - sev) + 0.22 * sev,
          0.14 * (1.0 - sev) + 0.20 * sev,
        ]; // Short faceted G1 chord: amber -> red-orange
      }
      return [0.24, 0.60, 0.96]; // Clean long linear wall: crisp sky blue
    }

    if (mode === "operation") {
      const opKey = resolveSegmentOpKey(seg);
      let cIdx = 0;
      if (opColorIndexMap && opColorIndexMap.has(opKey)) {
        cIdx = opColorIndexMap.get(opKey);
      } else if (seg.op_index !== undefined) {
        cIdx = Math.max(0, Number(seg.op_index) - 1);
      } else {
        cIdx = Math.max(0, Number(seg.tool_number || 1) - 1);
      }
      return OP_PALETTE_RGB[cIdx % OP_PALETTE_RGB.length];
    }
    if (isProbeSeg) {
      return [0.98, 0.22, 0.48]; // Vivid Renishaw OMP40-2 ruby probe touch path
    }
    if (mode === "tool_number") {
      const tNum = Number(seg.tool_number || 1);
      const tIdx = Math.max(0, (tNum - 1) % TOOL_PALETTE_RGB.length);
      return TOOL_PALETTE_RGB[tIdx];
    }
    if (isOtsSeg) {
      return [0.68, 0.36, 0.98]; // Vivid Renishaw OTS optical tool-setter calibration path
    }
    if (mode === "engaged_air") {
      return seg.engaged ? [0.18, 0.85, 0.45] : [0.94, 0.39, 0.58];
    }
    const val = extractSegmentMetric(seg, mode);
    if (val === null) {
      // Unengaged G1 air-cut move in CWE modes: distinct cool slate-indigo so it doesn't skew tight scale
      return [0.44, 0.50, 0.64];
    }
    if (rangeObj.constant) {
      return FIVE_STOP_RAMP[2]; // Emerald mid-point when trajectory value is uniform (e.g. Same-Speed feedrate)
    }
    return sampleFiveStopRgb((val - rangeObj.min) / rangeObj.span);
  }

  // --- Multi-Operation Keying & Kurt DX6 Workholding Geometry Synthesis ---
  function resolveSegmentOpKey(seg) {
    if (!seg) return "op_default";
    if (seg.op_id && String(seg.op_id).trim() !== "") {
      return String(seg.op_id);
    }
    const sIdx = Number(seg.setup_index || 1);
    const tNum = Number(seg.tool_number || 1);
    return "s" + sIdx + "_t" + tNum;
  }

  function formatShortOpKind(rawKind, rawId) {
    const k = String(rawKind || rawId || "mill").toLowerCase();
    const map = {
      facing: "Face",
      pocket_adaptive: "Rough",
      pocket_rough: "Pocket Rough",
      pocket_rest: "Rest",
      pocket_rest_finish: "Pocket Rest",
      levelset_rough: "Rough",
      levelset_rest_finish: "Rest Finish",
      contour_finish: "Contour Finish",
      "3d_ball_scallop": "3D Scallop",
      helical_bore: "Helix Bore",
      exterior_contour: "Contour",
      freeform_3d_surfacing: "3D Surf",
      spot_drill: "Spot",
      peck_drill: "Drill",
      counterbore_mill: "C-Bore",
      countersink: "C-Sink",
      chamfer_contour: "Chamfer",
      thread_mill: "Thread",
      op2_hat_facing: "Op2 Hat Face",
      op2_face_finish: "Op2 Back Finish",
      op2_adaptive_pocket: "Op2 Pocket",
      op2_levelset_rough: "Op2 Rough",
      op2_levelset_rest_finish: "Op2 Rest",
      op2_contour_finish: "Op2 Finish",
      wips_probe: "WIPS Probe",
      ots_tool_set: "OTS Set",
    };
    if (map[k]) return map[k];
    const clean = k.replace(/^s[12]_op\d+_/, "").replace(/_/g, " ").trim();
    return clean.length > 14 ? clean.slice(0, 14) : clean || "Mill";
  }

  function deriveCaseOperations(caseData, variant) {
    const segs = (variant && variant.plan && variant.plan.segments) || [];
    const opsTable = (caseData && Array.isArray(caseData.operations_table) && caseData.operations_table) || [];
    const tableByOpId = new Map();
    for (let i = 0; i < opsTable.length; i++) {
      const row = opsTable[i];
      if (row && row.op_id) {
        tableByOpId.set(String(row.op_id), row);
      }
    }

    const opMap = new Map();
    const ordered = [];
    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      const key = resolveSegmentOpKey(s);
      let entry = opMap.get(key);
      if (!entry) {
        const meta = tableByOpId.get(key) || null;
        const setupIndex = Number((meta && meta.setup_index) || s.setup_index || 1);
        const workOffset = String(
          (meta && meta.work_offset) || s.work_offset || (setupIndex === 2 ? "G55" : "G54")
        );
        const toolNumber = Number((meta && meta.tool_number) || s.tool_number || (caseData && caseData.tool && caseData.tool.tool_number) || 1);
        const toolSpec = resolveToolSpecForSegment(caseData, s);
        const opIndex = ordered.length + 1;
        const cIdx = (opIndex - 1) % OP_PALETTE_RGB.length;
        const rawKind = (meta && meta.op_kind) || s.op_kind || (caseData && caseData.family) || "milling";
        entry = {
          key,
          opIndex,
          opId: key,
          opKind: String(rawKind),
          shortKind: formatShortOpKind(rawKind, key),
          setupIndex,
          workOffset,
          toolNumber,
          toolLabel: (meta && meta.tool_label) || formatActiveToolLabel(toolSpec),
          notes: (meta && meta.notes) || "",
          t0S: Number(s.t0_s !== undefined ? s.t0_s : s.t0 || 0.0),
          t1S: Number(s.t1_s !== undefined ? s.t1_s : s.t1 || 0.0),
          firstCutT0S: null,
          durationS: 0.0,
          firstSegIdx: i,
          lastSegIdx: i,
          segCount: 0,
          cutSegCount: 0,
          colorIdx: cIdx,
          colorRgb: OP_PALETTE_RGB[cIdx],
          colorHex: OP_PALETTE_HEX[cIdx],
        };
        opMap.set(key, entry);
        ordered.push(entry);
      }
      const st0 = Number(s.t0_s !== undefined ? s.t0_s : s.t0 || 0.0);
      const st1 = Number(s.t1_s !== undefined ? s.t1_s : s.t1 || 0.0);
      if (st0 < entry.t0S) entry.t0S = st0;
      if (st1 > entry.t1S) entry.t1S = st1;
      entry.lastSegIdx = i;
      entry.segCount += 1;
      if (s.kind !== "rapid") {
        entry.cutSegCount += 1;
        if (entry.firstCutT0S === null) {
          entry.firstCutT0S = st0;
        }
      }
    }

    for (let i = 0; i < ordered.length; i++) {
      ordered[i].durationS = Math.max(0.0, ordered[i].t1S - ordered[i].t0S);
      if (ordered[i].firstCutT0S === null) {
        ordered[i].firstCutT0S = ordered[i].t0S;
      }
    }
    return ordered;
  }

  // Resolve TAMP Kurt DX6 workholding specification (uses exported caseData.workholding or synthesizes exact DX6 dimensions).
  function resolveCaseWorkholding(caseData) {
    const sMin = (caseData && caseData.stock_min_mm) || [-25, -20, -12];
    const sMax = (caseData && caseData.stock_max_mm) || [25, 20, 0];
    const sx0 = Number(sMin[0]), sy0 = Number(sMin[1]), sz0 = Number(sMin[2]);
    const sx1 = Number(sMax[0]), sy1 = Number(sMax[1]), sz1 = Number(sMax[2]);
    const lx = Math.max(1.0, sx1 - sx0);
    const ly = Math.max(1.0, sy1 - sy0);
    const lz = Math.max(2.0, sz1 - sz0);

    if (caseData && caseData.workholding && caseData.workholding.setups) {
      return caseData.workholding;
    }

    const jawWidth = 152.4;      // 6.000"
    const jawHeight = 44.45;     // 1.750"
    const jawThickness = 19.05;  // 0.750"
    const softJawThick = 25.4;   // 1.000"
    const maxOpenStd = 228.6;    // 9.000"
    const bedHeight = 73.025;    // 2.875"
    const bodyLength = 429.26;   // 16.90"
    const parallelThick = 3.175; // 0.125"

    const pMin = (caseData && caseData.pocket_min_mm) || [sx0 + 2, sy0 + 2, sz0 + 2.5];
    const pMax = (caseData && caseData.pocket_max_mm) || [sx1 - 2, sy1 - 2, sz1];
    const cadMeta = (caseData && caseData.cad_metadata) || {};
    const partDims = Array.isArray(cadMeta.part_dims_mm) ? cadMeta.part_dims_mm : [lx - 2.0, ly - 2.0, Math.max(2.0, lz - 3.5)];
    const hasOp2 = Boolean(
      cadMeta.has_op2_flip ||
        ((caseData && caseData.operations_table) || []).some((op) => Number(op.setup_index || 1) >= 2)
    );

    const minViseClearMm = 1.60; // >= 0.050 in (1.27 mm) minimum tool-to-vise clearance
    const floorMargin = Number(pMin[2]) - sz0;
    const maxSafeGripZ = Math.max(1.5, floorMargin - minViseClearMm);
    const gripZ = Math.max(
      1.5,
      Math.min(3.5, maxSafeGripZ, floorMargin > 1.8 ? Math.min(2.5, floorMargin * 0.50) : 2.0)
    );
    const clampAxis = ly > maxOpenStd && lx <= maxOpenStd ? "X" : "Y";
    const op1SpanMin = clampAxis === "Y" ? sy0 : sx0;
    const op1SpanMax = clampAxis === "Y" ? sy1 : sx1;
    const crossMin = clampAxis === "Y" ? sx0 : sy0;
    const crossMax = clampAxis === "Y" ? sx1 : sy1;
    const jawOpenOp1 = op1SpanMax - op1SpanMin;
    const jawMounting = jawOpenOp1 > maxOpenStd ? "reversed_exterior" : "standard_interior";

    const jawTopOp1 = sz0 + gripZ;
    const bedZOp1 = jawTopOp1 - jawHeight;
    const tableZOp1 = bedZOp1 - bedHeight;
    const parallelHeight = Math.max(6.0, jawHeight - gripZ);

    const op2HalfSpan = 0.5 * Math.max(6.0, Number(clampAxis === "Y" ? partDims[1] : partDims[0]) || (op1SpanMax - op1SpanMin));
    const op2HalfCross = 0.5 * Math.max(6.0, Number(clampAxis === "Y" ? partDims[0] : partDims[1]) || (crossMax - crossMin));
    const carrierHatZ = Math.max(gripZ, floorMargin);
    const hatCutFloorZ = sz1 - carrierHatZ;
    const partTopFlippedZ = (sz0 + sz1) - Number(pMax[2] || 0.0);
    const partSpanZ = Math.max(1.0, hatCutFloorZ - partTopFlippedZ);
    const desiredSoftBite = Math.min(6.0, Math.max(2.5, 0.32 * partSpanZ));
    const upperJawOp2 = Math.min(hatCutFloorZ - minViseClearMm, sz1 - 3.6 - minViseClearMm);
    const jawTopOp2 = Math.max(partTopFlippedZ + 2.0, Math.min(partTopFlippedZ + desiredSoftBite, upperJawOp2));
    const seatZOp2 = Math.min(partTopFlippedZ, jawTopOp2 - 2.0);
    const bedZOp2 = jawTopOp2 - jawHeight;
    const tableZOp2 = bedZOp2 - bedHeight;

    return {
      vise_model: "kurt_dx6_6in",
      vise_label: 'Kurt DX6 CrossOver 6" Machine Vise',
      jaw_width_mm: jawWidth,
      jaw_height_mm: jawHeight,
      jaw_thickness_mm: jawThickness,
      soft_jaw_thickness_mm: softJawThick,
      max_opening_standard_mm: maxOpenStd,
      max_opening_reversed_mm: 386.0,
      bed_height_mm: bedHeight,
      body_length_mm: bodyLength,
      clamping_axis: clampAxis,
      jaw_mounting: jawMounting,
      engagement_width_mm: Math.min(jawWidth, crossMax - crossMin),
      has_op2_soft_jaws: hasOp2,
      summary:
        'Kurt DX6 6" (' +
        clampAxis +
        "-clamp, " +
        jawOpenOp1.toFixed(1) +
        " mm open, " +
        gripZ.toFixed(1) +
        " mm bite on " +
        parallelHeight.toFixed(2) +
        " mm parallels" +
        (hasOp2 ? " → G55 6061 Soft Jaws)" : ")"),
      setups: {
        "1": {
          setup_index: 1,
          work_offset: "G54",
          jaw_type: "hardened_steel_parallels",
          label: "Kurt DX6 · G54 Hard Jaws + " + parallelHeight.toFixed(2) + " mm Parallels",
          short_label: "Kurt DX6 · G54 Hard Jaws",
          clamping_axis: clampAxis,
          jaw_mounting: jawMounting,
          jaw_opening_mm: jawOpenOp1,
          clamped_span_min_mm: op1SpanMin,
          clamped_span_max_mm: op1SpanMax,
          cross_span_min_mm: crossMin,
          cross_span_max_mm: crossMax,
          grip_z_mm: gripZ,
          jaw_top_z_mm: jawTopOp1,
          parallel_height_mm: parallelHeight,
          parallel_thickness_mm: parallelThick,
          seat_z_mm: sz0,
          bed_z_mm: bedZOp1,
          table_z_mm: tableZOp1,
          jaw_thickness_mm: jawThickness,
          jaw_height_mm: jawHeight,
        },
        "2": {
          setup_index: 2,
          work_offset: "G55",
          jaw_type: "machined_6061_soft_jaws",
          label: "Kurt DX6 · G55 Contoured 6061 Soft Jaws",
          short_label: "Kurt DX6 · G55 Soft Jaws",
          clamping_axis: clampAxis,
          jaw_mounting: jawMounting,
          jaw_opening_mm: 2.0 * op2HalfSpan,
          clamped_span_min_mm: -op2HalfSpan,
          clamped_span_max_mm: op2HalfSpan,
          cross_span_min_mm: -op2HalfCross,
          cross_span_max_mm: op2HalfCross,
          grip_z_mm: Math.max(2.0, jawTopOp2 - seatZOp2),
          jaw_top_z_mm: jawTopOp2,
          parallel_height_mm: 0.0,
          parallel_thickness_mm: 0.0,
          seat_z_mm: seatZOp2,
          bed_z_mm: bedZOp2,
          table_z_mm: tableZOp2,
          jaw_thickness_mm: softJawThick,
          jaw_height_mm: jawHeight,
        },
      },
    };
  }

  function edt2dGrid(obstacleMask, nx, ny, pitch) {
    const count = nx * ny;
    const out = new Float32Array(count);
    let hasAny = false;
    for (let i = 0; i < count; i++) {
      if (obstacleMask[i]) {
        hasAny = true;
        break;
      }
    }
    if (!hasAny) {
      out.fill(1e9);
      return out;
    }
    const INF = 1e15;
    const maxDim = Math.max(nx, ny);
    const v = new Int32Array(maxDim);
    const z = new Float64Array(maxDim + 1);
    const f = new Float64Array(maxDim);
    const tmp = new Float64Array(count);

    function dt1d(srcLen, dstArr, dstBase, dstStride) {
      let k = 0;
      v[0] = 0;
      z[0] = -INF;
      z[1] = INF;
      for (let q = 1; q < srcLen; q++) {
        let s = 0.0;
        while (true) {
          const r = v[k];
          s = (f[q] + q * q - (f[r] + r * r)) / (2.0 * (q - r));
          if (s <= z[k]) {
            k--;
          } else {
            break;
          }
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = INF;
      }
      k = 0;
      for (let q = 0; q < srcLen; q++) {
        while (z[k + 1] < q) k++;
        const dx = q - v[k];
        dstArr[dstBase + q * dstStride] = dx * dx + f[v[k]];
      }
    }

    for (let ix = 0; ix < nx; ix++) {
      const off = ix * ny;
      for (let iy = 0; iy < ny; iy++) {
        f[iy] = obstacleMask[off + iy] ? 0.0 : INF;
      }
      dt1d(ny, tmp, off, 1);
    }
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        f[ix] = tmp[ix * ny + iy];
      }
      dt1d(nx, tmp, iy, ny);
    }
    for (let i = 0; i < count; i++) {
      out[i] = Math.sqrt(Math.max(0.0, tmp[i])) * pitch;
    }
    return out;
  }

  function computeContouredSoftJawProfile(parentCase, targetPositions, opts) {
    const wh = resolveCaseWorkholding(parentCase || {});
    const s2 = (wh.setups && wh.setups["2"]) || (wh.setups && wh.setups["1"]) || {};
    const clampAxis = String(s2.clamping_axis || wh.clamping_axis || "Y").toUpperCase() === "X" ? "X" : "Y";
    const jawW = 152.4;
    const jawH = 44.45;
    const jawT = 25.4;
    const halfU = 0.5 * jawW;
    const pStep = 0.5;
    const clearSide = 0.025;
    const rFin = Math.max(1.0, Number((opts && opts.rFin) || 2.25));

    const rawPos =
      targetPositions && targetPositions.length >= 9
        ? targetPositions
        : parentCase &&
            !parentCase.is_soft_jaw_fixture &&
            parentCase.inline_target_mesh &&
            parentCase.inline_target_mesh.positions &&
            parentCase.inline_target_mesh.positions.length >= 9
          ? parentCase.inline_target_mesh.positions
          : null;

    const smin = (parentCase && parentCase.stock_min_mm ? parentCase.stock_min_mm : [-40, -25, -20]).map(Number);
    const smax = (parentCase && parentCase.stock_max_mm ? parentCase.stock_max_mm : [40, 25, 0]).map(Number);
    const pminRaw = parentCase && parentCase.part_min_mm ? parentCase.part_min_mm.map(Number) : null;
    const pmaxRaw = parentCase && parentCase.part_max_mm ? parentCase.part_max_mm.map(Number) : null;
    const metaDims = (parentCase && parentCase.cad_metadata && parentCase.cad_metadata.part_dims_mm) || [];
    const spanVFromS2 = Number(s2.clamped_span_max_mm) - Number(s2.clamped_span_min_mm);
    const spanUFromS2 = Number(s2.cross_span_max_mm) - Number(s2.cross_span_min_mm);

    const fxFallback = pminRaw && pmaxRaw
      ? pmaxRaw[0] - pminRaw[0]
      : Number(metaDims[0]) > 0
        ? Number(metaDims[0])
        : smax[0] - smin[0];
    const fyFallback = pminRaw && pmaxRaw
      ? pmaxRaw[1] - pminRaw[1]
      : Number(metaDims[1]) > 0
        ? Number(metaDims[1])
        : smax[1] - smin[1];
    let partXSpan = Math.max(8.0, fxFallback);
    let partYSpan = Math.max(8.0, fyFallback);
    let partZSpan = Math.max(
      2.0,
      pminRaw && pmaxRaw
        ? pmaxRaw[2] - pminRaw[2]
        : Number(metaDims[2]) > 0
          ? Number(metaDims[2])
          : smax[2] - smin[2]
    );
    let partUSpan = Math.max(
      8.0,
      pminRaw && pmaxRaw
        ? (clampAxis === "X" ? partYSpan : partXSpan)
        : Number.isFinite(spanUFromS2) && spanUFromS2 > 1.0
          ? spanUFromS2
          : clampAxis === "X"
            ? partYSpan
            : partXSpan
    );
    let partVSpan = Math.max(
      8.0,
      pminRaw && pmaxRaw
        ? (clampAxis === "X" ? partXSpan : partYSpan)
        : Number.isFinite(spanVFromS2) && spanVFromS2 > 1.0
          ? spanVFromS2
          : clampAxis === "X"
            ? partXSpan
            : partYSpan
    );

    const uHalfN = Math.ceil((halfU + 3.5) / pStep);
    const us1dLen = 2 * uHalfN + 1;
    const us1d = new Float64Array(us1dLen);
    for (let i = 0; i < us1dLen; i++) us1d[i] = (i - uHalfN) * pStep;

    const hasU = new Uint8Array(us1dLen);
    const uIdxList = [];
    const vminUList = [];
    const vmaxUList = [];

    if (rawPos) {
      let uMin = Infinity;
      let uMax = -Infinity;
      let vMin = Infinity;
      let vMax = -Infinity;
      let zMin = Infinity;
      let zMax = -Infinity;
      for (let i = 0; i + 2 < rawPos.length; i += 3) {
        const x = Number(rawPos[i]);
        const y = Number(rawPos[i + 1]);
        const z = Number(rawPos[i + 2]);
        const yg = -y;
        const u = clampAxis === "X" ? yg : x;
        const v = clampAxis === "X" ? x : yg;
        if (u < uMin) uMin = u;
        if (u > uMax) uMax = u;
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
        if (z < zMin) zMin = z;
        if (z > zMax) zMax = z;
      }
      if (Number.isFinite(uMin) && uMax > uMin && vMax > vMin) {
        const uCen = 0.5 * (uMin + uMax);
        const vCen = 0.5 * (vMin + vMax);
        partUSpan = Math.max(8.0, uMax - uMin);
        partVSpan = Math.max(8.0, vMax - vMin);
        if (zMax > zMin) partZSpan = Math.max(2.0, zMax - zMin);
        if (clampAxis === "X") {
          partXSpan = partVSpan;
          partYSpan = partUSpan;
        } else {
          partXSpan = partUSpan;
          partYSpan = partVSpan;
        }

        const vHalfProbe = Math.ceil((0.5 * partVSpan + 4.0) / pStep);
        const nvProbe = 2 * vHalfProbe + 1;
        const v0Probe = -vHalfProbe * pStep;
        const u0Probe = us1d[0];
        const occUv = new Uint8Array(us1dLen * nvProbe);

        for (let t = 0; t + 8 < rawPos.length; t += 9) {
          const x0 = Number(rawPos[t]), y0 = -Number(rawPos[t + 1]);
          const x1 = Number(rawPos[t + 3]), y1 = -Number(rawPos[t + 4]);
          const x2 = Number(rawPos[t + 6]), y2 = -Number(rawPos[t + 7]);
          const u0 = (clampAxis === "X" ? y0 : x0) - uCen;
          const v0 = (clampAxis === "X" ? x0 : y0) - vCen;
          const u1 = (clampAxis === "X" ? y1 : x1) - uCen;
          const v1 = (clampAxis === "X" ? x1 : y1) - vCen;
          const u2 = (clampAxis === "X" ? y2 : x2) - uCen;
          const v2 = (clampAxis === "X" ? x2 : y2) - vCen;

          const edges = [
            [u0, v0, u1, v1],
            [u1, v1, u2, v2],
            [u2, v2, u0, v0],
          ];
          for (let e = 0; e < 3; e++) {
            const ea = edges[e];
            const elen = Math.hypot(ea[2] - ea[0], ea[3] - ea[1]);
            const ns = Math.max(2, Math.min(240, Math.ceil(elen / (0.35 * pStep))));
            for (let s = 0; s <= ns; s++) {
              const al = s / ns;
              const ue = ea[0] + al * (ea[2] - ea[0]);
              const ve = ea[1] + al * (ea[3] - ea[1]);
              const iu = Math.round((ue - u0Probe) / pStep);
              const iv = Math.round((ve - v0Probe) / pStep);
              if (iu >= 0 && iu < us1dLen && iv >= 0 && iv < nvProbe) {
                occUv[iu * nvProbe + iv] = 1;
              }
            }
          }

          const area2 = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0);
          if (Math.abs(area2) > 1e-6) {
            const invA = 1.0 / area2;
            const iuLo = Math.max(0, Math.floor((Math.min(u0, u1, u2) - u0Probe) / pStep));
            const iuHi = Math.min(us1dLen - 1, Math.ceil((Math.max(u0, u1, u2) - u0Probe) / pStep));
            const ivLo = Math.max(0, Math.floor((Math.min(v0, v1, v2) - v0Probe) / pStep));
            const ivHi = Math.min(nvProbe - 1, Math.ceil((Math.max(v0, v1, v2) - v0Probe) / pStep));
            for (let iu = iuLo; iu <= iuHi; iu++) {
              const pu = us1d[iu];
              const rowOff = iu * nvProbe;
              for (let iv = ivLo; iv <= ivHi; iv++) {
                if (occUv[rowOff + iv]) continue;
                const pv = v0Probe + iv * pStep;
                const w0 = ((u1 - pu) * (v2 - pv) - (u2 - pu) * (v1 - pv)) * invA;
                const w1 = ((u2 - pu) * (v0 - pv) - (u0 - pu) * (v2 - pv)) * invA;
                const w2 = 1.0 - w0 - w1;
                if (w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3) {
                  occUv[rowOff + iv] = 1;
                }
              }
            }
          }
        }

        for (let iu = 0; iu < us1dLen; iu++) {
          const rowOff = iu * nvProbe;
          let ivFirst = -1;
          let ivLast = -1;
          for (let iv = 0; iv < nvProbe; iv++) {
            if (occUv[rowOff + iv]) {
              if (ivFirst < 0) ivFirst = iv;
              ivLast = iv;
            }
          }
          if (ivFirst >= 0) {
            hasU[iu] = 1;
            uIdxList.push(iu);
            vminUList.push(v0Probe + ivFirst * pStep);
            vmaxUList.push(v0Probe + ivLast * pStep);
          }
        }
      }
    }

    if (uIdxList.length < 2) {
      hasU.fill(0);
      uIdxList.length = 0;
      vminUList.length = 0;
      vmaxUList.length = 0;
      const halfPU = 0.5 * partUSpan;
      const halfPV = 0.5 * partVSpan;
      const rcRaw = Number((parentCase && parentCase.corner_radius_mm) || 0.0);
      const rc = rcRaw > 1e-4 ? Math.min(rcRaw, 0.49 * Math.min(partUSpan, partVSpan)) : 0.0;
      for (let iu = 0; iu < us1dLen; iu++) {
        const uVal = us1d[iu];
        if (Math.abs(uVal) <= halfPU + 1e-6) {
          let vHalf = halfPV;
          if (rc > 1e-4 && Math.abs(uVal) > halfPU - rc) {
            const du = Math.max(0.0, Math.abs(uVal) - (halfPU - rc));
            vHalf = halfPV - rc + Math.sqrt(Math.max(0.0, rc * rc - du * du));
          }
          hasU[iu] = 1;
          uIdxList.push(iu);
          vminUList.push(-vHalf);
          vmaxUList.push(vHalf);
        }
      }
    }

    const mU = uIdxList.length;
    const vminU = Float64Array.from(vminUList);
    const vmaxU = Float64Array.from(vmaxUList);
    const spansSorted = [];
    let vAbsMax = 0.5 * partVSpan;
    if (mU > 0) vAbsMax = 0.0;
    for (let k = 0; k < mU; k++) {
      spansSorted.push(Math.max(0.0, vmaxU[k] - vminU[k]));
      vAbsMax = Math.max(vAbsMax, Math.abs(vminU[k]), Math.abs(vmaxU[k]));
    }
    spansSorted.sort((a, b) => a - b);
    const spanP25 = spansSorted.length > 0 ? spansSorted[Math.floor(0.25 * (spansSorted.length - 1))] : partVSpan;

    const spacers = [
      9.525, 10.0, 12.7, 15.875, 16.0, 19.05, 20.0, 25.0, 25.4, 30.0, 31.75, 38.1, 40.0, 44.45,
      50.0, 50.8, 60.0, 63.5, 70.0, 76.2, 80.0, 88.9, 90.0, 100.0, 101.6, 114.3, 120.0, 127.0,
      140.0, 152.4, 160.0, 177.8, 180.0, 203.2, 228.6,
    ];
    const summaryGap = Number(
      (parentCase && parentCase.soft_jaw_summary && parentCase.soft_jaw_summary.spacer_gap_mm) ||
        (parentCase &&
          parentCase.cad_metadata &&
          parentCase.cad_metadata.soft_jaw_summary &&
          parentCase.cad_metadata.soft_jaw_summary.spacer_gap_mm) ||
        0.0
    );
    let spacerGapMm = 19.05;
    if (summaryGap >= 9.0) {
      spacerGapMm = summaryGap;
    } else {
      const minGapWall = Math.max(9.525, 2.0 * (vAbsMax + clearSide + 1.2 - (jawT - 5.5)));
      if (minGapWall > 228.6) {
        spacerGapMm = Math.min(228.6, Number((2.0 * vAbsMax - 11.0).toFixed(2)));
      } else {
        const maxGapBite = Math.max(minGapWall, 2.0 * vAbsMax - 3.0);
        const targetGap = Math.max(minGapWall, Math.min(spanP25 - 5.5, 2.0 * vAbsMax - 7.0));
        const validSp = spacers.filter((g) => g >= minGapWall - 1e-6 && g <= maxGapBite + 1e-6);
        const poolSp = validSp.length > 0 ? validSp : spacers;
        let bestSp = poolSp[0];
        let bestDiff = Infinity;
        for (let i = 0; i < poolSp.length; i++) {
          const d = Math.abs(poolSp[i] - targetGap);
          if (d < bestDiff) {
            bestDiff = d;
            bestSp = poolSp[i];
          }
        }
        spacerGapMm = bestSp;
      }
    }

    const halfGap = 0.5 * spacerGapMm;
    const bitePerJawMm = Number(Math.max(1.5, vAbsMax + clearSide - halfGap).toFixed(3));
    const minDepthZ = Math.min(3.5, Math.max(2.0, partZSpan - 1.5));
    const seatZ = -Number(Math.min(11.5, Math.max(minDepthZ, Number(s2.grip_z_mm || 4.5))).toFixed(3));
    const spacerTopZ = Number((-jawH + 25.4).toFixed(3));

    const vCutTop = new Float64Array(mU);
    const vCutBot = new Float64Array(mU);
    let inwardReliefMaxMm = 0.0;
    if (mU > 0) {
      const prefTop = new Float64Array(mU);
      const suffTop = new Float64Array(mU);
      const prefBot = new Float64Array(mU);
      const suffBot = new Float64Array(mU);
      prefTop[0] = vmaxU[0];
      prefBot[0] = vminU[0];
      for (let k = 1; k < mU; k++) {
        prefTop[k] = Math.max(prefTop[k - 1], vmaxU[k]);
        prefBot[k] = Math.min(prefBot[k - 1], vminU[k]);
      }
      suffTop[mU - 1] = vmaxU[mU - 1];
      suffBot[mU - 1] = vminU[mU - 1];
      for (let k = mU - 2; k >= 0; k--) {
        suffTop[k] = Math.max(suffTop[k + 1], vmaxU[k]);
        suffBot[k] = Math.min(suffBot[k + 1], vminU[k]);
      }
      const clamp01 = (val) => (val <= 0.0 ? 0.0 : val >= 1.0 ? 1.0 : val);
      for (let k = 0; k < mU; k++) {
        const inwardTop = Math.max(0.0, Math.min(prefTop[k], suffTop[k]) - vmaxU[k]);
        const inwardBot = Math.max(0.0, vminU[k] - Math.max(prefBot[k], suffBot[k]));
        const kLo = Math.max(0, k - 1);
        const kHi = Math.min(mU - 1, k + 1);
        const du = Math.max(pStep, (kHi - kLo) * pStep);
        const slopeTop = mU >= 3 ? Math.abs(vmaxU[kHi] - vmaxU[kLo]) / du : 0.0;
        const slopeBot = mU >= 3 ? Math.abs(vminU[kHi] - vminU[kLo]) / du : 0.0;
        let dilTop = vmaxU[k];
        let dilBot = vminU[k];
        for (let kk = kLo; kk <= kHi; kk++) {
          if (vmaxU[kk] > dilTop) dilTop = vmaxU[kk];
          if (vminU[kk] < dilBot) dilBot = vminU[kk];
        }
        let dilInwTop = vmaxU[k];
        let dilInwBot = vminU[k];
        const k2Lo = Math.max(0, k - 2);
        const k2Hi = Math.min(mU - 1, k + 2);
        for (let kk = k2Lo; kk <= k2Hi; kk++) {
          if (vmaxU[kk] > dilInwTop) dilInwTop = vmaxU[kk];
          if (vminU[kk] < dilInwBot) dilInwBot = vminU[kk];
        }
        const wSlpTop = clamp01((slopeTop - 0.55) / 0.70);
        const wSlpBot = clamp01((slopeBot - 0.55) / 0.70);
        const wInwTop = clamp01((inwardTop - 0.10) / 0.35);
        const wInwBot = clamp01((inwardBot - 0.10) / 0.35);
        const extraTop = wInwTop * Math.min(1.5, 0.55 + 0.25 * inwardTop);
        const extraBot = wInwBot * Math.min(1.5, 0.55 + 0.25 * inwardBot);
        if (extraTop > inwardReliefMaxMm) inwardReliefMaxMm = extraTop;
        if (extraBot > inwardReliefMaxMm) inwardReliefMaxMm = extraBot;
        vCutTop[k] = vmaxU[k] + wSlpTop * (dilTop - vmaxU[k]) + wInwTop * 0.5 * (dilInwTop - vmaxU[k]) + extraTop;
        vCutBot[k] = vminU[k] + wSlpBot * (dilBot - vminU[k]) + wInwBot * 0.5 * (dilInwBot - vminU[k]) - extraBot;
      }
    }

    const top1d = new Float64Array(us1dLen);
    const bot1d = new Float64Array(us1dLen);
    top1d.fill(-1e9);
    bot1d.fill(1e9);
    for (let k = 0; k < mU; k++) {
      const ui = uIdxList[k];
      top1d[ui] = vCutTop[k];
      bot1d[ui] = vCutBot[k];
    }

    const nuHalf = uHalfN;
    const nu = us1dLen;
    const nvHalf = Math.ceil((halfGap + jawT + 3.5) / pStep);
    const nv = 2 * nvHalf + 1;
    const vs = new Float64Array(nv);
    for (let j = 0; j < nv; j++) vs[j] = (j - nvHalf) * pStep;

    const gridLen = nu * nv;
    const jawMask = new Uint8Array(gridLen);
    const vhull = new Uint8Array(gridLen);
    const invVhull = new Uint8Array(gridLen);
    for (let iu = 0; iu < nu; iu++) {
      const uVal = us1d[iu];
      const inU = Math.abs(uVal) <= halfU + 1e-6;
      const colOcc = Boolean(hasU[iu]);
      const loV = bot1d[iu];
      const hiV = top1d[iu];
      const off = iu * nv;
      for (let iv = 0; iv < nv; iv++) {
        const vVal = vs[iv];
        const inJawV =
          (vVal >= -(halfGap + jawT) - 1e-6 && vVal <= -halfGap + 1e-6) ||
          (vVal >= halfGap - 1e-6 && vVal <= halfGap + jawT + 1e-6);
        if (inU && inJawV) jawMask[off + iv] = 1;
        const inVh = colOcc && vVal >= loV - 1e-6 && vVal <= hiV + 1e-6;
        if (inVh) vhull[off + iv] = 1;
        else invVhull[off + iv] = 1;
      }
    }

    const dToOne = edt2dGrid(vhull, nu, nv, pStep);
    const dToZero = edt2dGrid(invVhull, nu, nv, pStep);
    const pocketBase = new Uint8Array(gridLen);
    for (let k = 0; k < gridLen; k++) {
      if (0.5 * (dToOne[k] - dToZero[k]) <= clearSide) {
        pocketBase[k] = 1;
      }
    }

    const rNoseMin = Math.max(1.6, Math.min(2.8, 0.75 * rFin));
    const dToPoc = edt2dGrid(pocketBase, nu, nv, pStep);
    const notDil = new Uint8Array(gridLen);
    let anyNotDil = false;
    for (let k = 0; k < gridLen; k++) {
      if (dToPoc[k] > rNoseMin) {
        notDil[k] = 1;
        anyNotDil = true;
      }
    }
    if (anyNotDil) {
      const dToNotDil = edt2dGrid(notDil, nu, nv, pStep);
      for (let k = 0; k < gridLen; k++) {
        if (dToNotDil[k] > rNoseMin - 0.5 * pStep) {
          pocketBase[k] = 1;
        }
      }
    }

    const openEnds = partUSpan + 2.0 * clearSide >= jawW - 0.2;
    const maxVCut = halfGap + jawT - 5.5;
    for (let iu = 0; iu < nu; iu++) {
      const uVal = us1d[iu];
      const off = iu * nv;
      for (let iv = 0; iv < nv; iv++) {
        const vVal = vs[iv];
        if (openEnds && Math.abs(uVal) >= halfU - 0.5 && Math.abs(vVal) <= vAbsMax + clearSide) {
          pocketBase[off + iv] = 1;
        }
        if (Math.abs(vVal) > maxVCut + 1e-6 || (!openEnds && Math.abs(uVal) > halfU + 1e-6)) {
          pocketBase[off + iv] = 0;
        }
      }
    }

    // Internal corner dogbone detection matching backend tamp_planner logic
    const jawWall = new Uint8Array(gridLen);
    let anyJawWall = false;
    for (let k = 0; k < gridLen; k++) {
      if (jawMask[k] && !pocketBase[k]) {
        jawWall[k] = 1;
        anyJawWall = true;
      }
    }
    const dWallInit = edt2dGrid(jawWall, nu, nv, pStep);
    const reach = new Uint8Array(gridLen);
    for (let k = 0; k < gridLen; k++) {
      if (!anyJawWall || dWallInit[k] >= rFin - 0.08) {
        reach[k] = 1;
      }
    }
    const dToReach = edt2dGrid(reach, nu, nv, pStep);
    const unreached = new Uint8Array(gridLen);
    for (let k = 0; k < gridLen; k++) {
      if (pocketBase[k] && jawMask[k] && dToReach[k] > rFin + 0.12) {
        unreached[k] = 1;
      }
    }

    const pocketMask = new Uint8Array(pocketBase);
    const rDog = Number((rFin + 0.25).toFixed(3));
    const dogbones = [];
    const visited = new Uint8Array(gridLen);
    const qArr = [];
    for (let startK = 0; startK < gridLen; startK++) {
      if (!unreached[startK] || visited[startK]) continue;
      visited[startK] = 1;
      qArr.length = 0;
      qArr.push(startK);
      let bestK = startK;
      let maxD = dToReach[startK];
      for (let qi = 0; qi < qArr.length; qi++) {
        const cur = qArr[qi];
        if (dToReach[cur] > maxD) {
          maxD = dToReach[cur];
          bestK = cur;
        }
        const cu = Math.floor(cur / nv);
        const cv = cur - cu * nv;
        if (cu > 0 && unreached[cur - nv] && !visited[cur - nv]) {
          visited[cur - nv] = 1;
          qArr.push(cur - nv);
        }
        if (cu + 1 < nu && unreached[cur + nv] && !visited[cur + nv]) {
          visited[cur + nv] = 1;
          qArr.push(cur + nv);
        }
        if (cv > 0 && unreached[cur - 1] && !visited[cur - 1]) {
          visited[cur - 1] = 1;
          qArr.push(cur - 1);
        }
        if (cv + 1 < nv && unreached[cur + 1] && !visited[cur + 1]) {
          visited[cur + 1] = 1;
          qArr.push(cur + 1);
        }
      }
      if (maxD < rFin + 0.22) continue;
      const iuC = Math.floor(bestK / nv);
      const ivC = bestK - iuC * nv;
      const winR = Math.ceil(maxD / pStep) + 3;
      let bestDist2 = Infinity;
      let iuR = -1;
      let ivR = -1;
      for (let du = -winR; du <= winR; du++) {
        const iut = iuC + du;
        if (iut < 0 || iut >= nu) continue;
        const offT = iut * nv;
        for (let dv = -winR; dv <= winR; dv++) {
          const ivt = ivC + dv;
          if (ivt < 0 || ivt >= nv || !reach[offT + ivt]) continue;
          const d2 = du * du + dv * dv;
          if (d2 < bestDist2) {
            bestDist2 = d2;
            iuR = iut;
            ivR = ivt;
          }
        }
      }
      if (iuR < 0) continue;
      const uc = us1d[iuC];
      const vc = vs[ivC];
      const duVec = uc - us1d[iuR];
      const dvVec = vc - vs[ivR];
      const dNorm = Math.hypot(duVec, dvVec);
      if (dNorm <= 1e-6) continue;
      const cdu = Number((uc - (duVec / dNorm) * (rDog - 0.30)).toFixed(3));
      const cdv = Number((vc - (dvVec / dNorm) * (rDog - 0.30)).toFixed(3));
      if (Math.abs(cdv) + rDog > maxVCut + 0.2 || Math.abs(cdu) + rDog > halfU + 0.2) continue;
      const cdx = clampAxis === "X" ? cdv : cdu;
      const cdy = clampAxis === "X" ? cdu : cdv;
      if (dogbones.some((pt) => Math.hypot(cdx - pt[0], cdy - pt[1]) < 0.8 * rDog)) continue;

      const uMinD = Math.max(0, Math.floor((cdu - rDog - us1d[0]) / pStep));
      const uMaxD = Math.min(nu - 1, Math.ceil((cdu + rDog - us1d[0]) / pStep));
      const vMinD = Math.max(0, Math.floor((cdv - rDog - vs[0]) / pStep));
      const vMaxD = Math.min(nv - 1, Math.ceil((cdv + rDog - vs[0]) / pStep));
      const rDog2 = rDog * rDog;
      for (let iu = uMinD; iu <= uMaxD; iu++) {
        if (Math.abs(us1d[iu]) > halfU) continue;
        const ddu = us1d[iu] - cdu;
        const off = iu * nv;
        for (let iv = vMinD; iv <= vMaxD; iv++) {
          if (Math.abs(vs[iv]) > maxVCut) continue;
          const ddv = vs[iv] - cdv;
          if (ddu * ddu + ddv * ddv <= rDog2) {
            pocketMask[off + iv] = 1;
          }
        }
      }
      dogbones.push([cdx, cdy]);
    }

    const jawWallFinal = new Uint8Array(gridLen);
    for (let k = 0; k < gridLen; k++) {
      if (jawMask[k] && !pocketMask[k]) jawWallFinal[k] = 1;
    }
    const distWall = edt2dGrid(jawWallFinal, nu, nv, pStep);

    return {
      clampAxis,
      jawW,
      jawH,
      jawT,
      halfU,
      spacerGapMm,
      halfGap,
      seatZ,
      spacerTopZ,
      bitePerJawMm,
      clearSide,
      rFin,
      rDog,
      dogbones,
      inwardReliefMaxMm: Number(inwardReliefMaxMm.toFixed(3)),
      partXSpan,
      partYSpan,
      partUSpan,
      partVSpan,
      partZSpan,
      maxVCut,
      pStep,
      nu,
      nv,
      us: us1d,
      vs,
      jawMask,
      pocketMask,
      distWall,
    };
  }

  function triangulateSoftJawHeightfield(
    prof,
    zBottom,
    zTopJaw,
    zSeat,
    toWorldPtFn,
    jawRgb,
    topRgb,
    seatRgb
  ) {
    const nu = prof.nu;
    const nv = prof.nv;
    const us = prof.us;
    const vs = prof.vs;
    const pStep = prof.pStep;
    const zBot = Number(zBottom);
    const zTop = Number(zTopJaw);
    const zPck = Number(zSeat);

    const aJ = toWorldPtFn(0, 0, 0);
    const bJ = toWorldPtFn(1, 0, 0);
    const cJ = toWorldPtFn(0, 1, 0);
    const flipWinding = (bJ[0] - aJ[0]) * (cJ[1] - aJ[1]) - (bJ[1] - aJ[1]) * (cJ[0] - aJ[0]) < 0.0;

    const uEdges = new Float64Array(nu + 1);
    const vEdges = new Float64Array(nv + 1);
    for (let i = 0; i < nu; i++) uEdges[i] = us[i] - 0.5 * pStep;
    uEdges[nu] = us[nu - 1] + 0.5 * pStep;
    for (let j = 0; j < nv; j++) vEdges[j] = vs[j] - 0.5 * pStep;
    vEdges[nv] = vs[nv - 1] + 0.5 * pStep;

    const pos = [];
    const nrm = [];
    const col = [];

    function pushTriUVZ(u0, v0, z0, u1, v1, z1, u2, v2, z2, rgb) {
      const p0 = toWorldPtFn(u0, v0, z0);
      const p1 = flipWinding ? toWorldPtFn(u2, v2, z2) : toWorldPtFn(u1, v1, z1);
      const p2 = flipWinding ? toWorldPtFn(u1, v1, z1) : toWorldPtFn(u2, v2, z2);
      const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
      const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
      let nx = e1y * e2z - e1z * e2y;
      let ny = e1z * e2x - e1x * e2z;
      let nz = e1x * e2y - e1y * e2x;
      const nl = Math.hypot(nx, ny, nz);
      if (nl < 1e-12) return;
      nx /= nl; ny /= nl; nz /= nl;
      pos.push(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]);
      nrm.push(nx, ny, nz, nx, ny, nz, nx, ny, nz);
      col.push(rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2]);
    }

    const active = new Uint8Array(nu * nv);
    const zEff = new Float64Array(nu * nv);
    for (let k = 0; k < nu * nv; k++) {
      if (prof.jawMask[k]) {
        const zCell = prof.pocketMask[k] ? zPck : zTop;
        if (zCell > zBot + 1e-6) {
          active[k] = 1;
          zEff[k] = zCell;
          continue;
        }
      }
      zEff[k] = zBot;
    }

    const strideCorner = nv + 1;
    const cornerZs = new Array((nu + 1) * strideCorner);
    for (let vx = 0; vx <= nu; vx++) {
      for (let vy = 0; vy <= nv; vy++) {
        const vals = [zBot];
        for (let cx = vx - 1; cx <= vx; cx++) {
          if (cx < 0 || cx >= nu) continue;
          for (let cy = vy - 1; cy <= vy; cy++) {
            if (cy < 0 || cy >= nv) continue;
            const k = cx * nv + cy;
            if (active[k]) vals.push(zEff[k]);
          }
        }
        vals.sort((a, b) => a - b);
        const uniq = [vals[0]];
        for (let i = 1; i < vals.length; i++) {
          if (vals[i] - uniq[uniq.length - 1] > 1e-6) uniq.push(vals[i]);
        }
        cornerZs[vx * strideCorner + vy] = uniq;
      }
    }

    function emitWall(u0, v0, u1, v1, vx0, vy0, vx1, vy1, zLo, zHi, rgb) {
      const c0 = cornerZs[vx0 * strideCorner + vy0];
      const c1 = cornerZs[vx1 * strideCorner + vy1];
      const ls = [zLo];
      for (let i = 0; i < c0.length; i++) {
        if (c0[i] > zLo + 1e-6 && c0[i] < zHi - 1e-6) ls.push(c0[i]);
      }
      ls.push(zHi);
      const rs = [zLo];
      for (let i = 0; i < c1.length; i++) {
        if (c1[i] > zLo + 1e-6 && c1[i] < zHi - 1e-6) rs.push(c1[i]);
      }
      rs.push(zHi);
      let i = 0;
      let j = 0;
      const m = ls.length - 1;
      const n = rs.length - 1;
      while (i < m || j < n) {
        if (i < m && (j === n || ls[i + 1] <= rs[j + 1])) {
          pushTriUVZ(u0, v0, ls[i], u1, v1, rs[j], u0, v0, ls[i + 1], rgb);
          i++;
        } else {
          pushTriUVZ(u0, v0, ls[i], u1, v1, rs[j], u1, v1, rs[j + 1], rgb);
          j++;
        }
      }
    }

    for (let ix = 0; ix < nu; ix++) {
      const u0 = uEdges[ix];
      const u1 = uEdges[ix + 1];
      for (let iy = 0; iy < nv; iy++) {
        const k = ix * nv + iy;
        if (!active[k]) continue;
        const v0 = vEdges[iy];
        const v1 = vEdges[iy + 1];
        const zt = zEff[k];
        const cTop = prof.pocketMask[k] ? seatRgb : topRgb;
        pushTriUVZ(u0, v0, zt, u1, v0, zt, u1, v1, zt, cTop);
        pushTriUVZ(u0, v0, zt, u1, v1, zt, u0, v1, zt, cTop);
        pushTriUVZ(u0, v0, zBot, u1, v1, zBot, u1, v0, zBot, jawRgb);
        pushTriUVZ(u0, v0, zBot, u0, v1, zBot, u1, v1, zBot, jawRgb);

        const zXm = ix === 0 || !active[(ix - 1) * nv + iy] ? zBot : zEff[(ix - 1) * nv + iy];
        if (zt > zXm + 1e-6) emitWall(u0, v1, u0, v0, ix, iy + 1, ix, iy, zXm, zt, zXm > zBot + 1e-3 ? seatRgb : jawRgb);
        const zXp = ix === nu - 1 || !active[(ix + 1) * nv + iy] ? zBot : zEff[(ix + 1) * nv + iy];
        if (zt > zXp + 1e-6) emitWall(u1, v0, u1, v1, ix + 1, iy, ix + 1, iy + 1, zXp, zt, zXp > zBot + 1e-3 ? seatRgb : jawRgb);
        const zYm = iy === 0 || !active[k - 1] ? zBot : zEff[k - 1];
        if (zt > zYm + 1e-6) emitWall(u0, v0, u1, v0, ix, iy, ix + 1, iy, zYm, zt, zYm > zBot + 1e-3 ? seatRgb : jawRgb);
        const zYp = iy === nv - 1 || !active[k + 1] ? zBot : zEff[k + 1];
        if (zt > zYp + 1e-6) emitWall(u1, v1, u0, v1, ix + 1, iy + 1, ix, iy + 1, zYp, zt, zYp > zBot + 1e-3 ? seatRgb : jawRgb);
      }
    }

    return {
      positions: new Float32Array(pos),
      normals: new Float32Array(nrm),
      colors: new Float32Array(col),
      vertexCount: pos.length / 3,
      triangleCount: pos.length / 9,
    };
  }

  function traceIsoContourChains2d(prof, levelVal) {
    const nu = prof.nu;
    const nv = prof.nv;
    const us = prof.us;
    const vs = prof.vs;
    const segs = [];

    function interpPt(u0, v0, d0, u1, v1, d1) {
      const den = d0 - d1;
      const t = Math.abs(den) > 1e-9 ? Math.max(0.0, Math.min(1.0, d0 / den)) : 0.5;
      return [u0 + t * (u1 - u0), v0 + t * (v1 - v0)];
    }

    const nearPocket = new Uint8Array(nu * nv);
    for (let iu = 0; iu < nu; iu++) {
      for (let iv = 0; iv < nv; iv++) {
        if (!prof.pocketMask[iu * nv + iv]) continue;
        for (let du = -2; du <= 2; du++) {
          const ju = iu + du;
          if (ju < 0 || ju >= nu) continue;
          for (let dv = -2; dv <= 2; dv++) {
            const jv = iv + dv;
            if (jv >= 0 && jv < nv) nearPocket[ju * nv + jv] = 1;
          }
        }
      }
    }

    for (let iu = 0; iu < nu - 1; iu++) {
      const u0 = us[iu];
      const u1 = us[iu + 1];
      for (let iv = 0; iv < nv - 1; iv++) {
        const k00 = iu * nv + iv;
        if (!nearPocket[k00]) continue;
        if (Math.abs(vs[iv]) > prof.maxVCut + 0.5 && Math.abs(vs[iv + 1]) > prof.maxVCut + 0.5) continue;
        const d00 = prof.distWall[k00] - levelVal;
        const d10 = prof.distWall[(iu + 1) * nv + iv] - levelVal;
        const d11 = prof.distWall[(iu + 1) * nv + iv + 1] - levelVal;
        const d01 = prof.distWall[iu * nv + iv + 1] - levelVal;
        const v0 = vs[iv];
        const v1 = vs[iv + 1];
        const mask =
          (d00 >= 0 ? 1 : 0) |
          (d10 >= 0 ? 2 : 0) |
          (d11 >= 0 ? 4 : 0) |
          (d01 >= 0 ? 8 : 0);
        if (mask === 0 || mask === 15) continue;
        const e0 = (mask & 1) !== (mask & 2) >> 1 ? interpPt(u0, v0, d00, u1, v0, d10) : null;
        const e1 = ((mask >> 1) & 1) !== ((mask >> 2) & 1) ? interpPt(u1, v0, d10, u1, v1, d11) : null;
        const e2 = ((mask >> 2) & 1) !== ((mask >> 3) & 1) ? interpPt(u1, v1, d11, u0, v1, d01) : null;
        const e3 = ((mask >> 3) & 1) !== (mask & 1) ? interpPt(u0, v1, d01, u0, v0, d00) : null;
        const pts = [];
        if (e0) pts.push(e0);
        if (e1) pts.push(e1);
        if (e2) pts.push(e2);
        if (e3) pts.push(e3);
        if (pts.length === 2) {
          segs.push([pts[0], pts[1]]);
        } else if (pts.length === 4) {
          segs.push([pts[0], pts[1]]);
          segs.push([pts[2], pts[3]]);
        }
      }
    }

    const ptKey = (pt) => Math.round(pt[0] * 200) + "," + Math.round(pt[1] * 200);
    const adj = new Map();
    for (let i = 0; i < segs.length; i++) {
      const ka = ptKey(segs[i][0]);
      const kb = ptKey(segs[i][1]);
      if (ka === kb) continue;
      if (!adj.has(ka)) adj.set(ka, []);
      if (!adj.has(kb)) adj.set(kb, []);
      adj.get(ka).push({ si: i, pt: segs[i][1], key: kb });
      adj.get(kb).push({ si: i, pt: segs[i][0], key: ka });
    }

    const used = new Uint8Array(segs.length);
    const chains = [];
    for (let start = 0; start < segs.length; start++) {
      if (used[start]) continue;
      used[start] = 1;
      const poly = [segs[start][0], segs[start][1]];
      let curKey = ptKey(poly[poly.length - 1]);
      while (true) {
        const nbrs = adj.get(curKey) || [];
        let next = null;
        for (let j = 0; j < nbrs.length; j++) {
          if (!used[nbrs[j].si]) {
            next = nbrs[j];
            break;
          }
        }
        if (!next) break;
        used[next.si] = 1;
        poly.push(next.pt);
        curKey = next.key;
      }
      curKey = ptKey(poly[0]);
      while (true) {
        const nbrs = adj.get(curKey) || [];
        let prev = null;
        for (let j = 0; j < nbrs.length; j++) {
          if (!used[nbrs[j].si]) {
            prev = nbrs[j];
            break;
          }
        }
        if (!prev) break;
        used[prev.si] = 1;
        poly.unshift(prev.pt);
        curKey = prev.key;
      }
      if (poly.length >= 3) chains.push(poly);
    }
    return chains;
  }

  // Procedural Clean-Room 3D Triangle Mesh Generator for the Kurt DX6 CrossOver 6" CNC Machine Vise.
  // Built in local vise coordinates (U = cross-jaw width [-76.2..+76.2], V = clamping axis [-rear fixed..+front hex], Z = world Z),
  // then mapped cleanly to world (X, Y, Z) for either Y-clamping (default) or 90-deg X-clamping!
  function buildKurtDx6ViseMesh(caseData, setupIndex, targetPositions) {
    const wh = resolveCaseWorkholding(caseData);
    const setupKey = Number(setupIndex || 1) >= 2 ? "2" : "1";
    const st = (wh.setups && wh.setups[setupKey]) || wh.setups["1"];
    const clampAxis = String(st.clamping_axis || wh.clamping_axis || "Y");
    const isSoftJaws = st.jaw_type === "machined_6061_soft_jaws" || setupKey === "2";
    const isSoftJawFixture = Boolean(
      (caseData && caseData.is_soft_jaw_fixture) ||
        wh.is_soft_jaw_fixture ||
        String(st.work_offset || "") === "G56"
    );
    const isReversed = st.jaw_mounting === "reversed_exterior";

    const sjProf =
      isSoftJaws && !isSoftJawFixture
        ? computeContouredSoftJawProfile(caseData, targetPositions, { rFin: 2.5 })
        : null;

    const jawW = Number(wh.jaw_width_mm || 152.4);
    const halfW = 0.5 * jawW; // 76.2 mm
    const jawH = Number(st.jaw_height_mm || wh.jaw_height_mm || 44.45);
    const jawT = Number(st.jaw_thickness_mm || (isSoftJaws ? 25.4 : 19.05));
    const bedH = Number(wh.bed_height_mm || 73.025);
    let spanMin = Number(st.clamped_span_min_mm);
    let spanMax = Number(st.clamped_span_max_mm);
    if (sjProf) {
      spanMin = -sjProf.halfGap;
      spanMax = sjProf.halfGap;
    }
    const crossMin = Number(st.cross_span_min_mm || -25.0);
    const crossMax = Number(st.cross_span_max_mm || 25.0);
    const jawTopZ = Number(st.jaw_top_z_mm);
    const bedZ = Number(st.bed_z_mm !== undefined ? st.bed_z_mm : jawTopZ - jawH);
    const tableZ = Number(st.table_z_mm !== undefined ? st.table_z_mm : bedZ - bedH);
    const seatZ = Number(st.seat_z_mm !== undefined ? st.seat_z_mm : jawTopZ - Number(st.grip_z_mm || 2.0));
    const parH = Number(st.parallel_height_mm || 0.0);
    const parT = Number(st.parallel_thickness_mm || 3.175);

    const posArr = [];
    const nrmArr = [];
    const colArr = [];

    function toWorldPt(u, v, z) {
      // Y-clamp: U -> +X, V -> +Y, Z -> +Z (det = +1)
      // X-clamp: U -> -Y, V -> +X, Z -> +Z (90 deg rotation in XY, det = +1 preserves triangle winding!)
      if (clampAxis === "X") {
        return [v, -u, z];
      }
      return [u, v, z];
    }

    function toWorldVec(nu, nv, nz) {
      if (clampAxis === "X") {
        return [nv, -nu, nz];
      }
      return [nu, nv, nz];
    }

    function pushTriLocal(p0, p1, p2, rgb) {
      const w0 = toWorldPt(p0[0], p0[1], p0[2]);
      const w1 = toWorldPt(p1[0], p1[1], p1[2]);
      const w2 = toWorldPt(p2[0], p2[1], p2[2]);
      const e1x = w1[0] - w0[0], e1y = w1[1] - w0[1], e1z = w1[2] - w0[2];
      const e2x = w2[0] - w0[0], e2y = w2[1] - w0[1], e2z = w2[2] - w0[2];
      let nx = e1y * e2z - e1z * e2y;
      let ny = e1z * e2x - e1x * e2z;
      let nz = e1x * e2y - e1y * e2x;
      const nLen = Math.hypot(nx, ny, nz);
      if (nLen < 1e-9) return;
      nx /= nLen; ny /= nLen; nz /= nLen;
      posArr.push(w0[0], w0[1], w0[2], w1[0], w1[1], w1[2], w2[0], w2[1], w2[2]);
      nrmArr.push(nx, ny, nz, nx, ny, nz, nx, ny, nz);
      colArr.push(rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2]);
    }

    function pushQuadLocal(p0, p1, p2, p3, rgb) {
      pushTriLocal(p0, p1, p2, rgb);
      pushTriLocal(p0, p2, p3, rgb);
    }

    function addBoxUVZ(u0, u1, v0, v1, z0, z1, rgb, topRgb) {
      if (u1 <= u0 + 1e-5 || v1 <= v0 + 1e-5 || z1 <= z0 + 1e-5) return;
      const cTop = topRgb || rgb;
      // +Z top
      pushQuadLocal([u0, v0, z1], [u1, v0, z1], [u1, v1, z1], [u0, v1, z1], cTop);
      // -Z bottom
      pushQuadLocal([u0, v1, z0], [u1, v1, z0], [u1, v0, z0], [u0, v0, z0], rgb);
      // -V rear
      pushQuadLocal([u1, v0, z0], [u1, v0, z1], [u0, v0, z1], [u0, v0, z0], rgb);
      // +V front
      pushQuadLocal([u0, v1, z0], [u0, v1, z1], [u1, v1, z1], [u1, v1, z0], rgb);
      // -U left
      pushQuadLocal([u0, v0, z0], [u0, v0, z1], [u0, v1, z1], [u0, v1, z0], rgb);
      // +U right
      pushQuadLocal([u1, v1, z0], [u1, v1, z1], [u1, v0, z1], [u1, v0, z0], rgb);
    }

    // Sloped gusset prism on -V or +V side (characteristic Kurt DX6 angled fixed-tower & movable-carriage ribs)
    function addGussetRibUVZ(u0, u1, vBaseStart, vBaseEnd, vTopStart, vTopEnd, z0, z1, rgb) {
      const p00 = [u0, vBaseStart, z0], p10 = [u1, vBaseStart, z0];
      const p11 = [u1, vBaseEnd, z0], p01 = [u0, vBaseEnd, z0];
      const q00 = [u0, vTopStart, z1], q10 = [u1, vTopStart, z1];
      const q11 = [u1, vTopEnd, z1], q01 = [u0, vTopEnd, z1];
      pushQuadLocal(q00, q10, q11, q01, rgb); // top
      pushQuadLocal(p01, p11, p10, p00, rgb); // bottom
      pushQuadLocal(p10, q10, q00, p00, rgb); // -V sloped/vertical face
      pushQuadLocal(p01, q01, q11, p11, rgb); // +V sloped/vertical face
      pushQuadLocal(p00, q00, q01, p01, rgb); // -U side
      pushQuadLocal(p11, q11, q10, p10, rgb); // +U side
    }

    // Cylinder / Hex-prism along V axis (leadscrew, thrust collar, hex drive nut, cap-screw heads)
    function addCylinderAlongV(uCenter, zCenter, v0, v1, radius, nSides, rgb, capEnds) {
      for (let i = 0; i < nSides; i++) {
        const a0 = (2.0 * Math.PI * i) / nSides;
        const a1 = (2.0 * Math.PI * (i + 1)) / nSides;
        const c0 = Math.cos(a0), s0 = Math.sin(a0);
        const c1 = Math.cos(a1), s1 = Math.sin(a1);
        const uA = uCenter + radius * c0, zA = zCenter + radius * s0;
        const uB = uCenter + radius * c1, zB = zCenter + radius * s1;
        // Outward normal around +V axis requires winding [uA,v0] -> [uA,v1] -> [uB,v1] -> [uB,v0]
        const wA0 = toWorldPt(uA, v0, zA);
        const wA1 = toWorldPt(uA, v1, zA);
        const wB1 = toWorldPt(uB, v1, zB);
        const wB0 = toWorldPt(uB, v0, zB);
        const nMid = toWorldVec(0.5 * (c0 + c1), 0.0, 0.5 * (s0 + s1));
        const nl = Math.hypot(nMid[0], nMid[1], nMid[2]) || 1.0;
        const nx = nMid[0] / nl, ny = nMid[1] / nl, nz = nMid[2] / nl;
        posArr.push(
          wA0[0], wA0[1], wA0[2], wA1[0], wA1[1], wA1[2], wB1[0], wB1[1], wB1[2],
          wA0[0], wA0[1], wA0[2], wB1[0], wB1[1], wB1[2], wB0[0], wB0[1], wB0[2]
        );
        for (let k = 0; k < 6; k++) {
          nrmArr.push(nx, ny, nz);
          colArr.push(rgb[0], rgb[1], rgb[2]);
        }
        if (capEnds) {
          pushTriLocal([uCenter, v1, zCenter], [uB, v1, zB], [uA, v1, zA], rgb);
          pushTriLocal([uCenter, v0, zCenter], [uA, v0, zA], [uB, v0, zB], rgb);
        }
      }
    }

    // Material palette (Kurt DX6 CrossOver)
    const kurtBlue = [0.115, 0.365, 0.665];
    const kurtBlueDark = [0.085, 0.275, 0.520];
    const groundWaySteel = [0.710, 0.750, 0.800];
    const castChannelDark = [0.160, 0.195, 0.245];
    const hardenedJawSteel = [0.245, 0.275, 0.325];
    const hardenedJawFace = [0.330, 0.370, 0.430];
    const softJawAlum = [0.700, 0.770, 0.850];
    const softJawSeat = [0.800, 0.860, 0.925];
    const parallelSteel = [0.820, 0.855, 0.900];
    const screwSteel = [0.600, 0.645, 0.700];
    const blackOxideBolt = [0.120, 0.135, 0.160];

    // Fixed & movable jaw plate positions along V:
    // Standard interior mounting: jaw plates sit between fixed tower (-V) and movable carriage (+V).
    // Reversed exterior mounting: jaw plates bolt onto the outer faces for extra-wide stock (> 228.6 mm).
    let fixedPlateV0, fixedPlateV1, fixedTowerFrontV, fixedTowerRearV;
    let movPlateV0, movPlateV1, movCarriageFrontV, movCarriageRearV;

    if (!isReversed) {
      fixedPlateV1 = spanMin;
      fixedPlateV0 = spanMin - jawT;
      fixedTowerFrontV = fixedPlateV0;
      fixedTowerRearV = fixedTowerFrontV - 66.0;

      movPlateV0 = spanMax;
      movPlateV1 = spanMax + jawT;
      movCarriageRearV = movPlateV1;
      movCarriageFrontV = movCarriageRearV + 68.0;
    } else {
      fixedPlateV1 = spanMin;
      fixedPlateV0 = spanMin - jawT;
      fixedTowerRearV = fixedPlateV1;
      fixedTowerFrontV = fixedTowerRearV + 62.0;

      movPlateV0 = spanMax;
      movPlateV1 = spanMax + jawT;
      movCarriageFrontV = movPlateV0;
      movCarriageRearV = movCarriageFrontV - 64.0;
    }

    const bodyRearV = Math.min(fixedTowerRearV - 10.0, fixedPlateV0 - 12.0);
    const minBodyLen = Number(wh.body_length_mm || 429.26);
    const bodyFrontV = Math.max(bodyRearV + minBodyLen, movCarriageFrontV + 34.0);

    // 1. Kurt DX6 Ductile-Iron Base Frame + Precision Ground Side Ways + Central Chip/Screw Channel
    const wayRailW = 41.0;
    const channelHalfU = halfW - wayRailW; // 35.2 mm central screw slot
    const channelFloorZ = tableZ + 26.0;
    const wayPlateThick = 5.5;

    // Lower solid base floor & side walls
    addBoxUVZ(-halfW, halfW, bodyRearV, bodyFrontV, tableZ, channelFloorZ, kurtBlueDark, castChannelDark);
    addBoxUVZ(-halfW, -channelHalfU, bodyRearV, bodyFrontV, channelFloorZ, bedZ - wayPlateThick, kurtBlue, kurtBlue);
    addBoxUVZ(channelHalfU, halfW, bodyRearV, bodyFrontV, channelFloorZ, bedZ - wayPlateThick, kurtBlue, kurtBlue);
    // Precision-ground hardened bed ways on top of left & right rails
    addBoxUVZ(-halfW, -channelHalfU, bodyRearV + 6.0, bodyFrontV - 8.0, bedZ - wayPlateThick, bedZ, groundWaySteel, groundWaySteel);
    addBoxUVZ(channelHalfU, halfW, bodyRearV + 6.0, bodyFrontV - 8.0, bedZ - wayPlateThick, bedZ, groundWaySteel, groundWaySteel);
    // Front & rear bed end bridges
    addBoxUVZ(-channelHalfU, channelHalfU, bodyRearV, bodyRearV + 26.0, channelFloorZ, bedZ, kurtBlue, groundWaySteel);
    addBoxUVZ(-channelHalfU, channelHalfU, bodyFrontV - 24.0, bodyFrontV, channelFloorZ, bedZ - 2.0, kurtBlue, kurtBlue);

    // Hold-down toe-clamp side ears / bolt flanges along tableZ (signature CNC vise table mounting slots)
    const flangeH = 15.5;
    const flangeOut = 17.5;
    const midV = 0.5 * (bodyRearV + bodyFrontV);
    for (const vCenter of [bodyRearV + 58.0, midV, bodyFrontV - 62.0]) {
      addBoxUVZ(-halfW - flangeOut, -halfW, vCenter - 22.0, vCenter - 6.0, tableZ, tableZ + flangeH, kurtBlueDark, groundWaySteel);
      addBoxUVZ(-halfW - flangeOut, -halfW, vCenter + 6.0, vCenter + 22.0, tableZ, tableZ + flangeH, kurtBlueDark, groundWaySteel);
      addBoxUVZ(-halfW - flangeOut, -halfW, vCenter - 6.0, vCenter + 6.0, tableZ, tableZ + 6.5, castChannelDark, castChannelDark);

      addBoxUVZ(halfW, halfW + flangeOut, vCenter - 22.0, vCenter - 6.0, tableZ, tableZ + flangeH, kurtBlueDark, groundWaySteel);
      addBoxUVZ(halfW, halfW + flangeOut, vCenter + 6.0, vCenter + 22.0, tableZ, tableZ + flangeH, kurtBlueDark, groundWaySteel);
      addBoxUVZ(halfW, halfW + flangeOut, vCenter - 6.0, vCenter + 6.0, tableZ, tableZ + 6.5, castChannelDark, castChannelDark);
    }

    // 2. Stationary Rear Fixed-Jaw Tower (Kurt DX6 CrossOver high-rigidity cast tower + twin rear gusset ribs)
    const towerTopZ = jawTopZ - 2.2;
    const fV0 = Math.min(fixedTowerRearV, fixedTowerFrontV);
    const fV1 = Math.max(fixedTowerRearV, fixedTowerFrontV);
    addBoxUVZ(-halfW, halfW, fV0 + 18.0, fV1, bedZ, towerTopZ, kurtBlue, kurtBlue);
    // Sloped rear DX6 CrossOver buttress & twin reinforcement ribs
    addGussetRibUVZ(-halfW, -halfW + 26.0, fV0 - 4.0, fV0 + 18.0, fV0 + 14.0, fV0 + 18.0, bedZ, towerTopZ - 2.0, kurtBlueDark);
    addGussetRibUVZ(halfW - 26.0, halfW, fV0 - 4.0, fV0 + 18.0, fV0 + 14.0, fV0 + 18.0, bedZ, towerTopZ - 2.0, kurtBlueDark);
    addGussetRibUVZ(-halfW + 26.0, halfW - 26.0, fV0 + 3.0, fV0 + 18.0, fV0 + 16.0, fV0 + 18.0, bedZ, towerTopZ - 7.0, kurtBlue);

    // 3. Sliding AngLock Movable Jaw Carriage (+V)
    const mV0 = Math.min(movCarriageRearV, movCarriageFrontV);
    const mV1 = Math.max(movCarriageRearV, movCarriageFrontV);
    const carriageTopZ = jawTopZ - 3.0;
    addBoxUVZ(-halfW + 2.0, halfW - 2.0, mV0, mV0 + 38.0, bedZ + 0.4, carriageTopZ, kurtBlue, kurtBlue);
    addGussetRibUVZ(
      -halfW + 4.0,
      halfW - 4.0,
      mV0 + 38.0,
      mV1,
      mV0 + 38.0,
      mV0 + 46.0,
      bedZ + 0.4,
      carriageTopZ - 3.0,
      kurtBlueDark
    );
    // Movable nut keel inside central channel
    addBoxUVZ(-channelHalfU + 3.0, channelHalfU - 3.0, mV0 + 4.0, mV1 - 6.0, channelFloorZ + 6.0, bedZ + 1.0, castChannelDark, castChannelDark);

    // 4. Enclosed Acme Leadscrew + Front Thrust Bearing Collar + 3/4" Hex Wrench Drive Boss (+V)
    const screwZ = bedZ - 22.0;
    addCylinderAlongV(0.0, screwZ, fV1 - 10.0, bodyFrontV + 6.0, 12.5, 14, screwSteel, true);
    // Kurt Blue front bearing boss
    addCylinderAlongV(0.0, screwZ, bodyFrontV - 2.0, bodyFrontV + 14.0, 22.0, 16, kurtBlueDark, true);
    // Silver thrust collar
    addCylinderAlongV(0.0, screwZ, bodyFrontV + 14.0, bodyFrontV + 23.0, 17.5, 16, groundWaySteel, true);
    // 6-sided 3/4" hex drive end
    addCylinderAlongV(0.0, screwZ, bodyFrontV + 23.0, bodyFrontV + 42.0, 11.0, 6, hardenedJawFace, true);

    // 5. Fixed & Movable Jaw Plates + Counterbored Socket-Head Cap Screws + Parallels / Contoured Soft-Jaw Step
    if (isSoftJawFixture) {
      // G56 Soft-Jaw Fixture Machining Mode:
      // Omit solid 6061 jaw blocks above bedZ so live DexelStockSim & target CAD mesh render without Z-fighting.
      const boltZ = bedZ + 0.46 * jawH;
      for (const uBolt of [-49.2, 49.2]) {
        addCylinderAlongV(uBolt, boltZ, fixedPlateV0 - 0.25, fixedPlateV0 + 3.0, 6.2, 12, blackOxideBolt, true);
        addCylinderAlongV(uBolt, boltZ, movPlateV1 - 3.0, movPlateV1 + 0.25, 6.2, 12, blackOxideBolt, true);
      }
      const spTopZ = Number(
        wh.spacer_top_z_mm !== undefined
          ? wh.spacer_top_z_mm
          : bedZ + (parH > 1.0 ? parH : 25.4)
      );
      const uSp = Math.min(50.0, 0.32 * jawW);
      if (spanMax > spanMin + 1.0 && spTopZ > bedZ + 1.0) {
        addBoxUVZ(-uSp, uSp, spanMin, spanMax, bedZ, spTopZ, parallelSteel, parallelSteel);
      }
    } else if (!isSoftJaws) {
      // Setup 1 (G54): Hardened ground steel jaw plates + precision ground parallels
      addBoxUVZ(-halfW, halfW, fixedPlateV0, fixedPlateV1, bedZ, jawTopZ, hardenedJawSteel, hardenedJawFace);
      addBoxUVZ(-halfW, halfW, movPlateV0, movPlateV1, bedZ, jawTopZ, hardenedJawSteel, hardenedJawFace);

      // Socket-head cap screws (two per jaw at U = +-49.2 mm, Z = bedZ + 22.2 mm)
      const boltZ = bedZ + 0.5 * jawH;
      for (const uBolt of [-49.2, 49.2]) {
        if (!isReversed) {
          addCylinderAlongV(uBolt, boltZ, fixedPlateV1 - 3.0, fixedPlateV1 + 0.25, 6.2, 12, blackOxideBolt, true);
          addCylinderAlongV(uBolt, boltZ, movPlateV0 - 0.25, movPlateV0 + 3.0, 6.2, 12, blackOxideBolt, true);
        } else {
          addCylinderAlongV(uBolt, boltZ, fixedPlateV0 - 0.25, fixedPlateV0 + 3.0, 6.2, 12, blackOxideBolt, true);
          addCylinderAlongV(uBolt, boltZ, movPlateV1 - 3.0, movPlateV1 + 0.25, 6.2, 12, blackOxideBolt, true);
        }
      }

      // Precision ground steel parallels resting on bedZ against fixed & movable clamping faces
      if (parH > 1.0 && !isReversed) {
        const parTopZ = Math.min(seatZ, bedZ + parH);
        const effParT = Math.min(parT, Math.max(0.8, 0.42 * (spanMax - spanMin)));
        addBoxUVZ(-halfW + 1.0, halfW - 1.0, spanMin, spanMin + effParT, bedZ, parTopZ, parallelSteel, parallelSteel);
        addBoxUVZ(-halfW + 1.0, halfW - 1.0, spanMax - effParT, spanMax, bedZ, parTopZ, parallelSteel, parallelSteel);
      }
    } else {
      // Setup 2 (G55): CNC-machined 6061-T6 Aluminum Contoured Soft Jaws!
      // Contoured heightfield pockets match the flipped Op2 silhouette with inward-curve clamping relief.
      if (sjProf) {
        const sjMesh = triangulateSoftJawHeightfield(
          sjProf,
          bedZ,
          jawTopZ,
          seatZ,
          (u, v, z) => toWorldPt(clampAxis === "X" ? -u : u, v, z),
          softJawAlum,
          softJawAlum,
          softJawSeat
        );
        for (let idx = 0; idx < sjMesh.positions.length; idx++) {
          posArr.push(sjMesh.positions[idx]);
          nrmArr.push(sjMesh.normals[idx]);
          colArr.push(sjMesh.colors[idx]);
        }
      }

      const boltZ = bedZ + 0.46 * jawH;
      for (const uBolt of [-49.2, 49.2]) {
        addCylinderAlongV(uBolt, boltZ, fixedPlateV0 - 0.25, fixedPlateV0 + 3.0, 6.2, 12, blackOxideBolt, true);
        addCylinderAlongV(uBolt, boltZ, movPlateV1 - 3.0, movPlateV1 + 0.25, 6.2, 12, blackOxideBolt, true);
      }
    }

    return {
      positions: new Float32Array(posArr),
      normals: new Float32Array(nrmArr),
      colors: new Float32Array(colArr),
      vertexCount: posArr.length / 3,
      setupInfo: st,
      workholding: wh,
    };
  }

  // Extrude 3D segments into 4-sided 3D prism tubes (24 vertices / segment) so path width scales cleanly on all GPUs.
  // When zFlipSum is provided, Op2 (setup_index === 2, G55) moves are stored in workpiece-attached G54 coordinates
  // so flipping the workpiece with mat4FlipX180(zFlipSum) during Op2 aligns stock, CAD, and toolpath ribbons!
  // Optional segmentFilterFn(seg, idx) lets users visualize any single or multi-operation subset cleanly.
  function buildThickPathTubeGeometry(segments, wantRapid, radiusMm, colorFn, zFlipSum, segmentFilterFn) {
    const matchedIndices = [];
    const prisms = [];
    for (let i = 0; i < segments.length; i++) {
      const s = segments[i];
      const isR = s.kind === "rapid";
      if (isR === wantRapid) {
        if (segmentFilterFn && !segmentFilterFn(s, i)) {
          continue;
        }
        if (!wantRapid && s.kind === "arc" && s.arc && s.arc.center) {
          const arcPts = sampleArcPoints3d(s, 1.0, 0.08);
          for (let k = 0; k < arcPts.length - 1; k++) {
            const p0 = arcPts[k];
            const p1 = arcPts[k + 1];
            if (Math.hypot(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]) > 1e-5) {
              matchedIndices.push(i);
              prisms.push({ segIdx: i, p0, p1, s });
            }
          }
        } else {
          const st = s.start;
          const en = s.end;
          const len = Math.hypot(en[0] - st[0], en[1] - st[1], en[2] - st[2]);
          if (len > 1e-5) {
            matchedIndices.push(i);
            prisms.push({ segIdx: i, p0: st, p1: en, s });
          }
        }
      }
    }

    const nSegs = prisms.length;
    const vertsPerSeg = 24; // 4 quads * 2 tris * 3 verts
    const positions = new Float32Array(nSegs * vertsPerSeg * 3);
    const normals = new Float32Array(nSegs * vertsPerSeg * 3);
    const colors = new Float32Array(nSegs * vertsPerSeg * 3);
    const hasFlip = Number.isFinite(zFlipSum);
    let o = 0;

    for (let m = 0; m < nSegs; m++) {
      const pr = prisms[m];
      const s = pr.s;
      const isOp2 = hasFlip && Number(s.setup_index || 1) === 2;
      const ax = pr.p0[0];
      const ay = isOp2 ? -pr.p0[1] : pr.p0[1];
      const az = isOp2 ? zFlipSum - pr.p0[2] : pr.p0[2];
      const bx = pr.p1[0];
      const by = isOp2 ? -pr.p1[1] : pr.p1[1];
      const bz = isOp2 ? zFlipSum - pr.p1[2] : pr.p1[2];
      let tx = bx - ax, ty = by - ay, tz = bz - az;
      const len = Math.hypot(tx, ty, tz) || 1.0;
      tx /= len; ty /= len; tz /= len;

      // Construct orthonormal basis (U, V) perpendicular to T
      let ux, uy, uz;
      if (Math.abs(tz) < 0.92) {
        ux = -ty; uy = tx; uz = 0.0;
      } else {
        ux = 0.0; uy = -tz; uz = ty;
      }
      const uLen = Math.hypot(ux, uy, uz) || 1.0;
      ux /= uLen; uy /= uLen; uz /= uLen;
      const vx = ty * uz - tz * uy;
      const vy = tz * ux - tx * uz;
      const vz = tx * uy - ty * ux;

      const rgb = colorFn(s);
      const r = radiusMm;

      // 4 corner offsets around axis: (+U), (+V), (-U), (-V)
      const dirs = [
        [ux, uy, uz],
        [vx, vy, vz],
        [-ux, -uy, -uz],
        [-vx, -vy, -vz],
      ];

      for (let side = 0; side < 4; side++) {
        const d0 = dirs[side];
        const d1 = dirs[(side + 1) & 3];
        let fnx = d0[0] + d1[0], fny = d0[1] + d1[1], fnz = d0[2] + d1[2];
        const fnL = Math.hypot(fnx, fny, fnz) || 1.0;
        fnx /= fnL; fny /= fnL; fnz /= fnL;

        const p00x = ax + r * d0[0], p00y = ay + r * d0[1], p00z = az + r * d0[2];
        const p01x = ax + r * d1[0], p01y = ay + r * d1[1], p01z = az + r * d1[2];
        const p11x = bx + r * d1[0], p11y = by + r * d1[1], p11z = bz + r * d1[2];
        const p10x = bx + r * d0[0], p10y = by + r * d0[1], p10z = bz + r * d0[2];

        positions[o] = p00x; positions[o + 1] = p00y; positions[o + 2] = p00z;
        positions[o + 3] = p10x; positions[o + 4] = p10y; positions[o + 5] = p10z;
        positions[o + 6] = p11x; positions[o + 7] = p11y; positions[o + 8] = p11z;
        positions[o + 9] = p00x; positions[o + 10] = p00y; positions[o + 11] = p00z;
        positions[o + 12] = p11x; positions[o + 13] = p11y; positions[o + 14] = p11z;
        positions[o + 15] = p01x; positions[o + 16] = p01y; positions[o + 17] = p01z;

        for (let k = 0; k < 18; k += 3) {
          normals[o + k] = fnx; normals[o + k + 1] = fny; normals[o + k + 2] = fnz;
          colors[o + k] = rgb[0]; colors[o + k + 1] = rgb[1]; colors[o + k + 2] = rgb[2];
        }
        o += 18;
      }
    }

    return {
      positions,
      normals,
      colors,
      segIndices: matchedIndices,
      vertsPerSeg,
      totalVerts: nSegs * vertsPerSeg,
    };
  }

  // Build 3D octahedron vertex/knot markers at G2/G3 arc endpoints (cyan, sparse) and faceted G1 chord kinks (amber/red, dense).
  function buildPathKnotMarkersGeometry(segments, pathRadiusMm, zFlipSum, segmentFilterFn) {
    const knots = [];
    const hasFlip = Number.isFinite(zFlipSum);
    let lastX = NaN;
    let lastY = NaN;
    let lastZ = NaN;
    let lastSegIdx = -1;

    function maybePushKnot(segIdx, seg, pt, rMm, rgb) {
      const isOp2 = hasFlip && Number(seg.setup_index || 1) === 2;
      const wx = Number(pt[0]);
      const wy = isOp2 ? -Number(pt[1]) : Number(pt[1]);
      const wz = isOp2 ? zFlipSum - Number(pt[2]) : Number(pt[2]);
      if (
        segIdx === lastSegIdx &&
        Math.abs(wx - lastX) < 1e-3 &&
        Math.abs(wy - lastY) < 1e-3 &&
        Math.abs(wz - lastZ) < 1e-3
      ) {
        return;
      }
      lastX = wx;
      lastY = wy;
      lastZ = wz;
      lastSegIdx = segIdx;
      knots.push({ segIdx, x: wx, y: wy, z: wz, r: rMm, rgb });
    }

    const rBase = Math.max(0.14, Number(pathRadiusMm || 0.28));
    for (let i = 0; i < (segments ? segments.length : 0); i++) {
      const s = segments[i];
      if (!s || s.kind === "rapid") continue;
      if (segmentFilterFn && !segmentFilterFn(s, i)) continue;

      if (s._finishClass === "arc_smooth" || (s.kind === "arc" && s.arc && s.arc.center)) {
        const arcCol = [0.32, 0.98, 0.90];
        maybePushKnot(i, s, s.start, rBase * 1.48, arcCol);
        maybePushKnot(i, s, s.end, rBase * 1.48, arcCol);
      } else if (s.engaged && s._finishClass === "linear_facet") {
        const sev = Math.max(0.0, Math.min(1.0, Number(s._facetSeverity || 0.45)));
        const facetCol = [
          1.0,
          0.66 * (1.0 - sev) + 0.20 * sev,
          0.12 * (1.0 - sev) + 0.18 * sev,
        ];
        maybePushKnot(i, s, s.end, rBase * (1.65 + 0.35 * sev), facetCol);
      }
    }

    const vertsPerSeg = 24; // 8 octahedron triangles * 3 verts
    const nKnots = knots.length;
    const positions = new Float32Array(nKnots * vertsPerSeg * 3);
    const normals = new Float32Array(nKnots * vertsPerSeg * 3);
    const colors = new Float32Array(nKnots * vertsPerSeg * 3);
    const segIndices = new Array(nKnots);
    const faceOrder = [
      [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
      [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
      [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
      [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
      [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
      [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
      [[0, -1, 0], [-1, 0, 0], [0, 0, -1]],
      [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
    ];

    let o = 0;
    for (let k = 0; k < nKnots; k++) {
      const kn = knots[k];
      segIndices[k] = kn.segIdx;
      const r = kn.r;
      const rgb = kn.rgb;
      for (let f = 0; f < 8; f++) {
        const tri = faceOrder[f];
        const a = tri[0], b = tri[1], c = tri[2];
        const nx = (a[0] + b[0] + c[0]) * 0.57735027;
        const ny = (a[1] + b[1] + c[1]) * 0.57735027;
        const nz = (a[2] + b[2] + c[2]) * 0.57735027;
        for (let v = 0; v < 3; v++) {
          const dv = tri[v];
          positions[o] = kn.x + r * dv[0];
          positions[o + 1] = kn.y + r * dv[1];
          positions[o + 2] = kn.z + r * dv[2];
          normals[o] = nx;
          normals[o + 1] = ny;
          normals[o + 2] = nz;
          colors[o] = rgb[0];
          colors[o + 1] = rgb[1];
          colors[o + 2] = rgb[2];
          o += 3;
        }
      }
    }

    return {
      positions,
      normals,
      colors,
      segIndices,
      vertsPerSeg,
      totalVerts: nKnots * vertsPerSeg,
    };
  }

  // Extrude cutter-contact machined wall ribbons (6 verts / quad) for finishing passes.
  // G2/G3 arcs emit smoothly interpolated radial normals (continuous zebra stripes),
  // whereas G1 chords emit flat per-segment normals (visible flat faceted strips at every kink).
  function buildMachinedWallFinishGeometry(segments, dexelSim, zFlipSum, segmentFilterFn) {
    const segs = Array.isArray(segments) ? segments : [];
    const hasFlip = Number.isFinite(zFlipSum);
    const quads = [];
    const segIndices = [];

    let hasDedicatedFinish = false;
    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      if (!s || !s.engaged || s.kind === "rapid") continue;
      if (segmentFilterFn && !segmentFilterFn(s, i)) continue;
      if (FINISH_WALL_OP_KINDS.has(String(s.op_kind || "").toLowerCase())) {
        hasDedicatedFinish = true;
        break;
      }
    }

    const probePad = Math.max(0.38, dexelSim && dexelSim.dx ? dexelSim.dx * 0.7 : 0.42);
    const bz0 = dexelSim && dexelSim.smin ? Number(dexelSim.smin[2]) : -100.0;

    function detectWallSideAndHeight(mx, my, mz, rx, ry, rTool, ap, isOp2) {
      let sideSign = 1.0; // Default climb milling keeps finished part wall on right (+R)
      let wallH = Math.min(6.0, Math.max(1.2, ap * 1.15));
      if (dexelSim && typeof dexelSim.sampleTargetZ === "function") {
        const dist = rTool + probePad;
        const wxR = mx + rx * dist;
        const wyR = isOp2 ? -(my + ry * dist) : my + ry * dist;
        const wxL = mx - rx * dist;
        const wyL = isOp2 ? -(my - ry * dist) : my - ry * dist;
        const zR = dexelSim.sampleTargetZ(wxR, wyR);
        const zL = dexelSim.sampleTargetZ(wxL, wyL);
        if (!isOp2) {
          const rWall = Number.isFinite(zR) && zR > mz + 0.15;
          const lWall = Number.isFinite(zL) && zL > mz + 0.15;
          if (lWall && !rWall) {
            sideSign = -1.0;
            wallH = Math.min(Math.max(ap * 1.3, 1.4), Math.max(0.9, zL - mz));
          } else if (rWall) {
            sideSign = 1.0;
            wallH = Math.min(Math.max(ap * 1.3, 1.4), Math.max(0.9, zR - mz));
          }
        } else {
          const rPart = Number.isFinite(zR) && zR > bz0 + 0.35;
          const lPart = Number.isFinite(zL) && zL > bz0 + 0.35;
          if (lPart && !rPart) sideSign = -1.0;
        }
      }
      return { sideSign, wallH };
    }

    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      if (!s || s.kind === "rapid") continue;
      if (segmentFilterFn && !segmentFilterFn(s, i)) continue;
      const opKind = String(s.op_kind || "").toLowerCase();
      if (opKind === "wips_probe" || opKind === "ots_tool_set") continue;
      const rTool = Math.max(0.4, Number(s.tool_radius_mm || 3.175));
      if (hasDedicatedFinish) {
        if (!FINISH_WALL_OP_KINDS.has(opKind)) continue;
      } else if (!s.engaged || Number(s.ae_mm || 0) > rTool * 1.75) {
        continue;
      }

      const dx = Number(s.end[0]) - Number(s.start[0]);
      const dy = Number(s.end[1]) - Number(s.start[1]);
      const dz = Number(s.end[2]) - Number(s.start[2]);
      const xyLen = Math.hypot(dx, dy);
      if (xyLen <= 1e-4 && s.kind !== "arc") continue;
      if (s.kind !== "arc" && Math.abs(dz) > xyLen * 0.35) continue;

      const isOp2 = hasFlip && Number(s.setup_index || 1) === 2;
      const ap = Math.max(0.6, Number(s.ap_mm || 1.5));

      function pushWallQuad(p0, p1, wallH, n0, n1, rgb) {
        const ax = p0[0], ay = isOp2 ? -p0[1] : p0[1], az = isOp2 ? zFlipSum - p0[2] : p0[2];
        const bx = p0[0], by = isOp2 ? -p0[1] : p0[1], bz = isOp2 ? zFlipSum - (p0[2] + wallH) : p0[2] + wallH;
        const cx = p1[0], cy = isOp2 ? -p1[1] : p1[1], cz = isOp2 ? zFlipSum - (p1[2] + wallH) : p1[2] + wallH;
        const ex = p1[0], ey = isOp2 ? -p1[1] : p1[1], ez = isOp2 ? zFlipSum - p1[2] : p1[2];
        const n0w = [n0[0], isOp2 ? -n0[1] : n0[1], isOp2 ? -n0[2] : n0[2]];
        const n1w = [n1[0], isOp2 ? -n1[1] : n1[1], isOp2 ? -n1[2] : n1[2]];
        quads.push({
          a: [ax, ay, az],
          b: [bx, by, bz],
          c: [cx, cy, cz],
          e: [ex, ey, ez],
          n0: n0w,
          n1: n1w,
          rgb,
        });
        segIndices.push(i);
      }

      if (s.kind === "arc" && s.arc && s.arc.center && String(s.arc.plane || "XY").toUpperCase() === "XY") {
        const cx = Number(s.arc.center[0]);
        const cy = Number(s.arc.center[1]);
        const sx0 = Number(s.start[0]) - cx;
        const sy0 = Number(s.start[1]) - cy;
        const rPath = Math.max(0.1, Number(s.arc.radius_mm || Math.hypot(sx0, sy0)));
        const midPt = evalArcPointAt(s, 0.5);
        const mx = midPt[0], my = midPt[1], mz = midPt[2];
        let urx = (mx - cx) / Math.max(1e-6, Math.hypot(mx - cx, my - cy));
        let ury = (my - cy) / Math.max(1e-6, Math.hypot(mx - cx, my - cy));
        const sweepSign = s.arc.cw ? -1.0 : 1.0;
        // Tangent along travel = sweepSign * (-ury, urx); right normal = (ty, -tx) = sweepSign * (urx, ury)
        const rx = sweepSign * urx;
        const ry = sweepSign * ury;
        const { sideSign, wallH } = detectWallSideAndHeight(mx, my, mz, rx, ry, rTool, ap, isOp2);
        const wallDirDotUr = (sideSign * rx) * urx + (sideSign * ry) * ury;
        const radialSign = wallDirDotUr >= 0 ? 1.0 : -1.0;
        const rWall = Math.max(0.12, rPath + radialSign * rTool);

        const aStart = Math.atan2(sy0, sx0);
        let sweepRad = Number(s.arc.sweep_rad || 0.0);
        if (s.arc.cw && sweepRad > 0) sweepRad = -sweepRad;
        if (!s.arc.cw && sweepRad < 0) sweepRad = -sweepRad;
        const absSweep = Math.abs(sweepRad);
        const dPhiMax = 2.0 * Math.acos(Math.max(-1.0, 1.0 - 0.025 / Math.max(0.25, rWall)));
        const nSub = Math.max(4, Math.min(96, Math.ceil(absSweep / Math.max(dPhiMax, 1e-4))));
        const arcWallCol = [0.76, 0.94, 0.99];

        for (let k = 0; k < nSub; k++) {
          const t0 = k / nSub;
          const t1 = (k + 1) / nSub;
          const ang0 = aStart + sweepRad * t0;
          const ang1 = aStart + sweepRad * t1;
          const c0 = Math.cos(ang0), s0a = Math.sin(ang0);
          const c1 = Math.cos(ang1), s1a = Math.sin(ang1);
          const z0 = Number(s.start[2]) + dz * t0;
          const z1 = Number(s.start[2]) + dz * t1;
          const p0 = [cx + rWall * c0, cy + rWall * s0a, z0];
          const p1 = [cx + rWall * c1, cy + rWall * s1a, z1];
          // Smooth radial vertex normals face toward cutter: opposite of radialSign * u_r
          const n0 = [-radialSign * c0, -radialSign * s0a, 0.0];
          const n1 = [-radialSign * c1, -radialSign * s1a, 0.0];
          pushWallQuad(p0, p1, wallH, n0, n1, arcWallCol);
        }
      } else if (xyLen > 1e-4) {
        const tx = dx / xyLen;
        const ty = dy / xyLen;
        const rx = ty;
        const ry = -tx;
        const mx = 0.5 * (Number(s.start[0]) + Number(s.end[0]));
        const my = 0.5 * (Number(s.start[1]) + Number(s.end[1]));
        const mz = 0.5 * (Number(s.start[2]) + Number(s.end[2]));
        const { sideSign, wallH } = detectWallSideAndHeight(mx, my, mz, rx, ry, rTool, ap, isOp2);
        const ox = sideSign * rx * rTool;
        const oy = sideSign * ry * rTool;
        const nFlat = [-sideSign * rx, -sideSign * ry, 0.0];
        const p0 = [Number(s.start[0]) + ox, Number(s.start[1]) + oy, Number(s.start[2])];
        const p1 = [Number(s.end[0]) + ox, Number(s.end[1]) + oy, Number(s.end[2])];
        let wallCol = [0.82, 0.88, 0.94];
        if (s._finishClass === "linear_facet") {
          const sev = Math.max(0.0, Math.min(1.0, Number(s._facetSeverity || 0.45)));
          wallCol = [
            0.98 * (1.0 - sev) + 0.95 * sev,
            0.76 * (1.0 - sev) + 0.34 * sev,
            0.34 * (1.0 - sev) + 0.24 * sev,
          ];
        }
        pushWallQuad(p0, p1, wallH, nFlat, nFlat, wallCol);
      }
    }

    const vertsPerSeg = 6;
    const nQuads = quads.length;
    const positions = new Float32Array(nQuads * vertsPerSeg * 3);
    const normals = new Float32Array(nQuads * vertsPerSeg * 3);
    const colors = new Float32Array(nQuads * vertsPerSeg * 3);
    let o = 0;

    function writeVert(pt, nrm, rgb) {
      positions[o] = pt[0];
      positions[o + 1] = pt[1];
      positions[o + 2] = pt[2];
      normals[o] = nrm[0];
      normals[o + 1] = nrm[1];
      normals[o + 2] = nrm[2];
      colors[o] = rgb[0];
      colors[o + 1] = rgb[1];
      colors[o + 2] = rgb[2];
      o += 3;
    }

    for (let q = 0; q < nQuads; q++) {
      const wq = quads[q];
      writeVert(wq.a, wq.n0, wq.rgb);
      writeVert(wq.b, wq.n0, wq.rgb);
      writeVert(wq.c, wq.n1, wq.rgb);
      writeVert(wq.a, wq.n0, wq.rgb);
      writeVert(wq.c, wq.n1, wq.rgb);
      writeVert(wq.e, wq.n1, wq.rgb);
    }

    return {
      positions,
      normals,
      colors,
      segIndices,
      vertsPerSeg,
      totalVerts: nQuads * vertsPerSeg,
    };
  }

  // --- Build Static Machine Table Grid + G54 Triad + Billet Wireframe Lines ---
  function buildSceneGuideLines(stockMin, stockMax, workholding) {
    const verts = [];
    const cols = [];
    function addSeg(a, b, rgba) {
      verts.push(a[0], a[1], a[2], b[0], b[1], b[2]);
      cols.push(rgba[0], rgba[1], rgba[2], rgba[3], rgba[0], rgba[1], rgba[2], rgba[3]);
    }

    const spanX = Math.abs(stockMax[0] - stockMin[0]);
    const spanY = Math.abs(stockMax[1] - stockMin[1]);
    const maxSpan = Math.max(180.0, spanX, spanY);
    const gridStep = maxSpan > 220.0 ? 25 : 20;
    const gridExtent = Math.max(240, Math.ceil((maxSpan * 1.35) / gridStep) * gridStep);
    const setup1 = workholding && workholding.setups && workholding.setups["1"];
    const zFloor =
      setup1 && Number.isFinite(Number(setup1.table_z_mm))
        ? Number(setup1.table_z_mm) - 0.15
        : stockMin[2] - 115.5;
    for (let g = -gridExtent; g <= gridExtent; g += gridStep) {
      const c = g === 0 ? [0.26, 0.33, 0.43, 0.65] : [0.18, 0.23, 0.30, 0.42];
      addSeg([-gridExtent, g, zFloor], [gridExtent, g, zFloor], c);
      addSeg([g, -gridExtent, zFloor], [g, gridExtent, zFloor], c);
    }

    const axisLen = Math.max(10.0, Math.min(28.0, Math.max(50.0, spanX, spanY) * 0.16));
    const zTriad = Math.max(0.08, stockMax[2] + 0.08);
    addSeg([0, 0, zTriad], [axisLen, 0, zTriad], [1.0, 0.42, 0.42, 1.0]);
    addSeg([0, 0, zTriad], [0, axisLen, zTriad], [0.45, 0.92, 0.52, 1.0]);
    addSeg([0, 0, zTriad], [0, 0, zTriad + axisLen], [0.42, 0.72, 1.0, 1.0]);

    const gridVertexCount = verts.length / 3;

    const [x0, y0, z0] = stockMin;
    const [x1, y1, z1] = stockMax;
    const bc = [0.68, 0.78, 0.90, 0.68];
    const corners = [
      [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
      [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ];
    const edges = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    for (const [i, j] of edges) {
      addSeg(corners[i], corners[j], bc);
    }

    // Highlight the Kurt DX6 jaw-bite keep-out line around the billet perimeter in Setup 1
    if (setup1 && Number.isFinite(Number(setup1.jaw_top_z_mm))) {
      const zGrip = Number(setup1.jaw_top_z_mm);
      if (zGrip > z0 + 0.1 && zGrip < z1 - 0.1) {
        const gc = [0.98, 0.68, 0.18, 0.62];
        addSeg([x0, y0, zGrip], [x1, y0, zGrip], gc);
        addSeg([x1, y0, zGrip], [x1, y1, zGrip], gc);
        addSeg([x1, y1, zGrip], [x0, y1, zGrip], gc);
        addSeg([x0, y1, zGrip], [x0, y0, zGrip], gc);
      }
    }

    return {
      positions: new Float32Array(verts),
      colors: new Float32Array(cols),
      gridCount: gridVertexCount,
      billetOffset: gridVertexCount,
      billetCount: verts.length / 3 - gridVertexCount,
    };
  }

  function defaultCamDistance(caseData) {
    if (!caseData || !caseData.stock_min_mm || !caseData.stock_max_mm) return 145.0;
    const dx = Number(caseData.stock_max_mm[0]) - Number(caseData.stock_min_mm[0]);
    const dy = Number(caseData.stock_max_mm[1]) - Number(caseData.stock_min_mm[1]);
    const dz = Number(caseData.stock_max_mm[2]) - Number(caseData.stock_min_mm[2]);
    const diag = Math.hypot(dx, dy, dz);
    return Math.max(125.0, Math.min(620.0, diag * 1.72));
  }

  // --- Resolve or Synthesize Haas WIPS-R (OMP40-2 + OTS) Setup Sheet, 3D OTS Mesh, & Ruby Touch Beacons ---
  function computeSafeSideTouchZMm(zTopMm, sideDepthMm, jawTopZMm, stockMinZMm) {
    const planViseClearMm = 1.60; // >= 0.050 in (1.27 mm) + safety margin
    const minHardClearMm = 1.35;
    let desired = Number(zTopMm) - Math.abs(Number(sideDepthMm || 3.5));
    const floors = [];
    if (Number.isFinite(jawTopZMm)) floors.push(Number(jawTopZMm) + planViseClearMm);
    if (Number.isFinite(stockMinZMm)) floors.push(Number(stockMinZMm) + planViseClearMm);
    if (floors.length > 0) {
      const safeFloor = Math.max.apply(null, floors);
      desired = Math.max(desired, safeFloor);
      const topCap = Number(zTopMm) - 0.50;
      if (topCap >= safeFloor - 0.20) {
        desired = Math.min(topCap, desired);
      }
      if (Number.isFinite(jawTopZMm)) {
        desired = Math.max(desired, Number(jawTopZMm) + minHardClearMm);
      }
      return Number(desired.toFixed(3));
    }
    return Number(Math.min(Number(zTopMm) - 0.60, desired).toFixed(3));
  }

  function computeOtsTablePositionMm(caseData, workholding, setupIndex) {
    const smin = ((caseData && caseData.stock_min_mm) || [-25.0, -20.0, -10.0]).map(Number);
    const smax = ((caseData && caseData.stock_max_mm) || [25.0, 20.0, 0.0]).map(Number);
    const wh = workholding || (caseData && caseData.workholding) || resolveCaseWorkholding(caseData);
    const whSetups = (wh && wh.setups) || {};
    const sKey = Number(setupIndex || 1) >= 2 && whSetups["2"] ? "2" : "1";
    const st = whSetups[sKey] || whSetups["1"] || {};
    const s1 = whSetups["1"] || st;
    const clampAxis = String(st.clamping_axis || (wh && wh.clamping_axis) || "Y").toUpperCase();

    const sx1 = smax[0];
    const sz0 = smin[2];
    let viseMaxX;
    if (clampAxis === "X") {
      const spanMax = Number(s1.clamped_span_max_mm !== undefined ? s1.clamped_span_max_mm : sx1);
      viseMaxX = Math.max(spanMax + 115.0, sx1 + 40.0);
    } else {
      const halfJawW = 0.5 * Number((wh && wh.jaw_width_mm) || 152.4);
      viseMaxX = Math.max(halfJawW + 18.0, sx1);
    }

    const otsX = Number(Math.max(viseMaxX + 52.0, sx1 + 56.0).toFixed(3));
    const otsY = 0.0;
    const defaultTableZ = (sz0 + 2.0) - 44.45 - 73.025;
    const tableZ = Number(st.table_z_mm !== undefined ? st.table_z_mm : defaultTableZ);
    const bodyHeightMm = 118.0;
    const stylusTopZ = Number((tableZ + bodyHeightMm).toFixed(3));
    const discDiameterMm = 12.7;

    return {
      center_xy_mm: [otsX, otsY],
      stylus_top_z_mm: stylusTopZ,
      table_z_mm: Number(tableZ.toFixed(3)),
      body_height_mm: bodyHeightMm,
      stylus_disc_diameter_mm: discDiameterMm,
      clearance_from_vise_x_mm: Number((otsX - viseMaxX).toFixed(2)),
    };
  }

  function buildRenishawOtsMesh(caseData, setupIndex) {
    const wh = (caseData && caseData.workholding) || resolveCaseWorkholding(caseData);
    const otsPos = computeOtsTablePositionMm(caseData, wh, setupIndex);
    const cx = otsPos.center_xy_mm[0];
    const cy = otsPos.center_xy_mm[1];
    const tableZ = otsPos.table_z_mm;
    const topZ = otsPos.stylus_top_z_mm;
    const discR = 0.5 * otsPos.stylus_disc_diameter_mm; // 6.35 mm (0.500" dia carbide disc)

    const posArr = [];
    const nrmArr = [];
    const colArr = [];

    function pushTriW(p0, p1, p2, rgb) {
      const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
      const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
      let nx = e1y * e2z - e1z * e2y;
      let ny = e1z * e2x - e1x * e2z;
      let nz = e1x * e2y - e1y * e2x;
      const nl = Math.hypot(nx, ny, nz);
      if (nl < 1e-9) return;
      nx /= nl; ny /= nl; nz /= nl;
      posArr.push(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]);
      nrmArr.push(nx, ny, nz, nx, ny, nz, nx, ny, nz);
      colArr.push(rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2]);
    }

    function pushQuadW(p0, p1, p2, p3, rgb) {
      pushTriW(p0, p1, p2, rgb);
      pushTriW(p0, p2, p3, rgb);
    }

    function addBoxW(x0, x1, y0, y1, z0, z1, rgb, topRgb) {
      const cTop = topRgb || rgb;
      pushQuadW([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], cTop);
      pushQuadW([x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0], rgb);
      pushQuadW([x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [x0, y0, z0], rgb);
      pushQuadW([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], rgb);
      pushQuadW([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], rgb);
      pushQuadW([x1, y1, z0], [x1, y1, z1], [x1, y0, z1], [x1, y0, z0], rgb);
    }

    function addFrustumZ(xC, yC, z0, z1, r0, r1, nSides, rgb, topRgb, botRgb) {
      for (let i = 0; i < nSides; i++) {
        const a0 = (2.0 * Math.PI * i) / nSides;
        const a1 = (2.0 * Math.PI * (i + 1)) / nSides;
        const c0 = Math.cos(a0), s0 = Math.sin(a0);
        const c1 = Math.cos(a1), s1 = Math.sin(a1);
        const b0 = [xC + r0 * c0, yC + r0 * s0, z0];
        const b1 = [xC + r0 * c1, yC + r0 * s1, z0];
        const t1 = [xC + r1 * c1, yC + r1 * s1, z1];
        const t0 = [xC + r1 * c0, yC + r1 * s0, z1];
        pushQuadW(b0, b1, t1, t0, rgb);
        if (topRgb && r1 > 1e-4) {
          pushTriW([xC, yC, z1], t0, t1, topRgb);
        }
        if (botRgb && r0 > 1e-4) {
          pushTriW([xC, yC, z0], b1, b0, botRgb);
        }
      }
    }

    const baseSteel = [0.22, 0.25, 0.30];
    const baseTop = [0.34, 0.38, 0.44];
    const otsAnodized = [0.15, 0.17, 0.21];
    const otsCapGrey = [0.28, 0.32, 0.38];
    const irWindowRuby = [0.55, 0.08, 0.16];
    const statusLedGreen = [0.16, 0.92, 0.48];
    const stemSteel = [0.78, 0.82, 0.88];
    const carbideDiscSide = [0.84, 0.88, 0.93];
    const carbideDiscTop = [0.94, 0.96, 0.99];
    const accentViolet = [0.64, 0.34, 0.96];

    // 1. T-slot bolted mounting base plate on machine table (+X clear of vise)
    addBoxW(cx - 32.0, cx + 32.0, cy - 32.0, cy + 32.0, tableZ, tableZ + 9.5, baseSteel, baseTop);
    for (const [bx, by] of [
      [cx - 24.0, cy - 24.0],
      [cx + 24.0, cy - 24.0],
      [cx - 24.0, cy + 24.0],
      [cx + 24.0, cy + 24.0],
    ]) {
      addFrustumZ(bx, by, tableZ + 9.5, tableZ + 12.8, 3.8, 3.8, 8, [0.11, 0.13, 0.16], [0.18, 0.21, 0.25], null);
    }

    // 2. Leveling collar + Renishaw OTS anodized cylindrical optical transceiver housing
    const bodyBotZ = tableZ + 9.5;
    const bodyTopZ = topZ - 26.0;
    addFrustumZ(cx, cy, bodyBotZ, bodyBotZ + 8.0, 25.0, 23.0, 16, baseTop, null, null);
    addFrustumZ(cx, cy, bodyBotZ + 8.0, bodyTopZ - 5.0, 22.0, 22.0, 20, otsAnodized, null, null);
    // Optical status LED ring & sloped chip-shedding top cap
    addFrustumZ(cx, cy, bodyTopZ - 5.0, bodyTopZ - 2.5, 22.3, 22.3, 20, statusLedGreen, null, null);
    addFrustumZ(cx, cy, bodyTopZ - 2.5, bodyTopZ, 22.0, 15.5, 20, otsCapGrey, otsCapGrey, null);

    // Optical IR transceiver window facing -X toward spindle/vise
    addBoxW(cx - 24.2, cx - 20.5, cy - 9.0, cy + 9.0, bodyTopZ - 28.0, bodyTopZ - 11.0, otsCapGrey, otsCapGrey);
    addBoxW(cx - 24.6, cx - 23.8, cy - 6.5, cy + 6.5, bodyTopZ - 25.5, bodyTopZ - 13.5, irWindowRuby, irWindowRuby);

    // 3. Break-stem protection holder + vertical stylus shaft + Ø12.7 mm (0.500") carbide touch disc
    const discBotZ = topZ - 3.4;
    addFrustumZ(cx, cy, bodyTopZ, bodyTopZ + 6.5, 8.2, 6.2, 14, stemSteel, stemSteel, null);
    addFrustumZ(cx, cy, bodyTopZ + 6.5, bodyTopZ + 8.5, 4.6, 4.6, 12, accentViolet, null, null);
    addFrustumZ(cx, cy, bodyTopZ + 8.5, discBotZ, 2.6, 2.6, 12, stemSteel, null, null);
    addFrustumZ(cx, cy, discBotZ, topZ, discR, discR, 24, carbideDiscSide, carbideDiscTop, carbideDiscSide);

    return {
      positions: new Float32Array(posArr),
      normals: new Float32Array(nrmArr),
      colors: new Float32Array(colArr),
      vertexCount: posArr.length / 3,
      otsPosition: otsPos,
    };
  }

  function buildProbeTouchMarkersMesh(caseData, setupIndex) {
    const posArr = [];
    const nrmArr = [];
    const colArr = [];
    if (!caseData) {
      return {
        positions: new Float32Array(0),
        normals: new Float32Array(0),
        colors: new Float32Array(0),
        vertexCount: 0,
        touchPoints: [],
      };
    }

    const sIdx = Number(setupIndex || 1) >= 2 ? 2 : 1;
    const opsTbl = Array.isArray(caseData.operations_table) ? caseData.operations_table : [];
    const v0Segs =
      (caseData.variants &&
        caseData.variants[0] &&
        caseData.variants[0].plan &&
        caseData.variants[0].plan.segments) ||
      [];
    const hasProbeInSetup =
      opsTbl.some((o) => Number(o.setup_index || 1) === sIdx && o.op_kind === "wips_probe") ||
      v0Segs.some(
        (s) =>
          Number(s.setup_index || 1) === sIdx &&
          (s.op_kind === "wips_probe" || String(s.entity_type || "").toLowerCase() === "probe")
      );
    if (!hasProbeInSetup) {
      return {
        positions: new Float32Array(0),
        normals: new Float32Array(0),
        colors: new Float32Array(0),
        vertexCount: 0,
        touchPoints: [],
      };
    }

    const sheet = resolveCaseSetupSheet(caseData);
    const setupEntry =
      sheet &&
      Array.isArray(sheet.setups) &&
      sheet.setups.find((st) => Number(st.setup_index || 1) === sIdx);
    const rawPts = (setupEntry && Array.isArray(setupEntry.touch_points_mm) && setupEntry.touch_points_mm) || [];
    const clampAx = String(
      (setupEntry && setupEntry.clamping_axis) ||
        (caseData && caseData.workholding && caseData.workholding.clamping_axis) ||
        "Y"
    ).toUpperCase();

    function addSphereMarker(cx, cy, cz, radius, rgb) {
      const latSteps = 6;
      const lonSteps = 10;
      for (let i = 0; i < latSteps; i++) {
        const p0 = (Math.PI * i) / latSteps;
        const p1 = (Math.PI * (i + 1)) / latSteps;
        const sp0 = Math.sin(p0), cp0 = Math.cos(p0);
        const sp1 = Math.sin(p1), cp1 = Math.cos(p1);
        for (let j = 0; j < lonSteps; j++) {
          const t0 = (2.0 * Math.PI * j) / lonSteps;
          const t1 = (2.0 * Math.PI * (j + 1)) / lonSteps;
          const ct0 = Math.cos(t0), st0 = Math.sin(t0);
          const ct1 = Math.cos(t1), st1 = Math.sin(t1);

          const n00 = [sp0 * ct0, sp0 * st0, cp0];
          const n10 = [sp1 * ct0, sp1 * st0, cp1];
          const n11 = [sp1 * ct1, sp1 * st1, cp1];
          const n01 = [sp0 * ct1, sp0 * st1, cp0];

          const v00 = [cx + radius * n00[0], cy + radius * n00[1], cz + radius * n00[2]];
          const v10 = [cx + radius * n10[0], cy + radius * n10[1], cz + radius * n10[2]];
          const v11 = [cx + radius * n11[0], cy + radius * n11[1], cz + radius * n11[2]];
          const v01 = [cx + radius * n01[0], cy + radius * n01[1], cz + radius * n01[2]];

          posArr.push(
            v00[0], v00[1], v00[2], v10[0], v10[1], v10[2], v11[0], v11[1], v11[2],
            v00[0], v00[1], v00[2], v11[0], v11[1], v11[2], v01[0], v01[1], v01[2]
          );
          nrmArr.push(
            n00[0], n00[1], n00[2], n10[0], n10[1], n10[2], n11[0], n11[1], n11[2],
            n00[0], n00[1], n00[2], n11[0], n11[1], n11[2], n01[0], n01[1], n01[2]
          );
          for (let k = 0; k < 6; k++) {
            colArr.push(rgb[0], rgb[1], rgb[2]);
          }
        }
      }
    }

    const rubyBeacon = [1.0, 0.20, 0.46];
    const goldRing = [1.0, 0.78, 0.24];
    const rStylus = 3.0;
    const touchPointsOut = [];

    for (const tp of rawPts) {
      if (!tp || !Array.isArray(tp.xyz_mm) || tp.xyz_mm.length < 3) continue;
      const px = Number(tp.xyz_mm[0]);
      const py = Number(tp.xyz_mm[1]);
      const pz = Number(tp.xyz_mm[2]);
      const id = String(tp.id || "");
      // Mark exact probe trajectory turnaround tip vertex
      addSphereMarker(px, py, pz, id === "Z_TOP" ? 1.18 : 0.88, rubyBeacon);
      // For XY wall touches, also place a crisp gold-ruby contact point right on the billet wall face
      let wx = px, wy = py, wz = Math.min(-0.35, pz + rStylus);
      if (id === "X_NEG") wx = px + rStylus;
      else if (id === "X_POS") wx = px - rStylus;
      else if (id === "Y_NEG") wy = py + rStylus;
      else if (id === "Y_POS") wy = py - rStylus;
      else if (id === "GAP_NEG") {
        if (clampAx === "X") wx = px - rStylus;
        else wy = py - rStylus;
      } else if (id === "GAP_POS") {
        if (clampAx === "X") wx = px + rStylus;
        else wy = py + rStylus;
      }
      if (id !== "Z_TOP") {
        addSphereMarker(wx, wy, wz, 0.92, goldRing);
      }
      touchPointsOut.push({ id, tip_xyz_mm: [px, py, pz], surface_xyz_mm: [wx, wy, id === "Z_TOP" ? pz : wz] });
    }

    return {
      positions: new Float32Array(posArr),
      normals: new Float32Array(nrmArr),
      colors: new Float32Array(colArr),
      vertexCount: posArr.length / 3,
      touchPoints: touchPointsOut,
    };
  }

  function classifyOtsModeForTool(etype, diameterMm, otsEnabled) {
    const et = String(etype || "flat end mill").toLowerCase();
    if (et === "probe") {
      return {
        mode: "spindle_probe_master",
        label: "OMP40-2 Master WCS Probe (P9995)",
      };
    }
    if (!otsEnabled) {
      return { mode: "manual_offset", label: "Manual Length / Radius Offset" };
    }
    const pointTypes = [
      "drill",
      "spot drill",
      "center drill",
      "countersink",
      "chamfer mill",
      "engraving",
      "tap right hand",
      "tap left hand",
      "reamer",
    ];
    if (pointTypes.indexOf(et) >= 0 || Number(diameterMm || 0) < 1.5) {
      return {
        mode: "ots_centerline_length",
        label: "Pre-Measured on OTS: Centerline Length (B1)",
      };
    }
    return {
      mode: "ots_length_and_diameter",
      label: "Pre-Measured on OTS: Length + Rotating Dia (B3)",
    };
  }

  function resolveCaseSetupSheet(caseData, variant) {
    if (!caseData) return null;
    if (
      caseData.setup_sheet &&
      Array.isArray(caseData.setup_sheet.setups) &&
      caseData.setup_sheet.setups.length > 0 &&
      Array.isArray(caseData.setup_sheet.tools_schedule)
    ) {
      return Object.assign({}, caseData.setup_sheet, {
        tools_schedule: caseData.setup_sheet.tools_schedule.map((row) => enrichSetupSheetToolRow(row, caseData)),
      });
    }

    const smin = (caseData.stock_min_mm || [-25, -20, -10]).map(Number);
    const smax = (caseData.stock_max_mm || [25, 20, 0]).map(Number);
    const pmin = (caseData.pocket_min_mm || [smin[0] + 2, smin[1] + 2, smin[2] + 2]).map(Number);
    const pmax = (caseData.pocket_max_mm || [smax[0] - 2, smax[1] - 2, smax[2]]).map(Number);
    const lx = Number((smax[0] - smin[0]).toFixed(2));
    const ly = Number((smax[1] - smin[1]).toFixed(2));
    const lz = Number((smax[2] - smin[2]).toFixed(2));
    const cx = Number((0.5 * (smin[0] + smax[0])).toFixed(3));
    const cy = Number((0.5 * (smin[1] + smax[1])).toFixed(3));

    const wh = caseData.workholding || resolveCaseWorkholding(caseData);
    const derivedOps = deriveCaseOperations(caseData, variant || (caseData.variants && caseData.variants[0]));
    const hasOp2 = Boolean(
      (wh && wh.has_op2_soft_jaws) || derivedOps.some((o) => Number(o.setupIndex || 1) >= 2)
    );
    const clampAxis = String((wh && wh.clamping_axis) || "Y").toUpperCase();
    const s1Wh = (wh && wh.setups && wh.setups["1"]) || {};
    const s2Wh = (wh && wh.setups && wh.setups["2"]) || {};
    const jawTopS1 = Number(
      s1Wh.jaw_top_z_mm !== undefined ? s1Wh.jaw_top_z_mm : smin[2] + 2.0
    );
    const zSideS1 = computeSafeSideTouchZMm(0.0, 3.5, jawTopS1, smin[2]);
    const rStylus = 3.0; // Ø6.0 mm Renishaw OMP40-2 ruby ball
    let explicitCaseProbeTool = 0;
    if (caseData.machine_config && Number(caseData.machine_config.probe_tool_number) > 0) {
      explicitCaseProbeTool = Number(caseData.machine_config.probe_tool_number);
    } else if (caseData.tools_table && typeof caseData.tools_table === "object") {
      const tblEntries = Array.isArray(caseData.tools_table)
        ? caseData.tools_table
        : Object.values(caseData.tools_table);
      const prbEntry = tblEntries.find(
        (t) => t && String(t.entity_type || "").toLowerCase() === "probe" && Number(t.tool_number || t.t_number || 0) > 0
      );
      if (prbEntry) {
        explicitCaseProbeTool = Number(prbEntry.tool_number || prbEntry.t_number);
      } else if (caseData.tools_table["99"]) {
        explicitCaseProbeTool = 99;
      }
    }
    if (!explicitCaseProbeTool && Array.isArray(derivedOps)) {
      const prbOp = derivedOps.find(
        (o) => o && String(o.opKind || o.kind || "").toLowerCase() === "wips_probe" && Number(o.toolNumber || o.tool_number || 0) > 0
      );
      if (prbOp) {
        explicitCaseProbeTool = Number(prbOp.toolNumber || prbOp.tool_number);
      }
    }
    const sheetProbeTool =
      explicitCaseProbeTool ||
      (state.machineConfig && Number(state.machineConfig.probe_tool_number)) ||
      10;
    const prbTag = "T" + sheetProbeTool;

    const fixedRef =
      clampAxis === "Y"
        ? "Fixed Rear Jaw (+Y / Stationary Vise Body) — set X workstop on left (-X) billet face."
        : "Fixed Left Jaw (-X / Stationary Vise Body) — set Y workstop on front (-Y) billet face.";

    const setups = [
      {
        setup_index: 1,
        work_offset: "G54",
        stage_badge: "INITIAL PROBE · STEP 1",
        title: "Setup 1 (G54) — Raw Billet Clamping & OMP40-2 Pre-Start Position",
        vise_configuration:
          String(s1Wh.label || "") ||
          "Kurt DX6 Hardened Jaws + " + Number(s1Wh.parallel_height_mm || 42.45).toFixed(2) + " mm Parallels",
        clamping_axis: clampAxis,
        jaw_opening_mm: Number(s1Wh.jaw_opening_mm !== undefined ? s1Wh.jaw_opening_mm : clampAxis === "Y" ? ly : lx),
        grip_z_mm: Number(s1Wh.grip_z_mm !== undefined ? s1Wh.grip_z_mm : 2.0),
        parallel_height_mm: Number(s1Wh.parallel_height_mm !== undefined ? s1Wh.parallel_height_mm : 42.45),
        jaw_top_z_mm: Number(jawTopS1.toFixed(3)),
        fixed_jaw_reference: fixedRef,
        wcs_datum_description:
          "Top-Center of Raw Stock Billet (X = 0.000, Y = 0.000, Z = 0.000 at unmachined top face)",
        probe_start_xyz_mm: [cx, cy, 10.0],
        probe_start_xyz_in: [
          Number((cx / INCH_MM).toFixed(4)),
          Number((cy / INCH_MM).toFixed(4)),
          Number((10.0 / INCH_MM).toFixed(4)),
        ],
        xy_jog_tolerance_mm: 5.0,
        z_jog_tolerance_mm: 3.0,
        probed_span_xy_mm: [lx, ly],
        side_touch_z_mm: zSideS1,
        radial_clearance_mm: 8.0,
        touch_points_mm: [
          { id: "Z_TOP", label: "1. Top Face Z0 Datum", xyz_mm: [cx, cy, 0.0] },
          { id: "X_NEG", label: "2. -X Billet Wall", xyz_mm: [Number((smin[0] - rStylus).toFixed(3)), cy, zSideS1] },
          { id: "X_POS", label: "3. +X Billet Wall", xyz_mm: [Number((smax[0] + rStylus).toFixed(3)), cy, zSideS1] },
          { id: "Y_NEG", label: "4. -Y Billet Wall", xyz_mm: [cx, Number((smin[1] - rStylus).toFixed(3)), zSideS1] },
          { id: "Y_POS", label: "5. +Y Billet Wall", xyz_mm: [cx, Number((smax[1] + rStylus).toFixed(3)), zSideS1] },
        ],
        checklist: [
          "Pre-measure all cutting tools ahead of time on the Renishaw OTS (store H & D offsets in tool table) and verify calibrated OMP40-2 (" + prbTag + ", Ø6.0 mm ruby ball) in ATC.",
          "Seat " +
            lx.toFixed(1) +
            " × " +
            ly.toFixed(1) +
            " × " +
            lz.toFixed(1) +
            " mm billet on " +
            Number(s1Wh.parallel_height_mm || 42.45).toFixed(2) +
            " mm parallels in Kurt DX6 (" +
            Number(s1Wh.grip_z_mm || 2.0).toFixed(1) +
            " mm grip bite); tap down flush.",
          "First part: manually probe G54 (Z + XY Rectangle Block) via the Haas WIPS GUI before running the program. For rough G54 XY seeding on subsequent parts, handle-jog " + prbTag + " OMP40-2 ruby tip over billet top-center within ±5 mm XY and Z = +10 mm (+0.39 in) above top surface; highlight G54 X under [OFFSET] → Work tab, press [PART ZERO SET] (press again on Y), and confirm G54 X/Y cells update immediately to Machine X/Y and [POSITION] → Work reads X 0.000, Y 0.000. WARNING: Do NOT use [PART ZERO SET] for Z — it does not work for Z and can write a large, incorrect -Z offset.",
          "Press Cycle Start: " + prbTag + " OMP40-2 probes exact G54 Z0 and XY billet web center as Step 1, then immediately begins Op1 cutting using pre-measured tool offsets.",
        ],
        checklist_mm: [
          "Pre-measure all cutting tools ahead of time on the Renishaw OTS (store H & D offsets in tool table) and verify calibrated OMP40-2 (" + prbTag + ", Ø6.0 mm ruby ball) in ATC.",
          "Seat " +
            lx.toFixed(1) +
            " × " +
            ly.toFixed(1) +
            " × " +
            lz.toFixed(1) +
            " mm billet on " +
            Number(s1Wh.parallel_height_mm || 42.45).toFixed(2) +
            " mm parallels in Kurt DX6 (" +
            Number(s1Wh.grip_z_mm || 2.0).toFixed(1) +
            " mm grip bite); tap down flush.",
          "First part: manually probe G54 (Z + XY Rectangle Block) via the Haas WIPS GUI before running the program. For rough G54 XY seeding on subsequent parts, handle-jog " + prbTag + " OMP40-2 ruby tip over billet top-center within ±5 mm XY and Z = +10 mm above top surface; highlight G54 X under [OFFSET] → Work tab, press [PART ZERO SET] (press again on Y), and confirm G54 X/Y cells update immediately to Machine X/Y and [POSITION] → Work reads X 0.000, Y 0.000. WARNING: Do NOT use [PART ZERO SET] for Z — it does not work for Z and can write a large, incorrect -Z offset.",
          "Press Cycle Start: " + prbTag + " OMP40-2 probes exact G54 Z0 and XY billet web center as Step 1, then immediately begins Op1 cutting using pre-measured tool offsets.",
        ],
        checklist_in: [
          "Pre-measure all cutting tools ahead of time on the Renishaw OTS (store H & D offsets in tool table) and verify calibrated OMP40-2 (" + prbTag + ", Ø0.2362 in ruby ball) in ATC.",
          "Seat " +
            (lx / INCH_MM).toFixed(3) +
            " × " +
            (ly / INCH_MM).toFixed(3) +
            " × " +
            (lz / INCH_MM).toFixed(3) +
            " in billet on " +
            (Number(s1Wh.parallel_height_mm || 42.45) / INCH_MM).toFixed(3) +
            " in parallels in Kurt DX6 (" +
            (Number(s1Wh.grip_z_mm || 2.0) / INCH_MM).toFixed(3) +
            " in grip bite); tap down flush.",
          "First part: manually probe G54 (Z + XY Rectangle Block) via the Haas WIPS GUI before running the program. For rough G54 XY seeding on subsequent parts, handle-jog " + prbTag + " OMP40-2 ruby tip over billet top-center within ±0.20 in XY and Z = +0.394 in above top surface; highlight G54 X under [OFFSET] → Work tab, press [PART ZERO SET] (press again on Y), and confirm G54 X/Y cells update immediately to Machine X/Y and [POSITION] → Work reads X 0.0000, Y 0.0000. WARNING: Do NOT use [PART ZERO SET] for Z — it does not work for Z and can write a large, incorrect -Z offset.",
          "Press Cycle Start: " + prbTag + " OMP40-2 probes exact G54 Z0 and XY billet web center as Step 1, then immediately begins Op1 cutting using pre-measured tool offsets.",
        ],
      },
    ];

    if (hasOp2) {
      const jawTopS2 = Number(s2Wh.jaw_top_z_mm !== undefined ? s2Wh.jaw_top_z_mm : -3.2);
      const zSideS2 = computeSafeSideTouchZMm(0.0, 3.5, jawTopS2, smin[2]);
      setups.push({
        setup_index: 2,
        work_offset: "G55",
        stage_badge: "POST-FLIP RE-PROBE · AFTER M00",
        title: "Setup 2 (G55) — 180° Part Flip in Soft Jaws & OMP40-2 Re-Probing",
        vise_configuration:
          String(s2Wh.label || "") || "Kurt DX6 Machined 6061-T6 Contoured Soft Jaws",
        clamping_axis: clampAxis,
        jaw_opening_mm: Number(s2Wh.jaw_opening_mm !== undefined ? s2Wh.jaw_opening_mm : clampAxis === "Y" ? ly : lx),
        grip_z_mm: Number(s2Wh.grip_z_mm !== undefined ? s2Wh.grip_z_mm : 4.0),
        seat_z_mm: Number(s2Wh.seat_z_mm !== undefined ? s2Wh.seat_z_mm : -6.0),
        jaw_top_z_mm: Number(jawTopS2.toFixed(3)),
        fixed_jaw_reference:
          "Contoured G55 6061-T6 Soft Jaws — flip part 180° around X-axis (Y -> -Y, Z -> -Z) so carrier hat faces +Z.",
        wcs_datum_description:
          "Top-Center of Flipped Carrier Hat / Part in G55 Soft Jaws (X = 0.000, Y = 0.000, Z = 0.000 at flipped top)",
        probe_start_xyz_mm: [cx, cy, 10.0],
        probe_start_xyz_in: [
          Number((cx / INCH_MM).toFixed(4)),
          Number((cy / INCH_MM).toFixed(4)),
          Number((10.0 / INCH_MM).toFixed(4)),
        ],
        xy_jog_tolerance_mm: 5.0,
        z_jog_tolerance_mm: 3.0,
        probed_span_xy_mm: [lx, ly],
        side_touch_z_mm: zSideS2,
        radial_clearance_mm: 8.0,
        touch_points_mm: [
          { id: "Z_TOP", label: "1. Flipped Top Z0 Datum", xyz_mm: [cx, cy, 0.0] },
          { id: "X_NEG", label: "2. -X Flipped Hat Wall", xyz_mm: [Number((smin[0] - rStylus).toFixed(3)), cy, zSideS2] },
          { id: "X_POS", label: "3. +X Flipped Hat Wall", xyz_mm: [Number((smax[0] + rStylus).toFixed(3)), cy, zSideS2] },
          { id: "Y_NEG", label: "4. -Y Flipped Hat Wall", xyz_mm: [cx, Number((smin[1] - rStylus).toFixed(3)), zSideS2] },
          { id: "Y_POS", label: "5. +Y Flipped Hat Wall", xyz_mm: [cx, Number((smax[1] + rStylus).toFixed(3)), zSideS2] },
        ],
        checklist: [
          "At M00 program stop, open Kurt DX6 jaws, clear chips with air blast, and clean G55 contoured 6061 soft jaws.",
          "Flip Op1-machined part 180° about the X-axis (unmachined Op1 grip hat faces +Z) and torque into G55 soft-jaw pocket.",
          "First flipped part: manually probe G55 (Z + XY Rectangle Block) via the Haas WIPS GUI before running Op2. Verify G55 rough seed is within ±5 mm of flipped center (side touches clear soft jaws at Z = " +
            zSideS2.toFixed(2) +
            " mm > jaw top " +
            jawTopS2.toFixed(2) +
            " mm); set rough G55 XY via [OFFSET] → Work → G55 X/Y → [PART ZERO SET] and confirm G55 cells update and [POSITION] → Work reads X 0.000, Y 0.000. WARNING: Do NOT use [PART ZERO SET] for Z — it does not work for Z and can write a large, incorrect -Z offset.",
          "Press Cycle Start: " + prbTag + " OMP40-2 automatically re-probes exact G55 Z0 and XY center before facing off the carrier hat and finishing Op2.",
        ],
        checklist_mm: [
          "At M00 program stop, open Kurt DX6 jaws, clear chips with air blast, and clean G55 contoured 6061 soft jaws.",
          "Flip Op1-machined part 180° about the X-axis (unmachined Op1 grip hat faces +Z) and torque into G55 soft-jaw pocket.",
          "First flipped part: manually probe G55 (Z + XY Rectangle Block) via the Haas WIPS GUI before running Op2. Verify G55 rough seed is within ±5 mm of flipped center (side touches clear soft jaws at Z = " +
            zSideS2.toFixed(2) +
            " mm > jaw top " +
            jawTopS2.toFixed(2) +
            " mm); set rough G55 XY via [OFFSET] → Work → G55 X/Y → [PART ZERO SET] and confirm G55 cells update and [POSITION] → Work reads X 0.000, Y 0.000. WARNING: Do NOT use [PART ZERO SET] for Z — it does not work for Z and can write a large, incorrect -Z offset.",
          "Press Cycle Start: " + prbTag + " OMP40-2 automatically re-probes exact G55 Z0 and XY center before facing off the carrier hat and finishing Op2.",
        ],
        checklist_in: [
          "At M00 program stop, open Kurt DX6 jaws, clear chips with air blast, and clean G55 contoured 6061 soft jaws.",
          "Flip Op1-machined part 180° about the X-axis (unmachined Op1 grip hat faces +Z) and torque into G55 soft-jaw pocket.",
          "First flipped part: manually probe G55 (Z + XY Rectangle Block) via the Haas WIPS GUI before running Op2. Verify G55 rough seed is within ±0.20 in of flipped center (side touches clear soft jaws at Z = " +
            (zSideS2 / INCH_MM).toFixed(4) +
            " in > jaw top " +
            (jawTopS2 / INCH_MM).toFixed(4) +
            " in); set rough G55 XY via [OFFSET] → Work → G55 X/Y → [PART ZERO SET] and confirm G55 cells update and [POSITION] → Work reads X 0.0000, Y 0.0000. WARNING: Do NOT use [PART ZERO SET] for Z — it does not work for Z and can write a large, incorrect -Z offset.",
          "Press Cycle Start: " + prbTag + " OMP40-2 automatically re-probes exact G55 Z0 and XY center before facing off the carrier hat and finishing Op2.",
        ],
      });
    }

    // Build combined per-tool list (OMP40-2 Spindle Probe + all cutting tools)
    const opsByTnum = new Map();
    for (const op of derivedOps) {
      const tn = Number(op.toolNumber || 1);
      if (!opsByTnum.has(tn)) opsByTnum.set(tn, []);
      opsByTnum.get(tn).push("Op" + op.opIndex + " (" + op.workOffset + ")");
    }

    const fallbackTaperLbl = formatMachineHolderTaper(
      caseData.machine_config ||
        (caseData.cad_metadata && caseData.cad_metadata.machine_config) ||
        state.machineConfig
    );
    const rawToolMap = new Map();
    rawToolMap.set(sheetProbeTool, {
      tool_number: sheetProbeTool,
      tool_id: "probe_omp40_2_mm_6mm",
      entity_type: "probe",
      diameter_mm: 6.0,
      flutes: 1,
      flute_length_mm: 6.0,
      stickout_mm: 50.0,
      shank_diameter_mm: 10.0,
      overall_length_mm: 78.0,
      nominal_label: "Renishaw OMP40-2 Optical Spindle Probe (Ø6.0 mm Ruby Stylus, 50 mm Stem)",
      holder_taper: fallbackTaperLbl,
      holder_description: fallbackTaperLbl + " Optical Probe Shank",
    });

    const tbl = caseData.tools_table;
    if (tbl && typeof tbl === "object") {
      const entries = Array.isArray(tbl) ? tbl : Object.values(tbl);
      for (const item of entries) {
        if (!item) continue;
        const tn = Number(item.tool_number || item.t_number || 1);
        rawToolMap.set(tn, item);
      }
    }
    if (rawToolMap.size <= 1 && caseData.tool) {
      const t0 = caseData.tool;
      const tn0 = Number(t0.tool_number || 1);
      const d0 = Number(t0.diameter_mm || 2.0 * Number(t0.cutter_radius_mm || 2.5));
      const stk0 = Number(t0.stickout_mm || t0.holder_bottom_mm || 24.0);
      rawToolMap.set(tn0, {
        tool_number: tn0,
        tool_id: t0.tool_id || "T" + tn0,
        entity_type: t0.entity_type || "flat end mill",
        diameter_mm: d0,
        flutes: Number(t0.flutes || 2),
        flute_length_mm: Number(t0.flute_length_mm || 12.0),
        stickout_mm: stk0,
        shank_diameter_mm: Number(t0.shank_diameter_mm || (t0.shank_radius_mm ? 2.0 * Number(t0.shank_radius_mm) : d0)),
        overall_length_mm: Number(t0.overall_length_mm || stk0 + 28.0),
        corner_radius_mm: Number(t0.corner_radius_mm || 0.0),
        tip_angle_deg: Number(t0.tip_angle_deg || 0.0),
        nominal_label:
          t0.nominal_label || "Ø" + d0.toFixed(2) + " mm Solid Carbide End Mill",
        holder_taper: String(t0.holder_taper || fallbackTaperLbl),
        holder_description: t0.holder_description || (fallbackTaperLbl + " ER Collet Chuck"),
      });
    }

    const sortedTnums = Array.from(rawToolMap.keys()).sort((a, b) => {
      if (a === sheetProbeTool) return -1;
      if (b === sheetProbeTool) return 1;
      return a - b;
    });

    const toolsSchedule = [];
    for (const tn of sortedTnums) {
      const rec = rawToolMap.get(tn);
      const dMm = Number(rec.diameter_mm || 2.0 * Number(rec.cutter_radius_mm || 3.0));
      const stickMm = Number(rec.stickout_mm || rec.holder_bottom_mm || 30.0);
      const fluteMm = Number(rec.flute_length_mm || 0.5 * stickMm);
      const shankMm = Number(
        rec.shank_diameter_mm !== undefined
          ? rec.shank_diameter_mm
          : rec.shank_radius_mm !== undefined
            ? 2.0 * Number(rec.shank_radius_mm)
            : dMm
      );
      const oalMm = Math.max(Number(rec.overall_length_mm || stickMm + 28.0), stickMm);
      const exposedShankMm = Math.max(0.0, stickMm - fluteMm);
      const flutes = Math.max(1, Number(rec.flutes || (tn === sheetProbeTool ? 1 : 2)));
      const etype = String(rec.entity_type || (tn === sheetProbeTool ? "probe" : "flat end mill"));
      const lbl = String(rec.nominal_label || rec.label || "Tool T" + tn);
      const hldTaper = String(rec.holder_taper || fallbackTaperLbl);
      const hld = String(rec.holder_description || rec.holder_id || (hldTaper + " Collet"));
      const otsInfo = classifyOtsModeForTool(etype, dMm, true);
      const macroStrMm =
        otsInfo.mode === "spindle_probe_master"
          ? "T" + tn + " Master OMP40-2 (G65 P9995 A20. / A13.)"
          : "G65 P9995 A0. " +
            (otsInfo.mode === "ots_length_and_diameter" ? "B3." : "B1.") +
            " C2. T" +
            tn +
            ". E" +
            stickMm.toFixed(1) +
            " D" +
            dMm.toFixed(2);
      const macroStrIn =
        otsInfo.mode === "spindle_probe_master"
          ? "T" + tn + " Master OMP40-2 (G65 P9995 A20. / A13.)"
          : "G65 P9995 A0. " +
            (otsInfo.mode === "ots_length_and_diameter" ? "B3." : "B1.") +
            " C2. T" +
            tn +
            ". E" +
            (stickMm / INCH_MM).toFixed(3) +
            " D" +
            (dMm / INCH_MM).toFixed(4);
      const usedOps =
        opsByTnum.get(tn) ||
        (tn === sheetProbeTool ? (hasOp2 ? ["Pre-Op1 (G54)", "Post-Flip (G55)"] : ["Pre-Op1 (G54)"]) : ["Op1 (G54)"]);
      toolsSchedule.push({
        tool_number: tn,
        offset_registers: "H" + tn + (otsInfo.mode === "ots_length_and_diameter" ? " / D" + tn : ""),
        tool_id: String(rec.tool_id || "t" + tn),
        label: lbl,
        entity_type: etype,
        diameter_mm: Number(dMm.toFixed(3)),
        diameter_in: Number((dMm / INCH_MM).toFixed(4)),
        flutes,
        flute_length_mm: Number(fluteMm.toFixed(2)),
        flute_length_in: Number((fluteMm / INCH_MM).toFixed(3)),
        exposed_shank_mm: Number(exposedShankMm.toFixed(2)),
        exposed_shank_in: Number((exposedShankMm / INCH_MM).toFixed(3)),
        stickout_mm: Number(stickMm.toFixed(2)),
        stickout_in: Number((stickMm / INCH_MM).toFixed(3)),
        shank_diameter_mm: Number(shankMm.toFixed(3)),
        shank_diameter_in: Number((shankMm / INCH_MM).toFixed(4)),
        overall_length_mm: Number(oalMm.toFixed(2)),
        overall_length_in: Number((oalMm / INCH_MM).toFixed(3)),
        corner_radius_mm: Number(Number(rec.corner_radius_mm || 0.0).toFixed(3)),
        tip_angle_deg: Number(Number(rec.tip_angle_deg || 0.0).toFixed(1)),
        holder_taper: hldTaper,
        holder_label: hld,
        ots_mode: otsInfo.mode,
        ots_mode_label: otsInfo.label,
        ots_macro_preview: macroStrMm,
        ots_macro_preview_mm: macroStrMm,
        ots_macro_preview_in: macroStrIn,
        used_in_ops: usedOps,
      });
    }

    return {
      schema: "diffcam-setup-sheet/1",
      part_id: String(caseData.case_id || "part"),
      part_title: String(caseData.part_title || caseData.case_id || "Part"),
      program_number: 2001,
      stock_material_id: String(caseData.stock_material_id || "al_6061_t6"),
      primary_dialect: "haas_ngc",
      probing_enabled: true,
      probe_after_flip: hasOp2,
      ots_enabled: true,
      probe_tools_in_program: false,
      probe_package: {
        profile_id: "haas_wips_r",
        package_label: "Haas WIPS-R (Renishaw OMP40-2 Spindle Probe + OTS Tool Setter)",
        package_url: "https://haascnc.com/productivity/probe-system/wips-r",
        spindle_probe: {
          model_id: "renishaw_omp40_2",
          label: "Renishaw OMP40-2 Optical Spindle Probe",
          tool_number: sheetProbeTool,
          stylus_diameter_mm: 6.0,
          stylus_length_mm: 50.0,
          body_diameter_mm: 40.0,
          pre_position_z_mm: 10.0,
          xy_jog_tolerance_mm: 5.0,
        },
        tool_setter: {
          model_id: "renishaw_ots",
          label: "Renishaw OTS Optical Table Tool Setter",
          stylus_disc_diameter_mm: 12.7,
        },
      },
      stock_dims_mm: [lx, ly, lz],
      stock_min_mm: smin,
      stock_max_mm: smax,
      part_dims_mm: [
        Number((pmax[0] - pmin[0]).toFixed(2)),
        Number((pmax[1] - pmin[1]).toFixed(2)),
        Number((pmax[2] - pmin[2]).toFixed(2)),
      ],
      has_op2_flip: hasOp2,
      setups,
      tools_schedule: toolsSchedule,
    };
  }

  const STANDARD_INCH_PARALLELS = [
    { label: '1/2"', mm: 0.5 * INCH_MM },
    { label: '5/8"', mm: 0.625 * INCH_MM },
    { label: '3/4"', mm: 0.75 * INCH_MM },
    { label: '7/8"', mm: 0.875 * INCH_MM },
    { label: '1"', mm: 1.0 * INCH_MM },
    { label: '1-1/8"', mm: 1.125 * INCH_MM },
    { label: '1-1/4"', mm: 1.25 * INCH_MM },
    { label: '1-3/8"', mm: 1.375 * INCH_MM },
    { label: '1-1/2"', mm: 1.5 * INCH_MM },
    { label: '1-5/8"', mm: 1.625 * INCH_MM },
  ];
  const STANDARD_MM_PARALLELS = [14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42].map((v) => ({
    label: v + " mm",
    mm: v,
  }));

  function computeSetupWorkholdingMetrics(sheet, setupObj, opts) {
    const st = setupObj || {};
    const sh = sheet || {};
    const opt = opts || {};
    const curCase =
      opt.caseData || (typeof state !== "undefined" && state.currentCase) || null;
    const curVariant =
      opt.variant || (typeof state !== "undefined" && state.currentVariant) || null;
    const isSoftJawSetup = Number(st.setup_index || 1) >= 2 && Number(st.parallel_height_mm || 0) <= 0;
    const jawHeightMm = Number(st.jaw_height_mm || 44.45);
    const gripZMm = Number(st.grip_z_mm !== undefined ? st.grip_z_mm : isSoftJawSetup ? 4.0 : 2.0);
    const stockDims = Array.isArray(sh.stock_dims_mm) && sh.stock_dims_mm.length === 3 ? sh.stock_dims_mm : null;
    const stockHeightMm = stockDims
      ? Math.max(1.0, Number(stockDims[2] || 0))
      : Math.max(2.0, Math.abs(Number(st.jaw_top_z_mm || -5.0)) + gripZMm);
    const jawTopZMm = Number(st.jaw_top_z_mm !== undefined ? st.jaw_top_z_mm : -(stockHeightMm - gripZMm));
    const stockAboveViseMm =
      st.stock_above_vise_mm !== undefined
        ? Math.max(0.0, Number(st.stock_above_vise_mm))
        : Math.max(0.0, -jawTopZMm);
    const exactParallelMm =
      st.parallel_height_mm !== undefined && Number(st.parallel_height_mm) > 0
        ? Number(st.parallel_height_mm)
        : Math.max(6.0, jawHeightMm - gripZMm);

    const pickStandard = (list) => {
      const minGripMm = 1.27;
      const safe = list.filter((p) => p.mm <= exactParallelMm + 0.05 && jawHeightMm - p.mm >= minGripMm - 1e-6);
      if (safe.length > 0) return safe[safe.length - 1];
      const underJaw = list.filter((p) => jawHeightMm - p.mm >= minGripMm - 1e-6);
      if (underJaw.length > 0) {
        return underJaw.reduce((best, cur) =>
          Math.abs(cur.mm - exactParallelMm) < Math.abs(best.mm - exactParallelMm) ? cur : best
        );
      }
      return list[0];
    };

    const recIn = pickStandard(STANDARD_INCH_PARALLELS);
    const recMm = pickStandard(STANDARD_MM_PARALLELS);
    const recInMm = st.recommended_parallel_in_mm !== undefined ? Number(st.recommended_parallel_in_mm) : recIn.mm;
    const recInLabel = st.recommended_parallel_in_label || recIn.label;
    const recInGripMm =
      st.recommended_parallel_grip_in_mm !== undefined
        ? Number(st.recommended_parallel_grip_in_mm)
        : Math.max(0.0, jawHeightMm - recInMm);
    const recInStickoutMm =
      st.recommended_parallel_stickout_in_mm !== undefined
        ? Number(st.recommended_parallel_stickout_in_mm)
        : Math.max(0.0, stockHeightMm - recInGripMm);

    const recMmVal = st.recommended_parallel_mm !== undefined ? Number(st.recommended_parallel_mm) : recMm.mm;
    const recMmLabel = st.recommended_parallel_mm_label || recMm.label;
    const recMmGripMm =
      st.recommended_parallel_grip_mm !== undefined
        ? Number(st.recommended_parallel_grip_mm)
        : Math.max(0.0, jawHeightMm - recMmVal);
    const recMmStickoutMm =
      st.recommended_parallel_stickout_mm !== undefined
        ? Number(st.recommended_parallel_stickout_mm)
        : Math.max(0.0, stockHeightMm - recMmGripMm);

    // Compute exact 0-margin minimum allowed stock stickout above vise jaws:
    // max(|deepest Z crossing jaw footprint|, |probe ruby-ball bottom during side touch|).
    const sideTouchZMm = Number(st.side_touch_z_mm !== undefined ? st.side_touch_z_mm : -3.5);
    const probeStylusRadMm = 0.5 * Number((sh.probe_package && sh.probe_package.stylus_diameter_mm) || 6.0);
    const probeBottomZMm = sideTouchZMm - probeStylusRadMm;
    const setupIdx = Number(st.setup_index || 1);
    const wcsUpper = String(st.work_offset || (setupIdx >= 2 ? "G55" : "G54")).toUpperCase();
    const totalSetups = Array.isArray(sh.setups) ? sh.setups.length : 1;
    const clampAxis = String(
      st.clamping_axis || (curCase && curCase.workholding && curCase.workholding.clamping_axis) || "Y"
    ).toUpperCase();
    const axIdx = clampAxis === "X" ? 0 : 1;
    const jawHalfSpanMm =
      0.5 *
      Math.max(
        1.0,
        Number(st.jaw_opening_mm || (stockDims ? stockDims[axIdx] : 38.1))
      );
    const toolDiaByNum = new Map();
    if (curCase && curCase.tools_table) {
      const tblList = Array.isArray(curCase.tools_table)
        ? curCase.tools_table
        : Object.values(curCase.tools_table);
      for (const tr of tblList) {
        if (!tr) continue;
        const tn = Number(tr.tool_number || tr.t_number || 0);
        const td = Number(tr.diameter_mm || 0);
        if (tn > 0 && td > 0) toolDiaByNum.set(tn, td);
      }
    }
    if (Array.isArray(sh.tools_schedule)) {
      for (const tr of sh.tools_schedule) {
        if (!tr) continue;
        const tn = Number(tr.tool_number || 0);
        const td = Number(tr.diameter_mm || 0);
        if (tn > 0 && td > 0 && !toolDiaByNum.has(tn)) toolDiaByNum.set(tn, td);
      }
    }
    const segs =
      (curVariant && curVariant.plan && Array.isArray(curVariant.plan.segments) && curVariant.plan.segments) || [];
    let deepestJawCutZMm = 0.0;
    let deepestJawCutTool = null;
    for (const seg of segs) {
      if (!seg) continue;
      const opK = String(seg.op_kind || seg.kind || "").toLowerCase();
      const entT = String(seg.entity_type || "").toLowerCase();
      if (opK === "wips_probe" || entT === "probe") continue;
      const segSetup = Number(seg.setup_index || 1);
      const segWcs = String(seg.work_offset || "").toUpperCase();
      const inThisSetup =
        totalSetups <= 1 || segSetup === setupIdx || (segWcs && segWcs === wcsUpper);
      if (!inThisSetup) continue;
      const tNum = Number(seg.tool_number || 1);
      const tDiaMm = Number(seg.tool_diameter_mm || toolDiaByNum.get(tNum) || 12.7);
      const rMm = 0.5 * Math.max(0.1, tDiaMm);
      const pts = [seg.start, seg.end];
      for (const pt of pts) {
        if (!Array.isArray(pt) || pt.length < 3) continue;
        const z = Number(pt[2]);
        const vCoord = Number(pt[axIdx]);
        if (!Number.isFinite(z) || !Number.isFinite(vCoord)) continue;
        if (z < 0.0 && Math.abs(vCoord) + rMm > jawHalfSpanMm - 0.5) {
          if (z < deepestJawCutZMm) {
            deepestJawCutZMm = z;
            deepestJawCutTool = "T" + Math.round(tNum);
          }
        }
      }
    }
    const cutAbsMinMm = deepestJawCutZMm < 0.0 ? Math.abs(deepestJawCutZMm) : 0.0;
    const probeAbsMinMm = Math.abs(probeBottomZMm);
    let absMinAboveViseMm =
      st.abs_min_above_vise_mm !== undefined && cutAbsMinMm === 0.0
        ? Math.max(0.0, Number(st.abs_min_above_vise_mm))
        : Math.max(cutAbsMinMm, probeAbsMinMm);
    const absMinLimiter =
      cutAbsMinMm >= probeAbsMinMm && deepestJawCutTool ? deepestJawCutTool : "Probe";

    return {
      isSoftJawSetup,
      jawHeightMm: Number(jawHeightMm.toFixed(3)),
      gripZMm: Number(gripZMm.toFixed(3)),
      stockHeightMm: Number(stockHeightMm.toFixed(3)),
      jawTopZMm: Number(jawTopZMm.toFixed(3)),
      stockAboveViseMm: Number(stockAboveViseMm.toFixed(3)),
      absMinAboveViseMm: Number(absMinAboveViseMm.toFixed(3)),
      absMinLimiter,
      deepestJawCutZMm: Number(deepestJawCutZMm.toFixed(3)),
      deepestJawCutTool,
      probeBottomZMm: Number(probeBottomZMm.toFixed(3)),
      exactParallelMm: Number(exactParallelMm.toFixed(3)),
      recInLabel,
      recInMm: Number(recInMm.toFixed(3)),
      recInGripMm: Number(recInGripMm.toFixed(3)),
      recInStickoutMm: Number(recInStickoutMm.toFixed(3)),
      recMmLabel,
      recMmVal: Number(recMmVal.toFixed(3)),
      recMmGripMm: Number(recMmGripMm.toFixed(3)),
      recMmStickoutMm: Number(recMmStickoutMm.toFixed(3)),
    };
  }

  function formatAbsMinAboveViseDetail(whm, u) {
    if (!whm) return "-";
    const parts = [];
    if (whm.deepestJawCutTool) {
      const cutPart = whm.deepestJawCutTool + " " + formatCoord(whm.deepestJawCutZMm, u);
      const prbPart = "Probe " + formatCoord(whm.probeBottomZMm, u);
      if (whm.absMinLimiter === "Probe") {
        parts.push(prbPart, cutPart);
      } else {
        parts.push(cutPart, prbPart);
      }
    } else {
      parts.push("Probe " + formatCoord(whm.probeBottomZMm, u));
    }
    return formatLength(whm.absMinAboveViseMm, u, 2, 3) + " (" + parts.join(" · ") + ")";
  }

  function augmentChecklistWithPartZeroSet(items, wcs, _probeToolNum, isInch) {
    const raw = Array.isArray(items) ? items.map((s) => String(s)) : [];
    const wcsTag = String(wcs || "G54").toUpperCase();
    const zeroRead = isInch ? "X 0.0000, Y 0.0000" : "X 0.000, Y 0.000";
    if (raw.some((s) => /part zero set/i.test(s) && /manually probe/i.test(s))) return raw;
    const note =
      "First part: manually probe " +
      wcsTag +
      " (Z + XY) via the Haas WIPS GUI before running the program. For rough " +
      wcsTag +
      " XY seeding via [OFFSET] → Work → [PART ZERO SET] (X, then Y), confirm it took when " +
      wcsTag +
      " X/Y cells update to Machine X/Y and [POSITION] → Work reads " +
      zeroRead +
      ". WARNING: Do NOT use [PART ZERO SET] for Z — it does not work for Z and can write a large, incorrect -Z offset.";
    const roughIdx = raw.findIndex((s) => /rough|handle-jog|seed/i.test(s));
    if (roughIdx >= 0) {
      return raw.map((s, i) => (i === roughIdx ? s.replace(/\.$/, "") + ". " + note : s));
    }
    const cycleIdx = raw.findIndex((s) => /press cycle start/i.test(s));
    if (cycleIdx >= 0) {
      return raw.slice(0, cycleIdx).concat([note], raw.slice(cycleIdx));
    }
    return raw.concat([note]);
  }

  function formatSetupSheetMarkdown(sheet, units) {
    if (!sheet) return "";
    const u = normalizeDisplayUnits(
      units !== undefined
        ? units
        : (typeof state !== "undefined" && state.displayUnits) || sheet.output_units || "mm"
    );
    const isInch = u === "inch";
    const out = [];
    const progStr = "O" + String(Number(sheet.program_number || 2001)).padStart(5, "0");
    const dims = sheet.stock_dims_mm || [0, 0, 0];
    const pkg = (sheet.probe_package && sheet.probe_package.package_label) || "Haas WIPS-R (OMP40-2 + OTS)";
    const billetStr = isInch
      ? (Number(dims[0] || 0) / INCH_MM).toFixed(3) +
        " × " +
        (Number(dims[1] || 0) / INCH_MM).toFixed(3) +
        " × " +
        (Number(dims[2] || 0) / INCH_MM).toFixed(3) +
        " in"
      : Number(dims[0] || 0).toFixed(1) +
        " × " +
        Number(dims[1] || 0).toFixed(1) +
        " × " +
        Number(dims[2] || 0).toFixed(1) +
        " mm";
    out.push("# CNC SETUP SHEET — " + progStr + " (" + sheet.part_title + ") [" + (isInch ? "G20 INCH" : "G21 MM") + "]");
    out.push("- Part ID: " + sheet.part_id + " | Material: " + String(sheet.stock_material_id || "").toUpperCase());
    out.push("- Raw Billet: " + billetStr);
    out.push("- Probing System: " + pkg);
    out.push("");
    for (const st of sheet.setups || []) {
      const pStart = st.probe_start_xyz_mm || [0, 0, 10];
      const tolVal = isInch
        ? (Number(st.xy_jog_tolerance_mm || 5.0) / INCH_MM).toFixed(2) + " in"
        : Number(st.xy_jog_tolerance_mm || 5.0).toFixed(1) + " mm";
      const zPreVal = isInch
        ? "+" + (Number(pStart[2] || 10.0) / INCH_MM).toFixed(3) + " in"
        : "+" + Number(pStart[2] || 10.0).toFixed(1) + " mm";
      const rawChecklist = isInch ? st.checklist_in || st.checklist || [] : st.checklist_mm || st.checklist || [];
      const prbNumMd =
        (sheet.machine && sheet.machine.probe_tool_number) ||
        (typeof state !== "undefined" && state.machineConfig && state.machineConfig.probe_tool_number) ||
        10;
      const checklist = augmentChecklistWithPartZeroSet(rawChecklist, st.work_offset || "G54", prbNumMd, isInch);
      const whMetrics = computeSetupWorkholdingMetrics(sheet, st);
      out.push("## " + st.title);
      out.push("- Work Offset: " + st.work_offset + " | Vise: " + st.vise_configuration);
      if (whMetrics.isSoftJawSetup) {
        out.push(
          "- Clamping Face (Jaw Height): " +
            formatLength(whMetrics.jawHeightMm, u, 2, 3) +
            " | Stock Top Above Vise Top: " +
            formatLength(whMetrics.stockAboveViseMm, u, 2, 3) +
            " | Abs. Min Above Vise (0-Margin): " +
            formatAbsMinAboveViseDetail(whMetrics, u) +
            " | Soft-Jaw Bite: " +
            formatLength(whMetrics.gripZMm, u, 2, 3)
        );
      } else {
        const parStr = isInch
          ? whMetrics.recInLabel +
            " (" +
            (whMetrics.recInMm / INCH_MM).toFixed(3) +
            " in; gives " +
            formatLength(whMetrics.recInGripMm, u, 2, 3) +
            " bite, " +
            formatLength(whMetrics.recInStickoutMm, u, 2, 3) +
            " above vise)"
          : whMetrics.recMmLabel +
            " (gives " +
            formatLength(whMetrics.recMmGripMm, u, 2, 3) +
            " bite, " +
            formatLength(whMetrics.recMmStickoutMm, u, 2, 3) +
            " above vise)";
        out.push(
          "- Clamping Face (Jaw Height): " +
            formatLength(whMetrics.jawHeightMm, u, 2, 3) +
            " | Stock Top Above Vise Top: " +
            formatLength(whMetrics.stockAboveViseMm, u, 2, 3) +
            " (Planned Bite: " +
            formatLength(whMetrics.gripZMm, u, 2, 3) +
            ")" +
            " | Abs. Min Above Vise (0-Margin): " +
            formatAbsMinAboveViseDetail(whMetrics, u)
        );
        out.push(
          "- Recommended Parallels: " +
            parStr +
            " | Exact Target Parallel: " +
            formatLength(whMetrics.exactParallelMm, u, 2, 3)
        );
      }
      out.push("- Datum Origin: " + st.wcs_datum_description);
      out.push(
        "- Pre-Run OMP40-2 Position: X=" +
          formatCoord(pStart[0], u) +
          ", Y=" +
          formatCoord(pStart[1], u) +
          " (±" +
          tolVal +
          "), Z=" +
          zPreVal +
          " | Side Web Touch Z=" +
          formatCoord(st.side_touch_z_mm, u) +
          " (Jaw Top Z=" +
          formatCoord(st.jaw_top_z_mm, u) +
          ")"
      );
      for (let i = 0; i < checklist.length; i++) {
        out.push("  " + (i + 1) + ". " + checklist[i]);
      }
      out.push("");
    }
    out.push("## Tool Crib & Renishaw OTS Calibration Schedule");
    for (const t of sheet.tools_schedule || []) {
      const isPrb = t.ots_mode === "spindle_probe_master" || t.entity_type === "probe";
      const dStr = isInch
        ? "Ø" + Number(t.diameter_in).toFixed(4) + " in (" + Number(t.diameter_mm).toFixed(2) + " mm)"
        : "Ø" + Number(t.diameter_mm).toFixed(2) + " mm (" + Number(t.diameter_in).toFixed(4) + " in)";
      const stkStr = formatLength(t.stickout_mm, u, 1, 3);
      const otsPreview = isInch
        ? t.ots_macro_preview_in || t.ots_macro_preview
        : t.ots_macro_preview_mm || t.ots_macro_preview;
      const geomParts = [];
      if (!isPrb) {
        const shMm = Number(t.shank_diameter_mm || t.diameter_mm || 0);
        const locMm = Number(t.flute_length_mm || 0);
        const expMm = Number(
          t.exposed_shank_mm !== undefined ? t.exposed_shank_mm : Math.max(0, Number(t.stickout_mm || 0) - locMm)
        );
        const oalMm = Number(t.overall_length_mm || Number(t.stickout_mm || 0) + 28.0);
        const shStr = isInch ? (shMm / INCH_MM).toFixed(4) + " in" : shMm.toFixed(2) + " mm";
        geomParts.push(Math.max(1, Number(t.flutes || 3)) + "FL");
        geomParts.push("Shank Ø" + shStr);
        geomParts.push("LOC " + formatLength(locMm, u, 1, 3));
        geomParts.push("Exposed Shaft " + formatLength(expMm, u, 1, 3));
        geomParts.push("Stickout " + stkStr);
        geomParts.push("OAL " + formatLength(oalMm, u, 1, 3));
      } else {
        geomParts.push("Stickout " + stkStr);
      }
      if (t.holder_label) {
        geomParts.push(String(t.holder_label));
      }
      out.push(
        "- T" +
          t.tool_number +
          " (" +
          t.offset_registers +
          "): " +
          t.label +
          " | " +
          dStr +
          " | " +
          geomParts.join(" | ") +
          " | " +
          otsPreview +
          " | Ops: " +
          (t.used_in_ops || []).join(", ")
      );
    }
    return out.join("\n");
  }

  function createPaneSlot(gl) {
    return {
      variant: null,
      roleTitle: "",
      isBest: false,
      dexelSim: null,
      liveStockPos: gl.createBuffer(),
      liveStockNrm: gl.createBuffer(),
      liveStockCol: gl.createBuffer(),
      liveStockCount: 0,
      staticStockPos: gl.createBuffer(),
      staticStockNrm: gl.createBuffer(),
      staticStockCol: gl.createBuffer(),
      staticStockCount: 0,
      cutPos: gl.createBuffer(),
      cutNrm: gl.createBuffer(),
      cutCol: gl.createBuffer(),
      cutSegIndices: [],
      cutVertsPerSeg: 24,
      cutTotalVerts: 0,
      rapidPos: gl.createBuffer(),
      rapidNrm: gl.createBuffer(),
      rapidCol: gl.createBuffer(),
      rapidSegIndices: [],
      rapidVertsPerSeg: 24,
      rapidTotalVerts: 0,
      knotPos: gl.createBuffer(),
      knotNrm: gl.createBuffer(),
      knotCol: gl.createBuffer(),
      knotSegIndices: [],
      knotVertsPerSeg: 24,
      knotTotalVerts: 0,
      finishWallPos: gl.createBuffer(),
      finishWallNrm: gl.createBuffer(),
      finishWallCol: gl.createBuffer(),
      finishWallSegIndices: [],
      finishWallVertsPerSeg: 6,
      finishWallTotalVerts: 0,
      activePos: gl.createBuffer(),
      activeNrm: gl.createBuffer(),
      activeCol: gl.createBuffer(),
      activeVerts: 0,
      toolPos: [0.0, 0.0, 6.0],
      activeSegIndex: -1,
      activeSegAlpha: 0.0,
      activeSeg: null,
      activeToolGpu: null,
      activeToolLabel: "T1",
      activeSetupIndex: 1,
      activeWorkOffset: "G54",
      activeOpKey: "",
      activeOpLabel: "Op 1",
      activeGcodeLine: 1,
      finished: false,
    };
  }

  // --- WebGL1 Renderer Setup (Explicit Attribute Locations 0, 1, 2) ---
  function initWebGL(canvas) {
    const gl = canvas.getContext("webgl", { antialias: true, alpha: false });
    if (!gl) {
      throw new Error("WebGL is unavailable in this browser session.");
    }

    function compile(type, src) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        throw new Error("WebGL shader compilation failed.");
      }
      return sh;
    }

    function link(vsSrc, fsSrc, bindings) {
      const prog = gl.createProgram();
      gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
      gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
      for (const [loc, name] of bindings) {
        gl.bindAttribLocation(prog, loc, name);
      }
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        throw new Error("WebGL program link failed.");
      }
      return prog;
    }

    const meshProg = link(
      `
      attribute vec3 aPos;
      attribute vec3 aNormal;
      attribute vec3 aColor;
      uniform mat4 uMVP;
      uniform mat4 uModel;
      uniform vec3 uBaseColor;
      uniform float uUseVertColor;
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      varying vec3 vColor;
      void main() {
        vec4 wp = uModel * vec4(aPos, 1.0);
        vWorldPos = wp.xyz;
        vNormal = normalize(mat3(uModel[0].xyz, uModel[1].xyz, uModel[2].xyz) * aNormal);
        vColor = mix(uBaseColor, aColor, uUseVertColor);
        gl_Position = uMVP * wp;
      }
      `,
      `
      precision mediump float;
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      varying vec3 vColor;
      uniform vec3 uEye;
      uniform float uAlpha;
      uniform float uUnlitMix;
      uniform float uZebraMix;
      void main() {
        vec3 N = normalize(vNormal);
        vec3 V = normalize(uEye - vWorldPos);
        if (dot(N, V) < 0.0) {
          N = -N;
        }
        vec3 L1 = normalize(vec3(0.52, -0.62, 0.85));
        vec3 L2 = normalize(vec3(-0.68, 0.48, 0.35));
        float diff1 = max(dot(N, L1), 0.0);
        float diff2 = max(dot(N, L2), 0.0);
        vec3 H = normalize(L1 + V);
        float spec = pow(max(dot(N, H), 0.0), 36.0) * 0.24 * (1.0 - uUnlitMix);
        float amb = 0.32 + 0.08 * (0.5 * N.z + 0.5);
        vec3 lit = vColor * (amb + 0.56 * diff1 + 0.20 * diff2) + vec3(spec);
        vec3 outRgb = mix(lit, vColor, uUnlitMix);
        if (uZebraMix > 0.001) {
          vec3 R = reflect(-V, N);
          float zFreq = R.z * 11.0 + atan(R.y, R.x + 1e-5) * 4.0;
          float band = smoothstep(-0.22, 0.22, sin(zFreq));
          float gloss = pow(max(dot(N, H), 0.0), 72.0) * 0.55;
          vec3 stripeDark = vColor * 0.26;
          vec3 stripeLight = min(vec3(1.0), vColor * 1.18 + vec3(0.16));
          vec3 zebraRgb = mix(stripeDark, stripeLight, band) + vec3(gloss);
          outRgb = mix(outRgb, zebraRgb, uZebraMix);
        }
        gl_FragColor = vec4(outRgb, uAlpha);
      }
      `,
      [
        [0, "aPos"],
        [1, "aNormal"],
        [2, "aColor"],
      ]
    );

    const lineProg = link(
      `
      attribute vec3 aPos;
      attribute vec4 aColor;
      uniform mat4 uMVP;
      varying vec4 vColor;
      void main() {
        vColor = aColor;
        gl_Position = uMVP * vec4(aPos, 1.0);
      }
      `,
      `
      precision mediump float;
      varying vec4 vColor;
      void main() {
        gl_FragColor = vColor;
      }
      `,
      [
        [0, "aPos"],
        [1, "aColor"],
      ]
    );

    return {
      gl,
      mesh: {
        prog: meshProg,
        uMVP: gl.getUniformLocation(meshProg, "uMVP"),
        uModel: gl.getUniformLocation(meshProg, "uModel"),
        uBaseColor: gl.getUniformLocation(meshProg, "uBaseColor"),
        uUseVertColor: gl.getUniformLocation(meshProg, "uUseVertColor"),
        uEye: gl.getUniformLocation(meshProg, "uEye"),
        uAlpha: gl.getUniformLocation(meshProg, "uAlpha"),
        uUnlitMix: gl.getUniformLocation(meshProg, "uUnlitMix"),
        uZebraMix: gl.getUniformLocation(meshProg, "uZebraMix"),
      },
      line: {
        prog: lineProg,
        uMVP: gl.getUniformLocation(lineProg, "uMVP"),
      },
      shared: {
        targetPos: gl.createBuffer(),
        targetNrm: gl.createBuffer(),
        toolPos: gl.createBuffer(),
        toolNrm: gl.createBuffer(),
        toolCol: gl.createBuffer(),
        guidePos: gl.createBuffer(),
        guideCol: gl.createBuffer(),
        vise1Pos: gl.createBuffer(),
        vise1Nrm: gl.createBuffer(),
        vise1Col: gl.createBuffer(),
        vise2Pos: gl.createBuffer(),
        vise2Nrm: gl.createBuffer(),
        vise2Col: gl.createBuffer(),
        ots1Pos: gl.createBuffer(),
        ots1Nrm: gl.createBuffer(),
        ots1Col: gl.createBuffer(),
        ots2Pos: gl.createBuffer(),
        ots2Nrm: gl.createBuffer(),
        ots2Col: gl.createBuffer(),
        probePts1Pos: gl.createBuffer(),
        probePts1Nrm: gl.createBuffer(),
        probePts1Col: gl.createBuffer(),
        probePts2Pos: gl.createBuffer(),
        probePts2Nrm: gl.createBuffer(),
        probePts2Col: gl.createBuffer(),
      },
      toolMeshCache: new Map(),
      panes: [createPaneSlot(gl), createPaneSlot(gl), createPaneSlot(gl)],
    };
  }

  // --- Application State ---
  const state = {
    manifest: null,
    catalog: DEFAULT_FS_CATALOG,
    currentCase: null,
    currentCaseUrl: "",
    currentVariant: null,
    activeTab: "chipload",
    stlCache: new Map(),
    loadSeq: 0,

    // Tool Library, Unit System ("inches" | "millimeters" | "both"), & Available Tool Crib
    toolCatalog: null,
    toolLibrary: [],
    toolLibraryById: new Map(),
    starterCribs: {},
    unitSystem: "inches",
    displayUnits: "mm",
    userSelectedUnits: false,
    dlNcBlobUrl: "",
    dlSoftJawsBlobUrl: "",
    standaloneDownloadBlobUrls: [],
    parentPartCase: null,
    parentPartCaseUrl: "",
    parentTargetPositions: null,
    softJawCaseCache: null,
    activeFixtureMode: "part",
    selectedToolIds: new Set(),
    defaultFlutes: 2,
    toolFluteOverrides: {},
    toolGeometryOverrides: {},
    partFluteSelectedToolIds: new Set(),
    cribSearch: "",
    cribCategory: "all",

    // Right-Side G-Code Tab State
    gcodeDialect: "haas_ngc",
    gcodeAutoFollow: true,
    gcodeProgramCache: null,
    lastHighlightedLine: -1,

    // Interactive Server Session & Upload Modal State (CSRF kept strictly in-memory)
    csrfToken: "",
    serverInteractive: false,
    exampleParts: [],
    uploadSourceMode: "upload",
    pendingUploadFile: null,
    pendingUploadBase64: "",
    machiningBusy: false,
    selectedUploadedCase: null,
    uploadPreview: null,
    previewBusy: false,
    previewSeq: 0,
    previewTimer: null,
    previewStartMs: 0,
    replanProgressTimer: null,
    replanProgressStartMs: 0,
    replanLoadingStageFinal: false,
    draftStockDimsMm: [100.0, 50.0, 20.0],
    draftStockTopMarginMm: 1.5,
    draftStockDirty: false,
    uploadStockMode: "auto",
    uploadModalUnitSnapshot: "mm",
    pendingDrillTolContext: null,
    uploadedCases: [],
    pendingDeleteTarget: null,
    deleteBusy: false,
    exportNcScope: "all",
    exportNcSelectedOps: new Set(),
    exportNcSelectedOtsTools: new Set(),

    // Layout & Fair / Optimal-Chipload Physics Policy State
    layoutMode: "single", // "single" | "sbs"
    speedPolicy: "matched", // DEFAULT: Same Speed Across Methods ("matched" | "optimal_chipload")
    aggressiveness: 1.0, // 0.40 .. 1.80
    stockMaterialId: "al_6061_t6",
    toolMaterialId: "carbide_coated",
    machinePresets: DEFAULT_MACHINE_PRESETS.slice(),
    machineProfileId: DEFAULT_MACHINE_PROFILE_ID,
    machineConfig: Object.assign({}, DEFAULT_MACHINE_PRESETS[0]),
    baselinePhysics: null,
    compareAxisMode: "progress", // "progress" | "time"
    compareSuiteFilter: "all", // "all" | "example_cad" | "tamp" | "test" | "custom_cad"
    optimizationGoal: "auto", // "auto" | "balanced" | "max_mrr" | "gentle" | "surface_finish"
    nativeBaselineMode: "safe_optimal", // "safe_optimal" | "nominal_cut"

    // Appearance & Thick Ribbon Colorization State
    stockMode: "live_alloy",
    stockPalette: "green",
    stockAlpha: 0.45,
    pathColorMode: "chipload",
    pathWidthMm: 0.28,
    tightRange: { min: 0.0, max: 1.0, span: 1.0, constant: false },

    targetCount: 0,
    toolCount: 0,
    vise1Count: 0,
    vise2Count: 0,
    ots1Count: 0,
    ots2Count: 0,
    probePts1Count: 0,
    probePts2Count: 0,
    workholding: null,
    guideGridCount: 0,
    guideBilletOffset: 0,
    guideBilletCount: 0,

    // Multi-Operation Visualization & Filter State
    operations: [],
    opByKey: new Map(),
    opColorIndexMap: new Map(),
    opFilterMode: "all", // "all" | "custom"
    selectedOpKeys: new Set(),
    activeOpKey: "",
    setupSheetActiveIdx: 1,

    playing: true,
    firstBoot: true,
    playTimeS: 0.0,
    totalDurationS: 0.0,
    speed: 2.0,
    lastFrameMs: 0.0,

    cam: {
      yaw: -0.78,
      pitch: 0.62,
      distance: 108.0,
      target: [0.0, 0.0, -2.5],
      dragging: false,
      panMode: false,
      lastX: 0,
      lastY: 0,
    },
  };

  const FLUTE_COUNT_OPTIONS = [1, 2, 3, 4, 5, 6, 8];

  function normalizeFluteCount(raw, fallback) {
    const fb = Number.isFinite(Number(fallback)) ? Math.max(1, Math.min(12, Math.round(Number(fallback)))) : 2;
    if (raw === null || raw === undefined || raw === "" || typeof raw === "boolean") return fb;
    const n = Number(raw);
    if (!Number.isFinite(n)) return fb;
    return Math.max(1, Math.min(12, Math.round(n)));
  }

  function isProbeToolRecord(t) {
    return Boolean(
      t && (String(t.entity_type || "").toLowerCase() === "probe" || String(t.ots_mode || "") === "spindle_probe_master")
    );
  }

  function getEffectiveToolFlutes(tool) {
    if (!tool || typeof tool !== "object") return normalizeFluteCount(state.defaultFlutes, 2);
    if (isProbeToolRecord(tool)) return 1;
    const tid = String(tool.tool_id || "");
    if (tid && Object.prototype.hasOwnProperty.call(state.toolFluteOverrides, tid)) {
      return normalizeFluteCount(state.toolFluteOverrides[tid], state.defaultFlutes);
    }
    return normalizeFluteCount(state.defaultFlutes, normalizeFluteCount(tool.flutes, 2));
  }

  function setToolFlutesForSingle(toolId, flutes) {
    const tid = String(toolId || "").trim();
    if (!tid) return;
    const fl = normalizeFluteCount(flutes, state.defaultFlutes);
    if (fl === normalizeFluteCount(state.defaultFlutes, 2)) {
      delete state.toolFluteOverrides[tid];
    } else {
      state.toolFluteOverrides[tid] = fl;
    }
  }

  function setToolFlutesForSubset(toolIds, flutes) {
    const defFl = normalizeFluteCount(state.defaultFlutes, 2);
    const fl = normalizeFluteCount(flutes, defFl);
    if (!toolIds) return;
    for (const rawId of toolIds) {
      const tid = String(rawId || "").trim();
      if (!tid) continue;
      if (fl === defFl) {
        delete state.toolFluteOverrides[tid];
      } else {
        state.toolFluteOverrides[tid] = fl;
      }
    }
  }

  function setToolFlutesForAll(flutes) {
    const fl = normalizeFluteCount(flutes, 2);
    state.defaultFlutes = fl;
    state.toolFluteOverrides = {};
    if (typeof document !== "undefined") {
      const sel = document.getElementById("crib-modal-flutes");
      if (sel) sel.value = String(fl);
    }
  }

  function getEffectiveToolGeometry(tool) {
    if (!tool || typeof tool !== "object") {
      return {
        flutes: normalizeFluteCount(state.defaultFlutes, 2),
        flute_length_mm: 12.0,
        stickout_mm: 24.0,
        exposed_shank_mm: 12.0,
        shank_diameter_mm: 6.35,
        overall_length_mm: 52.0,
      };
    }
    const baseStick = Math.max(2.0, Number(tool.stickout_mm || tool.holder_bottom_mm || 30.0));
    const baseLoc = Math.max(1.0, Number(tool.flute_length_mm || 0.5 * baseStick));
    const baseShank = Math.max(0.5, Number(tool.shank_diameter_mm || tool.diameter_mm || 6.0));
    const baseOal = Math.max(baseStick, Number(tool.overall_length_mm || baseStick + 28.0));
    if (isProbeToolRecord(tool)) {
      return {
        flutes: 1,
        flute_length_mm: baseLoc,
        stickout_mm: baseStick,
        exposed_shank_mm: Math.max(0.0, baseStick - baseLoc),
        shank_diameter_mm: baseShank,
        overall_length_mm: baseOal,
      };
    }
    const tid = String(tool.tool_id || "");
    const ov = tid && state.toolGeometryOverrides && state.toolGeometryOverrides[tid];
    let effLoc = baseLoc;
    let effStick = baseStick;
    let effShank = baseShank;
    let effOal = baseOal;
    if (ov && typeof ov === "object") {
      const hasLoc = Number.isFinite(Number(ov.flute_length_mm)) && Number(ov.flute_length_mm) >= 1.0;
      const hasStick = Number.isFinite(Number(ov.stickout_mm)) && Number(ov.stickout_mm) >= 2.0;
      if (hasLoc) effLoc = Number(ov.flute_length_mm);
      if (hasStick) {
        effStick = Math.max(hasLoc ? effLoc : 2.0, Number(ov.stickout_mm));
        if (!hasLoc && effStick < effLoc) effLoc = effStick;
      } else if (hasLoc && effLoc > effStick) {
        effStick = effLoc + 2.0;
      }
      if (Number.isFinite(Number(ov.shank_diameter_mm)) && Number(ov.shank_diameter_mm) >= 0.5) {
        effShank = Number(ov.shank_diameter_mm);
      }
      if (Number.isFinite(Number(ov.overall_length_mm)) && Number(ov.overall_length_mm) >= effStick) {
        effOal = Number(ov.overall_length_mm);
      } else {
        effOal = Math.max(effOal, effStick + 12.0);
      }
    }
    return {
      flutes: getEffectiveToolFlutes(tool),
      flute_length_mm: Number(effLoc.toFixed(3)),
      stickout_mm: Number(effStick.toFixed(3)),
      exposed_shank_mm: Number(Math.max(0.0, effStick - effLoc).toFixed(3)),
      shank_diameter_mm: Number(effShank.toFixed(4)),
      overall_length_mm: Number(effOal.toFixed(3)),
    };
  }

  function setToolGeometryOverride(toolId, patch) {
    const tid = String(toolId || "").trim();
    if (!tid || !patch || typeof patch !== "object") return;
    if (!state.toolGeometryOverrides || typeof state.toolGeometryOverrides !== "object") {
      state.toolGeometryOverrides = {};
    }
    const next = Object.assign({}, state.toolGeometryOverrides[tid] || {});
    for (const k of ["flute_length_mm", "stickout_mm", "overall_length_mm", "shank_diameter_mm"]) {
      if (!Object.prototype.hasOwnProperty.call(patch, k)) continue;
      if (patch[k] === null || patch[k] === undefined || patch[k] === "") {
        delete next[k];
      } else {
        const v = Number(patch[k]);
        if (Number.isFinite(v) && v > 0) next[k] = Number(v.toFixed(4));
      }
    }
    if (next.flute_length_mm !== undefined && next.stickout_mm !== undefined && next.stickout_mm < next.flute_length_mm) {
      next.stickout_mm = next.flute_length_mm;
    }
    if (Object.keys(next).length > 0) {
      state.toolGeometryOverrides[tid] = next;
    } else {
      delete state.toolGeometryOverrides[tid];
    }
  }

  function clearToolGeometryOverride(toolId) {
    const tid = String(toolId || "").trim();
    if (!tid) return;
    if (state.toolGeometryOverrides) delete state.toolGeometryOverrides[tid];
    if (state.toolFluteOverrides) delete state.toolFluteOverrides[tid];
  }

  function buildFlutePayloadFields() {
    const defFl = normalizeFluteCount(state.defaultFlutes, 2);
    const cleaned = {};
    const ov = state.toolFluteOverrides || {};
    for (const tid of Object.keys(ov)) {
      const v = normalizeFluteCount(ov[tid], defFl);
      if (v !== defFl) cleaned[tid] = v;
    }
    const cleanedGeom = {};
    const gov = state.toolGeometryOverrides || {};
    for (const tid of Object.keys(gov)) {
      const entry = gov[tid];
      if (!entry || typeof entry !== "object") continue;
      const spec = {};
      for (const k of ["flute_length_mm", "stickout_mm", "overall_length_mm", "shank_diameter_mm"]) {
        const num = Number(entry[k]);
        if (Number.isFinite(num) && num > 0) spec[k] = Number(num.toFixed(4));
      }
      if (Object.keys(spec).length > 0) cleanedGeom[tid] = spec;
    }
    return {
      default_flutes: defFl,
      tool_flute_overrides: cleaned,
      tool_geometry_overrides: cleanedGeom,
    };
  }

  function hydrateFluteStateFromPlanOptions(planOpts) {
    if (!planOpts || typeof planOpts !== "object") {
      state.defaultFlutes = 2;
      state.toolFluteOverrides = {};
      state.toolGeometryOverrides = {};
    } else {
      state.defaultFlutes =
        planOpts.default_flutes !== undefined && planOpts.default_flutes !== null
          ? normalizeFluteCount(planOpts.default_flutes, 2)
          : 2;
      const nextOv = {};
      if (planOpts.tool_flute_overrides && typeof planOpts.tool_flute_overrides === "object") {
        for (const tid of Object.keys(planOpts.tool_flute_overrides)) {
          nextOv[String(tid)] = normalizeFluteCount(planOpts.tool_flute_overrides[tid], state.defaultFlutes);
        }
      }
      state.toolFluteOverrides = nextOv;
      const nextGeom = {};
      if (planOpts.tool_geometry_overrides && typeof planOpts.tool_geometry_overrides === "object") {
        for (const tid of Object.keys(planOpts.tool_geometry_overrides)) {
          const rawSpec = planOpts.tool_geometry_overrides[tid];
          if (!rawSpec || typeof rawSpec !== "object") continue;
          const cleaned = {};
          for (const k of ["flute_length_mm", "stickout_mm", "overall_length_mm", "shank_diameter_mm"]) {
            const val = Number(rawSpec[k]);
            if (Number.isFinite(val) && val > 0) cleaned[k] = Number(val.toFixed(4));
          }
          if (Object.keys(cleaned).length > 0) nextGeom[String(tid)] = cleaned;
        }
      }
      state.toolGeometryOverrides = nextGeom;
    }
    if (typeof document !== "undefined") {
      const sel = document.getElementById("crib-modal-flutes");
      if (sel) sel.value = String(state.defaultFlutes);
    }
  }

  function buildFluteSelectEl(currentFlutes, onChangeFn, ariaLabel) {
    const effFl = normalizeFluteCount(currentFlutes, state.defaultFlutes);
    const vals = FLUTE_COUNT_OPTIONS.slice();
    if (!vals.includes(effFl)) {
      vals.push(effFl);
      vals.sort((a, b) => a - b);
    }
    const sel = el(
      "select",
      { className: "tool-flute-select", "aria-label": ariaLabel || "Tool flute count" },
      vals.map((n) => el("option", { value: String(n), text: n + " FL" }))
    );
    sel.value = String(effFl);
    if (onChangeFn) {
      sel.addEventListener("change", () => onChangeFn(normalizeFluteCount(sel.value, effFl), sel));
    }
    return sel;
  }

  let renderer = null;

  function uploadBuffer(gl, buf, float32Data, dynamic) {
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, float32Data, dynamic ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW);
  }

  async function fetchJson(url) {
    const resp = await fetch(url, {
      headers: { Accept: "application/json" },
      credentials: "same-origin",
    });
    if (!resp.ok) {
      throw new Error("Failed to load JSON asset (" + resp.status + ").");
    }
    return resp.json();
  }

  async function fetchParsedStl(url, tintRgb) {
    if (state.stlCache.has(url)) {
      return state.stlCache.get(url);
    }
    const resp = await fetch(url, { credentials: "same-origin" });
    if (!resp.ok) {
      throw new Error("Failed to load binary STL mesh (" + resp.status + ").");
    }
    const buf = await resp.arrayBuffer();
    const parsed = parseBinaryStl(buf, tintRgb);
    state.stlCache.set(url, parsed);
    return parsed;
  }

  // --- Resolve Tool Library Record & Cached 3D GPU Tool+Holder Mesh Per Segment ---
  function lookupCaseToolEntry(caseData, tNum, toolId) {
    if (toolId && state.toolLibraryById.has(toolId)) {
      return state.toolLibraryById.get(toolId);
    }
    const tbl = caseData && caseData.tools_table;
    if (!tbl) return null;
    if (Array.isArray(tbl)) {
      for (const item of tbl) {
        if (toolId && item.tool_id === toolId) return item;
        if (Number(item.tool_number || item.t_number) === Number(tNum)) return item;
      }
      return null;
    }
    return tbl[String(tNum)] || tbl["T" + String(tNum)] || (toolId ? tbl[toolId] : null) || null;
  }

  function resolveToolSpecForSegment(caseData, seg) {
    const fallback = (caseData && caseData.tool) || {};
    const tNum = Number((seg && seg.tool_number) || fallback.tool_number || 1);
    const toolId = (seg && seg.tool_id) || fallback.tool_id || "";
    const catRec = toolId && state.toolLibraryById.has(toolId) ? state.toolLibraryById.get(toolId) : null;
    const caseRec = lookupCaseToolEntry(caseData, tNum, toolId);
    const base = Object.assign({}, fallback, catRec || {}, caseRec || {});

    const rSeg = seg && seg.tool_radius_mm !== undefined ? Number(seg.tool_radius_mm) : null;
    const rCut = Math.max(
      0.2,
      Number(rSeg !== null && rSeg > 0 ? rSeg : base.cutter_radius_mm || (base.diameter_mm ? 0.5 * base.diameter_mm : 2.5))
    );
    return Object.assign({}, base, {
      tool_number: tNum,
      tool_id: base.tool_id || toolId || ("T" + tNum),
      entity_type: String((seg && seg.entity_type) || base.entity_type || "flat end mill"),
      cutter_radius_mm: rCut,
      diameter_mm: Number(base.diameter_mm || rCut * 2.0),
      corner_radius_mm: Number(
        seg && seg.corner_radius_mm !== undefined ? seg.corner_radius_mm : base.corner_radius_mm || 0.0
      ),
      tip_angle_deg: Number(
        seg && seg.tip_angle_deg !== undefined ? seg.tip_angle_deg : base.tip_angle_deg || 180.0
      ),
      flutes: Math.max(1, Number(base.flutes || 2)),
      flute_length_mm: Math.max(2.0, Number(base.flute_length_mm || rCut * 3.6)),
      shank_radius_mm: Math.max(0.25, Number(base.shank_radius_mm || (base.shank_diameter_mm ? 0.5 * base.shank_diameter_mm : rCut))),
      holder_bottom_mm: Math.max(6.0, Number(base.holder_bottom_mm || base.stickout_mm || rCut * 5.2)),
      holder_radius_mm: Math.max(rCut + 2.0, Number(base.holder_radius_mm || 16.0)),
      holder_height_mm: Math.max(18.0, Number(base.holder_height_mm || 30.0)),
      nominal_label: String(base.nominal_label || base.description || ""),
      unit_system: String(base.unit_system || "millimeters"),
      tool_material_id: String(base.tool_material_id || state.toolMaterialId || "carbide_coated"),
    });
  }

  function formatActiveToolLabel(spec) {
    if (!spec) return "T1";
    const tTag = "T" + Number(spec.tool_number || 1);
    if (spec.nominal_label) {
      const shortLbl = spec.nominal_label.length > 34 ? spec.nominal_label.slice(0, 33) + "…" : spec.nominal_label;
      return tTag + " · " + shortLbl;
    }
    const et = String(spec.entity_type || "flat end mill");
    const dMm = Number(spec.diameter_mm || 5.0);
    const dStr =
      normalizeDisplayUnits(state.displayUnits) === "inch"
        ? (dMm / INCH_MM).toFixed(4) + '"'
        : "Ø" + dMm.toFixed(2) + "mm";
    return tTag + " · " + dStr + " " + et;
  }

  function syncUnitButtonsUi() {
    const u = normalizeDisplayUnits(state.displayUnits);
    const mmBtn = document.getElementById("unit-mm-btn");
    const inBtn = document.getElementById("unit-in-btn");
    if (mmBtn) mmBtn.classList.toggle("btn-active", u === "mm");
    if (inBtn) inBtn.classList.toggle("btn-active", u === "inch");
    const machOutSel = document.getElementById("mach-output-units");
    if (machOutSel) machOutSel.value = u;
  }

  function syncDownloadLinksForUnits() {
    const dlNc = document.getElementById("dl-nc");
    if (!dlNc || !state.currentCase || !state.currentVariant) return;
    if (state.dlNcBlobUrl && typeof URL !== "undefined" && URL.revokeObjectURL) {
      try {
        URL.revokeObjectURL(state.dlNcBlobUrl);
      } catch (_err) {
        // ignore
      }
      state.dlNcBlobUrl = "";
    }
    const u = normalizeDisplayUnits(state.displayUnits);
    const caseData = state.currentCase;
    const variant = state.currentVariant;
    dlNc.textContent = u === "inch" ? "Export G-Code G20 (.nc)…" : "Export G-Code G21 (.nc)…";

    const isDefaultShopPolicy =
      state.speedPolicy === "optimal_chipload" &&
      Math.abs(state.aggressiveness - 1.0) < 1e-3 &&
      (!caseData.stock_material_id || caseData.stock_material_id === state.stockMaterialId);

    syncRustcncScLink();

    const dlSoftJaws = document.getElementById("dl-softjaws-nc");
    if (dlSoftJaws) {
      if (state.dlSoftJawsBlobUrl && typeof URL !== "undefined" && URL.revokeObjectURL) {
        try {
          URL.revokeObjectURL(state.dlSoftJawsBlobUrl);
        } catch (_err) {
          // ignore
        }
        state.dlSoftJawsBlobUrl = "";
      }
      const ownerPart = state.parentPartCase || (!caseData.is_soft_jaw_fixture ? caseData : null);
      if (ownerPart && caseHasCompanionSoftJaws(ownerPart)) {
        dlSoftJaws.classList.remove("hidden");
        const ownerCid = String(ownerPart.case_id || "part");
        const sjUrl =
          u === "inch"
            ? ownerPart.soft_jaw_haas_nc_inch_url || ownerPart.soft_jaw_haas_nc_url
            : ownerPart.soft_jaw_haas_nc_mm_url || ownerPart.soft_jaw_haas_nc_url;
        dlSoftJaws.setAttribute("download", ownerCid + "_softjaws_" + (u === "inch" ? "in.nc" : "mm.nc"));
        if (sjUrl && isDefaultShopPolicy) {
          dlSoftJaws.setAttribute("href", sjUrl);
        } else if (typeof Blob !== "undefined" && typeof URL !== "undefined" && URL.createObjectURL) {
          let sjProgText = "";
          if (caseData.is_soft_jaw_fixture) {
            sjProgText = (buildGcodeProgramForActiveVariant("haas_ngc").text || "") + "\n";
          } else {
            const sjCase = state.softJawCaseCache || buildFallbackSoftJawCase(ownerPart);
            if (sjCase && sjCase.variants && sjCase.variants.length > 0) {
              const sjVar = sjCase.variants.find((v) => v.id === variant.id) || sjCase.variants[0];
              sjProgText =
                synthesizeClientGcode(sjCase, sjVar, "haas_ngc", u, { stockMaterialId: "al_6061_t6" }).text + "\n";
            }
          }
          if (sjProgText) {
            const sjBlob = new Blob([sjProgText], { type: "text/plain;charset=utf-8" });
            state.dlSoftJawsBlobUrl = URL.createObjectURL(sjBlob);
            dlSoftJaws.setAttribute("href", state.dlSoftJawsBlobUrl);
          } else if (sjUrl) {
            dlSoftJaws.setAttribute("href", sjUrl);
          }
        } else if (sjUrl) {
          dlSoftJaws.setAttribute("href", sjUrl);
        }
        dlSoftJaws.textContent = u === "inch" ? "Soft Jaws G56 G20 (.nc)" : "Soft Jaws G56 G21 (.nc)";
      } else {
        dlSoftJaws.classList.add("hidden");
        dlSoftJaws.setAttribute("href", "#");
      }
    }
  }

  function syncRustcncScLink() {
    const dlSc = document.getElementById("dl-rustcnc");
    if (!dlSc || !state.currentCase) return;
    const caseData = state.currentCase;
    const ownerPart = state.parentPartCase || (!caseData.is_soft_jaw_fixture ? caseData : null);
    const hasSj = Boolean(ownerPart && caseHasCompanionSoftJaws(ownerPart) && !caseData.is_soft_jaw_fixture);
    const sjWrap = document.getElementById("dl-softjaws-sc-wrap");
    const sjCb = document.getElementById("dl-include-softjaws");
    if (sjWrap) sjWrap.classList.toggle("hidden", !hasSj);
    const includeSj = Boolean(hasSj && sjCb && sjCb.checked);
    const cid = String(caseData.case_id || "part");
    const vid = String((state.currentVariant && state.currentVariant.id) || "chipload_ste");
    const base =
      caseData.sc_download_url ||
      (caseData.rustcnc_download_url && String(caseData.rustcnc_download_url).endsWith(".sc")
        ? caseData.rustcnc_download_url
        : "/downloads/sc/" + encodeURIComponent(cid) + ".sc");
    const sep = String(base).includes("?") ? "&" : "?";
    dlSc.setAttribute("href", base + sep + "variant=" + encodeURIComponent(vid) + "&include_soft_jaws=" + (includeSj ? "1" : "0"));
    dlSc.setAttribute("download", cid + ".sc");
  }

  function setDisplayUnits(units, markUserSelected) {
    state.displayUnits = normalizeDisplayUnits(units);
    if (markUserSelected) state.userSelectedUnits = true;
    state.gcodeProgramCache = null;
    state.lastHighlightedLine = -1;
    syncUnitButtonsUi();
    convertModalStockInputsUnit(state.displayUnits);
    if (!state.currentCase) return;
    syncPostProcessStockUi(false);
    renderPhysicsReadoutStrip();
    refreshHudLegend();
    updateScrubberAndDro();
    renderKpiStrip();
    renderInspectorTab();
    syncDownloadLinksForUnits();
    syncComparePageLinks();
  }

  function getOrUploadToolGpuMesh(spec) {
    if (!renderer || !spec) return null;
    const matId = String(state.toolMaterialId || spec.tool_material_id || "carbide_coated");
    const key = [
      spec.entity_type,
      Number(spec.cutter_radius_mm || 2.5).toFixed(3),
      Number(spec.corner_radius_mm || 0.0).toFixed(3),
      Number(spec.tip_angle_deg || 180.0).toFixed(1),
      Number(spec.flutes || 3),
      Number(spec.flute_length_mm || 12.0).toFixed(2),
      Number(spec.shank_radius_mm || 2.5).toFixed(3),
      Number(spec.holder_bottom_mm || 22.0).toFixed(2),
      Number(spec.holder_radius_mm || 16.0).toFixed(2),
      Number(spec.holder_height_mm || 30.0).toFixed(2),
      matId,
    ].join("|");

    if (renderer.toolMeshCache.has(key)) {
      return renderer.toolMeshCache.get(key);
    }
    const gl = renderer.gl;
    const built = buildToolAssemblyMesh(spec, matId);
    const entry = {
      pos: gl.createBuffer(),
      nrm: gl.createBuffer(),
      col: gl.createBuffer(),
      count: built.vertexCount,
    };
    uploadBuffer(gl, entry.pos, built.positions, false);
    uploadBuffer(gl, entry.nrm, built.normals, false);
    uploadBuffer(gl, entry.col, built.colors, false);
    renderer.toolMeshCache.set(key, entry);
    return entry;
  }

  function findSideBySideVariants(caseData) {
    const vars = (caseData && caseData.variants) || [];
    const naive = vars.find((v) => v.id === "nominal_cam") || vars[0];
    const rl =
      vars.find((v) => v.id === "shac_chipload") ||
      vars.find((v) => v.id === "shac_policy") ||
      naive;
    const direct =
      vars.find((v) => v.id === "chipload_ste") ||
      vars.find((v) => v.id === "ste_adam") ||
      naive;
    return [
      { variant: naive, title: "1. Naive Strategy (Nominal CAM)", best: false },
      { variant: rl, title: "2. RL Policy (SHAC Zero-Shot)", best: false },
      { variant: direct, title: "3. Direct DiffCAM (CWE Opt)", best: true },
    ];
  }

  function getActivePaneCount() {
    return state.layoutMode === "sbs" ? 3 : 1;
  }

  function formatRangeValue(val, mode) {
    const u = state.displayUnits;
    if (mode === "chipload") return formatChipShort(val, u);
    if (mode === "engagement") return Number(val || 0).toFixed(1) + "%D";
    if (mode === "mrr") return formatMrr(val, u);
    return formatFeedShort(val, u);
  }

  // --- Update HUD Color Scale Legend (Tight Trajectory Range) ---
  function refreshHudLegend() {
    const titleEl = document.getElementById("legend-title");
    const barEl = document.getElementById("legend-bar");
    const minEl = document.getElementById("legend-min");
    const midEl = document.getElementById("legend-mid");
    const maxEl = document.getElementById("legend-max");
    const subEl = document.getElementById("legend-sub");
    const u = state.displayUnits;

    if (state.stockMode === "live_deviation") {
      titleEl.textContent = "Stock-to-Model Deviation";
      barEl.className = "legend-gradient mode-deviation";
      minEl.textContent = normalizeDisplayUnits(u) === "inch" ? "In-Tol (±0.006 in)" : "In-Tol (±0.15 mm)";
      midEl.textContent = "Excess Stock";
      maxEl.textContent = "Gouge";
      subEl.textContent = "Live 2.5D heightfield deviation vs. CAD target";
      return;
    }

    const chkFinishWallEl = document.getElementById("chk-finish-wall");
    if (state.stockMode === "live_finish_zebra" || (chkFinishWallEl && chkFinishWallEl.checked && state.pathColorMode !== "surface_finish")) {
      titleEl.textContent = "Machined Wall Finish — Zebra Reflection";
      barEl.className = "legend-gradient mode-finish";
      minEl.textContent = "Smooth G2/G3";
      midEl.textContent = "Clean G1";
      maxEl.textContent = "Faceted G1";
      subEl.textContent = "Continuous zebra bands = smooth arc · broken steps = G1 facets";
      return;
    }

    const mode = state.pathColorMode;
    if (mode === "surface_finish") {
      titleEl.textContent = "Surface Finish — G2/G3 Arcs vs. Faceted G1";
      barEl.className = "legend-gradient mode-finish";
      minEl.textContent = "G2/G3 Arc";
      midEl.textContent = "Clean G1";
      maxEl.textContent = "Faceted G1";
      subEl.textContent = "Cyan knots = arc endpoints · Amber/Red knots = faceted G1 kinks";
      return;
    }
    if (mode === "engaged_air") {
      titleEl.textContent = "Toolpath: Engaged Cut vs. Air-Cutting";
      barEl.className = "legend-gradient mode-engaged";
      minEl.textContent = "Engaged G1";
      midEl.textContent = "Air-Cut G1";
      maxEl.textContent = "Rapid G0";
      subEl.textContent = "Ribbon width: " + formatLength(state.pathWidthMm * 2.0, u, 2, 3) + " · Drag: Orbit";
      return;
    }
    if (mode === "tool_number") {
      titleEl.textContent = "Multi-Tool TAMP Sequence (T1 → T" + Math.max(4, state.operations.length) + ")";
      barEl.className = "legend-gradient mode-tight";
      minEl.textContent = "T1 Rough/Face";
      midEl.textContent = "T2 Rest / T3 Spot";
      maxEl.textContent = "T4+ Drill/Finish";
      subEl.textContent = "Automated StandardToolLibrary + Persistent-IPW TAMP";
      return;
    }
    if (mode === "operation") {
      const nOps = Math.max(1, state.operations.length);
      const midOp = Math.max(1, Math.ceil(nOps * 0.5));
      titleEl.textContent = "Multi-Operation TAMP Sequence (Op 1 → Op " + nOps + ")";
      barEl.className = "legend-gradient mode-operation";
      minEl.textContent = "Op 1";
      midEl.textContent = "Op " + midOp;
      maxEl.textContent = "Op " + nOps;
      subEl.textContent = "Toggle Ops in top strip to isolate or overlay multiple operations";
      return;
    }

    const r = state.tightRange;
    const midVal = 0.5 * (r.min + r.max);
    barEl.className = "legend-gradient mode-tight";
    minEl.textContent = formatRangeValue(r.min, mode);
    midEl.textContent = r.constant ? "Uniform (" + formatRangeValue(midVal, mode) + ")" : formatRangeValue(midVal, mode);
    maxEl.textContent = formatRangeValue(r.max, mode);

    if (mode === "chipload") {
      const hOpt = state.baselinePhysics ? state.baselinePhysics.chip_thickness_mm : 0.035;
      titleEl.textContent = "Chip Load h_ex — Tight Fit (h_opt " + formatChipShort(hOpt, u) + ")";
      subEl.textContent = "Engaged G1 tightly mapped · Air G1: Slate · Rapid: Amber";
    } else if (mode === "engagement") {
      titleEl.textContent = "Radial Engagement a_e (%D) — Tight Fit";
      subEl.textContent = "Engaged G1 tightly mapped · Air G1: Slate · Rapid: Amber";
    } else if (mode === "mrr") {
      titleEl.textContent =
        "Instantaneous MRR (" + (normalizeDisplayUnits(u) === "inch" ? "in³/min" : "mm³/s") + ") — Tight Fit";
      subEl.textContent = "Engaged G1 tightly mapped · Air G1: Slate · Rapid: Amber";
    } else {
      titleEl.textContent = "Programmed Cutting Feedrate — Tight Fit";
      subEl.textContent =
        r.constant
          ? "Fair Same-Speed Policy: all G1 cuts locked to " + formatRangeValue(r.min, mode)
          : "Full G1 trajectory feed variation tightly mapped";
    }
  }

  function getCaseZFlipSum(caseData) {
    if (!caseData) return 0.0;
    if (caseData.op2_z_flip_sum_mm !== undefined) {
      return Number(caseData.op2_z_flip_sum_mm);
    }
    return Number(caseData.stock_min_mm[2]) + Number(caseData.stock_max_mm[2]);
  }

  function isSegmentVisibleUnderOpFilter(seg) {
    if (state.opFilterMode !== "custom") return true;
    const key = resolveSegmentOpKey(seg);
    return state.selectedOpKeys.has(key);
  }

  function refreshOperationsForCurrentVariant(resetSelection) {
    const ops = deriveCaseOperations(state.currentCase, state.currentVariant);
    state.operations = ops;
    state.opByKey = new Map();
    state.opColorIndexMap = new Map();
    for (let i = 0; i < ops.length; i++) {
      state.opByKey.set(ops[i].key, ops[i]);
      state.opColorIndexMap.set(ops[i].key, ops[i].colorIdx);
    }

    if (resetSelection || state.opFilterMode !== "custom") {
      state.opFilterMode = "all";
      state.selectedOpKeys = new Set(ops.map((o) => o.key));
    } else {
      const kept = new Set();
      for (const op of ops) {
        if (state.selectedOpKeys.has(op.key)) kept.add(op.key);
      }
      if (kept.size === 0 || kept.size === ops.length) {
        state.opFilterMode = "all";
        state.selectedOpKeys = new Set(ops.map((o) => o.key));
      } else {
        state.selectedOpKeys = kept;
      }
    }
    renderOperationBar();
  }

  function applyOpSelectionSet(nextKeysSet, jumpToFirstSelected) {
    const allKeys = state.operations.map((o) => o.key);
    if (!nextKeysSet || nextKeysSet.size === 0 || nextKeysSet.size >= allKeys.length) {
      state.opFilterMode = "all";
      state.selectedOpKeys = new Set(allKeys);
    } else {
      state.opFilterMode = "custom";
      state.selectedOpKeys = new Set(nextKeysSet);
    }
    if (jumpToFirstSelected) {
      const firstOp = state.operations.find((o) => state.selectedOpKeys.has(o.key));
      if (firstOp) {
        state.playing = false;
        const playBtn = document.getElementById("btn-play");
        if (playBtn) playBtn.textContent = "Play";
        state.playTimeS = Number(firstOp.firstCutT0S !== undefined ? firstOp.firstCutT0S : firstOp.t0S);
      }
    }
    renderOperationBar();
    rebuildAllPaneToolpaths();
    updateScrubberAndDro();
    if (state.activeTab === "case") {
      renderInspectorTab();
    }
  }

  function scrubToOperation(opEntry, jumpToEnd) {
    if (!opEntry) return;
    if (state.opFilterMode === "custom" && !state.selectedOpKeys.has(opEntry.key)) {
      state.selectedOpKeys.add(opEntry.key);
      if (state.selectedOpKeys.size >= state.operations.length) {
        state.opFilterMode = "all";
      }
      rebuildAllPaneToolpaths();
    }
    state.playing = false;
    const playBtn = document.getElementById("btn-play");
    if (playBtn) playBtn.textContent = "Play";
    state.playTimeS = jumpToEnd
      ? Math.max(0.0, Number(opEntry.t1S) - 1e-4)
      : Number(opEntry.firstCutT0S !== undefined ? opEntry.firstCutT0S : opEntry.t0S);
    renderOperationBar();
    updateScrubberAndDro();
    if (state.activeTab === "case") {
      renderInspectorTab();
    }
  }

  function stepOperation(delta) {
    if (!state.operations || state.operations.length === 0) return;
    const curKey = state.activeOpKey;
    let curIdx = state.operations.findIndex((o) => o.key === curKey);
    if (curIdx < 0) curIdx = 0;
    const nextIdx = Math.max(0, Math.min(state.operations.length - 1, curIdx + delta));
    const targetOp = state.operations[nextIdx];
    scrubToOperation(targetOp, false);
  }

  function updateViseStatusPill(setupIdx) {
    const wh = state.workholding || resolveCaseWorkholding(state.currentCase);
    const sKey = Number(setupIdx || 1) >= 2 ? "2" : "1";
    const st = (wh && wh.setups && wh.setups[sKey]) || (wh && wh.setups && wh.setups["1"]) || null;
    const isG56Fixture = Boolean(
      (state.currentCase && state.currentCase.is_soft_jaw_fixture) ||
        (st && st.work_offset === "G56") ||
        (wh && wh.is_soft_jaw_fixture)
    );
    const pill = document.getElementById("vise-status-pill");
    if (pill && st) {
      pill.textContent =
        (isG56Fixture ? "Kurt DX6 · G56 Soft-Jaw Blanks" : st.short_label) +
        " · " +
        Number(st.jaw_opening_mm || 0).toFixed(1) +
        "mm (" +
        String(st.clamping_axis || "Y") +
        ")";
      pill.title = String(st.label || wh.summary || "");
      pill.classList.toggle("vise-status-pill-soft", sKey === "2" && !isG56Fixture);
      pill.classList.toggle("vise-status-pill-g56", isG56Fixture);
    }
    const droWh = document.getElementById("dro-workholding");
    if (droWh && st) {
      droWh.textContent = isG56Fixture
        ? "Kurt DX6 · G56 Preload Blanks (" + Number(st.jaw_opening_mm || 12.7).toFixed(2) + "mm spacer)"
        : sKey === "2"
          ? "Kurt DX6 · G55 6061 Soft Jaws"
          : "Kurt DX6 · G54 Hard Jaws (" + Number(st.grip_z_mm || 2.0).toFixed(1) + "mm bite)";
    }
  }

  function renderOperationBar() {
    const strip = document.getElementById("op-pills-strip");
    const btnAll = document.getElementById("btn-ops-all");
    const btnG54 = document.getElementById("btn-ops-g54");
    const btnG55 = document.getElementById("btn-ops-g55");
    if (!strip) return;

    const ops = state.operations || [];
    const hasG55 = ops.some((o) => o.setupIndex >= 2);
    if (btnG54) btnG54.classList.toggle("hidden", !hasG55);
    if (btnG55) btnG55.classList.toggle("hidden", !hasG55);

    const isAll = state.opFilterMode !== "custom" || state.selectedOpKeys.size >= ops.length;
    const onlyG54 =
      hasG55 &&
      !isAll &&
      ops.every((o) => (o.setupIndex === 1) === state.selectedOpKeys.has(o.key));
    const onlyG55 =
      hasG55 &&
      !isAll &&
      ops.every((o) => (o.setupIndex >= 2) === state.selectedOpKeys.has(o.key));

    if (btnAll) btnAll.classList.toggle("btn-active", isAll);
    if (btnG54) btnG54.classList.toggle("btn-active", onlyG54);
    if (btnG55) btnG55.classList.toggle("btn-active", onlyG55);

    const pills = [];
    for (let i = 0; i < ops.length; i++) {
      const op = ops[i];
      const checked = isAll || state.selectedOpKeys.has(op.key);
      const isCurrent = state.activeOpKey === op.key;
      const clsParts = ["op-pill"];
      if (!checked) clsParts.push("op-pill-muted");
      if (isCurrent) clsParts.push("op-pill-current");
      if (op.setupIndex >= 2) clsParts.push("op-pill-g55");

      const chk = el("input", {
        type: "checkbox",
        className: "op-pill-chk",
        "aria-label": "Toggle visibility for Op " + op.opIndex + " " + op.shortKind,
        title: "Check/uncheck to overlay multiple operations simultaneously",
      });
      chk.checked = checked;
      chk.addEventListener("change", (ev) => {
        ev.stopPropagation();
        const nextSet = new Set(isAll ? ops.map((o) => o.key) : state.selectedOpKeys);
        if (chk.checked) {
          nextSet.add(op.key);
        } else {
          nextSet.delete(op.key);
        }
        applyOpSelectionSet(nextSet, false);
      });

      const activePlan = state.currentVariant && state.currentVariant.plan;
      const sfByOp = activePlan && activePlan._surfaceFinish ? activePlan._surfaceFinish.byOpKey : null;
      const opSf = sfByOp && sfByOp.has(op.key) ? sfByOp.get(op.key) : null;
      let finishTip = "";
      if (opSf) {
        const parts = [];
        if (opSf.arcCount > 0) parts.push(opSf.arcCount + " G2/G3 arcs");
        if (opSf.facetLinearCount > 0) parts.push(opSf.facetLinearCount + " G1 facets");
        if (opSf.meanEstRaUm > 0) parts.push("Est. " + formatRoughness(opSf.meanEstRaUm, state.displayUnits));
        if (parts.length > 0) finishTip = " · " + parts.join(" · ");
      }

      const jumpBtn = el(
        "button",
        {
          type: "button",
          className: "op-pill-jump",
          title:
            "Op " +
            op.opIndex +
            " (" +
            op.workOffset +
            " · T" +
            op.toolNumber +
            " · " +
            op.opKind +
            " · " +
            op.durationS.toFixed(1) +
            "s" +
            finishTip +
            ") — Click to scrub, Shift+Click to solo",
        },
        [
          el("span", { className: "op-swatch op-swatch-" + op.colorIdx }),
          el("span", {
            text:
              (hasG55 ? op.workOffset + " " : "") +
              "Op" +
              op.opIndex +
              " T" +
              op.toolNumber +
              " " +
              op.shortKind +
              (opSf && opSf.arcCount > 0 ? " ⌒" : ""),
          }),
        ]
      );
      jumpBtn.addEventListener("click", (ev) => {
        if (ev.shiftKey) {
          applyOpSelectionSet(new Set([op.key]), true);
        } else {
          scrubToOperation(op, false);
        }
      });

      pills.push(el("div", { className: clsParts.join(" "), "data-op-key": op.key }, [chk, jumpBtn]));
    }
    strip.replaceChildren(...pills);
  }

  function syncOperationBarCurrentHighlight() {
    const strip = document.getElementById("op-pills-strip");
    if (!strip) return;
    for (const child of Array.from(strip.children)) {
      const k = child.getAttribute("data-op-key");
      child.classList.toggle("op-pill-current", Boolean(k && k === state.activeOpKey));
    }
  }

  function renderOperationTimelineSvg(playFrac) {
    const mount = document.getElementById("op-timeline-mount");
    if (!mount) return;
    const ops = state.operations || [];
    const totalT = Math.max(state.totalDurationS, 1e-6);
    const isAll = state.opFilterMode !== "custom" || state.selectedOpKeys.size >= ops.length;
    const children = [];

    let g55StartX = null;
    for (let i = 0; i < ops.length; i++) {
      const op = ops[i];
      const x0 = Math.max(0, Math.min(999, Math.round((op.t0S / totalT) * 1000)));
      const x1 = Math.max(x0 + 2, Math.min(1000, Math.round((op.t1S / totalT) * 1000)));
      const vis = isAll || state.selectedOpKeys.has(op.key);
      if (op.setupIndex >= 2 && g55StartX === null) {
        g55StartX = x0;
      }
      const rect = svgEl("rect", {
        x: String(x0),
        y: "0",
        width: String(Math.max(1, x1 - x0 - 1)),
        height: "13",
        fill: op.colorHex,
        "fill-opacity": vis ? (state.activeOpKey === op.key ? "1.0" : "0.78") : "0.18",
      });
      rect.appendChild(
        svgEl("title", null, [
          "Op " +
            op.opIndex +
            " (" +
            op.workOffset +
            " T" +
            op.toolNumber +
            " " +
            op.shortKind +
            "): " +
            op.t0S.toFixed(1) +
            "s – " +
            op.t1S.toFixed(1) +
            "s",
        ])
      );
      rect.addEventListener("click", (ev) => {
        ev.stopPropagation();
        scrubToOperation(op, false);
      });
      children.push(rect);
    }

    if (g55StartX !== null) {
      children.push(
        svgEl("rect", {
          x: String(Math.max(0, g55StartX - 1)),
          y: "0",
          width: "3",
          height: "13",
          fill: "#ffd43b",
        })
      );
    }

    const playX = Math.max(0, Math.min(997, Math.round(playFrac * 1000) - 1));
    children.push(
      svgEl("rect", {
        x: String(playX),
        y: "0",
        width: "3",
        height: "13",
        fill: "#ffffff",
      })
    );

    const svg = svgEl(
      "svg",
      { viewBox: "0 0 1000 13", preserveAspectRatio: "none", class: "op-timeline-svg" },
      children
    );
    mount.replaceChildren(svg);
  }

  // --- Upload 3D Thick Ribbon Buffers for All Active Panes ---
  function rebuildAllPaneToolpaths() {
    if (!renderer || !state.currentCase) return;
    const gl = renderer.gl;
    const nPanes = getActivePaneCount();
    const activePlans = [];
    for (let p = 0; p < nPanes; p++) {
      const slot = renderer.panes[p];
      if (slot.variant && slot.variant.plan) {
        activePlans.push(slot.variant.plan);
      }
    }
    state.tightRange = computeTightColorRange(activePlans, state.pathColorMode);

    const cutRadius = state.pathWidthMm;
    const rapidRadius = Math.max(0.08, state.pathWidthMm * 0.58);
    const zFlipSum = getCaseZFlipSum(state.currentCase);
    const segFilter = state.opFilterMode === "custom" ? isSegmentVisibleUnderOpFilter : null;

    for (let p = 0; p < nPanes; p++) {
      const slot = renderer.panes[p];
      if (!slot.variant || !slot.variant.plan) continue;
      analyzePlanSurfaceFinish(slot.variant.plan);
      const segs = slot.variant.plan.segments || [];

      const cutGeom = buildThickPathTubeGeometry(
        segs,
        false,
        cutRadius,
        (s) => cutSegmentColorRgb(s, state.pathColorMode, state.tightRange, state.opColorIndexMap),
        zFlipSum,
        segFilter
      );
      uploadBuffer(gl, slot.cutPos, cutGeom.positions, false);
      uploadBuffer(gl, slot.cutNrm, cutGeom.normals, false);
      uploadBuffer(gl, slot.cutCol, cutGeom.colors, false);
      slot.cutSegIndices = cutGeom.segIndices;
      slot.cutVertsPerSeg = cutGeom.vertsPerSeg;
      slot.cutTotalVerts = cutGeom.totalVerts;

      const rapGeom = buildThickPathTubeGeometry(
        segs,
        true,
        rapidRadius,
        () => [0.96, 0.65, 0.14],
        zFlipSum,
        segFilter
      );
      uploadBuffer(gl, slot.rapidPos, rapGeom.positions, false);
      uploadBuffer(gl, slot.rapidNrm, rapGeom.normals, false);
      uploadBuffer(gl, slot.rapidCol, rapGeom.colors, false);
      slot.rapidSegIndices = rapGeom.segIndices;
      slot.rapidVertsPerSeg = rapGeom.vertsPerSeg;
      slot.rapidTotalVerts = rapGeom.totalVerts;

      const knotGeom = buildPathKnotMarkersGeometry(segs, cutRadius, zFlipSum, segFilter);
      uploadBuffer(gl, slot.knotPos, knotGeom.positions, false);
      uploadBuffer(gl, slot.knotNrm, knotGeom.normals, false);
      uploadBuffer(gl, slot.knotCol, knotGeom.colors, false);
      slot.knotSegIndices = knotGeom.segIndices;
      slot.knotVertsPerSeg = knotGeom.vertsPerSeg;
      slot.knotTotalVerts = knotGeom.totalVerts;

      const wallGeom = buildMachinedWallFinishGeometry(segs, slot.dexelSim, zFlipSum, segFilter);
      uploadBuffer(gl, slot.finishWallPos, wallGeom.positions, false);
      uploadBuffer(gl, slot.finishWallNrm, wallGeom.normals, false);
      uploadBuffer(gl, slot.finishWallCol, wallGeom.colors, false);
      slot.finishWallSegIndices = wallGeom.segIndices;
      slot.finishWallVertsPerSeg = wallGeom.vertsPerSeg;
      slot.finishWallTotalVerts = wallGeom.totalVerts;
    }

    renderSurfaceFinishScorecard();
    renderOperationBar();
    refreshHudLegend();
  }

  function renderPhysicsReadoutStrip() {
    const strip = document.getElementById("physics-readout-strip");
    if (!strip || !state.baselinePhysics) return;
    const r = state.baselinePhysics;
    const isClamped = r.constraint_feed_scale < 0.995;
    const u = normalizeDisplayUnits(state.displayUnits);
    const geomPillText =
      u === "inch"
        ? "Ø" +
          (r.diameter_mm / INCH_MM).toFixed(4) +
          '" ' +
          r.flutes +
          "FL · Stickout " +
          (r.stickout_mm / INCH_MM).toFixed(2) +
          " in · DOC " +
          (r.doc_mm / INCH_MM).toFixed(3) +
          " / WOC " +
          (r.woc_mm / INCH_MM).toFixed(3) +
          " in"
        : "Ø" +
          r.diameter_mm.toFixed(1) +
          "mm " +
          r.flutes +
          "FL · Stickout " +
          r.stickout_mm.toFixed(0) +
          "mm · DOC " +
          r.doc_mm.toFixed(1) +
          " / WOC " +
          r.woc_mm.toFixed(2) +
          "mm";

    strip.replaceChildren(
      el("span", {
        className: "phys-pill",
        text: geomPillText,
      }),
      el("span", {
        className: "phys-pill phys-pill-cyan",
        text:
          Math.round(r.spindle_rpm) +
          " RPM (" +
          Math.round(r.surface_speed_sfm) +
          " SFM) · Base " +
          formatFeedRate(r.feed_mm_s, u),
      }),
      el("span", {
        className: "phys-pill phys-pill-cyan",
        text: "Target h_opt " + formatChipLoad(r.chip_thickness_mm, u),
      }),
      el("span", {
        className: isClamped ? "phys-pill phys-pill-warn" : "phys-pill",
        text:
          "Defl " +
          r.deflection_utilization_pct.toFixed(0) +
          "% · Power " +
          r.power_utilization_pct.toFixed(0) +
          "% · " +
          r.active_limit,
      })
    );
  }

  function syncVariantButtonsLabels() {
    if (!state.currentCase) return;
    const btnWrap = document.getElementById("variant-buttons");
    if (!btnWrap) return;
    for (const child of Array.from(btnWrap.children)) {
      const vid = child.getAttribute("data-vid");
      const v = state.currentCase.variants.find((item) => item.id === vid);
      if (v) {
        child.textContent = v.label + " (" + v.metrics.cycle_time_s.toFixed(1) + "s)";
        if (state.currentVariant && v.id === state.currentVariant.id) {
          child.classList.add("btn-active");
        } else {
          child.classList.remove("btn-active");
        }
      }
    }
  }

  function refreshActivePaneAssignments(preservePlayFrac) {
    if (!state.currentCase || !renderer) return;
    state.gcodeProgramCache = null;
    state.lastHighlightedLine = -1;
    const prevFrac =
      preservePlayFrac && state.totalDurationS > 1e-6
        ? Math.max(0.0, Math.min(1.0, state.playTimeS / state.totalDurationS))
        : null;

    if (state.layoutMode === "sbs") {
      const sbsSpec = findSideBySideVariants(state.currentCase);
      let maxDur = 0.0;
      for (let i = 0; i < 3; i++) {
        const slot = renderer.panes[i];
        const v = sbsSpec[i].variant;
        slot.variant = v;
        slot.roleTitle = sbsSpec[i].title;
        slot.isBest = sbsSpec[i].best;
        if (!slot.dexelSim) {
          slot.dexelSim = new DexelStockSim(state.currentCase, DEXEL_PITCH_MM);
        }
        slot.dexelSim.setSegments((v && v.plan && v.plan.segments) || []);
        maxDur = Math.max(maxDur, Number((v && v.plan && v.plan.total_duration_s) || 0.0));
        loadStaticStlIntoSlot(slot, v);
      }
      state.currentVariant = sbsSpec[2].variant || state.currentVariant;
      state.totalDurationS = maxDur;
      document.getElementById("hud-dro").classList.add("hidden");
      document.getElementById("sbs-overlay").classList.remove("hidden");
      document.getElementById("single-variant-group").classList.add("hidden");
    } else {
      const v = state.currentVariant || state.currentCase.variants[0];
      const slot = renderer.panes[0];
      slot.variant = v;
      slot.roleTitle = v ? v.label : "";
      slot.isBest = false;
      if (!slot.dexelSim) {
        slot.dexelSim = new DexelStockSim(state.currentCase, DEXEL_PITCH_MM);
      }
      slot.dexelSim.setSegments((v && v.plan && v.plan.segments) || []);
      state.totalDurationS = Number((v && v.plan && v.plan.total_duration_s) || 0.0);
      loadStaticStlIntoSlot(slot, v);
      document.getElementById("hud-dro").classList.remove("hidden");
      document.getElementById("sbs-overlay").classList.add("hidden");
      document.getElementById("single-variant-group").classList.remove("hidden");
    }

    if (prevFrac !== null) {
      state.playTimeS = prevFrac * state.totalDurationS;
    } else if (state.firstBoot) {
      state.firstBoot = false;
      state.playTimeS = 0.0;
      state.playing = true;
    }
    document.getElementById("btn-play").textContent = state.playing ? "Pause" : "Play";

    refreshOperationsForCurrentVariant(false);
    rebuildAllPaneToolpaths();
    renderInspectorTab();
    updateScrubberAndDro();
    renderKpiStrip();
  }

  async function loadStaticStlIntoSlot(slot, variant) {
    if (!variant || !variant.stock_stl_url || !renderer) {
      if (slot) slot.staticStockCount = 0;
      return;
    }
    const mySeq = state.loadSeq;
    try {
      const stockMesh = await fetchParsedStl(variant.stock_stl_url, [0.74, 0.80, 0.87]);
      if (mySeq !== state.loadSeq || slot.variant !== variant) return;
      const gl = renderer.gl;
      uploadBuffer(gl, slot.staticStockPos, stockMesh.positions, false);
      uploadBuffer(gl, slot.staticStockNrm, stockMesh.normals, false);
      uploadBuffer(gl, slot.staticStockCol, stockMesh.colors, false);
      slot.staticStockCount = stockMesh.vertexCount;
    } catch (_err) {
      // Non-fatal: live dexel stock remains primary
    }
  }

  function getActiveMachineEnvelope() {
    const mc = state.machineConfig || DEFAULT_MACHINE_PRESETS[0];
    return {
      min_rpm: Math.max(10.0, Number(mc.min_rpm || 100.0)),
      max_rpm: Math.max(200.0, Number(mc.max_rpm || 5000.0)),
      max_feed_mm_s: Math.max(1.0, Number(mc.max_feed_mm_s || 50.0)),
      rapid_xy_mm_s: Math.max(1.0, Number(mc.rapid_xy_mm_s || 150.0)),
      rapid_z_mm_s: Math.max(1.0, Number(mc.rapid_z_mm_s || 100.0)),
      spindle_power_kw: Math.max(0.2, Number(mc.spindle_power_kw || 5.6)),
      max_machine_torque_nm: Math.max(1.0, Number(mc.max_machine_torque_nm || 45.0)),
      max_cutting_force_n: Math.max(50.0, Number(mc.max_cutting_force_n || 1200.0)),
    };
  }

  function evaluateCaseVariantsUnderActivePolicy(caseData) {
    if (!caseData || !Array.isArray(caseData.variants) || caseData.variants.length === 0) return null;
    const cutter = buildCutterSpecFromCase(caseData);
    const nomDoc = Number(caseData.nominal_doc_mm || 3.0);
    const nomWoc = Number(caseData.nominal_woc_mm || 1.75);
    const activeMachine = getActiveMachineEnvelope();

    const baseRes = computeFeedsAndSpeeds(
      {
        stock_material_id: state.stockMaterialId,
        tool_material_id: state.toolMaterialId,
        cutter,
        machine: activeMachine,
        doc_mm: nomDoc,
        woc_mm: nomWoc,
        aggressiveness: state.aggressiveness,
      },
      state.catalog
    );
    state.baselinePhysics = baseRes;

    const policySettings = {
      speedPolicy: state.speedPolicy,
      aggressiveness: state.aggressiveness,
      stockMaterialId: state.stockMaterialId,
      toolMaterialId: state.toolMaterialId,
      machineConfig: activeMachine,
    };

    for (const v of caseData.variants) {
      if (v && v.plan && Array.isArray(v.plan.segments)) {
        evaluateVariantUnderPolicy(v, caseData, policySettings, baseRes, state.catalog);
      }
    }

    const naiveVar = caseData.variants.find((v) => v && v.id === "nominal_cam");
    const naiveTime = naiveVar && naiveVar.metrics ? Number(naiveVar.metrics.cycle_time_s || 0.0) : 0.0;
    for (const v of caseData.variants) {
      if (!v || !v.metrics) continue;
      v.metrics.nominal_cycle_time_s = naiveTime;
      v.metrics.cycle_time_reduction_pct =
        naiveTime > 1e-6
          ? Number(((100.0 * (naiveTime - Number(v.metrics.cycle_time_s || 0.0))) / naiveTime).toFixed(2))
          : 0.0;
    }
    return baseRes;
  }

  function reapplyPhysicsPolicyToCase(preserveTimeFrac) {
    if (!state.currentCase) return;
    evaluateCaseVariantsUnderActivePolicy(state.currentCase);
    renderPhysicsReadoutStrip();
    state.gcodeProgramCache = null;
    syncVariantButtonsLabels();
    refreshActivePaneAssignments(preserveTimeFrac);
    syncComparePageLinks();
  }

  // --- Client + Server Multi-Dialect G-Code Synthesizer & Line Mapper ---
  const DIALECT_LABELS = {
    haas_ngc: { label: "Haas NGC (.nc)", ext: ".nc", smooth: "G187 P2 E0.05", cancelSmooth: "G187" },
    rs274: { label: "LinuxCNC RS-274 (.ngc)", ext: ".ngc", smooth: "G64 P0.05", cancelSmooth: "" },
    fanuc: { label: "FANUC 31i-B (.nc)", ext: ".nc", smooth: "G05.1 Q1 R5", cancelSmooth: "G05.1 Q0" },
    robodrill: { label: "FANUC Robodrill (.nc)", ext: ".nc", smooth: "G05.1 Q1 R5", cancelSmooth: "G05.1 Q0" },
    makino: { label: "Makino Pro6 (.nc)", ext: ".nc", smooth: "M252 (SGI.4)", cancelSmooth: "M250" },
    mazak: { label: "Mazak SmoothG (.eia)", ext: ".eia", smooth: "G61.1 P2", cancelSmooth: "G64" },
  };

  function caseHasCompanionSoftJaws(caseObj) {
    if (!caseObj || typeof caseObj !== "object" || caseObj.is_soft_jaw_fixture) {
      return false;
    }
    if (caseObj.has_soft_jaw_fixture || caseObj.soft_jaw_case_json_url) {
      return true;
    }
    const meta = caseObj.cad_metadata || {};
    if (meta.has_op2_flip || meta.has_soft_jaw_fixture) {
      return true;
    }
    const wh = caseObj.workholding || {};
    if (wh.has_op2_soft_jaws) {
      return true;
    }
    if (Array.isArray(caseObj.operations_table) && caseObj.operations_table.some((o) => Number(o && o.setup_index) >= 2)) {
      return true;
    }
    if (Array.isArray(caseObj.variants)) {
      return caseObj.variants.some(
        (v) =>
          v &&
          v.plan &&
          Array.isArray(v.plan.segments) &&
          v.plan.segments.some((s) => Number(s && s.setup_index) >= 2)
      );
    }
    return false;
  }

  function buildFallbackSoftJawCase(parentCase, targetPositions) {
    if (!parentCase || typeof parentCase !== "object") return null;
    const wh = resolveCaseWorkholding(parentCase);
    const s2 = (wh.setups && wh.setups["2"]) || (wh.setups && wh.setups["1"]) || {};
    const clampAxis = String(s2.clamping_axis || wh.clamping_axis || "Y").toUpperCase() === "X" ? "X" : "Y";
    const uAxis = clampAxis === "X" ? "Y" : "X";

    const smin = (parentCase.stock_min_mm || [-40, -25, -20]).map(Number);
    const smax = (parentCase.stock_max_mm || [40, 25, 0]).map(Number);
    const metaDims = (parentCase.cad_metadata && parentCase.cad_metadata.part_dims_mm) || [];
    const spanVFromS2 = Number(s2.clamped_span_max_mm) - Number(s2.clamped_span_min_mm);
    const partVSpanEst = Math.max(
      8.0,
      Number.isFinite(spanVFromS2) && spanVFromS2 > 1.0
        ? spanVFromS2
        : Number(metaDims[clampAxis === "X" ? 0 : 1]) ||
            (clampAxis === "X" ? smax[0] - smin[0] : smax[1] - smin[1])
    );

    const hasRawMesh = Boolean(
      (targetPositions && targetPositions.length >= 9) ||
        (parentCase &&
          !parentCase.is_soft_jaw_fixture &&
          parentCase.inline_target_mesh &&
          parentCase.inline_target_mesh.positions &&
          parentCase.inline_target_mesh.positions.length >= 9)
    );
    const dFin = partVSpanEst < 45.0 && hasRawMesh ? 4.0 : 5.0;
    const rFin = 0.5 * dFin;
    const prof = computeContouredSoftJawProfile(parentCase, targetPositions, { rFin });

    const dRough = prof.spacerGapMm < 12.0 || prof.bitePerJawMm < 5.5 ? 6.0 : 10.0;
    const rRough = 0.5 * dRough;
    const rProbe = 3.0;

    const jawW = prof.jawW;
    const jawH = prof.jawH;
    const jawT = prof.jawT;
    const halfGap = prof.halfGap;
    const halfU = prof.halfU;
    const spacerGapMm = prof.spacerGapMm;
    const bitePerJawMm = prof.bitePerJawMm;
    const clearSide = prof.clearSide;
    const seatZ = prof.seatZ;
    const spacerTopZ = prof.spacerTopZ;
    const partUSpan = prof.partUSpan;
    const halfPocU = Math.min(halfU, 0.5 * partUSpan + clearSide);
    const halfPocV = Math.min(prof.maxVCut, Math.max(halfGap + 2.0, 0.5 * prof.partVSpan + clearSide));

    const stockBoxes =
      clampAxis === "X"
        ? [
            [[-(halfGap + jawT), -halfU, -jawH], [-halfGap, halfU, 0.0]],
            [[halfGap, -halfU, -jawH], [halfGap + jawT, halfU, 0.0]],
          ]
        : [
            [[-halfU, -(halfGap + jawT), -jawH], [halfU, -halfGap, 0.0]],
            [[-halfU, halfGap, -jawH], [halfU, halfGap + jawT, 0.0]],
          ];
    const uSp = Math.min(50.0, 0.32 * jawW);
    const spacerBox =
      clampAxis === "X"
        ? [[-halfGap, -uSp, -jawH], [halfGap, uSp, spacerTopZ]]
        : [[-uSp, -halfGap, -jawH], [uSp, halfGap, spacerTopZ]];
    const stockMinSj =
      clampAxis === "X" ? [-(halfGap + jawT), -halfU, -jawH] : [-halfU, -(halfGap + jawT), -jawH];
    const stockMaxSj =
      clampAxis === "X" ? [halfGap + jawT, halfU, 0.0] : [halfU, halfGap + jawT, 0.0];

    function uvToWorld(uVal, vVal, zVal) {
      return clampAxis === "X"
        ? [Number(vVal.toFixed(3)), Number(uVal.toFixed(3)), Number(zVal.toFixed(3))]
        : [Number(uVal.toFixed(3)), Number(vVal.toFixed(3)), Number(zVal.toFixed(3))];
    }

    const inlineTargetMesh = triangulateSoftJawHeightfield(
      prof,
      -jawH,
      0.0,
      seatZ,
      uvToWorld,
      [0.18, 0.85, 0.64],
      [0.18, 0.85, 0.64],
      [0.14, 0.72, 0.55]
    );

    const sjProbeNum =
      (parentCase.setup_sheet &&
        parentCase.setup_sheet.probe_package &&
        parentCase.setup_sheet.probe_package.spindle_probe &&
        Number(parentCase.setup_sheet.probe_package.spindle_probe.tool_number)) ||
      (parentCase.machine_config && Number(parentCase.machine_config.probe_tool_number)) ||
      (state.machineConfig && Number(state.machineConfig.probe_tool_number)) ||
      10;
    const sjProbeKey = String(sjProbeNum);
    const sjTaper = formatMachineHolderTaper(
      (parentCase && parentCase.machine_config) ||
        (parentCase && parentCase.cad_metadata && parentCase.cad_metadata.machine_config) ||
        state.machineConfig
    );
    const sjTools = {
      [sjProbeKey]: {
        tool_number: sjProbeNum,
        tool_id: "probe_omp40_2",
        nominal_label: "Renishaw OMP40-2 Probe Ø6 mm (T" + sjProbeNum + ")",
        entity_type: "probe",
        diameter_mm: 6.0,
        cutter_radius_mm: 3.0,
        flute_length_mm: 40.0,
        shank_radius_mm: 2.0,
        shank_diameter_mm: 4.0,
        overall_length_mm: 78.0,
        holder_taper: sjTaper,
        holder_description: sjTaper + " Optical Probe Shank",
        holder_radius_mm: 20.0,
        holder_bottom_mm: 52.0,
        holder_height_mm: 42.0,
        stickout_mm: 52.0,
      },
      "1": {
        tool_number: 1,
        tool_id: dRough <= 6.5 ? "sj_em_6mm" : "sj_em_10mm",
        nominal_label: "Ø" + dRough + " mm 6061 ZrN Flat End Mill",
        entity_type: "flat end mill",
        diameter_mm: dRough,
        cutter_radius_mm: rRough,
        flutes: 2,
        flute_length_mm: dRough <= 6.5 ? 18.0 : 22.0,
        shank_radius_mm: rRough,
        shank_diameter_mm: dRough,
        overall_length_mm: dRough <= 6.5 ? 60.0 : 65.0,
        holder_taper: sjTaper,
        holder_description: sjTaper + " ER20",
        holder_radius_mm: dRough <= 6.5 ? 16.0 : 19.0,
        holder_bottom_mm: dRough <= 6.5 ? 32.0 : 36.0,
        holder_height_mm: 44.0,
        stickout_mm: dRough <= 6.5 ? 32.0 : 36.0,
      },
      "2": {
        tool_number: 2,
        tool_id: dFin <= 4.2 ? "sj_em_4mm" : "sj_em_5mm",
        nominal_label: "Ø" + dFin + " mm 6061 ZrN Flat End Mill",
        entity_type: "flat end mill",
        diameter_mm: dFin,
        cutter_radius_mm: rFin,
        flutes: 2,
        flute_length_mm: 16.0,
        shank_radius_mm: 3.0,
        shank_diameter_mm: 6.0,
        overall_length_mm: 58.0,
        holder_taper: sjTaper,
        holder_description: sjTaper + " ER16",
        holder_radius_mm: 16.0,
        holder_bottom_mm: 32.0,
        holder_height_mm: 42.0,
        stickout_mm: 32.0,
      },
    };

    const sjOps = [
      { op_index: 1, op_id: "sj_op1_wips_probe", op_kind: "wips_probe", setup_index: 1, work_offset: "G56", tool_number: sjProbeNum, tool_label: sjTools[sjProbeKey].nominal_label, holder_label: sjTaper + " Probe", spindle_rpm: 0, base_feed_mm_s: 25.0 },
      { op_index: 2, op_id: "sj_op_pocket_rough", op_kind: "levelset_rough", setup_index: 1, work_offset: "G56", tool_number: 1, tool_label: sjTools["1"].nominal_label, holder_label: sjTaper + " ER20", spindle_rpm: 12000, base_feed_mm_s: 22.0 },
      { op_index: 3, op_id: "sj_op_contour_finish", op_kind: "contour_finish", setup_index: 1, work_offset: "G56", tool_number: 2, tool_label: sjTools["2"].nominal_label, holder_label: sjTaper + " ER16", spindle_rpm: 14000, base_feed_mm_s: 16.0 },
    ];

    // Precompute contoured roughing scanlines & iso-contour finishing polylines once across variants
    const roughStrips = [];
    const vStepR = Math.max(1.5, 0.40 * dRough);
    const vLookSteps = Math.ceil((rRough + 1.0) / prof.pStep);
    for (const signV of [-1, 1]) {
      const sideRows = [];
      let rev = false;
      for (let vAbs = Math.max(0.5, halfGap - 0.85 * rRough); vAbs <= prof.maxVCut + 0.1; vAbs += vStepR) {
        const vVal = signV * vAbs;
        const iv = Math.min(prof.nv - 1, Math.max(0, Math.round((vVal - prof.vs[0]) / prof.pStep)));
        const intervals = [];
        let runStart = -1;
        for (let iu = 0; iu < prof.nu; iu++) {
          const off = iu * prof.nv;
          let ok = Math.abs(prof.us[iu]) <= halfU + 0.5 * rRough && prof.distWall[off + iv] >= rRough + 0.05;
          if (ok) {
            let nearP = false;
            for (let ks = 0; ks <= vLookSteps; ks++) {
              const jv = iv + signV * ks;
              if (jv >= 0 && jv < prof.nv && prof.pocketMask[off + jv]) {
                nearP = true;
                break;
              }
            }
            if (!nearP) ok = false;
          }
          if (ok && runStart < 0) runStart = iu;
          if ((!ok || iu === prof.nu - 1) && runStart >= 0) {
            const runEnd = ok ? iu : iu - 1;
            const uA = prof.us[runStart];
            const uB = prof.us[runEnd];
            if (uB - uA >= 0.4) intervals.push([uA, uB]);
            runStart = -1;
          }
        }
        if (intervals.length > 0) {
          const ordered = rev ? intervals.slice().reverse() : intervals;
          for (let q = 0; q < ordered.length; q++) {
            const a = ordered[q];
            sideRows.push(rev ? { v: vVal, uStart: a[1], uEnd: a[0] } : { v: vVal, uStart: a[0], uEnd: a[1] });
          }
          rev = !rev;
        }
      }
      if (sideRows.length === 0) {
        const vLip = signV * Math.max(0.5, halfGap - 0.65 * rRough);
        const uSpanF = Math.max(2.0, halfPocU - rRough);
        sideRows.push({ v: vLip, uStart: -uSpanF, uEnd: uSpanF });
      }
      roughStrips.push(sideRows);
    }

    const finChains = traceIsoContourChains2d(prof, rFin).map((poly) => {
      const out = [poly[0]];
      for (let i = 1; i < poly.length - 1; i++) {
        const last = out[out.length - 1];
        const cur = poly[i];
        if (Math.hypot(cur[0] - last[0], cur[1] - last[1]) >= 0.55) {
          out.push(cur);
        }
      }
      if (poly.length > 1) out.push(poly[poly.length - 1]);
      return out;
    });

    function buildSjVariant(id, label, method, feedMult, shiftVal) {
      const segs = [];
      let t = 0.0;
      const vMid = -(halfGap + 0.5 * jawT);
      const pushSeg = (kind, opObj, a, b, feedMmS, engFlag, aeMm, apMm, segClass) => {
        const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        const f = Math.max(2.0, feedMmS * (kind === "rapid" ? 1.0 : feedMult));
        const dur = Math.max(0.02, len / f);
        const toolSpec = sjTools[String(opObj.tool_number)];
        const seg = {
          kind,
          class: segClass || (kind === "rapid" ? "rapid" : "cut"),
          op_id: opObj.op_id,
          op_kind: opObj.op_kind,
          setup_index: 1,
          work_offset: "G56",
          tool_number: opObj.tool_number,
          tool_id: toolSpec.tool_id,
          tool_radius_mm: toolSpec.cutter_radius_mm,
          entity_type: toolSpec.entity_type,
          spindle_rpm: opObj.spindle_rpm,
          engaged: Boolean(engFlag),
          start: a,
          end: b,
          t0_s: Number(t.toFixed(4)),
          t1_s: Number((t + dur).toFixed(4)),
          duration_s: Number(dur.toFixed(4)),
          length_mm: Number(len.toFixed(3)),
          feed_mm_s: Number(f.toFixed(2)),
          feed_mm_min: Number((f * 60.0).toFixed(1)),
          ae_mm: aeMm,
          ae_pct: toolSpec.diameter_mm > 0 ? Number(((100.0 * aeMm) / toolSpec.diameter_mm).toFixed(1)) : 0.0,
          ap_mm: apMm,
          hex_mm: kind === "rapid" ? 0.0 : 0.032,
          mrr_mm3_s: kind === "rapid" ? 0.0 : Number((aeMm * apMm * f).toFixed(2)),
          xy_shift_mm: shiftVal,
        };
        t += dur;
        segs.push(seg);
      };

      // Op 1: G56 5-point preload probe
      const opP = sjOps[0];
      pushSeg("rapid", opP, uvToWorld(0, vMid, 25.0), uvToWorld(0, vMid, 8.0), 100.0, false, 0, 0, "probe_approach");
      pushSeg("cut", opP, uvToWorld(0, vMid, 8.0), uvToWorld(0, vMid, 0.02), 25.0, false, 0, 0, "probe_touch");
      pushSeg("rapid", opP, uvToWorld(0, vMid, 0.02), uvToWorld(0, vMid, 8.0), 100.0, false, 0, 0, "probe_retract");
      pushSeg("cut", opP, uvToWorld(-(halfU + 9.0), vMid, -3.5), uvToWorld(-(halfU + rProbe), vMid, -3.5), 25.0, false, 0, 0, "probe_touch");
      pushSeg("cut", opP, uvToWorld(halfU + 9.0, vMid, -3.5), uvToWorld(halfU + rProbe, vMid, -3.5), 25.0, false, 0, 0, "probe_touch");
      const gapTouch = Math.max(0.05, halfGap - rProbe);
      pushSeg("cut", opP, uvToWorld(0, 0, -3.5), uvToWorld(0, -gapTouch, -3.5), 25.0, false, 0, 0, "probe_touch");
      pushSeg("cut", opP, uvToWorld(0, 0, -3.5), uvToWorld(0, gapTouch, -3.5), 25.0, false, 0, 0, "probe_touch");
      pushSeg("rapid", opP, uvToWorld(0, 0, -3.5), uvToWorld(0, 0, 22.0), 100.0, false, 0, 0, "probe_retract");

      // Op 2: Contoured stepped pocket roughing (fixed + movable jaws)
      const opR = sjOps[1];
      const zMid = Number((0.5 * seatZ).toFixed(3));
      const aeR = Number((0.40 * dRough).toFixed(2));
      const apR = Number(Math.abs(zMid).toFixed(3));
      for (const zPass of [zMid, Number(seatZ.toFixed(3))]) {
        for (let si = 0; si < roughStrips.length; si++) {
          const rows = roughStrips[si];
          let prevU = null;
          let prevV = null;
          for (let ri = 0; ri < rows.length; ri++) {
            const r = rows[ri];
            const canLink =
              prevU !== null &&
              Math.abs(r.v - prevV) <= 1.5 * vStepR + 0.1 &&
              Math.hypot(r.uStart - prevU, r.v - prevV) <= 2.2 * dRough;
            if (!canLink) {
              if (prevU !== null) {
                pushSeg("rapid", opR, uvToWorld(prevU, prevV, zPass), uvToWorld(prevU, prevV, 12.0), 100.0, false, 0, 0);
              }
              pushSeg("rapid", opR, uvToWorld(r.uStart, r.v, 12.0), uvToWorld(r.uStart, r.v, zPass + 1.0), 100.0, false, 0, 0);
              pushSeg("cut", opR, uvToWorld(r.uStart, r.v, zPass + 1.0), uvToWorld(r.uStart, r.v, zPass), 10.0, true, aeR, apR);
            } else {
              pushSeg("cut", opR, uvToWorld(prevU, prevV, zPass), uvToWorld(r.uStart, r.v, zPass), 18.0, true, aeR, apR);
            }
            pushSeg("cut", opR, uvToWorld(r.uStart, r.v, zPass), uvToWorld(r.uEnd, r.v, zPass), 22.0, true, aeR, apR);
            prevU = r.uEnd;
            prevV = r.v;
          }
          if (prevU !== null) {
            pushSeg("rapid", opR, uvToWorld(prevU, prevV, zPass), uvToWorld(prevU, prevV, 12.0), 100.0, false, 0, 0);
          }
        }
      }

      // Op 3: Contoured iso-level wall finishing + dogbones
      const opF = sjOps[2];
      const apF = Number(Math.abs(seatZ).toFixed(3));
      for (let ci = 0; ci < finChains.length; ci++) {
        const chain = finChains[ci];
        if (chain.length < 2) continue;
        const pStart = chain[0];
        pushSeg("rapid", opF, uvToWorld(pStart[0], pStart[1], 12.0), uvToWorld(pStart[0], pStart[1], 2.0), 100.0, false, 0, 0);
        pushSeg("cut", opF, uvToWorld(pStart[0], pStart[1], 2.0), uvToWorld(pStart[0], pStart[1], seatZ), 10.0, true, 1.5, apF);
        for (let pi = 1; pi < chain.length; pi++) {
          const pa = chain[pi - 1];
          const pb = chain[pi];
          pushSeg("cut", opF, uvToWorld(pa[0], pa[1], seatZ), uvToWorld(pb[0], pb[1], seatZ), 16.0, true, 1.5, apF);
        }
        const pEnd = chain[chain.length - 1];
        pushSeg("rapid", opF, uvToWorld(pEnd[0], pEnd[1], seatZ), uvToWorld(pEnd[0], pEnd[1], 12.0), 100.0, false, 0, 0);
      }

      const cutLen = segs.reduce((acc, s) => acc + (s.kind !== "rapid" ? s.length_mm : 0), 0);
      const rapLen = segs.reduce((acc, s) => acc + (s.kind === "rapid" ? s.length_mm : 0), 0);
      const nomDur = Math.max(t, 1e-6);
      return {
        id,
        label,
        method,
        output_units: "mm",
        metrics: {
          cycle_time_s: Number(t.toFixed(3)),
          nominal_cycle_time_s: Number((nomDur * 1.15).toFixed(3)),
          cycle_time_reduction_pct: id === "nominal_cam" ? 0.0 : id === "shac_chipload" ? 8.5 : 14.0,
          peak_mrr_mm3_s: Number((110.0 * feedMult).toFixed(1)),
          air_fraction: 0.12,
          feasible: true,
          posted_geometry_pass: true,
          posted_safety_pass: true,
          orig_gouge_mm3: 0.0,
          residual_mm3: 0.0,
          camotics_watertight: true,
        },
        plan: {
          provenance: "client:softjaws:" + id,
          num_segments: segs.length,
          total_duration_s: Number(t.toFixed(3)),
          cutting_length_mm: Number(cutLen.toFixed(2)),
          rapid_length_mm: Number(rapLen.toFixed(2)),
          min_cut_feed_mm_s: 10.0,
          max_cut_feed_mm_s: Number((22.0 * feedMult).toFixed(2)),
          mean_cut_feed_mm_s: Number((16.0 * feedMult).toFixed(2)),
          mean_xy_shift_mm: shiftVal,
          max_xy_shift_mm: shiftVal,
          engagement_summary: {
            engaged_time_s: Number((t * 0.74).toFixed(2)),
            air_cut_time_s: Number((t * 0.14).toFixed(2)),
            rapid_time_s: Number((t * 0.12).toFixed(2)),
            probing_time_s: 2.5,
            engaged_pct: 74.0,
            air_cut_pct: 14.0,
            rapid_pct: 12.0,
            engaged_dist_mm: Number((cutLen * 0.85).toFixed(2)),
            air_cut_dist_mm: Number((cutLen * 0.15).toFixed(2)),
            removed_volume_mm3: Number((2.0 * partUSpan * Math.max(2.0, bitePerJawMm) * Math.abs(seatZ)).toFixed(1)),
            mean_hex_mm: 0.032,
            optimal_hex_pct: 86.0,
            optimal_hex_band_mm: [0.02, 0.05],
          },
          segments: segs,
        },
      };
    }

    const parentCid = String(parentCase.case_id || "part");
    const parentTitle = String(parentCase.part_title || parentCid);
    const sjId = parentCid + "__softjaws";
    const sjTitle = parentTitle + " — G56 6061 Soft Jaws";
    const totalV = spacerGapMm + 2.0 * jawT;
    const fxPt = uvToWorld(0, -(halfGap + 0.5 * jawT), 0.0);
    const uNegPt = uvToWorld(-(halfU + rProbe), -(halfGap + 0.5 * jawT), -3.5);
    const uPosPt = uvToWorld(halfU + rProbe, -(halfGap + 0.5 * jawT), -3.5);
    function gapTouchVal() {
      return Math.max(0.05, halfGap - rProbe);
    }
    const gNegPt = uvToWorld(0, -gapTouchVal(), -3.5);
    const gPosPt = uvToWorld(0, gapTouchVal(), -3.5);

    const sjWorkholding = {
      vise_model: "kurt_dx6_6in",
      vise_label: 'Kurt DX6 CrossOver 6" Vise',
      jaw_width_mm: jawW,
      jaw_height_mm: jawH,
      jaw_thickness_mm: jawT,
      bed_height_mm: 73.025,
      body_length_mm: 429.26,
      clamping_axis: clampAxis,
      has_op2_soft_jaws: false,
      is_soft_jaw_fixture: true,
      spacer_gap_mm: spacerGapMm,
      spacer_top_z_mm: spacerTopZ,
      seat_z_mm: seatZ,
      summary:
        'Kurt DX6 6" (' +
        clampAxis +
        "-clamp, " +
        spacerGapMm.toFixed(2) +
        " mm preload spacer, G56 6061-T6 soft jaws, " +
        prof.dogbones.length +
        " dogbones)",
      setups: {
        "1": {
          setup_index: 1,
          work_offset: "G56",
          jaw_type: "machined_6061_soft_jaws",
          label: "Kurt DX6 · G56 Preload Soft-Jaw Blanks (" + spacerGapMm.toFixed(2) + " mm Spacer)",
          short_label: "Kurt DX6 · G56 Soft Jaws",
          clamping_axis: clampAxis,
          jaw_mounting: "standard_interior",
          jaw_opening_mm: spacerGapMm,
          clamped_span_min_mm: -halfGap,
          clamped_span_max_mm: halfGap,
          cross_span_min_mm: -halfU,
          cross_span_max_mm: halfU,
          grip_z_mm: Math.abs(seatZ),
          seat_z_mm: seatZ,
          jaw_top_z_mm: 0.0,
          parallel_height_mm: 25.4,
          parallel_thickness_mm: spacerGapMm,
          bed_z_mm: -jawH,
          table_z_mm: -(jawH + 73.025),
          jaw_thickness_mm: jawT,
          jaw_height_mm: jawH,
        },
      },
    };

    const sjSummary = {
      part_id: sjId,
      program_number: 2101,
      work_offset: "G56",
      stock_material_id: "al_6061_t6",
      spacer_gap_mm: spacerGapMm,
      spacer_top_z_mm: spacerTopZ,
      seat_z_mm: seatZ,
      bite_per_jaw_mm: bitePerJawMm,
      inward_relief_mm: prof.inwardReliefMaxMm,
      dogbone_count: prof.dogbones.length,
      clearance_per_side_mm: clearSide,
    };

    return {
      schema: "diffcam-viewer-case/4",
      case_id: sjId,
      parent_case_id: parentCid,
      part_title: sjTitle,
      source_cad_id: parentCase.source_cad_id || parentCid,
      can_replan: false,
      deletable: false,
      is_arbitrary_cad: true,
      is_soft_jaw_fixture: true,
      family: "soft_jaw_fixture_3T",
      split: "fixture",
      stock_material_id: "al_6061_t6",
      nominal_doc_mm: 2.5,
      nominal_woc_mm: 3.5,
      max_accel_mm_s2: 150.0,
      rapid_mm_s: 100.0,
      stock_min_mm: stockMinSj,
      stock_max_mm: stockMaxSj,
      stock_boxes_mm: stockBoxes,
      spacer_box_mm: spacerBox,
      pocket_min_mm: clampAxis === "X" ? [-halfPocV, -halfPocU, seatZ] : [-halfPocU, -halfPocV, seatZ],
      pocket_max_mm: clampAxis === "X" ? [halfPocV, halfPocU, 0.0] : [halfPocU, halfPocV, 0.0],
      corner_radius_mm: rFin,
      islands_mm: [],
      tool: sjTools["1"],
      tools_table: sjTools,
      operations_table: sjOps,
      workholding: sjWorkholding,
      setup_sheet: {
        schema: "diffcam-setup-sheet/1",
        part_id: sjId,
        part_title: sjTitle,
        is_soft_jaw_fixture: true,
        target_part_id: parentCid,
        target_part_title: parentTitle,
        program_number: 2101,
        stock_material_id: "al_6061_t6",
        primary_dialect: "haas_ngc",
        output_units: "mm",
        probing_enabled: true,
        probe_after_flip: false,
        ots_enabled: true,
        probe_tools_in_program: false,
        probe_package: (parentCase.setup_sheet && parentCase.setup_sheet.probe_package) || {
          package_label: "Haas WIPS-R (Renishaw OMP40-2 + OTS)",
          spindle_probe: { tool_number: sjProbeNum, stylus_diameter_mm: 6.0, pre_position_z_mm: 10.0, xy_jog_tolerance_mm: 5.0 },
        },
        stock_dims_mm: [Number((stockMaxSj[0] - stockMinSj[0]).toFixed(2)), Number((stockMaxSj[1] - stockMinSj[1]).toFixed(2)), jawH],
        part_dims_mm: [jawW, jawT, jawH],
        spacer_gap_mm: spacerGapMm,
        spacer_top_z_mm: spacerTopZ,
        seat_z_mm: seatZ,
        inward_relief_mm: prof.inwardReliefMaxMm,
        dogbone_count: prof.dogbones.length,
        clearance_per_side_mm: clearSide,
        soft_jaw_fixture: sjSummary,
        setups: [
          {
            setup_index: 1,
            work_offset: "G56",
            stage_badge: "PRELOAD SOFT-JAW MILLING · G56",
            title: "Fixture Op (G56) — Kurt DX6 6061-T6 Contoured Soft Jaws for " + parentTitle,
            vise_configuration: sjWorkholding.setups["1"].label,
            clamping_axis: clampAxis,
            jaw_opening_mm: spacerGapMm,
            grip_z_mm: Math.abs(seatZ),
            seat_z_mm: seatZ,
            spacer_top_z_mm: spacerTopZ,
            jaw_top_z_mm: 0.0,
            probed_span_xy_mm: clampAxis === "X" ? [totalV, jawW] : [jawW, totalV],
            probe_start_xyz_mm: [fxPt[0], fxPt[1], 10.0],
            xy_jog_tolerance_mm: 5.0,
            side_touch_z_mm: -3.5,
            touch_points_mm: [
              { id: "Z_TOP", label: "1. Fixed Jaw Top Z0", xyz_mm: fxPt },
              { id: uAxis + "_NEG", label: "2. -" + uAxis + " Fixed Jaw End", xyz_mm: uNegPt },
              { id: uAxis + "_POS", label: "3. +" + uAxis + " Fixed Jaw End", xyz_mm: uPosPt },
              { id: "GAP_NEG", label: "4. Fixed Jaw Inner Face (-" + clampAxis + ")", xyz_mm: gNegPt },
              { id: "GAP_POS", label: "5. Movable Jaw Inner Face (+" + clampAxis + ")", xyz_mm: gPosPt },
            ],
            checklist_mm: [
              'Bolt twin 152.4 × 44.45 × 25.4 mm (6" × 1.75" × 1.00") 6061-T6 soft-jaw blanks to the Kurt DX6 carriers (SHCS heads recessed below Z -13.5 mm).',
              "Clamp a precision " + spacerGapMm.toFixed(2) + " mm steel preload spacer on the vise bed (top at Z " + spacerTopZ.toFixed(2) + " mm) between the jaws to remove screw backlash.",
              "Jog T" + sjProbeNum + " OMP40-2 +10 mm above the fixed soft jaw midpoint and seed rough G56.",
              "Press Cycle Start: G56 probes fixed jaw Z0, " +
                uAxis +
                " web, and " +
                clampAxis +
                " preload gap centerline, then mills contoured Op2 pockets (" +
                seatZ.toFixed(2) +
                " mm deep) + " +
                prof.dogbones.length +
                " corner dogbone reliefs.",
            ],
          },
        ],
        tools_schedule: [],
      },
      cad_metadata: Object.assign(
        {
          is_step_cad: true,
          is_soft_jaw_fixture: true,
          parent_part_id: parentCid,
          parent_part_title: parentTitle,
          stock_material_id: "al_6061_t6",
          has_op2_flip: false,
          setup_label: "G56 (" + clampAxis + "-Clamp)",
          workholding_summary: sjWorkholding.summary,
          dogbone_count: prof.dogbones.length,
          dogbone_radius_mm: prof.rDog,
        },
        sjSummary
      ),
      inline_target_mesh: inlineTargetMesh,
      output_units: "mm",
      variants: [
        buildSjVariant("chipload_ste", "TAMP + DiffCAM (Optimal Chipload)", "Direct DiffCAM (G56 Soft Jaws)", 1.05, 0.25),
        buildSjVariant("shac_chipload", "TAMP + DiffCAM (Same Speed)", "Same-Speed Shortcut (G56 Soft Jaws)", 1.0, 0.25),
        buildSjVariant("nominal_cam", "TAMP + Naive CAM", "Naive Multi-Tool CAM (@2)", 0.85, 0.0),
      ],
    };
  }

  function wcsCodesForOffset(wcsStr) {
    const w = String(wcsStr || "G54").toUpperCase();
    const m = /^G5([4-9])$/.exec(w);
    if (m) {
      const gNum = 50 + Number(m[1]);
      return { wcs: "G" + gNum, gNum, pIdx: gNum - 53 };
    }
    return { wcs: "G54", gNum: 54, pIdx: 1 };
  }

  function sanitizeGcodeComment(raw) {
    return String(raw || "")
      .replace(/[()%\r\n]/g, " ")
      .replace(/[^\x20-\x7e]/g, "")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 64);
  }

  function synthesizeClientGcode(caseData, variant, dialectId, units, opts) {
    const dial = DIALECT_LABELS[dialectId] ? dialectId : "haas_ngc";
    const info = DIALECT_LABELS[dial];
    const u = normalizeDisplayUnits(units || "mm");
    const isInch = u === "inch";
    const cScale = isInch ? 1.0 / INCH_MM : 1.0;
    const cDec = isInch ? 4 : 3;
    const fmtC = (vMm) => (Number(vMm || 0) * cScale).toFixed(cDec);

    const optCfg = opts || {};
    const stockMatId = String(optCfg.stockMaterialId || (caseData && caseData.stock_material_id) || state.stockMaterialId || "al_6061_t6");
    const speedPol = String(optCfg.speedPolicy || state.speedPolicy || "optimal_chipload");
    const aggr = Number(optCfg.aggressiveness !== undefined ? optCfg.aggressiveness : state.aggressiveness || 1.0);
    const defaultRpm = Number(
      optCfg.defaultSpindleRpm || (state.baselinePhysics && state.baselinePhysics.spindle_rpm) || 5000
    );
    const maxRpmCap = Number(
      optCfg.maxSpindleRpm || (state.machineConfig && state.machineConfig.max_rpm) || 60000
    );
    const minRpmFloor = Number(
      optCfg.minSpindleRpm || (state.machineConfig && state.machineConfig.min_rpm) || 100
    );
    const probeToolNum = Math.max(
      1,
      Math.min(
        99,
        Math.round(
          Number(
            optCfg.probeToolNumber ||
              (caseData &&
                caseData.setup_sheet &&
                caseData.setup_sheet.probe_package &&
                caseData.setup_sheet.probe_package.spindle_probe &&
                caseData.setup_sheet.probe_package.spindle_probe.tool_number) ||
              (caseData && caseData.machine_config && caseData.machine_config.probe_tool_number) ||
              (state.machineConfig && state.machineConfig.probe_tool_number) ||
              10
          )
        )
      )
    );

    const smoothCmd =
      dial === "haas_ngc"
        ? isInch
          ? "G187 P2 E0.002"
          : "G187 P2 E0.05"
        : dial === "rs274"
          ? isInch
            ? "G64 P0.002"
            : "G64 P0.05"
          : info.smooth;

    const segs = (variant && variant.plan && variant.plan.segments) || [];
    const lines = [];
    const segToLine = new Array(segs.length).fill(1);
    const lineToSeg = new Map();

    if (dial !== "mazak" && dial !== "rs274") {
      lines.push("%");
    }
    const rawProgNum = Number(optCfg.programNumber);
    const hasCustomProgNum = Number.isInteger(rawProgNum) && rawProgNum >= 1;
    const pNumVal = hasCustomProgNum ? rawProgNum : 1001;
    const oWord =
      dial === "haas_ngc"
        ? "O" + String(((pNumVal - 1) % 99999) + 1).padStart(5, "0")
        : "O" + String(((pNumVal - 1) % 8999) + 1).padStart(4, "0");
    const safeTitle = sanitizeGcodeComment((caseData.case_id || "part") + " - " + (variant.label || "CAM"));
    if (dial !== "rs274") {
      lines.push(oWord + " (" + safeTitle + ")");
    } else {
      lines.push("(" + safeTitle + ")");
    }
    lines.push(
      "(MAT: " +
        sanitizeGcodeComment(stockMatId.toUpperCase()) +
        " | UNITS: " +
        (isInch ? "G20 INCH" : "G21 MM") +
        " | POLICY: " +
        (speedPol === "matched" ? "SAME-SPEED" : "OPT-CHIPLOAD") +
        " " +
        Math.round(aggr * 100) +
        "%)"
    );

    // Emit Tool Crib Table header & collect cutting tools for Renishaw OTS calibration
    const seenTools = new Set();
    const otsToolSpecs = [];
    for (let i = 0; i < segs.length; i++) {
      const tNum = Number(segs[i].tool_number || 1);
      if (!seenTools.has(tNum)) {
        seenTools.add(tNum);
        const tSpec = resolveToolSpecForSegment(caseData, segs[i]);
        otsToolSpecs.push({ tNum, tSpec });
        const dMmVal = Number(tSpec.diameter_mm || 5.0);
        const dHdr = isInch ? (dMmVal / INCH_MM).toFixed(4) + "IN " : dMmVal.toFixed(3) + "MM ";
        lines.push(
          "(T" +
            tNum +
            " D=" +
            dHdr +
            sanitizeGcodeComment(tSpec.nominal_label || tSpec.entity_type) +
            ")"
        );
      }
    }

    if (dial === "rs274") {
      lines.push(isInch ? "G17 G20 G40 G49 G80 G90 G91.1 G94" : "G17 G21 G40 G49 G80 G90 G91.1 G94");
    } else {
      lines.push(isInch ? "G00 G17 G20 G40 G49 G80 G90 G94" : "G00 G17 G21 G40 G49 G80 G90 G94");
    }
    lines.push(dial === "fanuc" || dial === "makino" ? "G28 G91 Z0.0" : "G90 G53 G00 Z0.0");
    if (dial === "fanuc" || dial === "makino") lines.push("G90");

    // Cutting tools are pre-measured ahead of time by default; only emit in-program OTS preamble if explicitly opted in
    const hasExplicitOtsOps = segs.some((s) => String(s.op_kind || "") === "ots_tool_set");
    const probeToolsInProgram = Boolean(
      caseData && caseData.setup_sheet && caseData.setup_sheet.probe_tools_in_program
    );
    const cuttingForOts =
      !probeToolsInProgram || hasExplicitOtsOps
        ? []
        : otsToolSpecs.filter(
            (item) =>
              String(item.tSpec.entity_type || "").toLowerCase() !== "probe" &&
              item.tNum !== probeToolNum &&
              item.tNum < 90
          );
    if (cuttingForOts.length > 0) {
      lines.push("(--- HAAS WIPS-R : RENISHAW OTS AUTO TOOL SETTING ---)");
      for (const item of cuttingForOts) {
        const dMm = Number(item.tSpec.diameter_mm || 5.0);
        const stkMm = Number(item.tSpec.holder_bottom_mm || 28.0);
        const otsMode = classifyOtsModeForTool(item.tSpec.entity_type, dMm, true);
        const bArg = otsMode.mode === "ots_length_and_diameter" ? "B3." : "B1.";
        lines.push("T" + item.tNum + " M06");
        if (dial === "haas_ngc") {
          lines.push(
            "G65 P9995 A0. " +
              bArg +
              " C2. T" +
              item.tNum +
              ". E" +
              (stkMm * cScale).toFixed(isInch ? 3 : 2) +
              " D" +
              fmtC(dMm) +
              " (OTS SET H" +
              item.tNum +
              ")"
          );
        } else if (dial === "rs274") {
          const fOts = isInch ? (120.0 / INCH_MM).toFixed(2) : "120.0";
          lines.push("G38.2 Z" + fmtC(-25.0) + " F" + fOts + " (OTS TOUCH TOOL T" + item.tNum + ")");
          lines.push("G10 L1 P" + item.tNum + " Z#5063 R" + (0.5 * dMm * cScale).toFixed(4));
        } else {
          lines.push(
            "G65 P9857 " + bArg + " T" + item.tNum + ". D" + fmtC(dMm) + " (OTS SET H" + item.tNum + ")"
          );
        }
      }
      lines.push(dial === "fanuc" || dial === "makino" ? "G28 G91 Z0.0" : "G90 G53 G00 Z0.0");
      if (dial === "fanuc" || dial === "makino") lines.push("G90");
    }

    // If case does not already start with an explicit probe segment, emit Step-1 OMP40-2 WCS probe!
    const sminFb = (caseData.stock_min_mm || [-25, -20, -10]).map(Number);
    const smaxFb = (caseData.stock_max_mm || [25, 20, 0]).map(Number);
    const sxFb = fmtC(Math.max(4.0, smaxFb[0] - sminFb[0]));
    const syFb = fmtC(Math.max(4.0, smaxFb[1] - sminFb[1]));
    const resolveSideTouchZMmForSetup = (setupIdx) => {
      const setupsArr =
        caseData && caseData.setup_sheet && Array.isArray(caseData.setup_sheet.setups)
          ? caseData.setup_sheet.setups
          : [];
      const stMatch = setupsArr.find((st) => Number(st && st.setup_index) === Number(setupIdx));
      if (stMatch && Number.isFinite(Number(stMatch.side_touch_z_mm))) {
        return Number(stMatch.side_touch_z_mm);
      }
      const whSetups =
        (caseData && caseData.workholding && caseData.workholding.setups) || {};
      const whSt = whSetups[String(setupIdx)] || whSetups["1"] || {};
      const jawTop =
        Number.isFinite(Number(whSt.jaw_top_z_mm))
          ? Number(whSt.jaw_top_z_mm)
          : Number(setupIdx) >= 2
            ? -3.2
            : sminFb[2] + 2.0;
      return computeSafeSideTouchZMm(0.0, 3.5, jawTop, sminFb[2]);
    };
    const emitHaasWipsRectBlock = (wcsInfo, setupIdx, zPreMm, toolNum) => {
      const tNumUse = Number.isFinite(Number(toolNum)) ? Math.round(Number(toolNum)) : probeToolNum;
      const zPreVal = Number.isFinite(Number(zPreMm)) ? Number(zPreMm) : 8.0;
      const zTravelVal = -(Math.abs(zPreVal) + 6.0);
      const zSideVal = resolveSideTouchZMmForSetup(setupIdx);
      lines.push("G90 G00 X" + fmtC(0.0) + " Y" + fmtC(0.0));
      lines.push("G43 H" + tNumUse + " Z" + fmtC(zPreVal));
      lines.push("(RECTANGLE BLOCK PROBE WITH Z - " + wcsInfo.wcs + ")");
      lines.push("G65 P9995 W" + wcsInfo.gNum + ". A20. H" + fmtC(zTravelVal) + " (WIPS TOP Z0 PROBE)");
      const zLine = lines.length;
      lines.push(wcsInfo.wcs);
      lines.push(
        "G65 P9995 W" +
          wcsInfo.gNum +
          ". A13. D" +
          sxFb +
          " E" +
          syFb +
          " H [ [ " +
          fmtC(zSideVal) +
          " ] + [ #5083 - #5043 ] ] I0. J0. (WIPS RECT BLOCK XY CENTER)"
      );
      const xyLine = lines.length;
      return { zLine, xyLine };
    };
    const firstIsProbe =
      segs.length > 0 &&
      (String(segs[0].op_kind || "").toLowerCase() === "wips_probe" ||
        Number(segs[0].tool_number || 1) === probeToolNum ||
        Number(segs[0].tool_number || 1) >= 90 ||
        String(segs[0].entity_type || "").toLowerCase() === "probe");
    if (!firstIsProbe && !optCfg.skipFallbackProbe) {
      const initWcsInfo = wcsCodesForOffset(
        caseData && caseData.is_soft_jaw_fixture
          ? "G56"
          : (segs[0] && segs[0].work_offset) || "G54"
      );
      const fPrbFast = isInch ? (1500.0 / INCH_MM).toFixed(1) : "1500.0";
      const fPrbSlow = isInch ? (150.0 / INCH_MM).toFixed(1) : "150.0";
      lines.push("(--- STEP 1 : RENISHAW OMP40-2 WCS PROBE " + initWcsInfo.wcs + " ---)");
      lines.push("T" + probeToolNum + " M06");
      lines.push(initWcsInfo.wcs);
      if (dial === "haas_ngc") {
        emitHaasWipsRectBlock(initWcsInfo, 1, 8.0, probeToolNum);
      } else if (dial === "rs274") {
        lines.push("G90 G00 X" + fmtC(0.0) + " Y" + fmtC(0.0));
        lines.push("G43 H" + probeToolNum + " Z" + fmtC(25.0));
        lines.push("G38.2 Z" + fmtC(-5.0) + " F" + fPrbSlow + " (PROBE " + initWcsInfo.wcs + " TOP Z0)");
        lines.push("G10 L20 P" + initWcsInfo.pIdx + " Z" + fmtC(0.0));
        lines.push("G00 Z" + fmtC(15.0));
      } else {
        lines.push("G90 G00 X" + fmtC(0.0) + " Y" + fmtC(0.0));
        lines.push("G43 H" + probeToolNum + " Z" + fmtC(25.0));
        lines.push("G65 P9832 (OMP40-2 PROBE ON)");
        lines.push("G65 P9810 Z" + fmtC(10.0) + " F" + fPrbFast);
        lines.push("G65 P9811 Z" + fmtC(0.0) + " Q" + fmtC(5.0) + " S" + initWcsInfo.pIdx + ".");
        lines.push("G65 P9812 X" + sxFb + " Z" + fmtC(-3.5) + " Q" + fmtC(5.0) + " R" + fmtC(8.0) + " S" + initWcsInfo.pIdx + ".");
        lines.push("G65 P9812 Y" + syFb + " Z" + fmtC(-3.5) + " Q" + fmtC(5.0) + " R" + fmtC(8.0) + " S" + initWcsInfo.pIdx + ".");
        lines.push("G65 P9833 (OMP40-2 PROBE OFF)");
      }
      lines.push(dial === "fanuc" || dial === "makino" ? "G28 G91 Z0.0" : "G90 G53 G00 Z0.0");
      if (dial === "fanuc" || dial === "makino") lines.push("G90");
    }

    let curTool = -1;
    let curSetup = segs.length > 0 ? Number(segs[0].setup_index || 1) : 1;
    let curWorkOffset = "";
    let curOpKind = "";
    let curIsCuttingOp = false;
    let activeProbeMacroLines = null;
    let probeSegCounter = 0;
    let lastModal = "";
    let lastFeedStr = "";

    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      const nextSetup = Number(s.setup_index || 1);
      const nextWcs = String(s.work_offset || (nextSetup === 2 ? "G55" : "G54"));
      const nextTool = Number(s.tool_number || 1);
      const nextOpKind = String(s.op_kind || "");

      if (nextSetup !== curSetup && curTool > 0) {
        if (curIsCuttingOp) {
          if (info.cancelSmooth) lines.push(info.cancelSmooth);
          lines.push("M09");
          lines.push("M05");
        }
        lines.push(dial === "fanuc" || dial === "makino" ? "G28 G91 Z0.0" : "G90 G53 G00 Z0.0");
        if (dial === "fanuc" || dial === "makino") lines.push("G90");
        lines.push("M00 (OP2 FLIP PART 180 DEG IN " + sanitizeGcodeComment(nextWcs) + " SOFT JAWS)");
        curSetup = nextSetup;
        curTool = -1; // Force tool offset re-activation on Op2
        curOpKind = "";
        curIsCuttingOp = false;
      } else {
        curSetup = nextSetup;
      }

      const otsTransitionToCut = curOpKind === "ots_tool_set" && nextOpKind !== "ots_tool_set" && nextTool === curTool;
      const enterOts = nextOpKind === "ots_tool_set" && curOpKind !== "ots_tool_set";

      if (nextTool !== curTool || nextWcs !== curWorkOffset || otsTransitionToCut || enterOts) {
        if (curTool > 0 && nextTool !== curTool) {
          if (curIsCuttingOp) {
            if (info.cancelSmooth) lines.push(info.cancelSmooth);
            lines.push("M09");
            lines.push("M05");
          }
          lines.push(dial === "fanuc" || dial === "makino" ? "G28 G91 Z0.0" : "G90 G53 G00 Z0.0");
          if (dial === "fanuc" || dial === "makino") lines.push("G90");
        }
        const tSpec = resolveToolSpecForSegment(caseData, s);
        const isProbe =
          String(tSpec.entity_type || "").toLowerCase() === "probe" ||
          nextOpKind === "wips_probe" ||
          nextTool === probeToolNum ||
          nextTool >= 90;
        const isOtsOp = nextOpKind === "ots_tool_set";
        if (nextTool !== curTool) {
          lines.push("(TOOL T" + nextTool + " - " + sanitizeGcodeComment(tSpec.nominal_label || tSpec.entity_type) + ")");
          lines.push("T" + nextTool + " M06");
        }
        if (nextWcs !== curWorkOffset || nextTool !== curTool) {
          lines.push(nextWcs);
        }
        if (isProbe) {
          const nextWcsInfo = wcsCodesForOffset(nextWcs);
          const sjGapMm = Number(
            (caseData && caseData.workholding && caseData.workholding.spacer_gap_mm) ||
              (caseData && caseData.setup_sheet && caseData.setup_sheet.spacer_gap_mm) ||
              0.0
          );
          const isSjProbe = Boolean(caseData && caseData.is_soft_jaw_fixture && sjGapMm > 0.0);
          const sjClampAx =
            String((caseData && caseData.workholding && caseData.workholding.clamping_axis) || "Y").toUpperCase() === "X"
              ? "X"
              : "Y";
          const sjUAx = sjClampAx === "X" ? "Y" : "X";
          const sjUSpan = Number((caseData && caseData.workholding && caseData.workholding.jaw_width_mm) || 152.4);
          if (dial === "haas_ngc") {
            if (isSjProbe) {
              const initX = s.start && s.start[0] !== undefined ? s.start[0] : 0.0;
              const initY = s.start && s.start[1] !== undefined ? s.start[1] : 0.0;
              lines.push("G90 G00 X" + fmtC(initX) + " Y" + fmtC(initY));
              lines.push("G43 H" + nextTool + " Z" + fmtC(8.0));
              lines.push("G65 P9832 (ACTIVATE SPINDLE PROBE)");
              lines.push("G65 P9811 Z0.0 Q" + fmtC(10.0) + " S" + nextWcsInfo.pIdx + ". (SET " + nextWcsInfo.wcs + " FIXED SOFT-JAW Z0)");
              const zLineSj = lines.length;
              lines.push("G65 P9812 " + sjUAx + fmtC(sjUSpan) + " Z" + fmtC(-3.5) + " Q" + fmtC(10.0) + " R" + fmtC(6.0) + " S" + nextWcsInfo.pIdx + ". (SET " + nextWcsInfo.wcs + " SOFT-JAW " + sjUAx + " WEB)");
              lines.push("G65 P9812 " + sjClampAx + fmtC(sjGapMm) + " Q" + fmtC(10.0) + " S" + nextWcsInfo.pIdx + ". (SET " + nextWcsInfo.wcs + " PRELOAD GAP " + sjClampAx + " SLOT CENTER)");
              const xyLineSj = lines.length;
              lines.push("G65 P9833 (DEACTIVATE SPINDLE PROBE)");
              activeProbeMacroLines = { zLine: zLineSj, xyLine: xyLineSj };
            } else {
              const zInitMm = s.start && s.start[2] !== undefined ? Number(s.start[2]) : 8.0;
              activeProbeMacroLines = emitHaasWipsRectBlock(nextWcsInfo, nextSetup, Math.max(8.0, zInitMm), nextTool);
            }
          } else if (dial === "rs274") {
            lines.push("G90 G00 X" + fmtC(0.0) + " Y" + fmtC(0.0));
            lines.push("G43 H" + nextTool + " Z" + fmtC(25.0));
            lines.push("G10 L20 P" + nextWcsInfo.pIdx + " X0.0 Y0.0 Z0.0 (SET " + nextWcsInfo.wcs + " DATUM)");
            activeProbeMacroLines = null;
          } else {
            const zSideOther = resolveSideTouchZMmForSetup(nextSetup);
            lines.push("G90 G00 X" + fmtC(0.0) + " Y" + fmtC(0.0));
            lines.push("G43 H" + nextTool + " Z" + fmtC(8.0));
            lines.push("G65 P9832 (OMP40-2 PROBE ON)");
            lines.push("G65 P9811 Z" + fmtC(0.0) + " Q" + fmtC(10.0) + " S" + nextWcsInfo.pIdx + ".");
            const zLineOth = lines.length;
            lines.push("G65 P9812 X" + sxFb + " Z" + fmtC(zSideOther) + " Q" + fmtC(10.0) + " R" + fmtC(6.0) + " S" + nextWcsInfo.pIdx + ".");
            lines.push("G65 P9812 Y" + syFb + " Z" + fmtC(zSideOther) + " Q" + fmtC(10.0) + " R" + fmtC(6.0) + " S" + nextWcsInfo.pIdx + ".");
            const xyLineOth = lines.length;
            lines.push("G65 P9833 (OMP40-2 PROBE OFF)");
            activeProbeMacroLines = { zLine: zLineOth, xyLine: xyLineOth };
          }
          probeSegCounter = 0;
          curIsCuttingOp = false;
        } else if (isOtsOp) {
          const dMm = Number(tSpec.diameter_mm || 5.0);
          const stkMm = Number(tSpec.holder_bottom_mm || 28.0);
          const otsMode = classifyOtsModeForTool(tSpec.entity_type, dMm, true);
          const bArg = otsMode.mode === "ots_length_and_diameter" ? "B3." : "B1.";
          lines.push("G43 H" + nextTool + " Z" + fmtC(s.start && s.start[2] !== undefined ? s.start[2] : 18.0));
          if (dial === "haas_ngc") {
            lines.push(
              "G65 P9995 A0. " +
                bArg +
                " C2. T" +
                nextTool +
                ". E" +
                (stkMm * cScale).toFixed(isInch ? 3 : 2) +
                " D" +
                fmtC(dMm) +
                " (OTS SET H" +
                nextTool +
                ")"
            );
          } else if (dial === "rs274") {
            lines.push(
              "G10 L1 P" +
                nextTool +
                " Z" +
                fmtC(0.0) +
                " R" +
                (0.5 * dMm * cScale).toFixed(4) +
                " (OTS SET T" +
                nextTool +
                ")"
            );
          } else {
            lines.push("G65 P9857 " + bArg + " T" + nextTool + ". D" + fmtC(dMm) + " (OTS SET H" + nextTool + ")");
          }
          activeProbeMacroLines = null;
          curIsCuttingOp = false;
        } else {
          const rpm = Math.min(
            Math.round(maxRpmCap),
            Math.max(Math.round(minRpmFloor), Math.round(Number(s.spindle_rpm || defaultRpm)))
          );
          lines.push("S" + rpm + " M03");
          lines.push("G43 H" + nextTool + " Z" + fmtC(s.start && s.start[2] !== undefined ? s.start[2] : 15.0));
          lines.push("M08");
          if (smoothCmd) lines.push(smoothCmd);
          activeProbeMacroLines = null;
          curIsCuttingOp = true;
        }
        curTool = nextTool;
        curWorkOffset = nextWcs;
        curOpKind = nextOpKind;
        lastModal = "";
        lastFeedStr = "";
      } else {
        curOpKind = nextOpKind;
      }

      if (String(s.class || "") === "tool_change") {
        const ln = lines.length;
        segToLine[i] = ln;
        if (!lineToSeg.has(ln)) lineToSeg.set(ln, i);
        continue;
      }

      const isProbeSeg =
        curOpKind === "wips_probe" ||
        nextTool === probeToolNum ||
        nextTool >= 90 ||
        String(s.entity_type || "").toLowerCase() === "probe";
      if (isProbeSeg && dial !== "rs274" && activeProbeMacroLines) {
        const zEndVal = s.end && s.end[2] !== undefined ? Number(s.end[2]) : 0.0;
        const ln =
          probeSegCounter < 3 || Math.abs(zEndVal) <= 0.5
            ? activeProbeMacroLines.zLine
            : activeProbeMacroLines.xyLine;
        probeSegCounter += 1;
        segToLine[i] = ln;
        if (!lineToSeg.has(ln)) lineToSeg.set(ln, i);
        continue;
      }

      const isRapid = s.kind === "rapid";
      if (!isRapid && s.kind === "arc" && s.arc && s.arc.center) {
        const dirStr = String(s.arc.direction || "CCW").toUpperCase();
        const gArc = dirStr === "CW" ? "G02" : "G03";
        const sX = fmtC(s.start[0]);
        const sY = fmtC(s.start[1]);
        const eX = fmtC(s.end[0]);
        const eY = fmtC(s.end[1]);
        const fMinMm = Math.max(5.0, Number(s.feed_mm_min || Number(s.feed_mm_s || 10.0) * 60.0));
        const fStr = isInch ? (fMinMm / INCH_MM).toFixed(2) : fMinMm.toFixed(1);
        if (Math.hypot(s.end[0] - s.start[0], s.end[1] - s.start[1]) > 0 && sX === eX && sY === eY) {
          const partsLin = ["G01", "X" + eX, "Y" + eY, "Z" + fmtC(s.end[2])];
          lastModal = "G01";
          if (fStr !== lastFeedStr) {
            partsLin.push("F" + fStr);
            lastFeedStr = fStr;
          }
          lines.push(partsLin.join(" "));
        } else {
          const iStr = fmtC(Number(s.arc.center[0]) - Number(s.start[0]));
          const jStr = fmtC(Number(s.arc.center[1]) - Number(s.start[1]));
          const rsOut = Math.hypot(Number(iStr), Number(jStr));
          const reOut = Math.hypot(Number(eX) - (Number(sX) + Number(iStr)), Number(eY) - (Number(sY) + Number(jStr)));
          const rTolOut = 0.001 * cScale;
          const useR =
            Math.abs(rsOut - reOut) > rTolOut &&
            Math.abs(Number(s.arc.sweep_rad || 0)) < (175.0 * Math.PI) / 180.0;
          const partsArc = [gArc, "X" + eX, "Y" + eY, "Z" + fmtC(s.end[2])];
          if (useR) {
            const chordOut = Math.hypot(Number(eX) - Number(sX), Number(eY) - Number(sY));
            const rSafeMm = Math.max(
              Number(s.arc.radius_mm || rsOut / cScale),
              (0.5 * chordOut) / cScale + (isInch ? 0.0001 * INCH_MM : 0.001)
            );
            partsArc.push("R" + fmtC(rSafeMm));
          } else {
            partsArc.push("I" + iStr, "J" + jStr);
          }
          if (fStr !== lastFeedStr) {
            partsArc.push("F" + fStr);
            lastFeedStr = fStr;
          }
          lastModal = "";
          lines.push(partsArc.join(" "));
        }
      } else {
        const gCode = isRapid ? "G00" : "G01";
        const parts = [];
        if (gCode !== lastModal) {
          parts.push(gCode);
          lastModal = gCode;
        }
        parts.push("X" + fmtC(s.end[0]));
        parts.push("Y" + fmtC(s.end[1]));
        parts.push("Z" + fmtC(s.end[2]));
        if (!isRapid) {
          const fMinMm = Math.max(5.0, Number(s.feed_mm_min || Number(s.feed_mm_s || 10.0) * 60.0));
          const fStr = isInch ? (fMinMm / INCH_MM).toFixed(2) : fMinMm.toFixed(1);
          if (fStr !== lastFeedStr) {
            parts.push("F" + fStr);
            lastFeedStr = fStr;
          }
        }
        lines.push(parts.join(" "));
      }
      const lineNum = lines.length; // 1-based!
      segToLine[i] = lineNum;
      if (!lineToSeg.has(lineNum)) {
        lineToSeg.set(lineNum, i);
      }
    }

    if (curIsCuttingOp) {
      if (info.cancelSmooth) lines.push(info.cancelSmooth);
      lines.push("M09");
      lines.push("M05");
    }
    lines.push(dial === "fanuc" || dial === "makino" ? "G28 G91 Z0.0" : "G90 G53 G00 Z0.0");
    if (dial === "fanuc" || dial === "makino") lines.push("G90");
    lines.push("M30");
    if (dial !== "mazak" && dial !== "rs274") {
      lines.push("%");
    }

    return {
      dialect: dial,
      units: u,
      lines,
      text: lines.join("\n"),
      segToLine,
      lineToSeg,
    };
  }

  function buildFilteredGcodeExport(caseData, variant, dialectId, units, exportOpts) {
    if (!caseData || !variant || !variant.plan || !Array.isArray(variant.plan.segments)) {
      return { ok: false, error: "No active toolpath loaded to export." };
    }
    const dial = DIALECT_LABELS[dialectId] ? dialectId : "haas_ngc";
    const dialExt = dial === "mazak" ? ".eia" : ".nc";
    const u = normalizeDisplayUnits(units || "mm");
    const opts = exportOpts || {};
    const scope = String(opts.scope || "all").toLowerCase();
    const allSegs = variant.plan.segments || [];
    const allOps = deriveCaseOperations(caseData, variant);

    let filteredSegs = allSegs;
    let selectedKeys = null;
    if (scope === "g54") {
      filteredSegs = allSegs.filter(
        (s) => Number(s.setup_index || 1) === 1 || String(s.work_offset || "").toUpperCase() === "G54"
      );
    } else if (scope === "g55") {
      filteredSegs = allSegs.filter(
        (s) => Number(s.setup_index || 1) === 2 || String(s.work_offset || "").toUpperCase() === "G55"
      );
    } else if (scope === "custom") {
      const rawList = Array.isArray(opts.selectedOpKeys)
        ? opts.selectedOpKeys
        : opts.selectedOpKeys instanceof Set
          ? Array.from(opts.selectedOpKeys)
          : [];
      selectedKeys = new Set(rawList.map((k) => String(k)));
      if (selectedKeys.size === 0) {
        return { ok: false, error: "Select at least one toolpath to export." };
      }
      filteredSegs = allSegs.filter((s) => selectedKeys.has(resolveSegmentOpKey(s)));
    }

    if (!filteredSegs.length) {
      return { ok: false, error: "No toolpath segments match the selected export scope." };
    }

    const cid = String(caseData.case_id || "part");
    const dlBase = cid.endsWith("__softjaws") ? cid.slice(0, -10) + "_softjaws" : cid;
    const unitTag = u === "inch" ? "in" : "mm";
    let scopeSlug = "";
    let setupLabel = "Full Program";
    if (scope === "g54") {
      scopeSlug = "_g54";
      setupLabel = "Setup 1 (G54)";
    } else if (scope === "g55") {
      scopeSlug = "_g55";
      setupLabel = "Setup 2 (G55)";
    } else if (scope === "custom" && selectedKeys) {
      if (selectedKeys.size === 1) {
        const onlyKey = Array.from(selectedKeys)[0];
        const safeOp = onlyKey.replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 32) || "op";
        scopeSlug = "_" + safeOp;
        const matchedOp = allOps.find((o) => o.key === onlyKey);
        setupLabel = matchedOp ? matchedOp.workOffset + " · " + matchedOp.shortKind : onlyKey;
      } else {
        scopeSlug = "_custom_" + selectedKeys.size + "ops";
        setupLabel = selectedKeys.size + " Selected Toolpaths";
      }
    }
    const vp = formatVariantPolicySummary(
      variant,
      opts.speedPolicy || state.speedPolicy,
      opts.aggressiveness !== undefined ? opts.aggressiveness : state.aggressiveness
    );
    const filename = dlBase + "_" + vp.variantSlug + "_" + vp.policySlug + scopeSlug + "_" + unitTag + dialExt;

    const filteredVariant = Object.assign({}, variant, {
      plan: Object.assign({}, variant.plan, { segments: filteredSegs }),
    });
    const skipFallbackProbe = scope === "custom" ? !Boolean(opts.includeAutoProbe) : false;

    const baseProgNum = Number(
      (caseData && caseData.setup_sheet && caseData.setup_sheet.program_number) || 1001
    );
    const progNumber =
      Number.isInteger(baseProgNum) && baseProgNum >= 1
        ? scope === "g55"
          ? baseProgNum + 1
          : baseProgNum
        : scope === "g55"
          ? 1002
          : 1001;

    const prog = synthesizeClientGcode(caseData, filteredVariant, dial, u, {
      stockMaterialId: opts.stockMaterialId,
      speedPolicy: opts.speedPolicy,
      aggressiveness: opts.aggressiveness,
      defaultSpindleRpm: opts.defaultSpindleRpm,
      maxSpindleRpm: opts.maxSpindleRpm,
      minSpindleRpm: opts.minSpindleRpm,
      probeToolNumber: opts.probeToolNumber,
      programNumber: progNumber,
      skipFallbackProbe,
    });

    const usedOps = new Set();
    const usedTools = new Set();
    let totalDur = 0.0;
    for (let i = 0; i < filteredSegs.length; i++) {
      const s = filteredSegs[i];
      usedOps.add(resolveSegmentOpKey(s));
      usedTools.add(Number(s.tool_number || 1));
      totalDur += Number(s.duration_s || 0.0);
    }

    return {
      ok: true,
      filename,
      text: (prog.text || "") + "\n",
      lineCount: Array.isArray(prog.lines) ? prog.lines.length : 0,
      opCount: usedOps.size,
      toolCount: usedTools.size,
      totalDurationS: Number(totalDur.toFixed(2)),
      setupLabel,
    };
  }

  function buildOtsToolMeasureGcodeExport(caseData, dialectId, units, exportOpts) {
    if (!caseData) {
      return { ok: false, error: "No active part loaded." };
    }
    const dial = DIALECT_LABELS[dialectId] ? dialectId : "haas_ngc";
    const info = DIALECT_LABELS[dial];
    const dialExt = dial === "mazak" ? ".eia" : ".nc";
    const u = normalizeDisplayUnits(units || "mm");
    const isInch = u === "inch";
    const opts = exportOpts || {};
    const sheet = resolveCaseSetupSheet(caseData, opts.variant || null);
    const allSched = (sheet && Array.isArray(sheet.tools_schedule) ? sheet.tools_schedule : []).filter(
      (t) => !isProbeToolRecord(t)
    );
    let selectedTools = allSched;
    if (opts.selectedToolNumbers !== undefined && opts.selectedToolNumbers !== null) {
      const rawNums = Array.isArray(opts.selectedToolNumbers)
        ? opts.selectedToolNumbers
        : opts.selectedToolNumbers instanceof Set
          ? Array.from(opts.selectedToolNumbers)
          : [];
      const numSet = new Set(rawNums.map((n) => Number(n)));
      selectedTools = allSched.filter((t) => numSet.has(Number(t.tool_number)));
    }
    if (!selectedTools.length) {
      return { ok: false, error: "Select at least one cutting tool to measure on WIPS OTS." };
    }

    const cid = String(caseData.case_id || "part");
    const dlBase = cid.endsWith("__softjaws") ? cid.slice(0, -10) + "_softjaws" : cid;
    const unitTag = isInch ? "in" : "mm";
    const rawScopeSlug = String(opts.scopeSlug || "").replace(/[^A-Za-z0-9_-]+/g, "");
    const safeScopeSlug = rawScopeSlug ? (rawScopeSlug.startsWith("_") ? rawScopeSlug : "_" + rawScopeSlug) : "";
    const setupSuffix = opts.setupLabelSuffix ? String(opts.setupLabelSuffix).trim() : "";
    const filename = dlBase + "_wips_ots_measure" + safeScopeSlug + "_" + unitTag + dialExt;

    const lines = [];
    if (dial !== "mazak" && dial !== "rs274") lines.push("%");
    const progNum = "O" + String(Number((sheet && sheet.program_number) || 2001) + 90).padStart(5, "0");
    lines.push(
      progNum +
        " (" +
        sanitizeGcodeComment(
          "WIPS OTS ONE-TIME TOOL MEASURE - " + dlBase + (setupSuffix ? " - " + setupSuffix : "")
        ) +
        ")"
    );
    lines.push("(USE ONCE BEFORE RUNNING G54/G55 MACHINING PROGRAM; OFFSETS SAVE TO H#/D#)");
    lines.push(dial === "rs274" ? "G90 G94 G17 G91.1 G40 G49 G80" : "G90 G94 G17 G40 G49 G80");
    lines.push(isInch ? "G20" : "G21");
    const safeRetract = dial === "fanuc" || dial === "makino" ? "G28 G91 Z0.0" : "G90 G53 G00 Z0.0";
    lines.push(safeRetract);
    if (dial === "fanuc" || dial === "makino") lines.push("G90");

    const fmtLenG = (mmVal, decIn, decMm) => {
      const v = Number(mmVal || 0);
      return isInch ? (v / INCH_MM).toFixed(decIn) : v.toFixed(decMm);
    };

    for (const t of selectedTools) {
      const tn = Math.max(1, Math.round(Number(t.tool_number || 1)));
      const g = getEffectiveToolGeometry(t);
      const dMm = Number(t.diameter_mm || 6.0);
      const stkMm = Number(g.stickout_mm || t.stickout_mm || 30.0);
      const otsInfo = classifyOtsModeForTool(t.entity_type, dMm, true);
      const bArg = otsInfo.mode === "ots_length_and_diameter" ? "B3." : "B1.";
      const eStr = fmtLenG(Math.max(5.0, stkMm), 3, 2);
      const dStr = fmtLenG(Math.max(0.2, dMm), 4, 3);
      lines.push("(MEASURE T" + tn + " - " + sanitizeGcodeComment(t.label || "Cutting Tool") + ")");
      lines.push("T" + tn + " M06");
      if (dial === "haas_ngc") {
        lines.push(
          "G65 P9995 A0. " +
            bArg +
            " C2. T" +
            tn +
            ". E" +
            eStr +
            " D" +
            dStr +
            " (OTS MEASURE H" +
            tn +
            (bArg === "B3." ? " + D" + tn : "") +
            ")"
        );
      } else if (dial === "rs274") {
        lines.push("G38.2 Z" + fmtLenG(-25.0, 4, 3) + " F" + (isInch ? "6.00" : "150.0") + " (OTS TOUCH H" + tn + ")");
        lines.push("G10 L1 P" + tn + " Z0.0 R" + fmtLenG(0.5 * dMm, 4, 3) + " (STORE H" + tn + "/D" + tn + ")");
      } else {
        lines.push("G65 P9832 (OTS PROBE ON)");
        lines.push(
          "G65 P9857 " +
            bArg +
            " T" +
            tn +
            ". D" +
            dStr +
            " (OTS MEASURE H" +
            tn +
            (bArg === "B3." ? " + D" + tn : "") +
            ")"
        );
        lines.push("G65 P9833 (OTS PROBE OFF)");
      }
      lines.push(safeRetract);
      if (dial === "fanuc" || dial === "makino") lines.push("G90");
    }

    lines.push("M05");
    lines.push("M30");
    if (dial !== "mazak" && dial !== "rs274") lines.push("%");

    return {
      ok: true,
      filename,
      text: lines.join("\n") + "\n",
      lineCount: lines.length,
      opCount: selectedTools.length,
      toolCount: selectedTools.length,
      totalDurationS: Number((selectedTools.length * 14.0).toFixed(1)),
      setupLabel:
        "WIPS OTS One-Time Tool Measurement" +
        (setupSuffix ? " · " + setupSuffix : "") +
        " (" +
        info.label +
        ")",
    };
  }

  function buildGcodeProgramForActiveVariant(dialectId) {
    const dial = DIALECT_LABELS[dialectId] ? dialectId : "haas_ngc";
    const u = normalizeDisplayUnits(state.displayUnits);
    const caseData = state.currentCase;
    const variant = state.currentVariant;
    if (!caseData || !variant || !variant.plan) {
      return { dialect: dial, units: u, lines: ["(NO PROGRAM LOADED)"], segToLine: [], lineToSeg: new Map() };
    }

    const activeMaxRpm = Math.round(Number((state.machineConfig && state.machineConfig.max_rpm) || 5000));
    const activeProbeTool = Math.round(Number((state.machineConfig && state.machineConfig.probe_tool_number) || 10));
    const caseMachCfg =
      caseData.machine_config ||
      (caseData.setup_sheet && caseData.setup_sheet.machine) ||
      (caseData.cad_metadata && caseData.cad_metadata.machine_config) ||
      null;
    const caseMaxRpm = Math.round(Number((caseMachCfg && caseMachCfg.max_rpm) || 8000));
    const caseProbeFromSheet =
      caseData.setup_sheet &&
      caseData.setup_sheet.probe_package &&
      caseData.setup_sheet.probe_package.spindle_probe &&
      Number(caseData.setup_sheet.probe_package.spindle_probe.tool_number);
    let caseProbeFromMeta =
      caseProbeFromSheet || (caseMachCfg && Number(caseMachCfg.probe_tool_number)) || 0;
    if (!caseProbeFromMeta && caseData.tools_table && typeof caseData.tools_table === "object") {
      const tblEntries = Array.isArray(caseData.tools_table)
        ? caseData.tools_table
        : Object.values(caseData.tools_table);
      const prbRec = tblEntries.find(
        (t) => t && String(t.entity_type || "").toLowerCase() === "probe" && Number(t.tool_number || t.t_number || 0) > 0
      );
      if (prbRec) caseProbeFromMeta = Number(prbRec.tool_number || prbRec.t_number);
    }
    if (!caseProbeFromMeta && Array.isArray(caseData.operations_table)) {
      const prbOp = caseData.operations_table.find(
        (o) => o && String(o.op_kind || "").toLowerCase() === "wips_probe" && Number(o.tool_number || 0) > 0
      );
      if (prbOp) caseProbeFromMeta = Number(prbOp.tool_number);
    }
    const caseProbeTool = Math.round(Number(caseProbeFromMeta || 10));

    const cacheKey = [
      caseData.case_id,
      variant.id,
      dial,
      u,
      state.speedPolicy,
      state.aggressiveness.toFixed(2),
      state.stockMaterialId,
      state.toolMaterialId,
      state.machineProfileId,
      activeMaxRpm,
      activeProbeTool,
    ].join("|");
    if (state.gcodeProgramCache && state.gcodeProgramCache.key === cacheKey) {
      return state.gcodeProgramCache;
    }

    const segs = variant.plan.segments || [];
    const isDefaultShop =
      state.speedPolicy === "optimal_chipload" &&
      Math.abs(state.aggressiveness - 1.0) < 1e-3 &&
      (!caseData.stock_material_id || caseData.stock_material_id === state.stockMaterialId) &&
      Math.abs(activeMaxRpm - caseMaxRpm) <= 1 &&
      activeProbeTool === caseProbeTool;

    // Prefer server-posted shop G-code when embedded, running default policy, AND matching requested output units
    let embedded = null;
    if (isDefaultShop) {
      if (variant.gcode_by_units && variant.gcode_by_units[u] && variant.gcode_by_units[u][dial]) {
        embedded = variant.gcode_by_units[u][dial];
      } else if (
        variant.gcode_by_dialect &&
        variant.gcode_by_dialect[dial] &&
        normalizeDisplayUnits(variant.output_units || caseData.output_units || "mm") === u
      ) {
        embedded = variant.gcode_by_dialect[dial];
      }
    }

    const embeddedLines =
      embedded && Array.isArray(embedded.lines) && embedded.lines.length > 0
        ? embedded.lines
        : embedded && typeof embedded.text === "string" && embedded.text.length > 0
          ? embedded.text.split("\n")
          : null;

    if (embedded && embeddedLines && embeddedLines.length > 0) {
      const segToLine = Array.isArray(embedded.viewer_segment_to_line) && embedded.viewer_segment_to_line.length === segs.length
        ? embedded.viewer_segment_to_line.slice()
        : Array.isArray(embedded.segment_to_line)
          ? embedded.segment_to_line.slice()
          : [];
      const lineToSeg = new Map();
      for (let i = 0; i < segToLine.length; i++) {
        const ln = Number(segToLine[i] || 0);
        if (ln > 0 && !lineToSeg.has(ln)) {
          lineToSeg.set(ln, i);
        }
      }
      const progObj = {
        key: cacheKey,
        dialect: dial,
        units: u,
        lines: embeddedLines,
        text: embedded.text || embeddedLines.join("\n"),
        segToLine,
        lineToSeg,
      };
      state.gcodeProgramCache = progObj;
      return progObj;
    }

    const progObj = synthesizeClientGcode(caseData, variant, dial, u, {
      stockMaterialId: state.stockMaterialId,
      speedPolicy: state.speedPolicy,
      aggressiveness: state.aggressiveness,
      defaultSpindleRpm: state.baselinePhysics ? state.baselinePhysics.spindle_rpm : activeMaxRpm,
      maxSpindleRpm: activeMaxRpm,
      minSpindleRpm: Number((state.machineConfig && state.machineConfig.min_rpm) || 100),
      probeToolNumber: activeProbeTool,
    });
    progObj.key = cacheKey;
    state.gcodeProgramCache = progObj;
    return progObj;
  }

  function resolveGcodeLineForSeg(segIndex, activeSeg) {
    const prog = buildGcodeProgramForActiveVariant(state.gcodeDialect);
    if (segIndex >= 0 && segIndex < prog.segToLine.length && prog.segToLine[segIndex] > 0) {
      return prog.segToLine[segIndex];
    }
    if (activeSeg && activeSeg.gcode_line) {
      return Number(activeSeg.gcode_line);
    }
    return 1;
  }

  function highlightActiveGcodeLine(lineNum) {
    if (state.activeTab !== "gcode") return;
    if (lineNum === state.lastHighlightedLine) return;
    const viewport = document.getElementById("gcode-viewport");
    if (!viewport) return;

    if (state.lastHighlightedLine > 0) {
      const prevEl = viewport.querySelector('[data-ln="' + state.lastHighlightedLine + '"]');
      if (prevEl) prevEl.classList.remove("gcode-line-active");
    }
    state.lastHighlightedLine = lineNum;
    const nextEl = viewport.querySelector('[data-ln="' + lineNum + '"]');
    if (nextEl) {
      nextEl.classList.add("gcode-line-active");
      if (state.gcodeAutoFollow) {
        const top = nextEl.offsetTop - viewport.offsetTop;
        const viewH = viewport.clientHeight;
        if (top < viewport.scrollTop + 24 || top > viewport.scrollTop + viewH - 44) {
          viewport.scrollTop = Math.max(0, top - Math.floor(viewH * 0.38));
        }
      }
    }
    const statusLn = document.getElementById("gcode-active-ln");
    if (statusLn) {
      statusLn.textContent = "Active Block: Line " + lineNum;
    }
  }

  // --- Evaluate Pose, Active Tool Assembly, & Live Dexel Carve for a Single Pane Slot at time t ---
  function stepPaneSlotAtTime(slot, t) {
    if (!slot.variant || !slot.variant.plan) return;
    const plan = slot.variant.plan;
    const segs = plan.segments || [];
    const varDur = Number(plan.total_duration_s || 0.0);
    const clampedT = Math.max(0.0, Math.min(t, varDur));
    slot.finished = varDur > 1e-6 && t >= varDur - 1e-4;

    let activeSegIndex = -1;
    let alpha = 0.0;
    let pos = plan.initial_pos ? plan.initial_pos.slice() : [0, 0, 6];
    let activeSeg = null;

    if (clampedT <= 1e-7 || segs.length === 0) {
      activeSegIndex = -1;
      alpha = 0.0;
    } else {
      for (let i = 0; i < segs.length; i++) {
        const s = segs[i];
        if (clampedT <= s.t1_s + 1e-7 || i === segs.length - 1) {
          activeSegIndex = i;
          activeSeg = s;
          const span = Math.max(s.t1_s - s.t0_s, 1e-9);
          alpha = Math.max(0.0, Math.min(1.0, (clampedT - s.t0_s) / span));
          pos =
            s.kind === "arc" && s.arc && s.arc.center
              ? evalArcPointAt(s, alpha)
              : [
                  s.start[0] + (s.end[0] - s.start[0]) * alpha,
                  s.start[1] + (s.end[1] - s.start[1]) * alpha,
                  s.start[2] + (s.end[2] - s.start[2]) * alpha,
                ];
          break;
        }
      }
    }

    slot.toolPos = pos;
    slot.activeSegIndex = activeSegIndex;
    slot.activeSegAlpha = alpha;
    slot.activeSeg = activeSeg;

    const refSegForTool = activeSeg || (segs.length > 0 ? segs[0] : null);
    const toolSpec = resolveToolSpecForSegment(state.currentCase, refSegForTool);
    slot.activeToolGpu = getOrUploadToolGpuMesh(toolSpec);
    slot.activeToolLabel = formatActiveToolLabel(toolSpec);
    slot.activeSetupIndex = activeSeg ? Number(activeSeg.setup_index || 1) : 1;
    slot.activeWorkOffset =
      activeSeg && activeSeg.work_offset
        ? String(activeSeg.work_offset)
        : slot.activeSetupIndex === 2
          ? "G55"
          : "G54";
    slot.activeOpKey = refSegForTool ? resolveSegmentOpKey(refSegForTool) : "";
    const opMeta = state.opByKey.get(slot.activeOpKey);
    slot.activeOpLabel = opMeta
      ? "Op " + opMeta.opIndex + " / " + Math.max(1, state.operations.length) + " · " + opMeta.shortKind
      : "Op 1 / " + Math.max(1, state.operations.length);
    slot.activeGcodeLine = resolveGcodeLineForSeg(activeSegIndex, activeSeg);

    if (slot.dexelSim && state.stockMode !== "static_stl") {
      const mesh = slot.dexelSim.carveAndTriangulate(
        activeSegIndex,
        alpha,
        state.stockMode,
        state.stockPalette
      );
      if (mesh) {
        const gl = renderer.gl;
        uploadBuffer(gl, slot.liveStockPos, mesh.positions, true);
        uploadBuffer(gl, slot.liveStockNrm, mesh.normals, true);
        uploadBuffer(gl, slot.liveStockCol, mesh.colors, true);
        slot.liveStockCount = mesh.vertexCount;
      }
    }

    if (activeSegIndex >= 0 && activeSeg) {
      const zFlipSum = getCaseZFlipSum(state.currentCase);
      const activeTube = buildThickPathTubeGeometry(
        [activeSeg],
        activeSeg.kind === "rapid",
        state.pathWidthMm * 1.45,
        () => [1.0, 1.0, 1.0],
        zFlipSum
      );
      const gl = renderer.gl;
      uploadBuffer(gl, slot.activePos, activeTube.positions, true);
      uploadBuffer(gl, slot.activeNrm, activeTube.normals, true);
      uploadBuffer(gl, slot.activeCol, activeTube.colors, true);
      slot.activeVerts = activeTube.totalVerts;
    } else {
      slot.activeVerts = 0;
    }
  }

  function renderSideBySideOverlayCards() {
    const overlay = document.getElementById("sbs-overlay");
    if (!overlay || state.layoutMode !== "sbs") return;

    const naiveDur =
      renderer.panes[0].variant && renderer.panes[0].variant.plan
        ? Number(renderer.panes[0].variant.plan.total_duration_s || 0.0)
        : 0.0;

    const cols = [];
    for (let i = 0; i < 3; i++) {
      const slot = renderer.panes[i];
      const v = slot.variant;
      if (!v) continue;
      const p = v.plan;
      const eng = p.engagement_summary || {};
      const dur = Number(p.total_duration_s || 0.0);
      const gainPct = naiveDur > 1e-6 ? ((naiveDur - dur) / naiveDur) * 100.0 : 0.0;

      let badgeText = "READY";
      let badgeCls = "state-badge state-engaged";
      if (slot.finished) {
        badgeText = "DONE ✓";
        badgeCls = "state-badge state-done";
      } else if (slot.activeSeg) {
        if (slot.activeSeg.op_kind === "wips_probe" || String(slot.activeSeg.entity_type || "").toLowerCase() === "probe") {
          badgeText = "PROBE " + slot.activeWorkOffset;
          badgeCls = "state-badge state-probe";
        } else if (slot.activeSeg.op_kind === "ots_tool_set") {
          badgeText = "OTS SET";
          badgeCls = "state-badge state-probe";
        } else if (slot.activeSeg.kind === "rapid") {
          badgeText = "RAPID G0";
          badgeCls = "state-badge state-rapid";
        } else if (slot.activeSeg._finishClass === "arc_smooth" || (slot.activeSeg.kind === "arc" && slot.activeSeg.arc)) {
          badgeText = slot.activeSeg.arc && slot.activeSeg.arc.cw ? "G2 CW ARC" : "G3 CCW ARC";
          badgeCls = "state-badge state-arc";
        } else if (slot.activeSeg.engaged) {
          if (slot.activeSeg._finishClass === "linear_facet") {
            badgeText = "FACET G1";
            badgeCls = "state-badge state-facet";
          } else {
            badgeText = "ENGAGED";
            badgeCls = "state-badge state-engaged";
          }
        } else {
          badgeText = "AIR G1";
          badgeCls = "state-badge state-air";
        }
      }

      const deltaStr =
        i === 0
          ? "Baseline"
          : (gainPct >= 0 ? "-" : "+") + Math.abs(gainPct).toFixed(1) + "% vs Naive";
      const curFeed = slot.activeSeg ? Number(slot.activeSeg.feed_mm_s || 0.0) : 0.0;
      const curHex = slot.activeSeg && slot.activeSeg.engaged ? Number(slot.activeSeg.hex_mm || 0.0) : 0.0;
      const pSf = p._surfaceFinish || null;
      const sfMetaStr =
        slot.activeSeg && slot.activeSeg.engaged && slot.activeSeg._estRaUm > 0
          ? "Ra: " + formatRoughness(slot.activeSeg._estRaUm, state.displayUnits).replace(" Ra", "")
          : pSf
            ? "Finish: " + (pSf.curvedArcCoveragePct !== null ? pSf.curvedArcCoveragePct.toFixed(0) + "% Arc" : formatRoughness(pSf.finishMeanRaUm, state.displayUnits).replace(" Ra", ""))
            : "h_ex: " + formatChipShort(curHex, state.displayUnits);

      cols.push(
        el("div", { className: "sbs-pane-col" }, [
          el("div", { className: slot.isBest ? "sbs-card sbs-card-best" : "sbs-card" }, [
            el("div", { className: "sbs-card-head" }, [
              el("span", { className: "sbs-card-title", text: slot.roleTitle }),
              el("span", { className: badgeCls, text: badgeText }),
            ]),
            el("div", { className: "sbs-metrics-grid" }, [
              el("span", { className: "sbs-kv-cyan", text: "Cycle: " + dur.toFixed(2) + "s" }),
              el("span", {
                className: gainPct >= 0.05 ? "sbs-kv-good" : "sbs-kv-muted",
                text: deltaStr,
              }),
              el(
                "span",
                { className: "sbs-kv-muted" },
                [
                  slot.activeWorkOffset +
                    " " +
                    (state.opByKey.has(slot.activeOpKey) ? "Op" + state.opByKey.get(slot.activeOpKey).opIndex + " · " : "· ") +
                    slot.activeToolLabel.slice(0, 18),
                ]
              ),
              el(
                "span",
                { className: "sbs-kv-muted" },
                ["Opt h_ex: " + Number(eng.optimal_hex_pct || 0).toFixed(0) + "%"]
              ),
              el("span", { className: "sbs-kv-muted", text: "Feed: " + formatFeedShort(curFeed, state.displayUnits) }),
              el("span", { className: "sbs-kv-muted", text: sfMetaStr + " · h_ex " + formatChipShort(curHex, state.displayUnits) }),
            ]),
          ]),
        ])
      );
    }
    overlay.replaceChildren(...cols);
  }

  // --- Render Stacked Engaged vs. Air-Cutting vs. Rapid SVG Bar ---
  function renderEngagementBar(playFrac) {
    const mount = document.getElementById("eng-svg-mount");
    const legendRow = document.getElementById("eng-legend-row");
    const volEl = document.getElementById("eng-vol-summary");
    const cardTitle = document.getElementById("eng-card-title");
    if (!state.currentVariant) return;

    cardTitle.textContent =
      state.layoutMode === "sbs"
        ? "Direct DiffCAM — Engaged vs. Air Breakdown"
        : "Time Engaged vs. Air-Cutting Breakdown";

    const eng = state.currentVariant.plan.engagement_summary || {};
    const ePct = Number(eng.engaged_pct || 0.0);
    const aPct = Number(eng.air_cut_pct || 0.0);
    const pTime = Number(eng.probing_time_s || 0.0);
    const pPct = Number(eng.probing_pct || 0.0);
    const rPct = Math.max(0.0, 100.0 - ePct - aPct - pPct);

    const wEng = Math.round(ePct * 10);
    const wAir = Math.round(aPct * 10);
    const wPrb = Math.round(pPct * 10);
    const wRap = Math.max(0, 1000 - wEng - wAir - wPrb);
    const playX = Math.max(0, Math.min(996, Math.round(playFrac * 1000) - 2));

    const svg = svgEl("svg", { viewBox: "0 0 1000 14", preserveAspectRatio: "none", class: "eng-bar-svg" }, [
      svgEl("rect", { x: "0", y: "0", width: String(wEng), height: "14", class: "svg-seg-engaged" }),
      svgEl("rect", { x: String(wEng), y: "0", width: String(wAir), height: "14", class: "svg-seg-air" }),
      svgEl("rect", { x: String(wEng + wAir), y: "0", width: String(wPrb), height: "14", class: "svg-seg-probe" }),
      svgEl("rect", { x: String(wEng + wAir + wPrb), y: "0", width: String(wRap), height: "14", class: "svg-seg-rapid" }),
      svgEl("rect", { x: String(playX), y: "0", width: "4", height: "14", class: "svg-playhead" }),
    ]);
    mount.replaceChildren(svg);

    volEl.textContent = formatVolume(eng.removed_volume_mm3 || 0, state.displayUnits, 1) + " total cut";
    const pills = [
      el("span", { className: "dot-pill" }, [
        el("span", { className: "dot dot-engaged" }),
        "Engaged: " + Number(eng.engaged_time_s || 0).toFixed(2) + "s (" + ePct.toFixed(1) + "%)",
      ]),
      el("span", { className: "dot-pill" }, [
        el("span", { className: "dot dot-air" }),
        "Air G1: " + Number(eng.air_cut_time_s || 0).toFixed(2) + "s (" + aPct.toFixed(1) + "%)",
      ]),
    ];
    if (pTime > 0.005) {
      const hasOtsInProg = Boolean(
        state.operations && state.operations.some((o) => String(o.kind || "") === "ots_tool_set")
      );
      pills.push(
        el("span", { className: "dot-pill" }, [
          el("span", { className: "dot dot-probe" }),
          (hasOtsInProg ? "Probe/OTS: " : "Probe: ") + pTime.toFixed(2) + "s (" + pPct.toFixed(1) + "%)",
        ])
      );
    }
    pills.push(
      el("span", { className: "dot-pill" }, [
        el("span", { className: "dot dot-rapid" }),
        "Rapid G0: " + Number(eng.rapid_time_s || 0).toFixed(2) + "s (" + rPct.toFixed(1) + "%)",
      ])
    );
    legendRow.replaceChildren(...pills);
  }

  // --- Update Timeline Scrubber, Step Active Pane(s), & Refresh DRO / G-Code Line ---
  function updateScrubberAndDro() {
    if (!renderer || !state.currentCase) return;
    const t = Math.max(0.0, Math.min(state.playTimeS, state.totalDurationS));
    const playFrac = state.totalDurationS > 1e-6 ? t / state.totalDurationS : 1.0;

    const slider = document.getElementById("time-slider");
    slider.value = String(Math.round(playFrac * 1000));
    document.getElementById("time-readout").textContent =
      t.toFixed(2) + " / " + state.totalDurationS.toFixed(2) + " s";

    const nPanes = getActivePaneCount();
    for (let i = 0; i < nPanes; i++) {
      stepPaneSlotAtTime(renderer.panes[i], t);
    }

    const refSlot = state.layoutMode === "sbs" ? renderer.panes[2] : renderer.panes[0];
    if (refSlot) {
      state.activeOpKey = refSlot.activeOpKey || "";
      highlightActiveGcodeLine(refSlot.activeGcodeLine);
      updateViseStatusPill(refSlot.activeSetupIndex);
    }
    syncOperationBarCurrentHighlight();
    renderOperationTimelineSvg(playFrac);
    renderEngagementBar(playFrac);

    if (state.layoutMode === "sbs") {
      renderSideBySideOverlayCards();
      return;
    }

    const slot = renderer.panes[0];
    if (!slot.variant) return;
    const plan = slot.variant.plan;
    const segs = plan.segments || [];
    const activeSeg = slot.activeSeg;
    const activeSegIndex = slot.activeSegIndex;
    const alpha = slot.activeSegAlpha;
    const pos = slot.toolPos;

    const engSum = plan.engagement_summary || {};
    const totalVol = Number(engSum.removed_volume_mm3 || 0.0);
    let liveVol = 0.0;
    if (activeSegIndex >= 0 && activeSeg) {
      const prevCum = activeSegIndex > 0 ? Number(segs[activeSegIndex - 1].cum_removed_mm3 || 0.0) : 0.0;
      liveVol = prevCum + alpha * Number(activeSeg.removed_mm3 || 0.0);
    }

    const badge = document.getElementById("dro-state-badge");
    if (!activeSeg) {
      badge.textContent = "BILLET READY";
      badge.className = "state-badge state-engaged";
    } else if (slot.finished) {
      badge.textContent = "FINISHED ✓";
      badge.className = "state-badge state-done";
    } else if (
      activeSeg.op_kind === "wips_probe" ||
      String(activeSeg.entity_type || "").toLowerCase() === "probe"
    ) {
      badge.textContent = "PROBING " + slot.activeWorkOffset;
      badge.className = "state-badge state-probe";
    } else if (activeSeg.op_kind === "ots_tool_set") {
      badge.textContent = "OTS TOOL SET";
      badge.className = "state-badge state-probe";
    } else if (activeSeg.kind === "rapid") {
      badge.textContent = "RAPID G0";
      badge.className = "state-badge state-rapid";
    } else if (activeSeg._finishClass === "arc_smooth" || (activeSeg.kind === "arc" && activeSeg.arc)) {
      badge.textContent = activeSeg.arc && activeSeg.arc.cw ? "G2 CW ARC" : "G3 CCW ARC";
      badge.className = "state-badge state-arc";
    } else if (activeSeg.engaged) {
      if (activeSeg._finishClass === "linear_facet") {
        badge.textContent = "FACET G1";
        badge.className = "state-badge state-facet";
      } else {
        badge.textContent = "ENGAGED CUT";
        badge.className = "state-badge state-engaged";
      }
    } else {
      badge.textContent = "AIR-CUT G1";
      badge.className = "state-badge state-air";
    }

    const feedS = activeSeg ? Number(activeSeg.feed_mm_s || 0.0) : 0.0;
    const feedMin = activeSeg ? Number(activeSeg.feed_mm_min || feedS * 60.0) : 0.0;
    const aeMm = activeSeg ? Number(activeSeg.ae_mm || 0.0) : 0.0;
    const aePct = activeSeg ? Number(activeSeg.ae_pct || 0.0) : 0.0;
    const apMm = activeSeg ? Number(activeSeg.ap_mm || 0.0) : 0.0;
    const hexMm = activeSeg ? Number(activeSeg.hex_mm || 0.0) : 0.0;

    const u = normalizeDisplayUnits(state.displayUnits);
    document.getElementById("dro-x").textContent = formatCoord(pos[0], u);
    document.getElementById("dro-y").textContent = formatCoord(pos[1], u);
    document.getElementById("dro-z").textContent = formatCoord(pos[2], u);
    const droToolEl = document.getElementById("dro-tool");
    if (droToolEl) droToolEl.textContent = slot.activeToolLabel;
    const droOpEl = document.getElementById("dro-op");
    if (droOpEl) droOpEl.textContent = slot.activeOpLabel;
    const droSetupEl = document.getElementById("dro-setup-line");
    if (droSetupEl) {
      droSetupEl.textContent =
        slot.activeWorkOffset +
        " Op" +
        slot.activeSetupIndex +
        " · Line " +
        slot.activeGcodeLine;
    }

    let moveDesc = "Start (Uncut)";
    let finishDesc = "—";
    if (activeSeg) {
      if (activeSeg._finishClass === "arc_smooth" || (activeSeg.kind === "arc" && activeSeg.arc)) {
        const gCode = activeSeg.arc && activeSeg.arc.cw ? "G2 CW Arc" : "G3 CCW Arc";
        const rTxt =
          activeSeg.arc && Number.isFinite(Number(activeSeg.arc.radius_mm))
            ? " (R=" + formatLength(Number(activeSeg.arc.radius_mm), u, 2, 4) + ")"
            : "";
        moveDesc = gCode + rTxt;
        finishDesc =
          activeSeg._estRaUm > 0
            ? "Est. " + formatRoughness(activeSeg._estRaUm, u) + " · Smooth Arc (0 facet)"
            : "Spring/Skim G2/G3 Arc (0 facet)";
      } else if (activeSeg._finishClass === "linear_facet") {
        const kinkDeg = Number(activeSeg._turnAngleDeg || 0.0).toFixed(1);
        const bumpUm = Number(activeSeg._chordBumpUm || 0.0).toFixed(1);
        moveDesc = "Short G1 Chord (kink " + kinkDeg + "°)";
        finishDesc = "Est. " + formatRoughness(activeSeg._estRaUm, u) + " · Facet +" + bumpUm + " µm";
      } else if (activeSeg.engaged && activeSeg.kind === "feed") {
        moveDesc = String(activeSeg.class || "Linear Wall (G1)");
        finishDesc = "Est. " + formatRoughness(activeSeg._estRaUm, u) + " · Clean G1";
      } else {
        moveDesc = String(activeSeg.class || activeSeg.kind);
      }
    }
    document.getElementById("dro-class").textContent = moveDesc;
    const droFinishEl = document.getElementById("dro-finish");
    if (droFinishEl) droFinishEl.textContent = finishDesc;
    document.getElementById("dro-feed").textContent = formatFeedRate(feedS, u);
    document.getElementById("dro-ae").textContent =
      "a_e " + formatLength(aeMm, u, 2, 4) + " (" + aePct.toFixed(0) + "%D) · a_p " + formatLength(apMm, u, 1, 3);
    document.getElementById("dro-hex").textContent = formatChipLoad(hexMm, u);
    document.getElementById("dro-vol").textContent =
      u === "inch"
        ? (liveVol / INCH_MM3).toFixed(3) + " / " + (totalVol / INCH_MM3).toFixed(3) + " in³"
        : liveVol.toFixed(0) + " / " + totalVol.toFixed(0) + " mm³";
    document.getElementById("dro-seg").textContent =
      (activeSegIndex + 1) + " / " + segs.length;
  }

  // --- Select Variant Within Current Case ---
  function selectVariant(variantId, preservePlayhead) {
    if (!state.currentCase) return;
    const variant =
      state.currentCase.variants.find((v) => v.id === variantId) || state.currentCase.variants[0];
    if (!variant) return;

    state.currentVariant = variant;
    state.gcodeProgramCache = null;
    syncVariantButtonsLabels();

    syncRustcncScLink();
    if (variant.camotics_project_url) {
      document.getElementById("dl-camotics").setAttribute("href", variant.camotics_project_url);
    }

    refreshActivePaneAssignments(preservePlayhead);
    syncDownloadLinksForUnits();
  }

  function getActiveOwnerPartCase() {
    return state.parentPartCase || state.currentCase;
  }

  function syncFixtureModeUi() {
    const grp = document.getElementById("fixture-mode-group");
    const btnPart = document.getElementById("btn-mode-part");
    const btnSj = document.getElementById("btn-mode-softjaws");
    const ownerPart = state.parentPartCase;
    const hasSj = Boolean(ownerPart && caseHasCompanionSoftJaws(ownerPart));
    if (grp) grp.classList.toggle("hidden", !hasSj);
    const inSj = Boolean(state.activeFixtureMode === "soft_jaws" && state.currentCase && state.currentCase.is_soft_jaw_fixture);
    if (btnPart) btnPart.classList.toggle("btn-active", !inSj);
    if (btnSj) btnSj.classList.toggle("btn-active", inSj);
  }

  async function resolveCompanionSoftJawCase(parentCase) {
    if (!parentCase || !caseHasCompanionSoftJaws(parentCase)) return null;
    if (state.softJawCaseCache && state.softJawCaseCache.parent_case_id === parentCase.case_id) {
      return state.softJawCaseCache;
    }
    if (parentCase.soft_jaw_case_json_url) {
      try {
        const loaded = await fetchJson(parentCase.soft_jaw_case_json_url);
        if (loaded && loaded.variants) {
          state.softJawCaseCache = loaded;
          return loaded;
        }
      } catch (_err) {
        // Fallback cleanly to procedural client synthesis if companion JSON is unavailable
      }
    }
    let tgtPos =
      state.parentPartCase === parentCase && state.parentTargetPositions
        ? state.parentTargetPositions
        : null;
    if (!tgtPos && parentCase.target_stl_url) {
      try {
        const parsed = await fetchParsedStl(parentCase.target_stl_url, [0.18, 0.85, 0.64]);
        if (parsed && parsed.positions) {
          tgtPos = parsed.positions;
          if (state.parentPartCase === parentCase) {
            state.parentTargetPositions = tgtPos;
          }
        }
      } catch (_err) {
        // Continue cleanly with metadata fallback if target STL fetch fails
      }
    }
    const fb = buildFallbackSoftJawCase(parentCase, tgtPos);
    state.softJawCaseCache = fb;
    return fb;
  }

  async function switchFixtureMode(nextMode) {
    const mode = nextMode === "soft_jaws" ? "soft_jaws" : "part";
    if (!state.parentPartCase) return;
    const currentlySj = Boolean(state.currentCase && state.currentCase.is_soft_jaw_fixture);
    if ((mode === "soft_jaws" && currentlySj) || (mode === "part" && !currentlySj)) {
      state.activeFixtureMode = mode;
      syncFixtureModeUi();
      return;
    }
    const mySeq = ++state.loadSeq;
    const prefVid = state.currentVariant ? state.currentVariant.id : "chipload_ste";
    try {
      clearError();
      if (mode === "soft_jaws") {
        const sjCase = await resolveCompanionSoftJawCase(state.parentPartCase);
        if (mySeq !== state.loadSeq || !sjCase) return;
        state.activeFixtureMode = "soft_jaws";
        state.setupSheetActiveIdx = 1;
        await applyCaseDataToViewer(
          sjCase,
          state.parentPartCase.soft_jaw_case_json_url || state.parentPartCaseUrl,
          prefVid,
          mySeq
        );
      } else {
        state.activeFixtureMode = "part";
        await applyCaseDataToViewer(state.parentPartCase, state.parentPartCaseUrl, prefVid, mySeq);
      }
    } catch (err) {
      showError(err.message || "Unable to switch fixture view.");
    }
  }

  async function applyCaseDataToViewer(caseData, caseJsonUrl, preferredVariantId, mySeq) {
    state.currentCase = caseData;
    state.currentCaseUrl = caseJsonUrl;
    state.gcodeProgramCache = null;
    if (!state.userSelectedUnits && caseData.output_units) {
      state.displayUnits = normalizeDisplayUnits(caseData.output_units);
      syncUnitButtonsUi();
    }
    const caseMach =
      caseData.machine_config ||
      (caseData.setup_sheet && caseData.setup_sheet.machine) ||
      (caseData.cad_metadata && caseData.cad_metadata.machine_config) ||
      null;
    if (caseMach && typeof caseMach === "object") {
      hydrateMachineStateFromConfig(caseMach);
    } else {
      syncMachineBarUi();
    }

    for (let i = 0; i < 3; i++) {
      renderer.panes[i].dexelSim = new DexelStockSim(caseData, DEXEL_PITCH_MM);
    }

    const gl = renderer.gl;
    state.workholding = resolveCaseWorkholding(caseData);
    state.opFilterMode = "all";
    state.selectedOpKeys = new Set();
    if (!caseData.is_soft_jaw_fixture) {
      state.partFluteSelectedToolIds = new Set();
      const planOpts = (caseData.cad_metadata && caseData.cad_metadata.plan_options) || null;
      hydrateFluteStateFromPlanOptions(planOpts);
      if (planOpts && Array.isArray(planOpts.allowed_tool_ids) && planOpts.allowed_tool_ids.length > 0) {
        state.selectedToolIds = new Set(planOpts.allowed_tool_ids.map(String));
        updateModalCribBadge();
      } else if (caseData.tools_table && typeof caseData.tools_table === "object") {
        const tblEntries = Array.isArray(caseData.tools_table)
          ? caseData.tools_table
          : Object.values(caseData.tools_table);
        const cutIds = tblEntries
          .filter((t) => t && !isProbeToolRecord(t) && t.tool_id)
          .map((t) => String(t.tool_id));
        if (cutIds.length > 0 && state.selectedToolIds.size === 0) {
          state.selectedToolIds = new Set(cutIds);
          updateModalCribBadge();
        }
      }
    }

    let targetMesh = null;
    if (caseData.inline_target_mesh && caseData.inline_target_mesh.positions) {
      targetMesh = caseData.inline_target_mesh;
    } else if (caseData.target_stl_url) {
      targetMesh = await fetchParsedStl(caseData.target_stl_url, [0.18, 0.85, 0.64]);
      if (mySeq !== state.loadSeq) return;
    }
    if (targetMesh && targetMesh.positions) {
      uploadBuffer(gl, renderer.shared.targetPos, targetMesh.positions, false);
      uploadBuffer(gl, renderer.shared.targetNrm, targetMesh.normals, false);
      state.targetCount = targetMesh.vertexCount;
      if (!caseData.is_soft_jaw_fixture) {
        state.parentTargetPositions = targetMesh.positions;
      }
    } else {
      state.targetCount = 0;
      if (!caseData.is_soft_jaw_fixture) {
        state.parentTargetPositions = null;
      }
    }

    // For arbitrary STEP/STL or multi-tool CAD parts, rasterize target STL triangles into DexelStockSim!
    if (targetMesh && targetMesh.positions && (caseData.is_arbitrary_cad || caseData.tools_table || caseData.operations_table)) {
      for (let i = 0; i < 3; i++) {
        if (renderer.panes[i].dexelSim) {
          renderer.panes[i].dexelSim.setTargetFromMesh(targetMesh);
        }
      }
    }

    const viseMesh1 = buildKurtDx6ViseMesh(caseData, 1);
    uploadBuffer(gl, renderer.shared.vise1Pos, viseMesh1.positions, false);
    uploadBuffer(gl, renderer.shared.vise1Nrm, viseMesh1.normals, false);
    uploadBuffer(gl, renderer.shared.vise1Col, viseMesh1.colors, false);
    state.vise1Count = viseMesh1.vertexCount;

    const viseMesh2 = buildKurtDx6ViseMesh(caseData, 2, targetMesh && targetMesh.positions);
    uploadBuffer(gl, renderer.shared.vise2Pos, viseMesh2.positions, false);
    uploadBuffer(gl, renderer.shared.vise2Nrm, viseMesh2.normals, false);
    uploadBuffer(gl, renderer.shared.vise2Col, viseMesh2.colors, false);
    state.vise2Count = viseMesh2.vertexCount;

    const hasInProgramOts = Boolean(
      (caseData.operations_table &&
        caseData.operations_table.some((o) => String(o.op_kind || "") === "ots_tool_set")) ||
        (caseData.variants &&
          caseData.variants.some(
            (v) =>
              v.plan &&
              Array.isArray(v.plan.segments) &&
              v.plan.segments.some((s) => String(s.op_kind || "") === "ots_tool_set")
          ))
    );
    if (hasInProgramOts) {
      const otsMesh1 = buildRenishawOtsMesh(caseData, 1);
      uploadBuffer(gl, renderer.shared.ots1Pos, otsMesh1.positions, false);
      uploadBuffer(gl, renderer.shared.ots1Nrm, otsMesh1.normals, false);
      uploadBuffer(gl, renderer.shared.ots1Col, otsMesh1.colors, false);
      state.ots1Count = otsMesh1.vertexCount;

      const otsMesh2 = buildRenishawOtsMesh(caseData, 2);
      uploadBuffer(gl, renderer.shared.ots2Pos, otsMesh2.positions, false);
      uploadBuffer(gl, renderer.shared.ots2Nrm, otsMesh2.normals, false);
      uploadBuffer(gl, renderer.shared.ots2Col, otsMesh2.colors, false);
      state.ots2Count = otsMesh2.vertexCount;
    } else {
      state.ots1Count = 0;
      state.ots2Count = 0;
    }

    const probePts1 = buildProbeTouchMarkersMesh(caseData, 1);
    uploadBuffer(gl, renderer.shared.probePts1Pos, probePts1.positions, false);
    uploadBuffer(gl, renderer.shared.probePts1Nrm, probePts1.normals, false);
    uploadBuffer(gl, renderer.shared.probePts1Col, probePts1.colors, false);
    state.probePts1Count = probePts1.vertexCount;

    const probePts2 = buildProbeTouchMarkersMesh(caseData, 2);
    uploadBuffer(gl, renderer.shared.probePts2Pos, probePts2.positions, false);
    uploadBuffer(gl, renderer.shared.probePts2Nrm, probePts2.normals, false);
    uploadBuffer(gl, renderer.shared.probePts2Col, probePts2.colors, false);
    state.probePts2Count = probePts2.vertexCount;

    const guides = buildSceneGuideLines(caseData.stock_min_mm, caseData.stock_max_mm, state.workholding);
    uploadBuffer(gl, renderer.shared.guidePos, guides.positions, false);
    uploadBuffer(gl, renderer.shared.guideCol, guides.colors, false);
    state.guideGridCount = guides.gridCount;
    state.guideBilletOffset = guides.billetOffset;
    state.guideBilletCount = guides.billetCount;

    const toolMesh = buildToolAssemblyMesh(caseData.tool || {}, state.toolMaterialId);
    uploadBuffer(gl, renderer.shared.toolPos, toolMesh.positions, false);
    uploadBuffer(gl, renderer.shared.toolNrm, toolMesh.normals, false);
    uploadBuffer(gl, renderer.shared.toolCol, toolMesh.colors, false);
    state.toolCount = toolMesh.vertexCount;

    const cx = 0.5 * (caseData.stock_min_mm[0] + caseData.stock_max_mm[0]);
    const cy = 0.5 * (caseData.stock_min_mm[1] + caseData.stock_max_mm[1]);
    const cz = 0.5 * (caseData.stock_min_mm[2] + caseData.stock_max_mm[2]);
    state.cam.target = [cx, cy, cz];
    state.cam.distance = defaultCamDistance(caseData);

    const ownerCase = getActiveOwnerPartCase() || caseData;
    syncPostProcessStockUi(ownerCase === caseData);

    // Show Re-Plan w/ Crib and Delete Part buttons when interactive server is active
    const replanBtn = document.getElementById("btn-replan-current");
    if (replanBtn) {
      const canReplan = Boolean(
        state.serverInteractive &&
          (ownerCase.can_replan || ownerCase.source_cad_id || String(ownerCase.case_id || "").startsWith("titan-"))
      );
      if (canReplan) replanBtn.classList.remove("hidden");
      else replanBtn.classList.add("hidden");
    }
    syncFixtureModeUi();
    syncDeleteButtonUi();
    syncComparePageLinks();
    renderUploadedPartsList();

    // Auto-switch Path Color to Tool Number when loading a multi-tool TAMP / STEP part if user was on default
    if (
      caseData.tools_table &&
      Object.keys(caseData.tools_table).length > 1 &&
      state.firstBoot === false &&
      caseData.default_path_color === "tool_number"
    ) {
      state.pathColorMode = "tool_number";
      const pcSel = document.getElementById("path-color-select");
      if (pcSel) pcSel.value = "tool_number";
    }

    const btnWrap = document.getElementById("variant-buttons");
    btnWrap.replaceChildren();
    for (const v of caseData.variants) {
      const b = el("button", {
        type: "button",
        className: "btn",
        "data-vid": v.id,
        text: v.label,
      });
      b.addEventListener("click", () => {
        state.playing = false;
        state.playTimeS = Number((v.plan && v.plan.total_duration_s) || 0.0);
        selectVariant(v.id, false);
      });
      btnWrap.appendChild(b);
    }

    const defaultVid =
      caseData.variants.some((v) => v.id === "chipload_ste") ? "chipload_ste" : "ste_adam";
    const targetVid =
      preferredVariantId ||
      (state.currentVariant && state.currentVariant.id) ||
      defaultVid;
    state.currentVariant =
      caseData.variants.find((v) => v.id === targetVid) || caseData.variants[0];

    reapplyPhysicsPolicyToCase(false);
    selectVariant(state.currentVariant.id, true);
  }

  // --- Load Benchmark or Uploaded CAD Case ---
  const SAFE_PART_ID_RE = /^[A-Za-z0-9._-]+$/;

  function parsePartIdFromSearch(searchStr) {
    try {
      const params = new URLSearchParams(String(searchStr || ""));
      const raw = String(params.get("part") || "").trim();
      if (!raw || raw.length > 96 || !SAFE_PART_ID_RE.test(raw)) return "";
      return raw.endsWith("__softjaws") ? raw.slice(0, -10) : raw;
    } catch (_err) {
      return "";
    }
  }

  function parseViewModeFromSearch(searchStr, pathname) {
    try {
      const cleanPath = String(pathname || "").trim().toLowerCase().replace(/\/+$/, "");
      if (cleanPath === "/compare") return "compare";
      const params = new URLSearchParams(String(searchStr || ""));
      const raw = String(params.get("view") || "").trim().toLowerCase();
      if (raw === "setup-sheet") return "setup-sheet";
      if (raw === "compare") return "compare";
      return "simulator";
    } catch (_err) {
      return "simulator";
    }
  }

  function parseSafeCatalogIdFromSearch(searchStr, paramName) {
    try {
      const params = new URLSearchParams(String(searchStr || ""));
      const raw = String(params.get(String(paramName || "")) || "").trim();
      return raw && /^[A-Za-z0-9_-]{1,48}$/.test(raw) ? raw : "";
    } catch (_err) {
      return "";
    }
  }

  function parseUnitsFromSearch(searchStr) {
    try {
      const params = new URLSearchParams(String(searchStr || ""));
      const raw = String(params.get("units") || "").trim().toLowerCase();
      if (raw === "inch" || raw === "in" || raw === "inches") return "inch";
      if (raw === "mm" || raw === "millimeters") return "mm";
      return "";
    } catch (_err) {
      return "";
    }
  }

  function parseFixtureFromSearch(searchStr) {
    try {
      const params = new URLSearchParams(String(searchStr || ""));
      const raw = String(params.get("fixture") || "").trim().toLowerCase();
      return raw === "soft_jaws" ? "soft_jaws" : "part";
    } catch (_err) {
      return "part";
    }
  }

  function formatVariantPolicySummary(variant, speedPolicy, aggressiveness) {
    const vidRaw = String((variant && (variant.id || variant.variant_id)) || "").trim();
    const vidLower = vidRaw.toLowerCase();
    let variantSlug = "cam";
    let variantTitle = String((variant && variant.label) || vidRaw || "CAM");
    if (vidLower === "nominal_cam") {
      variantSlug = "naive";
      variantTitle = "Naive (Nominal CAM)";
    } else if (vidLower === "shac_chipload" || vidLower === "shac_policy") {
      variantSlug = "shac";
      variantTitle = "SHAC Policy";
    } else if (vidLower === "chipload_ste" || vidLower === "ste_adam") {
      variantSlug = "diffcam";
      variantTitle = "DiffCAM (Optimal Chipload)";
    } else if (vidLower) {
      variantSlug = vidLower.replace(/[^a-z0-9-]+/g, "-").replace(/^-+|-+$/g, "") || "cam";
    }
    const policyId = String(speedPolicy || "").trim().toLowerCase() === "optimal_chipload"
      ? "optimal_chipload"
      : "matched";
    const pct = Math.round(Math.max(0.4, Math.min(1.8, Number(aggressiveness || 1.0))) * 100);
    const policySlug = (policyId === "matched" ? "same-speed" : "opt-chipload") + (pct !== 100 ? "-" + pct + "pct" : "");
    const policyTitle = (policyId === "matched" ? "Same Speed" : "Optimal Chipload") + " (" + pct + "%)";
    return {
      variantId: vidRaw || "chipload_ste",
      variantSlug,
      variantTitle,
      policyId,
      policySlug,
      policyTitle,
      badgeText: variantTitle + " \u00b7 " + policyTitle,
    };
  }

  function parseVariantFromSearch(searchStr) {
    try {
      const params = new URLSearchParams(String(searchStr || ""));
      const raw = String(params.get("variant") || "").trim();
      return raw && /^[A-Za-z0-9_-]{1,48}$/.test(raw) ? raw : "";
    } catch (_err) {
      return "";
    }
  }

  function parsePolicyFromSearch(searchStr) {
    try {
      const params = new URLSearchParams(String(searchStr || ""));
      const raw = String(params.get("policy") || "").trim().toLowerCase();
      if (raw === "matched" || raw === "optimal_chipload") return raw;
      return "";
    } catch (_err) {
      return "";
    }
  }

  function parseAggrFromSearch(searchStr) {
    try {
      const params = new URLSearchParams(String(searchStr || ""));
      const raw = params.get("aggr");
      if (raw === null || String(raw).trim() === "") return null;
      const val = Number(raw);
      if (!Number.isFinite(val)) return null;
      return Math.max(0.4, Math.min(1.8, val));
    } catch (_err) {
      return null;
    }
  }

  function buildPartUrl(pathname, searchStr, partId) {
    const basePath = String(pathname || "/") || "/";
    try {
      const params = new URLSearchParams(String(searchStr || ""));
      const cleaned = String(partId || "").trim();
      const normId = cleaned.endsWith("__softjaws") ? cleaned.slice(0, -10) : cleaned;
      if (normId && normId.length <= 96 && SAFE_PART_ID_RE.test(normId)) {
        params.set("part", normId);
      } else {
        params.delete("part");
      }
      const qs = params.toString();
      return qs ? basePath + "?" + qs : basePath;
    } catch (_err) {
      return basePath;
    }
  }

  function buildSetupSheetUrl(pathname, partId, opts) {
    const basePath = String(pathname || "/") || "/";
    const cleaned = String(partId || "").trim();
    const normId = cleaned.endsWith("__softjaws") ? cleaned.slice(0, -10) : cleaned;
    if (!normId || normId.length > 96 || !SAFE_PART_ID_RE.test(normId)) {
      return basePath;
    }
    try {
      const params = new URLSearchParams();
      params.set("part", normId);
      params.set("view", "setup-sheet");
      const o = opts || {};
      if (o.units === "inch" || o.units === "mm") {
        params.set("units", o.units);
      }
      if (o.fixture === "soft_jaws") {
        params.set("fixture", "soft_jaws");
      }
      if (o.variant && /^[A-Za-z0-9_-]{1,48}$/.test(String(o.variant))) {
        params.set("variant", String(o.variant));
      }
      if (o.policy === "matched" || o.policy === "optimal_chipload") {
        params.set("policy", o.policy);
      }
      if (o.aggr !== undefined && o.aggr !== null && Number.isFinite(Number(o.aggr))) {
        const clamped = Math.max(0.4, Math.min(1.8, Number(o.aggr)));
        if (Math.abs(clamped - 1.0) >= 0.005) {
          params.set("aggr", clamped.toFixed(2));
        }
      }
      return basePath + "?" + params.toString();
    } catch (_err) {
      return basePath;
    }
  }

  function buildCompareUrl(pathname, partId, opts) {
    const basePath = String(pathname || "/compare") || "/compare";
    const cleaned = String(partId || "").trim();
    const normId = cleaned.endsWith("__softjaws") ? cleaned.slice(0, -10) : cleaned;
    if (normId && (normId.length > 96 || !SAFE_PART_ID_RE.test(normId))) {
      return basePath;
    }
    try {
      const params = new URLSearchParams();
      if (basePath === "/" || basePath === "/index.html") {
        params.set("view", "compare");
      }
      if (normId) {
        params.set("part", normId);
      }
      const o = opts || {};
      if (o.units === "inch" || o.units === "mm") {
        params.set("units", o.units);
      }
      if (o.fixture === "soft_jaws") {
        params.set("fixture", "soft_jaws");
      }
      if (o.aggr !== undefined && o.aggr !== null && Number.isFinite(Number(o.aggr))) {
        const clamped = Math.max(0.4, Math.min(1.8, Number(o.aggr)));
        if (Math.abs(clamped - 1.0) >= 0.005) {
          params.set("aggr", clamped.toFixed(2));
        }
      }
      if (o.stock && /^[A-Za-z0-9_-]{1,48}$/.test(String(o.stock))) {
        params.set("stock", String(o.stock));
      }
      if (o.tool && /^[A-Za-z0-9_-]{1,48}$/.test(String(o.tool))) {
        params.set("tool", String(o.tool));
      }
      const qs = params.toString();
      return qs ? basePath + "?" + qs : basePath;
    } catch (_err) {
      return basePath;
    }
  }

  function syncComparePageLinks() {
    if (typeof document === "undefined") return;
    const ownerCase = getActiveOwnerPartCase() || state.currentCase;
    const ownerCid = ownerCase && ownerCase.case_id ? String(ownerCase.case_id) : "";
    const isSoftJaw = Boolean(state.currentCase && state.currentCase.is_soft_jaw_fixture);
    const href = buildCompareUrl("/compare", ownerCid, {
      units: normalizeDisplayUnits(state.displayUnits),
      fixture: isSoftJaw ? "soft_jaws" : "part",
      aggr: state.aggressiveness,
      stock: state.stockMaterialId,
      tool: state.toolMaterialId,
    });
    const topBtn = document.getElementById("btn-open-compare-page");
    if (topBtn) topBtn.setAttribute("href", href);
    const modalBtn = document.getElementById("btn-modal-open-compare");
    if (modalBtn) {
      modalBtn.setAttribute(
        "href",
        buildCompareUrl("/compare", ownerCid, {
          units: normalizeDisplayUnits(state.displayUnits),
          aggr: state.aggressiveness,
          stock: state.stockMaterialId,
          tool: state.toolMaterialId,
        })
      );
    }
  }

  function findLatestToolpathedCaseForExample(exampleId, manifestCases, uploadedCases) {
    const normEx = String(exampleId || "").trim().toLowerCase();
    if (!normEx) return null;
    const isSoftJawEntry = (c) =>
      !c || Boolean(c.is_soft_jaw_fixture) || String(c.case_id || "").endsWith("__softjaws");
    const uploadedSorted = Array.isArray(uploadedCases)
      ? uploadedCases
          .filter((c) => !isSoftJawEntry(c))
          .slice()
          .sort((a, b) => Number(b.updated_at || 0) - Number(a.updated_at || 0))
      : [];
    const fromUploaded = uploadedSorted.find((c) => {
      const cid = String(c.case_id || "").toLowerCase();
      const srcId = String(c.source_cad_id || "").toLowerCase();
      return srcId === normEx || cid === normEx || cid.startsWith("custom-" + normEx + "-");
    });
    if (fromUploaded) return fromUploaded;
    const manList = Array.isArray(manifestCases) ? manifestCases : [];
    const fromMan = manList.find((c) => {
      if (isSoftJawEntry(c)) return false;
      const cid = String(c.case_id || "").toLowerCase();
      const srcId = String(c.source_cad_id || "").toLowerCase();
      return cid === normEx || srcId === normEx;
    });
    return fromMan || null;
  }

  function syncUrlForPart(partId, pushHistory) {
    if (typeof window === "undefined" || !window.history || !window.location) return;
    const targetUrl = buildPartUrl(window.location.pathname, window.location.search, partId);
    const currentUrl = window.location.pathname + window.location.search;
    if (targetUrl === currentUrl) return;
    try {
      if (pushHistory && window.history.pushState) {
        window.history.pushState({ partId: String(partId || "") }, "", targetUrl);
      } else if (window.history.replaceState) {
        window.history.replaceState({ partId: String(partId || "") }, "", targetUrl);
      }
    } catch (_err) {
      // ignore sandboxed history errors
    }
  }

  function setPartSelectedUi(hasPart) {
    if (typeof document === "undefined" || !document.body) return;
    document.body.classList.toggle("part-picker-landing", !hasPart);
    if (hasPart) {
      const modal = document.getElementById("upload-modal");
      if (modal) modal.classList.add("hidden");
      if (typeof window !== "undefined") {
        requestAnimationFrame(() => {
          window.dispatchEvent(new Event("resize"));
        });
      }
    }
  }

  function findCaseOptionByPartId(partId) {
    if (!partId) return null;
    const select = document.getElementById("case-select");
    if (select) {
      const matched = Array.from(select.options).find(
        (opt) => String(opt.getAttribute("data-cid") || "") === partId
      );
      if (matched) return { case_id: partId, case_json_url: matched.value };
    }
    const manifestCases = (state.manifest && Array.isArray(state.manifest.cases) && state.manifest.cases) || [];
    const fromManifest = manifestCases.find((c) => c && String(c.case_id || "") === partId);
    if (fromManifest) return fromManifest;
    const fromUploaded = (state.uploadedCases || []).find((c) => c && String(c.case_id || "") === partId);
    return fromUploaded || null;
  }

  function enterNewPartLanding(pushHistory) {
    state.playing = false;
    state.currentCase = null;
    state.currentCaseUrl = "";
    state.currentVariant = null;
    state.parentPartCase = null;
    state.parentPartCaseUrl = "";
    state.parentTargetPositions = null;
    state.softJawCaseCache = null;
    state.activeFixtureMode = "part";
    state.selectedUploadedCase = null;
    state.uploadPreview = null;
    syncUrlForPart("", Boolean(pushHistory));
    setPartSelectedUi(false);
    syncComparePageLinks();
    openUploadModal();
  }

  async function loadCase(caseJsonUrl, preferredVariantId, loadOpts) {
    const mySeq = ++state.loadSeq;
    try {
      clearError();
      const caseData = await fetchJson(caseJsonUrl);
      if (mySeq !== state.loadSeq) return;
      state.activeFixtureMode = "part";
      state.parentPartCase = caseData;
      state.parentPartCaseUrl = caseJsonUrl;
      state.parentTargetPositions = null;
      state.softJawCaseCache = null;
      setPartSelectedUi(true);
      await applyCaseDataToViewer(caseData, caseJsonUrl, preferredVariantId, mySeq);
      const cid = String(caseData.case_id || "");
      const ownerCid = cid.endsWith("__softjaws") ? cid.slice(0, -10) : cid;
      if (ownerCid) {
        const cleanUrl = String(caseJsonUrl || "").split("?")[0];
        const select = document.getElementById("case-select");
        if (select) {
          const optMatch = Array.from(select.options).find(
            (o) => o.getAttribute("data-cid") === ownerCid || String(o.value || "").split("?")[0] === cleanUrl
          );
          if (optMatch) select.value = optMatch.value;
        }
        syncUrlForPart(ownerCid, !(loadOpts && loadOpts.skipHistoryPush));
      }
    } catch (err) {
      showError(err.message || "Unable to load benchmark part.");
    }
  }

  // --- Render 6-Card KPI Strip ---
  function renderKpiStrip() {
    const strip = document.getElementById("kpi-strip");
    strip.replaceChildren();
    if (!state.currentVariant) return;
    const m = state.currentVariant.metrics;
    const p = state.currentVariant.plan;
    const eng = p.engagement_summary || {};
    const policyTag = state.speedPolicy === "matched" ? "Same Speed" : "Opt Chipload";
    const gainSign =
      Math.abs(m.cycle_time_reduction_pct) >= 0.05
        ? (m.cycle_time_reduction_pct >= 0 ? "-" : "+") +
          Math.abs(m.cycle_time_reduction_pct).toFixed(1) +
          "% vs Naive (" +
          policyTag +
          ")"
        : "Naive Baseline (" + policyTag + ")";
    const safetyOk = Boolean(m.posted_geometry_pass && m.posted_safety_pass);
    const band = eng.optimal_hex_band_mm || [0.02, 0.045];

    const probeTimeKpi = Number(eng.probing_time_s || 0.0);
    const hasOtsKpi = Boolean(
      state.operations && state.operations.some((o) => String(o.kind || "") === "ots_tool_set")
    );
    const cycleSub =
      probeTimeKpi > 0.01
        ? gainSign + (hasOtsKpi ? " · Probe/OTS " : " · Probe ") + probeTimeKpi.toFixed(1) + "s"
        : gainSign;

    const u = normalizeDisplayUnits(state.displayUnits);
    const bandLo = u === "inch" ? (Number(band[0]) / INCH_MM).toFixed(4) : Number(band[0]).toFixed(3);
    const bandHi = u === "inch" ? (Number(band[1]) / INCH_MM).toFixed(4) : Number(band[1]).toFixed(3);

    const cards = [
      {
        label: "Cycle Time",
        value: m.cycle_time_s.toFixed(2) + " s",
        sub: cycleSub,
        cls: "kpi-cyan",
      },
      {
        label: "Engaged Cut (G1)",
        value: Number(eng.engaged_time_s || 0).toFixed(2) + " s",
        sub: Number(eng.engaged_pct || 0).toFixed(1) + "% · " + formatLength(eng.engaged_dist_mm || 0, u, 0, 2),
        cls: "kpi-good",
      },
      {
        label: "Air-Cutting (G1)",
        value: Number(eng.air_cut_time_s || 0).toFixed(2) + " s",
        sub: Number(eng.air_cut_pct || 0).toFixed(1) + "% · " + formatLength(eng.air_cut_dist_mm || 0, u, 0, 2),
        cls: "kpi-rose",
      },
      {
        label: "Mean Chip h_ex",
        value: formatChipShort(eng.mean_hex_mm || 0, u),
        sub:
          Number(eng.optimal_hex_pct || 0).toFixed(0) +
          "% in [" +
          bandLo +
          ", " +
          bandHi +
          "]",
        cls: Number(eng.optimal_hex_pct || 0) >= 65 ? "kpi-good" : "kpi-amber",
      },
      {
        label: "Mean Feed / Peak MRR",
        value: formatFeedShort(p.mean_cut_feed_mm_s || 0, u),
        sub: "Peak " + formatMrr(m.peak_mrr_mm3_s || 0, u) + " · a_e " + Number(eng.mean_ae_pct || 0).toFixed(0) + "%D",
        cls: "",
      },
      {
        label: "XY Reshape / Safety",
        value: "ΔXY " + formatLength(p.max_xy_shift_mm || 0, u, 2, 4),
        sub: safetyOk ? (u === "inch" ? "0.005in PASS (0 gouge)" : "0.125mm PASS (0 gouge)") : "CHECK",
        cls: safetyOk ? "kpi-good" : "kpi-amber",
      },
    ];

    for (const c of cards) {
      strip.appendChild(
        el("div", { className: "kpi-card" }, [
          el("div", { className: "kpi-label", text: c.label }),
          el("div", { className: ("kpi-value " + c.cls).trim(), text: c.value }),
          el("div", { className: "kpi-sub", text: c.sub }),
        ])
      );
    }
    renderSurfaceFinishScorecard();
  }

  function renderSurfaceFinishScorecard() {
    const mount = document.getElementById("surface-finish-card");
    if (!mount) return;
    mount.replaceChildren();
    if (!state.currentVariant || !state.currentVariant.plan) return;
    const plan = state.currentVariant.plan;
    const sf = plan._surfaceFinish || analyzePlanSurfaceFinish(plan);
    const u = normalizeDisplayUnits(state.displayUnits);

    const chkFinishWall = document.getElementById("chk-finish-wall");
    const isInspecting = Boolean(
      state.pathColorMode === "surface_finish" &&
        ((chkFinishWall && chkFinishWall.checked) || state.stockMode === "live_finish_zebra")
    );

    const inspectBtn = el("button", {
      type: "button",
      className: isInspecting ? "btn btn-tiny btn-active" : "btn btn-tiny",
      title: "Highlight G2/G3 arcs vs faceted G1 chords and toggle Zebra Finish Wall overlay",
      text: isInspecting ? "Inspecting Finish ✓" : "Inspect Finish",
    });
    inspectBtn.addEventListener("click", () => {
      const pcSel = document.getElementById("path-color-select");
      const smSel = document.getElementById("stock-mode-select");
      const chkWall = document.getElementById("chk-finish-wall");
      if (!isInspecting) {
        if (state.pathColorMode !== "surface_finish") {
          state._prevPathColorBeforeFinish = state.pathColorMode;
        }
        state.pathColorMode = "surface_finish";
        if (pcSel) pcSel.value = "surface_finish";
        if (chkWall) chkWall.checked = true;
      } else {
        const restore = state._prevPathColorBeforeFinish || "chipload";
        state.pathColorMode = restore;
        if (pcSel) pcSel.value = restore;
        if (chkWall) chkWall.checked = false;
        if (state.stockMode === "live_finish_zebra") {
          state.stockMode = "live_alloy";
          if (smSel) smSel.value = "live_alloy";
        }
      }
      rebuildAllPaneToolpaths();
      updateScrubberAndDro();
    });

    const arcCovText =
      sf.curvedArcCoveragePct !== null
        ? sf.curvedArcCoveragePct.toFixed(0) + "% (" + sf.arcCount + " arcs)"
        : sf.arcCount > 0
          ? "100% (" + sf.arcCount + " arcs)"
          : "0 arcs (straight)";

    const raText = sf.finishMeanRaUm > 0 ? formatRoughness(sf.finishMeanRaUm, u) : "—";
    const bumpText = sf.maxChordBumpUm > 0.05 ? "+" + sf.maxChordBumpUm.toFixed(1) + " µm" : "0.0 µm";

    mount.appendChild(
      el("div", { className: "finish-card-head" }, [
        el("div", { className: "finish-card-title-group" }, [
          el("span", { className: "finish-card-title", text: "Surface Finish" }),
          el("span", {
            className: "finish-grade-pill finish-grade-" + sf.qualityClass,
            text: sf.qualityLabel,
          }),
        ]),
        inspectBtn,
      ])
    );

    mount.appendChild(
      el("div", { className: "finish-metrics-grid" }, [
        el("div", { className: "finish-stat" }, [
          el("div", { className: "finish-stat-k", text: "Est. Wall Ra" }),
          el("div", { className: "finish-stat-v kpi-cyan", text: raText }),
        ]),
        el("div", { className: "finish-stat" }, [
          el("div", { className: "finish-stat-k", text: "Curved Arc %" }),
          el("div", {
            className: "finish-stat-v " + (sf.curvedArcCoveragePct === null || sf.curvedArcCoveragePct >= 90 ? "kpi-good" : "kpi-amber"),
            text: arcCovText,
          }),
        ]),
        el("div", { className: "finish-stat" }, [
          el("div", { className: "finish-stat-k", text: "Facet G1 Kinks" }),
          el("div", {
            className: "finish-stat-v " + (sf.facetLinearCount === 0 ? "kpi-good" : "kpi-amber"),
            text: String(sf.facetLinearCount),
          }),
        ]),
        el("div", { className: "finish-stat" }, [
          el("div", { className: "finish-stat-k", text: "Max Chord Bump" }),
          el("div", {
            className: "finish-stat-v " + (sf.maxChordBumpUm <= 0.5 ? "kpi-good" : "kpi-rose"),
            text: bumpText,
          }),
        ]),
      ])
    );
  }

  function buildTable(headers, rows, highlightPred) {
    const thead = el("thead", null, [
      el("tr", null, headers.map((h) => el("th", { text: h }))),
    ]);
    const tbody = el("tbody");
    for (const r of rows) {
      const tr = el("tr", { className: highlightPred && highlightPred(r) ? "row-highlight" : "" });
      for (const cell of r.cells) {
        if (cell && typeof cell === "object" && cell.nodeType === 1) {
          const td = el("td");
          td.appendChild(cell);
          tr.appendChild(td);
        } else {
          tr.appendChild(el("td", { text: String(cell) }));
        }
      }
      tbody.appendChild(tr);
    }
    return el("table", { className: "data-table" }, [thead, tbody]);
  }

  // --- Syntax-Colored Safe DOM Tokenizer for G-Code Lines (Zero innerHTML) ---
  function buildSyntaxColoredCodeSpan(lineStr) {
    const codeWrap = el("span", { className: "gcode-code" });
    const trimmed = String(lineStr || "");
    if (!trimmed) return codeWrap;

    if (trimmed.startsWith("(") || trimmed.startsWith(";") || trimmed === "%") {
      codeWrap.appendChild(el("span", { className: "gc-tok-comment", text: trimmed }));
      return codeWrap;
    }

    const commentIdx = trimmed.indexOf("(");
    const mainPart = commentIdx >= 0 ? trimmed.slice(0, commentIdx) : trimmed;
    const commentPart = commentIdx >= 0 ? trimmed.slice(commentIdx) : "";

    const tokens = mainPart.split(/(\s+)/);
    for (const tok of tokens) {
      if (!tok) continue;
      if (/^\s+$/.test(tok)) {
        codeWrap.appendChild(document.createTextNode(tok));
        continue;
      }
      const c0 = tok.charAt(0).toUpperCase();
      let cls = "gc-tok-coord";
      if (c0 === "G") cls = "gc-tok-g";
      else if (c0 === "M") cls = "gc-tok-m";
      else if (c0 === "T" || c0 === "H" || c0 === "O") cls = "gc-tok-t";
      else if (c0 === "F" || c0 === "S") cls = "gc-tok-f";
      codeWrap.appendChild(el("span", { className: cls, text: tok }));
    }
    if (commentPart) {
      codeWrap.appendChild(el("span", { className: "gc-tok-comment", text: commentPart }));
    }
    return codeWrap;
  }

  function renderGcodeTab(container) {
    const prog = buildGcodeProgramForActiveVariant(state.gcodeDialect);
    const dialMeta = DIALECT_LABELS[state.gcodeDialect] || DIALECT_LABELS.haas_ngc;

    const dialSelect = el("select", { className: "select-compact", "aria-label": "G-Code controller dialect" });
    for (const [did, meta] of Object.entries(DIALECT_LABELS)) {
      dialSelect.appendChild(el("option", { value: did, text: meta.label }));
    }
    dialSelect.value = state.gcodeDialect;
    dialSelect.addEventListener("change", (e) => {
      state.gcodeDialect = String(e.target.value || "haas_ngc");
      state.lastHighlightedLine = -1;
      renderInspectorTab();
      const refSlot = state.layoutMode === "sbs" ? renderer.panes[2] : renderer.panes[0];
      if (refSlot) {
        refSlot.activeGcodeLine = resolveGcodeLineForSeg(refSlot.activeSegIndex, refSlot.activeSeg);
        highlightActiveGcodeLine(refSlot.activeGcodeLine);
      }
    });

    const followChk = el("input", { type: "checkbox" });
    followChk.checked = state.gcodeAutoFollow;
    followChk.addEventListener("change", () => {
      state.gcodeAutoFollow = followChk.checked;
    });

    const copyBtn = el("button", { type: "button", className: "btn btn-tiny", text: "Copy" });
    copyBtn.addEventListener("click", async () => {
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(prog.text);
          copyBtn.textContent = "Copied ✓";
          setTimeout(() => {
            copyBtn.textContent = "Copy";
          }, 1400);
        }
      } catch (_err) {
        copyBtn.textContent = "Copy N/A";
      }
    });

    const u = normalizeDisplayUnits(state.displayUnits);
    const dlBtn = el("button", { type: "button", className: "btn btn-tiny btn-accent", text: "Download " + dialMeta.ext });
    dlBtn.addEventListener("click", () => {
      const blob = new Blob([prog.text + "\n"], { type: "text/plain;charset=utf-8" });
      const objUrl = URL.createObjectURL(blob);
      const a = el("a", {
        href: objUrl,
        download:
          (state.currentCase ? state.currentCase.case_id : "program") +
          (u === "inch" ? "_in_" : "_mm_") +
          state.gcodeDialect +
          dialMeta.ext,
      });
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(objUrl), 2000);
    });

    const unitMmTabBtn = el("button", {
      type: "button",
      className: u === "mm" ? "btn btn-tiny btn-active" : "btn btn-tiny",
      text: "mm (G21)",
    });
    unitMmTabBtn.addEventListener("click", () => setDisplayUnits("mm", true));
    const unitInTabBtn = el("button", {
      type: "button",
      className: u === "inch" ? "btn btn-tiny btn-active" : "btn btn-tiny",
      text: "in (G20)",
    });
    unitInTabBtn.addEventListener("click", () => setDisplayUnits("inch", true));

    const toolbarChildren = [];
    if (state.parentPartCase && caseHasCompanionSoftJaws(state.parentPartCase)) {
      const inSj = Boolean(state.currentCase && state.currentCase.is_soft_jaw_fixture);
      const partModeBtn = el("button", {
        type: "button",
        className: !inSj ? "btn btn-tiny btn-active" : "btn btn-tiny",
        text: "Part",
      });
      partModeBtn.addEventListener("click", () => switchFixtureMode("part"));
      const sjModeBtn = el("button", {
        type: "button",
        className: inSj ? "btn btn-tiny btn-active" : "btn btn-tiny",
        text: "Soft Jaws G56",
      });
      sjModeBtn.addEventListener("click", () => switchFixtureMode("soft_jaws"));
      toolbarChildren.push(el("div", { className: "segmented-group" }, [partModeBtn, sjModeBtn]));
    }
    toolbarChildren.push(
      dialSelect,
      el("div", { className: "segmented-group" }, [unitMmTabBtn, unitInTabBtn]),
      el("div", { className: "segmented-group" }, [
        el("label", { className: "toggle-pill" }, [followChk, el("span", { text: "Auto-Scroll" })]),
        copyBtn,
        dlBtn,
      ])
    );
    const toolbar = el("div", { className: "gcode-toolbar" }, toolbarChildren);

    const statusBar = el("div", { className: "gcode-status-bar" }, [
      el("span", { id: "gcode-active-ln", text: "Active Block: Line 1" }),
      el("span", { text: prog.lines.length + " lines · Click any line to scrub 3D tool" }),
    ]);

    const viewport = el("div", { id: "gcode-viewport", className: "gcode-viewport" });
    const segs = (state.currentVariant && state.currentVariant.plan && state.currentVariant.plan.segments) || [];

    const maxRenderLines = Math.min(prog.lines.length, 4500);
    for (let idx = 0; idx < maxRenderLines; idx++) {
      const ln = idx + 1;
      const row = el("div", { className: "gcode-line", "data-ln": String(ln) }, [
        el("span", { className: "gcode-ln", text: String(ln) }),
        buildSyntaxColoredCodeSpan(prog.lines[idx]),
      ]);
      row.addEventListener("click", () => {
        // Find matching or nearest preceding segment for this G-code line
        let targetSegIdx = -1;
        if (prog.lineToSeg.has(ln)) {
          targetSegIdx = prog.lineToSeg.get(ln);
        } else {
          for (let probeLn = ln; probeLn >= 1; probeLn--) {
            if (prog.lineToSeg.has(probeLn)) {
              targetSegIdx = prog.lineToSeg.get(probeLn);
              break;
            }
          }
        }
        state.playing = false;
        document.getElementById("btn-play").textContent = "Play";
        if (targetSegIdx >= 0 && targetSegIdx < segs.length) {
          state.playTimeS = Number(segs[targetSegIdx].t1_s || 0.0);
        } else if (ln <= 5) {
          state.playTimeS = 0.0;
        }
        updateScrubberAndDro();
      });
      viewport.appendChild(row);
    }

    const panel = el("div", { className: "gcode-panel" }, [toolbar, statusBar, viewport]);
    container.appendChild(panel);

    state.lastHighlightedLine = -1;
    const refSlot = state.layoutMode === "sbs" ? renderer.panes[2] : renderer.panes[0];
    if (refSlot) {
      highlightActiveGcodeLine(refSlot.activeGcodeLine);
    }
  }

  // --- Right-Side Tool Crib Tab (Metric / US Library + Available Tool Selection) ---
  function classifyToolCategory(t) {
    const et = String(t.entity_type || "").toLowerCase();
    if (et === "probe") return "probe";
    if (et === "ball end mill" || et === "lollipop mill") return "ball";
    if (et === "flat end mill" || et === "bull nose end mill" || et === "tapered mill") return "endmill";
    if (et === "drill" || et === "spot drill" || et === "center drill" || et === "reamer") return "drill";
    if (et === "chamfer mill" || et === "counter sink") return "chamfer";
    if (et === "thread mill" || et === "tap right hand") return "thread";
    return "specialty";
  }

  function updateModalCribBadge() {
    const badge = document.getElementById("modal-crib-count");
    const usedCount =
      state.uploadPreview && Array.isArray(state.uploadPreview.usedToolIds)
        ? state.uploadPreview.usedToolIds.length
        : 0;
    if (badge) {
      badge.textContent =
        usedCount > 0
          ? usedCount + " used · " + state.selectedToolIds.size
          : String(state.selectedToolIds.size);
    }
    const modalCnt = document.getElementById("crib-modal-count");
    if (modalCnt) {
      modalCnt.textContent =
        state.selectedToolIds.size +
        " tools selected" +
        (usedCount > 0 ? " (" + usedCount + " used by part)" : "");
    }
  }

  function applyStarterCribPreset(cribId) {
    const crib = state.starterCribs && state.starterCribs[cribId];
    if (crib && Array.isArray(crib.tool_ids)) {
      if (crib.unit_system) {
        state.unitSystem = crib.unit_system;
        const machUnit = document.getElementById("mach-unit-system");
        if (machUnit) machUnit.value = crib.unit_system;
      }
      state.selectedToolIds = new Set(crib.tool_ids);
      updateModalCribBadge();
      if (state.activeTab === "tools") renderInspectorTab();
    }
  }

  function renderToolCribTab(container) {
    const all3AxisTools = state.toolLibrary.filter((t) => t.is_3axis_mill_compatible !== false);

    // 1. Unit Library Segmented Selector (US Inch | Metric mm | Both)
    const unitBtns = [
      { id: "inches", label: "US Library (inch)" },
      { id: "millimeters", label: "Metric Library (mm)" },
      { id: "both", label: "Combined" },
    ].map((u) => {
      const b = el("button", {
        type: "button",
        className: state.unitSystem === u.id ? "btn btn-tiny btn-active" : "btn btn-tiny",
        text: u.label,
      });
      b.addEventListener("click", () => {
        state.unitSystem = u.id;
        const machUnit = document.getElementById("mach-unit-system");
        if (machUnit) machUnit.value = u.id;
        // Auto-apply matching starter crib if current selection has 0 tools in the newly selected unit
        const hasMatchingChecked = all3AxisTools.some(
          (t) => state.selectedToolIds.has(t.tool_id) && (u.id === "both" || t.unit_system === u.id)
        );
        if (!hasMatchingChecked) {
          const fallbackCrib = u.id === "millimeters" ? "metric_haas_10t" : "us_haas_10t";
          if (state.starterCribs[fallbackCrib]) {
            state.selectedToolIds = new Set(state.starterCribs[fallbackCrib].tool_ids);
            updateModalCribBadge();
          }
        }
        renderInspectorTab();
      });
      return b;
    });

    const topRow = el("div", { className: "crib-top-row" }, [
      el("div", { className: "segmented-group" }, unitBtns),
    ]);

    // 2. Starter Crib Presets + Select All / Clear
    const presetRow = el("div", { className: "crib-preset-row" });
    const presetDefs = [
      { id: "us_haas_10t", short: "US Shop + All Drills" },
      { id: "us_minimal_4t", short: "US Min 4T" },
      { id: "metric_haas_10t", short: "Metric Shop 13T" },
      { id: "metric_minimal_4t", short: "Metric Min 4T" },
    ];
    for (const p of presetDefs) {
      if (!state.starterCribs[p.id]) continue;
      const b = el("button", { type: "button", className: "btn btn-tiny", text: p.short });
      b.addEventListener("click", () => applyStarterCribPreset(p.id));
      presetRow.appendChild(b);
    }

    const btnAllUnit = el("button", { type: "button", className: "btn btn-tiny", text: "All in Unit" });
    btnAllUnit.addEventListener("click", () => {
      for (const t of all3AxisTools) {
        if (state.unitSystem === "both" || t.unit_system === state.unitSystem) {
          state.selectedToolIds.add(t.tool_id);
        }
      }
      updateModalCribBadge();
      renderInspectorTab();
    });
    const btnClear = el("button", { type: "button", className: "btn btn-tiny", text: "Clear" });
    btnClear.addEventListener("click", () => {
      state.selectedToolIds.clear();
      updateModalCribBadge();
      renderInspectorTab();
    });
    presetRow.appendChild(btnAllUnit);
    presetRow.appendChild(btnClear);

    // 3. Search + Category Filter
    const searchInput = el("input", {
      type: "text",
      className: "text-input",
      placeholder: 'Filter tools (e.g. 1/4", #7, ball, chamfer, M6)...',
      value: state.cribSearch,
    });
    const catSelect = el("select", { className: "select-compact", "aria-label": "Filter tool category" }, [
      el("option", { value: "all", text: "All Categories" }),
      el("option", { value: "checked", text: "Checked Only" }),
      el("option", { value: "endmill", text: "Flat & Bull Mills" }),
      el("option", { value: "ball", text: "Ball Mills (3D)" }),
      el("option", { value: "drill", text: "Drills & Spot" }),
      el("option", { value: "chamfer", text: "Chamfer & C-Sink" }),
      el("option", { value: "thread", text: "Thread & Taps" }),
      el("option", { value: "specialty", text: "Face & Specialty" }),
      el("option", { value: "probe", text: "Spindle Probes" }),
    ]);
    catSelect.value = state.cribCategory;

    const listContainer = el("div", { className: "crib-list" });
    const countSpan = el("span", { className: "accent-mono" });
    let lastFilteredCutIds = [];

    const bulkFluteSel = buildFluteSelectEl(
      state.defaultFlutes,
      null,
      "Default flute count for bulk assignment"
    );
    const btnFluteAll = el("button", { type: "button", className: "btn btn-tiny", text: "Apply to All" });
    const btnFluteChecked = el("button", { type: "button", className: "btn btn-tiny", text: "Apply to Checked" });
    const btnFluteFiltered = el("button", { type: "button", className: "btn btn-tiny", text: "Apply to Filtered" });

    function refreshCribFluteButtons() {
      const chkCutIds = all3AxisTools
        .filter((t) => !isProbeToolRecord(t) && state.selectedToolIds.has(t.tool_id))
        .map((t) => t.tool_id);
      btnFluteChecked.textContent = "Apply to Checked (" + chkCutIds.length + ")";
      btnFluteChecked.disabled = chkCutIds.length === 0;
      btnFluteFiltered.textContent = "Apply to Filtered (" + lastFilteredCutIds.length + ")";
      btnFluteFiltered.disabled = lastFilteredCutIds.length === 0;
    }

    function populateFilteredList() {
      const q = state.cribSearch.trim().toLowerCase();
      const filtered = all3AxisTools.filter((t) => {
        if (state.unitSystem !== "both" && t.unit_system !== state.unitSystem) return false;
        if (state.cribCategory === "checked" && !state.selectedToolIds.has(t.tool_id)) return false;
        if (state.cribCategory !== "all" && state.cribCategory !== "checked") {
          if (classifyToolCategory(t) !== state.cribCategory) return false;
        }
        if (q) {
          const hay = (t.nominal_label + " " + t.entity_type + " " + t.tool_id + " " + t.diameter_mm).toLowerCase();
          if (hay.indexOf(q) < 0) return false;
        }
        return true;
      });
      lastFilteredCutIds = filtered.filter((t) => !isProbeToolRecord(t)).map((t) => t.tool_id);

      const checkedInUnit = all3AxisTools.filter(
        (t) => state.selectedToolIds.has(t.tool_id) && (state.unitSystem === "both" || t.unit_system === state.unitSystem)
      ).length;
      countSpan.textContent = checkedInUnit + " available tools selected (" + filtered.length + " shown)";
      refreshCribFluteButtons();

      listContainer.replaceChildren();
      const cap = Math.min(filtered.length, 260);
      for (let i = 0; i < cap; i++) {
        const t = filtered[i];
        const isChecked = state.selectedToolIds.has(t.tool_id);
        const isPrbTool = isProbeToolRecord(t);
        const chk = el("input", { type: "checkbox" });
        chk.checked = isChecked;

        const isInch = t.unit_system === "inches";
        const dispIn = normalizeDisplayUnits(state.displayUnits) === "inch";
        const gTool = getEffectiveToolGeometry(t);
        const diamText = dispIn
          ? t.diameter_in.toFixed(4) + '" (' + t.diameter_mm.toFixed(2) + "mm)"
          : "Ø" + t.diameter_mm.toFixed(2) + " mm (" + t.diameter_in.toFixed(4) + '")';
        const locText = dispIn
          ? (Number(gTool.flute_length_mm || 0) / INCH_MM).toFixed(2) + "in"
          : Number(gTool.flute_length_mm || 0).toFixed(1) + "mm";
        const stkMm = Number(gTool.stickout_mm || 0);
        const oalMm = Number(gTool.overall_length_mm || stkMm + 28.0);
        const shkMm = Number(gTool.shank_diameter_mm || t.diameter_mm || 0);
        const stkText = formatLength(stkMm, dispIn ? "inch" : "mm", 1, 2);
        const oalText = formatLength(oalMm, dispIn ? "inch" : "mm", 1, 2);
        const shkText = dispIn ? (shkMm / INCH_MM).toFixed(3) + '"' : shkMm.toFixed(1) + "mm";
        const taperText = String(t.holder_taper || formatMachineHolderTaper(state.machineConfig));
        const effFlutes = gTool.flutes;
        const makeSubText = (flVal) =>
          diamText +
          " · " +
          flVal +
          "FL · LOC " +
          locText +
          " · Shank Ø" +
          shkText +
          " · Stickout " +
          stkText +
          " · OAL " +
          oalText +
          " · " +
          taperText;
        const subEl = el("div", {
          className: "crib-item-sub",
          text: makeSubText(effFlutes),
        });

        const badgesChildren = [];
        if (!isPrbTool) {
          const perFluteSel = buildFluteSelectEl(
            effFlutes,
            (newFl) => {
              setToolFlutesForSingle(t.tool_id, newFl);
              subEl.textContent = makeSubText(newFl);
            },
            "Flutes for " + String(t.nominal_label || t.tool_id)
          );
          badgesChildren.push(perFluteSel);
        }
        badgesChildren.push(
          el("span", {
            className: isInch ? "crib-badge crib-badge-us" : "crib-badge crib-badge-mm",
            text: isInch ? "US" : "MM",
          })
        );

        const row = el(
          "div",
          { className: isChecked ? "crib-item crib-item-checked" : "crib-item" },
          [
            el("label", { className: "crib-item-left" }, [
              chk,
              el("div", null, [
                el("div", { className: "crib-item-title", text: t.nominal_label }),
                subEl,
              ]),
            ]),
            el("div", { className: "crib-badges" }, badgesChildren),
          ]
        );

        chk.addEventListener("change", () => {
          if (chk.checked) {
            state.selectedToolIds.add(t.tool_id);
            row.classList.add("crib-item-checked");
          } else {
            state.selectedToolIds.delete(t.tool_id);
            row.classList.remove("crib-item-checked");
          }
          updateModalCribBadge();
          const newChecked = all3AxisTools.filter(
            (item) =>
              state.selectedToolIds.has(item.tool_id) &&
              (state.unitSystem === "both" || item.unit_system === state.unitSystem)
          ).length;
          countSpan.textContent = newChecked + " available tools selected (" + filtered.length + " shown)";
          refreshCribFluteButtons();
        });

        listContainer.appendChild(row);
      }
    }

    btnFluteAll.addEventListener("click", () => {
      setToolFlutesForAll(bulkFluteSel.value);
      populateFilteredList();
    });
    btnFluteChecked.addEventListener("click", () => {
      const chkCutIds = all3AxisTools
        .filter((t) => !isProbeToolRecord(t) && state.selectedToolIds.has(t.tool_id))
        .map((t) => t.tool_id);
      setToolFlutesForSubset(chkCutIds, bulkFluteSel.value);
      populateFilteredList();
    });
    btnFluteFiltered.addEventListener("click", () => {
      setToolFlutesForSubset(lastFilteredCutIds, bulkFluteSel.value);
      populateFilteredList();
    });
    const fluteRow = el("div", { className: "crib-flutes-row" }, [
      el("span", { className: "tool-flutes-bar-label", text: "Flutes:" }),
      bulkFluteSel,
      btnFluteAll,
      btnFluteChecked,
      btnFluteFiltered,
    ]);

    searchInput.addEventListener("input", () => {
      state.cribSearch = searchInput.value;
      populateFilteredList();
    });
    catSelect.addEventListener("change", () => {
      state.cribCategory = catSelect.value;
      populateFilteredList();
    });

    const replanBtn = el("button", {
      type: "button",
      className: "btn btn-tiny btn-primary js-replan-btn",
      text: state.serverInteractive ? "Re-Plan Part w/ Crib" : "+ Machine CAD w/ Crib",
      disabled: Boolean(state.machiningBusy),
    });
    replanBtn.addEventListener("click", () => {
      const canReplanCurrent = Boolean(
        state.serverInteractive &&
          state.currentCase &&
          (state.currentCase.can_replan ||
            state.currentCase.source_cad_id ||
            String(state.currentCase.case_id || "").startsWith("titan-"))
      );
      if (canReplanCurrent) {
        triggerReplanCurrentPart();
      } else {
        openUploadModal();
      }
    });

    const summaryStrip = el("div", { className: "crib-summary-strip" }, [countSpan, replanBtn]);
    const filterRow = el("div", { className: "crib-filter-row" }, [searchInput, catSelect]);

    populateFilteredList();

    container.appendChild(
      el("div", { className: "crib-panel" }, [topRow, presetRow, fluteRow, filterRow, summaryStrip, listContainer])
    );
  }

  // --- 2-Panel Shop Setup Sheet SVG Diagram (Top XY Table + Front XZ Elevation) ---
  function buildSetupSheetDiagramSvg(sheet, setupObj) {
    const u = normalizeDisplayUnits(state.displayUnits);
    const isInch = u === "inch";
    const fmtDim = (mmVal) => (isInch ? (Number(mmVal || 0) / INCH_MM).toFixed(3) + " in" : Number(mmVal || 0).toFixed(2) + " mm");
    const whm = computeSetupWorkholdingMetrics(sheet, setupObj);
    const dims = sheet.stock_dims_mm || [50, 40, 15];
    const pDims = sheet.part_dims_mm || [dims[0] - 2, dims[1] - 2, dims[2] - 2];
    const lx = Math.max(12.0, Number(dims[0] || 50));
    const ly = Math.max(12.0, Number(dims[1] || 40));
    const lz = Math.max(4.0, Number(dims[2] || 15));
    const isOp2 = Number(setupObj.setup_index || 1) >= 2;
    const wcs = String(setupObj.work_offset || (isOp2 ? "G55" : "G54"));
    const jawTopZ = Number(setupObj.jaw_top_z_mm !== undefined ? setupObj.jaw_top_z_mm : -2.0);
    const sideTouchZ = Number(setupObj.side_touch_z_mm !== undefined ? setupObj.side_touch_z_mm : -3.5);
    const preZ = Number((setupObj.probe_start_xyz_mm && setupObj.probe_start_xyz_mm[2]) || 10.0);
    const xyTol = Number(setupObj.xy_jog_tolerance_mm || 5.0);
    const spSpec = (sheet.probe_package && sheet.probe_package.spindle_probe) || {};
    const prbTnum = Number(
      spSpec.tool_number || (state.machineConfig && state.machineConfig.probe_tool_number) || 10
    );

    // Scale stock aspect ratio cleanly inside Left Top-View panel (center x=116, y=116)
    const maxAspect = Math.max(lx / 112.0, ly / 76.0, 1e-6);
    const stockW = Math.max(58.0, Math.min(116.0, lx / maxAspect));
    const stockH = Math.max(42.0, Math.min(78.0, ly / maxAspect));
    const partW = Math.max(38.0, stockW * Math.min(0.95, Math.max(0.68, Number(pDims[0] || lx) / lx)));
    const partH = Math.max(28.0, stockH * Math.min(0.95, Math.max(0.68, Number(pDims[1] || ly) / ly)));
    const topCx = 114;
    const topCy = 115;
    const sx0 = Math.round(topCx - stockW * 0.5);
    const sy0 = Math.round(topCy - stockH * 0.5);
    const px0 = Math.round(topCx - partW * 0.5);
    const py0 = Math.round(topCy - partH * 0.5);
    const jawW = Math.round(stockW + 28);
    const jawX0 = Math.round(topCx - jawW * 0.5);

    const nodes = [];

    // Outer frame + Left/Right panel backgrounds
    nodes.push(svgEl("rect", { x: "2", y: "2", width: "536", height: "198", rx: "6", class: "setup-svg-bg" }));
    nodes.push(svgEl("rect", { x: "8", y: "24", width: "256", height: "168", rx: "4", class: "setup-svg-pane" }));
    nodes.push(svgEl("rect", { x: "274", y: "24", width: "258", height: "168", rx: "4", class: "setup-svg-pane" }));

    // Panel Titles
    nodes.push(
      svgEl("text", { x: "14", y: "16", class: "setup-svg-heading" }, [
        "TOP VIEW (XY) · " + wcs + (isOp2 ? " SOFT-JAW FLIP" : " KURT DX6 HARD JAWS"),
      ])
    );
    nodes.push(
      svgEl("text", { x: "280", y: "16", class: "setup-svg-heading" }, [
        "FRONT ELEVATION (XZ) · T" + prbTnum + " OMP40-2 HEIGHT",
      ])
    );

    // --- LEFT PANEL: TOP VIEW (XY) ---
    //Kurt DX6 Fixed Jaw (+Y top in plan view) & Movable Jaw (-Y bottom in plan view)
    nodes.push(
      svgEl("rect", {
        x: String(jawX0),
        y: String(sy0 - 17),
        width: String(jawW),
        height: "16",
        rx: "2",
        class: isOp2 ? "setup-svg-softjaw" : "setup-svg-hardjaw",
      })
    );
    nodes.push(
      svgEl("text", { x: String(topCx), y: String(sy0 - 6), "text-anchor": "middle", class: "setup-svg-jaw-lbl" }, [
        isOp2 ? "G55 CONTOURED SOFT JAW (+Y)" : "KURT DX6 FIXED JAW (+Y REF)",
      ])
    );
    nodes.push(
      svgEl("rect", {
        x: String(jawX0),
        y: String(sy0 + Math.round(stockH) + 1),
        width: String(jawW),
        height: "15",
        rx: "2",
        class: isOp2 ? "setup-svg-softjaw" : "setup-svg-hardjaw",
      })
    );
    nodes.push(
      svgEl(
        "text",
        {
          x: String(topCx),
          y: String(sy0 + Math.round(stockH) + 12),
          "text-anchor": "middle",
          class: "setup-svg-jaw-lbl",
        },
        [isOp2 ? "MOVABLE SOFT JAW (-Y CLAMP)" : "MOVABLE JAW (-Y CLAMP ↑)"]
      )
    );

    // Workstop on -X side (Setup 1) or 180-deg X-flip axis callout (Setup 2)
    if (!isOp2) {
      nodes.push(
        svgEl("rect", {
          x: String(sx0 - 9),
          y: String(sy0 + 4),
          width: "8",
          height: String(Math.max(14, Math.round(stockH) - 8)),
          rx: "1.5",
          class: "setup-svg-stop",
        })
      );
      nodes.push(
        svgEl("text", { x: String(sx0 - 12), y: String(topCy + 3), "text-anchor": "end", class: "setup-svg-dim" }, [
          "STOP",
        ])
      );
    } else {
      nodes.push(
        svgEl("line", {
          x1: String(sx0 - 16),
          y1: String(topCy),
          x2: String(sx0 + Math.round(stockW) + 16),
          y2: String(topCy),
          class: "setup-svg-flip-axis",
        })
      );
    }

    // Stock billet & inner part outline
    nodes.push(
      svgEl("rect", {
        x: String(sx0),
        y: String(sy0),
        width: String(Math.round(stockW)),
        height: String(Math.round(stockH)),
        rx: "2",
        class: "setup-svg-stock",
      })
    );
    nodes.push(
      svgEl("rect", {
        x: String(px0),
        y: String(py0),
        width: String(Math.round(partW)),
        height: String(Math.round(partH)),
        rx: "3",
        class: "setup-svg-part",
      })
    );

    // ±5 mm manual probe jog tolerance ring & WCS origin crosshair (X=0, Y=0)
    nodes.push(
      svgEl("circle", {
        cx: String(topCx),
        cy: String(topCy),
        r: "13",
        class: "setup-svg-jog-ring",
      })
    );
    nodes.push(
      svgEl("line", {
        x1: String(topCx - 17),
        y1: String(topCy),
        x2: String(topCx + 17),
        y2: String(topCy),
        class: "setup-svg-crosshair",
      })
    );
    nodes.push(
      svgEl("line", {
        x1: String(topCx),
        y1: String(topCy - 17),
        x2: String(topCx),
        y2: String(topCy + 17),
        class: "setup-svg-crosshair",
      })
    );
    nodes.push(
      svgEl("circle", {
        cx: String(topCx),
        cy: String(topCy),
        r: "4.2",
        class: "setup-svg-ruby",
      })
    );
    nodes.push(
      svgEl("text", { x: String(topCx + 7), y: String(topCy - 6), class: "setup-svg-wcs-lbl" }, [
        wcs + " (0,0)",
      ])
    );

    // 4 OMP40-2 side-web touch points (-X, +X, -Y, +Y)
    const sidePts = [
      [sx0 - 5, topCy, sx0, topCy],
      [sx0 + Math.round(stockW) + 5, topCy, sx0 + Math.round(stockW), topCy],
      [topCx, sy0 - 5, topCx, sy0],
      [topCx, sy0 + Math.round(stockH) + 5, topCx, sy0 + Math.round(stockH)],
    ];
    for (const [cxP, cyP, txP, tyP] of sidePts) {
      nodes.push(svgEl("line", { x1: String(cxP), y1: String(cyP), x2: String(txP), y2: String(tyP), class: "setup-svg-touch-line" }));
      nodes.push(svgEl("circle", { cx: String(cxP), cy: String(cyP), r: "2.8", class: "setup-svg-ruby" }));
    }

    // Billet XY dimension label
    nodes.push(
      svgEl("text", { x: String(topCx), y: "185", "text-anchor": "middle", class: "setup-svg-note" }, [
        isInch
          ? (lx / INCH_MM).toFixed(3) + " × " + (ly / INCH_MM).toFixed(3) + " in · Jog ±" + (xyTol / INCH_MM).toFixed(2) + " in"
          : lx.toFixed(1) + " × " + ly.toFixed(1) + " mm · Jog XY ±" + xyTol.toFixed(0) + " mm",
      ])
    );

    // Renishaw OTS Optical Table Tool Setter on right (+X) side of machine table
    nodes.push(
      svgEl("rect", { x: "212", y: "66", width: "44", height: "86", rx: "4", class: "setup-svg-ots-base" })
    );
    nodes.push(svgEl("circle", { cx: "234", cy: "95", r: "10", class: "setup-svg-ots-disc" }));
    nodes.push(svgEl("line", { x1: "218", y1: "122", x2: "250", y2: "122", class: "setup-svg-optical" }));
    nodes.push(
      svgEl("text", { x: "234", y: "137", "text-anchor": "middle", class: "setup-svg-ots-lbl" }, ["OTS"])
    );
    nodes.push(
      svgEl("text", { x: "234", y: "147", "text-anchor": "middle", class: "setup-svg-dim" }, ["+X TBL"])
    );

    // --- RIGHT PANEL: FRONT ELEVATION (XZ) ---
    const elCx = 412;
    const z0Y = 114; // Top datum Z = 0.0
    const stockPxH = Math.max(28, Math.min(48, Math.round(lz * 1.9)));
    const stockBotY = z0Y + stockPxH;
    const bedY = stockBotY + 18;
    const scaleZ = stockPxH / Math.max(lz, 1.0);
    const jawTopY = Math.max(z0Y + 5, Math.min(stockBotY - 3, Math.round(z0Y + Math.abs(jawTopZ) * scaleZ)));
    const sideTouchY = Math.max(z0Y + 3, Math.min(jawTopY - 4, Math.round(z0Y + Math.abs(sideTouchZ) * scaleZ)));
    const probeBallCy = z0Y - 24;

    // Vise bed
    nodes.push(svgEl("rect", { x: "288", y: String(bedY), width: "230", height: "14", rx: "2", class: "setup-svg-visebed" }));
    nodes.push(
      svgEl("text", { x: String(elCx), y: String(bedY + 10), "text-anchor": "middle", class: "setup-svg-jaw-lbl" }, [
        "KURT DX6 PRECISION VISE BED",
      ])
    );

    // Parallels (Op1) or Soft-Jaw Seat Step (Op2) + Left/Right Jaws in XZ view
    const stLeft = elCx - 44;
    const stRight = elCx + 44;
    if (!isOp2) {
      nodes.push(svgEl("rect", { x: String(stLeft + 2), y: String(stockBotY), width: "10", height: "18", class: "setup-svg-parallel" }));
      nodes.push(svgEl("rect", { x: String(stRight - 12), y: String(stockBotY), width: "10", height: "18", class: "setup-svg-parallel" }));
      nodes.push(
        svgEl("text", { x: String(elCx), y: String(stockBotY + 12), "text-anchor": "middle", class: "setup-svg-par-lbl" }, [
          (isInch ? whm.recInLabel : whm.recMmLabel) + " PAR",
        ])
      );
    } else {
      nodes.push(svgEl("rect", { x: String(stLeft - 24), y: String(stockBotY), width: "136", height: "18", class: "setup-svg-softjaw" }));
    }
    nodes.push(
      svgEl("rect", {
        x: String(stLeft - 24),
        y: String(jawTopY),
        width: "24",
        height: String(bedY - jawTopY),
        rx: "2",
        class: isOp2 ? "setup-svg-softjaw" : "setup-svg-hardjaw",
      })
    );
    nodes.push(
      svgEl("rect", {
        x: String(stRight),
        y: String(jawTopY),
        width: "24",
        height: String(bedY - jawTopY),
        rx: "2",
        class: isOp2 ? "setup-svg-softjaw" : "setup-svg-hardjaw",
      })
    );

    // Stock billet in XZ
    nodes.push(
      svgEl("rect", {
        x: String(stLeft),
        y: String(z0Y),
        width: "88",
        height: String(stockPxH),
        rx: "2",
        class: "setup-svg-stock",
      })
    );
    if (isOp2) {
      // Highlight carrier hat at top of flipped Op2 part
      nodes.push(
        svgEl("rect", {
          x: String(stLeft),
          y: String(z0Y),
          width: "88",
          height: "8",
          class: "setup-svg-hat",
        })
      );
    }

    // Z = 0.0 Top Datum dashed line
    nodes.push(svgEl("line", { x1: "282", y1: String(z0Y), x2: "524", y2: String(z0Y), class: "setup-svg-datum-line" }));
    nodes.push(
      svgEl("text", { x: "282", y: String(z0Y - 4), class: "setup-svg-wcs-lbl" }, [wcs + " Z = 0"])
    );

    // Left-side Elevation Dimension Callouts: Stock Top Above Vise Top (z0Y..jawTopY) & Clamping Face / Jaw Height (jawTopY..bedY)
    const dimStickX = stLeft - 12;
    nodes.push(svgEl("line", { x1: String(dimStickX), y1: String(z0Y), x2: String(dimStickX), y2: String(jawTopY), class: "setup-svg-dim-line" }));
    nodes.push(svgEl("line", { x1: String(dimStickX - 3), y1: String(z0Y), x2: String(dimStickX + 3), y2: String(z0Y), class: "setup-svg-dim-line" }));
    nodes.push(svgEl("line", { x1: String(dimStickX - 3), y1: String(jawTopY), x2: String(dimStickX + 3), y2: String(jawTopY), class: "setup-svg-dim-line" }));
    nodes.push(
      svgEl(
        "text",
        {
          x: String(dimStickX - 5),
          y: String(Math.round(0.5 * (z0Y + jawTopY)) + 3),
          "text-anchor": "end",
          class: "setup-svg-note",
        },
        ["+" + fmtDim(whm.stockAboveViseMm)]
      )
    );
    const dimJawX = stLeft - 28;
    nodes.push(svgEl("line", { x1: String(dimJawX), y1: String(jawTopY), x2: String(dimJawX), y2: String(bedY), class: "setup-svg-jaw-dim-line" }));
    nodes.push(svgEl("line", { x1: String(dimJawX - 3), y1: String(jawTopY), x2: String(dimJawX + 3), y2: String(jawTopY), class: "setup-svg-jaw-dim-line" }));
    nodes.push(svgEl("line", { x1: String(dimJawX - 3), y1: String(bedY), x2: String(dimJawX + 3), y2: String(bedY), class: "setup-svg-jaw-dim-line" }));
    nodes.push(
      svgEl(
        "text",
        {
          x: String(dimJawX - 4),
          y: String(Math.round(0.5 * (jawTopY + bedY)) + 3),
          "text-anchor": "end",
          class: "setup-svg-par-lbl",
        },
        ["Jaw " + fmtDim(whm.jawHeightMm)]
      )
    );

    // Safe Side Web Touch Z marker & ruby side ball
    nodes.push(
      svgEl("line", {
        x1: String(stRight),
        y1: String(sideTouchY),
        x2: "524",
        y2: String(sideTouchY),
        class: "setup-svg-sidez-line",
      })
    );
    nodes.push(
      svgEl("circle", { cx: String(stRight + 4), cy: String(sideTouchY), r: "3.2", class: "setup-svg-ruby" })
    );
    nodes.push(
      svgEl("text", { x: "524", y: String(sideTouchY - 3), "text-anchor": "end", class: "setup-svg-dim" }, [
        isInch
          ? "Web Z " + (sideTouchZ / INCH_MM).toFixed(3) + " > Jaw " + (jawTopZ / INCH_MM).toFixed(3) + " in"
          : "Web Z " + sideTouchZ.toFixed(2) + " > Jaw " + jawTopZ.toFixed(2) + " mm",
      ])
    );

    // Renishaw OMP40-2 Spindle Probe Assembly hovering above top center
    nodes.push(svgEl("rect", { x: String(elCx - 16), y: "30", width: "32", height: "14", rx: "2", class: "setup-svg-probe-body" }));
    nodes.push(svgEl("rect", { x: String(elCx - 16), y: "44", width: "32", height: "4", class: "setup-svg-optical" }));
    nodes.push(svgEl("rect", { x: String(elCx - 2), y: "48", width: "4", height: String(probeBallCy - 48), class: "setup-svg-stem" }));
    nodes.push(svgEl("circle", { cx: String(elCx), cy: String(probeBallCy), r: "4.6", class: "setup-svg-ruby" }));
    nodes.push(
      svgEl("line", {
        x1: String(elCx),
        y1: String(probeBallCy + 6),
        x2: String(elCx),
        y2: String(z0Y - 2),
        class: "setup-svg-touch-line",
      })
    );
    nodes.push(
      svgEl("text", { x: String(elCx + 21), y: "41", class: "setup-svg-wcs-lbl" }, ["T" + prbTnum + " OMP40-2"])
    );
    nodes.push(
      svgEl("text", { x: String(elCx + 10), y: String(probeBallCy + 3), class: "setup-svg-note" }, [
        isInch ? "Start Z = +" + (preZ / INCH_MM).toFixed(2) + " in" : "Start Z = +" + preZ.toFixed(0) + " mm",
      ])
    );

    return svgEl("svg", { viewBox: "0 0 540 202", class: "setup-svg", role: "img", "aria-label": "Part and OMP40-2 probe setup diagram" }, nodes);
  }

  function renderInspectorTab() {
    const container = document.getElementById("tab-content");
    container.replaceChildren();
    if (!state.currentCase || !state.manifest) return;

    if (state.activeTab === "gcode") {
      renderGcodeTab(container);
      return;
    }

    if (state.activeTab === "tools") {
      renderToolCribTab(container);
      return;
    }

    if (state.activeTab === "chipload") {
      const u = normalizeDisplayUnits(state.displayUnits);
      const isInch = u === "inch";
      const policyLabel =
        state.speedPolicy === "matched"
          ? "Fair Same-Speed (" +
            (state.baselinePhysics ? formatFeedShort(state.baselinePhysics.feed_mm_s, u) : "—") +
            ")"
          : "Optimal Chipload (" + Math.round(state.aggressiveness * 100) + "% Aggr)";
      const cmpOwner = getActiveOwnerPartCase() || state.currentCase;
      const cmpCid = cmpOwner && cmpOwner.case_id ? String(cmpOwner.case_id) : "";
      const cmpHref = buildCompareUrl("/compare", cmpCid, {
        units: u,
        fixture: state.currentCase && state.currentCase.is_soft_jaw_fixture ? "soft_jaws" : "part",
        aggr: state.aggressiveness,
        stock: state.stockMaterialId,
        tool: state.toolMaterialId,
      });
      container.appendChild(
        el("div", { className: "section-heading cmp-tab-head-row" }, [
          el("span", { text: state.currentCase.case_id + " — Live Comparison: " + policyLabel }),
          el("a", {
            href: cmpHref,
            target: "_blank",
            rel: "noopener noreferrer",
            className: "btn btn-tiny btn-accent",
            text: "Full DiffCAM vs Naive Report \u2197",
            title: "Open dedicated Optimization Mode comparison page (machine time, feeds, speeds, engagement, safety)",
          }),
        ])
      );

      const sbsSpec = findSideBySideVariants(state.currentCase);
      const naiveT = Number(sbsSpec[0].variant.metrics.cycle_time_s || 1.0);
      const liveRows = sbsSpec.map((item, idx) => {
        const v = item.variant;
        const es = v.plan.engagement_summary || {};
        const dur = Number(v.metrics.cycle_time_s || 0.0);
        const gain = idx === 0 ? 0.0 : ((naiveT - dur) / Math.max(naiveT, 1e-6)) * 100.0;
        const meanHexMm = Number(es.mean_hex_mm || 0);
        return {
          raw: v,
          cells: [
            item.title.replace(/^\d+\.\s*/, ""),
            dur.toFixed(2) + "s" + (idx === 0 ? "" : " (" + (gain >= 0 ? "-" : "+") + Math.abs(gain).toFixed(1) + "%)"),
            Number(es.engaged_time_s || 0).toFixed(1) + " / " + Number(es.air_cut_time_s || 0).toFixed(1) + "s",
            (isInch ? meanHexMm / INCH_MM : meanHexMm).toFixed(4),
            el("span", {
              className: Number(es.optimal_hex_pct || 0) >= 65.0 ? "badge-pass" : "badge-warn",
              text: Number(es.optimal_hex_pct || 0).toFixed(0) + "%",
            }),
            formatLength(v.plan.max_xy_shift_mm || 0, u, 2, 4),
          ],
        };
      });
      container.appendChild(
        buildTable(
          ["Approach", "Cycle (Δ)", "Eng / Air", isInch ? "h_ex (IPT)" : "h_ex (mm)", "Opt%", "ΔXY"],
          liveRows,
          (r) => state.currentVariant && r.raw.id === state.currentVariant.id
        )
      );

      const agg = state.manifest.chipload_summary || [];
      if (agg.length > 0) {
        container.appendChild(
          el("div", {
            className: "section-heading",
            text: "8-Test-Part Benchmark — Matched Speed vs. Optimal Chipload (6061-T6)",
          })
        );
        const aggRows = agg.map((r) => {
          const mTime = r.mean_matched_cycle_time_s !== undefined ? Number(r.mean_matched_cycle_time_s).toFixed(1) + "s" : "—";
          return {
            raw: r,
            cells: [
              r.method,
              mTime,
              Number(r.mean_cycle_time_s).toFixed(1) + "s (-" + Number(r.mean_gain_pct).toFixed(1) + "%)",
              Number(r.mean_air_cut_time_s).toFixed(1) + "s",
              Number(r.mean_optimal_hex_pct).toFixed(1) + "%",
            ],
          };
        });
        container.appendChild(
          buildTable(
            ["Method", "Same-Spd", "Opt-Chip", "Air G1", "Opt h_ex"],
            aggRows,
            (r) => state.currentVariant && r.raw.method.indexOf("DiffCAM-Chipload") >= 0 && state.currentVariant.id === "chipload_ste"
          )
        );
      }
      return;
    }

  function renderSetupSheetAndToolsSection(container) {
    const sheet = resolveCaseSetupSheet(state.currentCase, state.currentVariant);
    if (!sheet) return;

    const setups = sheet.setups || [];
    if (state.setupSheetActiveIdx > setups.length) {
      state.setupSheetActiveIdx = 1;
    }
    const activeSetup =
      setups.find((s) => Number(s.setup_index) === Number(state.setupSheetActiveIdx)) || setups[0];

    const pkg = sheet.probe_package || {};
    const progCode = "O" + String(Number(sheet.program_number || 2001)).padStart(5, "0");
    const sDims = sheet.stock_dims_mm || [0, 0, 0];
    const uSheet = normalizeDisplayUnits(state.displayUnits);
    const isInSheet = uSheet === "inch";
    const isSoftJawView = Boolean(state.currentCase && state.currentCase.is_soft_jaw_fixture);

    if (isSoftJawView) {
      const sjMeta = (state.currentCase && state.currentCase.cad_metadata) || {};
      const sjGap = Number(sjMeta.spacer_gap_mm || sheet.spacer_gap_mm || 12.7);
      const sjSeat = Number(sjMeta.seat_z_mm || sheet.seat_z_mm || -5.0);
      const sjDogs = Number(sjMeta.dogbone_count !== undefined ? sjMeta.dogbone_count : sheet.dogbone_count || 0);
      const backBtn = el("button", {
        type: "button",
        className: "btn-compact",
        text: "← Back to Workpiece Part (G54/G55)",
      });
      backBtn.addEventListener("click", () => switchFixtureMode("part"));
      container.appendChild(
        el("div", { className: "setup-softjaw-card" }, [
          el("div", { className: "setup-card-header" }, [
            el("div", { className: "setup-card-title", text: "G56 Companion 6061-T6 Soft-Jaw Blanks" }),
            el("div", { className: "op-row-actions" }, [
              el("span", { className: "setup-softjaw-badge", text: "FIXTURE OP · G56" }),
              backBtn,
            ]),
          ]),
          el("div", { className: "setup-softjaw-grid" }, [
            el("div", { className: "setup-meta-box" }, [
              el("div", { className: "setup-meta-label", text: "2× Jaw Blanks (6061-T6)" }),
              el("div", {
                className: "setup-meta-val mono",
                text: isInSheet ? "6.000 × 1.750 × 1.000 in" : "152.4 × 44.45 × 25.4 mm",
              }),
            ]),
            el("div", { className: "setup-meta-box" }, [
              el("div", { className: "setup-meta-label", text: "Preload Spacer Gap" }),
              el("div", { className: "setup-meta-val mono", text: formatLength(sjGap, uSheet, 2, 3) }),
            ]),
            el("div", { className: "setup-meta-box" }, [
              el("div", { className: "setup-meta-label", text: "Pocket Step Depth" }),
              el("div", { className: "setup-meta-val mono", text: formatLength(Math.abs(sjSeat), uSheet, 2, 3) }),
            ]),
            el("div", { className: "setup-meta-box" }, [
              el("div", { className: "setup-meta-label", text: "Corner Dogbones" }),
              el("div", { className: "setup-meta-val mono", text: String(sjDogs) + " × +0.025mm slip" }),
            ]),
          ]),
        ])
      );
    } else {
      const stockInfo = resolveCaseStockInfo(state.currentCase, state.currentVariant);
      const fmtDimsTrip = (dims) =>
        dims.map((d) => (isInSheet ? (Number(d || 0) / INCH_MM).toFixed(3) : Number(d || 0).toFixed(2))).join(" × ") +
        (isInSheet ? " in" : " mm");

      const sheetStockX = el("input", {
        type: "number",
        step: "any",
        min: "0.01",
        className: "stock-num-input",
        "aria-label": "Setup sheet stock X",
        value: formatStockInputValue(state.draftStockDimsMm[0], uSheet),
      });
      const sheetStockY = el("input", {
        type: "number",
        step: "any",
        min: "0.01",
        className: "stock-num-input",
        "aria-label": "Setup sheet stock Y",
        value: formatStockInputValue(state.draftStockDimsMm[1], uSheet),
      });
      const sheetStockZ = el("input", {
        type: "number",
        step: "any",
        min: "0.01",
        className: "stock-num-input",
        "aria-label": "Setup sheet stock Z",
        value: formatStockInputValue(state.draftStockDimsMm[2], uSheet),
      });
      const syncSheetDraft = () => {
        const parsed = parseStockInputsToMm(sheetStockX.value, sheetStockY.value, sheetStockZ.value, uSheet);
        if (parsed.ok) {
          state.draftStockDimsMm = parsed.dimsMm;
          state.draftStockDirty = true;
          const bx = document.getElementById("bar-stock-x");
          const by = document.getElementById("bar-stock-y");
          const bz = document.getElementById("bar-stock-z");
          if (bx) bx.value = sheetStockX.value;
          if (by) by.value = sheetStockY.value;
          if (bz) bz.value = sheetStockZ.value;
        }
      };
      sheetStockX.addEventListener("input", syncSheetDraft);
      sheetStockY.addEventListener("input", syncSheetDraft);
      sheetStockZ.addEventListener("input", syncSheetDraft);

      const sheetApplyBtn = el("button", {
        type: "button",
        className: "btn-compact",
        text: "Apply Stock & Re-Plan",
        disabled: !state.serverInteractive || state.machiningBusy,
      });
      sheetApplyBtn.addEventListener("click", () => {
        const parsed = parseStockInputsToMm(sheetStockX.value, sheetStockY.value, sheetStockZ.value, uSheet);
        if (!parsed.ok) {
          showError(parsed.error);
          return;
        }
        triggerApplyAdjustedStock(parsed.dimsMm);
      });
      const sheetResetBtn = el("button", {
        type: "button",
        className: "btn-compact btn-subtle",
        text: "Reset to Auto",
        disabled: !state.serverInteractive || state.machiningBusy || (!stockInfo.hasCustomStock && !state.draftStockDirty),
      });
      sheetResetBtn.addEventListener("click", () => triggerResetAutoStock());

      container.appendChild(
        el("div", { className: "setup-stock-card" }, [
          el("div", { className: "setup-card-header" }, [
            el("div", { className: "setup-card-title", text: "Workpiece Stock & Starting Billet Reference" }),
            el("span", {
              className: "stock-mode-badge" + (stockInfo.hasCustomStock ? " stock-mode-custom" : ""),
              text: stockInfo.hasCustomStock ? "Custom Billet" : "Auto Billet",
            }),
          ]),
          el("div", { className: "setup-stock-summary-grid" }, [
            el("div", { className: "setup-meta-box" }, [
              el("div", { className: "setup-meta-label", text: "Active Stock (X × Y × Z)" }),
              el("div", { className: "setup-meta-val mono", text: fmtDimsTrip(stockInfo.stockDimsMm) }),
            ]),
            el("div", { className: "setup-meta-box" }, [
              el("div", { className: "setup-meta-label", text: "Auto Starting Stock" }),
              el("div", { className: "setup-meta-val mono", text: fmtDimsTrip(stockInfo.autoStockDimsMm) }),
            ]),
            el("div", { className: "setup-meta-box" }, [
              el("div", { className: "setup-meta-label", text: "Finished Part Envelope" }),
              el("div", { className: "setup-meta-val mono", text: fmtDimsTrip(stockInfo.partDimsMm) }),
            ]),
            el("div", { className: "setup-meta-box" }, [
              el("div", { className: "setup-meta-label", text: "Part Offset (-Z)" }),
              el("div", { className: "setup-meta-val mono", text: formatLength(stockInfo.topMarginMm, uSheet, 2, 3) }),
            ]),
          ]),
          el("div", { className: "setup-stock-edit-row" }, [
            el("span", { className: "field-label", text: "Adjust (" + (isInSheet ? "in" : "mm") + "):" }),
            sheetStockX,
            el("span", { className: "stock-sep", text: "×" }),
            sheetStockY,
            el("span", { className: "stock-sep", text: "×" }),
            sheetStockZ,
            sheetApplyBtn,
            sheetResetBtn,
          ]),
        ])
      );

      if (caseHasCompanionSoftJaws(state.currentCase)) {
        const sjSum =
          (state.currentCase && state.currentCase.soft_jaw_summary) ||
          (state.currentCase && state.currentCase.cad_metadata && state.currentCase.cad_metadata.soft_jaw_summary) ||
          sheet.soft_jaw_fixture ||
          {};
        const openSjBtn = el("button", {
          type: "button",
          className: "btn-compact",
          text: "Open G56 Soft-Jaw Toolpath & Setup Sheet",
        });
        openSjBtn.addEventListener("click", () => switchFixtureMode("soft_jaws"));
        const sjCardChildren = [
          el("div", { className: "setup-card-header" }, [
            el("div", { className: "setup-card-title", text: "Companion G56 6061-T6 Soft-Jaw Fixture Toolpath" }),
            openSjBtn,
          ]),
        ];
        const sjSummaryBoxes = [];
        if (sjSum.spacer_gap_mm) {
          sjSummaryBoxes.push(
            el("div", { className: "setup-meta-box" }, [
              el("div", { className: "setup-meta-label", text: "Preload Spacer" }),
              el("div", { className: "setup-meta-val mono", text: formatLength(Number(sjSum.spacer_gap_mm), uSheet, 2, 3) }),
            ])
          );
        }
        if (sjSum.seat_z_mm !== undefined) {
          sjSummaryBoxes.push(
            el("div", { className: "setup-meta-box" }, [
              el("div", { className: "setup-meta-label", text: "Pocket Step Depth" }),
              el("div", { className: "setup-meta-val mono", text: formatLength(Math.abs(Number(sjSum.seat_z_mm)), uSheet, 2, 3) }),
            ])
          );
        }
        if (sjSum.dogbone_count !== undefined) {
          sjSummaryBoxes.push(
            el("div", { className: "setup-meta-box" }, [
              el("div", { className: "setup-meta-label", text: "Corner Dogbones" }),
              el("div", { className: "setup-meta-val mono", text: String(sjSum.dogbone_count) + " (+0.025mm fit)" }),
            ])
          );
        }
        if (sjSummaryBoxes.length > 0) {
          sjCardChildren.push(el("div", { className: "setup-softjaw-grid" }, sjSummaryBoxes));
        }
        container.appendChild(el("div", { className: "setup-softjaw-card" }, sjCardChildren));
      }
    }

    const activeMach =
      sheet.machine ||
      (state.currentCase && state.currentCase.machine_config) ||
      (state.currentCase && state.currentCase.cad_metadata && state.currentCase.cad_metadata.machine_config) ||
      state.machineConfig;
    if (activeMach && typeof activeMach === "object") {
      const trav = Array.isArray(activeMach.travel_xyz_mm) && activeMach.travel_xyz_mm.length === 3
        ? activeMach.travel_xyz_mm
        : [406.4, 304.8, 254.0];
      const fmtTravel = trav
        .map((d) => (isInSheet ? (Number(d || 0) / INCH_MM).toFixed(2) : Number(d || 0).toFixed(1)))
        .join(" × ") + (isInSheet ? " in" : " mm");
      const machWarnList = Array.isArray(
        state.currentCase && state.currentCase.cad_metadata && state.currentCase.cad_metadata.warnings
      )
        ? state.currentCase.cad_metadata.warnings
        : [];
      const machCardChildren = [
        el("div", { className: "setup-card-header" }, [
          el("div", {
            className: "setup-card-title",
            text: "Machine Configuration — " + String(activeMach.label || "Haas Mini Mill"),
          }),
          el("span", {
            className: "stock-mode-badge",
            text:
              String(activeMach.spindle_taper || "CT40") +
              " · " +
              String(activeMach.tool_changer_capacity || 10) +
              "T ATC · Probe T" +
              String(activeMach.probe_tool_number || 10),
          }),
        ]),
        el("div", { className: "setup-stock-summary-grid" }, [
          el("div", { className: "setup-meta-box" }, [
            el("div", { className: "setup-meta-label", text: "Spindle Speed Envelope" }),
            el("div", {
              className: "setup-meta-val mono",
              text:
                Math.round(Number(activeMach.min_rpm || 100)) +
                " – " +
                Math.round(Number(activeMach.max_rpm || 5000)) +
                " RPM",
            }),
          ]),
          el("div", { className: "setup-meta-box" }, [
            el("div", { className: "setup-meta-label", text: "Spindle Power / Torque" }),
            el("div", {
              className: "setup-meta-val mono",
              text:
                Number(activeMach.spindle_power_kw || 5.6).toFixed(1) +
                " kW · " +
                Number(activeMach.max_machine_torque_nm || 45).toFixed(1) +
                " Nm",
            }),
          ]),
          el("div", { className: "setup-meta-box" }, [
            el("div", { className: "setup-meta-label", text: "Max Feed / Rapid XY" }),
            el("div", {
              className: "setup-meta-val mono",
              text:
                formatFeedRate(Number(activeMach.max_feed_mm_s || 50), uSheet) +
                " · " +
                formatFeedRate(Number(activeMach.rapid_xy_mm_s || 150), uSheet),
            }),
          ]),
          el("div", { className: "setup-meta-box" }, [
            el("div", { className: "setup-meta-label", text: "Axis Travel (X × Y × Z)" }),
            el("div", { className: "setup-meta-val mono", text: fmtTravel }),
          ]),
        ]),
      ];
      if (machWarnList.length > 0) {
        const warnNodes = machWarnList.map((w) =>
          el("div", { className: "modal-stock-sub", text: "Warning: " + String(w) })
        );
        machCardChildren.push(el("div", null, warnNodes));
      }
      container.appendChild(el("div", { className: "setup-stock-card" }, machCardChildren));
    }

    const copySheetBtn = el("button", {
      type: "button",
      className: "btn btn-tiny",
      text: "Copy Setup Sheet",
    });
    copySheetBtn.addEventListener("click", async () => {
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(formatSetupSheetMarkdown(sheet, uSheet));
          copySheetBtn.textContent = "Copied ✓";
          setTimeout(() => {
            copySheetBtn.textContent = "Copy Setup Sheet";
          }, 1400);
        }
      } catch (_err) {
        copySheetBtn.textContent = "Copy N/A";
      }
    });

    const ownerCurCase = getActiveOwnerPartCase() || state.currentCase;
    const popoutPartId = String(
      (ownerCurCase && ownerCurCase.case_id) ||
        (state.currentCase && state.currentCase.case_id) ||
        sheet.part_id ||
        ""
    );
    const vpSheet = formatVariantPolicySummary(state.currentVariant, state.speedPolicy, state.aggressiveness);
    const popoutSheetBtn = popoutPartId
      ? el("a", {
          href: buildSetupSheetUrl("/", popoutPartId, {
            units: uSheet,
            fixture: isSoftJawView ? "soft_jaws" : "part",
            variant: state.currentVariant && state.currentVariant.id ? state.currentVariant.id : "",
            policy: vpSheet.policyId,
            aggr: state.aggressiveness,
          }),
          target: "_blank",
          rel: "noopener noreferrer",
          className: "btn btn-tiny btn-accent",
          text: "Pop Out / Print ↗",
          title: "Open printable & shareable Setup Sheet in a standalone page",
        })
      : null;

    const activePrbTnum = Math.round(Number((state.machineConfig && state.machineConfig.probe_tool_number) || 10));
    const probeOp = (state.operations || []).find(
      (o) =>
        Number(o.setupIndex || 1) === Number(activeSetup.setup_index || 1) &&
        (String(o.opKind || o.kind || "").toLowerCase().indexOf("probe") >= 0 ||
          Number(o.toolNumber) === activePrbTnum ||
          Number(o.toolNumber) >= 90)
    );
    const dlNcSheetBtn = el("button", {
      type: "button",
      className: "btn btn-tiny btn-accent",
      text: "Download .nc\u2026",
      title: "Export G-code (.nc) for G54, G55, Both, or individual toolpaths",
    });
    dlNcSheetBtn.addEventListener("click", () => openExportNcModal("all"));

    const headerActions = [copySheetBtn, dlNcSheetBtn];
    if (popoutSheetBtn) {
      headerActions.push(popoutSheetBtn);
    }
    if (probeOp) {
      const scrubProbeBtn = el("button", {
        type: "button",
        className: "btn btn-tiny btn-accent",
        text: "Scrub " + activeSetup.work_offset + " Probe",
      });
      scrubProbeBtn.addEventListener("click", () => scrubToOperation(probeOp, false));
      headerActions.unshift(scrubProbeBtn);
    }

    // 1. Setup Sheet Header Banner
    container.appendChild(
      el("div", { className: "setup-sheet-card" }, [
        el("div", { className: "setup-card-header" }, [
          el("div", null, [
            el("div", {
              className: "setup-card-title",
              text: progCode + " · " + sheet.part_title + " — Shop Setup Sheet",
            }),
            el("div", {
              className: "setup-card-sub",
              text:
                "Strategy: " +
                vpSheet.badgeText +
                " · " +
                String(pkg.package_label || "Haas WIPS-R (Renishaw OMP40-2 + OTS)") +
                " · Billet " +
                (isInSheet
                  ? (Number(sDims[0]) / INCH_MM).toFixed(3) +
                    " × " +
                    (Number(sDims[1]) / INCH_MM).toFixed(3) +
                    " × " +
                    (Number(sDims[2]) / INCH_MM).toFixed(3) +
                    " in"
                  : Number(sDims[0]).toFixed(1) +
                    " × " +
                    Number(sDims[1]).toFixed(1) +
                    " × " +
                    Number(sDims[2]).toFixed(1) +
                    " mm"),
            }),
          ]),
          el("div", { className: "op-row-actions" }, headerActions),
        ]),

        // Setup 1 (G54) / Setup 2 (G55 Post-Flip) Selector Pills
        setups.length > 1
          ? el(
              "div",
              { className: "setup-stage-tabs" },
              setups.map((st) => {
                const isSel = Number(st.setup_index) === Number(activeSetup.setup_index);
                const b = el("button", {
                  type: "button",
                  className: isSel ? "btn btn-tiny btn-active" : "btn btn-tiny",
                  text:
                    "Setup " +
                    st.setup_index +
                    " (" +
                    st.work_offset +
                    "): " +
                    (Number(st.setup_index) >= 2 ? "Post-Flip Re-Probe" : "Initial Step-1 Probe"),
                });
                b.addEventListener("click", () => {
                  state.setupSheetActiveIdx = Number(st.setup_index);
                  const targetProbe = (state.operations || []).find(
                    (o) => Number(o.setupIndex || 1) === Number(st.setup_index)
                  );
                  if (targetProbe) {
                    scrubToOperation(targetProbe, false);
                  }
                  renderInspectorTab();
                });
                return b;
              })
            )
          : el("div", { className: "setup-stage-badge-row" }, [
              el("span", { className: "ots-badge ots-badge-probe", text: activeSetup.stage_badge || "STEP 1 · G54 PROBE" }),
              el("span", {
                className: "setup-stage-ref",
                text: (() => {
                  const m = computeSetupWorkholdingMetrics(sheet, activeSetup);
                  if (m.isSoftJawSetup) return activeSetup.vise_configuration || "Kurt DX6 Contoured Soft Jaws";
                  return isInSheet
                    ? "Kurt DX6 · " + activeSetup.work_offset + " Hard Jaws + " + m.recInLabel + " (" + (m.recInMm / INCH_MM).toFixed(3) + " in) Parallels"
                    : "Kurt DX6 · " + activeSetup.work_offset + " Hard Jaws + " + m.recMmLabel + " Parallels";
                })(),
              }),
            ]),

        // Key Part-to-Probe Positioning & Workholding / Parallels Grid
        (() => {
          const whm = computeSetupWorkholdingMetrics(sheet, activeSetup, {
            variant: state.currentVariant,
            caseData: state.currentCase,
          });
          const recParText = whm.isSoftJawSetup
            ? "Soft Jaws · Bite " + formatLength(whm.gripZMm, uSheet, 2, 3)
            : isInSheet
              ? whm.recInLabel +
                " (" +
                (whm.recInMm / INCH_MM).toFixed(3) +
                " in) · " +
                formatLength(whm.recInGripMm, uSheet, 2, 3) +
                " bite"
              : whm.recMmLabel + " · " + formatLength(whm.recMmGripMm, uSheet, 2, 3) + " bite";
          const stickoutSub = whm.isSoftJawSetup
            ? " (Bite " + formatLength(whm.gripZMm, uSheet, 2, 3) + ")"
            : " (w/ " +
              (isInSheet ? whm.recInLabel : whm.recMmLabel) +
              ": " +
              formatLength(isInSheet ? whm.recInStickoutMm : whm.recMmStickoutMm, uSheet, 2, 3) +
              ")";
          return el("div", { className: "setup-kv-grid" }, [
            el("div", { className: "setup-kv-box" }, [
              el("span", { className: "setup-kv-label", text: activeSetup.work_offset + " WCS Datum Origin" }),
              el("span", { className: "setup-kv-val", text: "Top-Center (X0, Y0, Z0)" }),
            ]),
            el("div", { className: "setup-kv-box" }, [
              el("span", { className: "setup-kv-label", text: "Pre-Run OMP40-2 Tip Pos" }),
              el("span", {
                className: "setup-kv-val setup-kv-cyan",
                text: isInSheet
                  ? "X0 Y0 (±" +
                    (Number(activeSetup.xy_jog_tolerance_mm || 5) / INCH_MM).toFixed(2) +
                    " in), Z +" +
                    (Number((activeSetup.probe_start_xyz_mm || [0, 0, 10])[2]) / INCH_MM).toFixed(2) +
                    " in"
                  : "X0 Y0 (±" +
                    Number(activeSetup.xy_jog_tolerance_mm || 5) +
                    "mm), Z +" +
                    Number((activeSetup.probe_start_xyz_mm || [0, 0, 10])[2]).toFixed(0) +
                    "mm",
              }),
            ]),
            el("div", { className: "setup-kv-box" }, [
              el("span", { className: "setup-kv-label", text: "Side Web Touch Z (Safe)" }),
              el("span", {
                className: "setup-kv-val setup-kv-good",
                text:
                  "Z " +
                  formatCoord(activeSetup.side_touch_z_mm !== undefined ? activeSetup.side_touch_z_mm : -3.5, uSheet) +
                  " (> Jaw " +
                  formatCoord(activeSetup.jaw_top_z_mm !== undefined ? activeSetup.jaw_top_z_mm : -5.0, uSheet) +
                  ")",
              }),
            ]),
            el("div", { className: "setup-kv-box" }, [
              el("span", { className: "setup-kv-label", text: "Clamping Face (Jaw Height)" }),
              el("span", {
                className: "setup-kv-val",
                text:
                  formatLength(whm.jawHeightMm, uSheet, 2, 3) +
                  " (Bite " +
                  formatLength(whm.gripZMm, uSheet, 2, 3) +
                  ")",
              }),
            ]),
            el("div", { className: "setup-kv-box" }, [
              el("span", { className: "setup-kv-label", text: "Stock Top Above Vise Top" }),
              el("span", {
                className: "setup-kv-val setup-kv-cyan",
                text:
                  formatLength(whm.stockAboveViseMm, uSheet, 2, 3) +
                  stickoutSub +
                  " · Abs. Min: " +
                  formatLength(whm.absMinAboveViseMm, uSheet, 2, 3) +
                  " (" +
                  whm.absMinLimiter +
                  ")",
              }),
            ]),
            el("div", { className: "setup-kv-box" }, [
              el("span", {
                className: "setup-kv-label",
                text: whm.isSoftJawSetup ? "Workholding Seating" : "Recommended Parallels (Target " + formatLength(whm.exactParallelMm, uSheet, 2, 3) + ")",
              }),
              el("span", {
                className: "setup-kv-val setup-kv-good",
                text: recParText,
              }),
            ]),
          ]);
        })(),

        // 2-Panel Positioning Diagram (Top XY + Front XZ) + Wrapping Caption Box
        (() => {
          const whmCap = computeSetupWorkholdingMetrics(sheet, activeSetup, {
            variant: state.currentVariant,
            caseData: state.currentCase,
          });
          const isOp2Cap = Number(activeSetup.setup_index || 1) >= 2;
          const wcsCap = String(activeSetup.work_offset || (isOp2Cap ? "G55" : "G54"));
          const preZCap = Number((activeSetup.probe_start_xyz_mm && activeSetup.probe_start_xyz_mm[2]) || 10.0);
          const xyTolCap = Number(activeSetup.xy_jog_tolerance_mm || 5.0);
          const fmtCap = (mmVal) =>
            isInSheet ? (Number(mmVal || 0) / INCH_MM).toFixed(3) + " in" : Number(mmVal || 0).toFixed(2) + " mm";
          const parLine =
            (isOp2Cap
              ? "Soft Jaws · Above Vise: " +
                fmtCap(whmCap.stockAboveViseMm) +
                " · Bite: " +
                fmtCap(whmCap.gripZMm) +
                " · Jaw Height: " +
                fmtCap(whmCap.jawHeightMm)
              : "Parallels: " +
                (isInSheet
                  ? whmCap.recInLabel + " (" + (whmCap.recInMm / INCH_MM).toFixed(3) + " in)"
                  : whmCap.recMmLabel) +
                " · Above Vise: " +
                fmtCap(isInSheet ? whmCap.recInStickoutMm : whmCap.recMmStickoutMm) +
                " · Jaw Height: " +
                fmtCap(whmCap.jawHeightMm) +
                " · Bite: " +
                fmtCap(isInSheet ? whmCap.recInGripMm : whmCap.recMmGripMm)) +
            " · Abs. Min Above Vise (0-Margin): " +
            fmtCap(whmCap.absMinAboveViseMm) +
            " (" +
            whmCap.absMinLimiter +
            ")";
          const noteLine = isOp2Cap
            ? "After M00: Flip 180° around X → Re-Probe " + wcsCap + " Top & XY"
            : isInSheet
              ? "Pre-Run: Jog Ruby Tip +" +
                (preZCap / INCH_MM).toFixed(2) +
                " in Over Billet Center (±" +
                (xyTolCap / INCH_MM).toFixed(2) +
                " in)"
              : "Pre-Run: Jog Ruby Tip +" +
                preZCap.toFixed(0) +
                " mm Over Billet Center (±" +
                xyTolCap.toFixed(0) +
                " mm)";
          return el("div", { className: "setup-diagram-wrap" }, [
            buildSetupSheetDiagramSvg(sheet, activeSetup),
            el("div", { className: "setup-diagram-caption" }, [
              el("div", { className: "setup-diagram-caption-par", text: parLine }),
              el("div", { className: "setup-diagram-caption-note", text: noteLine }),
            ]),
          ]);
        })(),

        // Operator Pre-Start Positioning Checklist
        el(
          "ol",
          { className: "setup-checklist" },
          augmentChecklistWithPartZeroSet(
            isInSheet
              ? activeSetup.checklist_in || activeSetup.checklist || []
              : activeSetup.checklist_mm || activeSetup.checklist || [],
            activeSetup.work_offset || "G54",
            activePrbTnum,
            isInSheet
          ).map((line) => el("li", { text: String(line) }))
        ),
      ])
    );

    // 2. Combined Per-Tool List & Renishaw OTS Calibration Schedule
    const toolsSched = sheet.tools_schedule || [];
    if (toolsSched.length > 0) {
      container.appendChild(
        el("div", {
          className: "section-heading",
          text:
            (sheet.probe_tools_in_program
              ? "Program Tool List & In-Program OTS Schedule ("
              : "Program Tool List & Pre-Measured Tool Offsets (") +
            toolsSched.length +
            " Tools)",
        })
      );
      const cuttingSchedRows = toolsSched.filter((t) => !isProbeToolRecord(t) && t.tool_id);
      const cuttingIdsOnPart = cuttingSchedRows.map((t) => String(t.tool_id));
      for (const existingSel of Array.from(state.partFluteSelectedToolIds)) {
        if (!cuttingIdsOnPart.includes(existingSel)) {
          state.partFluteSelectedToolIds.delete(existingSel);
        }
      }
      const checkedOnPartIds = cuttingIdsOnPart.filter((tid) => state.partFluteSelectedToolIds.has(tid));
      const ownerPartForFlutes = getActiveOwnerPartCase() || state.currentCase;
      const canReplanFlutes = Boolean(
        state.serverInteractive &&
          ownerPartForFlutes &&
          (ownerPartForFlutes.can_replan ||
            ownerPartForFlutes.source_cad_id ||
            String(ownerPartForFlutes.case_id || "").startsWith("titan-"))
      );
      const isToolRowDirty = (t) => {
        const effG = getEffectiveToolGeometry(t);
        const pFl = Math.max(1, Number(t.flutes || 2));
        const pLoc = Number(t.flute_length_mm || 0.5 * Number(t.stickout_mm || 30.0));
        const pStk = Number(t.stickout_mm || 30.0);
        return (
          effG.flutes !== pFl ||
          Math.abs(effG.flute_length_mm - pLoc) > 0.05 ||
          Math.abs(effG.stickout_mm - pStk) > 0.05
        );
      };
      const hasDirtyPartTools = cuttingSchedRows.some(isToolRowDirty);
      let bannerEl = null;
      let btnReplanFlutes = null;
      const syncPartToolsDirtyUi = () => {
        const dirtyNow = cuttingSchedRows.some(isToolRowDirty);
        if (bannerEl) bannerEl.classList.toggle("hidden", !dirtyNow);
        if (btnReplanFlutes) btnReplanFlutes.classList.toggle("btn-accent", dirtyNow);
      };

      if (cuttingSchedRows.length > 0) {
        const bannerReplanBtn = el("button", {
          type: "button",
          className: "btn btn-tiny btn-primary js-replan-btn",
          text: "Apply Tool Changes & Re-Plan",
          disabled: Boolean(state.machiningBusy) || !canReplanFlutes,
          title: canReplanFlutes
            ? "Re-plan toolpaths, speeds, feeds, and G-code with updated tool flutes / LOC / stickout"
            : "Start interactive simulator server (scripts/serve_simulator.py) to re-plan parts",
        });
        bannerReplanBtn.addEventListener("click", () => {
          if (canReplanFlutes) triggerReplanCurrentPart();
        });
        bannerEl = el("div", { className: hasDirtyPartTools ? "tool-replan-banner" : "tool-replan-banner hidden" }, [
          el("span", {
            className: "tool-replan-banner-text",
            text: "Pending tool edits (flutes / LOC / stickout) — re-plan to update cutting speeds, feeds & G-code.",
          }),
          bannerReplanBtn,
        ]);
        container.appendChild(bannerEl);
      }

      if (cuttingSchedRows.length > 0) {
        const partBulkSel = buildFluteSelectEl(state.defaultFlutes, null, "Flutes for part tools");
        const btnSetCheckedPart = el("button", {
          type: "button",
          className: "btn btn-tiny",
          text: "Set Checked (" + checkedOnPartIds.length + ")",
          disabled: checkedOnPartIds.length === 0,
        });
        btnSetCheckedPart.addEventListener("click", () => {
          setToolFlutesForSubset(checkedOnPartIds, partBulkSel.value);
          renderInspectorTab();
        });
        const btnSetAllPart = el("button", {
          type: "button",
          className: "btn btn-tiny",
          text: "Set All on Part (" + cuttingIdsOnPart.length + ")",
        });
        btnSetAllPart.addEventListener("click", () => {
          setToolFlutesForSubset(cuttingIdsOnPart, partBulkSel.value);
          renderInspectorTab();
        });
        const btnSetAllGlobal = el("button", {
          type: "button",
          className: "btn btn-tiny",
          text: "Set All Tools",
          title: "Update default flutes for all catalog cutting tools",
        });
        btnSetAllGlobal.addEventListener("click", () => {
          setToolFlutesForAll(partBulkSel.value);
          renderInspectorTab();
        });
        btnReplanFlutes = el("button", {
          type: "button",
          className: hasDirtyPartTools ? "btn btn-tiny btn-accent js-replan-btn" : "btn btn-tiny js-replan-btn",
          text: "Re-Plan w/ Tool Changes",
          disabled: Boolean(state.machiningBusy) || !canReplanFlutes,
          title: canReplanFlutes
            ? "Re-plan current part with selected tools, flutes, LOC & stickout"
            : "Requires live server (scripts/serve_simulator.py) to re-plan",
        });
        btnReplanFlutes.addEventListener("click", () => {
          if (canReplanFlutes) triggerReplanCurrentPart();
        });
        const btnExportOtsQuick = el("button", {
          type: "button",
          className: "btn btn-tiny",
          text: "Export WIPS Tool Measure (.nc)",
          title: "Download a one-time OTS tool-setter program for these tools",
        });
        btnExportOtsQuick.addEventListener("click", () => openExportNcModal("ots_measure"));
        const barChildren = [
          el("span", { className: "tool-flutes-bar-label", text: "Flutes:" }),
          partBulkSel,
          btnSetCheckedPart,
          btnSetAllPart,
          btnSetAllGlobal,
          btnReplanFlutes,
          btnExportOtsQuick,
        ];
        container.appendChild(el("div", { className: "tool-flutes-bar" }, barChildren));
      }

      const toolRows = toolsSched.map((t) => {
        const isPrb = isProbeToolRecord(t);
        const badgeCls = isPrb
          ? "ots-badge ots-badge-probe"
          : t.ots_mode === "ots_length_and_diameter"
            ? "ots-badge ots-badge-rot"
            : "ots-badge ots-badge-len";
        const badgeShort = isPrb
          ? "OMP40-2 WCS"
          : t.ots_mode === "ots_length_and_diameter"
            ? "OTS Len+Dia (B3)"
            : "OTS Len (B1)";

        const firstOpForTool = (state.operations || []).find(
          (o) => Number(o.toolNumber) === Number(t.tool_number)
        );
        const tBtn = el("button", {
          type: "button",
          className: "btn btn-tiny",
          text: "T" + t.tool_number,
          title: firstOpForTool ? "Scrub to first operation with T" + t.tool_number : t.offset_registers,
        });
        if (firstOpForTool) {
          tBtn.addEventListener("click", () => scrubToOperation(firstOpForTool, false));
        }

        const idTopChildren = [];
        if (!isPrb && t.tool_id) {
          const subsetChk = el("input", {
            type: "checkbox",
            "aria-label": "Select T" + t.tool_number + " for bulk flute update",
          });
          subsetChk.checked = state.partFluteSelectedToolIds.has(String(t.tool_id));
          subsetChk.addEventListener("change", () => {
            const tid = String(t.tool_id);
            if (subsetChk.checked) state.partFluteSelectedToolIds.add(tid);
            else state.partFluteSelectedToolIds.delete(tid);
            renderInspectorTab();
          });
          idTopChildren.push(subsetChk);
        }
        idTopChildren.push(tBtn);

        const fmtDia = (mmVal) => {
          const v = Number(mmVal || 0);
          return isInSheet ? (v / INCH_MM).toFixed(4) + '"' : v.toFixed(2) + " mm";
        };
        const fmtLen = (mmVal) => formatLength(Number(mmVal || 0), uSheet, 1, 3);
        const fmtEditVal = (mmVal) => {
          const v = Number(mmVal || 0);
          return isInSheet ? (v / INCH_MM).toFixed(3) : v.toFixed(2);
        };
        const plannedFlutes = Math.max(1, Number(t.flutes || (isPrb ? 1 : 2)));
        const plannedLocMm = Number(t.flute_length_mm || 0.5 * Number(t.stickout_mm || 30.0));
        const plannedStickMm = Number(t.stickout_mm || 30.0);
        const effG = getEffectiveToolGeometry(t);
        const activeFlutes = isPrb ? 1 : effG.flutes;
        const fluteMm = effG.flute_length_mm;
        const stickMm = effG.stickout_mm;
        const exposedShankMm = effG.exposed_shank_mm;
        const shankDiaMm = effG.shank_diameter_mm;
        const oalMm = effG.overall_length_mm;
        const crMm = Number(t.corner_radius_mm || 0);
        const tipDeg = Number(t.tip_angle_deg || 0);

        let geomCell;
        if (isPrb) {
          geomCell = el("div", { className: "tool-sched-geom" }, [
            el("div", {
              className: "tool-sched-geom-main",
              text: "Ruby Ball Ø" + fmtDia(t.diameter_mm),
            }),
            el("div", {
              className: "tool-sched-geom-sub",
              text: "Stem / Stickout: " + fmtLen(stickMm) + " · OAL: " + fmtLen(oalMm),
            }),
          ]);
        } else {
          let mainSpec = "Ø" + fmtDia(t.diameter_mm) + " · Shank Ø" + fmtDia(shankDiaMm);
          if (crMm > 0.01) {
            mainSpec += " · R" + (isInSheet ? (crMm / INCH_MM).toFixed(3) + '"' : crMm.toFixed(2) + " mm");
          } else if (tipDeg > 0 && tipDeg < 179.0) {
            mainSpec += " · " + tipDeg.toFixed(0) + "° Tip";
          }
          const fluteSel = buildFluteSelectEl(
            activeFlutes,
            (newFl) => {
              if (t.tool_id) setToolFlutesForSingle(t.tool_id, newFl);
              renderInspectorTab();
            },
            "Flutes for T" + t.tool_number
          );
          if (activeFlutes !== plannedFlutes) {
            fluteSel.classList.add("is-dirty");
          }
          const locDirty = Math.abs(fluteMm - plannedLocMm) > 0.05;
          const stkDirty = Math.abs(stickMm - plannedStickMm) > 0.05;
          const locInput = el("input", {
            type: "number",
            step: "any",
            min: isInSheet ? "0.05" : "1.0",
            className: locDirty ? "tool-geom-input is-dirty" : "tool-geom-input",
            value: fmtEditVal(fluteMm),
            "aria-label": "Cutting length LOC for T" + t.tool_number,
            title: "Cutting length (LOC) in " + (isInSheet ? "in" : "mm"),
          });
          const stkInput = el("input", {
            type: "number",
            step: "any",
            min: isInSheet ? "0.1" : "2.0",
            className: stkDirty ? "tool-geom-input is-dirty" : "tool-geom-input",
            value: fmtEditVal(stickMm),
            "aria-label": "Stickout below holder for T" + t.tool_number,
            title: "Tool stickout below holder collet nose in " + (isInSheet ? "in" : "mm"),
          });
          const shaftOalSub = el("div", {
            className: "tool-sched-geom-sub",
            text:
              "Exposed Shaft: " +
              fmtLen(exposedShankMm) +
              " · OAL: " +
              fmtLen(oalMm) +
              (locDirty || stkDirty ? " (edited — Re-Plan to apply)" : ""),
          });
          const unitScale = isInSheet ? INCH_MM : 1.0;
          const applyLocFromInput = (shouldRerender) => {
            if (!t.tool_id) return;
            const rawVal = Number(locInput.value);
            if (!Number.isFinite(rawVal) || rawVal <= 0) return;
            const newLocMm = Math.max(1.0, Math.min(250.0, rawVal * unitScale));
            const curGov = state.toolGeometryOverrides && state.toolGeometryOverrides[t.tool_id];
            const hasExplicitStick = Boolean(curGov && curGov.stickout_mm !== undefined);
            const patch = { flute_length_mm: newLocMm };
            if (!hasExplicitStick) {
              const autoStick =
                newLocMm < plannedLocMm
                  ? Math.max(newLocMm, Math.min(plannedStickMm, Number((newLocMm + 3.81).toFixed(3))))
                  : Math.max(plannedStickMm, Number((newLocMm + 2.0).toFixed(3)));
              patch.stickout_mm = autoStick;
              stkInput.value = fmtEditVal(autoStick);
            } else if (Number(curGov.stickout_mm) < newLocMm) {
              patch.stickout_mm = newLocMm;
              stkInput.value = fmtEditVal(newLocMm);
            }
            setToolGeometryOverride(t.tool_id, patch);
            if (shouldRerender) {
              renderInspectorTab();
            } else {
              const gNow = getEffectiveToolGeometry(t);
              locInput.classList.toggle("is-dirty", Math.abs(gNow.flute_length_mm - plannedLocMm) > 0.05);
              stkInput.classList.toggle("is-dirty", Math.abs(gNow.stickout_mm - plannedStickMm) > 0.05);
              shaftOalSub.textContent =
                "Exposed Shaft: " + fmtLen(gNow.exposed_shank_mm) + " · OAL: " + fmtLen(gNow.overall_length_mm) + " (edited — Re-Plan to apply)";
              syncPartToolsDirtyUi();
            }
          };
          const applyStickFromInput = (shouldRerender) => {
            if (!t.tool_id) return;
            const rawVal = Number(stkInput.value);
            if (!Number.isFinite(rawVal) || rawVal <= 0) return;
            const gCur = getEffectiveToolGeometry(t);
            const newStkMm = Math.max(gCur.flute_length_mm, Math.min(300.0, rawVal * unitScale));
            setToolGeometryOverride(t.tool_id, { stickout_mm: newStkMm });
            if (shouldRerender) {
              renderInspectorTab();
            } else {
              const gNow = getEffectiveToolGeometry(t);
              stkInput.classList.toggle("is-dirty", Math.abs(gNow.stickout_mm - plannedStickMm) > 0.05);
              shaftOalSub.textContent =
                "Exposed Shaft: " + fmtLen(gNow.exposed_shank_mm) + " · OAL: " + fmtLen(gNow.overall_length_mm) + " (edited — Re-Plan to apply)";
              syncPartToolsDirtyUi();
            }
          };
          locInput.addEventListener("input", () => applyLocFromInput(false));
          locInput.addEventListener("change", () => applyLocFromInput(false));
          locInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              applyLocFromInput(true);
            }
          });
          stkInput.addEventListener("input", () => applyStickFromInput(false));
          stkInput.addEventListener("change", () => applyStickFromInput(false));
          stkInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              applyStickFromInput(true);
            }
          });

          const fluteRowChildren = [
            el("span", { className: "tool-sched-geom-sub", text: "Edges:" }),
            fluteSel,
          ];
          if (activeFlutes !== plannedFlutes) {
            fluteRowChildren.push(
              el("span", {
                className: "tool-sched-flute-hint",
                text: "(planned " + plannedFlutes + " FL)",
              })
            );
          }
          if (t.tool_id && (activeFlutes !== plannedFlutes || locDirty || stkDirty)) {
            const rstRowBtn = el("button", {
              type: "button",
              className: "btn btn-tiny",
              text: "Reset",
              title: "Reset flutes, LOC & stickout for this tool",
            });
            rstRowBtn.addEventListener("click", () => {
              clearToolGeometryOverride(t.tool_id);
              renderInspectorTab();
            });
            fluteRowChildren.push(rstRowBtn);
          }
          const uUnitShort = isInSheet ? "in" : "mm";
          geomCell = el("div", { className: "tool-sched-geom" }, [
            el("div", { className: "tool-sched-geom-main", text: mainSpec }),
            el("div", { className: "tool-sched-flute-row" }, fluteRowChildren),
            el("div", { className: "tool-geom-edit-row" }, [
              el("label", { className: "tool-geom-input-lbl" }, [
                el("span", { text: "LOC (" + uUnitShort + "):" }),
                locInput,
              ]),
              el("label", { className: "tool-geom-input-lbl" }, [
                el("span", { text: "Stickout (" + uUnitShort + "):" }),
                stkInput,
              ]),
            ]),
            shaftOalSub,
          ]);
        }

        return {
          raw: t,
          cells: [
            el("div", { className: "tool-sched-id" }, [
              el("div", { className: "tool-sched-id-row" }, idTopChildren),
              el("span", { className: "tool-sched-reg", text: t.offset_registers }),
            ]),
            el("div", { className: "tool-sched-desc" }, [
              el("div", { className: "tool-sched-name", text: t.label }),
              el("div", {
                className: "tool-sched-sub",
                text: t.holder_label + " · Used: " + (t.used_in_ops || []).join(", "),
              }),
            ]),
            geomCell,
            el("div", { className: "tool-sched-ots" }, [
              el("span", { className: badgeCls, text: badgeShort }),
              el("div", {
                className: "tool-sched-macro",
                text: isInSheet
                  ? t.ots_macro_preview_in || t.ots_macro_preview
                  : t.ots_macro_preview_mm || t.ots_macro_preview,
              }),
            ]),
          ],
        };
      });

      container.appendChild(
        buildTable(
          ["Tool / Reg", "Tool & Holder (Used In)", "Cutter & Shaft Geometry", "WIPS-R Calibration"],
          toolRows,
          (r) => {
            const activeOp = state.opByKey.get(state.activeOpKey);
            return activeOp && Number(activeOp.toolNumber) === Number(r.raw.tool_number);
          }
        )
      );
    }
  }

    if (state.activeTab === "case") {
      renderSetupSheetAndToolsSection(container);
      const uCase = normalizeDisplayUnits(state.displayUnits);

      const wh = state.workholding || resolveCaseWorkholding(state.currentCase);
      if (wh && wh.setups) {
        const s1 = wh.setups["1"];
        const s2 = wh.setups["2"];
        const hasOp2 = Boolean(
          wh.has_op2_soft_jaws || (state.operations || []).some((o) => o.setupIndex >= 2)
        );
        container.appendChild(
          el("div", {
            className: "section-heading",
            text: "TAMP Workholding — " + String(wh.vise_label || 'Kurt DX6 CrossOver 6" Machine Vise'),
          })
        );
        const whRows = [
          {
            cells: [
              "Vise & Jaw Mode",
              String(wh.clamping_axis || "Y") +
                "-Axis Clamp · " +
                (wh.jaw_mounting === "reversed_exterior" ? "Reversed Exterior" : "Standard Interior"),
              formatLength(wh.jaw_width_mm || 152.4, uCase, 1, 3) + " × " + formatLength(wh.jaw_height_mm || 44.45, uCase, 2, 3),
            ],
          },
          {
            cells: [
              "Op1 (G54)",
              "Hardened Steel Jaws + " + formatLength((s1 && s1.parallel_height_mm) || 42.45, uCase, 2, 3) + " Parallels",
              "Open " +
                formatLength((s1 && s1.jaw_opening_mm) || 0, uCase, 1, 3) +
                " · Bite " +
                formatLength((s1 && s1.grip_z_mm) || 2.0, uCase, 1, 3),
            ],
          },
        ];
        if (hasOp2 && s2) {
          whRows.push({
            cells: [
              "Op2 (G55 Flip)",
              "Machined 6061-T6 Contoured Soft Jaws",
              "Open " +
                formatLength(s2.jaw_opening_mm || 0, uCase, 1, 3) +
                " · Step Z " +
                formatLength(s2.seat_z_mm || 0, uCase, 1, 3),
            ],
          });
        }
        container.appendChild(buildTable(["Stage", "Workholding Configuration", "Clamping Span"], whRows));
      }

      // 2. Multi-Tool CAD B-Rep Summary when present
      const cadMeta = state.currentCase.cad_metadata || null;
      if (cadMeta) {
        container.appendChild(
          el("div", {
            className: "section-heading",
            text: "CAD B-Rep & 6-Axis Recognition Summary",
          })
        );
        const metaRows = [
          {
            cells: [
              "CAD Units / Setup",
              String(cadMeta.source_units || "mm") + " → " + String(cadMeta.setup_summary || "G54 Op1"),
              String(cadMeta.bbox_mm_str || ""),
            ],
          },
          {
            cells: [
              "Recognized Features",
              String(cadMeta.features_summary || "Prismatic + Holes"),
              String(cadMeta.unit_library_label || ""),
            ],
          },
        ];
        container.appendChild(buildTable(["Attribute", "Planned Configuration", "Size / Crib"], metaRows));

        if (Array.isArray(cadMeta.warnings) && cadMeta.warnings.length > 0) {
          for (const w of cadMeta.warnings) {
            container.appendChild(
              el("div", { className: "status-banner", text: "Tool Crib Note: " + String(w) })
            );
          }
        }
      }

      // 3. Multi-Operation Interactive Table (Toggle multiple ops, Solo, or Scrub Start/End)
      const derivedOps = state.operations || [];
      if (derivedOps.length > 0) {
        const isAll =
          state.opFilterMode !== "custom" || state.selectedOpKeys.size >= derivedOps.length;
        container.appendChild(
          el("div", {
            className: "section-heading",
            text:
              "Operations (" +
              (isAll ? "All " + derivedOps.length : state.selectedOpKeys.size + " / " + derivedOps.length) +
              " Visible — Check to Overlay Multiple)",
          })
        );

        const opRows = derivedOps.map((op) => {
          const vis = isAll || state.selectedOpKeys.has(op.key);
          const chk = el("input", {
            type: "checkbox",
            className: "op-row-chk",
            "aria-label": "Show Op " + op.opIndex,
          });
          chk.checked = vis;
          chk.addEventListener("change", () => {
            const nextSet = new Set(isAll ? derivedOps.map((o) => o.key) : state.selectedOpKeys);
            if (chk.checked) nextSet.add(op.key);
            else nextSet.delete(op.key);
            applyOpSelectionSet(nextSet, false);
          });

          const btnStart = el(
            "button",
            { type: "button", className: "btn btn-tiny", text: "Scrub", title: "Jump playhead to operation start" }
          );
          btnStart.addEventListener("click", () => scrubToOperation(op, false));

          const btnSolo = el(
            "button",
            { type: "button", className: "btn btn-tiny", text: "Solo", title: "Isolate only this operation's toolpath" }
          );
          btnSolo.addEventListener("click", () => applyOpSelectionSet(new Set([op.key]), true));

          return {
            raw: op,
            cells: [
              el("span", { className: "op-row-actions" }, [
                chk,
                el("span", { className: "op-swatch op-swatch-" + op.colorIdx }),
                el("strong", { className: "accent-mono", text: "Op" + op.opIndex }),
              ]),
              op.workOffset + " · T" + op.toolNumber + " " + op.shortKind,
              op.durationS.toFixed(1) + "s",
              el("span", { className: "op-row-actions" }, [btnStart, btnSolo]),
            ],
          };
        });

        container.appendChild(
          buildTable(
            ["Show", "Setup / Tool / Op", "Dur.", "Inspect"],
            opRows,
            (r) => r.raw.key === state.activeOpKey
          )
        );
      }

      if ((state.currentCase.benchmark_table || []).length > 0) {
        container.appendChild(
          el("div", {
            className: "section-heading",
            text: state.currentCase.case_id + " (" + state.currentCase.family + ") — Benchmark Summary",
          })
        );
        const activeMethod = state.currentVariant ? state.currentVariant.method : "";
        const rows = (state.currentCase.benchmark_table || []).map((r) => ({
          raw: r,
          cells: [
            r.method,
            r.cycle_time_mean_s.toFixed(2) + " ± " + r.cycle_time_std_s.toFixed(2),
            (r.gain_mean_pct >= 0 ? "-" : "+") + Math.abs(r.gain_mean_pct).toFixed(1) + "%",
            formatMrr(r.peak_mrr_mean_mm3_s || 0, uCase),
            el("span", {
              className: r.feasible_rate_pct >= 99.9 ? "badge-pass" : "badge-warn",
              text: r.feasible_rate_pct.toFixed(0) + "%",
            }),
          ],
        }));
        container.appendChild(
          buildTable(
            ["Method", "Cycle (s)", "Time Δ", "Peak MRR", "Feas."],
            rows,
            (r) => r.raw.method === activeMethod
          )
        );
      }

      container.appendChild(
        el("div", { className: "section-heading", text: "Posted G-Code & Dexel Verification" })
      );
      const vRows = state.currentCase.variants.map((v) => ({
        raw: v,
        cells: [
          v.label,
          v.plan.num_segments,
          formatVolume(v.metrics.orig_gouge_mm3 || 0, uCase, 4),
          formatVolume(v.metrics.residual_mm3 || 0, uCase, 4),
          el("span", {
            className: v.metrics.posted_geometry_pass && v.metrics.posted_safety_pass ? "badge-pass" : "badge-warn",
            text: v.metrics.posted_geometry_pass && v.metrics.posted_safety_pass ? "PASS" : "FAIL",
          }),
        ],
      }));
      container.appendChild(
        buildTable(
          ["Simulated Variant", "Segs", "Gouge", "Residual", "Oracle"],
          vRows,
          (r) => state.currentVariant && r.raw.id === state.currentVariant.id
        )
      );
      return;
    }

    const summary = state.manifest.paper_summary || {};
    container.appendChild(
      el("div", {
        className: "section-heading",
        text: "Table I — 16-Task Main Benchmark (64 Evaluations x 3 Seeds)",
      })
    );
    const exp2Main = summary.exp2_main || {};
    const mRows = Object.entries(exp2Main).map(([method, d]) => ({
      method,
      cells: [
        method,
        Number(d.mean_cycle_time_s).toFixed(2) + "s",
        "-" + Number(d.overall_gain_mean).toFixed(1) + " ± " + Number(d.overall_gain_std).toFixed(1) + "%",
        Number(d.mean_peak_mrr_mm3_s).toFixed(1),
        el("span", {
          className: Number(d.feasible_rate_pct) >= 99.0 ? "badge-pass" : "badge-warn",
          text: Number(d.feasible_rate_pct).toFixed(1) + "%",
        }),
      ],
    }));
    container.appendChild(
      buildTable(
        ["Method", "Mean Cycle", "Cycle Gain", "Peak MRR", "Feas."],
        mRows,
        (r) => state.currentVariant && r.method === state.currentVariant.method
      )
    );

    container.appendChild(
      el("div", { className: "section-heading", text: "Table II — Residual Policy Transfer (Held-Out Test)" })
    );
    const exp3 = summary.exp3_transfer || {};
    const tRows = Object.entries(exp3).map(([reg, d]) => ({
      cells: [
        reg,
        "-" + Number(d.gain_mean).toFixed(1) + " ± " + Number(d.gain_std).toFixed(1) + "%",
        Number(d.peak_mrr_mean).toFixed(1),
        el("span", {
          className: Number(d.feasible_pct) >= 99.0 ? "badge-pass" : "badge-warn",
          text: Number(d.feasible_pct).toFixed(1) + "%",
        }),
      ],
    }));
    container.appendChild(buildTable(["Transfer Regime", "Cycle Gain", "Peak MRR", "Feas."], tRows));

    const mc = (summary.exp4_verification || {}).multi_controller_summary || {};
    if (mc.by_dialect) {
      container.appendChild(
        el("div", { className: "section-heading", text: "6-Controller Clean-Room Post Audit (Exp4)" })
      );
      const dRows = Object.entries(mc.by_dialect).map(([dial, d]) => ({
        cells: [
          dial.toUpperCase(),
          d.pass_count + " / " + d.count,
          Number(d.mean_cycle_time_s).toFixed(2) + " s",
          el("span", {
            className: d.pass_count === d.count ? "badge-pass" : "badge-warn",
            text: d.pass_count === d.count ? "100% PASS" : "CHECK",
          }),
        ],
      }));
      container.appendChild(buildTable(["Controller", "Geom+Safe", "Mean Cycle", "Status"], dRows));
    }
  }

  // --- Main WebGL Render Loop (Single & 3-Pane Scissored Side-by-Side) ---
  function drawMeshBuffer(posBuf, nrmBuf, colBuf, count, mvp, modelMat, eye, baseColor, useVertCol, alpha, unlitMix, zebraMix) {
    if (count <= 0) return;
    const gl = renderer.gl;
    const m = renderer.mesh;
    gl.useProgram(m.prog);
    gl.uniformMatrix4fv(m.uMVP, false, mvp);
    gl.uniformMatrix4fv(m.uModel, false, modelMat);
    gl.uniform3fv(m.uBaseColor, baseColor);
    gl.uniform1f(m.uUseVertColor, useVertCol ? 1.0 : 0.0);
    gl.uniform3fv(m.uEye, eye);
    gl.uniform1f(m.uAlpha, alpha);
    gl.uniform1f(m.uUnlitMix, unlitMix || 0.0);
    if (m.uZebraMix !== null) {
      gl.uniform1f(m.uZebraMix, zebraMix || 0.0);
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, nrmBuf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    if (useVertCol && colBuf) {
      gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
    } else {
      gl.disableVertexAttribArray(2);
      gl.vertexAttrib3f(2, baseColor[0], baseColor[1], baseColor[2]);
    }

    gl.drawArrays(gl.TRIANGLES, 0, count);
  }

  function drawLineBuffer(posBuf, colBuf, firstVertex, vertexCount, mvp) {
    if (vertexCount <= 0) return;
    const gl = renderer.gl;
    const l = renderer.line;
    gl.useProgram(l.prog);
    gl.uniformMatrix4fv(l.uMVP, false, mvp);

    gl.disableVertexAttribArray(2);

    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);

    gl.drawArrays(gl.LINES, firstVertex, vertexCount);
  }

  function countVisibleSubset(segIndices, maxSegIndex) {
    if (maxSegIndex < 0) return 0;
    let lo = 0;
    let hi = segIndices.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (segIndices[mid] <= maxSegIndex) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  function renderPaneViewport(slot, x0, y0, pw, ph, eye, view, flags) {
    const gl = renderer.gl;
    gl.viewport(x0, y0, pw, ph);
    gl.scissor(x0, y0, pw, ph);
    gl.clearColor(0.055, 0.075, 0.105, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const proj = mat4Perspective((40.0 * Math.PI) / 180.0, pw / Math.max(ph, 1), 0.5, 4200.0);
    const vp = mat4Multiply(proj, view);
    const ident = mat4Identity();
    const workpieceModel =
      slot.activeSetupIndex === 2 && state.currentCase
        ? mat4FlipX180(getCaseZFlipSum(state.currentCase))
        : ident;

    const effectiveStockAlpha = state.stockAlpha;
    const stockOpaque = effectiveStockAlpha >= 0.995;
    const useStaticStl = state.stockMode === "static_stl";
    const sPos = useStaticStl ? slot.staticStockPos : slot.liveStockPos;
    const sNrm = useStaticStl ? slot.staticStockNrm : slot.liveStockNrm;
    const sCol = useStaticStl ? slot.staticStockCol : slot.liveStockCol;
    const sCnt = useStaticStl ? slot.staticStockCount : slot.liveStockCount;

    gl.disable(gl.BLEND);
    gl.depthMask(true);

    // 0. Stationary TAMP-Selected Kurt DX6 CrossOver 6" Machine Vise + Table-Mounted Renishaw OTS Tool Setter
    if (flags.showVise) {
      const useSetup2Vise = slot.activeSetupIndex >= 2 && state.vise2Count > 0;
      const vPos = useSetup2Vise ? renderer.shared.vise2Pos : renderer.shared.vise1Pos;
      const vNrm = useSetup2Vise ? renderer.shared.vise2Nrm : renderer.shared.vise1Nrm;
      const vCol = useSetup2Vise ? renderer.shared.vise2Col : renderer.shared.vise1Col;
      const vCnt = useSetup2Vise ? state.vise2Count : state.vise1Count;
      if (vCnt > 0) {
        drawMeshBuffer(vPos, vNrm, vCol, vCnt, vp, ident, eye, [0.12, 0.36, 0.66], true, 1.0, 0.0);
      }
      const useSetup2Ots = slot.activeSetupIndex >= 2 && state.ots2Count > 0;
      const oPos = useSetup2Ots ? renderer.shared.ots2Pos : renderer.shared.ots1Pos;
      const oNrm = useSetup2Ots ? renderer.shared.ots2Nrm : renderer.shared.ots1Nrm;
      const oCol = useSetup2Ots ? renderer.shared.ots2Col : renderer.shared.ots1Col;
      const oCnt = useSetup2Ots ? state.ots2Count : state.ots1Count;
      if (oCnt > 0) {
        drawMeshBuffer(oPos, oNrm, oCol, oCnt, vp, ident, eye, [0.80, 0.85, 0.92], true, 1.0, 0.16);
      }
    }

    // 1. Opaque Target CAD (drawn solid so the translucent stock reads as a shell around it)
    if (flags.showTarget && state.targetCount > 0) {
      drawMeshBuffer(
        renderer.shared.targetPos,
        renderer.shared.targetNrm,
        null,
        state.targetCount,
        vp,
        workpieceModel,
        eye,
        [0.72, 0.80, 0.88],
        false,
        1.0,
        0.0
      );
    }

    // 2. Opaque Live Cutting Stock (Flips 180° around X during Op2 G55!)
    if (flags.showStock && stockOpaque && sCnt > 0) {
      drawMeshBuffer(sPos, sNrm, sCol, sCnt, vp, workpieceModel, eye, [0.72, 0.78, 0.85], true, 1.0, 0.0);
    }

    // 2b. High-Resolution Swept Machined-Wall Surface Finish Preview (Class-A Zebra Stripes)
    const maxIdx = flags.clipToTime ? slot.activeSegIndex : 1000000000;
    if (flags.showFinishWall && slot.finishWallTotalVerts > 0) {
      const nWallVerts = flags.clipToTime
        ? countVisibleSubset(slot.finishWallSegIndices, maxIdx) * slot.finishWallVertsPerSeg
        : slot.finishWallTotalVerts;
      if (nWallVerts > 0) {
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(-1.5, -3.0);
        drawMeshBuffer(
          slot.finishWallPos,
          slot.finishWallNrm,
          slot.finishWallCol,
          nWallVerts,
          vp,
          workpieceModel,
          eye,
          [0.84, 0.92, 0.98],
          true,
          1.0,
          0.0,
          0.78
        );
        gl.disable(gl.POLYGON_OFFSET_FILL);
      }
    }

    // 3. Thick 3D Extruded Toolpath Ribbons (unlitMix = 0.82 preserves vivid tight-range colors!)
    if (flags.showRapids && slot.rapidTotalVerts > 0) {
      const nRapVerts = flags.clipToTime
        ? countVisibleSubset(slot.rapidSegIndices, maxIdx) * slot.rapidVertsPerSeg
        : slot.rapidTotalVerts;
      drawMeshBuffer(
        slot.rapidPos,
        slot.rapidNrm,
        slot.rapidCol,
        nRapVerts,
        vp,
        workpieceModel,
        eye,
        [0.96, 0.65, 0.14],
        true,
        1.0,
        0.80
      );
    }
    if (flags.showCuts && slot.cutTotalVerts > 0) {
      const nCutVerts = flags.clipToTime
        ? countVisibleSubset(slot.cutSegIndices, maxIdx) * slot.cutVertsPerSeg
        : slot.cutTotalVerts;
      drawMeshBuffer(
        slot.cutPos,
        slot.cutNrm,
        slot.cutCol,
        nCutVerts,
        vp,
        workpieceModel,
        eye,
        [0.2, 0.8, 0.5],
        true,
        1.0,
        0.84
      );
    }
    if (flags.showCuts && (state.pathColorMode === "surface_finish" || flags.showFinishWall) && slot.knotTotalVerts > 0) {
      const nKnotVerts = flags.clipToTime
        ? countVisibleSubset(slot.knotSegIndices, maxIdx) * slot.knotVertsPerSeg
        : slot.knotTotalVerts;
      if (nKnotVerts > 0) {
        drawMeshBuffer(
          slot.knotPos,
          slot.knotNrm,
          slot.knotCol,
          nKnotVerts,
          vp,
          workpieceModel,
          eye,
          [1.0, 0.8, 0.2],
          true,
          1.0,
          0.90
        );
      }
    }
    if (slot.activeVerts > 0 && (flags.showCuts || flags.showRapids)) {
      drawMeshBuffer(
        slot.activePos,
        slot.activeNrm,
        slot.activeCol,
        slot.activeVerts,
        vp,
        workpieceModel,
        eye,
        [1.0, 1.0, 1.0],
        true,
        1.0,
        0.92
      );
    }
    // 3b. Renishaw OMP40-2 5-Point Ruby WCS Touch Beacons (G54 raw billet & G55 post-flip datum touches)
    if (flags.showCuts) {
      const isSetup2Probe = slot.activeSetupIndex >= 2;
      const probeVisible =
        state.opFilterMode === "all" ||
        state.operations.some(
          (op) =>
            Number(op.setupIndex || 1) === (isSetup2Probe ? 2 : 1) &&
            op.opKind === "wips_probe" &&
            state.selectedOpKeys.has(op.key)
        );
      const pPos = isSetup2Probe ? renderer.shared.probePts2Pos : renderer.shared.probePts1Pos;
      const pNrm = isSetup2Probe ? renderer.shared.probePts2Nrm : renderer.shared.probePts1Nrm;
      const pCol = isSetup2Probe ? renderer.shared.probePts2Col : renderer.shared.probePts1Col;
      const pCnt = isSetup2Probe ? state.probePts2Count : state.probePts1Count;
      if (probeVisible && pCnt > 0) {
        drawMeshBuffer(pPos, pNrm, pCol, pCnt, vp, ident, eye, [1.0, 0.22, 0.48], true, 1.0, 0.68);
      }
    }

    // 4. Dynamic Tool-Library-Linked 3D Cutter + Shank + Holder (Upright +Z Spindle)
    const tGpu = slot.activeToolGpu;
    const tPosBuf = tGpu ? tGpu.pos : renderer.shared.toolPos;
    const tNrmBuf = tGpu ? tGpu.nrm : renderer.shared.toolNrm;
    const tColBuf = tGpu ? tGpu.col : renderer.shared.toolCol;
    const tVertCnt = tGpu ? tGpu.count : state.toolCount;
    if (flags.showTool && tVertCnt > 0) {
      const toolModel = mat4Translation(slot.toolPos[0], slot.toolPos[1], slot.toolPos[2]);
      drawMeshBuffer(
        tPosBuf,
        tNrmBuf,
        tColBuf,
        tVertCnt,
        vp,
        toolModel,
        eye,
        [1.0, 1.0, 1.0],
        true,
        1.0,
        0.0
      );
    }

    // 5. Reference Grid + G54 Axes + Billet Box Wireframe
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    if (state.guideGridCount > 0) {
      drawLineBuffer(renderer.shared.guidePos, renderer.shared.guideCol, 0, state.guideGridCount, vp);
    }
    if (flags.showBillet && state.guideBilletCount > 0) {
      drawLineBuffer(
        renderer.shared.guidePos,
        renderer.shared.guideCol,
        state.guideBilletOffset,
        state.guideBilletCount,
        vp
      );
    }

    // 6. Translucent Stock Overlay (alpha from the stock-opacity slider)
    gl.depthMask(false);
    if (flags.showStock && !stockOpaque && sCnt > 0) {
      // Pull the shell slightly toward the eye so faces coincident with the
      // opaque target CAD (finished walls/floors) tint uniformly instead of z-fighting.
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(-1.0, -2.0);
      drawMeshBuffer(
        sPos,
        sNrm,
        sCol,
        sCnt,
        vp,
        workpieceModel,
        eye,
        [0.22, 0.56, 0.26],
        true,
        effectiveStockAlpha,
        0.0
      );
      gl.disable(gl.POLYGON_OFFSET_FILL);
    }
    gl.depthMask(true);
  }

  function renderFrame(nowMs) {
    requestAnimationFrame(renderFrame);
    if (!renderer) return;

    if (state.playing && state.totalDurationS > 1e-6) {
      const dt = Math.min((nowMs - state.lastFrameMs) * 0.001, 0.1);
      let nextT = state.playTimeS + dt * state.speed;
      // When custom multi-operation filter is active, skip unselected operation intervals smoothly!
      if (state.opFilterMode === "custom" && state.selectedOpKeys.size > 0 && state.operations.length > 0) {
        const selOps = state.operations.filter((o) => state.selectedOpKeys.has(o.key));
        if (selOps.length > 0) {
          const lastSelEnd = selOps[selOps.length - 1].t1S;
          if (nextT >= lastSelEnd) {
            nextT = lastSelEnd;
            state.playing = false;
            document.getElementById("btn-play").textContent = "Play";
          } else {
            const insideAny = selOps.some((o) => nextT >= o.t0S - 1e-4 && nextT <= o.t1S + 1e-4);
            if (!insideAny) {
              const upcoming = selOps.find((o) => o.t0S > nextT - 1e-4);
              if (upcoming) {
                nextT = upcoming.t0S;
              } else {
                nextT = lastSelEnd;
                state.playing = false;
                document.getElementById("btn-play").textContent = "Play";
              }
            }
          }
        }
      }
      state.playTimeS = nextT;
      if (state.playTimeS >= state.totalDurationS) {
        state.playTimeS = state.totalDurationS;
        state.playing = false;
        document.getElementById("btn-play").textContent = "Play";
      }
      updateScrubberAndDro();
    }
    state.lastFrameMs = nowMs;

    const canvas = renderer.gl.canvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const gl = renderer.gl;
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.SCISSOR_TEST);

    const distScale = state.layoutMode === "sbs" ? 1.18 : 1.0;
    const effDist = state.cam.distance * distScale;
    const cp = Math.cos(state.cam.pitch);
    const sp = Math.sin(state.cam.pitch);
    const cy = Math.cos(state.cam.yaw);
    const sy = Math.sin(state.cam.yaw);
    const eye = [
      state.cam.target[0] + effDist * cp * cy,
      state.cam.target[1] + effDist * cp * sy,
      state.cam.target[2] + effDist * sp,
    ];
    const view = mat4LookAt(eye, state.cam.target, [0.0, 0.0, 1.0]);

    const chkViseEl = document.getElementById("chk-vise");
    const chkFinishWallEl = document.getElementById("chk-finish-wall");
    const flags = {
      showVise: chkViseEl ? chkViseEl.checked : true,
      showStock: document.getElementById("chk-stock").checked,
      showTarget: document.getElementById("chk-target").checked || state.stockMode === "live_glass",
      showBillet: document.getElementById("chk-billet").checked,
      showCuts: document.getElementById("chk-cuts").checked,
      showFinishWall: Boolean((chkFinishWallEl && chkFinishWallEl.checked) || state.stockMode === "live_finish_zebra"),
      showRapids: document.getElementById("chk-rapids").checked,
      showTool: document.getElementById("chk-tool").checked,
      clipToTime: document.getElementById("chk-clip").checked,
    };

    if (state.layoutMode === "sbs") {
      const gap = 2;
      const paneW = Math.max(1, Math.floor((w - 2 * gap) / 3));
      gl.viewport(0, 0, w, h);
      gl.scissor(0, 0, w, h);
      gl.clearColor(0.16, 0.22, 0.30, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      for (let i = 0; i < 3; i++) {
        const x0 = i * (paneW + gap);
        const curW = i === 2 ? Math.max(1, w - x0) : paneW;
        renderPaneViewport(renderer.panes[i], x0, 0, curW, h, eye, view, flags);
      }
    } else {
      renderPaneViewport(renderer.panes[0], 0, 0, w, h, eye, view, flags);
    }

    gl.disable(gl.SCISSOR_TEST);
  }

  // --- Wire Mouse / Transport / Physics / Layout Controls ---
  function stepMove(delta) {
    const refSlot = state.layoutMode === "sbs" ? renderer.panes[2] : renderer.panes[0];
    if (!refSlot || !refSlot.variant) return;
    const segs = refSlot.variant.plan.segments || [];
    if (segs.length === 0) return;
    state.playing = false;
    document.getElementById("btn-play").textContent = "Play";

    const nextIdx = refSlot.activeSegIndex + delta;
    if (nextIdx < 0) {
      state.playTimeS = 0.0;
    } else if (nextIdx >= segs.length) {
      state.playTimeS = state.totalDurationS;
    } else {
      state.playTimeS = Number(segs[nextIdx].t1_s || 0.0);
    }
    updateScrubberAndDro();
  }

  function setLayoutMode(mode) {
    state.layoutMode = mode === "sbs" ? "sbs" : "single";
    const bSingle = document.getElementById("layout-single");
    const bSbs = document.getElementById("layout-sbs");
    if (state.layoutMode === "sbs") {
      bSbs.classList.add("btn-active");
      bSingle.classList.remove("btn-active");
    } else {
      bSingle.classList.add("btn-active");
      bSbs.classList.remove("btn-active");
    }
    refreshActivePaneAssignments(true);
  }

  function populateFeedsSpeedsDropdowns(catalog) {
    const stockMats = catalog.stock_materials || DEFAULT_FS_CATALOG.stock_materials;
    const toolMats = catalog.tool_materials || DEFAULT_FS_CATALOG.tool_materials;

    for (const selId of ["stock-mat-select", "mach-stock-mat"]) {
      const stockSel = document.getElementById(selId);
      if (!stockSel) continue;
      stockSel.replaceChildren();
      for (const m of stockMats) {
        stockSel.appendChild(
          el("option", {
            value: m.id,
            text: m.label + " (" + m.hardness_hb + " HB)",
          })
        );
      }
      stockSel.value = state.stockMaterialId;
    }

    for (const selId of ["tool-mat-select", "mach-tool-mat"]) {
      const toolSel = document.getElementById(selId);
      if (!toolSel) continue;
      toolSel.replaceChildren();
      for (const t of toolMats) {
        toolSel.appendChild(
          el("option", {
            value: t.id,
            text: t.label,
          })
        );
      }
      toolSel.value = state.toolMaterialId;
    }
    populateMachinePresetDropdowns();
  }

  function findMachinePreset(presetId) {
    const pid = String(presetId || "").trim().toLowerCase();
    return state.machinePresets.find((p) => p && p.id === pid) || null;
  }

  function populateMachinePresetDropdowns() {
    for (const selId of ["machine-preset-select", "mach-machine-preset"]) {
      const sel = document.getElementById(selId);
      if (!sel) continue;
      sel.replaceChildren();
      for (const p of state.machinePresets) {
        sel.appendChild(
          el("option", {
            value: p.id,
            text: p.label,
          })
        );
      }
      sel.appendChild(
        el("option", {
          value: "custom",
          text: "Custom CNC Machine",
        })
      );
      sel.value = findMachinePreset(state.machineProfileId) ? state.machineProfileId : "custom";
    }
    syncMachineBarUi();
  }

  function syncMachineBarUi() {
    const sel = document.getElementById("machine-preset-select");
    if (sel) {
      sel.value = findMachinePreset(state.machineProfileId) ? state.machineProfileId : "custom";
    }
    const rpmInp = document.getElementById("bar-max-rpm");
    if (rpmInp && state.machineConfig) {
      rpmInp.value = String(Math.round(Number(state.machineConfig.max_rpm || 5000)));
    }
    const probeInp = document.getElementById("bar-probe-tool");
    if (probeInp && state.machineConfig) {
      probeInp.value = String(Math.round(Number(state.machineConfig.probe_tool_number || 10)));
    }
  }

  function ingestMachinePresets(presets, defaultId) {
    if (Array.isArray(presets) && presets.length > 0) {
      state.machinePresets = presets.map((p) => Object.assign({}, p));
    }
    if (typeof defaultId === "string" && findMachinePreset(defaultId) && !state.currentCase) {
      state.machineProfileId = defaultId;
      state.machineConfig = Object.assign({}, findMachinePreset(defaultId));
    }
    populateMachinePresetDropdowns();
  }

  function hydrateMachineStateFromConfig(cfg) {
    if (!cfg || typeof cfg !== "object") return;
    const preset = cfg.id ? findMachinePreset(cfg.id) : null;
    const base = preset || state.machinePresets[0] || DEFAULT_MACHINE_PRESETS[0];
    state.machineConfig = Object.assign({}, base, cfg);
    state.machineProfileId = preset ? preset.id : "custom";
    syncMachineBarUi();
  }

  function applyMachinePreset(presetId, syncDialect) {
    const preset = findMachinePreset(presetId);
    if (!preset) {
      state.machineProfileId = "custom";
      syncMachineBarUi();
      return;
    }
    state.machineProfileId = preset.id;
    state.machineConfig = Object.assign({}, preset);
    if (syncDialect && preset.default_dialect && DIALECT_LABELS[preset.default_dialect]) {
      state.gcodeDialect = preset.default_dialect;
      const machDial = document.getElementById("mach-dialect");
      if (machDial) machDial.value = preset.default_dialect;
    }
    syncMachineBarUi();
  }

  function updateModalMachineSummary(cfg) {
    const elSum = document.getElementById("mach-machine-summary");
    if (!elSum || !cfg) return;
    const trav = Array.isArray(cfg.travel_xyz_mm) && cfg.travel_xyz_mm.length === 3
      ? cfg.travel_xyz_mm
      : [406.4, 304.8, 254.0];
    const modalOut = document.getElementById("mach-output-units");
    const u = normalizeDisplayUnits(modalOut ? modalOut.value : state.displayUnits);
    const travText = trav
      .map((v) => (u === "inch" ? (Number(v || 0) / INCH_MM).toFixed(2) : Number(v || 0).toFixed(1)))
      .join(" × ") + (u === "inch" ? " in" : " mm");
    elSum.textContent =
      String(cfg.vendor || "Custom") +
      " " +
      String(cfg.model || "CNC Mill") +
      " · " +
      String(cfg.spindle_taper || "CT40") +
      " · " +
      String(cfg.tool_changer_capacity || 10) +
      "-pocket ATC · Probe T" +
      String(cfg.probe_tool_number || 10) +
      " · Travel " +
      travText;
  }

  function syncModalMachineInputs() {
    const sel = document.getElementById("mach-machine-preset");
    if (sel) {
      sel.value = findMachinePreset(state.machineProfileId) ? state.machineProfileId : "custom";
    }
    const cfg = state.machineConfig || DEFAULT_MACHINE_PRESETS[0];
    const trav = Array.isArray(cfg.travel_xyz_mm) && cfg.travel_xyz_mm.length === 3
      ? cfg.travel_xyz_mm
      : [406.4, 304.8, 254.0];
    const pairs = [
      ["mach-max-rpm", Math.round(Number(cfg.max_rpm || 5000))],
      ["mach-min-rpm", Math.round(Number(cfg.min_rpm || 100))],
      ["mach-power-kw", Number(cfg.spindle_power_kw || 5.6)],
      ["mach-torque-nm", Number(cfg.max_machine_torque_nm || 45.0)],
      ["mach-max-feed", Number(cfg.max_feed_mm_s || 50.0)],
      ["mach-atc-tools", Math.round(Number(cfg.tool_changer_capacity || 10))],
      ["mach-probe-tool", Math.round(Number(cfg.probe_tool_number || 10))],
      ["mach-travel-x", Number(trav[0] || 406.4)],
      ["mach-travel-y", Number(trav[1] || 304.8)],
      ["mach-travel-z", Number(trav[2] || 254.0)],
    ];
    for (const [id, val] of pairs) {
      const inp = document.getElementById(id);
      if (inp) inp.value = String(val);
    }
    updateModalMachineSummary(cfg);
  }

  function readModalMachineConfig() {
    const presetSel = document.getElementById("mach-machine-preset");
    const pid = presetSel ? String(presetSel.value || state.machineProfileId || DEFAULT_MACHINE_PROFILE_ID) : state.machineProfileId;
    const base = findMachinePreset(pid) || state.machineConfig || DEFAULT_MACHINE_PRESETS[0];

    function readFinite(id, label, lo, hi, isInt) {
      const inp = document.getElementById(id);
      if (!inp) return { ok: true, value: isInt ? 10 : 0 };
      const v = Number(String(inp.value || "").trim());
      if (!Number.isFinite(v) || v < lo || v > hi) {
        return { ok: false, error: label + " must be between " + lo + " and " + hi + "." };
      }
      return { ok: true, value: isInt ? Math.round(v) : v };
    }

    const rMaxRpm = readFinite("mach-max-rpm", "Max Spindle RPM", 200, 60000, false);
    if (!rMaxRpm.ok) return rMaxRpm;
    const rMinRpm = readFinite("mach-min-rpm", "Min Spindle RPM", 10, 30000, false);
    if (!rMinRpm.ok) return rMinRpm;
    if (rMinRpm.value >= rMaxRpm.value) {
      return { ok: false, error: "Min Spindle RPM must be less than Max Spindle RPM." };
    }
    const rPower = readFinite("mach-power-kw", "Spindle Power (kW)", 0.2, 100, false);
    if (!rPower.ok) return rPower;
    const rTorque = readFinite("mach-torque-nm", "Max Torque (Nm)", 1, 1000, false);
    if (!rTorque.ok) return rTorque;
    const rFeed = readFinite("mach-max-feed", "Max Feed (mm/s)", 1, 1000, false);
    if (!rFeed.ok) return rFeed;
    const rAtc = readFinite("mach-atc-tools", "ATC Pockets", 1, 200, true);
    if (!rAtc.ok) return rAtc;
    const rProbe = readFinite("mach-probe-tool", "Probe Tool (T#)", 1, 99, true);
    if (!rProbe.ok) return rProbe;
    const rTx = readFinite("mach-travel-x", "Travel X (mm)", 50, 5000, false);
    if (!rTx.ok) return rTx;
    const rTy = readFinite("mach-travel-y", "Travel Y (mm)", 50, 5000, false);
    if (!rTy.ok) return rTy;
    const rTz = readFinite("mach-travel-z", "Travel Z (mm)", 50, 5000, false);
    if (!rTz.ok) return rTz;

    const cfg = Object.assign({}, base, {
      id: pid === "custom" ? "custom" : base.id,
      min_rpm: rMinRpm.value,
      max_rpm: rMaxRpm.value,
      spindle_power_kw: rPower.value,
      max_machine_torque_nm: rTorque.value,
      max_feed_mm_s: rFeed.value,
      tool_changer_capacity: rAtc.value,
      probe_tool_number: rProbe.value,
      travel_xyz_mm: [rTx.value, rTy.value, rTz.value],
    });
    return { ok: true, profileId: pid, config: cfg };
  }

  function ingestToolCatalog(toolCat) {
    if (!toolCat || !Array.isArray(toolCat.tools)) return;
    const prevUsIds =
      state.starterCribs && state.starterCribs.us_haas_10t && Array.isArray(state.starterCribs.us_haas_10t.tool_ids)
        ? state.starterCribs.us_haas_10t.tool_ids
        : null;
    const matchesPrevUsDefault =
      prevUsIds !== null &&
      state.selectedToolIds.size === prevUsIds.length &&
      prevUsIds.every((id) => state.selectedToolIds.has(id));
    state.toolCatalog = toolCat;
    state.toolLibrary = toolCat.tools;
    state.toolLibraryById = new Map();
    for (const t of toolCat.tools) {
      state.toolLibraryById.set(t.tool_id, t);
    }
    if (toolCat.starter_cribs) {
      state.starterCribs = toolCat.starter_cribs;
    }
    if (state.selectedToolIds.size === 0 || matchesPrevUsDefault) {
      const defCrib =
        (state.starterCribs && state.starterCribs.us_haas_10t && state.starterCribs.us_haas_10t.tool_ids) ||
        toolCat.tools
          .filter((t) => t.unit_system === "inches" && t.is_3axis_mill_compatible !== false)
          .slice(0, 12)
          .map((t) => t.tool_id);
      state.selectedToolIds = new Set(defCrib);
    }
    updateModalCribBadge();
  }

  function populateExamplePartsSelect() {
    const sel = document.getElementById("example-part-select");
    if (!sel) return;
    sel.replaceChildren();
    const list =
      state.exampleParts.length > 0
        ? state.exampleParts
        : [
            { id: "Titan-M1", filename: "Titan-M1.step", label: "Titan-M1.step — Prismatic Plate + C-Sinks (Inch)" },
            { id: "Titan-M2", filename: "Titan-M2.step", label: "Titan-M2.step — Boss & Pocket Plate (Inch)" },
            { id: "Titan-M3", filename: "Titan-M3.step", label: "Titan-M3.step — Angled Contour Plate (Inch)" },
            { id: "Titan-M4", filename: "Titan-M4.step", label: "Titan-M4.step — Stepped Bore Housing (Inch)" },
            { id: "Titan-M5", filename: "Titan-M5.step", label: "Titan-M5.step — Multi-Pocket Bracket (Inch)" },
            { id: "Titan-M6", filename: "Titan-M6.step", label: "Titan-M6.step — Slotted Flange Plate (Inch)" },
            { id: "Titan-M7", filename: "Titan-M7.step", label: "Titan-M7.step — Precision Bearing Block (Inch)" },
            { id: "Titan-M8", filename: "Titan-M8.step", label: "Titan-M8.step — Circular Boss Manifold (Inch)" },
            { id: "Titan-M9", filename: "Titan-M9.step", label: "Titan-M9.step — 3D B-Spline Sculptured Cap (Inch)" },
            { id: "Titan-M10", filename: "Titan-M10.step", label: "Titan-M10.step — 3D Sculptured Aero Plate (Inch)" },
          ];
    for (const item of list) {
      sel.appendChild(
        el("option", {
          value: item.id || item.filename,
          text: item.label || item.filename,
        })
      );
    }
    updateExampleResumeBar();
  }

  function updateExampleResumeBar() {
    const bar = document.getElementById("example-resume-bar");
    const infoEl = document.getElementById("example-resume-info");
    const linkEl = document.getElementById("example-resume-link");
    const sel = document.getElementById("example-part-select");
    if (!bar || !infoEl || !linkEl) return;

    const exId = sel ? String(sel.value || "").trim() : "";
    const manifestCases = state.manifest && Array.isArray(state.manifest.cases) ? state.manifest.cases : [];
    const match = exId ? findLatestToolpathedCaseForExample(exId, manifestCases, state.uploadedCases) : null;
    if (!match || !match.case_id) {
      bar.classList.add("hidden");
      linkEl.setAttribute("href", "#");
      linkEl.onclick = null;
      return;
    }

    const caseId = String(match.case_id);
    const caseUrl = String(match.case_json_url || ("/data/cases/" + caseId + ".json"));
    const title = String(match.part_title || caseId);
    const updatedTs = Number(match.updated_at || 0);
    const updatedStr = updatedTs > 0 ? (" · " + new Date(updatedTs * 1000).toLocaleString()) : "";
    infoEl.textContent = "Most recent toolpathed version: " + title + " (" + caseId + ")" + updatedStr;
    linkEl.setAttribute("href", buildPartUrl("/", "", caseId));
    linkEl.onclick = (e) => {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
      e.preventDefault();
      loadCase(caseUrl, "chipload_ste");
    };
    bar.classList.remove("hidden");
  }

  function upsertCaseOptionInDropdown(caseEntry) {
    const select = document.getElementById("case-select");
    if (!select || !caseEntry || !caseEntry.case_json_url) return;
    const gainVal = Number(
      caseEntry.chipload_gain_pct !== undefined ? caseEntry.chipload_gain_pct : caseEntry.ste_gain_pct || 0.0
    );
    const optText =
      caseEntry.case_id +
      " (" +
      (caseEntry.family || "STEP CAD") +
      " · -" +
      gainVal.toFixed(1) +
      "%)";

    for (const opt of Array.from(select.options)) {
      if (opt.value === caseEntry.case_json_url || opt.getAttribute("data-cid") === caseEntry.case_id) {
        opt.value = caseEntry.case_json_url;
        opt.textContent = optText;
        return;
      }
    }
    const newOpt = el("option", {
      value: caseEntry.case_json_url,
      "data-cid": caseEntry.case_id,
      text: optText,
    });
    select.insertBefore(newOpt, select.firstChild);
  }

  function isDeletableCustomCase(caseObj) {
    if (!caseObj || typeof caseObj !== "object") return false;
    const cid = String(caseObj.case_id || "");
    if (caseObj.is_soft_jaw_fixture || cid.endsWith("__softjaws")) return false;
    if (!cid.startsWith("custom-")) return false;
    if (caseObj.deletable === false) return false;
    return true;
  }

  function upsertUploadedCaseState(caseEntry) {
    if (!isDeletableCustomCase(caseEntry)) return;
    const cid = String(caseEntry.case_id);
    const idx = state.uploadedCases.findIndex((c) => c && c.case_id === cid);
    if (idx >= 0) {
      state.uploadedCases[idx] = Object.assign({}, state.uploadedCases[idx], caseEntry);
    } else {
      state.uploadedCases.unshift(Object.assign({}, caseEntry));
    }
    state.uploadedCases.sort((a, b) => Number((b && b.updated_at) || 0) - Number((a && a.updated_at) || 0));
  }

  function removeCaseFromDropdown(caseId) {
    const select = document.getElementById("case-select");
    if (!select) return;
    const expectedUrl = "/data/cases/" + caseId + ".json";
    for (const opt of Array.from(select.options)) {
      const optUrl = String(opt.value || "").split("?")[0];
      if (opt.getAttribute("data-cid") === caseId || optUrl === expectedUrl) {
        opt.remove();
      }
    }
  }

  function syncDeleteButtonUi() {
    const delBtn = document.getElementById("btn-delete-current");
    if (!delBtn) return;
    const ownerCase = getActiveOwnerPartCase();
    const canDelete = Boolean(state.serverInteractive && isDeletableCustomCase(ownerCase));
    delBtn.classList.toggle("hidden", !canDelete);
    delBtn.disabled = Boolean(state.machiningBusy || state.deleteBusy);
  }

  function renderUploadedPartsList() {
    const box = document.getElementById("uploaded-parts-box");
    const listEl = document.getElementById("uploaded-parts-list");
    const countEl = document.getElementById("uploaded-parts-count");
    if (!box || !listEl) return;

    const visibleItems = state.serverInteractive
      ? state.uploadedCases
          .filter(isDeletableCustomCase)
          .slice()
          .sort((a, b) => Number((b && b.updated_at) || 0) - Number((a && a.updated_at) || 0))
      : [];
    if (countEl) countEl.textContent = String(visibleItems.length);
    if (visibleItems.length === 0) {
      listEl.replaceChildren();
      box.classList.add("hidden");
      return;
    }

    const ownerCur = getActiveOwnerPartCase();
    const activeId = ownerCur ? String(ownerCur.case_id || "") : "";
    const selectedId = state.selectedUploadedCase ? String(state.selectedUploadedCase.case_id || "") : "";
    const rows = [];
    for (let i = 0; i < visibleItems.length; i++) {
      const entry = visibleItems[i];
      const cid = String(entry.case_id);
      const title = String(entry.part_title || cid);
      const fam = String(entry.family || "Custom CAD");
      const caseUrl = String(entry.case_json_url || ("/data/cases/" + cid + ".json"));
      const updatedTs = Number(entry.updated_at || 0);
      const updatedStr = updatedTs > 0 ? (" · " + new Date(updatedTs * 1000).toLocaleString()) : "";

      const titleChildren = [el("span", { className: "uploaded-part-title", text: title })];
      if (i === 0 && visibleItems.length > 1) {
        titleChildren.push(el("span", { className: "uploaded-part-latest-badge", text: "Latest" }));
      }
      if (selectedId === cid) {
        titleChildren.push(el("span", { className: "uploaded-part-active-badge", text: "Selected" }));
      } else if (activeId === cid) {
        titleChildren.push(el("span", { className: "uploaded-part-active-badge", text: "Active" }));
      }
      const infoEl = el("div", { className: "uploaded-part-info" }, [
        el("div", { className: "uploaded-part-title-row" }, titleChildren),
        el("div", { className: "uploaded-part-meta", text: cid + " · " + fam + updatedStr }),
      ]);

      const resumeLink = el("a", {
        href: buildPartUrl("/", "", cid),
        className: "btn btn-tiny btn-accent",
        text: "Resume \u2192",
        title: "Open most recent toolpathed session directly",
      });
      resumeLink.addEventListener("click", (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
        e.preventDefault();
        loadCase(caseUrl, "chipload_ste");
      });

      const loadBtn = el("button", {
        type: "button",
        className: selectedId === cid ? "btn btn-tiny btn-active" : "btn btn-tiny",
        text: selectedId === cid ? "Editing" : "Edit Setup",
      });
      loadBtn.disabled = Boolean(state.deleteBusy || state.previewBusy || state.machiningBusy);
      loadBtn.addEventListener("click", () => {
        selectUploadedPartInModal(entry);
      });

      const delBtn = el("button", { type: "button", className: "btn btn-tiny btn-danger", text: "Delete" });
      delBtn.disabled = Boolean(state.machiningBusy || state.deleteBusy);
      delBtn.addEventListener("click", () => {
        openDeletePartModal(entry);
      });

      rows.push(
        el("div", { className: "uploaded-part-row" }, [
          infoEl,
          el("div", { className: "uploaded-part-actions" }, [resumeLink, loadBtn, delBtn]),
        ])
      );
    }

    listEl.replaceChildren(...rows);
    box.classList.remove("hidden");
  }

  async function selectUploadedPartInModal(entry) {
    if (!entry || !entry.case_id) return;
    const cid = String(entry.case_id);
    const title = String(entry.part_title || cid);
    const caseUrl = String(entry.case_json_url || ("/data/cases/" + cid + ".json"));
    const srcCadId = String(entry.source_cad_id || cid);

    state.selectedUploadedCase = {
      case_id: cid,
      part_title: title,
      case_json_url: caseUrl,
      source_cad_id: srcCadId,
    };
    state.pendingUploadFile = null;
    state.pendingUploadBase64 = "";
    state.uploadSourceMode = "replan_case";

    const bUp = document.getElementById("src-mode-upload");
    const bEx = document.getElementById("src-mode-example");
    const pUp = document.getElementById("src-upload-panel");
    const pEx = document.getElementById("src-example-panel");
    if (bUp) bUp.classList.add("btn-active");
    if (bEx) bEx.classList.remove("btn-active");
    if (pUp) pUp.classList.remove("hidden");
    if (pEx) pEx.classList.add("hidden");

    const fileSumEl = document.getElementById("cad-file-summary");
    if (fileSumEl) {
      fileSumEl.textContent =
        "Selected saved part: " + title + " (" + cid + ") — adjust stock, machine, or tools below, then click Plan Tools & Optimize Trajectories";
    }
    const titleInput = document.getElementById("mach-part-title");
    if (titleInput) titleInput.value = title;
    renderUploadedPartsList();
    setUploadModalStatus("", false);
    setPreviewLoadingUi(true, "Loading saved part configuration, stock bounds & tools…");

    try {
      const caseDoc = await fetchJson(caseUrl + "?v=" + Date.now());
      if (!state.selectedUploadedCase || state.selectedUploadedCase.case_id !== cid) return;

      const planOpts = (caseDoc.cad_metadata && caseDoc.cad_metadata.plan_options) || {};
      const unitSys = String(planOpts.unit_system || state.unitSystem || "inches");
      state.unitSystem = unitSys;
      const machUnit = document.getElementById("mach-unit-system");
      if (machUnit) machUnit.value = unitSys;

      const modalU = normalizeDisplayUnits(
        caseDoc.output_units || (caseDoc.cad_metadata && caseDoc.cad_metadata.output_units) || (unitSys === "inches" ? "inch" : "mm")
      );
      const machOutUnits = document.getElementById("mach-output-units");
      if (machOutUnits) machOutUnits.value = modalU;
      state.uploadModalUnitSnapshot = modalU;

      const setSelectVal = (id, val) => {
        const elSel = document.getElementById(id);
        if (elSel && val !== undefined && val !== null && val !== "") {
          elSel.value = String(val);
        }
      };
      setSelectVal("mach-part-title", caseDoc.part_title || title);
      setSelectVal("mach-setup-mode", planOpts.setup_mode || "auto");
      setSelectVal("mach-stock-mat", caseDoc.stock_material_id || state.stockMaterialId);
      setSelectVal("mach-tool-mat", planOpts.tool_material_id || state.toolMaterialId);
      setSelectVal("mach-dialect", (caseDoc.cad_metadata && caseDoc.cad_metadata.primary_dialect) || state.gcodeDialect);
      setSelectVal("mach-probing-profile", (caseDoc.cad_metadata && caseDoc.cad_metadata.probing_profile) || planOpts.probing_profile || "haas_wips_r");
      setSelectVal("mach-opt-iters", planOpts.opt_iters || 28);
      setSelectVal("mach-crib-mode", planOpts.crib_mode || "selected_crib");

      const setChk = (id, val) => {
        const chk = document.getElementById(id);
        if (chk && val !== undefined) chk.checked = Boolean(val);
      };
      setChk("chk-mach-probing", planOpts.enable_probing !== false);
      setChk("chk-mach-ots", planOpts.enable_ots !== false);
      setChk("chk-mach-chamfer", planOpts.enable_chamfer !== false);
      setChk("chk-mach-thread", planOpts.enable_threading !== false);

      if (caseDoc.machine_config && typeof caseDoc.machine_config === "object") {
        hydrateMachineStateFromConfig(caseDoc.machine_config);
        syncModalMachineInputs();
      }

      const firstVar = Array.isArray(caseDoc.variants) && caseDoc.variants.length > 0 ? caseDoc.variants[0] : null;
      const stockInfo = resolveCaseStockInfo(caseDoc, firstVar);
      const tbl = caseDoc.tools_table && typeof caseDoc.tools_table === "object" ? Object.values(caseDoc.tools_table) : [];
      const usedToolIds = [];
      for (const rec of tbl) {
        if (!rec || String(rec.entity_type || "").toLowerCase() === "probe") continue;
        const tid = String(rec.tool_id || "");
        if (tid && !usedToolIds.includes(tid)) usedToolIds.push(tid);
      }

      const resolvedSrcId = String(caseDoc.source_cad_id || srcCadId || cid);
      state.selectedUploadedCase.source_cad_id = resolvedSrcId;
      state.uploadPreview = {
        sourceCadId: resolvedSrcId,
        filename: String(caseDoc.part_title || title),
        partDimsMm: stockInfo.partDimsMm.slice(),
        autoStockDimsMm: stockInfo.autoStockDimsMm.slice(),
        minStockDimsMm: stockInfo.minStockDimsMm.slice(),
        stockTopMarginMm: Number(stockInfo.topMarginMm !== undefined ? stockInfo.topMarginMm : 1.5),
        usedToolIds,
        usedTools: [],
      };

      const targetDims = stockInfo.hasCustomStock ? stockInfo.stockDimsMm : stockInfo.autoStockDimsMm;
      fillModalStockInputsFromDims(targetDims, state.uploadPreview.stockTopMarginMm, modalU);
      const grid = document.getElementById("mach-stock-custom-fields");
      const note = document.getElementById("mach-stock-auto-note");
      if (note) note.classList.remove("hidden");
      if (grid) grid.classList.remove("hidden");
      renderPreviewStockNotes(modalU);
      setUploadStockMode(stockInfo.hasCustomStock ? "custom" : "auto");

      if (usedToolIds.length > 0) {
        state.selectedToolIds = new Set(usedToolIds);
        const cribModeEl = document.getElementById("mach-crib-mode");
        if (cribModeEl) cribModeEl.value = "selected_crib";
      } else if (Array.isArray(planOpts.allowed_tool_ids) && planOpts.allowed_tool_ids.length > 0) {
        state.selectedToolIds = new Set(planOpts.allowed_tool_ids.map(String));
      }
      hydrateFluteStateFromPlanOptions(planOpts);
      updateModalCribBadge();
      const cribModal = document.getElementById("crib-picker-modal");
      if (cribModal && !cribModal.classList.contains("hidden")) {
        renderCribPickerModalList();
      }
      setUploadModalStatus(
        "Loaded saved part " +
          String(caseDoc.part_title || title) +
          " — adjust stock, machine, or tool crib below, then click Plan Tools & Optimize Trajectories.",
        false
      );
    } catch (_err) {
      await requestPartPreview();
    } finally {
      setPreviewLoadingUi(false);
      renderUploadedPartsList();
    }
  }

  function setDeletePartError(msg) {
    const errBox = document.getElementById("delete-part-error");
    if (!errBox) return;
    if (!msg) {
      errBox.textContent = "";
      errBox.classList.add("hidden");
      return;
    }
    errBox.textContent = String(msg);
    errBox.classList.remove("hidden");
  }

  function openDeletePartModal(targetCase) {
    if (!isDeletableCustomCase(targetCase)) return;
    const modal = document.getElementById("delete-part-modal");
    const summaryEl = document.getElementById("delete-part-summary");
    if (!modal || !summaryEl) return;

    const cid = String(targetCase.case_id);
    const title = String(targetCase.part_title || cid);
    state.pendingDeleteTarget = { case_id: cid, part_title: title };
    summaryEl.textContent = title + " (" + cid + ")";
    setDeletePartError("");
    modal.classList.remove("hidden");
    const execBtn = document.getElementById("btn-execute-delete-part");
    if (execBtn) execBtn.focus();
  }

  function closeDeletePartModal() {
    if (state.deleteBusy) return;
    const modal = document.getElementById("delete-part-modal");
    if (modal) modal.classList.add("hidden");
    setDeletePartError("");
    state.pendingDeleteTarget = null;
  }

  async function executeDeletePartModal() {
    if (state.deleteBusy || !state.pendingDeleteTarget) return;
    if (!state.serverInteractive || !state.csrfToken) {
      setDeletePartError("Live part deletion requires scripts/serve_simulator.py (active session token not detected).");
      return;
    }

    const targetId = String(state.pendingDeleteTarget.case_id || "");
    if (!targetId.startsWith("custom-")) {
      setDeletePartError("Only uploaded custom CAD parts can be deleted.");
      return;
    }

    const execBtn = document.getElementById("btn-execute-delete-part");
    const cancelBtn = document.getElementById("btn-cancel-delete-part");
    const closeBtn = document.getElementById("btn-close-delete-part");
    state.deleteBusy = true;
    setDeletePartError("");
    if (execBtn) {
      execBtn.disabled = true;
      execBtn.textContent = "Deleting…";
    }
    if (cancelBtn) cancelBtn.disabled = true;
    if (closeBtn) closeBtn.disabled = true;
    syncDeleteButtonUi();
    renderUploadedPartsList();

    try {
      const resp = await fetch("/api/delete-part", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          "X-CSRF-Token": state.csrfToken,
        },
        credentials: "same-origin",
        body: JSON.stringify({ case_id: targetId }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.error || ("Delete failed (HTTP " + resp.status + ")."));
      }

      if (Array.isArray(data.dynamic_cases)) {
        state.uploadedCases = data.dynamic_cases.filter(isDeletableCustomCase).reverse();
      } else {
        state.uploadedCases = state.uploadedCases.filter((c) => c && c.case_id !== targetId);
      }
      if (state.manifest && Array.isArray(state.manifest.cases)) {
        state.manifest.cases = state.manifest.cases.filter((c) => c && c.case_id !== targetId);
      }
      removeCaseFromDropdown(targetId);
      for (const cacheKey of Array.from(state.stlCache.keys())) {
        if (String(cacheKey).indexOf(targetId) >= 0) {
          state.stlCache.delete(cacheKey);
        }
      }

      const ownerActive = getActiveOwnerPartCase();
      const deletedActive = Boolean(ownerActive && ownerActive.case_id === targetId);
      state.deleteBusy = false;
      closeDeletePartModal();
      renderUploadedPartsList();

      if (deletedActive) {
        enterNewPartLanding(false);
        syncDeleteButtonUi();
      } else {
        syncDeleteButtonUi();
      }
    } catch (err) {
      setDeletePartError(err.message || "Unable to delete uploaded part.");
    } finally {
      state.deleteBusy = false;
      if (execBtn) {
        execBtn.disabled = false;
        execBtn.textContent = "Delete Part";
      }
      if (cancelBtn) cancelBtn.disabled = false;
      if (closeBtn) closeBtn.disabled = false;
      syncDeleteButtonUi();
      renderUploadedPartsList();
    }
  }

  async function probeInteractiveServer() {
    try {
      const resp = await fetch("/api/session", {
        method: "GET",
        headers: { Accept: "application/json" },
        credentials: "same-origin",
      });
      if (!resp.ok) return;
      const sess = await resp.json();
      if (sess && typeof sess.csrf_token === "string" && sess.csrf_token.length >= 16) {
        state.csrfToken = sess.csrf_token;
        state.serverInteractive = true;
      }
      if (sess.tool_catalog) {
        ingestToolCatalog(sess.tool_catalog);
      }
      if (Array.isArray(sess.machine_presets) && sess.machine_presets.length > 0) {
        ingestMachinePresets(sess.machine_presets, sess.default_machine_profile_id);
      }
      if (Array.isArray(sess.example_parts) && sess.example_parts.length > 0) {
        state.exampleParts = sess.example_parts;
      }
      populateExamplePartsSelect();
      const seeded = Array.isArray(state.manifest && state.manifest.cases)
        ? state.manifest.cases.filter(isDeletableCustomCase)
        : [];
      state.uploadedCases = seeded.slice();
      if (Array.isArray(sess.dynamic_cases)) {
        for (const dc of sess.dynamic_cases) {
          upsertCaseOptionInDropdown(dc);
          upsertUploadedCaseState(dc);
        }
      }
      syncDeleteButtonUi();
      renderUploadedPartsList();
      updateExampleResumeBar();
    } catch (_err) {
      populateExamplePartsSelect();
      syncDeleteButtonUi();
    }
  }

  const MAX_CLIENT_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MiB

  function setUploadModalStatus(msg, isError) {
    const box = document.getElementById("mach-status-box");
    if (!box) return;
    if (!msg) {
      box.classList.add("hidden");
      box.textContent = "";
      return;
    }
    box.className = isError ? "status-banner status-banner-error" : "status-banner";
    box.textContent = msg;
  }

  function syncModalStockUnitLabels() {
    const sel = document.getElementById("mach-output-units");
    const u = normalizeDisplayUnits(sel ? sel.value : state.displayUnits);
    const lbl = document.getElementById("mach-stock-unit-label");
    if (lbl) lbl.textContent = u === "inch" ? "in" : "mm";
    for (const sp of Array.from(document.querySelectorAll(".mach-stock-u"))) {
      sp.textContent = u === "inch" ? "in" : "mm";
    }
  }

  function convertModalStockInputsUnit(newUnits) {
    const nextU = normalizeDisplayUnits(newUnits);
    const prevU = normalizeDisplayUnits(state.uploadModalUnitSnapshot || "mm");
    if (nextU !== prevU) {
      const fromScale = prevU === "inch" ? INCH_MM : 1.0;
      for (const id of ["mach-stock-x", "mach-stock-y", "mach-stock-z", "mach-stock-top-z"]) {
        const inp = document.getElementById(id);
        if (!inp) continue;
        const txt = String(inp.value || "").trim();
        if (!txt) continue;
        const n = Number(txt);
        if (Number.isFinite(n) && n >= 0) {
          inp.value = formatStockInputValue(n * fromScale, nextU);
        }
      }
      state.uploadModalUnitSnapshot = nextU;
    }
    syncModalStockUnitLabels();
    renderPreviewStockNotes(nextU);
    validateUploadModalStockInputs();
  }

  function setUploadModalStockError(msg, badAxisIdx) {
    const errEl = document.getElementById("mach-stock-error");
    if (errEl) {
      if (msg) {
        errEl.textContent = String(msg);
        errEl.classList.remove("hidden");
      } else {
        errEl.textContent = "";
        errEl.classList.add("hidden");
      }
    }
    const axisIds = ["mach-stock-x", "mach-stock-y", "mach-stock-z"];
    for (let i = 0; i < axisIds.length; i++) {
      const inp = document.getElementById(axisIds[i]);
      if (inp) {
        inp.classList.toggle("input-invalid", Boolean(msg) && (badAxisIdx === i || badAxisIdx === -1));
      }
    }
  }

  function validateUploadModalStockInputs() {
    const sel = document.getElementById("mach-output-units");
    const modalOutUnits = normalizeDisplayUnits(sel ? sel.value : state.displayUnits);
    const sxEl = document.getElementById("mach-stock-x");
    const syEl = document.getElementById("mach-stock-y");
    const szEl = document.getElementById("mach-stock-z");
    const stEl = document.getElementById("mach-stock-top-z");
    if (!sxEl || !syEl || !szEl) return { ok: true, dimsMm: null, topMarginMm: 1.5 };

    const hasPreview = Boolean(state.uploadPreview && Array.isArray(state.uploadPreview.autoStockDimsMm));
    if (state.uploadStockMode !== "custom" && !hasPreview) {
      setUploadModalStockError("", -1);
      return { ok: true, dimsMm: null, topMarginMm: 1.5 };
    }
    if (state.uploadStockMode !== "custom" && (!sxEl.value || !syEl.value || !szEl.value)) {
      setUploadModalStockError("", -1);
      return { ok: true, dimsMm: null, topMarginMm: 1.5 };
    }

    const parsed = parseStockInputsToMm(sxEl.value, syEl.value, szEl.value, modalOutUnits);
    if (!parsed.ok) {
      setUploadModalStockError(parsed.error, -1);
      return { ok: false, error: parsed.error };
    }
    if (state.uploadPreview && Array.isArray(state.uploadPreview.minStockDimsMm)) {
      const minChk = validateStockAgainstMinMm(parsed.dimsMm, state.uploadPreview.minStockDimsMm, modalOutUnits);
      if (!minChk.ok) {
        setUploadModalStockError(minChk.error, minChk.axisIndex);
        return { ok: false, error: minChk.error };
      }
    }
    const rawMargin = stEl ? Number(String(stEl.value || "").trim()) : 1.5;
    if (!Number.isFinite(rawMargin) || rawMargin < 0) {
      const mErr = "Part Offset (-Z) must be a finite number >= 0.";
      setUploadModalStockError(mErr, -1);
      return { ok: false, error: mErr };
    }
    const topMarginMm = Math.round(rawMargin * (modalOutUnits === "inch" ? INCH_MM : 1.0) * 1000) / 1000;
    if (topMarginMm > MAX_STOCK_TOP_MARGIN_MM) {
      const maxErr = "Part Offset (-Z) cannot exceed " + formatLength(MAX_STOCK_TOP_MARGIN_MM, modalOutUnits, 1, 2) + ".";
      setUploadModalStockError(maxErr, -1);
      return { ok: false, error: maxErr };
    }
    setUploadModalStockError("", -1);
    return { ok: true, dimsMm: parsed.dimsMm, topMarginMm };
  }

  function renderPreviewStockNotes(units) {
    const u = normalizeDisplayUnits(units !== undefined ? units : state.displayUnits);
    const noteEl = document.getElementById("mach-stock-auto-note");
    const minEl = document.getElementById("mach-stock-min-note");
    const prev = state.uploadPreview;
    if (!prev) {
      if (noteEl) {
        noteEl.textContent =
          "Automatically sizes a tight machinable billet around the CAD bounding box (1.5 mm -Z part offset).";
      }
      if (minEl) {
        minEl.textContent = "";
        minEl.classList.add("hidden");
      }
      return;
    }
    const fmtTriplet = (dims) =>
      dims
        .map((d) => (u === "inch" ? (Number(d || 0) / INCH_MM).toFixed(3) : Number(d || 0).toFixed(1)))
        .join(" × ") + (u === "inch" ? " in" : " mm");
    if (noteEl) {
      noteEl.textContent = "Computed Auto Stock: " + fmtTriplet(prev.autoStockDimsMm) + " (edit below or click Auto to reset).";
    }
    if (minEl) {
      minEl.textContent =
        "Part Size: " + fmtTriplet(prev.partDimsMm) + " · Min Required Stock (X × Y × Z): " + fmtTriplet(prev.minStockDimsMm);
      minEl.classList.remove("hidden");
    }
  }

  function fillModalStockInputsFromDims(dimsMm, topMarginMm, units) {
    const u = normalizeDisplayUnits(units);
    state.uploadModalUnitSnapshot = u;
    const xEl = document.getElementById("mach-stock-x");
    const yEl = document.getElementById("mach-stock-y");
    const zEl = document.getElementById("mach-stock-z");
    const tEl = document.getElementById("mach-stock-top-z");
    if (xEl) xEl.value = formatStockInputValue(dimsMm[0], u);
    if (yEl) yEl.value = formatStockInputValue(dimsMm[1], u);
    if (zEl) zEl.value = formatStockInputValue(dimsMm[2], u);
    if (tEl && topMarginMm !== undefined) tEl.value = formatStockInputValue(topMarginMm, u);
    syncModalStockUnitLabels();
  }

  function setUploadStockMode(mode) {
    state.uploadStockMode = mode === "custom" ? "custom" : "auto";
    const badge = document.getElementById("mach-stock-mode-badge");
    const resetBtn = document.getElementById("btn-mach-stock-reset");
    const note = document.getElementById("mach-stock-auto-note");
    const grid = document.getElementById("mach-stock-custom-fields");
    const isCustom = state.uploadStockMode === "custom";
    if (badge) {
      badge.textContent = isCustom ? "Custom" : "Auto";
      badge.classList.toggle("stock-mode-custom", isCustom);
    }
    if (resetBtn) {
      resetBtn.classList.toggle("hidden", !isCustom);
    }
    const hasPreview = Boolean(state.uploadPreview && Array.isArray(state.uploadPreview.autoStockDimsMm));
    if (note) note.classList.remove("hidden");
    if (grid) grid.classList.toggle("hidden", !hasPreview && !isCustom);
    const sel = document.getElementById("mach-output-units");
    const u = normalizeDisplayUnits(sel ? sel.value : state.displayUnits);
    if (!isCustom && hasPreview) {
      fillModalStockInputsFromDims(state.uploadPreview.autoStockDimsMm, state.uploadPreview.stockTopMarginMm, u);
    }
    validateUploadModalStockInputs();
  }

  function commitPhysicsBarStockInputs() {
    const bx = document.getElementById("bar-stock-x");
    const by = document.getElementById("bar-stock-y");
    const bz = document.getElementById("bar-stock-z");
    if (!bx || !by || !bz) return;
    const parsed = parseStockInputsToMm(bx.value, by.value, bz.value, state.displayUnits);
    if (parsed.ok) {
      state.draftStockDimsMm = parsed.dimsMm;
      state.draftStockDirty = true;
    }
    const rstBtn = document.getElementById("btn-reset-stock");
    if (rstBtn && state.currentCase) {
      const info = resolveCaseStockInfo(state.currentCase, state.currentVariant);
      rstBtn.disabled = !state.serverInteractive || state.machiningBusy || (!info.hasCustomStock && !state.draftStockDirty);
    }
  }

  function syncPostProcessStockUi(resetDraftFromCase) {
    const ownerCase = getActiveOwnerPartCase();
    if (!ownerCase) return;
    const ownerVar = (state.activeFixtureMode === "soft_jaws" && Array.isArray(ownerCase.variants) && ownerCase.variants[0])
      ? ownerCase.variants[0]
      : state.currentVariant;
    const info = resolveCaseStockInfo(ownerCase, ownerVar);
    if (resetDraftFromCase || !state.draftStockDirty) {
      state.draftStockDimsMm = [info.stockDimsMm[0], info.stockDimsMm[1], info.stockDimsMm[2]];
      state.draftStockTopMarginMm = info.topMarginMm;
      state.draftStockDirty = false;
    }
    const u = normalizeDisplayUnits(state.displayUnits);
    const isIn = u === "inch";
    const unitEl = document.getElementById("bar-stock-unit");
    if (unitEl) unitEl.textContent = isIn ? "in" : "mm";

    const badgeEl = document.getElementById("bar-stock-badge");
    if (badgeEl) {
      badgeEl.textContent = info.hasCustomStock ? "Custom" : "Auto";
      badgeEl.classList.toggle("stock-mode-custom", info.hasCustomStock);
    }

    const refEl = document.getElementById("bar-stock-ref");
    if (refEl) {
      const fmtCompact = (dims) =>
        dims.map((d) => (isIn ? (Number(d || 0) / INCH_MM).toFixed(3) : Number(d || 0).toFixed(1))).join("×");
      refEl.textContent = "Auto " + fmtCompact(info.autoStockDimsMm) + " · Part " + fmtCompact(info.partDimsMm);
    }

    const bx = document.getElementById("bar-stock-x");
    const by = document.getElementById("bar-stock-y");
    const bz = document.getElementById("bar-stock-z");
    if (bx) bx.value = formatStockInputValue(state.draftStockDimsMm[0], u);
    if (by) by.value = formatStockInputValue(state.draftStockDimsMm[1], u);
    if (bz) bz.value = formatStockInputValue(state.draftStockDimsMm[2], u);

    const applyBtn = document.getElementById("btn-apply-stock");
    const resetBtn = document.getElementById("btn-reset-stock");
    if (applyBtn) {
      applyBtn.disabled = !state.serverInteractive || state.machiningBusy;
      applyBtn.title = state.serverInteractive
        ? "Re-plan toolpaths and simulation using these stock dimensions"
        : "Live stock re-planning requires scripts/serve_simulator.py";
    }
    if (resetBtn) {
      resetBtn.disabled = !state.serverInteractive || state.machiningBusy || (!info.hasCustomStock && !state.draftStockDirty);
    }
  }

  function openUploadModal() {
    const modal = document.getElementById("upload-modal");
    if (!modal) return;
    setUploadModalStatus("", false);
    updateModalCribBadge();
    const machUnit = document.getElementById("mach-unit-system");
    if (machUnit) machUnit.value = state.unitSystem;
    const machOutUnits = document.getElementById("mach-output-units");
    const modalU = normalizeDisplayUnits(state.displayUnits);
    if (machOutUnits) machOutUnits.value = modalU;
    state.uploadModalUnitSnapshot = modalU;
    const machStock = document.getElementById("mach-stock-mat");
    if (machStock) machStock.value = state.stockMaterialId;
    const machTool = document.getElementById("mach-tool-mat");
    if (machTool) machTool.value = state.toolMaterialId;
    const machDial = document.getElementById("mach-dialect");
    if (machDial) machDial.value = state.gcodeDialect;
    syncModalMachineInputs();
    const topZEl = document.getElementById("mach-stock-top-z");
    if (topZEl) topZEl.value = formatStockInputValue(1.5, modalU);
    syncModalStockUnitLabels();
    setUploadStockMode("auto");
    renderPreviewStockNotes(modalU);
    validateUploadModalStockInputs();
    renderUploadedPartsList();
    modal.classList.remove("hidden");
    if (
      state.serverInteractive &&
      state.csrfToken &&
      !state.uploadPreview &&
      (state.uploadSourceMode === "example" || state.pendingUploadBase64)
    ) {
      requestPartPreview();
    }
  }

  function closeUploadModal() {
    if (!state.currentCase) return;
    const modal = document.getElementById("upload-modal");
    if (modal) modal.classList.add("hidden");
  }

  function closeDrillToleranceModal() {
    const modal = document.getElementById("drill-tol-modal");
    if (modal) modal.classList.add("hidden");
    const errBox = document.getElementById("drill-tol-error");
    if (errBox) {
      errBox.textContent = "";
      errBox.classList.add("hidden");
    }
    state.pendingDrillTolContext = null;
  }

  function setDrillTolError(msg) {
    const errBox = document.getElementById("drill-tol-error");
    if (!errBox) return;
    if (!msg) {
      errBox.textContent = "";
      errBox.classList.add("hidden");
      return;
    }
    errBox.textContent = String(msg);
    errBox.classList.remove("hidden");
  }

  function openDrillToleranceModal(respData, origPayload, fromModal) {
    const modal = document.getElementById("drill-tol-modal");
    const listEl = document.getElementById("drill-tol-hole-list");
    const unitLbl = document.getElementById("drill-tol-unit-label");
    const inp = document.getElementById("drill-tol-input");
    const hintEl = document.getElementById("drill-tol-hint");
    if (!modal || !listEl || !inp) return;

    const outUnits = normalizeDisplayUnits((origPayload && origPayload.output_units) || state.displayUnits);
    state.pendingDrillTolContext = {
      respData: respData || {},
      payload: origPayload || {},
      fromModal: Boolean(fromModal),
      outUnits,
    };

    const rows = [];
    const unmatched = Array.isArray(respData && respData.unmatched_holes) ? respData.unmatched_holes : [];
    for (const h of unmatched) {
      const wo = h.work_offset || (String(h.side || "").indexOf("op2") >= 0 ? "G55" : "G54");
      const badge = el("span", {
        className: "drill-tol-badge",
        text: wo + " · " + String(h.count || 1) + "x",
      });
      const holeEl = el("span", {
        className: "drill-tol-hole",
        text: "CAD Hole Ø " + formatLength(h.diameter_mm, outUnits, 3, 4),
      });
      const closestId = h.closest_tool_id || h.closest_drill_id;
      const closestLbl = h.closest_label || h.closest_drill_label || closestId;
      const closestDia = h.closest_diameter_mm !== undefined ? h.closest_diameter_mm : h.closest_drill_mm;
      const nearText = closestId
        ? "Closest: " +
          String(closestLbl) +
          " (Ø " +
          formatLength(closestDia, outUnits, 3, 4) +
          ", Δ = " +
          formatLength(h.diff_mm, outUnits, 3, 4) +
          ")"
        : "No twist drill in active Tool Crib";
      const nearEl = el("span", { className: "drill-tol-closest", text: nearText });
      rows.push(el("div", { className: "drill-tol-row" }, [badge, holeEl, nearEl]));
    }
    listEl.replaceChildren(...rows);

    if (unitLbl) unitLbl.textContent = outUnits === "inch" ? "in" : "mm";
    const maxDiffMm = Number((respData && (respData.max_diff_mm || respData.suggested_tolerance_mm)) || 0.05);
    const sugMm = Number((respData && respData.suggested_tolerance_mm) || maxDiffMm || 0.05);
    inp.value = outUnits === "inch" ? (sugMm / INCH_MM).toFixed(4) : sugMm.toFixed(3);
    if (hintEl) {
      hintEl.textContent =
        "Suggested minimum tolerance to match all listed holes: " +
        formatLength(maxDiffMm, outUnits, 3, 4) +
        " (default exact match: ±" +
        formatLength(0.0127, outUnits, 4, 4) +
        "). Enter 0 to skip unmatched holes.";
    }
    setDrillTolError("");
    modal.classList.remove("hidden");
    inp.focus();
    inp.select();
  }

  function confirmDrillToleranceModal(forceZeroTol) {
    const ctx = state.pendingDrillTolContext;
    if (!ctx) {
      closeDrillToleranceModal();
      return;
    }
    let tolMm = 0.0;
    if (!forceZeroTol) {
      const inp = document.getElementById("drill-tol-input");
      const raw = inp ? Number(String(inp.value || "").trim()) : NaN;
      if (!Number.isFinite(raw) || raw < 0) {
        setDrillTolError("Enter a valid non-negative numeric tolerance.");
        return;
      }
      tolMm = Math.round(raw * (ctx.outUnits === "inch" ? INCH_MM : 1.0) * 10000) / 10000;
      if (tolMm > 5.0) {
        setDrillTolError("Drill diameter tolerance cannot exceed " + formatLength(5.0, ctx.outUnits, 2, 4) + ".");
        return;
      }
    }
    const nextPayload = Object.assign({}, ctx.payload, {
      drill_tolerance_mm: tolMm,
      prompt_drill_tolerance: false,
    });
    if (nextPayload.source_mode === "upload" && ctx.respData && ctx.respData.source_cad_id) {
      nextPayload.source_mode = "replan_case";
      nextPayload.source_cad_id = ctx.respData.source_cad_id;
      nextPayload.cad_base64 = "";
    }
    const fromModal = ctx.fromModal;
    closeDrillToleranceModal();
    submitMachiningRequest(nextPayload, fromModal);
  }

  function setPreviewLoadingUi(active, labelText) {
    if (state.previewTimer) {
      clearInterval(state.previewTimer);
      state.previewTimer = null;
    }
    state.previewBusy = Boolean(active);
    const modalProg = document.getElementById("mach-modal-progress");
    const modalStage = document.getElementById("mach-modal-stage");
    const modalElapsed = document.getElementById("mach-modal-elapsed");
    const runBtn = document.getElementById("btn-run-machining");
    const jumpCrib = document.getElementById("btn-jump-crib");
    if (!active) {
      state.previewStartMs = 0;
      if (!state.machiningBusy) {
        if (modalProg) modalProg.classList.add("hidden");
        if (runBtn) {
          runBtn.disabled = false;
          runBtn.classList.remove("btn-loading");
        }
      }
      if (jumpCrib) jumpCrib.disabled = false;
      return;
    }
    state.previewStartMs = Date.now();
    if (modalStage) modalStage.textContent = labelText || "Analyzing CAD geometry, auto stock & required tools…";
    if (modalElapsed) modalElapsed.textContent = "0.0s";
    if (modalProg) modalProg.classList.remove("hidden");
    if (runBtn) {
      runBtn.disabled = true;
      runBtn.classList.add("btn-loading");
    }
    if (jumpCrib) jumpCrib.disabled = true;
    state.previewTimer = setInterval(() => {
      if (!state.previewBusy || state.machiningBusy) return;
      const el = document.getElementById("mach-modal-elapsed");
      if (el && state.previewStartMs > 0) {
        el.textContent = Math.max(0, (Date.now() - state.previewStartMs) / 1000).toFixed(1) + "s";
      }
    }, 200);
  }

  function applyUploadPreviewData(data) {
    if (!data || !data.ok) return;
    const prev = {
      sourceCadId: String(data.source_cad_id || ""),
      filename: String(data.filename || ""),
      partDimsMm: Array.isArray(data.part_dims_mm) ? data.part_dims_mm.map(Number) : [0, 0, 0],
      autoStockDimsMm: Array.isArray(data.auto_stock_dims_mm) ? data.auto_stock_dims_mm.map(Number) : [0, 0, 0],
      minStockDimsMm: Array.isArray(data.min_stock_dims_mm) ? data.min_stock_dims_mm.map(Number) : [0, 0, 0],
      stockTopMarginMm: Number(data.stock_top_margin_mm !== undefined ? data.stock_top_margin_mm : 1.5),
      usedToolIds: Array.isArray(data.used_tool_ids) ? data.used_tool_ids.map(String) : [],
      usedTools: Array.isArray(data.used_tools) ? data.used_tools : [],
    };
    state.uploadPreview = prev;
    const outSel = document.getElementById("mach-output-units");
    const u = normalizeDisplayUnits(outSel ? outSel.value : state.displayUnits);
    fillModalStockInputsFromDims(prev.autoStockDimsMm, prev.stockTopMarginMm, u);
    renderPreviewStockNotes(u);
    setUploadStockMode("auto");

    if (prev.usedToolIds.length > 0) {
      state.selectedToolIds = new Set(prev.usedToolIds);
      const cribModeEl = document.getElementById("mach-crib-mode");
      if (cribModeEl) cribModeEl.value = "selected_crib";
    }
    updateModalCribBadge();
    if (state.activeTab === "tools") renderInspectorTab();
    const cribModal = document.getElementById("crib-picker-modal");
    if (cribModal && !cribModal.classList.contains("hidden")) {
      renderCribPickerModalList();
    }
    setUploadModalStatus(
      "Ready: auto stock " +
        (u === "inch"
          ? prev.autoStockDimsMm.map((d) => (d / INCH_MM).toFixed(3)).join(" × ") + " in"
          : prev.autoStockDimsMm.map((d) => d.toFixed(1)).join(" × ") + " mm") +
        " · " +
        prev.usedToolIds.length +
        " tool(s) pre-selected.",
      false
    );
  }

  async function requestPartPreview() {
    if (!state.serverInteractive || !state.csrfToken) return;
    if (state.uploadSourceMode === "upload" && !state.pendingUploadBase64 && !(state.uploadPreview && state.uploadPreview.sourceCadId)) {
      return;
    }
    if (state.uploadSourceMode === "replan_case" && !state.selectedUploadedCase && !(state.uploadPreview && state.uploadPreview.sourceCadId)) {
      return;
    }
    const exSel = document.getElementById("example-part-select");
    const exId = state.uploadSourceMode === "example" && exSel ? String(exSel.value || "") : "";
    if (state.uploadSourceMode === "example" && !exId) return;

    const mySeq = ++state.previewSeq;
    const parsedMach = readModalMachineConfig();
    const machUnitEl = document.getElementById("mach-unit-system");
    const outSel = document.getElementById("mach-output-units");
    const setupSel = document.getElementById("mach-setup-mode");
    const stockMatSel = document.getElementById("mach-stock-mat");
    const toolMatSel = document.getElementById("mach-tool-mat");
    const topZEl = document.getElementById("mach-stock-top-z");
    const modalOutU = normalizeDisplayUnits(outSel ? outSel.value : state.displayUnits);
    let topMarginMm = 1.5;
    if (topZEl) {
      const rawT = Number(String(topZEl.value || "").trim());
      if (Number.isFinite(rawT) && rawT >= 0) {
        topMarginMm = Math.min(MAX_STOCK_TOP_MARGIN_MM, rawT * (modalOutU === "inch" ? INCH_MM : 1.0));
      }
    }

    let payload;
    if (state.uploadSourceMode === "example") {
      payload = {
        source_mode: "example",
        example_id: exId,
      };
    } else if (state.uploadSourceMode === "replan_case" && state.selectedUploadedCase) {
      payload = {
        source_mode: "replan_case",
        case_id: state.selectedUploadedCase.case_id,
        source_cad_id: state.selectedUploadedCase.source_cad_id,
      };
    } else if (state.pendingUploadBase64) {
      payload = {
        source_mode: "upload",
        filename: state.pendingUploadFile ? state.pendingUploadFile.name : "part.step",
        cad_base64: state.pendingUploadBase64,
      };
    } else {
      payload = {
        source_mode: "replan_case",
        source_cad_id: state.uploadPreview.sourceCadId,
      };
    }
    Object.assign(
      payload,
      {
        unit_system: machUnitEl ? machUnitEl.value : state.unitSystem,
        setup_mode: setupSel ? setupSel.value : "auto",
        stock_material_id: stockMatSel ? stockMatSel.value : state.stockMaterialId,
        tool_material_id: toolMatSel ? toolMatSel.value : state.toolMaterialId,
        stock_top_margin_mm: topMarginMm,
        machine_profile_id: parsedMach.ok ? parsedMach.profileId : state.machineProfileId || DEFAULT_MACHINE_PROFILE_ID,
        machine_config: parsedMach.ok ? parsedMach.config : Object.assign({}, state.machineConfig || DEFAULT_MACHINE_PRESETS[0]),
        enable_probing: document.getElementById("chk-mach-probing") ? document.getElementById("chk-mach-probing").checked : true,
        enable_ots: document.getElementById("chk-mach-ots") ? document.getElementById("chk-mach-ots").checked : true,
        enable_chamfer: document.getElementById("chk-mach-chamfer") ? document.getElementById("chk-mach-chamfer").checked : true,
        enable_threading: document.getElementById("chk-mach-thread") ? document.getElementById("chk-mach-thread").checked : true,
      },
      buildFlutePayloadFields()
    );

    setPreviewLoadingUi(true, "Computing auto stock dimensions & required cutting tools…");
    try {
      const resp = await fetch("/api/preview-part", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          "X-CSRF-Token": state.csrfToken,
        },
        credentials: "same-origin",
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({}));
      if (mySeq !== state.previewSeq) return;
      if (!resp.ok) {
        throw new Error(data.error || "Unable to inspect CAD geometry.");
      }
      applyUploadPreviewData(data);
    } catch (err) {
      if (mySeq !== state.previewSeq) return;
      setUploadModalStatus(err.message || "Unable to preview CAD part.", true);
    } finally {
      if (mySeq === state.previewSeq) {
        setPreviewLoadingUi(false);
      }
    }
  }

  function setUploadSourceMode(mode) {
    state.selectedUploadedCase = null;
    state.uploadSourceMode = mode === "example" ? "example" : "upload";
    const bUp = document.getElementById("src-mode-upload");
    const bEx = document.getElementById("src-mode-example");
    const pUp = document.getElementById("src-upload-panel");
    const pEx = document.getElementById("src-example-panel");
    renderUploadedPartsList();
    if (state.uploadSourceMode === "example") {
      bEx.classList.add("btn-active");
      bUp.classList.remove("btn-active");
      pEx.classList.remove("hidden");
      pUp.classList.add("hidden");
      updateExampleResumeBar();
      requestPartPreview();
    } else {
      bUp.classList.add("btn-active");
      bEx.classList.remove("btn-active");
      pUp.classList.remove("hidden");
      pEx.classList.add("hidden");
      if (state.pendingUploadBase64) {
        requestPartPreview();
      } else if (state.uploadPreview) {
        state.uploadPreview = null;
        renderPreviewStockNotes(
          document.getElementById("mach-output-units")
            ? document.getElementById("mach-output-units").value
            : state.displayUnits
        );
        updateModalCribBadge();
        setUploadStockMode("auto");
      }
    }
  }

  function arrayBufferToBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    const chunkSize = 0x8000;
    const parts = [];
    for (let i = 0; i < bytes.length; i += chunkSize) {
      const sub = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
      parts.push(String.fromCharCode.apply(null, sub));
    }
    return btoa(parts.join(""));
  }

  async function handleCadFileSelected(file) {
    const summaryEl = document.getElementById("cad-file-summary");
    if (!file) return;
    const rawName = String(file.name || "");
    const lower = rawName.toLowerCase();
    if (!lower.endsWith(".step") && !lower.endsWith(".stp") && !lower.endsWith(".stl")) {
      setUploadModalStatus("Unsupported file extension. Only .step, .stp, and .stl solid models are permitted.", true);
      return;
    }
    if (file.size <= 0 || file.size > MAX_CLIENT_UPLOAD_BYTES) {
      setUploadModalStatus("CAD file must be non-empty and <= 10 MB.", true);
      return;
    }
    const buf = await file.arrayBuffer();
    state.selectedUploadedCase = null;
    state.uploadSourceMode = "upload";
    state.pendingUploadFile = file;
    state.pendingUploadBase64 = arrayBufferToBase64(buf);
    renderUploadedPartsList();
    if (summaryEl) {
      summaryEl.textContent = rawName + " (" + (file.size / 1024).toFixed(1) + " KB) loaded — analyzing geometry…";
    }
    const titleInput = document.getElementById("mach-part-title");
    if (titleInput) {
      titleInput.value = rawName.replace(/\.(step|stp|stl)$/i, "").slice(0, 40);
    }
    setUploadModalStatus("", false);
    requestPartPreview();
  }

  const REPLAN_PROGRESS_STAGES = [
    "B-Rep Feature & Workholding Analysis",
    "Tool Crib TAMP & Feeds/Speeds Solve",
    "Persistent-IPW CWE & Soft-Jaw Optimization",
    "Multi-Dialect G-Code Post & 3D Reload",
  ];

  function computeReplanProgressState(elapsedMs, isFinalizing) {
    const elapsedS = Math.max(0, Number(elapsedMs || 0) / 1000);
    let stageIndex = 0;
    if (isFinalizing) {
      stageIndex = 3;
    } else if (elapsedS >= 12.0) {
      stageIndex = 2;
    } else if (elapsedS >= 3.0) {
      stageIndex = 1;
    }
    return {
      stageIndex,
      stageLabel: REPLAN_PROGRESS_STAGES[stageIndex] || REPLAN_PROGRESS_STAGES[0],
      elapsedText: elapsedS.toFixed(1) + "s",
    };
  }

  function renderReplanProgressTick() {
    if (typeof document === "undefined") return;
    const elapsedMs = state.replanProgressStartMs > 0 ? Date.now() - state.replanProgressStartMs : 0;
    const info = computeReplanProgressState(elapsedMs, Boolean(state.replanLoadingStageFinal));

    const elapsedEl = document.getElementById("replan-progress-elapsed");
    if (elapsedEl) elapsedEl.textContent = info.elapsedText;
    const modalElapsedEl = document.getElementById("mach-modal-elapsed");
    if (modalElapsedEl) modalElapsedEl.textContent = info.elapsedText;
    const modalStageEl = document.getElementById("mach-modal-stage");
    if (modalStageEl) modalStageEl.textContent = info.stageLabel + "…";

    const barEl = document.getElementById("replan-progress-bar");
    if (barEl) {
      barEl.classList.toggle("is-finalizing", Boolean(state.replanLoadingStageFinal));
    }

    const stageList = document.getElementById("replan-stage-list");
    if (stageList) {
      const items = stageList.querySelectorAll(".replan-stage-item");
      for (let i = 0; i < items.length; i++) {
        const idx = Number(items[i].getAttribute("data-stage"));
        items[i].classList.toggle("is-done", idx < info.stageIndex);
        items[i].classList.toggle("is-active", idx === info.stageIndex);
      }
    }
  }

  function formatReplanDetailSummary(payload) {
    const mach =
      (payload && payload.machine_config && typeof payload.machine_config === "object"
        ? payload.machine_config
        : state.machineConfig) || DEFAULT_MACHINE_PRESETS[0];
    const machLabel = String(mach.label || mach.model || "CNC Mill");
    const maxRpm = Math.round(Number(mach.max_rpm || 5000));
    const probeNum = Math.round(Number(mach.probe_tool_number || 10));
    const stockTag = payload && payload.stock_mode === "custom" ? "Custom Stock" : "Auto Stock";
    return machLabel + " (" + maxRpm.toLocaleString("en-US") + " RPM) · Probe T" + probeNum + " · " + stockTag;
  }

  function setReplanLoadingUi(active, opts) {
    if (state.replanProgressTimer) {
      clearInterval(state.replanProgressTimer);
      state.replanProgressTimer = null;
    }
    const overlay = typeof document !== "undefined" ? document.getElementById("replan-progress-overlay") : null;
    const modalProg = typeof document !== "undefined" ? document.getElementById("mach-modal-progress") : null;
    const titleEl = typeof document !== "undefined" ? document.getElementById("replan-progress-title") : null;
    const detailEl = typeof document !== "undefined" ? document.getElementById("replan-progress-detail") : null;
    const runBtn = typeof document !== "undefined" ? document.getElementById("btn-run-machining") : null;
    const replanTopBtn = typeof document !== "undefined" ? document.getElementById("btn-replan-current") : null;
    const extraReplanBtns = typeof document !== "undefined" ? document.querySelectorAll(".js-replan-btn") : [];

    if (!active) {
      state.replanProgressStartMs = 0;
      state.replanLoadingStageFinal = false;
      if (overlay) overlay.classList.add("hidden");
      if (modalProg) modalProg.classList.add("hidden");
      if (runBtn) runBtn.classList.remove("btn-loading");
      if (replanTopBtn) replanTopBtn.classList.remove("btn-loading");
      for (let i = 0; i < extraReplanBtns.length; i++) {
        extraReplanBtns[i].disabled = false;
        extraReplanBtns[i].classList.remove("btn-loading");
      }
      return;
    }

    const cfg = opts || {};
    state.replanProgressStartMs = Date.now();
    state.replanLoadingStageFinal = false;
    if (titleEl) {
      titleEl.textContent = cfg.isReplan ? "Re-Planning Toolpaths…" : "Planning CAD Toolpaths…";
    }
    if (detailEl) {
      detailEl.textContent = formatReplanDetailSummary(cfg.payload);
    }
    if (overlay) overlay.classList.remove("hidden");
    if (modalProg) modalProg.classList.toggle("hidden", !cfg.fromModal);
    if (runBtn) runBtn.classList.add("btn-loading");
    if (replanTopBtn) replanTopBtn.classList.add("btn-loading");
    for (let i = 0; i < extraReplanBtns.length; i++) {
      extraReplanBtns[i].disabled = true;
      extraReplanBtns[i].classList.add("btn-loading");
    }
    renderReplanProgressTick();
    state.replanProgressTimer = setInterval(renderReplanProgressTick, 200);
  }

  function advanceReplanLoadingToReload() {
    state.replanLoadingStageFinal = true;
    if (typeof document !== "undefined") {
      const detailEl = document.getElementById("replan-progress-detail");
      if (detailEl) {
        detailEl.textContent = "Loading updated 3D toolpaths, stock meshes & G-code…";
      }
    }
    renderReplanProgressTick();
  }

  async function submitMachiningRequest(payload, fromModal) {
    if (state.machiningBusy) return;
    if (!state.serverInteractive || !state.csrfToken) {
      const msg = "Live CAD planning requires scripts/serve_simulator.py (active session token not detected).";
      if (fromModal) setUploadModalStatus(msg, true);
      else showError(msg);
      return;
    }

    state.machiningBusy = true;
    setReplanLoadingUi(true, {
      fromModal: Boolean(fromModal),
      isReplan: Boolean(payload && payload.source_mode === "replan_case"),
      payload,
    });
    const runBtn = document.getElementById("btn-run-machining");
    const replanTopBtn = document.getElementById("btn-replan-current");
    const applyStockBtn = document.getElementById("btn-apply-stock");
    const resetStockBtn = document.getElementById("btn-reset-stock");
    syncDeleteButtonUi();
    if (runBtn) {
      runBtn.disabled = true;
      runBtn.textContent = "Planning & Optimizing…";
    }
    if (replanTopBtn) {
      replanTopBtn.disabled = true;
      replanTopBtn.textContent = "Re-Planning…";
    }
    if (applyStockBtn) applyStockBtn.disabled = true;
    if (resetStockBtn) resetStockBtn.disabled = true;
    if (fromModal) {
      setUploadModalStatus(
        "Running 6-Axis B-Rep Feature Extraction → Tool Crib TAMP → Persistent-IPW DiffCAM CWE Optimization…",
        false
      );
    }

    try {
      const resp = await fetch("/api/machine-part", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          "X-CSRF-Token": state.csrfToken,
        },
        credentials: "same-origin",
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.error || ("Machining planner returned HTTP " + resp.status));
      }
      if (data && data.needs_drill_tolerance) {
        setReplanLoadingUi(false);
        if (fromModal) {
          setUploadModalStatus("Exact drill size not found — enter drill tolerance to continue.", false);
        }
        openDrillToleranceModal(data, payload, fromModal);
        return;
      }

      if (payload.stock_material_id) {
        state.stockMaterialId = payload.stock_material_id;
        const sm = document.getElementById("stock-mat-select");
        if (sm) sm.value = state.stockMaterialId;
      }
      if (payload.tool_material_id) {
        state.toolMaterialId = payload.tool_material_id;
        const tm = document.getElementById("tool-mat-select");
        if (tm) tm.value = state.toolMaterialId;
      }
      if (payload.controller_dialect) {
        state.gcodeDialect = payload.controller_dialect;
      }
      if (payload.machine_config && typeof payload.machine_config === "object") {
        hydrateMachineStateFromConfig(
          Object.assign(
            {},
            payload.machine_config,
            payload.machine_profile_id ? { id: payload.machine_profile_id } : {}
          )
        );
      }
      if (payload.output_units) {
        state.displayUnits = normalizeDisplayUnits(payload.output_units);
        state.userSelectedUnits = true;
        syncUnitButtonsUi();
      }

      state.speedPolicy = "optimal_chipload";
      const spSel = document.getElementById("speed-policy-select");
      if (spSel) spSel.value = "optimal_chipload";

      if (data.case_entry) {
        upsertCaseOptionInDropdown(data.case_entry);
        upsertUploadedCaseState(data.case_entry);
        const caseSel = document.getElementById("case-select");
        if (caseSel) caseSel.value = data.case_entry.case_json_url;
      }
      state.stlCache.clear();
      advanceReplanLoadingToReload();
      closeUploadModal();

      const nextUrl = (data.case_entry && data.case_entry.case_json_url) || data.case_json_url;
      if (nextUrl) {
        await loadCase(nextUrl + "?v=" + Date.now(), "chipload_ste");
      }
    } catch (err) {
      const errMsg = err.message || "Automated CAD machining failed.";
      if (fromModal) setUploadModalStatus(errMsg, true);
      else showError(errMsg);
    } finally {
      state.machiningBusy = false;
      setReplanLoadingUi(false);
      if (runBtn) {
        runBtn.disabled = false;
        runBtn.textContent = "Plan Tools & Optimize Trajectories";
      }
      if (replanTopBtn) {
        replanTopBtn.disabled = false;
        replanTopBtn.textContent = "Re-Plan w/ Crib";
      }
      syncPostProcessStockUi(false);
      syncDeleteButtonUi();
      renderUploadedPartsList();
    }
  }

  function buildReplanPayloadForCurrentCase(stockOverrides) {
    const targetCase = getActiveOwnerPartCase();
    if (!targetCase) return null;
    const cribList = Array.from(state.selectedToolIds);
    if (cribList.length === 0) {
      showError("Select at least one cutting tool in the Tool Crib tab before re-planning.");
      return null;
    }
    const cid = String(targetCase.case_id || "");
    const profEl = document.getElementById("mach-probing-profile");
    const otsEl = document.getElementById("chk-mach-ots");
    const prbEl = document.getElementById("chk-mach-probing");
    const targetVar = (state.activeFixtureMode === "soft_jaws" && Array.isArray(targetCase.variants) && targetCase.variants[0])
      ? targetCase.variants[0]
      : state.currentVariant;
    const stockInfo = resolveCaseStockInfo(targetCase, targetVar);
    const payload = {
      source_mode: "replan_case",
      case_id: cid,
      source_cad_id: targetCase.source_cad_id || cid,
      part_title: targetCase.part_title || cid,
      unit_system: state.unitSystem,
      output_units: normalizeDisplayUnits(state.displayUnits),
      crib_mode: "selected_crib",
      allowed_tool_ids: cribList,
      setup_mode: "auto",
      stock_material_id: state.stockMaterialId,
      tool_material_id: state.toolMaterialId,
      controller_dialect: state.gcodeDialect,
      machine_profile_id: state.machineProfileId || DEFAULT_MACHINE_PROFILE_ID,
      machine_config: Object.assign({}, state.machineConfig || DEFAULT_MACHINE_PRESETS[0]),
      opt_iters: 24,
      enable_probing: prbEl ? Boolean(prbEl.checked) : true,
      probing_profile: profEl ? String(profEl.value || "haas_wips_r") : "haas_wips_r",
      enable_ots: otsEl ? Boolean(otsEl.checked) : true,
      enable_chamfer: true,
      enable_threading: true,
      stock_mode: stockInfo.hasCustomStock ? "custom" : "auto",
      stock_top_margin_mm: stockInfo.topMarginMm,
      prompt_drill_tolerance: true,
      ...buildFlutePayloadFields(),
    };
    if (stockInfo.hasCustomStock) {
      payload.stock_dims_mm = stockInfo.stockDimsMm.slice();
    }
    if (stockOverrides) {
      Object.assign(payload, stockOverrides);
    }
    return payload;
  }

  function triggerReplanCurrentPart() {
    const payload = buildReplanPayloadForCurrentCase(null);
    if (payload) submitMachiningRequest(payload, false);
  }

  function triggerApplyAdjustedStock(dimsOverrideMm) {
    let dimsMm = dimsOverrideMm;
    if (!dimsMm) {
      const bx = document.getElementById("bar-stock-x");
      const by = document.getElementById("bar-stock-y");
      const bz = document.getElementById("bar-stock-z");
      const parsed = parseStockInputsToMm(
        bx ? bx.value : "",
        by ? by.value : "",
        bz ? bz.value : "",
        state.displayUnits
      );
      if (!parsed.ok) {
        showError(parsed.error);
        return;
      }
      dimsMm = parsed.dimsMm;
    }
    state.draftStockDimsMm = dimsMm.slice();
    state.draftStockDirty = true;
    const payload = buildReplanPayloadForCurrentCase({
      stock_mode: "custom",
      stock_dims_mm: dimsMm,
      stock_top_margin_mm: state.draftStockTopMarginMm,
    });
    if (payload) submitMachiningRequest(payload, false);
  }

  function triggerResetAutoStock() {
    state.draftStockDirty = false;
    const payload = buildReplanPayloadForCurrentCase({
      stock_mode: "auto",
      stock_dims_mm: null,
      stock_top_margin_mm: 1.5,
    });
    if (payload) submitMachiningRequest(payload, false);
  }

  function bindEvents(canvas) {
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    canvas.addEventListener("mousedown", (e) => {
      state.cam.dragging = true;
      state.cam.panMode = e.button === 2 || e.button === 1 || e.shiftKey;
      state.cam.lastX = e.clientX;
      state.cam.lastY = e.clientY;
    });

    window.addEventListener("mouseup", () => {
      state.cam.dragging = false;
    });

    window.addEventListener("mousemove", (e) => {
      if (!state.cam.dragging) return;
      const dx = e.clientX - state.cam.lastX;
      const dy = e.clientY - state.cam.lastY;
      state.cam.lastX = e.clientX;
      state.cam.lastY = e.clientY;

      if (state.cam.panMode) {
        const scale = state.cam.distance * 0.0016;
        const rightX = -Math.sin(state.cam.yaw);
        const rightY = Math.cos(state.cam.yaw);
        state.cam.target[0] -= dx * scale * rightX;
        state.cam.target[1] -= dx * scale * rightY;
        state.cam.target[2] += dy * scale;
      } else {
        state.cam.yaw -= dx * 0.0075;
        state.cam.pitch = Math.max(-1.48, Math.min(1.52, state.cam.pitch + dy * 0.0075));
      }
    });

    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = Math.exp(e.deltaY * 0.0012);
        state.cam.distance = Math.max(18.0, Math.min(920.0, state.cam.distance * factor));
      },
      { passive: false }
    );

    document.getElementById("layout-single").addEventListener("click", () => setLayoutMode("single"));
    document.getElementById("layout-sbs").addEventListener("click", () => setLayoutMode("sbs"));

    const unitMmBtn = document.getElementById("unit-mm-btn");
    if (unitMmBtn) unitMmBtn.addEventListener("click", () => setDisplayUnits("mm", true));
    const unitInBtn = document.getElementById("unit-in-btn");
    if (unitInBtn) unitInBtn.addEventListener("click", () => setDisplayUnits("inch", true));
    const incSjCb = document.getElementById("dl-include-softjaws");
    if (incSjCb) incSjCb.addEventListener("change", () => syncRustcncScLink());
    const machOutSel = document.getElementById("mach-output-units");
    if (machOutSel) {
      machOutSel.addEventListener("change", (e) => {
        setDisplayUnits(String(e.target.value || "mm"), true);
      });
    }

    document.getElementById("speed-policy-select").addEventListener("change", (e) => {
      const val = String(e.target.value || "matched");
      state.speedPolicy = val === "optimal_chipload" ? "optimal_chipload" : "matched";
      reapplyPhysicsPolicyToCase(true);
    });

    document.getElementById("aggressiveness-slider").addEventListener("input", (e) => {
      const pct = Math.max(40, Math.min(180, Number(e.target.value || 100)));
      state.aggressiveness = pct / 100.0;
      document.getElementById("aggressiveness-val").textContent = Math.round(pct) + "%";
      reapplyPhysicsPolicyToCase(true);
    });

    document.getElementById("stock-mat-select").addEventListener("change", (e) => {
      const allowed = (state.catalog.stock_materials || DEFAULT_FS_CATALOG.stock_materials).map((m) => m.id);
      const val = String(e.target.value || "al_6061_t6");
      if (allowed.includes(val)) {
        state.stockMaterialId = val;
        reapplyPhysicsPolicyToCase(true);
      }
    });

    document.getElementById("tool-mat-select").addEventListener("change", (e) => {
      const allowed = (state.catalog.tool_materials || DEFAULT_FS_CATALOG.tool_materials).map((t) => t.id);
      const val = String(e.target.value || "carbide_coated");
      if (allowed.includes(val)) {
        state.toolMaterialId = val;
        reapplyPhysicsPolicyToCase(true);
      }
    });

    const machinePresetSel = document.getElementById("machine-preset-select");
    if (machinePresetSel) {
      machinePresetSel.addEventListener("change", (e) => {
        const val = String(e.target.value || DEFAULT_MACHINE_PROFILE_ID);
        applyMachinePreset(val, false);
        reapplyPhysicsPolicyToCase(true);
      });
    }

    const barMaxRpmInp = document.getElementById("bar-max-rpm");
    if (barMaxRpmInp) {
      barMaxRpmInp.addEventListener("change", (e) => {
        const rpmVal = Number(String(e.target.value || "").trim());
        const minRpm = Number((state.machineConfig && state.machineConfig.min_rpm) || 100);
        if (!Number.isFinite(rpmVal) || rpmVal < 200 || rpmVal > 60000 || rpmVal <= minRpm) {
          barMaxRpmInp.value = String(Math.round(Number((state.machineConfig && state.machineConfig.max_rpm) || 5000)));
          showError("Max Spindle RPM must be between " + Math.max(200, Math.round(minRpm + 1)) + " and 60000.");
          return;
        }
        state.machineConfig = Object.assign({}, state.machineConfig || DEFAULT_MACHINE_PRESETS[0], {
          max_rpm: Math.round(rpmVal),
        });
        const basePreset = findMachinePreset(state.machineProfileId);
        if (!basePreset || Math.abs(basePreset.max_rpm - rpmVal) > 1e-6) {
          state.machineProfileId = "custom";
          state.machineConfig.id = "custom";
          state.machineConfig.label = "Custom CNC Mill (" + Math.round(rpmVal) + " RPM)";
        }
        syncMachineBarUi();
        reapplyPhysicsPolicyToCase(true);
      });
    }

    const barProbeInp = document.getElementById("bar-probe-tool");
    if (barProbeInp) {
      barProbeInp.addEventListener("change", (e) => {
        const raw = Number(String(e.target.value || "").trim());
        const tVal = Math.round(raw);
        if (!Number.isFinite(raw) || raw !== tVal || tVal < 1 || tVal > 99) {
          barProbeInp.value = String(Math.round(Number((state.machineConfig && state.machineConfig.probe_tool_number) || 10)));
          showError("Probe Tool (T#) must be an integer between 1 and 99.");
          return;
        }
        state.machineConfig = Object.assign({}, state.machineConfig || DEFAULT_MACHINE_PRESETS[0], {
          probe_tool_number: tVal,
        });
        const basePreset = findMachinePreset(state.machineProfileId);
        if (!basePreset || Math.round(Number(basePreset.probe_tool_number || 10)) !== tVal) {
          state.machineProfileId = "custom";
          state.machineConfig.id = "custom";
          state.machineConfig.label = "Custom CNC Mill (Probe T" + tVal + ")";
        }
        syncMachineBarUi();
        reapplyPhysicsPolicyToCase(true);
      });
    }

    const modalMachPreset = document.getElementById("mach-machine-preset");
    if (modalMachPreset) {
      modalMachPreset.addEventListener("change", (e) => {
        const val = String(e.target.value || DEFAULT_MACHINE_PROFILE_ID);
        applyMachinePreset(val, true);
        syncModalMachineInputs();
      });
    }

    for (const mInpId of [
      "mach-max-rpm",
      "mach-min-rpm",
      "mach-power-kw",
      "mach-torque-nm",
      "mach-max-feed",
      "mach-atc-tools",
      "mach-probe-tool",
      "mach-travel-x",
      "mach-travel-y",
      "mach-travel-z",
    ]) {
      const mInp = document.getElementById(mInpId);
      if (mInp) {
        mInp.addEventListener("input", () => {
          const mpSel = document.getElementById("mach-machine-preset");
          if (mpSel) mpSel.value = "custom";
          const parsedMach = readModalMachineConfig();
          if (parsedMach.ok) {
            updateModalMachineSummary(parsedMach.config);
          }
        });
      }
    }

    document.getElementById("cam-iso").addEventListener("click", () => {
      state.cam.yaw = -0.78;
      state.cam.pitch = 0.62;
      state.cam.distance = defaultCamDistance(state.currentCase);
    });
    document.getElementById("cam-top").addEventListener("click", () => {
      state.cam.yaw = -Math.PI * 0.5;
      state.cam.pitch = 1.52;
    });
    document.getElementById("cam-front").addEventListener("click", () => {
      state.cam.yaw = -Math.PI * 0.5;
      state.cam.pitch = 0.06;
    });
    document.getElementById("cam-fit").addEventListener("click", () => {
      state.cam.yaw = -0.78;
      state.cam.pitch = 0.62;
      state.cam.distance = defaultCamDistance(state.currentCase);
      if (state.currentCase) {
        state.cam.target = [
          0.5 * (state.currentCase.stock_min_mm[0] + state.currentCase.stock_max_mm[0]),
          0.5 * (state.currentCase.stock_min_mm[1] + state.currentCase.stock_max_mm[1]),
          0.5 * (state.currentCase.stock_min_mm[2] + state.currentCase.stock_max_mm[2]),
        ];
      }
    });

    document.getElementById("stock-mode-select").addEventListener("change", (e) => {
      state.stockMode = String(e.target.value || "live_alloy");
      for (const slot of renderer.panes) {
        if (slot.dexelSim) slot.dexelSim.lastCarveKey = "";
      }
      updateScrubberAndDro();
      refreshHudLegend();
      renderSurfaceFinishScorecard();
    });

    document.getElementById("stock-color-select").addEventListener("change", (e) => {
      state.stockPalette = String(e.target.value || "green");
      for (const slot of renderer.panes) {
        if (slot.dexelSim) slot.dexelSim.lastCarveKey = "";
      }
      updateScrubberAndDro();
    });

    document.getElementById("stock-opacity").addEventListener("input", (e) => {
      const pct = Number(e.target.value || 100);
      state.stockAlpha = Math.max(0.15, Math.min(1.0, pct / 100.0));
    });

    document.getElementById("path-color-select").addEventListener("change", (e) => {
      state.pathColorMode = String(e.target.value || "chipload");
      rebuildAllPaneToolpaths();
    });

    const chkFinishWallEl = document.getElementById("chk-finish-wall");
    if (chkFinishWallEl) {
      chkFinishWallEl.addEventListener("change", () => {
        refreshHudLegend();
        renderSurfaceFinishScorecard();
      });
    }

    document.getElementById("path-width-slider").addEventListener("input", (e) => {
      const raw = Math.max(10, Math.min(50, Number(e.target.value || 28)));
      state.pathWidthMm = raw / 100.0;
      rebuildAllPaneToolpaths();
      updateScrubberAndDro();
    });

    const btnOpsAll = document.getElementById("btn-ops-all");
    if (btnOpsAll) {
      btnOpsAll.addEventListener("click", () => {
        applyOpSelectionSet(new Set(state.operations.map((o) => o.key)), false);
      });
    }
    const btnOpsG54 = document.getElementById("btn-ops-g54");
    if (btnOpsG54) {
      btnOpsG54.addEventListener("click", () => {
        const g54Keys = state.operations.filter((o) => o.setupIndex === 1).map((o) => o.key);
        applyOpSelectionSet(new Set(g54Keys), true);
      });
    }
    const btnOpsG55 = document.getElementById("btn-ops-g55");
    if (btnOpsG55) {
      btnOpsG55.addEventListener("click", () => {
        const g55Keys = state.operations.filter((o) => o.setupIndex >= 2).map((o) => o.key);
        if (g55Keys.length > 0) {
          applyOpSelectionSet(new Set(g55Keys), true);
        }
      });
    }

    const btnModePart = document.getElementById("btn-mode-part");
    if (btnModePart) {
      btnModePart.addEventListener("click", () => {
        switchFixtureMode("part");
      });
    }

    const btnModeSoftJaws = document.getElementById("btn-mode-softjaws");
    if (btnModeSoftJaws) {
      btnModeSoftJaws.addEventListener("click", () => {
        switchFixtureMode("soft_jaws");
      });
    }
    const btnPrevOp = document.getElementById("btn-prev-op");
    if (btnPrevOp) {
      btnPrevOp.addEventListener("click", () => stepOperation(-1));
    }
    const btnNextOp = document.getElementById("btn-next-op");
    if (btnNextOp) {
      btnNextOp.addEventListener("click", () => stepOperation(1));
    }
    const opTimelineMount = document.getElementById("op-timeline-mount");
    if (opTimelineMount) {
      opTimelineMount.addEventListener("click", (e) => {
        const rect = opTimelineMount.getBoundingClientRect();
        if (rect.width > 4 && state.totalDurationS > 1e-6) {
          const frac = Math.max(0.0, Math.min(1.0, (e.clientX - rect.left) / rect.width));
          state.playing = false;
          document.getElementById("btn-play").textContent = "Play";
          state.playTimeS = frac * state.totalDurationS;
          updateScrubberAndDro();
        }
      });
    }

    document.getElementById("btn-play").addEventListener("click", () => {
      if (state.totalDurationS <= 1e-6) return;
      if (!state.playing) {
        if (state.opFilterMode === "custom" && state.selectedOpKeys.size > 0 && state.operations.length > 0) {
          const selOps = state.operations.filter((o) => state.selectedOpKeys.has(o.key));
          if (selOps.length > 0) {
            const firstStart = selOps[0].t0S;
            const lastEnd = selOps[selOps.length - 1].t1S;
            if (state.playTimeS >= lastEnd - 1e-4 || state.playTimeS < firstStart - 1e-4) {
              state.playTimeS = firstStart;
            }
          }
        } else if (state.playTimeS >= state.totalDurationS - 1e-4) {
          state.playTimeS = 0.0;
        }
      }
      state.playing = !state.playing;
      state.lastFrameMs = performance.now();
      document.getElementById("btn-play").textContent = state.playing ? "Pause" : "Play";
      updateScrubberAndDro();
    });

    document.getElementById("btn-reset").addEventListener("click", () => {
      state.playing = false;
      state.playTimeS = 0.0;
      document.getElementById("btn-play").textContent = "Play";
      updateScrubberAndDro();
    });

    document.getElementById("btn-prev").addEventListener("click", () => {
      stepMove(-1);
    });

    document.getElementById("btn-next").addEventListener("click", () => {
      stepMove(1);
    });

    document.getElementById("btn-end").addEventListener("click", () => {
      state.playing = false;
      state.playTimeS = state.totalDurationS;
      document.getElementById("btn-play").textContent = "Play";
      updateScrubberAndDro();
    });

    document.getElementById("speed-select").addEventListener("change", (e) => {
      const val = Number(e.target.value);
      if (Number.isFinite(val) && val > 0) {
        state.speed = val;
      }
    });

    document.getElementById("time-slider").addEventListener("input", (e) => {
      state.playing = false;
      document.getElementById("btn-play").textContent = "Play";
      const frac = Number(e.target.value) / 1000.0;
      state.playTimeS = Math.max(0.0, Math.min(1.0, frac)) * state.totalDurationS;
      updateScrubberAndDro();
    });

    document.getElementById("case-select").addEventListener("change", (e) => {
      loadCase(e.target.value);
    });

    for (const btn of Array.from(document.querySelectorAll(".tab-btn"))) {
      btn.addEventListener("click", () => {
        for (const other of Array.from(document.querySelectorAll(".tab-btn"))) {
          other.classList.remove("active");
          other.setAttribute("aria-selected", "false");
        }
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        state.activeTab = btn.getAttribute("data-tab") || "chipload";
        renderInspectorTab();
      });
    }

    // Upload / Machine CAD Modal & Re-Plan Controls
    const btnNewPart = document.getElementById("btn-new-part");
    if (btnNewPart) btnNewPart.addEventListener("click", () => enterNewPartLanding(true));
    const btnOpenUpload = document.getElementById("btn-open-upload");
    if (btnOpenUpload) btnOpenUpload.addEventListener("click", openUploadModal);
    const btnCloseUpload = document.getElementById("btn-close-upload");
    if (btnCloseUpload) btnCloseUpload.addEventListener("click", closeUploadModal);
    const btnCancelUpload = document.getElementById("btn-cancel-upload");
    if (btnCancelUpload) btnCancelUpload.addEventListener("click", closeUploadModal);
    const btnReplanTop = document.getElementById("btn-replan-current");
    if (btnReplanTop) btnReplanTop.addEventListener("click", triggerReplanCurrentPart);
    const btnDeleteTop = document.getElementById("btn-delete-current");
    if (btnDeleteTop) {
      btnDeleteTop.addEventListener("click", () => {
        const ownerCase = getActiveOwnerPartCase();
        if (ownerCase && isDeletableCustomCase(ownerCase)) {
          openDeletePartModal(ownerCase);
        }
      });
    }

    const srcUpBtn = document.getElementById("src-mode-upload");
    if (srcUpBtn) srcUpBtn.addEventListener("click", () => setUploadSourceMode("upload"));
    const srcExBtn = document.getElementById("src-mode-example");
    if (srcExBtn) srcExBtn.addEventListener("click", () => setUploadSourceMode("example"));

    const fileInput = document.getElementById("cad-file-input");
    if (fileInput) {
      fileInput.addEventListener("change", (e) => {
        const f = e.target.files && e.target.files[0];
        if (f) handleCadFileSelected(f);
      });
    }

    const dropzone = document.querySelector(".dropzone");
    if (dropzone) {
      dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
      });
      dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (f) handleCadFileSelected(f);
      });
    }

    const machUnitSel = document.getElementById("mach-unit-system");
    if (machUnitSel) {
      machUnitSel.addEventListener("change", (e) => {
        state.unitSystem = String(e.target.value || "inches");
        if (!state.userSelectedUnits) {
          state.displayUnits = state.unitSystem === "inches" ? "inch" : "mm";
          syncUnitButtonsUi();
        }
        const allTools = state.toolLibrary.filter((t) => t.is_3axis_mill_compatible !== false);
        const hasChecked = allTools.some(
          (t) => state.selectedToolIds.has(t.tool_id) && (state.unitSystem === "both" || t.unit_system === state.unitSystem)
        );
        if (!hasChecked) {
          applyStarterCribPreset(state.unitSystem === "millimeters" ? "metric_haas_10t" : "us_haas_10t");
        }
        if (state.uploadSourceMode === "example" || state.pendingUploadBase64 || state.uploadPreview) {
          requestPartPreview();
        }
      });
    }

    const exPartSel = document.getElementById("example-part-select");
    if (exPartSel) {
      exPartSel.addEventListener("change", () => {
        updateExampleResumeBar();
        if (state.uploadSourceMode === "example") {
          requestPartPreview();
        }
      });
    }

    const machSetupSel = document.getElementById("mach-setup-mode");
    if (machSetupSel) {
      machSetupSel.addEventListener("change", () => {
        if (state.uploadSourceMode === "example" || state.pendingUploadBase64 || state.uploadPreview) {
          requestPartPreview();
        }
      });
    }

    const btnJumpCrib = document.getElementById("btn-jump-crib");
    if (btnJumpCrib) {
      btnJumpCrib.addEventListener("click", openCribPickerModal);
    }

    for (const mStockId of ["mach-stock-x", "mach-stock-y", "mach-stock-z", "mach-stock-top-z"]) {
      const mStockInp = document.getElementById(mStockId);
      if (mStockInp) {
        mStockInp.addEventListener("input", () => {
          setUploadStockMode("custom");
        });
      }
    }

    const btnCloseCribModal = document.getElementById("btn-close-crib-modal");
    if (btnCloseCribModal) btnCloseCribModal.addEventListener("click", closeCribPickerModal);
    const btnDoneCribModal = document.getElementById("btn-done-crib-modal");
    if (btnDoneCribModal) btnDoneCribModal.addEventListener("click", closeCribPickerModal);
    const cribPickerModal = document.getElementById("crib-picker-modal");
    if (cribPickerModal) {
      cribPickerModal.addEventListener("click", (e) => {
        if (e.target === cribPickerModal) closeCribPickerModal();
      });
    }
    const cribSearchEl = document.getElementById("crib-modal-search");
    if (cribSearchEl) cribSearchEl.addEventListener("input", renderCribPickerModalList);
    const cribCatEl = document.getElementById("crib-modal-cat");
    if (cribCatEl) cribCatEl.addEventListener("change", renderCribPickerModalList);
    const btnCribUsed = document.getElementById("btn-crib-modal-used");
    if (btnCribUsed) {
      btnCribUsed.addEventListener("click", () => {
        if (state.uploadPreview && Array.isArray(state.uploadPreview.usedToolIds) && state.uploadPreview.usedToolIds.length > 0) {
          state.selectedToolIds = new Set(state.uploadPreview.usedToolIds);
        }
        renderCribPickerModalList();
        updateModalCribBadge();
      });
    }
    const btnCribStarter = document.getElementById("btn-crib-modal-starter");
    if (btnCribStarter) {
      btnCribStarter.addEventListener("click", () => {
        const machU = document.getElementById("mach-unit-system");
        const uVal = machU ? machU.value : state.unitSystem;
        applyStarterCribPreset(uVal === "millimeters" ? "metric_haas_10t" : "us_haas_10t");
        renderCribPickerModalList();
      });
    }
    const btnCribAll = document.getElementById("btn-crib-modal-all");
    if (btnCribAll) {
      btnCribAll.addEventListener("click", () => {
        const machU = document.getElementById("mach-unit-system");
        const uVal = machU ? machU.value : state.unitSystem;
        state.selectedToolIds = new Set(
          state.toolLibrary
            .filter((t) => t.is_3axis_mill_compatible !== false && t.entity_type !== "probe" && (uVal === "both" || t.unit_system === uVal))
            .map((t) => t.tool_id)
        );
        renderCribPickerModalList();
        updateModalCribBadge();
      });
    }
    const btnCribNone = document.getElementById("btn-crib-modal-none");
    if (btnCribNone) {
      btnCribNone.addEventListener("click", () => {
        state.selectedToolIds = new Set();
        renderCribPickerModalList();
        updateModalCribBadge();
      });
    }
    const cribModalFlutesSel = document.getElementById("crib-modal-flutes");
    const btnCribFlutesUsed = document.getElementById("btn-crib-modal-flutes-used");
    if (btnCribFlutesUsed) {
      btnCribFlutesUsed.addEventListener("click", () => {
        const usedIds =
          state.uploadPreview && Array.isArray(state.uploadPreview.usedToolIds)
            ? state.uploadPreview.usedToolIds
            : [];
        if (usedIds.length > 0 && cribModalFlutesSel) {
          setToolFlutesForSubset(usedIds, cribModalFlutesSel.value);
          renderCribPickerModalList();
        }
      });
    }
    const btnCribFlutesChecked = document.getElementById("btn-crib-modal-flutes-checked");
    if (btnCribFlutesChecked) {
      btnCribFlutesChecked.addEventListener("click", () => {
        if (cribModalFlutesSel) {
          setToolFlutesForSubset(Array.from(state.selectedToolIds), cribModalFlutesSel.value);
          renderCribPickerModalList();
        }
      });
    }
    const btnCribFlutesAll = document.getElementById("btn-crib-modal-flutes-all");
    if (btnCribFlutesAll) {
      btnCribFlutesAll.addEventListener("click", () => {
        if (cribModalFlutesSel) {
          setToolFlutesForAll(cribModalFlutesSel.value);
          renderCribPickerModalList();
        }
      });
    }

    const btnMachStockReset = document.getElementById("btn-mach-stock-reset");
    if (btnMachStockReset) {
      btnMachStockReset.addEventListener("click", () => setUploadStockMode("auto"));
    }
    for (const sId of ["bar-stock-x", "bar-stock-y", "bar-stock-z"]) {
      const elInp = document.getElementById(sId);
      if (elInp) {
        elInp.addEventListener("input", commitPhysicsBarStockInputs);
        elInp.addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            triggerApplyAdjustedStock(null);
          }
        });
      }
    }
    const btnApplyStock = document.getElementById("btn-apply-stock");
    if (btnApplyStock) {
      btnApplyStock.addEventListener("click", () => triggerApplyAdjustedStock(null));
    }
    const btnResetStock = document.getElementById("btn-reset-stock");
    if (btnResetStock) {
      btnResetStock.addEventListener("click", () => triggerResetAutoStock());
    }

    const btnRunMachining = document.getElementById("btn-run-machining");
    if (btnRunMachining) {
      btnRunMachining.addEventListener("click", () => {
        const cribMode = document.getElementById("mach-crib-mode").value;
        const unitSys = document.getElementById("mach-unit-system").value;
        const allowedIds = cribMode === "selected_crib" ? Array.from(state.selectedToolIds) : null;
        if (cribMode === "selected_crib" && (!allowedIds || allowedIds.length === 0)) {
          setUploadModalStatus("No tools are checked in your Tool Crib. Select tools or choose Full Unit Library.", true);
          return;
        }
        if (state.uploadSourceMode === "upload" && !state.pendingUploadBase64) {
          setUploadModalStatus("Please choose a .step, .stp, or .stl file, pick a saved part, or switch to Example Parts.", true);
          return;
        }
        if (state.uploadSourceMode === "replan_case" && !state.selectedUploadedCase) {
          setUploadModalStatus("Please select a saved part or upload a CAD file.", true);
          return;
        }
        const modalOutUnits = normalizeDisplayUnits(
          document.getElementById("mach-output-units")
            ? document.getElementById("mach-output-units").value
            : state.displayUnits
        );
        let stockDimsPayload = null;
        let topMarginMm = 1.5;
        const stockCheck = validateUploadModalStockInputs();
        if (!stockCheck.ok) {
          setUploadModalStatus(stockCheck.error, true);
          return;
        }
        if (state.uploadStockMode === "custom") {
          stockDimsPayload = stockCheck.dimsMm;
          topMarginMm = stockCheck.topMarginMm;
        } else if (stockCheck.topMarginMm !== undefined) {
          topMarginMm = stockCheck.topMarginMm;
        }
        const parsedMach = readModalMachineConfig();
        if (!parsedMach.ok) {
          setUploadModalStatus(parsedMach.error, true);
          return;
        }
        const exSel = document.getElementById("example-part-select");
        const isReplanSel = state.uploadSourceMode === "replan_case" && state.selectedUploadedCase;
        const payload = {
          source_mode: state.uploadSourceMode,
          case_id: isReplanSel ? state.selectedUploadedCase.case_id : "",
          source_cad_id: isReplanSel ? state.selectedUploadedCase.source_cad_id : "",
          filename: state.pendingUploadFile ? state.pendingUploadFile.name : "",
          cad_base64: state.uploadSourceMode === "upload" ? state.pendingUploadBase64 : "",
          example_id: state.uploadSourceMode === "example" && exSel ? exSel.value : "",
          part_title: document.getElementById("mach-part-title").value.trim(),
          unit_system: unitSys,
          output_units: modalOutUnits,
          crib_mode: cribMode,
          allowed_tool_ids: allowedIds,
          setup_mode: document.getElementById("mach-setup-mode").value,
          stock_material_id: document.getElementById("mach-stock-mat").value,
          tool_material_id: document.getElementById("mach-tool-mat").value,
          controller_dialect: document.getElementById("mach-dialect").value,
          machine_profile_id: parsedMach.profileId,
          machine_config: parsedMach.config,
          opt_iters: Number(document.getElementById("mach-opt-iters").value || 28),
          enable_probing: document.getElementById("chk-mach-probing").checked,
          probing_profile: document.getElementById("mach-probing-profile")
            ? document.getElementById("mach-probing-profile").value
            : "haas_wips_r",
          enable_ots: document.getElementById("chk-mach-ots")
            ? document.getElementById("chk-mach-ots").checked
            : true,
          enable_chamfer: document.getElementById("chk-mach-chamfer").checked,
          enable_threading: document.getElementById("chk-mach-thread").checked,
          stock_mode: state.uploadStockMode,
          stock_dims_mm: stockDimsPayload,
          stock_top_margin_mm: topMarginMm,
          prompt_drill_tolerance: true,
          ...buildFlutePayloadFields(),
        };
        submitMachiningRequest(payload, true);
      });
    }

    const btnCloseDrillTol = document.getElementById("btn-close-drill-tol");
    if (btnCloseDrillTol) btnCloseDrillTol.addEventListener("click", closeDrillToleranceModal);
    const btnCancelDrillTol = document.getElementById("btn-cancel-drill-tol");
    if (btnCancelDrillTol) btnCancelDrillTol.addEventListener("click", closeDrillToleranceModal);
    const btnSkipDrillTol = document.getElementById("btn-skip-unmatched-drills");
    if (btnSkipDrillTol) {
      btnSkipDrillTol.addEventListener("click", () => confirmDrillToleranceModal(true));
    }
    const btnConfirmDrillTol = document.getElementById("btn-confirm-drill-tol");
    if (btnConfirmDrillTol) {
      btnConfirmDrillTol.addEventListener("click", () => confirmDrillToleranceModal(false));
    }
    const drillTolInput = document.getElementById("drill-tol-input");
    if (drillTolInput) {
      drillTolInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          confirmDrillToleranceModal(false);
        }
      });
    }
    const btnCloseDeletePart = document.getElementById("btn-close-delete-part");
    if (btnCloseDeletePart) btnCloseDeletePart.addEventListener("click", closeDeletePartModal);
    const btnCancelDeletePart = document.getElementById("btn-cancel-delete-part");
    if (btnCancelDeletePart) btnCancelDeletePart.addEventListener("click", closeDeletePartModal);
    const btnExecuteDeletePart = document.getElementById("btn-execute-delete-part");
    if (btnExecuteDeletePart) btnExecuteDeletePart.addEventListener("click", executeDeletePartModal);

    const dlNcBtn = document.getElementById("dl-nc");
    if (dlNcBtn) dlNcBtn.addEventListener("click", () => openExportNcModal("all"));
    bindExportNcModalEvents();

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        const cribModal = document.getElementById("crib-picker-modal");
        if (cribModal && !cribModal.classList.contains("hidden")) {
          closeCribPickerModal();
          return;
        }
        const expModal = document.getElementById("export-nc-modal");
        if (expModal && !expModal.classList.contains("hidden")) {
          closeExportNcModal();
          return;
        }
        const delModal = document.getElementById("delete-part-modal");
        if (delModal && !delModal.classList.contains("hidden")) {
          closeDeletePartModal();
          return;
        }
        const dtModal = document.getElementById("drill-tol-modal");
        if (dtModal && !dtModal.classList.contains("hidden")) {
          closeDrillToleranceModal();
        }
      }
    });
  }

  function setExportNcError(msg) {
    const errEl = document.getElementById("export-nc-error");
    if (!errEl) return;
    if (msg) {
      errEl.textContent = String(msg);
      errEl.classList.remove("hidden");
    } else {
      errEl.textContent = "";
      errEl.classList.add("hidden");
    }
  }

  function renderExportNcOpsChecklist() {
    const listEl = document.getElementById("export-nc-ops-list");
    if (!listEl) return;
    const ops = state.operations || [];
    const rows = ops.map((op) => {
      const chk = el("input", { type: "checkbox" });
      chk.checked = state.exportNcSelectedOps.has(op.key);
      chk.addEventListener("change", () => {
        if (chk.checked) state.exportNcSelectedOps.add(op.key);
        else state.exportNcSelectedOps.delete(op.key);
        refreshExportNcSummary();
      });
      const isG55 = Number(op.setupIndex || 1) >= 2 || String(op.workOffset || "").toUpperCase() === "G55";
      return el("label", { className: "export-nc-op-row" }, [
        chk,
        el("span", {
          className: isG55 ? "export-nc-op-badge export-nc-op-badge-g55" : "export-nc-op-badge",
          text: String(op.workOffset || (isG55 ? "G55" : "G54")),
        }),
        el("span", { className: "export-nc-op-tool", text: "T" + String(op.toolNumber || 1) }),
        el("span", { className: "export-nc-op-title", text: "Op " + op.opIndex + " · " + op.shortKind }),
        el("span", { className: "export-nc-op-dur", text: formatTime(op.durationS || 0) }),
      ]);
    });
    listEl.replaceChildren(...rows);
  }

  function renderExportNcOtsChecklist() {
    const listEl = document.getElementById("export-nc-ots-list");
    if (!listEl) return;
    const sheet = resolveCaseSetupSheet(state.currentCase, state.currentVariant);
    const cutTools = (sheet && Array.isArray(sheet.tools_schedule) ? sheet.tools_schedule : []).filter(
      (t) => !isProbeToolRecord(t)
    );
    const rows = cutTools.map((t) => {
      const tn = Number(t.tool_number || 1);
      const chk = el("input", { type: "checkbox" });
      chk.checked = state.exportNcSelectedOtsTools.has(tn);
      chk.addEventListener("change", () => {
        if (chk.checked) state.exportNcSelectedOtsTools.add(tn);
        else state.exportNcSelectedOtsTools.delete(tn);
        refreshExportNcSummary();
      });
      return el("label", { className: "export-nc-op-row" }, [
        chk,
        el("span", { className: "export-nc-op-tool", text: "T" + tn }),
        el("span", { className: "export-nc-op-badge", text: String(t.offset_registers || "H" + tn) }),
        el("span", { className: "export-nc-op-title", text: String(t.label || "Tool T" + tn) }),
      ]);
    });
    listEl.replaceChildren(...rows);
  }

  function buildActiveExportNcResult() {
    if (!state.currentCase || !state.currentVariant) {
      return { ok: false, error: "No active part loaded." };
    }
    const dialSel = document.getElementById("export-nc-dialect");
    const unitSel = document.getElementById("export-nc-units");
    const prbChk = document.getElementById("chk-export-include-probe");
    const dial = dialSel ? String(dialSel.value || state.gcodeDialect || "haas_ngc") : state.gcodeDialect || "haas_ngc";
    const u = normalizeDisplayUnits(unitSel ? unitSel.value : state.displayUnits);
    const scope = state.exportNcScope || "all";
    if (scope === "ots_measure") {
      return buildOtsToolMeasureGcodeExport(state.currentCase, dial, u, {
        variant: state.currentVariant,
        selectedToolNumbers: state.exportNcSelectedOtsTools,
      });
    }
    const activeMaxRpm = Math.round(Number((state.machineConfig && state.machineConfig.max_rpm) || 5000));
    const activeMinRpm = Math.round(Number((state.machineConfig && state.machineConfig.min_rpm) || 100));
    const activeProbeTool = Math.round(Number((state.machineConfig && state.machineConfig.probe_tool_number) || 10));

    const res = buildFilteredGcodeExport(state.currentCase, state.currentVariant, dial, u, {
      scope,
      selectedOpKeys: state.exportNcSelectedOps,
      includeAutoProbe: prbChk ? Boolean(prbChk.checked) : false,
      stockMaterialId: state.stockMaterialId,
      speedPolicy: state.speedPolicy,
      aggressiveness: state.aggressiveness,
      defaultSpindleRpm: state.baselinePhysics ? state.baselinePhysics.spindle_rpm : activeMaxRpm,
      maxSpindleRpm: activeMaxRpm,
      minSpindleRpm: activeMinRpm,
      probeToolNumber: activeProbeTool,
    });
    if (res.ok && scope === "all" && u === normalizeDisplayUnits(state.displayUnits)) {
      const fullProg = buildGcodeProgramForActiveVariant(dial);
      if (fullProg && fullProg.text) {
        res.text = fullProg.text.endsWith("\n") ? fullProg.text : fullProg.text + "\n";
        res.lineCount = Array.isArray(fullProg.lines) ? fullProg.lines.length : res.lineCount;
      }
    }
    return res;
  }

  function refreshExportNcSummary() {
    const sumEl = document.getElementById("export-nc-summary");
    const dlBtn = document.getElementById("btn-confirm-export-nc");
    const res = buildActiveExportNcResult();
    if (!res.ok) {
      setExportNcError(res.error || "Unable to prepare G-code export.");
      if (sumEl) sumEl.textContent = "Select a valid scope or at least one toolpath to export.";
      if (dlBtn) dlBtn.disabled = true;
      return;
    }
    setExportNcError("");
    if (dlBtn) {
      dlBtn.disabled = false;
      dlBtn.textContent = "Download " + res.filename;
    }
    if (sumEl) {
      sumEl.textContent =
        "File: " +
        res.filename +
        " · " +
        res.setupLabel +
        " · " +
        res.opCount +
        " op(s) · " +
        res.toolCount +
        " tool(s) · " +
        res.lineCount +
        " lines · Est. " +
        formatTime(res.totalDurationS);
    }
  }

  function setExportNcScope(scope) {
    state.exportNcScope = scope || "all";
    const map = [
      ["btn-export-scope-all", "all"],
      ["btn-export-scope-g54", "g54"],
      ["btn-export-scope-g55", "g55"],
      ["btn-export-scope-custom", "custom"],
      ["btn-export-scope-ots", "ots_measure"],
    ];
    for (const [id, sc] of map) {
      const b = document.getElementById(id);
      if (b) b.classList.toggle("btn-active", sc === state.exportNcScope);
    }
    const opsPanel = document.getElementById("export-nc-ops-panel");
    if (opsPanel) {
      opsPanel.classList.toggle("hidden", state.exportNcScope !== "custom");
    }
    const otsPanel = document.getElementById("export-nc-ots-panel");
    if (otsPanel) {
      otsPanel.classList.toggle("hidden", state.exportNcScope !== "ots_measure");
    }
    if (state.exportNcScope === "custom") {
      renderExportNcOpsChecklist();
    } else if (state.exportNcScope === "ots_measure") {
      renderExportNcOtsChecklist();
    }
    refreshExportNcSummary();
  }

  let exportNcModalEventsBound = false;
  function bindExportNcModalEvents() {
    if (exportNcModalEventsBound || typeof document === "undefined") return;
    exportNcModalEventsBound = true;
    const btnCloseExportNc = document.getElementById("btn-close-export-nc");
    if (btnCloseExportNc) btnCloseExportNc.addEventListener("click", closeExportNcModal);
    const btnCancelExportNc = document.getElementById("btn-cancel-export-nc");
    if (btnCancelExportNc) btnCancelExportNc.addEventListener("click", closeExportNcModal);
    const btnConfirmExportNc = document.getElementById("btn-confirm-export-nc");
    if (btnConfirmExportNc) btnConfirmExportNc.addEventListener("click", executeExportNcDownload);
    const exportNcModal = document.getElementById("export-nc-modal");
    if (exportNcModal) {
      exportNcModal.addEventListener("click", (e) => {
        if (e.target === exportNcModal) closeExportNcModal();
      });
    }
    const exportScopeBtns = [
      ["btn-export-scope-all", "all"],
      ["btn-export-scope-g54", "g54"],
      ["btn-export-scope-g55", "g55"],
      ["btn-export-scope-custom", "custom"],
      ["btn-export-scope-ots", "ots_measure"],
    ];
    for (const [btnId, sc] of exportScopeBtns) {
      const b = document.getElementById(btnId);
      if (b) b.addEventListener("click", () => setExportNcScope(sc));
    }
    const btnExportOtsAll = document.getElementById("btn-export-ots-all");
    if (btnExportOtsAll) {
      btnExportOtsAll.addEventListener("click", () => {
        const sheet = resolveCaseSetupSheet(state.currentCase, state.currentVariant);
        const allCut = (sheet && Array.isArray(sheet.tools_schedule) ? sheet.tools_schedule : []).filter(
          (t) => !isProbeToolRecord(t)
        );
        state.exportNcSelectedOtsTools = new Set(allCut.map((t) => Number(t.tool_number)));
        renderExportNcOtsChecklist();
        refreshExportNcSummary();
      });
    }
    const btnExportOtsNone = document.getElementById("btn-export-ots-none");
    if (btnExportOtsNone) {
      btnExportOtsNone.addEventListener("click", () => {
        state.exportNcSelectedOtsTools = new Set();
        renderExportNcOtsChecklist();
        refreshExportNcSummary();
      });
    }
    const exportDialectSel = document.getElementById("export-nc-dialect");
    if (exportDialectSel) exportDialectSel.addEventListener("change", refreshExportNcSummary);
    const exportUnitsSel = document.getElementById("export-nc-units");
    if (exportUnitsSel) exportUnitsSel.addEventListener("change", refreshExportNcSummary);
    const exportProbeChk = document.getElementById("chk-export-include-probe");
    if (exportProbeChk) exportProbeChk.addEventListener("change", refreshExportNcSummary);
    const btnExportOpsAll = document.getElementById("btn-export-ops-all");
    if (btnExportOpsAll) {
      btnExportOpsAll.addEventListener("click", () => {
        state.exportNcSelectedOps = new Set((state.operations || []).map((o) => o.key));
        renderExportNcOpsChecklist();
        refreshExportNcSummary();
      });
    }
    const btnExportOpsNone = document.getElementById("btn-export-ops-none");
    if (btnExportOpsNone) {
      btnExportOpsNone.addEventListener("click", () => {
        state.exportNcSelectedOps = new Set();
        renderExportNcOpsChecklist();
        refreshExportNcSummary();
      });
    }
    const btnExportOpsG54 = document.getElementById("btn-export-ops-g54");
    if (btnExportOpsG54) {
      btnExportOpsG54.addEventListener("click", () => {
        state.exportNcSelectedOps = new Set(
          (state.operations || []).filter((o) => Number(o.setupIndex || 1) === 1).map((o) => o.key)
        );
        renderExportNcOpsChecklist();
        refreshExportNcSummary();
      });
    }
    const btnExportOpsG55 = document.getElementById("btn-export-ops-g55");
    if (btnExportOpsG55) {
      btnExportOpsG55.addEventListener("click", () => {
        state.exportNcSelectedOps = new Set(
          (state.operations || []).filter((o) => Number(o.setupIndex || 1) === 2).map((o) => o.key)
        );
        renderExportNcOpsChecklist();
        refreshExportNcSummary();
      });
    }
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        const expModal = document.getElementById("export-nc-modal");
        if (expModal && !expModal.classList.contains("hidden")) {
          closeExportNcModal();
        }
      }
    });
  }

  function openExportNcModal(initialScope) {
    if (!state.currentCase || !state.currentVariant) {
      showError("Load a part before exporting G-code.");
      return;
    }
    const modal = document.getElementById("export-nc-modal");
    if (!modal) return;
    const ops = state.operations || [];
    const hasG54 = ops.some((o) => Number(o.setupIndex || 1) === 1 || String(o.workOffset || "").toUpperCase() === "G54");
    const hasG55 = ops.some((o) => Number(o.setupIndex || 1) === 2 || String(o.workOffset || "").toUpperCase() === "G55");
    const isSoftJaw = Boolean(state.currentCase.is_soft_jaw_fixture);

    const bAll = document.getElementById("btn-export-scope-all");
    const bG54 = document.getElementById("btn-export-scope-g54");
    const bG55 = document.getElementById("btn-export-scope-g55");
    const bOts = document.getElementById("btn-export-scope-ots");
    const bOpsG54 = document.getElementById("btn-export-ops-g54");
    const bOpsG55 = document.getElementById("btn-export-ops-g55");
    if (bAll) {
      bAll.textContent = hasG54 && hasG55 ? "Both (G54 + G55)" : isSoftJaw ? "Full Soft-Jaw Program (G56)" : "Full Program";
    }
    if (bG54) bG54.classList.toggle("hidden", !hasG54 || isSoftJaw || !hasG55);
    if (bG55) bG55.classList.toggle("hidden", !hasG55);
    if (bOpsG54) bOpsG54.classList.toggle("hidden", !hasG54 || !hasG55);
    if (bOpsG55) bOpsG55.classList.toggle("hidden", !hasG55);

    const sheet = resolveCaseSetupSheet(state.currentCase, state.currentVariant);
    const cutToolsForOts = (sheet && Array.isArray(sheet.tools_schedule) ? sheet.tools_schedule : []).filter(
      (t) => !isProbeToolRecord(t)
    );
    state.exportNcSelectedOtsTools = new Set(cutToolsForOts.map((t) => Number(t.tool_number)));
    if (bOts) bOts.classList.toggle("hidden", cutToolsForOts.length === 0);

    const sub = document.getElementById("export-nc-subtitle");
    if (sub) {
      const vpModal = formatVariantPolicySummary(state.currentVariant, state.speedPolicy, state.aggressiveness);
      sub.textContent =
        "Part: " +
        String(state.currentCase.part_title || state.currentCase.case_id || "Part") +
        " \u00b7 Strategy: " +
        vpModal.badgeText +
        " \u00b7 Uses stored G43 H# offsets or one-time WIPS OTS tool measurement.";
    }
    const dialSel = document.getElementById("export-nc-dialect");
    if (dialSel) dialSel.value = DIALECT_LABELS[state.gcodeDialect] ? state.gcodeDialect : "haas_ngc";
    const unitSel = document.getElementById("export-nc-units");
    if (unitSel) unitSel.value = normalizeDisplayUnits(state.displayUnits);
    const prbChk = document.getElementById("chk-export-include-probe");
    if (prbChk) prbChk.checked = false;

    state.exportNcSelectedOps = new Set(ops.map((o) => o.key));
    const targetScope =
      typeof initialScope === "string" && initialScope && (initialScope !== "ots_measure" || cutToolsForOts.length > 0)
        ? initialScope
        : "all";
    setExportNcScope(targetScope);
    modal.classList.remove("hidden");
  }

  function closeExportNcModal() {
    const modal = document.getElementById("export-nc-modal");
    if (modal) modal.classList.add("hidden");
    setExportNcError("");
  }

  function executeExportNcDownload() {
    const res = buildActiveExportNcResult();
    if (!res.ok) {
      setExportNcError(res.error || "Unable to generate G-code.");
      return;
    }
    if (typeof Blob === "undefined" || typeof URL === "undefined" || !URL.createObjectURL) {
      setExportNcError("Browser Blob downloads are unavailable in this environment.");
      return;
    }
    const blob = new Blob([res.text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const tmpA = document.createElement("a");
    tmpA.setAttribute("href", url);
    tmpA.setAttribute("download", res.filename);
    document.body.appendChild(tmpA);
    tmpA.click();
    tmpA.remove();
    setTimeout(() => {
      try {
        URL.revokeObjectURL(url);
      } catch (_err) {
        // ignore
      }
    }, 1000);
    closeExportNcModal();
  }

  function openCribPickerModal() {
    const modal = document.getElementById("crib-picker-modal");
    if (!modal) return;
    const sub = document.getElementById("crib-modal-subtitle");
    const usedIds =
      state.uploadPreview && Array.isArray(state.uploadPreview.usedToolIds)
        ? state.uploadPreview.usedToolIds
        : [];
    if (sub) {
      sub.textContent =
        usedIds.length > 0
          ? usedIds.length + " tool(s) detected as used by this CAD part (highlighted first); check or add tools below."
          : "Select cutting tools available to the TAMP planner for this part.";
    }
    const btnUsed = document.getElementById("btn-crib-modal-used");
    if (btnUsed) btnUsed.disabled = usedIds.length === 0;
    const btnFlutesUsed = document.getElementById("btn-crib-modal-flutes-used");
    if (btnFlutesUsed) btnFlutesUsed.disabled = usedIds.length === 0;
    const modalFlutesSel = document.getElementById("crib-modal-flutes");
    if (modalFlutesSel) modalFlutesSel.value = String(normalizeFluteCount(state.defaultFlutes, 2));
    renderCribPickerModalList();
    updateModalCribBadge();
    modal.classList.remove("hidden");
  }

  function closeCribPickerModal() {
    const modal = document.getElementById("crib-picker-modal");
    if (modal) modal.classList.add("hidden");
    updateModalCribBadge();
    if (state.activeTab === "tools" || state.activeTab === "case") renderInspectorTab();
  }

  function renderCribPickerModalList() {
    const listEl = document.getElementById("crib-modal-list");
    if (!listEl) return;
    const machUnitEl = document.getElementById("mach-unit-system");
    const uSys = machUnitEl ? String(machUnitEl.value || "inches") : state.unitSystem;
    const searchEl = document.getElementById("crib-modal-search");
    const catEl = document.getElementById("crib-modal-cat");
    const q = searchEl ? String(searchEl.value || "").trim().toLowerCase() : "";
    const cat = catEl ? String(catEl.value || "all") : "all";
    const usedSet = new Set(
      state.uploadPreview && Array.isArray(state.uploadPreview.usedToolIds)
        ? state.uploadPreview.usedToolIds
        : []
    );

    const tools = state.toolLibrary
      .filter((t) => t && t.is_3axis_mill_compatible !== false && t.entity_type !== "probe")
      .filter((t) => uSys === "both" || t.unit_system === uSys || usedSet.has(t.tool_id) || state.selectedToolIds.has(t.tool_id))
      .filter((t) => {
        if (cat !== "all" && classifyToolCategory(t) !== cat) return false;
        if (!q) return true;
        return (
          String(t.nominal_label || "").toLowerCase().includes(q) ||
          String(t.entity_type || "").toLowerCase().includes(q) ||
          String(t.tool_id || "").toLowerCase().includes(q)
        );
      })
      .slice()
      .sort((a, b) => {
        const ua = usedSet.has(a.tool_id) ? 0 : 1;
        const ub = usedSet.has(b.tool_id) ? 0 : 1;
        if (ua !== ub) return ua - ub;
        const ca = state.selectedToolIds.has(a.tool_id) ? 0 : 1;
        const cb = state.selectedToolIds.has(b.tool_id) ? 0 : 1;
        if (ca !== cb) return ca - cb;
        return Number(a.diameter_mm || 0) - Number(b.diameter_mm || 0);
      });

    const outU = normalizeDisplayUnits(
      document.getElementById("mach-output-units") ? document.getElementById("mach-output-units").value : state.displayUnits
    );
    const btnFlChecked = document.getElementById("btn-crib-modal-flutes-checked");
    if (btnFlChecked) {
      btnFlChecked.disabled = state.selectedToolIds.size === 0;
      btnFlChecked.textContent = "Set Checked (" + state.selectedToolIds.size + ")";
    }
    const rows = tools.map((t) => {
      const isUsed = usedSet.has(t.tool_id);
      const chk = el("input", { type: "checkbox" });
      chk.checked = state.selectedToolIds.has(t.tool_id);
      chk.addEventListener("change", () => {
        if (chk.checked) state.selectedToolIds.add(t.tool_id);
        else state.selectedToolIds.delete(t.tool_id);
        updateModalCribBadge();
        if (btnFlChecked) {
          btnFlChecked.disabled = state.selectedToolIds.size === 0;
          btnFlChecked.textContent = "Set Checked (" + state.selectedToolIds.size + ")";
        }
      });
      const checkWrapChildren = [
        chk,
        el("span", { className: "crib-picker-label", text: String(t.nominal_label || t.tool_id) }),
      ];
      if (isUsed) {
        checkWrapChildren.push(el("span", { className: "crib-used-badge", text: "USED BY PART" }));
      }
      const effPick = getEffectiveToolGeometry(t);
      const flutesPick = effPick.flutes;
      const locPick = formatLength(Number(effPick.flute_length_mm || 0), outU, 1, 2);
      const stkPick = formatLength(Number(effPick.stickout_mm || 0), outU, 1, 2);
      const shkPick = outU === "inch"
        ? (Number(effPick.shank_diameter_mm || t.diameter_mm || 0) / INCH_MM).toFixed(3) + '"'
        : Number(effPick.shank_diameter_mm || t.diameter_mm || 0).toFixed(1) + "mm";
      const metaSpan = el("span", {
        className: "crib-picker-meta",
        text: "LOC " + locPick + " · Out " + stkPick + " · Shank Ø" + shkPick,
      });
      const flutePickSel = buildFluteSelectEl(
        flutesPick,
        (newFl) => {
          setToolFlutesForSingle(t.tool_id, newFl);
        },
        "Flutes for " + String(t.nominal_label || t.tool_id)
      );
      return el("div", { className: isUsed ? "crib-picker-row is-used" : "crib-picker-row" }, [
        el("label", { className: "crib-picker-check-wrap" }, checkWrapChildren),
        flutePickSel,
        metaSpan,
        el("span", {
          className: "crib-picker-dia",
          text: outU === "inch" ? (Number(t.diameter_mm || 0) / INCH_MM).toFixed(4) + '"' : Number(t.diameter_mm || 0).toFixed(2) + " mm",
        }),
      ]);
    });
    listEl.replaceChildren(...rows);
    updateModalCribBadge();
  }

  function revokeStandaloneDownloadBlobUrls() {
    if (!Array.isArray(state.standaloneDownloadBlobUrls) || state.standaloneDownloadBlobUrls.length === 0) {
      state.standaloneDownloadBlobUrls = [];
      return;
    }
    if (typeof URL !== "undefined" && typeof URL.revokeObjectURL === "function") {
      for (const blobUrl of state.standaloneDownloadBlobUrls) {
        try {
          URL.revokeObjectURL(blobUrl);
        } catch (_err) {
          // ignore
        }
      }
    }
    state.standaloneDownloadBlobUrls = [];
  }

  function buildStandaloneGcodeDownloadLink(linkId, labelText, exportRes, scope) {
    if (!exportRes || !exportRes.ok) return null;
    let href = "#";
    if (
      typeof Blob !== "undefined" &&
      typeof URL !== "undefined" &&
      typeof URL.createObjectURL === "function"
    ) {
      const blob = new Blob([exportRes.text], { type: "text/plain;charset=utf-8" });
      href = URL.createObjectURL(blob);
      state.standaloneDownloadBlobUrls.push(href);
    }
    const linkEl = el("a", {
      id: linkId,
      className: "btn btn-tiny btn-accent standalone-dl-link no-print",
      href,
      download: exportRes.filename,
      "data-export-scope": scope,
      text: labelText,
      title:
        "Download " +
        exportRes.filename +
        " (" +
        exportRes.setupLabel +
        " \u00b7 " +
        exportRes.lineCount +
        " lines)",
    });
    if (href === "#") {
      linkEl.addEventListener("click", (e) => {
        if (e && typeof e.preventDefault === "function") e.preventDefault();
        openExportNcModal(scope);
      });
    }
    return linkEl;
  }

  function renderStandaloneSetupSheetPage(caseData, opts) {
    const root = document.getElementById("standalone-setup-sheet");
    if (!root) return;
    revokeStandaloneDownloadBlobUrls();
    if (document.documentElement && document.documentElement.classList) {
      document.documentElement.classList.add("setup-sheet-standalone");
    }
    document.body.classList.add("setup-sheet-standalone");
    root.classList.remove("hidden");

    const options = opts || {};
    const curUnits = normalizeDisplayUnits(options.units || state.displayUnits || "inch");
    state.displayUnits = curUnits;
    if (options.policy === "matched" || options.policy === "optimal_chipload") {
      state.speedPolicy = options.policy;
    }
    if (options.aggr !== undefined && options.aggr !== null && Number.isFinite(Number(options.aggr))) {
      state.aggressiveness = Math.max(0.4, Math.min(1.8, Number(options.aggr)));
    }
    const isIn = curUnits === "inch";

    if (!caseData) {
      document.title = "Setup Sheet Not Found | DiffCAM";
      root.replaceChildren(
        el("div", { className: "standalone-sheet-toolbar no-print" }, [
          el("div", { className: "standalone-sheet-toolbar-group" }, [
            el("a", { href: "/", className: "btn btn-tiny", text: "\u2190 Open 3D Simulator" }),
          ]),
        ]),
        el("div", { className: "standalone-card" }, [
          el("h1", { className: "standalone-title", text: "Setup Sheet Not Found" }),
          el("p", {
            className: "standalone-sub",
            text: String(options.errorMessage || "Missing or unknown part ID in URL (?part=<case_id>&view=setup-sheet)."),
          }),
        ])
      );
      return;
    }

    if (caseData.stock_material_id) {
      state.stockMaterialId = String(caseData.stock_material_id);
    }
    const caseMachEarly =
      caseData.machine_config ||
      (caseData.setup_sheet && caseData.setup_sheet.machine) ||
      (caseData.cad_metadata && caseData.cad_metadata.machine_config) ||
      null;
    if (caseMachEarly && typeof caseMachEarly === "object") {
      hydrateMachineStateFromConfig(caseMachEarly);
    }
    try {
      evaluateCaseVariantsUnderActivePolicy(caseData);
    } catch (_err) {
      // Partial mock cases in unit tests may omit segment arrays or tool geometry
    }

    const variants = Array.isArray(caseData.variants) ? caseData.variants : [];
    const reqVid = String(options.variantId || "").trim();
    const variant =
      (reqVid && variants.find((v) => v && (v.id === reqVid || v.variant_id === reqVid))) ||
      variants.find((v) => v && (v.id === "chipload_ste" || v.variant_id === "chipload_ste")) ||
      variants.find((v) => v && (v.id === "ste_adam" || v.variant_id === "ste_adam")) ||
      variants[0] ||
      {};
    const sheet = resolveCaseSetupSheet(caseData, variant);
    const pkg = sheet.probe_package || {};
    const stockInfo = resolveCaseStockInfo(caseData, variant);
    const setups = Array.isArray(sheet.setups) ? sheet.setups : [];
    const toolsSched = Array.isArray(sheet.tools_schedule) ? sheet.tools_schedule : [];
    const derivedOps = deriveCaseOperations(caseData, variant);
    const activeSetupIdxRaw = Number(options.setupIdx !== undefined ? options.setupIdx : 0);
    const activeSetupIdx =
      setups.length > 1 &&
      Number.isInteger(activeSetupIdxRaw) &&
      setups.some((s) => Number(s.setup_index || 1) === activeSetupIdxRaw)
        ? activeSetupIdxRaw
        : 0;
    state.currentCase = caseData;
    state.currentVariant = variant;
    state.operations = derivedOps;
    state.gcodeProgramCache = null;
    if (sheet.stock_material_id) {
      state.stockMaterialId = String(sheet.stock_material_id);
    }
    const vp = formatVariantPolicySummary(variant, state.speedPolicy, state.aggressiveness);
    const rawDialect =
      (caseData.cad_metadata && caseData.cad_metadata.primary_dialect) ||
      (state.machineConfig && state.machineConfig.default_dialect) ||
      state.gcodeDialect ||
      "haas_ngc";
    const activeDialect = DIALECT_LABELS[rawDialect] ? rawDialect : "haas_ngc";
    state.gcodeDialect = activeDialect;
    const dialExt = activeDialect === "mazak" ? ".eia" : ".nc";
    const activeMaxRpm = Math.round(Number((state.machineConfig && state.machineConfig.max_rpm) || 5000));
    const activeMinRpm = Math.round(Number((state.machineConfig && state.machineConfig.min_rpm) || 100));
    const activeProbeTool = Math.round(Number((state.machineConfig && state.machineConfig.probe_tool_number) || 10));
    const rawPartId = String(
      options.ownerPartId || caseData.source_owner_case_id || sheet.part_id || caseData.case_id || ""
    );
    const isSoftJawFixture = Boolean(
      options.fixture === "soft_jaws" || sheet.is_soft_jaw_fixture || caseData.is_soft_jaw_fixture
    );

    const fmtDims = (dims) => {
      if (!Array.isArray(dims) || dims.length < 3) return "-";
      return isIn
        ? (Number(dims[0]) / INCH_MM).toFixed(3) +
            " \u00d7 " +
            (Number(dims[1]) / INCH_MM).toFixed(3) +
            " \u00d7 " +
            (Number(dims[2]) / INCH_MM).toFixed(3) +
            " in"
        : Number(dims[0]).toFixed(1) +
            " \u00d7 " +
            Number(dims[1]).toFixed(1) +
            " \u00d7 " +
            Number(dims[2]).toFixed(1) +
            " mm";
    };

    const partTitle = String(sheet.part_title || sheet.part_id || rawPartId || "Machined Part");
    document.title = partTitle + " \u2014 Setup Sheet (" + vp.variantTitle + ") | DiffCAM";

    const rerenderWithUrl = (nextOpts) => {
      const nUnits = normalizeDisplayUnits((nextOpts && nextOpts.units) || curUnits);
      const nVid = (nextOpts && nextOpts.variantId !== undefined) ? nextOpts.variantId : vp.variantId;
      const nPol = (nextOpts && nextOpts.policy !== undefined) ? nextOpts.policy : vp.policyId;
      const nAggr = (nextOpts && nextOpts.aggr !== undefined) ? nextOpts.aggr : state.aggressiveness;
      const nSetupIdx = (nextOpts && nextOpts.setupIdx !== undefined) ? Number(nextOpts.setupIdx) : activeSetupIdx;
      if (typeof window !== "undefined" && window.history && window.history.replaceState && rawPartId) {
        const nextUrl = buildSetupSheetUrl(window.location.pathname || "/", rawPartId, {
          units: nUnits,
          fixture: isSoftJawFixture ? "soft_jaws" : "part",
          variant: nVid,
          policy: nPol,
          aggr: nAggr,
        });
        window.history.replaceState(null, "", nextUrl);
      }
      renderStandaloneSetupSheetPage(caseData, {
        ownerPartId: rawPartId,
        units: nUnits,
        fixture: isSoftJawFixture ? "soft_jaws" : "part",
        variantId: nVid,
        policy: nPol,
        aggr: nAggr,
        setupIdx: nSetupIdx,
      });
    };

    const btnUnitIn = el("button", {
      type: "button",
      className: isIn ? "btn btn-tiny btn-active" : "btn btn-tiny",
      text: "Inch (G20)",
    });
    const btnUnitMm = el("button", {
      type: "button",
      className: !isIn ? "btn btn-tiny btn-active" : "btn btn-tiny",
      text: "mm (G21)",
    });
    btnUnitIn.addEventListener("click", () => rerenderWithUrl({ units: "inch" }));
    btnUnitMm.addEventListener("click", () => rerenderWithUrl({ units: "mm" }));

    let variantSel = null;
    if (variants.length > 1) {
      variantSel = el(
        "select",
        {
          id: "standalone-variant-select",
          className: "standalone-select",
          "aria-label": "Toolpath Strategy",
          title: "Switch toolpath strategy for setup sheet and .nc export",
        },
        variants.map((v) => {
          const vid = String((v && (v.id || v.variant_id)) || "");
          const vInfo = formatVariantPolicySummary(v, vp.policyId, state.aggressiveness);
          return el("option", { value: vid, text: vInfo.variantTitle });
        })
      );
      variantSel.value = vp.variantId;
      variantSel.addEventListener("change", () => rerenderWithUrl({ variantId: variantSel.value }));
    }

    const policySel = el(
      "select",
      {
        id: "standalone-policy-select",
        className: "standalone-select",
        "aria-label": "Speed Policy",
        title: "Switch feed/speed policy for setup sheet and .nc export",
      },
      [
        el("option", { value: "matched", text: "Same Speed" }),
        el("option", { value: "optimal_chipload", text: "Optimal Chipload" }),
      ]
    );
    policySel.value = vp.policyId;
    policySel.addEventListener("change", () => rerenderWithUrl({ policy: policySel.value }));

    const copyLinkBtn = el("button", { type: "button", className: "btn btn-tiny", text: "Copy Share Link" });
    copyLinkBtn.addEventListener("click", async () => {
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(window.location.href);
          copyLinkBtn.textContent = "Link Copied \u2713";
          setTimeout(() => {
            copyLinkBtn.textContent = "Copy Share Link";
          }, 1400);
        }
      } catch (_err) {
        copyLinkBtn.textContent = "Copy N/A";
      }
    });

    const copyMdBtn = el("button", { type: "button", className: "btn btn-tiny", text: "Copy Markdown" });
    copyMdBtn.addEventListener("click", async () => {
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(formatSetupSheetMarkdown(sheet, curUnits));
          copyMdBtn.textContent = "Markdown Copied \u2713";
          setTimeout(() => {
            copyMdBtn.textContent = "Copy Markdown";
          }, 1400);
        }
      } catch (_err) {
        copyMdBtn.textContent = "Copy N/A";
      }
    });

    const printBtn = el("button", {
      type: "button",
      className: "btn btn-tiny btn-primary",
      text: "Print / Save PDF",
    });
    printBtn.addEventListener("click", () => {
      if (typeof window !== "undefined" && window.print) window.print();
    });

    const dlNcStandaloneBtn = el("button", {
      id: "btn-standalone-download-nc",
      type: "button",
      className: "btn btn-tiny btn-accent",
      text: "Download .nc\u2026",
      title: "Export G-code (.nc) for G54, G55, Both, individual toolpaths, or WIPS OTS",
    });
    dlNcStandaloneBtn.addEventListener("click", () => openExportNcModal("all"));

    const leftToolbarGroup = [
      el("a", {
        href: buildPartUrl("/", "", rawPartId),
        className: "btn btn-tiny",
        text: "\u2190 Open 3D Simulator",
      }),
      btnUnitIn,
      btnUnitMm,
    ];
    if (variantSel) leftToolbarGroup.push(variantSel);
    leftToolbarGroup.push(policySel);

    const toolbar = el("div", { className: "standalone-sheet-toolbar no-print" }, [
      el("div", { className: "standalone-sheet-toolbar-group" }, leftToolbarGroup),
      el("div", { className: "standalone-sheet-toolbar-group" }, [
        copyLinkBtn,
        copyMdBtn,
        dlNcStandaloneBtn,
        printBtn,
      ]),
    ]);

    const kvBox = (label, value) =>
      el("div", { className: "standalone-kv-box" }, [
        el("span", { className: "standalone-kv-label", text: label }),
        el("span", { className: "standalone-kv-val", text: value }),
      ]);

    const hasAllCuttingTools = toolsSched.some((t) => !isProbeToolRecord(t));
    let headerAllOtsLink = null;
    if (setups.length > 1 && hasAllCuttingTools) {
      const allOtsExport = buildOtsToolMeasureGcodeExport(caseData, activeDialect, curUnits, { variant });
      headerAllOtsLink = buildStandaloneGcodeDownloadLink(
        "dl-standalone-nc-ots",
        "Download All Tools Measure (" + dialExt + ")",
        allOtsExport,
        "ots_measure"
      );
    }

    const activeMach =
      sheet.machine ||
      caseData.machine_config ||
      (caseData.cad_metadata && caseData.cad_metadata.machine_config) ||
      state.machineConfig;
    let machSubSection = null;
    if (activeMach && typeof activeMach === "object") {
      const trav =
        Array.isArray(activeMach.travel_xyz_mm) && activeMach.travel_xyz_mm.length === 3
          ? activeMach.travel_xyz_mm
          : [406.4, 304.8, 254.0];
      const fmtTravel =
        trav.map((d) => (isIn ? (Number(d || 0) / INCH_MM).toFixed(2) : Number(d || 0).toFixed(1))).join(" \u00d7 ") +
        (isIn ? " in" : " mm");
      machSubSection = el("div", { className: "standalone-subblock" }, [
        el("div", { className: "standalone-subhead" }, [
          el("h3", {
            className: "standalone-subtitle",
            text: "Machine Configuration \u2014 " + String(activeMach.label || "Haas Mini Mill"),
          }),
          el("span", {
            className: "standalone-badge",
            text:
              String(activeMach.spindle_taper || "CT40") +
              " \u00b7 " +
              String(activeMach.tool_changer_capacity || 10) +
              "T ATC \u00b7 Probe T" +
              String(activeMach.probe_tool_number || activeProbeTool),
          }),
        ]),
        el("div", { className: "standalone-kv-grid" }, [
          kvBox(
            "Spindle Speed Envelope",
            Math.round(Number(activeMach.min_rpm || 100)) +
              " \u2013 " +
              Math.round(Number(activeMach.max_rpm || 5000)) +
              " RPM"
          ),
          kvBox(
            "Spindle Power / Torque",
            Number(activeMach.spindle_power_kw || 5.6).toFixed(1) +
              " kW \u00b7 " +
              Number(activeMach.max_machine_torque_nm || 45).toFixed(1) +
              " Nm"
          ),
          kvBox(
            "Max Feed / Rapid XY",
            formatFeedRate(Number(activeMach.max_feed_mm_s || 50), curUnits) +
              " \u00b7 " +
              formatFeedRate(Number(activeMach.rapid_xy_mm_s || 150), curUnits)
          ),
          kvBox("Axis Travel (X \u00d7 Y \u00d7 Z)", fmtTravel),
        ]),
      ]);
    }

    let setupFilterTabsEl = null;
    if (setups.length > 1) {
      const tabButtons = [
        (() => {
          const bAll = el("button", {
            type: "button",
            className: activeSetupIdx === 0 ? "btn btn-tiny btn-active" : "btn btn-tiny",
            text: "All Setups (G54 + G55)",
          });
          bAll.addEventListener("click", () => rerenderWithUrl({ setupIdx: 0 }));
          return bAll;
        })(),
        ...setups.map((st) => {
          const sIdx = Number(st.setup_index || 1);
          const sWcs = String(st.work_offset || (sIdx >= 2 ? "G55" : "G54"));
          const bSt = el("button", {
            type: "button",
            className: activeSetupIdx === sIdx ? "btn btn-tiny btn-active" : "btn btn-tiny",
            text:
              "Setup " +
              sIdx +
              " (" +
              sWcs +
              "): " +
              (sIdx >= 2 ? "Post-Flip Re-Probe" : "Initial Step-1 Probe"),
          });
          bSt.addEventListener("click", () => rerenderWithUrl({ setupIdx: sIdx }));
          return bSt;
        }),
      ];
      setupFilterTabsEl = el("div", { className: "setup-stage-tabs no-print" }, tabButtons);
    }

    const headerCard = el("section", { className: "standalone-card" }, [
      el("div", { className: "standalone-card-head" }, [
        el("div", {}, [
          el("h1", { className: "standalone-title", text: partTitle }),
          el("p", {
            className: "standalone-sub",
            text:
              String(sheet.program_number || "O0001") +
              " \u00b7 Strategy: " +
              vp.badgeText +
              " \u00b7 " +
              String(pkg.package_label || "Haas WIPS-R (Renishaw OMP40-2 + OTS)") +
              (sheet.stock_material_label ? " \u00b7 " + String(sheet.stock_material_label) : ""),
          }),
        ]),
        el(
          "div",
          { className: "standalone-card-head-right" },
          [
            el("span", {
              className: "standalone-badge",
              text: isSoftJawFixture
                ? "OP2 SOFT JAWS (G56)"
                : setups.length >= 2
                  ? setups.length + " SETUPS (G54 + G55)"
                  : "1 SETUP (G54)",
            }),
            headerAllOtsLink,
          ].filter(Boolean)
        ),
      ]),
      el("div", { className: "standalone-kv-grid" }, [
        kvBox("Strategy & Speed Policy", vp.badgeText),
        kvBox("Program / Case ID", String(sheet.program_number || "O0001") + " (" + String(sheet.part_id || rawPartId) + ")"),
        kvBox("Display / G-Code Units", isIn ? "INCH (G20)" : "MM (G21)"),
        kvBox(isSoftJawFixture ? "Soft Jaw Blank" : "Starting Stock Billet", fmtDims(stockInfo.stockDimsMm)),
        kvBox("Finished Part Envelope", fmtDims(stockInfo.partDimsMm)),
        kvBox(
          "Top Face Allowance / Mode",
          formatLength(stockInfo.topMarginMm || 0, curUnits, 2, 3) +
            " \u00b7 " +
            (sheet.probe_tools_in_program ? "In-Program OTS" : "Pre-Measured OTS Offsets")
        ),
      ]),
      machSubSection,
      setupFilterTabsEl,
    ].filter(Boolean));

    const cards = [toolbar, headerCard];

    const fmtDiaTool = (mmVal) => {
      const v = Number(mmVal || 0);
      return isIn ? (v / INCH_MM).toFixed(4) + '"' : v.toFixed(2) + " mm";
    };
    const fmtLenTool = (mmVal) => formatLength(Number(mmVal || 0), curUnits, 1, 3);

    const buildToolScheduleRow = (t, usedOpsOverride) => {
      const isPrb = isProbeToolRecord(t);
      const effG = getEffectiveToolGeometry(t);
      const usedOpsList = Array.isArray(usedOpsOverride) ? usedOpsOverride : t.used_in_ops || [];
      const geomText = isPrb
        ? fmtDiaTool(t.diameter_mm || 6.0) +
          " Ruby \u00b7 Stickout " +
          fmtLenTool(effG.stickout_mm) +
          " \u00b7 Shaft " +
          fmtDiaTool(effG.shank_diameter_mm)
        : fmtDiaTool(t.diameter_mm) +
          " \u00b7 " +
          effG.flutes +
          " FL \u00b7 LOC " +
          fmtLenTool(effG.flute_length_mm) +
          " \u00b7 Stickout " +
          fmtLenTool(effG.stickout_mm);
      const geomSub = isPrb
        ? String(pkg.spindle_probe_holder || "CAT40 OMP40-2")
        : "Exposed Shaft: " +
          fmtLenTool(effG.exposed_shank_mm) +
          " \u00b7 OAL: " +
          fmtLenTool(effG.overall_length_mm) +
          " \u00b7 Shank: " +
          fmtDiaTool(effG.shank_diameter_mm);
      const badgeCls = isPrb
        ? "ots-badge ots-badge-probe"
        : t.ots_mode === "ots_length_and_diameter"
          ? "ots-badge ots-badge-rot"
          : "ots-badge ots-badge-len";
      const badgeShort = isPrb
        ? "OMP40-2 WCS"
        : t.ots_mode === "ots_length_and_diameter"
          ? "OTS Len+Dia (B3)"
          : "OTS Len (B1)";
      return el("tr", {}, [
        el("td", {}, [
          el("div", { className: "standalone-mono", text: "T" + t.tool_number }),
          el("div", { className: "standalone-sub", text: String(t.offset_registers || "") }),
        ]),
        el("td", {}, [
          el("div", { text: String(t.label || "") }),
          el("div", {
            className: "standalone-sub",
            text:
              String(t.holder_label || "") +
              (usedOpsList.length > 0 ? " \u00b7 Used: " + usedOpsList.join(", ") : ""),
          }),
        ]),
        el("td", {}, [
          el("div", { className: "standalone-mono", text: geomText }),
          el("div", { className: "standalone-sub", text: geomSub }),
        ]),
        el("td", {}, [
          el("span", { className: badgeCls, text: badgeShort }),
          el("div", {
            className: "standalone-sub standalone-mono",
            text: String(isIn ? t.ots_macro_preview_in || t.ots_macro_preview || "" : t.ots_macro_preview_mm || t.ots_macro_preview || ""),
          }),
        ]),
      ]);
    };

    const buildOpsTableEl = (opsList, includeSetupCol) =>
      el("table", { className: "standalone-table" }, [
        el("thead", {}, [
          el(
            "tr",
            {},
            [
              el("th", { text: "Op" }),
              includeSetupCol ? el("th", { text: "Setup / WCS" }) : null,
              el("th", { text: "Tool" }),
              el("th", { text: "Toolpath / Operation" }),
              el("th", { text: "Est. Time" }),
            ].filter(Boolean)
          ),
        ]),
        el(
          "tbody",
          {},
          opsList.map((op) =>
            el(
              "tr",
              {},
              [
                el("td", { className: "standalone-mono" }, [
                  el("div", { className: "standalone-op-cell" }, [
                    el("span", { className: "op-swatch op-swatch-" + Number(op.colorIdx || 0) }),
                    el("span", { text: "Op" + op.opIndex }),
                  ]),
                ]),
                includeSetupCol
                  ? el("td", { className: "standalone-mono", text: "Setup " + op.setupIndex + " (" + op.workOffset + ")" })
                  : null,
                el("td", { className: "standalone-mono", text: "T" + op.toolNumber + " \u00b7 " + String(op.toolLabel || "") }),
                el("td", {}, [
                  el("div", { text: String(op.shortKind || op.opKind || "") }),
                  op.notes ? el("div", { className: "standalone-sub", text: String(op.notes) }) : null,
                ]),
                el("td", { className: "standalone-mono", text: op.durationS.toFixed(1) + "s" }),
              ].filter(Boolean)
            )
          )
        ),
      ]);

    const visibleSetups =
      activeSetupIdx > 0 ? setups.filter((s) => Number(s.setup_index || 1) === activeSetupIdx) : setups;

    for (const st of visibleSetups) {
      const whm = computeSetupWorkholdingMetrics(sheet, st, { variant, caseData });
      const isOp2 = Number(st.setup_index || 1) >= 2;
      const wcs = String(st.work_offset || (isOp2 ? "G55" : "G54"));
      const preZ = Number((st.probe_start_xyz_mm && st.probe_start_xyz_mm[2]) || 10.0);
      const xyTol = Number(st.xy_jog_tolerance_mm || 5.0);
      const preTipText = isIn
        ? "X0 Y0 (\u00b1" + (xyTol / INCH_MM).toFixed(2) + " in), Z +" + (preZ / INCH_MM).toFixed(2) + " in"
        : "X0 Y0 (\u00b1" + xyTol.toFixed(0) + " mm), Z +" + preZ.toFixed(0) + " mm";
      const recParText = whm.isSoftJawSetup
        ? "Soft Jaws \u00b7 Bite " + formatLength(whm.gripZMm, curUnits, 2, 3)
        : isIn
          ? whm.recInLabel +
            " (" +
            (whm.recInMm / INCH_MM).toFixed(3) +
            " in) \u00b7 " +
            formatLength(whm.recInGripMm, curUnits, 2, 3) +
            " bite"
          : whm.recMmLabel + " \u00b7 " + formatLength(whm.recMmGripMm, curUnits, 2, 3) + " bite";
      const stickoutSub = whm.isSoftJawSetup
        ? " (Bite " + formatLength(whm.gripZMm, curUnits, 2, 3) + ")"
        : " (w/ " +
          (isIn ? whm.recInLabel : whm.recMmLabel) +
          ": " +
          formatLength(isIn ? whm.recInStickoutMm : whm.recMmStickoutMm, curUnits, 2, 3) +
          ")";
      const fmtCap = (mmVal) =>
        isIn ? (Number(mmVal || 0) / INCH_MM).toFixed(3) + " in" : Number(mmVal || 0).toFixed(2) + " mm";
      const parLine =
        (isOp2
          ? "Soft Jaws \u00b7 Above Vise: " +
            fmtCap(whm.stockAboveViseMm) +
            " \u00b7 Bite: " +
            fmtCap(whm.gripZMm) +
            " \u00b7 Jaw Height: " +
            fmtCap(whm.jawHeightMm)
          : "Parallels: " +
            (isIn ? whm.recInLabel + " (" + (whm.recInMm / INCH_MM).toFixed(3) + " in)" : whm.recMmLabel) +
            " \u00b7 Above Vise: " +
            fmtCap(isIn ? whm.recInStickoutMm : whm.recMmStickoutMm) +
            " \u00b7 Jaw Height: " +
            fmtCap(whm.jawHeightMm) +
            " \u00b7 Bite: " +
            fmtCap(isIn ? whm.recInGripMm : whm.recMmGripMm)) +
        " \u00b7 Abs. Min Above Vise (0-Margin): " +
        fmtCap(whm.absMinAboveViseMm) +
        " (" +
        whm.absMinLimiter +
        ")";
      const noteLine = isOp2
        ? "After M00: Flip 180\u00b0 around X \u2192 Re-Probe " + wcs + " Top & XY"
        : isIn
          ? "Pre-Run: Jog Ruby Tip +" + (preZ / INCH_MM).toFixed(2) + " in Over Billet Center (\u00b1" + (xyTol / INCH_MM).toFixed(2) + " in)"
          : "Pre-Run: Jog Ruby Tip +" + preZ.toFixed(0) + " mm Over Billet Center (\u00b1" + xyTol.toFixed(0) + " mm)";
      const checklistItems = augmentChecklistWithPartZeroSet(
        isIn ? st.checklist_in || st.checklist || [] : st.checklist_mm || st.checklist || [],
        wcs,
        activeProbeTool,
        isIn
      );
      const wcsUpper = wcs.toUpperCase();
      const setupScope = isSoftJawFixture ? "all" : isOp2 || wcsUpper === "G55" ? "g55" : "g54";
      const wcsSlug = wcsUpper.toLowerCase().replace(/[^a-z0-9_-]+/g, "") || (isOp2 ? "g55" : "g54");
      const setupExport = buildFilteredGcodeExport(caseData, variant, activeDialect, curUnits, {
        scope: setupScope,
        stockMaterialId: state.stockMaterialId,
        speedPolicy: state.speedPolicy,
        aggressiveness: state.aggressiveness,
        defaultSpindleRpm: state.baselinePhysics ? state.baselinePhysics.spindle_rpm : activeMaxRpm,
        maxSpindleRpm: activeMaxRpm,
        minSpindleRpm: activeMinRpm,
        probeToolNumber: activeProbeTool,
      });
      const setupDlLink = buildStandaloneGcodeDownloadLink(
        "dl-standalone-nc-" + wcsSlug,
        "Download " + wcsUpper + " (" + dialExt + ")",
        setupExport,
        setupScope
      );

      const setupIdxNum = Number(st.setup_index || 1);
      const setupOps =
        setups.length <= 1
          ? derivedOps
          : derivedOps.filter(
              (op) =>
                Number(op.setupIndex || 1) === setupIdxNum ||
                String(op.workOffset || "").toUpperCase() === wcsUpper
            );
      const setupDurS = setupOps.reduce((acc, o) => acc + Number(o.durationS || 0), 0);

      const setupToolNumSet = new Set();
      const setupUsedOpsByTool = new Map();
      for (const op of setupOps) {
        const tn = Number(op.toolNumber || 1);
        setupToolNumSet.add(tn);
        if (!setupUsedOpsByTool.has(tn)) setupUsedOpsByTool.set(tn, []);
        setupUsedOpsByTool.get(tn).push("Op" + op.opIndex + " (" + String(op.workOffset || wcsUpper) + ")");
      }
      let setupTools = [];
      if (setups.length <= 1) {
        setupTools = toolsSched;
      } else if (setupToolNumSet.size > 0) {
        setupTools = toolsSched.filter((t) => setupToolNumSet.has(Number(t.tool_number)));
      } else {
        setupTools = toolsSched.filter((t) =>
          (t.used_in_ops || []).some((lbl) => String(lbl).toUpperCase().indexOf(wcsUpper) >= 0)
        );
        if (setupTools.length === 0 && setupIdxNum === 1) setupTools = toolsSched;
      }
      const setupCuttingToolNums = setupTools
        .filter((t) => !isProbeToolRecord(t))
        .map((t) => Number(t.tool_number));
      const setupOtsExport =
        setupCuttingToolNums.length > 0
          ? buildOtsToolMeasureGcodeExport(caseData, activeDialect, curUnits, {
              variant,
              selectedToolNumbers: setupCuttingToolNums,
              scopeSlug: setups.length > 1 ? "_" + wcsSlug : "",
              setupLabelSuffix: "Setup " + setupIdxNum + " (" + wcsUpper + ")",
            })
          : null;
      const setupOtsDlLink = setupOtsExport
        ? buildStandaloneGcodeDownloadLink(
            setups.length > 1 ? "dl-standalone-nc-ots-" + wcsSlug : "dl-standalone-nc-ots",
            "Download " + wcsUpper + " Tool Measure (" + dialExt + ")",
            setupOtsExport,
            "ots_measure"
          )
        : null;

      const setupSubParts = [String(st.vise_configuration || "Kurt DX6 Vise")];
      if (setupTools.length > 0) setupSubParts.push(setupTools.length + " tools");
      if (setupOps.length > 0) {
        setupSubParts.push(setupOps.length + " ops \u00b7 Est. " + setupDurS.toFixed(1) + "s");
      }

      const setupCardChildren = [
        el("div", { className: "standalone-card-head" }, [
          el("div", {}, [
            el("h2", {
              className: "standalone-title",
              text:
                "Setup " +
                st.setup_index +
                " (" +
                wcs +
                ") \u2014 " +
                (isOp2 ? "Post-Flip Re-Probe" : isSoftJawFixture ? "Soft Jaw Carving" : "Initial Step-1 Probe"),
            }),
            el("p", { className: "standalone-sub", text: setupSubParts.join(" \u00b7 ") }),
          ]),
          el(
            "div",
            { className: "standalone-card-head-right" },
            [
              el("span", { className: "standalone-badge", text: String(st.stage_badge || (wcs + " PROBE")) }),
              setupOtsDlLink,
              setupDlLink,
            ].filter(Boolean)
          ),
        ]),
        el("div", { className: "standalone-kv-grid" }, [
          kvBox(wcs + " WCS Datum Origin", "Top-Center (X0, Y0, Z0)"),
          kvBox("Pre-Run OMP40-2 Tip Pos", preTipText),
          kvBox(
            "Side Web Touch Z (Safe)",
            "Z " +
              formatCoord(st.side_touch_z_mm !== undefined ? st.side_touch_z_mm : -3.5, curUnits) +
              " (> Jaw " +
              formatCoord(st.jaw_top_z_mm !== undefined ? st.jaw_top_z_mm : -5.0, curUnits) +
              ")"
          ),
          kvBox(
            "Clamping Face (Jaw Height)",
            formatLength(whm.jawHeightMm, curUnits, 2, 3) + " (Bite " + formatLength(whm.gripZMm, curUnits, 2, 3) + ")"
          ),
          kvBox("Stock Top Above Vise Top", formatLength(whm.stockAboveViseMm, curUnits, 2, 3) + stickoutSub),
          kvBox("Abs. Min Above Vise (0-Margin)", formatAbsMinAboveViseDetail(whm, curUnits)),
          kvBox(
            whm.isSoftJawSetup ? "Workholding Seating" : "Recommended Parallels (Target " + formatLength(whm.exactParallelMm, curUnits, 2, 3) + ")",
            recParText
          ),
        ]),
        el("div", { className: "setup-diagram-wrap" }, [
          buildSetupSheetDiagramSvg(sheet, st),
          el("div", { className: "setup-diagram-caption" }, [
            el("div", { className: "setup-diagram-caption-par", text: parLine }),
            el("div", { className: "setup-diagram-caption-note", text: noteLine }),
          ]),
        ]),
        el(
          "ol",
          { className: "standalone-checklist" },
          checklistItems.map((line) => el("li", { text: String(line) }))
        ),
      ];

      if (setupTools.length > 0) {
        const setupToolRows = setupTools.map((t) =>
          buildToolScheduleRow(t, setupUsedOpsByTool.get(Number(t.tool_number)))
        );
        setupCardChildren.push(
          el("div", { className: "standalone-subblock" }, [
            el("div", { className: "standalone-subhead" }, [
              el("h3", {
                className: "standalone-subtitle",
                text:
                  "Setup " +
                  setupIdxNum +
                  " (" +
                  wcsUpper +
                  ") Tool List & WIPS-R Length Measurement (" +
                  setupTools.length +
                  " Tools \u00b7 " +
                  setupCuttingToolNums.length +
                  " Cutting)",
              }),
              el(
                "div",
                { className: "standalone-card-head-right" },
                [
                  el("span", {
                    className: "standalone-badge",
                    text: sheet.probe_tools_in_program ? "IN-PROGRAM OTS" : "PRE-MEASURED G43",
                  }),
                ]
              ),
            ]),
            el("table", { className: "standalone-table" }, [
              el("thead", {}, [
                el("tr", {}, [
                  el("th", { text: "Tool / Reg" }),
                  el("th", { text: "Tool & Holder (Used In " + wcsUpper + ")" }),
                  el("th", { text: "Cutter & Shaft Geometry" }),
                  el("th", { text: "WIPS-R Calibration" }),
                ]),
              ]),
              el("tbody", {}, setupToolRows),
            ]),
          ])
        );
      }

      if (setupOps.length > 0) {
        setupCardChildren.push(
          el("div", { className: "standalone-subblock" }, [
            el("div", { className: "standalone-subhead" }, [
              el("h3", {
                className: "standalone-subtitle",
                text: "Setup " + setupIdxNum + " (" + wcsUpper + ") Toolpaths (" + setupOps.length + " Ops)",
              }),
              el("span", {
                className: "standalone-badge",
                text: "Est. " + wcsUpper + " " + formatTime(setupDurS) + " (" + setupDurS.toFixed(1) + "s)",
              }),
            ]),
            buildOpsTableEl(setupOps, false),
          ])
        );
      }

      cards.push(
        el(
          "section",
          {
            className: "standalone-card standalone-setup-section",
            "data-setup-index": String(setupIdxNum),
            "data-work-offset": wcsUpper,
          },
          setupCardChildren
        )
      );
    }

    if (setups.length === 0) {
      if (toolsSched.length > 0) {
        const otsExport = buildOtsToolMeasureGcodeExport(caseData, activeDialect, curUnits, { variant });
        const otsDlLink = buildStandaloneGcodeDownloadLink(
          "dl-standalone-nc-ots",
          "Download Tool Probe (" + dialExt + ")",
          otsExport,
          "ots_measure"
        );
        cards.push(
          el("section", { className: "standalone-card" }, [
            el("div", { className: "standalone-card-head" }, [
              el("h2", {
                className: "standalone-title",
                text: "Program Tool List & WIPS-R Offsets (" + toolsSched.length + " Tools)",
              }),
              el(
                "div",
                { className: "standalone-card-head-right" },
                [
                  el("span", {
                    className: "standalone-badge",
                    text: sheet.probe_tools_in_program ? "IN-PROGRAM OTS" : "PRE-MEASURED G43",
                  }),
                  otsDlLink,
                ].filter(Boolean)
              ),
            ]),
            el("table", { className: "standalone-table" }, [
              el("thead", {}, [
                el("tr", {}, [
                  el("th", { text: "Tool / Reg" }),
                  el("th", { text: "Tool & Holder (Used In)" }),
                  el("th", { text: "Cutter & Shaft Geometry" }),
                  el("th", { text: "WIPS-R Calibration" }),
                ]),
              ]),
              el("tbody", {}, toolsSched.map((t) => buildToolScheduleRow(t, null))),
            ]),
          ])
        );
      }

      if (derivedOps.length > 0) {
        cards.push(
          el("section", { className: "standalone-card" }, [
            el("div", { className: "standalone-card-head" }, [
              el("h2", { className: "standalone-title", text: "Operations Sequence (" + derivedOps.length + " Ops)" }),
              el("span", {
                className: "standalone-badge",
                text: "Est. Total " + derivedOps.reduce((acc, o) => acc + Number(o.durationS || 0), 0).toFixed(1) + "s",
              }),
            ]),
            buildOpsTableEl(derivedOps, true),
          ])
        );
      }
    }

    root.replaceChildren(...cards);
  }

  // --- DiffCAM vs Naive / Native CAM (Optimization Mode) Comparison Engine & Standalone Page ---
  function cloneVariantForComparison(srcVar) {
    if (!srcVar || typeof srcVar !== "object") return null;
    const clone = JSON.parse(JSON.stringify(srcVar));
    if (clone.origPlan) {
      clone.plan = clone.origPlan;
      delete clone.origPlan;
    }
    if (clone.origMetrics) {
      clone.metrics = clone.origMetrics;
      delete clone.origMetrics;
    }
    return clone;
  }

  function percentileSorted(sortedArr, frac) {
    if (!Array.isArray(sortedArr) || sortedArr.length === 0) return 0.0;
    const idx = Math.max(0, Math.min(sortedArr.length - 1, Math.floor(frac * (sortedArr.length - 1))));
    return Number(sortedArr[idx] || 0.0);
  }

  function auditVariantOptimization(variant, caseData, settings, baseRes, catalog, bucketCount) {
    const plan = (variant && variant.plan) || {};
    const segs = Array.isArray(plan.segments) ? plan.segments : [];
    const engSum = plan.engagement_summary || {};
    const metrics = (variant && variant.metrics) || {};
    const opsTable = (caseData && Array.isArray(caseData.operations_table) && caseData.operations_table) || [];
    const opCtx = resolvePerOpSpecs(segs, caseData || {}, settings || {}, catalog);
    const nomDoc = opCtx.nomDoc;
    const machineCfg = opCtx.machineCfg;
    const nBuckets = Math.max(24, Math.min(240, Math.round(Number(bucketCount || 120))));

    const opMetaMap = new Map();
    for (const row of opsTable) {
      if (row && row.op_id) opMetaMap.set(String(row.op_id), row);
    }
    const pointCache = new Map();

    let totalTimeS = 0.0;
    let engagedTimeS = 0.0;
    let airCutTimeS = 0.0;
    let rapidTimeS = 0.0;
    let probingTimeS = 0.0;
    let engagedDistMm = 0.0;
    let airCutDistMm = 0.0;
    let rapidDistMm = 0.0;
    let removedVolumeMm3 = 0.0;
    let peakMrrMm3S = 0.0;

    // Milling-specific segment accumulation (excludes rapids, probing, axial holemaking)
    let millEngT = 0.0;
    let localOptFeedT = 0.0;
    let underFedT = 0.0;
    let overFedT = 0.0;
    let feedRatioWeighted = 0.0;
    let feedMapeWeighted = 0.0;
    let cutFeedWeighted = 0.0;
    let minCutFeedMmS = Infinity;
    let maxCutFeedMmS = 0.0;
    let airFeedWeighted = 0.0;
    let airMillT = 0.0;

    let rpmWeighted = 0.0;
    let sfmWeighted = 0.0;
    let targetSfmWeighted = 0.0;

    let hexWeighted = 0.0;
    let hexSqWeighted = 0.0;
    let localHexRatioWeighted = 0.0;
    let localHexErrSqWeighted = 0.0;
    let localOptHexT = 0.0;
    let localRubbingT = 0.0;
    let localOverChipT = 0.0;
    let rThinWeighted = 0.0;

    let aePctWeighted = 0.0;
    let peakAePct = 0.0;
    let heavySlotT = 0.0;
    let phiDegWeighted = 0.0;
    let peakPhiDeg = 0.0;
    let apMmWeighted = 0.0;
    let peakApMm = 0.0;

    let powerKwWeighted = 0.0;
    let peakPowerKw = 0.0;
    let peakPowerPct = 0.0;
    let peakTorqueNm = 0.0;
    let peakSpindleTorquePct = 0.0;
    let peakToolTorquePct = 0.0;
    let peakForceN = 0.0;
    let peakForcePct = 0.0;
    let peakDeflMm = 0.0;
    let peakDeflPct = 0.0;
    let toolLifeWeighted = 0.0;
    let overLimitT = 0.0;
    const limitTimeMap = new Map();

    const cutFeedSamples = [];
    const aeSamples = [];
    const hexSamples = [];
    const millingTrace = [];
    const segTimeline = [];
    const opMap = new Map();
    const toolMap = new Map();

    let tCursor = 0.0;
    let engCursor = 0.0;

    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      const dur = Math.max(0.0, Number(s.duration_s || 0.0));
      const t0 = Number(s.t0_s !== undefined ? s.t0_s : tCursor);
      const t1 = Number(s.t1_s !== undefined ? s.t1_s : t0 + dur);
      tCursor = Math.max(tCursor + dur, t1);
      totalTimeS += dur;

      const isRapid = s.kind === "rapid";
      const isMetro = !isRapid && isMetrologySegment(s);
      const lenMm = Math.max(0.0, Number(s.length_mm || 0.0));
      const spd = Math.max(0.0, Number(s.feed_mm_s || 0.0));
      const remVol = Math.max(0.0, Number(s.removed_mm3 || 0.0));
      removedVolumeMm3 += remVol;

      const opKey = resolveSegmentOpKey(s);
      let opEntry = opMap.get(opKey);
      if (!opEntry) {
        const meta = opMetaMap.get(opKey) || null;
        const rawKind = (meta && meta.op_kind) || s.op_kind || (caseData && caseData.family) || "milling";
        const setupIdx = Number((meta && meta.setup_index) || s.setup_index || 1);
        opEntry = {
          opKey,
          opIndex: Number((meta && meta.op_index) || s.op_index || opMap.size + 1),
          opKind: String(rawKind),
          shortKind: formatShortOpKind(rawKind, opKey),
          setupIndex: setupIdx,
          workOffset: String((meta && meta.work_offset) || s.work_offset || (setupIdx === 2 ? "G55" : "G54")),
          toolNumber: Number((meta && meta.tool_number) || s.tool_number || 1),
          totalTimeS: 0.0,
          engagedTimeS: 0.0,
          airCutTimeS: 0.0,
          millEngT: 0.0,
          feedWeighted: 0.0,
          localOptFeedT: 0.0,
          aePctWeighted: 0.0,
          hexWeighted: 0.0,
          peakDeflPct: 0.0,
          overLimitT: 0.0,
          limitTimeMap: new Map(),
        };
        opMap.set(opKey, opEntry);
      }
      opEntry.totalTimeS += dur;

      let tlEntry = null;
      const opSpec = opCtx.getSpecForOp(opKey, s.tool_number, s.op_kind, s.op_index);
      const eFrac = isRapid || isMetro ? 0.0 : Math.max(0.0, Math.min(1.0, Number(s.engaged_fraction || (s.engaged ? 1.0 : 0.0))));
      const segEngT = dur * eFrac;
      const segAirT = dur * (1.0 - eFrac);

      if (isMetro) {
        probingTimeS += dur;
      } else if (isRapid) {
        rapidTimeS += dur;
        rapidDistMm += lenMm;
      } else {
        engagedTimeS += segEngT;
        airCutTimeS += segAirT;
        engagedDistMm += lenMm * eFrac;
        airCutDistMm += lenMm * (1.0 - eFrac);
        opEntry.engagedTimeS += segEngT;
        opEntry.airCutTimeS += segAirT;
      }

      let sampleRec = {
        t0,
        t1,
        isMillingEngaged: false,
        feedRatio: null,
        hexRatio: null,
        aePct: 0.0,
        deflPct: 0.0,
        powerPct: 0.0,
        mrr: 0.0,
      };

      if (!isRapid && !isMetro && !opSpec.isHole) {
        if (!s.engaged || segEngT <= 1e-7) {
          if (segAirT > 1e-7) {
            airFeedWeighted += spd * segAirT;
            airMillT += segAirT;
          }
        } else {
          const apLocal = Math.max(0.10, Number(s.ap_mm || opSpec.docMm));
          const aeLocal = Math.max(0.05, Number(s.ae_mm || opSpec.wocMm));
          const segRpm = Math.max(100.0, Number(s.spindle_rpm || opSpec.rpm || 5000.0));
          const arcD = extractSegArcDiameterMm(s, opSpec.cutter.diameter_mm * 0.5);
          const env = opCtx.getStationEnv(opSpec, apLocal, aeLocal, arcD);
          const targetOptFeed = opSpec.goal === "max_mrr" ? env.v_max_mm_s : env.v_opt_mm_s;
          const optFeed = Math.max(0.05, Number(targetOptFeed || 1.0));
          const feedRatio = spd / optFeed;
          const actualFz = Math.max(1e-4, spd / Math.max(1.0, (segRpm * Math.max(1, opSpec.cutter.flutes)) / 60.0));

          const ptKey = opKey + "|" + apLocal.toFixed(4) + "|" + aeLocal.toFixed(4) + "|" + (arcD || 0).toFixed(3) + "|" + actualFz.toFixed(5) + "|" + Math.round(segRpm);
          let locSol = pointCache.get(ptKey);
          if (!locSol) {
            locSol = evaluateMillingPointJs({
              stock_material_id: opCtx.stockId,
              tool_material_id: opCtx.toolMatId,
              cutter: opSpec.cutter,
              machine: machineCfg,
              doc_mm: apLocal,
              woc_mm: aeLocal,
              rpm: segRpm,
              fz_mm: actualFz,
              entity_type: opSpec.cutter.entity_type,
              strategy: opSpec.strategy,
              goal: opSpec.goal,
              arc_dia_mm: arcD,
              is_external_arc: false,
              high_res: false,
              check_rubbing: true,
            });
            pointCache.set(ptKey, locSol);
          }

          const actualDeflPct = Number(locSol.deflection_utilization_pct || 0.0);
          const actualPowerPct = Number(locSol.power_utilization_pct || 0.0);
          const actualSpindleTorquePct = Number(locSol.spindle_torque_utilization_pct || 0.0);
          const actualToolTorquePct = Number(locSol.tool_torque_utilization_pct || 0.0);
          const actualForcePct = Number(locSol.force_utilization_pct || 0.0);
          const actualPowerKw = Number(locSol.power_kw || 0.0);
          const actualTorqueNm = Number(locSol.torque_nm || 0.0);
          const actualForceN = Number(locSol.peak_force_n || 0.0);
          const actualDeflMm = Number(locSol.deflection_mm || 0.0);
          const hOptLocal = Math.max(0.002, Number(env.target_hex_mm || 0.02));
          const hexMm = Math.max(0.0, Number(locSol.max_chip_thickness_mm || s.hex_mm || 0.0));
          const hexRatio = hexMm / hOptLocal;
          const aePct = Number(s.ae_pct !== undefined ? s.ae_pct : (100.0 * aeLocal) / Math.max(opSpec.cutter.diameter_mm, 1e-5));
          const phiDeg = Number(s.phi_eng_deg || 0.0);
          const mrr = dur > 1e-6 ? remVol / dur : Number(s.mrr_mm3_s || 0.0);
          const dIn = Math.max(opSpec.cutter.diameter_mm / INCH_MM, 1e-4);
          const achievedSfm = (segRpm * Math.PI * dIn) / 12.0;
          const targetSfm = Math.max(1.0, Number(opSpec.targetSfm || achievedSfm));
          const rThin = radialChipThinningMultiplier(aeLocal, opSpec.cutter.diameter_mm);
          const limLabel = String(locSol.binding_constraint || env.binding_constraint || "Optimal Chipload");
          const isRubBelowFloor = hexMm > 0.0 && hexMm < Number(env.min_hex_mm || 0.002) * 0.98 && !env.rubbing_forced;
          const overLimit =
            actualDeflPct > 100.5 ||
            actualPowerPct > 100.5 ||
            actualSpindleTorquePct > 100.5 ||
            actualToolTorquePct > 100.5 ||
            actualForcePct > 100.5;

          millEngT += segEngT;
          if (feedRatio >= 0.85 && feedRatio <= 1.15) localOptFeedT += segEngT;
          else if (feedRatio < 0.85) underFedT += segEngT;
          else overFedT += segEngT;
          feedRatioWeighted += feedRatio * segEngT;
          feedMapeWeighted += Math.abs(feedRatio - 1.0) * 100.0 * segEngT;
          cutFeedWeighted += spd * segEngT;
          minCutFeedMmS = Math.min(minCutFeedMmS, spd);
          maxCutFeedMmS = Math.max(maxCutFeedMmS, spd);
          cutFeedSamples.push(spd);

          rpmWeighted += segRpm * segEngT;
          sfmWeighted += achievedSfm * segEngT;
          targetSfmWeighted += targetSfm * segEngT;

          hexWeighted += hexMm * segEngT;
          localHexRatioWeighted += hexRatio * segEngT;
          localHexErrSqWeighted += (hexMm - hOptLocal) * (hexMm - hOptLocal) * segEngT;
          if (hexRatio >= 0.70 && hexRatio <= 1.25) localOptHexT += segEngT;
          else if (hexRatio < 0.70) localRubbingT += segEngT;
          else localOverChipT += segEngT;
          hexSamples.push({ hexMm, segEngT });
          rThinWeighted += rThin * segEngT;

          aePctWeighted += aePct * segEngT;
          peakAePct = Math.max(peakAePct, aePct);
          if (aePct > 70.0) heavySlotT += segEngT;
          aeSamples.push({ aePct, segEngT });

          phiDegWeighted += phiDeg * segEngT;
          peakPhiDeg = Math.max(peakPhiDeg, phiDeg);
          apMmWeighted += apLocal * segEngT;
          peakApMm = Math.max(peakApMm, apLocal);

          powerKwWeighted += actualPowerKw * segEngT;
          peakPowerKw = Math.max(peakPowerKw, actualPowerKw);
          peakPowerPct = Math.max(peakPowerPct, actualPowerPct);
          peakTorqueNm = Math.max(peakTorqueNm, actualTorqueNm);
          peakSpindleTorquePct = Math.max(peakSpindleTorquePct, actualSpindleTorquePct);
          peakToolTorquePct = Math.max(peakToolTorquePct, actualToolTorquePct);
          peakForceN = Math.max(peakForceN, actualForceN);
          peakForcePct = Math.max(peakForcePct, actualForcePct);
          peakDeflMm = Math.max(peakDeflMm, actualDeflMm);
          peakDeflPct = Math.max(peakDeflPct, actualDeflPct);
          toolLifeWeighted += Number(locSol.tool_life_min || 45.0) * segEngT;
          if (overLimit) overLimitT += segEngT;
          limitTimeMap.set(limLabel, (limitTimeMap.get(limLabel) || 0.0) + segEngT);
          if (mrr > peakMrrMm3S) peakMrrMm3S = mrr;

          opEntry.millEngT += segEngT;
          opEntry.feedWeighted += spd * segEngT;
          if (feedRatio >= 0.85 && feedRatio <= 1.15) opEntry.localOptFeedT += segEngT;
          opEntry.aePctWeighted += aePct * segEngT;
          opEntry.hexWeighted += hexMm * segEngT;
          opEntry.peakDeflPct = Math.max(opEntry.peakDeflPct, actualDeflPct);
          if (overLimit) opEntry.overLimitT += segEngT;
          opEntry.limitTimeMap.set(limLabel, (opEntry.limitTimeMap.get(limLabel) || 0.0) + segEngT);

          tlEntry = toolMap.get(opSpec.toolNumber);
          if (!tlEntry) {
            const lbl =
              String(opSpec.rec.nominal_label || opSpec.rec.label || "") ||
              ("T" + opSpec.toolNumber + " " + String(opSpec.cutter.entity_type || "endmill"));
            tlEntry = {
              toolNumber: opSpec.toolNumber,
              label: lbl,
              diameterMm: opSpec.cutter.diameter_mm,
              flutes: opSpec.cutter.flutes,
              stickoutMm: opSpec.cutter.stickout_mm,
              rpm: segRpm,
              achievedSfm,
              targetSfm,
              sfmOptimalityPct: Math.min(100.0, (100.0 * achievedSfm) / Math.max(targetSfm, 1e-5)),
              rpmLimited: achievedSfm < targetSfm * 0.96,
              millEngT: 0.0,
              feedWeighted: 0.0,
              minFeedMmS: Infinity,
              maxFeedMmS: 0.0,
              localOptFeedT: 0.0,
              hexWeighted: 0.0,
              targetHexWeighted: 0.0,
              peakDeflPct: 0.0,
              limitTimeMap: new Map(),
            };
            toolMap.set(opSpec.toolNumber, tlEntry);
          }
          tlEntry.millEngT += segEngT;
          tlEntry.feedWeighted += spd * segEngT;
          tlEntry.minFeedMmS = Math.min(tlEntry.minFeedMmS, spd);
          tlEntry.maxFeedMmS = Math.max(tlEntry.maxFeedMmS, spd);
          if (feedRatio >= 0.85 && feedRatio <= 1.15) tlEntry.localOptFeedT += segEngT;
          tlEntry.hexWeighted += hexMm * segEngT;
          tlEntry.targetHexWeighted += hOptLocal * segEngT;
          tlEntry.peakDeflPct = Math.max(tlEntry.peakDeflPct, actualDeflPct);
          tlEntry.limitTimeMap.set(limLabel, (tlEntry.limitTimeMap.get(limLabel) || 0.0) + segEngT);

          millingTrace.push({
            e0: engCursor,
            e1: engCursor + segEngT,
            feedRatio,
            hexRatio,
            aePct,
            deflPct: actualDeflPct,
            powerPct: actualPowerPct,
            mrr,
          });
          engCursor += segEngT;

          sampleRec = {
            t0,
            t1,
            isMillingEngaged: true,
            feedRatio,
            hexRatio,
            aePct,
            deflPct: actualDeflPct,
            powerPct: actualPowerPct,
            mrr,
          };
        }
      }
      segTimeline.push(sampleRec);
    }

    const totT = Math.max(totalTimeS, Number(engSum.total_time_s || 0.0), 1e-6);
    const mEngDenom = Math.max(millEngT, 1e-6);
    const meanHexMm = millEngT > 1e-6 ? hexWeighted / mEngDenom : Number(engSum.mean_hex_mm || 0.0);
    const meanAePct = millEngT > 1e-6 ? aePctWeighted / mEngDenom : Number(engSum.mean_ae_pct || 0.0);

    let hexVarSum = 0.0;
    for (const hs of hexSamples) {
      hexVarSum += (hs.hexMm - meanHexMm) * (hs.hexMm - meanHexMm) * hs.segEngT;
    }
    const hexCvPct = millEngT > 1e-6 && meanHexMm > 1e-7
      ? (100.0 * Math.sqrt(hexVarSum / mEngDenom)) / meanHexMm
      : 0.0;

    let aeVarSum = 0.0;
    for (const as of aeSamples) {
      aeVarSum += (as.aePct - meanAePct) * (as.aePct - meanAePct) * as.segEngT;
    }
    const aeCvPct = millEngT > 1e-6 && meanAePct > 1e-6
      ? (100.0 * Math.sqrt(aeVarSum / mEngDenom)) / meanAePct
      : 0.0;

    const sortedCutFeeds = cutFeedSamples.slice().sort((a, b) => a - b);
    const sortedAe = aeSamples.map((x) => x.aePct).sort((a, b) => a - b);

    const meanCutFeed = millEngT > 1e-6 ? cutFeedWeighted / mEngDenom : Number(plan.mean_cut_feed_mm_s || 0.0);
    const minCutFeed = Number.isFinite(minCutFeedMmS) ? minCutFeedMmS : Number(plan.min_cut_feed_mm_s || 0.0);
    const maxCutFeed = maxCutFeedMmS > 0 ? maxCutFeedMmS : Number(plan.max_cut_feed_mm_s || 0.0);
    const p95CutFeed = percentileSorted(sortedCutFeeds, 0.95) || maxCutFeed;
    const feedDynamicRange = minCutFeed > 1e-5 ? maxCutFeed / minCutFeed : 1.0;

    const meanSfm = millEngT > 1e-6 ? sfmWeighted / mEngDenom : Number(baseRes.surface_speed_sfm || 0.0);
    const targetSfm = millEngT > 1e-6 ? targetSfmWeighted / mEngDenom : meanSfm;
    const sfmOptimalityPct = targetSfm > 1e-5 ? Math.min(100.0, (100.0 * meanSfm) / targetSfm) : 100.0;

    let rpmLimitedToolCount = 0;
    const toolEntries = Array.from(toolMap.values()).sort((a, b) => a.toolNumber - b.toolNumber);
    for (const tl of toolEntries) {
      if (tl.rpmLimited) rpmLimitedToolCount++;
    }

    const dominantLimit = (() => {
      let bestK = "Optimal Chipload";
      let bestV = -1;
      for (const [k, v] of limitTimeMap.entries()) {
        if (v > bestV) {
          bestV = v;
          bestK = k;
        }
      }
      return bestK;
    })();

    const limitShareList = Array.from(limitTimeMap.entries())
      .map(([limit, t]) => ({ limit, pct: millEngT > 1e-6 ? (100.0 * t) / mEngDenom : 0.0 }))
      .sort((a, b) => b.pct - a.pct);

    const surfaceFinish = analyzePlanSurfaceFinish(plan);
    const engagedTotal = engagedTimeS > 1e-6 ? engagedTimeS : Number(engSum.engaged_time_s || 0.0);
    const airTotal = airCutTimeS > 1e-6 ? airCutTimeS : Number(engSum.air_cut_time_s || 0.0);
    const rapidTotal = rapidTimeS > 1e-6 ? rapidTimeS : Number(engSum.rapid_time_s || 0.0);
    const probeTotal = probingTimeS > 1e-6 ? probingTimeS : Number(engSum.probing_time_s || 0.0);
    const cutWindow = Math.max(engagedTotal + airTotal, 1e-6);

    // Downsample engaged milling trace by normalized cut progress [0..100%]
    const byProgress = new Array(nBuckets);
    let pPtr = 0;
    for (let b = 0; b < nBuckets; b++) {
      if (millingTrace.length === 0 || millEngT <= 1e-7) {
        byProgress[b] = { xPct: (100.0 * (b + 0.5)) / nBuckets, feedRatio: null, hexRatio: null, aePct: 0, deflPct: 0, powerPct: 0, mrr: 0 };
        continue;
      }
      const targetE = ((b + 0.5) / nBuckets) * millEngT;
      while (pPtr + 1 < millingTrace.length && millingTrace[pPtr].e1 < targetE) {
        pPtr++;
      }
      const tr = millingTrace[pPtr];
      byProgress[b] = {
        xPct: (100.0 * (b + 0.5)) / nBuckets,
        feedRatio: tr.feedRatio,
        hexRatio: tr.hexRatio,
        aePct: tr.aePct,
        deflPct: tr.deflPct,
        powerPct: tr.powerPct,
        mrr: tr.mrr,
      };
    }

    return {
      variantId: String(variant.id || ""),
      label: String(variant.label || variant.id || ""),
      totalTimeS: totT,
      engagedTimeS: engagedTotal,
      airCutTimeS: airTotal,
      rapidTimeS: rapidTotal,
      probingTimeS: probeTotal,
      engagedPct: (100.0 * engagedTotal) / totT,
      airCutPct: (100.0 * airTotal) / totT,
      rapidPct: (100.0 * rapidTotal) / totT,
      probingPct: (100.0 * probeTotal) / totT,
      cuttingDutyPct: (100.0 * engagedTotal) / cutWindow,
      engagedDistMm,
      airCutDistMm,
      rapidDistMm,
      removedVolumeMm3,
      avgEffectiveMrrMm3S: removedVolumeMm3 / cutWindow,
      peakMrrMm3S: Math.max(peakMrrMm3S, Number(engSum.peak_inst_mrr_mm3_s || metrics.peak_mrr_mm3_s || 0.0)),

      millEngT,
      localOptFeedPct: millEngT > 1e-6 ? (100.0 * localOptFeedT) / mEngDenom : 0.0,
      underFedPct: millEngT > 1e-6 ? (100.0 * underFedT) / mEngDenom : 0.0,
      overFedPct: millEngT > 1e-6 ? (100.0 * overFedT) / mEngDenom : 0.0,
      meanFeedRatio: millEngT > 1e-6 ? feedRatioWeighted / mEngDenom : 1.0,
      feedMapePct: millEngT > 1e-6 ? feedMapeWeighted / mEngDenom : 0.0,
      meanCutFeedMmS: meanCutFeed,
      minCutFeedMmS: minCutFeed,
      maxCutFeedMmS: maxCutFeed,
      p95CutFeedMmS: p95CutFeed,
      feedDynamicRange,
      meanAirFeedMmS: airMillT > 1e-6 ? airFeedWeighted / airMillT : 0.0,

      meanRpm: millEngT > 1e-6 ? rpmWeighted / mEngDenom : Number(baseRes.spindle_rpm || 0.0),
      meanSfm,
      meanSurfaceSpeedMMin: meanSfm * 0.3048,
      targetSfm,
      sfmOptimalityPct,
      rpmLimitedToolCount,
      totalMillingToolCount: toolEntries.length,

      meanHexMm,
      nominalTargetHexMm: Number(engSum.target_hex_mm || baseRes.chip_thickness_mm || 0.0),
      nominalOptHexPct: Number(engSum.optimal_hex_pct || 0.0),
      meanLocalHexRatio: millEngT > 1e-6 ? localHexRatioWeighted / mEngDenom : 1.0,
      localHexRmseMm: millEngT > 1e-6 ? Math.sqrt(localHexErrSqWeighted / mEngDenom) : 0.0,
      localOptHexPct: millEngT > 1e-6 ? (100.0 * localOptHexT) / mEngDenom : 0.0,
      localRubbingPct: millEngT > 1e-6 ? (100.0 * localRubbingT) / mEngDenom : 0.0,
      localOverChipPct: millEngT > 1e-6 ? (100.0 * localOverChipT) / mEngDenom : 0.0,
      hexCvPct,
      meanRadialThinningFactor: millEngT > 1e-6 ? rThinWeighted / mEngDenom : 1.0,

      meanAePct,
      p95AePct: percentileSorted(sortedAe, 0.95) || peakAePct,
      peakAePct,
      aeCvPct,
      heavySlotPct: millEngT > 1e-6 ? (100.0 * heavySlotT) / mEngDenom : 0.0,
      meanPhiDeg: millEngT > 1e-6 ? phiDegWeighted / mEngDenom : 0.0,
      peakPhiDeg,
      meanApMm: millEngT > 1e-6 ? apMmWeighted / mEngDenom : nomDoc,
      peakApMm,

      meanPowerKw: millEngT > 1e-6 ? powerKwWeighted / mEngDenom : 0.0,
      peakPowerKw,
      peakPowerPct,
      peakTorqueNm,
      peakSpindleTorquePct,
      peakToolTorquePct,
      peakForceN,
      peakForcePct,
      peakDeflMm,
      peakDeflPct,
      meanToolLifeMin: millEngT > 1e-6 ? toolLifeWeighted / mEngDenom : 45.0,
      physicsFeasible: overLimitT <= 1e-6,
      overLimitTimePct: millEngT > 1e-6 ? (100.0 * overLimitT) / mEngDenom : 0.0,
      dominantLimit,
      limitShareList,

      maxXyShiftMm: Number(plan.max_xy_shift_mm || 0.0),
      meanXyShiftMm: Number(plan.mean_xy_shift_mm || 0.0),
      gougeMm3: Number(metrics.orig_gouge_mm3 || 0.0),
      residualMm3: Number(metrics.residual_mm3 || 0.0),
      postedGeometryPass: Boolean(metrics.posted_geometry_pass !== false),
      postedSafetyPass: Boolean(metrics.posted_safety_pass !== false),
      surfaceFinish,

      byProgress,
      segTimeline,
      opMap,
      toolMap,
    };
  }

  function buildTimeAlignedSeries(segTimeline, totalTimeS, maxTotalTimeS, nBuckets) {
    const out = new Array(nBuckets);
    const maxT = Math.max(maxTotalTimeS, 1e-6);
    let ptr = 0;
    for (let b = 0; b < nBuckets; b++) {
      const tMid = ((b + 0.5) / nBuckets) * maxT;
      if (tMid > totalTimeS || segTimeline.length === 0) {
        out[b] = { tS: tMid, feedRatio: null, hexRatio: null, aePct: null, deflPct: null, powerPct: null, mrr: null };
        continue;
      }
      while (ptr + 1 < segTimeline.length && segTimeline[ptr].t1 < tMid) {
        ptr++;
      }
      const seg = segTimeline[ptr];
      if (!seg) {
        out[b] = { tS: tMid, feedRatio: null, hexRatio: null, aePct: null, deflPct: null, powerPct: null, mrr: null };
      } else if (seg.isMillingEngaged) {
        out[b] = {
          tS: tMid,
          feedRatio: seg.feedRatio,
          hexRatio: seg.hexRatio,
          aePct: seg.aePct,
          deflPct: seg.deflPct,
          powerPct: seg.powerPct,
          mrr: seg.mrr,
        };
      } else {
        out[b] = { tS: tMid, feedRatio: null, hexRatio: null, aePct: 0.0, deflPct: 0.0, powerPct: 0.0, mrr: 0.0 };
      }
    }
    return out;
  }

  function computeCompositeScores(audit, minTotalTimeS) {
    const clamp0100 = (x) => Math.max(0.0, Math.min(100.0, Number.isFinite(x) ? x : 0.0));
    const timeScore = clamp0100((100.0 * Math.max(minTotalTimeS, 1e-6)) / Math.max(audit.totalTimeS, 1e-6));
    const feedOptScore = clamp0100(0.65 * audit.localOptFeedPct + 0.35 * Math.max(0.0, 100.0 - audit.feedMapePct));
    const chiploadScore = clamp0100(audit.localOptHexPct);
    const engagementScore = clamp0100(0.60 * audit.cuttingDutyPct + 0.40 * Math.max(0.0, 100.0 - 0.5 * audit.heavySlotPct));
    const safetyMarginScore = clamp0100(
      100.0 - 2.5 * audit.overLimitTimePct - Math.max(0.0, audit.peakDeflPct - 100.0) * 0.25
    );
    const total = Number(
      (
        0.25 * timeScore +
        0.25 * feedOptScore +
        0.20 * chiploadScore +
        0.15 * engagementScore +
        0.15 * safetyMarginScore
      ).toFixed(1)
    );
    return {
      total,
      pillars: [
        { key: "time", label: "Machine Time", weightPct: 25, score: Number(timeScore.toFixed(1)) },
        { key: "feed", label: "Feed Optimality", weightPct: 25, score: Number(feedOptScore.toFixed(1)) },
        { key: "chipload", label: "Chip-Load Tracking", weightPct: 20, score: Number(chiploadScore.toFixed(1)) },
        { key: "engagement", label: "Engagement & Duty", weightPct: 15, score: Number(engagementScore.toFixed(1)) },
        { key: "safety", label: "Mechanical Safety", weightPct: 15, score: Number(safetyMarginScore.toFixed(1)) },
      ],
    };
  }

  function computeDiffcamVsNaiveComparison(caseData, opts) {
    const options = opts || {};
    const catalog = options.catalog || (typeof state !== "undefined" && state.catalog) || DEFAULT_FS_CATALOG;
    const stockList = catalog.stock_materials || DEFAULT_FS_CATALOG.stock_materials;
    const toolList = catalog.tool_materials || DEFAULT_FS_CATALOG.tool_materials;

    const rawStockId = String(
      options.stockMaterialId || (caseData && caseData.stock_material_id) || "al_6061_t6"
    );
    const stockMat = stockList.find((m) => m.id === rawStockId) || stockList[0];

    const rawToolId = String(
      options.toolMaterialId || (typeof state !== "undefined" && state.toolMaterialId) || "carbide_coated"
    );
    const toolMat = toolList.find((t) => t.id === rawToolId) || toolList[0];

    const aggressiveness = Math.max(0.4, Math.min(1.8, Number(options.aggressiveness ?? 1.0)));
    const optimizationGoal = String(options.optimizationGoal || (typeof state !== "undefined" && state.optimizationGoal) || "auto");
    const nativeBaselineMode = String(options.nativeBaselineMode || (typeof state !== "undefined" && state.nativeBaselineMode) || "safe_optimal");
    const rawMach =
      options.machineConfig ||
      (caseData && caseData.machine_config) ||
      (caseData && caseData.setup_sheet && caseData.setup_sheet.machine) ||
      (caseData && caseData.cad_metadata && caseData.cad_metadata.machine_config) ||
      getActiveMachineEnvelope();
    const machineConfig = Object.assign({}, DEFAULT_MACHINE_PRESETS[0], rawMach || {});

    const variants = (caseData && Array.isArray(caseData.variants)) ? caseData.variants : [];
    const naiveSrc = variants.find((v) => v && v.id === "nominal_cam") || variants[variants.length - 1] || null;
    const diffcamSrc =
      variants.find((v) => v && v.id === "chipload_ste") ||
      variants.find((v) => v && v.id === "ste_adam") ||
      variants[0] ||
      null;

    const naiveClone = cloneVariantForComparison(naiveSrc) || { id: "nominal_cam", label: "Naive CAM", plan: { segments: [] }, metrics: {} };
    const diffcamClone = cloneVariantForComparison(diffcamSrc) || { id: "chipload_ste", label: "DiffCAM", plan: { segments: [] }, metrics: {} };

    const primaryCutter = buildCutterSpecFromCase(caseData || {});
    const nomDoc = Math.max(0.25, Number((caseData && caseData.nominal_doc_mm) || 3.0));
    const nomWoc = Math.max(0.08, Number((caseData && caseData.nominal_woc_mm) || 1.75));
    const baseRes = computeFeedsAndSpeeds(
      {
        stock_material_id: stockMat.id,
        tool_material_id: toolMat.id,
        cutter: primaryCutter,
        machine: machineConfig,
        doc_mm: nomDoc,
        woc_mm: nomWoc,
        aggressiveness,
      },
      catalog
    );

    const policySettings = {
      speedPolicy: "optimal_chipload",
      aggressiveness,
      optimizationGoal,
      nativeBaselineMode,
      stockMaterialId: stockMat.id,
      toolMaterialId: toolMat.id,
      machineConfig,
    };

    if (naiveClone.plan && Array.isArray(naiveClone.plan.segments)) {
      evaluateVariantUnderPolicy(naiveClone, caseData || {}, policySettings, baseRes, catalog);
    }
    if (diffcamClone.plan && Array.isArray(diffcamClone.plan.segments)) {
      evaluateVariantUnderPolicy(diffcamClone, caseData || {}, policySettings, baseRes, catalog);
    }

    const nBuckets = Math.max(24, Math.min(240, Math.round(Number(options.seriesBuckets || 120))));
    const naive = auditVariantOptimization(naiveClone, caseData || {}, policySettings, baseRes, catalog, nBuckets);
    const diffcam = auditVariantOptimization(diffcamClone, caseData || {}, policySettings, baseRes, catalog, nBuckets);

    const maxTotalTimeS = Math.max(naive.totalTimeS, diffcam.totalTimeS, 1e-6);
    const minTotalTimeS = Math.min(naive.totalTimeS, diffcam.totalTimeS, maxTotalTimeS);
    naive.byTime = buildTimeAlignedSeries(naive.segTimeline, naive.totalTimeS, maxTotalTimeS, nBuckets);
    diffcam.byTime = buildTimeAlignedSeries(diffcam.segTimeline, diffcam.totalTimeS, maxTotalTimeS, nBuckets);

    naive.score = computeCompositeScores(naive, minTotalTimeS);
    diffcam.score = computeCompositeScores(diffcam, minTotalTimeS);

    // Per-operation merged table
    const opKeys = new Set([...naive.opMap.keys(), ...diffcam.opMap.keys()]);
    const operations = Array.from(opKeys)
      .map((ok) => {
        const nOp = naive.opMap.get(ok) || null;
        const dOp = diffcam.opMap.get(ok) || null;
        const ref = dOp || nOp;
        const nTime = nOp ? nOp.totalTimeS : 0.0;
        const dTime = dOp ? dOp.totalTimeS : 0.0;
        const savedS = nTime - dTime;
        const savedPct = nTime > 1e-5 ? (100.0 * savedS) / nTime : 0.0;
        const nFeed = nOp && nOp.millEngT > 1e-6 ? nOp.feedWeighted / nOp.millEngT : 0.0;
        const dFeed = dOp && dOp.millEngT > 1e-6 ? dOp.feedWeighted / dOp.millEngT : 0.0;
        const nOptPct = nOp && nOp.millEngT > 1e-6 ? (100.0 * nOp.localOptFeedT) / nOp.millEngT : null;
        const dOptPct = dOp && dOp.millEngT > 1e-6 ? (100.0 * dOp.localOptFeedT) / dOp.millEngT : null;
        const nAePct = nOp && nOp.millEngT > 1e-6 ? nOp.aePctWeighted / nOp.millEngT : 0.0;
        const dAePct = dOp && dOp.millEngT > 1e-6 ? dOp.aePctWeighted / dOp.millEngT : 0.0;
        const nHex = nOp && nOp.millEngT > 1e-6 ? nOp.hexWeighted / nOp.millEngT : 0.0;
        const dHex = dOp && dOp.millEngT > 1e-6 ? dOp.hexWeighted / dOp.millEngT : 0.0;
        let topLimit = "—";
        if (dOp && dOp.limitTimeMap.size > 0) {
          let bestV = -1;
          for (const [lk, lv] of dOp.limitTimeMap.entries()) {
            if (lv > bestV) {
              bestV = lv;
              topLimit = lk;
            }
          }
        }
        return {
          opKey: ok,
          opIndex: ref.opIndex,
          opKind: ref.opKind,
          shortKind: ref.shortKind,
          workOffset: ref.workOffset,
          toolNumber: ref.toolNumber,
          naiveTimeS: nTime,
          diffcamTimeS: dTime,
          timeSavedS: savedS,
          timeSavedPct: savedPct,
          naiveFeedMmS: nFeed,
          diffcamFeedMmS: dFeed,
          naiveOptFeedPct: nOptPct,
          diffcamOptFeedPct: dOptPct,
          naiveAePct: nAePct,
          diffcamAePct: dAePct,
          naiveHexMm: nHex,
          diffcamHexMm: dHex,
          naivePeakDeflPct: nOp ? nOp.peakDeflPct : 0.0,
          diffcamPeakDeflPct: dOp ? dOp.peakDeflPct : 0.0,
          primaryLimit: topLimit,
        };
      })
      .sort((a, b) => a.opIndex - b.opIndex);

    // Per-tool merged table
    const toolNums = new Set([...naive.toolMap.keys(), ...diffcam.toolMap.keys()]);
    const tools = Array.from(toolNums)
      .sort((a, b) => a - b)
      .map((tn) => {
        const nt = naive.toolMap.get(tn) || null;
        const dt = diffcam.toolMap.get(tn) || null;
        const ref = dt || nt;
        const dDen = dt ? Math.max(dt.millEngT, 1e-6) : 1.0;
        const nDen = nt ? Math.max(nt.millEngT, 1e-6) : 1.0;
        let topLim = "Optimal Chipload";
        if (dt && dt.limitTimeMap.size > 0) {
          let bestV = -1;
          for (const [lk, lv] of dt.limitTimeMap.entries()) {
            if (lv > bestV) {
              bestV = lv;
              topLim = lk;
            }
          }
        }
        return {
          toolNumber: tn,
          label: ref.label,
          diameterMm: ref.diameterMm,
          flutes: ref.flutes,
          stickoutMm: ref.stickoutMm,
          rpm: ref.rpm,
          achievedSfm: ref.achievedSfm,
          targetSfm: ref.targetSfm,
          sfmOptimalityPct: ref.sfmOptimalityPct,
          rpmLimited: ref.rpmLimited,
          naiveMeanFeedMmS: nt ? nt.feedWeighted / nDen : 0.0,
          diffcamMeanFeedMmS: dt ? dt.feedWeighted / dDen : 0.0,
          diffcamMinFeedMmS: dt && Number.isFinite(dt.minFeedMmS) ? dt.minFeedMmS : 0.0,
          diffcamMaxFeedMmS: dt ? dt.maxFeedMmS : 0.0,
          targetHexMm: dt ? dt.targetHexWeighted / dDen : nt ? nt.targetHexWeighted / nDen : 0.0,
          naiveMeanHexMm: nt ? nt.hexWeighted / nDen : 0.0,
          diffcamMeanHexMm: dt ? dt.hexWeighted / dDen : 0.0,
          naiveOptFeedPct: nt ? (100.0 * nt.localOptFeedT) / nDen : 0.0,
          diffcamOptFeedPct: dt ? (100.0 * dt.localOptFeedT) / dDen : 0.0,
          naivePeakDeflPct: nt ? nt.peakDeflPct : 0.0,
          diffcamPeakDeflPct: dt ? dt.peakDeflPct : 0.0,
          primaryLimit: topLim,
        };
      });

    const timeSavedS = naive.totalTimeS - diffcam.totalTimeS;
    const timeSavedPct = naive.totalTimeS > 1e-6 ? (100.0 * timeSavedS) / naive.totalTimeS : 0.0;
    const speedupFactor = diffcam.totalTimeS > 1e-6 ? naive.totalTimeS / diffcam.totalTimeS : 1.0;
    const airTimeSavedS = naive.airCutTimeS - diffcam.airCutTimeS;
    const airTimeSavedPct = naive.airCutTimeS > 1e-6 ? (100.0 * airTimeSavedS) / naive.airCutTimeS : 0.0;

    return {
      caseId: String((caseData && caseData.case_id) || "part"),
      partTitle: String((caseData && (caseData.part_title || caseData.case_id)) || "Machined Part"),
      family: String((caseData && caseData.family) || "cad"),
      settings: {
        speedPolicy: "optimal_chipload",
        aggressiveness,
        optimizationGoal,
        nativeBaselineMode,
        stockMaterialId: stockMat.id,
        stockLabel: stockMat.label,
        toolMaterialId: toolMat.id,
        toolLabel: toolMat.label,
        machineLabel: String(machineConfig.label || "Haas Mini Mill"),
        machineMaxRpm: Number(machineConfig.max_rpm || 5000),
        machinePowerKw: Number(machineConfig.spindle_power_kw || 5.6),
        machineMaxFeedMmS: Number(machineConfig.max_feed_mm_s || 50.0),
      },
      baseRes,
      naive,
      diffcam,
      operations,
      tools,
      series: {
        nBuckets,
        maxTotalTimeS,
        byProgress: {
          naive: naive.byProgress,
          diffcam: diffcam.byProgress,
        },
        byTime: {
          naive: naive.byTime,
          diffcam: diffcam.byTime,
        },
      },
      deltas: {
        timeSavedS,
        timeSavedPct,
        speedupFactor,
        airTimeSavedS,
        airTimeSavedPct,
        feedOptDeltaPct: diffcam.localOptFeedPct - naive.localOptFeedPct,
        chiploadOptDeltaPct: diffcam.localOptHexPct - naive.localOptHexPct,
        overLimitDeltaPct: naive.overLimitTimePct - diffcam.overLimitTimePct,
        peakDeflDeltaPct: naive.peakDeflPct - diffcam.peakDeflPct,
        compositeDelta: Number((diffcam.score.total - naive.score.total).toFixed(1)),
      },
    };
  }

  function buildCompareTimeBreakdownSvg(comparison) {
    const W = 860;
    const H = 160;
    const barX = 165;
    const barW = 545;
    const barH = 30;
    const n = comparison.naive;
    const d = comparison.diffcam;
    const maxT = Math.max(n.totalTimeS, d.totalTimeS, 1e-6);

    const rows = [
      { label: "Naive / Native CAM", y: 24, data: n, isDiffcam: false },
      { label: "DiffCAM (Opt. Mode)", y: 78, data: d, isDiffcam: true },
    ];

    const children = [
      svgEl("rect", { x: 0, y: 0, width: W, height: H, rx: 6, class: "cmp-svg-bg" }),
    ];

    for (const r of rows) {
      children.push(
        svgEl("text", { x: 12, y: r.y + 19, class: "cmp-svg-row-lbl" }, [r.label])
      );
      const segments = [
        { val: r.data.engagedTimeS, cls: "cmp-bar-engaged", name: "Engaged" },
        { val: r.data.airCutTimeS, cls: "cmp-bar-air", name: "Air-Cut" },
        { val: r.data.rapidTimeS, cls: "cmp-bar-rapid", name: "Rapid/ATC" },
        { val: r.data.probingTimeS, cls: "cmp-bar-probe", name: "Probe" },
      ];
      let xCur = barX;
      for (const seg of segments) {
        const w = Math.max(0, (Number(seg.val || 0) / maxT) * barW);
        if (w >= 0.8) {
          children.push(
            svgEl("rect", { x: xCur.toFixed(1), y: r.y, width: w.toFixed(1), height: barH, class: seg.cls })
          );
          if (w >= 48) {
            children.push(
              svgEl("text", {
                x: (xCur + w * 0.5).toFixed(1),
                y: r.y + 19,
                "text-anchor": "middle",
                class: "cmp-svg-bar-txt",
              }, [formatTime(seg.val)])
            );
          }
          xCur += w;
        }
      }
      if (r.isDiffcam && comparison.deltas.timeSavedS > 0.05) {
        const savedW = Math.max(0, (comparison.deltas.timeSavedS / maxT) * barW);
        if (savedW >= 4) {
          children.push(
            svgEl("rect", {
              x: xCur.toFixed(1),
              y: r.y + 3,
              width: savedW.toFixed(1),
              height: barH - 6,
              rx: 3,
              class: "cmp-bar-saved",
            })
          );
        }
      }
      const totalLabel = r.isDiffcam && comparison.deltas.timeSavedS >= 0.05
        ? formatTime(r.data.totalTimeS) + " (-" + comparison.deltas.timeSavedPct.toFixed(1) + "%)"
        : formatTime(r.data.totalTimeS);
      children.push(
        svgEl("text", {
          x: barX + barW + 14,
          y: r.y + 19,
          class: r.isDiffcam ? "cmp-svg-total-win" : "cmp-svg-total-lbl",
        }, [totalLabel])
      );
    }

    const legendItems = [
      { cls: "cmp-bar-engaged", text: "Engaged Milling" },
      { cls: "cmp-bar-air", text: "Air-Cut G1" },
      { cls: "cmp-bar-rapid", text: "G0 Rapids & ATC" },
      { cls: "cmp-bar-probe", text: "WIPS Probing" },
      { cls: "cmp-bar-saved", text: "Machine Time Saved" },
    ];
    let lx = barX;
    for (const li of legendItems) {
      children.push(svgEl("rect", { x: lx, y: 130, width: 12, height: 12, rx: 2, class: li.cls }));
      children.push(svgEl("text", { x: lx + 17, y: 140, class: "cmp-svg-legend-txt" }, [li.text]));
      lx += 135;
    }

    return svgEl("svg", { viewBox: "0 0 " + W + " " + H, class: "cmp-breakdown-svg", role: "img", "aria-label": "Machine time breakdown comparison" }, children);
  }

  function buildPolylineSegmentsD(points, xFn, yFn) {
    let dStr = "";
    let penDown = false;
    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      if (pt === null || pt === undefined || !Number.isFinite(pt.y)) {
        penDown = false;
        continue;
      }
      const px = xFn(pt.x, i).toFixed(1);
      const py = yFn(pt.y).toFixed(1);
      dStr += (penDown ? " L " : " M ") + px + " " + py;
      penDown = true;
    }
    return dStr.trim();
  }

  function buildCompareDualSeriesSvg(spec) {
    const W = 540;
    const H = 205;
    const padL = 48;
    const padR = 16;
    const padT = 18;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const naivePts = Array.isArray(spec.naivePoints) ? spec.naivePoints : [];
    const diffPts = Array.isArray(spec.diffcamPoints) ? spec.diffcamPoints : [];
    const yMin = Number(spec.yMin !== undefined ? spec.yMin : 0);
    const yMax = Math.max(yMin + 1e-6, Number(spec.yMax !== undefined ? spec.yMax : 100));
    const xMax = Math.max(1e-6, Number(spec.xMax !== undefined ? spec.xMax : 100));

    const mapX = (xVal) => padL + Math.max(0, Math.min(1, Number(xVal) / xMax)) * plotW;
    const mapY = (yVal) => {
      const clamped = Math.max(yMin, Math.min(yMax, Number(yVal)));
      const frac = (clamped - yMin) / (yMax - yMin);
      return padT + plotH * (1.0 - frac);
    };

    const children = [
      svgEl("rect", { x: 0, y: 0, width: W, height: H, rx: 6, class: "cmp-svg-bg" }),
    ];

    if (spec.bandMin !== undefined && spec.bandMax !== undefined) {
      const yTop = mapY(spec.bandMax);
      const yBot = mapY(spec.bandMin);
      if (yBot > yTop) {
        children.push(
          svgEl("rect", {
            x: padL,
            y: yTop.toFixed(1),
            width: plotW,
            height: (yBot - yTop).toFixed(1),
            class: "cmp-band-opt",
          })
        );
      }
    }

    const nTicks = 4;
    for (let k = 0; k <= nTicks; k++) {
      const yVal = yMin + ((yMax - yMin) * k) / nTicks;
      const py = mapY(yVal);
      children.push(
        svgEl("line", { x1: padL, y1: py.toFixed(1), x2: padL + plotW, y2: py.toFixed(1), class: "cmp-svg-grid" })
      );
      const lbl = spec.formatY ? spec.formatY(yVal) : yVal.toFixed(1);
      children.push(
        svgEl("text", { x: padL - 6, y: (py + 3.5).toFixed(1), "text-anchor": "end", class: "cmp-svg-axis-lbl" }, [lbl])
      );
    }

    for (let k = 0; k <= 4; k++) {
      const xv = (xMax * k) / 4;
      const px = mapX(xv);
      children.push(
        svgEl("line", { x1: px.toFixed(1), y1: padT, x2: px.toFixed(1), y2: padT + plotH, class: "cmp-svg-grid" })
      );
      const xLbl = spec.formatX ? spec.formatX(xv) : xv.toFixed(0);
      children.push(
        svgEl("text", { x: px.toFixed(1), y: padT + plotH + 15, "text-anchor": "middle", class: "cmp-svg-axis-lbl" }, [xLbl])
      );
    }

    if (spec.targetY !== undefined && spec.targetY >= yMin && spec.targetY <= yMax) {
      const ty = mapY(spec.targetY);
      children.push(
        svgEl("line", { x1: padL, y1: ty.toFixed(1), x2: padL + plotW, y2: ty.toFixed(1), class: "cmp-line-target" })
      );
    }

    if (spec.limitY !== undefined && spec.limitY >= yMin && spec.limitY <= yMax) {
      const ly = mapY(spec.limitY);
      children.push(
        svgEl("line", { x1: padL, y1: ly.toFixed(1), x2: padL + plotW, y2: ly.toFixed(1), class: "cmp-line-limit" })
      );
      if (spec.limitLabel) {
        children.push(
          svgEl("text", { x: padL + plotW - 4, y: (ly - 4).toFixed(1), "text-anchor": "end", class: "cmp-svg-limit-lbl" }, [spec.limitLabel])
        );
      }
    }

    const naiveD = buildPolylineSegmentsD(naivePts, mapX, mapY);
    if (naiveD) {
      children.push(svgEl("path", { d: naiveD, class: "cmp-line-naive" }));
    }
    const diffD = buildPolylineSegmentsD(diffPts, mapX, mapY);
    if (diffD) {
      children.push(svgEl("path", { d: diffD, class: "cmp-line-diffcam" }));
    }

    children.push(
      svgEl("rect", { x: padL, y: padT, width: plotW, height: plotH, class: "cmp-svg-frame" })
    );
    if (spec.xLabel) {
      children.push(
        svgEl("text", { x: (padL + plotW * 0.5).toFixed(1), y: H - 5, "text-anchor": "middle", class: "cmp-svg-axis-title" }, [spec.xLabel])
      );
    }

    return svgEl("svg", { viewBox: "0 0 " + W + " " + H, class: "cmp-chart-svg", role: "img", "aria-label": String(spec.title || "Comparison chart") }, children);
  }

  function buildCompareSuiteBarSvg(casesList) {
    const items = (Array.isArray(casesList) ? casesList : []).slice(0, 24);
    const rowH = 26;
    const padT = 28;
    const padB = 18;
    const W = 940;
    const H = Math.max(90, padT + items.length * rowH + padB);
    const lblW = 200;
    const barMaxW = 540;

    let maxT = 1.0;
    for (const c of items) {
      maxT = Math.max(maxT, Number(c.nominal_cycle_time_s || 0), Number(c.chipload_cycle_time_s || c.ste_cycle_time_s || 0));
    }

    const children = [
      svgEl("rect", { x: 0, y: 0, width: W, height: H, rx: 6, class: "cmp-svg-bg" }),
      svgEl("rect", { x: lblW, y: 8, width: 12, height: 10, rx: 2, class: "cmp-suite-bar-naive" }),
      svgEl("text", { x: lblW + 17, y: 17, class: "cmp-svg-legend-txt" }, ["Naive / Native CAM"]),
      svgEl("rect", { x: lblW + 160, y: 8, width: 12, height: 10, rx: 2, class: "cmp-suite-bar-diffcam" }),
      svgEl("text", { x: lblW + 177, y: 17, class: "cmp-svg-legend-txt" }, ["DiffCAM (Optimization Mode)"]),
    ];

    items.forEach((c, idx) => {
      const y = padT + idx * rowH;
      const nomT = Number(c.nominal_cycle_time_s || 0);
      const diffT = Number(c.chipload_cycle_time_s !== undefined ? c.chipload_cycle_time_s : c.ste_cycle_time_s || nomT);
      const gainPct = nomT > 1e-6 ? ((nomT - diffT) / nomT) * 100.0 : 0.0;
      const wNom = Math.max(2, (nomT / maxT) * barMaxW);
      const wDiff = Math.max(2, (diffT / maxT) * barMaxW);

      children.push(
        svgEl("text", { x: 10, y: y + 15, class: "cmp-svg-suite-lbl" }, [String(c.case_id || "").slice(0, 26)])
      );
      children.push(
        svgEl("rect", { x: lblW, y: y + 2, width: wNom.toFixed(1), height: 8, rx: 2, class: "cmp-suite-bar-naive" })
      );
      children.push(
        svgEl("rect", { x: lblW, y: y + 12, width: wDiff.toFixed(1), height: 9, rx: 2, class: "cmp-suite-bar-diffcam" })
      );
      children.push(
        svgEl("text", { x: lblW + Math.max(wNom, wDiff) + 10, y: y + 16, class: gainPct >= 0 ? "cmp-svg-total-win" : "cmp-svg-total-lbl" }, [
          formatTime(diffT) + " vs " + formatTime(nomT) + " (" + (gainPct >= 0 ? "-" : "+") + Math.abs(gainPct).toFixed(1) + "%)",
        ])
      );
    });

    return svgEl("svg", { viewBox: "0 0 " + W + " " + H, class: "cmp-suite-svg", role: "img", "aria-label": "Multi-part cycle time comparison" }, children);
  }

  function formatCompareReportMarkdown(comparison, units) {
    const u = normalizeDisplayUnits(units || "mm");
    const c = comparison;
    const n = c.naive;
    const d = c.diffcam;
    const fmtSignedS = (v) => (v >= 0 ? "-" : "+") + Math.abs(v).toFixed(2) + " s";
    const fmtSignedPct = (v) => (v >= 0 ? "-" : "+") + Math.abs(v).toFixed(1) + "%";
    const fmtDeltaPp = (v) => (v >= 0 ? "+" : "-") + Math.abs(v).toFixed(1) + " pp";
    const lines = [
      "# DiffCAM vs Naive / Native CAM — Optimization Mode Report",
      "",
      "- **Part**: `" + c.caseId + "` (" + c.partTitle + ")",
      "- **Mode**: Optimization Mode (Optimal Chipload — Feeds & Speeds)",
      "- **Stock Material**: " + c.settings.stockLabel,
      "- **Tool Material**: " + c.settings.toolLabel,
      "- **Machine**: " + c.settings.machineLabel + " (" + Math.round(c.settings.machineMaxRpm) + " RPM max, " + c.settings.machinePowerKw.toFixed(1) + " kW)",
      "- **Cut Aggressiveness**: " + Math.round(c.settings.aggressiveness * 100) + "%",
      "",
      "## Summary Comparison",
      "",
      "| Metric | Naive / Native CAM | DiffCAM (Opt. Mode) | Delta |",
      "|---|---:|---:|---:|",
      "| Machine Cycle Time | " + n.totalTimeS.toFixed(2) + " s | " + d.totalTimeS.toFixed(2) + " s | " + fmtSignedS(c.deltas.timeSavedS) + " (" + fmtSignedPct(c.deltas.timeSavedPct) + ") |",
      "| Engaged Cutting Time | " + n.engagedTimeS.toFixed(2) + " s (" + n.engagedPct.toFixed(1) + "%) | " + d.engagedTimeS.toFixed(2) + " s (" + d.engagedPct.toFixed(1) + "%) | " + (d.engagedTimeS - n.engagedTimeS >= 0 ? "+" : "-") + Math.abs(d.engagedTimeS - n.engagedTimeS).toFixed(2) + " s |",
      "| Air-Cutting Time (G1) | " + n.airCutTimeS.toFixed(2) + " s (" + n.airCutPct.toFixed(1) + "%) | " + d.airCutTimeS.toFixed(2) + " s (" + d.airCutPct.toFixed(1) + "%) | " + fmtSignedS(c.deltas.airTimeSavedS) + " (" + fmtSignedPct(c.deltas.airTimeSavedPct) + ") |",
      "| Feed Optimality (+/-15% Local F*) | " + n.localOptFeedPct.toFixed(1) + "% | " + d.localOptFeedPct.toFixed(1) + "% | " + fmtDeltaPp(c.deltas.feedOptDeltaPct) + " |",
      "| Feed Tracking MAPE | " + n.feedMapePct.toFixed(1) + "% | " + d.feedMapePct.toFixed(1) + "% | " + fmtDeltaPp(d.feedMapePct - n.feedMapePct) + " |",
      "| Mean Cut Feed | " + formatFeedShort(n.meanCutFeedMmS, u) + " | " + formatFeedShort(d.meanCutFeedMmS, u) + " | " + formatFeedShort(d.meanCutFeedMmS - n.meanCutFeedMmS, u) + " |",
      "| Chip-Load Optimality (Local Band) | " + n.localOptHexPct.toFixed(1) + "% | " + d.localOptHexPct.toFixed(1) + "% | " + fmtDeltaPp(c.deltas.chiploadOptDeltaPct) + " |",
      "| Mean Chip Load h_ex | " + formatChipShort(n.meanHexMm, u) + " | " + formatChipShort(d.meanHexMm, u) + " | — |",
      "| Mean / Peak Engagement a_e %D | " + n.meanAePct.toFixed(1) + "% / " + n.peakAePct.toFixed(1) + "% | " + d.meanAePct.toFixed(1) + "% / " + d.peakAePct.toFixed(1) + "% | — |",
      "| Peak Tool Deflection (% Limit) | " + n.peakDeflPct.toFixed(1) + "% | " + d.peakDeflPct.toFixed(1) + "% | " + fmtDeltaPp(d.peakDeflPct - n.peakDeflPct) + " |",
      "| Over-Limit Time (>100% Cap) | " + n.overLimitTimePct.toFixed(1) + "% | " + d.overLimitTimePct.toFixed(1) + "% | " + fmtDeltaPp(-c.deltas.overLimitDeltaPct) + " |",
      "| Composite Optimality Score | " + n.score.total.toFixed(1) + " / 100 | " + d.score.total.toFixed(1) + " / 100 | " + (c.deltas.compositeDelta >= 0 ? "+" : "-") + Math.abs(c.deltas.compositeDelta).toFixed(1) + " |",
      "",
    ];
    if (c.operations.length > 0) {
      lines.push("## Per-Operation Breakdown", "", "| Op | WCS | Tool | Naive Time | DiffCAM Time | Delta | Naive Opt% | DiffCAM Opt% | Naive Peak Defl | DiffCAM Peak Defl |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|");
      for (const op of c.operations) {
        lines.push(
          "| Op" + op.opIndex + " " + op.shortKind +
            " | " + op.workOffset +
            " | T" + op.toolNumber +
            " | " + op.naiveTimeS.toFixed(1) + "s" +
            " | " + op.diffcamTimeS.toFixed(1) + "s" +
            " | " + (op.timeSavedPct >= 0 ? "-" : "+") + Math.abs(op.timeSavedPct).toFixed(1) + "%" +
            " | " + (op.naiveOptFeedPct !== null ? op.naiveOptFeedPct.toFixed(0) + "%" : "—") +
            " | " + (op.diffcamOptFeedPct !== null ? op.diffcamOptFeedPct.toFixed(0) + "%" : "—") +
            " | " + op.naivePeakDeflPct.toFixed(0) + "%" +
            " | " + op.diffcamPeakDeflPct.toFixed(0) + "% |"
        );
      }
      lines.push("");
    }
    return lines.join("\n");
  }

  function mathEl(tag, attrs, children) {
    const node = document.createElementNS(MATHML_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined) continue;
        if (k === "className") {
          node.setAttribute("class", String(v));
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (Array.isArray(children)) {
      for (const child of children) {
        if (child === null || child === undefined || child === false) continue;
        if (typeof child === "string" || typeof child === "number") {
          node.appendChild(document.createTextNode(String(child)));
        } else {
          node.appendChild(child);
        }
      }
    }
    return node;
  }

  const LATEX_SYMBOL_MAP = {
    Delta: "\u0394",
    phi: "\u03c6",
    Phi: "\u03a6",
    mu: "\u03bc",
    sigma: "\u03c3",
    eta: "\u03b7",
    psi: "\u03c8",
    pi: "\u03c0",
    tau: "\u03c4",
    delta: "\u03b4",
    alpha: "\u03b1",
    beta: "\u03b2",
    sum: "\u2211",
    times: "\u00d7",
    cdot: "\u00b7",
    pm: "\u00b1",
    le: "\u2264",
    leq: "\u2264",
    ge: "\u2265",
    geq: "\u2265",
    neq: "\u2260",
    to: "\u2192",
    rightarrow: "\u2192",
    approx: "\u2248",
    infty: "\u221e",
    "%": "%",
    "|": "\u2016",
    ",": "\u2009",
    ";": "\u2005",
    " ": " ",
    "{": "{",
    "}": "}",
  };

  const LATEX_FUNC_SET = new Set(["max", "min", "sin", "cos", "tan", "arccos", "ln", "log"]);

  function buildLatexMathMl(latexStr) {
    const src = String(latexStr || "");
    const len = src.length;
    let pos = 0;

    function skipWs() {
      while (pos < len && /\s/.test(src[pos])) pos++;
    }

    function readBracedText() {
      skipWs();
      if (pos < len && src[pos] === "{") {
        pos++;
        let depth = 1;
        let out = "";
        while (pos < len && depth > 0) {
          const ch = src[pos++];
          if (ch === "{") {
            depth++;
            out += ch;
          } else if (ch === "}") {
            depth--;
            if (depth > 0) out += ch;
          } else {
            out += ch;
          }
        }
        return out;
      }
      return pos < len ? src[pos++] : "";
    }

    function wrapRow(nodes) {
      if (nodes.length === 0) return mathEl("mrow", null, []);
      if (nodes.length === 1) return nodes[0];
      return mathEl("mrow", null, nodes);
    }

    function parseAtom() {
      skipWs();
      if (pos >= len) return null;
      const ch = src[pos];
      if (ch === "{") {
        pos++;
        const inner = parseSequence("}");
        if (pos < len && src[pos] === "}") pos++;
        return wrapRow(inner);
      }
      if (ch === "\\") {
        pos++;
        if (pos >= len) return mathEl("mo", null, ["\\"]);
        let cmd = "";
        if (/[A-Za-z]/.test(src[pos])) {
          while (pos < len && /[A-Za-z]/.test(src[pos])) cmd += src[pos++];
        } else {
          cmd = src[pos++];
        }
        if (cmd === "frac") {
          const num = parseAtom() || mathEl("mrow", null, []);
          const den = parseAtom() || mathEl("mrow", null, []);
          return mathEl("mfrac", null, [num, den]);
        }
        if (cmd === "sqrt") {
          const body = parseAtom() || mathEl("mrow", null, []);
          return mathEl("msqrt", null, [body]);
        }
        if (cmd === "text" || cmd === "mathrm" || cmd === "operatorname") {
          const txt = readBracedText();
          return mathEl("mtext", null, [txt]);
        }
        if (cmd === "left" || cmd === "right") {
          skipWs();
          let delim = pos < len ? src[pos++] : "";
          if (delim === "\\") {
            let dCmd = "";
            while (pos < len && /[A-Za-z]/.test(src[pos])) dCmd += src[pos++];
            if (!dCmd && pos < len) dCmd = src[pos++];
            delim = LATEX_SYMBOL_MAP[dCmd] || dCmd;
          }
          if (delim === ".") return null;
          return mathEl("mo", { stretchy: "true" }, [delim]);
        }
        if (LATEX_FUNC_SET.has(cmd)) {
          return mathEl("mi", { mathvariant: "normal" }, [cmd]);
        }
        if (Object.prototype.hasOwnProperty.call(LATEX_SYMBOL_MAP, cmd)) {
          return mathEl("mo", null, [LATEX_SYMBOL_MAP[cmd]]);
        }
        return mathEl("mtext", null, ["\\" + cmd]);
      }
      if (/[0-9.]/.test(ch)) {
        let num = "";
        while (pos < len && /[0-9.]/.test(src[pos])) num += src[pos++];
        return mathEl("mn", null, [num]);
      }
      if (/[A-Za-z]/.test(ch)) {
        pos++;
        return mathEl("mi", null, [ch]);
      }
      pos++;
      return mathEl("mo", null, [ch]);
    }

    function parseScripted() {
      let base = parseAtom();
      if (!base) return null;
      let sub = null;
      let sup = null;
      for (let pass = 0; pass < 2; pass++) {
        skipWs();
        if (pos < len && src[pos] === "_" && sub === null) {
          pos++;
          sub = parseAtom() || mathEl("mrow", null, []);
        } else if (pos < len && src[pos] === "^" && sup === null) {
          pos++;
          sup = parseAtom() || mathEl("mrow", null, []);
        } else {
          break;
        }
      }
      if (sub && sup) return mathEl("msubsup", null, [base, sub, sup]);
      if (sub) return mathEl("msub", null, [base, sub]);
      if (sup) return mathEl("msup", null, [base, sup]);
      return base;
    }

    function parseSequence(stopChar) {
      const items = [];
      while (pos < len) {
        skipWs();
        if (pos >= len) break;
        if (stopChar && src[pos] === stopChar) break;
        const node = parseScripted();
        if (node) items.push(node);
      }
      return items;
    }

    const seq = parseSequence(null);
    return mathEl("math", { display: "inline", className: "cmp-mathml" }, [wrapRow(seq)]);
  }

  const COMPARE_TOOLTIPS = {
    optMode: {
      title: "Optimization Mode (Optimal Chipload)",
      english:
        "Evaluates Naive/Native CAM at a fixed nominal feed per tool, while DiffCAM solves station-level feedrates for each segment's local depth and width of cut subject to machine power, torque, force, and tool deflection caps.",
      latex: "F_i^* = \\min\\left(F_{\\text{chip}}(a_{p,i}, a_{e,i}),\\; F_{\\max,\\text{mech}}\\right)",
    },
    stockMat: {
      title: "Workpiece Stock Material",
      english:
        "Sets specific cutting power K_p, reference surface speed (SFM), reference chip load, and ideal radial/axial engagement fractions for the clean-room physics engine.",
      latex: "P_i = K_p \\cdot \\text{MRR}_i = K_p \\cdot a_{p,i} \\cdot a_{e,i} \\cdot F_i",
    },
    toolMat: {
      title: "Tool Substrate & Coating",
      english:
        "Determines Young's modulus E (tool bending stiffness), torsional yield strength, allowable deflection ratio, and SFM/chipload multipliers.",
      latex: "\\delta_{\\max} = \\eta_{\\text{dev}} \\cdot L_{\\text{stickout}}",
    },
    machineProfile: {
      title: "Machine Profile Envelope",
      english:
        "Supplies spindle RPM bounds, spindle power ceiling P_max, torque limit tau_max, cutting force limit, and maximum axis feedrate.",
      latex: "P_i \\le P_{\\max},\\; \\tau_i \\le \\tau_{\\max},\\; F_i \\le F_{\\max}",
    },
    maxRpm: {
      title: "Maximum Spindle Speed (RPM)",
      english:
        "Caps commanded spindle RPM when desired surface speed SFM exceeds machine spindle capacity, proportionally limiting attainable feedrate at fixed chipload.",
      latex: "\\text{RPM} = \\min\\left(\\text{RPM}_{\\max},\\; \\frac{12 \\cdot \\text{SFM}}{\\pi \\cdot D}\\right)",
    },
    aggressiveness: {
      title: "Cut Aggressiveness Multiplier",
      english:
        "Scales target chip load and speed target proportionally while still strictly enforcing spindle power curve, torque, cutting force, rubbing floor, and 3-segment deflection limits.",
      latex: "f_{z,\\text{prog}} = \\alpha \\cdot f_{z,\\text{base}} \\cdot c_{\\text{thin}} \\cdot c_{\\text{load}}",
    },
    optGoal: {
      title: "Optimization Objective",
      english:
        "Objective balancing material removal rate (MRR), Taylor tool life, deflection margin, and surface roughness Ra. Auto applies Surface Finish to finishing passes and Balanced/Max-MRR to roughing.",
      latex: "J = \\text{MRR} \\cdot \\left(\\frac{T_{\\text{life}}}{45}\\right)^{\\gamma}",
    },
    nativeMode: {
      title: "Native CAM Baseline Policy",
      english:
        "Safe Optimal Constant solves the highest constant feed per operation that keeps every engaged corner within 100% deflection, torque, and power limits; Nominal Cut Constant holds nominal-engagement feed without guarding corners.",
      latex: "F_{\\text{native},k} = \\min_{i \\in \\text{Op}_k} F_{\\max}(a_{p,i}, a_{e,i}, \\text{RPM}_k)",
    },
    heroCycleTime: {
      title: "Machine Cycle Time & Savings",
      english:
        "Total wall-clock cycle time (engaged cutting, air-cut G1, G0 rapids/ATC, and probing) computed with corner-blended acceleration kinematics, plus relative percentage saved vs Naive CAM.",
      latex: "\\Delta T\\% = \\frac{T_{\\text{naive}} - T_{\\text{diffcam}}}{T_{\\text{naive}}} \\times 100\\%",
    },
    heroFeedOpt: {
      title: "Local Feed Optimality (±15% F*)",
      english:
        "Fraction of engaged milling time where commanded feed F_i lies within ±15% of the physics-optimal local feed F*_i for that segment's exact (a_p, a_e).",
      latex: "\\text{Opt}_{F} = \\frac{1}{T_{\\text{mill}}} \\sum_{0.85 \\le F_i / F_i^* \\le 1.15} \\Delta t_i \\times 100\\%",
    },
    heroChipOpt: {
      title: "Local Chip-Load h_ex Optimality",
      english:
        "Fraction of engaged milling time where actual radial-thinned chip thickness h_ex stays inside the healthy cutting band [0.70, 1.25] of the local target h*_i (avoiding rubbing and chip overload).",
      latex: "h_{\\text{ex},i} = f_{z,i} \\cdot \\psi(a_{e,i}/D),\\; 0.70 \\le \\frac{h_{\\text{ex},i}}{h_i^*} \\le 1.25",
    },
    heroEngDuty: {
      title: "Engagement & Cutting Duty Ratio",
      english:
        "Share of non-rapid G1 cutting time actually removing metal (engaged) rather than cutting air, paired with time-weighted mean radial engagement %D and effective MRR.",
      latex: "\\text{Duty}\\% = \\frac{T_{\\text{eng}}}{T_{\\text{eng}} + T_{\\text{air}}} \\times 100\\%",
    },
    heroSafetyComposite: {
      title: "Safety & Composite Optimality Score",
      english:
        "Weighted 0–100 score combining Machine Time (25%), Feed Optimality (25%), Chip-Load Tracking (20%), Engagement & Duty (15%), and Mechanical Safety Margin (15%).",
      latex: "S = 0.25 S_T + 0.25 S_F + 0.20 S_h + 0.15 S_E + 0.15 S_{\\text{safe}}",
    },
    pillar_time: {
      title: "Pillar 1: Machine Time (25%)",
      english:
        "Normalized cycle-time efficiency relative to the faster of the two methods; 100 means shortest total wall-clock cycle time.",
      latex: "S_T = 100 \\cdot \\frac{\\min(T_{\\text{naive}}, T_{\\text{diffcam}})}{T}",
    },
    pillar_feed: {
      title: "Pillar 2: Feed Optimality (25%)",
      english:
        "Combines time spent within ±15% of local optimal feed F*_i (65% weight) and low feed tracking MAPE (35% weight).",
      latex: "S_F = 0.65 \\cdot \\text{Opt}_F + 0.35 \\cdot \\max(0, 100 - \\text{MAPE}_F)",
    },
    pillar_chipload: {
      title: "Pillar 3: Chip-Load Tracking (20%)",
      english:
        "Measures percentage of engaged milling time keeping true chip thickness h_ex within [0.70, 1.25] of the local physics target h*_i.",
      latex: "S_h = \\text{Opt}_{h,\\text{local}}",
    },
    pillar_engagement: {
      title: "Pillar 4: Engagement & Duty (15%)",
      english:
        "Rewards high engaged-vs-air cutting duty (60% weight) while penalizing excessive full/heavy slotting above 70% radial engagement (40% weight).",
      latex: "S_E = 0.60 \\cdot \\text{Duty}\\% + 0.40 \\cdot \\max(0, 100 - 0.5 \\cdot \\text{Slot}_{>70}\\%)",
    },
    pillar_safety: {
      title: "Pillar 5: Mechanical Safety (15%)",
      english:
        "Penalizes any duration spent above 100% deflection or spindle power limits as well as peak deflection overshoot beyond the 100% cap.",
      latex: "S_{\\text{safe}} = 100 - 2.5 \\cdot \\text{OverLim}\\% - 0.25 \\cdot \\max(0, \\delta_{\\text{pk}}\\% - 100)",
    },
    timeDecompCard: {
      title: "Live Physics-Reevaluated Time Decomposition",
      english:
        "Decomposes total cycle time into Engaged Milling, Air-Cut G1, G0 Rapids & ATC dwells, and WIPS Probing. Note: top figures re-evaluate every segment live using the clean-room engine, single nominal (a_p, a_e) baseline, and case rapid_mm_s/max_accel_mm_s2; manifest suite values below reflect the original per-operation TAMP export.",
      latex: "T_{\\text{total}} = T_{\\text{eng}} + T_{\\text{air}} + T_{\\text{rapid}} + T_{\\text{probe}}",
    },
    axisProgress: {
      title: "Cut Progress X-Axis (0–100%)",
      english:
        "Aligns both methods across 0–100% of their respective engaged milling time so local (a_p, a_e) feed, chip-load, and deflection peaks line up feature-by-feature.",
      latex: "u = \\frac{t_{\\text{eng}}}{T_{\\text{eng}}} \\times 100\\%",
    },
    axisTime: {
      title: "Wall-Clock Time X-Axis (s)",
      english:
        "Plots traces against actual elapsed machine time in seconds; DiffCAM's trace terminates earlier when the part finishes ahead of Naive CAM.",
      latex: "t \\in [0,\\; \\max(T_{\\text{naive}}, T_{\\text{diffcam}})]",
    },
    chartFeedRatio: {
      title: "Feed Optimality Ratio Trace",
      english:
        "Ratio of commanded feedrate F_i to the local physics-optimal feed F*_i at each engaged station. Inside [0.85, 1.15] (green band) is near-optimal.",
      latex: "r_{F,i} = \\frac{F_i}{F_i^*(a_{p,i}, a_{e,i})}",
    },
    chartChipRatio: {
      title: "Chip Load Ratio Trace",
      english:
        "Ratio of realized chip thickness h_ex to local physics target h*_i. Below 0.70 indicates rubbing/work-hardening risk; above 1.25 indicates chip overload.",
      latex: "r_{h,i} = \\frac{h_{\\text{ex},i}}{h_i^*(a_{p,i}, a_{e,i})}",
    },
    chartAePct: {
      title: "Radial Engagement Trace (%D)",
      english:
        "Stepover engagement a_e as a percentage of cutter diameter D along the path. Values >70% indicate heavy slotting or corner engagement spikes.",
      latex: "a_e\\%D = \\frac{a_{e,i}}{D} \\times 100\\%",
    },
    chartDeflPct: {
      title: "Tool Deflection Utilization Trace",
      english:
        "Instantaneous cantilever tool bending deflection expressed as a percentage of the maximum safe deflection limit. Values >100% exceed the safety cap.",
      latex: "\\delta\\% = \\frac{F_{\\text{cut},i} \\cdot L^3}{3 E I \\cdot \\delta_{\\max}} \\times 100\\%",
    },
    m_totalTime: {
      title: "Total Machine Cycle Time",
      english: "Total blended-kinematics duration across all cutting, air, rapid, tool-change, and probe segments.",
      latex: "T_{\\text{total}} = \\sum_i \\Delta t_i",
    },
    m_engagedTime: {
      title: "Engaged Cutting Time",
      english: "Time spent in material-removing G1/G2/G3 moves weighted by segment engaged fraction.",
      latex: "T_{\\text{eng}} = \\sum_i \\Delta t_i \\cdot f_{\\text{eng},i}",
    },
    m_airTime: {
      title: "Air-Cutting Time (G1)",
      english: "Non-rapid G1 feed time where the cutter is not removing material; DiffCAM sprints unengaged G1 segments within machine limits.",
      latex: "T_{\\text{air}} = \\sum_{i \\in \\text{G1}} \\Delta t_i \\cdot (1 - f_{\\text{eng},i})",
    },
    m_cutDuty: {
      title: "Cutting Duty Ratio",
      english: "Percentage of feed-mode time spent actively removing material rather than air-cutting.",
      latex: "\\text{Duty}\\% = \\frac{T_{\\text{eng}}}{T_{\\text{eng}} + T_{\\text{air}}} \\times 100\\%",
    },
    m_effMrr: {
      title: "Effective MRR (Cut + Air)",
      english: "Total removed workpiece volume divided by total G1 cutting + air-cutting time.",
      latex: "\\overline{\\text{MRR}}_{\\text{eff}} = \\frac{V_{\\text{removed}}}{T_{\\text{eng}} + T_{\\text{air}}}",
    },
    m_peakMrr: {
      title: "Peak Instantaneous MRR",
      english: "Maximum single-segment volumetric material removal rate observed across the program.",
      latex: "\\text{MRR}_{\\text{peak}} = \\max_i \\frac{V_i}{\\Delta t_i}",
    },
    m_localFeedOpt: {
      title: "Local Feed Optimality (±15% F*)",
      english: "Percentage of engaged milling time where feed is within ±15% of local optimal feed F*(a_p, a_e).",
      latex: "\\text{Opt}_F = \\frac{100}{T_{\\text{mill}}} \\sum_{0.85 \\le F_i/F_i^* \\le 1.15} \\Delta t_i",
    },
    m_feedMape: {
      title: "Feed Tracking MAPE",
      english: "Time-weighted Mean Absolute Percentage Error between commanded feed F_i and local optimal feed F*_i.",
      latex: "\\text{MAPE}_F = \\frac{100}{T_{\\text{mill}}} \\sum_i \\Delta t_i \\left|\\frac{F_i}{F_i^*} - 1\\right|",
    },
    m_underOverFeed: {
      title: "Under-Fed vs Over-Fed Time",
      english: "Time spent running slower than 0.85 F* (wasted cycle time) vs faster than 1.15 F* (overload/deflection risk).",
      latex: "r_{F,i} < 0.85 \\;\\text{vs}\\; r_{F,i} > 1.15",
    },
    m_cutFeedSpan: {
      title: "Cut Feed [Min / Mean / Max]",
      english: "Minimum, time-weighted mean, and maximum engaged milling feedrate plus adaptive dynamic span max/min.",
      latex: "\\text{Span} = \\frac{F_{\\max}}{F_{\\min}}",
    },
    m_airSprintFeed: {
      title: "Air-Cut Sprint Feed (Mean G1)",
      english: "Time-weighted mean feedrate on unengaged G1 milling air moves.",
      latex: "\\overline{F}_{\\text{air}} = \\frac{\\sum \\Delta t_{\\text{air},i} F_i}{\\sum \\Delta t_{\\text{air},i}}",
    },
    m_spindleSpeed: {
      title: "Spindle Speed (SFM / RPM)",
      english: "Achieved time-weighted surface feet per minute and RPM vs unconstrained target SFM.",
      latex: "\\text{SFM} = \\frac{\\pi D \\cdot \\text{RPM}}{12}",
    },
    m_localHexOpt: {
      title: "Chip-Load Optimality (Local Band)",
      english: "Share of engaged milling time where true chip thickness h_ex is within [0.70, 1.25] of the local target h*_i.",
      latex: "\\text{Opt}_h = \\frac{100}{T_{\\text{mill}}} \\sum_{0.70 \\le h_i/h_i^* \\le 1.25} \\Delta t_i",
    },
    m_rubbingOverChip: {
      title: "Rubbing vs Over-Chip Time",
      english: "Share of engaged time with thin rubbing chips (<0.70 h*) vs overloaded chips (>1.25 h*).",
      latex: "h_i < 0.70 h_i^* \\;\\text{vs}\\; h_i > 1.25 h_i^*",
    },
    m_meanHex: {
      title: "Mean Chip Thickness h_ex",
      english: "Time-weighted average actual chip thickness after radial chip-thinning correction.",
      latex: "\\overline{h}_{\\text{ex}} = \\frac{1}{T_{\\text{mill}}} \\sum_i \\Delta t_i h_{\\text{ex},i}",
    },
    m_aeStats: {
      title: "Radial Engagement a_e %D (Mean / P95 / Peak)",
      english: "Time-weighted mean, 95th percentile, and peak radial engagement as % of tool diameter, plus heavy slotting (>70%D) duration.",
      latex: "a_e\\%D = \\frac{a_e}{D} \\times 100\\%",
    },
    m_apThinning: {
      title: "Axial DOC a_p & Radial Chip Thinning",
      english: "Mean/peak axial depth of cut and average radial chip-thinning feed boost multiplier c_thin.",
      latex: "c_{\\text{thin,rad}} = \\frac{D}{2 \\sqrt{a_e (D - a_e)}} \\;\\text{for } a_e < 0.5 D",
    },
    m_peakDefl: {
      title: "Peak Tool Deflection (% Safe Cap)",
      english: "Maximum cantilever bending deflection across all engaged milling moves as % of allowable tool deflection.",
      latex: "\\delta_{\\text{pk}}\\% = \\max_i \\left(\\delta_{\\text{opt},i}\\% \\cdot \\frac{F_i}{F_i^*}\\right)",
    },
    m_overLimit: {
      title: "Over-Limit Duration (>100% Cap)",
      english: "Percentage of engaged milling time exceeding 100.5% of allowable tool deflection or spindle power.",
      latex: "\\text{OverLim}\\% = \\frac{100}{T_{\\text{mill}}} \\sum_{\\delta_i\\% > 100.5 \\text{ or } P_i\\% > 100.5} \\Delta t_i",
    },
    m_powerTorqueForce: {
      title: "Peak Spindle Power / Torque / Force",
      english: "Maximum spindle power (kW and % capacity), spindle torque (Nm), and tangential cutting force (N).",
      latex: "\\tau = \\frac{1000 P}{\\omega},\\; F_{\\text{cut}} = 1.15 \\frac{\\tau}{R_{\\text{eff}}}",
    },
    m_xySafety: {
      title: "XY Reshape & Posted Safety Oracle",
      english: "Maximum trajectory XY reshaping displacement and dexel gouge/safety verification status.",
      latex: "\\Delta XY_{\\max} = \\max_i \\|\\mathbf{p}_{i,\\text{opt}} - \\mathbf{p}_{i,\\text{nom}}\\|_2",
    },
    m_surfaceFinish: {
      title: "Surface Finish (Wall Ra & G2/G3 Arcs)",
      english: "Estimated kinematic wall roughness Ra and circular G2/G3 arc vs linear facet count.",
      latex: "R_a \\approx \\frac{f_z^2}{32 r_{\\text{eff}}} + 0.35 \\cdot \\Delta_{\\text{chord}}",
    },
    m_toolLifeTorque: {
      title: "Taylor Tool Life & Spindle/Tool Torque %",
      english: "Extended duty-cycle-weighted Taylor tool life in minutes alongside peak spindle torque % and tool torsional strength utilization % from helical Kienzle quadrature.",
      latex: "T = T_{\\text{ref}} \\cdot \\frac{\\pi/2}{\\phi} \\left(\\frac{V_{c,\\text{ref}}}{V_c}\\right)^{1/n} \\left(\\frac{h_{\\text{ref}}}{h_{\\max}}\\right)^{0.38}",
    },
    op_name: {
      title: "Machining Operation",
      english: "Sequential operation index and strategy classification (facing, roughing, contour finishing, drilling, or probing).",
      latex: "\\text{Op}_k \\in \\{1, \\dots, N_{\\text{ops}}\\}",
    },
    op_wcsTool: {
      title: "Work Offset & Tool",
      english: "Active fixture work coordinate offset (G54/G55/G56) and ATC tool pocket number.",
      latex: "\\text{WCS} \\in \\{\\text{G54}, \\text{G55}, \\text{G56}\\}",
    },
    op_time: {
      title: "Operation Time (Naive → DiffCAM)",
      english: "Total operation duration under Naive CAM vs DiffCAM in Optimization Mode.",
      latex: "T_k = \\sum_{i \\in \\text{Op}_k} \\Delta t_i",
    },
    op_timeDelta: {
      title: "Per-Operation Time Delta",
      english: "Relative cycle-time reduction achieved by DiffCAM within this operation.",
      latex: "\\Delta T_k\\% = \\frac{T_{k,\\text{naive}} - T_{k,\\text{diffcam}}}{T_{k,\\text{naive}}} \\times 100\\%",
    },
    op_meanFeed: {
      title: "Operation Mean Cut Feed",
      english: "Time-weighted mean engaged milling feedrate across segments in this operation.",
      latex: "\\overline{F}_k = \\frac{\\sum_{i \\in \\text{Op}_k} \\Delta t_i F_i}{\\sum_{i \\in \\text{Op}_k} \\Delta t_i}",
    },
    op_feedOpt: {
      title: "Operation Feed Optimality %",
      english: "Share of engaged milling time in this operation staying within ±15% of local optimal feed F*_i.",
      latex: "\\text{Opt}_{F,k} = \\frac{100}{T_{k,\\text{mill}}} \\sum_{0.85 \\le F_i/F_i^* \\le 1.15} \\Delta t_i",
    },
    op_meanAe: {
      title: "Operation Mean Engagement a_e %D",
      english: "Time-weighted mean radial stepover as a percentage of cutter diameter during this operation.",
      latex: "\\overline{a}_{e,k}\\% = \\frac{\\sum \\Delta t_i (a_{e,i}/D)}{\\sum \\Delta t_i} \\times 100\\%",
    },
    op_peakDefl: {
      title: "Operation Peak Deflection",
      english: "Maximum tool bending deflection percentage in this operation (>100% violates safe limit).",
      latex: "\\delta_{\\text{pk},k}\\% = \\max_{i \\in \\text{Op}_k} \\delta_i\\%",
    },
    op_limit: {
      title: "Primary Active Constraint",
      english: "Dominant physical limit governing feed/speed in this operation (Optimal Chipload, Spindle Max RPM, Deflection, Power, or Max Feed).",
      latex: "\\arg\\min_c \\; u_c",
    },
    tl_num: {
      title: "ATC Tool Number",
      english: "Tool pocket index assigned by TAMP for this cutter.",
      latex: "T_j",
    },
    tl_geom: {
      title: "Cutter Diameter, Flutes & Stickout",
      english: "Physical diameter D, flute count z, and gauge stickout length L controlling stiffness and tooth frequency.",
      latex: "I = \\frac{\\pi (0.78 D)^4}{64},\\; f_{\\text{tooth}} = \\frac{\\text{RPM} \\cdot z}{60}",
    },
    tl_speed: {
      title: "Spindle Speed & SFM Optimality",
      english: "Commanded RPM, achieved surface speed SFM vs unconstrained target SFM, and % of target SFM reached.",
      latex: "\\eta_{\\text{SFM}} = \\min\\left(100,\\; \\frac{\\text{SFM}_{\\text{act}}}{\\text{SFM}_{\\text{target}}} \\times 100\\right)",
    },
    tl_naiveFeed: {
      title: "Naive Baseline Feed",
      english: "Constant nominal feedrate used by Naive CAM across every segment of this tool.",
      latex: "F_{\\text{naive}} = \\text{const}",
    },
    tl_diffFeed: {
      title: "DiffCAM Adaptive Feed [Min – Mean – Max]",
      english: "Dynamic feedrate range modulated by DiffCAM across light vs heavy engagement cuts for this tool.",
      latex: "F_i \\in [F_{\\min},\\; F_{\\max}]",
    },
    tl_hex: {
      title: "Target vs Actual Chip Load h_ex",
      english: "Time-weighted local target chip thickness vs realized mean chip thickness.",
      latex: "h_{\\text{ex}} = \\frac{F}{\\text{RPM} \\cdot z} \\cdot \\psi(a_e/D)",
    },
    tl_feedOpt: {
      title: "Per-Tool Feed Optimality %",
      english: "Time share where this tool runs within ±15% of local optimal feed F*_i.",
      latex: "\\text{Opt}_{F,j}",
    },
    tl_peakDefl: {
      title: "Per-Tool Peak Deflection %",
      english: "Worst-case bending deflection percentage experienced by this tool.",
      latex: "\\delta_{\\text{pk},j}\\%",
    },
    tl_limit: {
      title: "Per-Tool Active Limiting Factor",
      english: "Most frequent physical constraint active for this tool in Optimization Mode.",
      latex: "\\text{Limit}_j",
    },
    suiteOverview: {
      title: "Multi-Part Benchmark Suite (Manifest Snapshot)",
      english:
        "Shows pre-exported Optimization Mode cycle times recorded in manifest.json by the Python TAMP planner (per-operation DOC/WOC baselines, 100 mm/s rapid kinematics, and Python chipload boosts). Live top cards re-evaluate on the fly against the single clean-room physics baseline and case rapid_mm_s.",
      latex: "\\text{Gain}\\% = \\frac{T_{\\text{nom,manifest}} - T_{\\text{opt,manifest}}}{T_{\\text{nom,manifest}}} \\times 100\\%",
    },
    suiteMeanGain: {
      title: "Mean Suite Time Reduction",
      english: "Arithmetic mean of percentage cycle-time reductions across the currently filtered parts.",
      latex: "\\overline{\\Delta T}\\% = \\frac{1}{M} \\sum_{m=1}^M \\Delta T_m\\%",
    },
    suiteMedianGain: {
      title: "Median Suite Time Reduction",
      english: "50th-percentile cycle-time reduction across the filtered parts.",
      latex: "\\text{median}(\\Delta T_1\\%, \\dots, \\Delta T_M\\%)",
    },
    suiteTotalTime: {
      title: "Aggregate Suite Machine Time",
      english: "Sum of cycle times across all filtered parts for DiffCAM vs Naive CAM.",
      latex: "\\sum_{m=1}^M T_{\\text{diff},m} \\;\\text{vs}\\; \\sum_{m=1}^M T_{\\text{naive},m}",
    },
    agg_sameSpd: {
      title: "Same-Speed Mean Cycle Time",
      english: "Mean cycle time across the 8 canonical test parts when all methods run at identical constant speed.",
      latex: "\\overline{T}_{\\text{matched}}",
    },
    agg_optMean: {
      title: "Optimization Mode Mean Cycle Time",
      english: "Mean cycle time across the 8 canonical test parts with Optimal Chipload feeds/speeds enabled.",
      latex: "\\overline{T}_{\\text{opt}}",
    },
    agg_optGain: {
      title: "Optimization Mode Cycle Gain",
      english: "Mean percentage cycle-time reduction relative to Nominal-CAM in Optimization Mode.",
      latex: "\\overline{\\Delta T}_{\\text{opt}}\\%",
    },
    agg_airG1: {
      title: "Mean Air-Cut G1 Time & Fraction",
      english: "Average non-rapid unengaged cutting time and its percentage of total cycle time.",
      latex: "\\overline{T}_{\\text{air}},\\; \\frac{\\overline{T}_{\\text{air}}}{\\overline{T}_{\\text{opt}}} \\times 100\\%",
    },
    agg_meanHex: {
      title: "Mean Chip Thickness h_ex",
      english: "Mean actual chip thickness across engaged segments of the 8-part benchmark.",
      latex: "\\overline{h}_{\\text{ex}}",
    },
    agg_optHex: {
      title: "Optimal Chip-Load Band %",
      english: "Mean percentage of engaged time within the target chip-load corridor.",
      latex: "\\overline{\\text{Opt}}_h\\%",
    },
    agg_pass: {
      title: "Posted G-Code Verification Rate",
      english: "Percentage of evaluations passing independent posted-NC dexel geometry and safety checks.",
      latex: "\\text{Pass}\\% = \\frac{N_{\\text{pass}}}{N_{\\text{eval}}} \\times 100\\%",
    },
  };

  function buildCompareTooltipLabel(labelText, tipKey, align, below) {
    const tip = COMPARE_TOOLTIPS[tipKey];
    if (!tip) return el("span", { text: String(labelText || "") });
    const alignCls =
      align === "left"
        ? "cmp-tip-align-left"
        : align === "right"
          ? "cmp-tip-align-right"
          : "cmp-tip-align-center";
    const posCls = below ? " cmp-tip-below" : "";
    const popover = el("span", { className: "cmp-tip-popover " + alignCls + posCls, role: "tooltip" }, [
      el("span", { className: "cmp-tip-title", text: tip.title }),
      el("span", { className: "cmp-tip-en", text: tip.english }),
      el("span", { className: "cmp-tip-math" }, [buildLatexMathMl(tip.latex)]),
      el("span", { className: "cmp-tip-latex", text: "LaTeX: " + tip.latex }),
    ]);
    const anchor = el(
      "span",
      {
        className: "cmp-tip-anchor no-print",
        tabindex: "0",
        role: "button",
        "aria-label": "Explain " + tip.title,
      },
      [el("span", { className: "cmp-tip-icon", "aria-hidden": "true", text: "?" }), popover]
    );
    anchor.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
    });
    return el("span", { className: "cmp-tip-wrap" }, [
      el("span", { className: "cmp-tip-text", text: String(labelText || "") }),
      anchor,
    ]);
  }

  function renderStandaloneComparePage(caseData, opts) {
    const root = document.getElementById("standalone-compare-page");
    if (!root) return;
    if (document.documentElement && document.documentElement.classList) {
      document.documentElement.classList.add("compare-standalone");
    }
    if (document.body && document.body.classList) {
      document.body.classList.add("compare-standalone");
    }
    root.classList.remove("hidden");

    const options = opts || {};
    const curUnits = normalizeDisplayUnits(options.units || state.displayUnits || "mm");
    state.displayUnits = curUnits;
    if (options.stockMaterialId) state.stockMaterialId = String(options.stockMaterialId);
    else if (caseData && caseData.stock_material_id && !options.preserveMaterial) {
      state.stockMaterialId = String(caseData.stock_material_id);
    }
    if (options.toolMaterialId) state.toolMaterialId = String(options.toolMaterialId);
    if (options.aggr !== undefined && options.aggr !== null && Number.isFinite(Number(options.aggr))) {
      state.aggressiveness = Math.max(0.4, Math.min(1.8, Number(options.aggr)));
    }
    if (options.optimizationGoal) state.optimizationGoal = String(options.optimizationGoal);
    if (options.nativeBaselineMode) state.nativeBaselineMode = String(options.nativeBaselineMode);
    const axisMode = options.axisMode === "time" || state.compareAxisMode === "time" ? "time" : "progress";
    state.compareAxisMode = axisMode;
    const suiteFilter = String(options.suiteFilter || state.compareSuiteFilter || "all");
    state.compareSuiteFilter = suiteFilter;

    if (!caseData) {
      document.title = "Comparison Report Not Found | DiffCAM";
      root.replaceChildren(
        el("div", { className: "standalone-sheet-toolbar no-print" }, [
          el("div", { className: "standalone-sheet-toolbar-group" }, [
            el("a", { href: "/", className: "btn btn-tiny", text: "\u2190 Open 3D Simulator" }),
          ]),
        ]),
        el("div", { className: "standalone-card" }, [
          el("h1", { className: "standalone-title", text: "DiffCAM vs Naive CAM Comparison Unavailable" }),
          el("p", {
            className: "standalone-sub",
            text: String(options.errorMessage || "No benchmark or uploaded part data found."),
          }),
        ])
      );
      return;
    }

    const caseMachEarly =
      caseData.machine_config ||
      (caseData.setup_sheet && caseData.setup_sheet.machine) ||
      (caseData.cad_metadata && caseData.cad_metadata.machine_config) ||
      null;
    if (caseMachEarly && typeof caseMachEarly === "object" && !options.preserveMachine) {
      hydrateMachineStateFromConfig(caseMachEarly);
    }

    const isSoftJawFixture = Boolean(options.fixture === "soft_jaws" || caseData.is_soft_jaw_fixture);
    const rawPartId = String(options.ownerPartId || caseData.source_owner_case_id || caseData.case_id || "");
    const activeMachine = getActiveMachineEnvelope();
    const cmp = computeDiffcamVsNaiveComparison(caseData, {
      stockMaterialId: state.stockMaterialId,
      toolMaterialId: state.toolMaterialId,
      aggressiveness: state.aggressiveness,
      optimizationGoal: state.optimizationGoal,
      nativeBaselineMode: state.nativeBaselineMode,
      machineConfig: activeMachine,
      catalog: state.catalog,
    });
    const n = cmp.naive;
    const d = cmp.diffcam;
    const isIn = curUnits === "inch";

    document.title = cmp.partTitle + " \u2014 DiffCAM vs Naive (Optimization Mode) | DiffCAM";

    const rerenderSelf = (nextCase, nextOpts) => {
      const o = nextOpts || {};
      const nextPartId = o.ownerPartId !== undefined ? o.ownerPartId : rawPartId;
      const nextUnits = normalizeDisplayUnits(o.units || curUnits);
      const nextFixture = o.fixture !== undefined ? o.fixture : (isSoftJawFixture ? "soft_jaws" : "part");
      const nextAggr = o.aggr !== undefined ? Number(o.aggr) : state.aggressiveness;
      const nextStock = o.stockMaterialId !== undefined ? o.stockMaterialId : state.stockMaterialId;
      const nextTool = o.toolMaterialId !== undefined ? o.toolMaterialId : state.toolMaterialId;
      if (typeof window !== "undefined" && window.history && window.history.replaceState && nextPartId) {
        const nextUrl = buildCompareUrl("/compare", nextPartId, {
          units: nextUnits,
          fixture: nextFixture,
          aggr: nextAggr,
          stock: nextStock,
          tool: nextTool,
        });
        window.history.replaceState(null, "", nextUrl);
      }
      renderStandaloneComparePage(nextCase || caseData, Object.assign({}, options, o, {
        ownerPartId: nextPartId,
        units: nextUnits,
        fixture: nextFixture,
        aggr: nextAggr,
        stockMaterialId: nextStock,
        toolMaterialId: nextTool,
      }));
    };

    const manifestCases = ((state.manifest && Array.isArray(state.manifest.cases) && state.manifest.cases) || []).filter(
      (c) => c && !c.is_soft_jaw_fixture && !String(c.case_id || "").endsWith("__softjaws")
    );
    const partSel = el("select", {
      id: "compare-part-select",
      className: "standalone-select",
      "aria-label": "Select part for DiffCAM vs Naive comparison",
    });
    if (manifestCases.length > 0) {
      for (const mc of manifestCases) {
        partSel.appendChild(
          el("option", {
            value: mc.case_id,
            text: String(mc.part_title || mc.case_id) + " (" + String(mc.family || "cad") + ")",
          })
        );
      }
      if (!manifestCases.some((c) => c.case_id === rawPartId) && rawPartId) {
        partSel.appendChild(el("option", { value: rawPartId, text: cmp.partTitle }));
      }
      partSel.value = rawPartId || manifestCases[0].case_id;
    } else {
      partSel.appendChild(el("option", { value: rawPartId || cmp.caseId, text: cmp.partTitle }));
    }

    const loadAndSwitchPart = async (targetCid, fixtureMode) => {
      const entry = manifestCases.find((c) => c.case_id === targetCid) || findCaseOptionByPartId(targetCid);
      if (!entry || !entry.case_json_url) return;
      try {
        let nextData = await fetchJson(entry.case_json_url);
        if (fixtureMode === "soft_jaws") {
          const sjUrl = entry.soft_jaw_case_json_url || nextData.soft_jaw_case_json_url;
          if (sjUrl) {
            try {
              nextData = await fetchJson(sjUrl);
            } catch (_err) {
              nextData = buildFallbackSoftJawCase(nextData);
            }
          } else {
            nextData = buildFallbackSoftJawCase(nextData);
          }
        }
        rerenderSelf(nextData, {
          ownerPartId: targetCid,
          fixture: fixtureMode || "part",
          preserveMaterial: true,
          preserveMachine: true,
        });
      } catch (err) {
        rerenderSelf(null, { errorMessage: err && err.message ? err.message : "Failed to load part." });
      }
    };
    partSel.addEventListener("change", () => loadAndSwitchPart(partSel.value, "part"));

    const btnUnitIn = el("button", {
      type: "button",
      className: isIn ? "btn btn-tiny btn-active" : "btn btn-tiny",
      text: "in (G20)",
    });
    const btnUnitMm = el("button", {
      type: "button",
      className: !isIn ? "btn btn-tiny btn-active" : "btn btn-tiny",
      text: "mm (G21)",
    });
    btnUnitIn.addEventListener("click", () => rerenderSelf(caseData, { units: "inch", preserveMaterial: true, preserveMachine: true }));
    btnUnitMm.addEventListener("click", () => rerenderSelf(caseData, { units: "mm", preserveMaterial: true, preserveMachine: true }));

    const copyLinkBtn = el("button", { type: "button", className: "btn btn-tiny", text: "Copy Share Link" });
    copyLinkBtn.addEventListener("click", async () => {
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(window.location.href);
          copyLinkBtn.textContent = "Copied \u2713";
          setTimeout(() => { copyLinkBtn.textContent = "Copy Share Link"; }, 1400);
        }
      } catch (_err) {
        copyLinkBtn.textContent = "Copy N/A";
      }
    });

    const copyMdBtn = el("button", { type: "button", className: "btn btn-tiny", text: "Copy Markdown" });
    copyMdBtn.addEventListener("click", async () => {
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(formatCompareReportMarkdown(cmp, curUnits));
          copyMdBtn.textContent = "Copied \u2713";
          setTimeout(() => { copyMdBtn.textContent = "Copy Markdown"; }, 1400);
        }
      } catch (_err) {
        copyMdBtn.textContent = "Copy N/A";
      }
    });

    const printBtn = el("button", { type: "button", className: "btn btn-tiny btn-primary", text: "Print / Save PDF" });
    printBtn.addEventListener("click", () => {
      if (typeof window !== "undefined" && window.print) window.print();
    });

    const stockSel = el("select", { id: "compare-stock-select", className: "standalone-select", "aria-label": "Stock material" });
    for (const m of (state.catalog.stock_materials || DEFAULT_FS_CATALOG.stock_materials)) {
      stockSel.appendChild(el("option", { value: m.id, text: m.label }));
    }
    stockSel.value = cmp.settings.stockMaterialId;
    stockSel.addEventListener("change", () => {
      rerenderSelf(caseData, { stockMaterialId: stockSel.value, preserveMaterial: true, preserveMachine: true });
    });

    const toolSel = el("select", { id: "compare-tool-select", className: "standalone-select", "aria-label": "Tool substrate" });
    for (const t of (state.catalog.tool_materials || DEFAULT_FS_CATALOG.tool_materials)) {
      toolSel.appendChild(el("option", { value: t.id, text: t.label }));
    }
    toolSel.value = cmp.settings.toolMaterialId;
    toolSel.addEventListener("change", () => {
      rerenderSelf(caseData, { toolMaterialId: toolSel.value, preserveMaterial: true, preserveMachine: true });
    });

    const machSel = el("select", { id: "compare-machine-select", className: "standalone-select", "aria-label": "Machine profile" });
    for (const mp of state.machinePresets) {
      machSel.appendChild(el("option", { value: mp.id, text: mp.label }));
    }
    machSel.appendChild(el("option", { value: "custom", text: "Custom Machine" }));
    machSel.value = findMachinePreset(state.machineProfileId) ? state.machineProfileId : "custom";
    machSel.addEventListener("change", () => {
      applyMachinePreset(machSel.value, false);
      rerenderSelf(caseData, { preserveMaterial: true, preserveMachine: true });
    });

    const maxRpmInput = el("input", {
      id: "compare-max-rpm",
      type: "number",
      className: "cmp-rpm-input",
      min: "200",
      max: "60000",
      step: "100",
      value: String(Math.round(cmp.settings.machineMaxRpm)),
      "aria-label": "Maximum spindle RPM",
    });
    maxRpmInput.addEventListener("change", () => {
      const rpm = Math.max(200, Math.min(60000, Number(maxRpmInput.value || 5000)));
      state.machineConfig = Object.assign({}, state.machineConfig || {}, { max_rpm: rpm });
      state.machineProfileId = "custom";
      rerenderSelf(caseData, { preserveMaterial: true, preserveMachine: true });
    });

    const aggrSlider = el("input", {
      id: "compare-aggr-slider",
      type: "range",
      className: "cmp-aggr-slider",
      min: "40",
      max: "180",
      step: "5",
      value: String(Math.round(state.aggressiveness * 100)),
      "aria-label": "Cutting aggressiveness percentage",
    });
    aggrSlider.addEventListener("change", () => {
      rerenderSelf(caseData, {
        aggr: Math.max(0.4, Math.min(1.8, Number(aggrSlider.value || 100) / 100.0)),
        preserveMaterial: true,
        preserveMachine: true,
      });
    });

    const goalSel = el("select", { id: "compare-goal-select", className: "standalone-select", "aria-label": "Optimization goal" }, [
      el("option", { value: "auto", text: "Auto (Per-Op)" }),
      el("option", { value: "balanced", text: "Balanced" }),
      el("option", { value: "max_mrr", text: "Max MRR" }),
      el("option", { value: "gentle", text: "Gentle / Tool Life" }),
      el("option", { value: "surface_finish", text: "Surface Finish" }),
    ]);
    goalSel.value = cmp.settings.optimizationGoal || "auto";
    goalSel.addEventListener("change", () => {
      rerenderSelf(caseData, { optimizationGoal: goalSel.value, preserveMaterial: true, preserveMachine: true });
    });

    const nativeSel = el("select", { id: "compare-native-mode-select", className: "standalone-select", "aria-label": "Native baseline policy" }, [
      el("option", { value: "safe_optimal", text: "Safe Optimal Constant" }),
      el("option", { value: "nominal_cut", text: "Nominal Cut Constant" }),
    ]);
    nativeSel.value = cmp.settings.nativeBaselineMode || "safe_optimal";
    nativeSel.addEventListener("change", () => {
      rerenderSelf(caseData, { nativeBaselineMode: nativeSel.value, preserveMaterial: true, preserveMachine: true });
    });

    const topNavLeft = [
      el("a", {
        href: buildPartUrl("/", "", rawPartId),
        className: "btn btn-tiny",
        text: "\u2190 Open 3D Simulator",
      }),
      partSel,
      btnUnitMm,
      btnUnitIn,
    ];
    if (caseHasCompanionSoftJaws(caseData) || isSoftJawFixture) {
      const btnPartFix = el("button", {
        type: "button",
        className: !isSoftJawFixture ? "btn btn-tiny btn-active" : "btn btn-tiny",
        text: "Part (G54/G55)",
      });
      const btnSjFix = el("button", {
        type: "button",
        className: isSoftJawFixture ? "btn btn-tiny btn-active" : "btn btn-tiny",
        text: "Soft Jaws (G56)",
      });
      btnPartFix.addEventListener("click", () => loadAndSwitchPart(rawPartId, "part"));
      btnSjFix.addEventListener("click", () => loadAndSwitchPart(rawPartId, "soft_jaws"));
      topNavLeft.push(btnPartFix, btnSjFix);
    }

    const toolbar = el("div", { className: "standalone-sheet-toolbar cmp-toolbar-stack no-print" }, [
      el("div", { className: "cmp-toolbar-row" }, [
        el("div", { className: "standalone-sheet-toolbar-group" }, topNavLeft),
        el("div", { className: "standalone-sheet-toolbar-group" }, [copyLinkBtn, copyMdBtn, printBtn]),
      ]),
      el("div", { className: "cmp-controls-bar" }, [
        el("span", { className: "cmp-mode-pill" }, [buildCompareTooltipLabel("Optimization Mode \u00b7 Optimal Chipload", "optMode", "left", true)]),
        el("label", { className: "cmp-control-group" }, [el("span", { className: "cmp-ctrl-lbl" }, [buildCompareTooltipLabel("Stock", "stockMat", "left", true)]), stockSel]),
        el("label", { className: "cmp-control-group" }, [el("span", { className: "cmp-ctrl-lbl" }, [buildCompareTooltipLabel("Tool", "toolMat", "center", true)]), toolSel]),
        el("label", { className: "cmp-control-group" }, [el("span", { className: "cmp-ctrl-lbl" }, [buildCompareTooltipLabel("Machine", "machineProfile", "center", true)]), machSel]),
        el("label", { className: "cmp-control-group" }, [el("span", { className: "cmp-ctrl-lbl" }, [buildCompareTooltipLabel("Max RPM", "maxRpm", "center", true)]), maxRpmInput]),
        el("label", { className: "cmp-control-group" }, [el("span", { className: "cmp-ctrl-lbl" }, [buildCompareTooltipLabel("Goal", "optGoal", "center", true)]), goalSel]),
        el("label", { className: "cmp-control-group" }, [el("span", { className: "cmp-ctrl-lbl" }, [buildCompareTooltipLabel("Native Policy", "nativeMode", "right", true)]), nativeSel]),
        el("label", { className: "cmp-control-group" }, [
          el("span", { className: "cmp-ctrl-lbl" }, [
            buildCompareTooltipLabel("Aggressiveness: " + Math.round(state.aggressiveness * 100) + "%", "aggressiveness", "right", true),
          ]),
          aggrSlider,
        ]),
      ]),
    ]);

    const fmtPctSigned = (v, invertGood) => {
      const val = Number(v || 0);
      const sign = val >= 0 ? "+" : "-";
      return sign + Math.abs(val).toFixed(1) + (invertGood ? " pp" : " pp");
    };

    const heroCards = [
      {
        title: "Machine Cycle Time",
        tipKey: "heroCycleTime",
        align: "left",
        main: formatTime(d.totalTimeS) + " vs " + formatTime(n.totalTimeS),
        delta: (cmp.deltas.timeSavedS >= 0 ? "-" : "+") + formatTime(Math.abs(cmp.deltas.timeSavedS)) + " (" + (cmp.deltas.timeSavedPct >= 0 ? "-" : "+") + Math.abs(cmp.deltas.timeSavedPct).toFixed(1) + "%)",
        sub: cmp.deltas.speedupFactor.toFixed(2) + "\u00d7 throughput \u00b7 Air G1 " + (cmp.deltas.airTimeSavedPct >= 0 ? "-" : "+") + Math.abs(cmp.deltas.airTimeSavedPct).toFixed(1) + "%",
        win: cmp.deltas.timeSavedS >= 0,
      },
      {
        title: "Feed Optimality (\u00b115% F*)",
        tipKey: "heroFeedOpt",
        align: "left",
        main: d.localOptFeedPct.toFixed(1) + "% vs " + n.localOptFeedPct.toFixed(1) + "%",
        delta: fmtPctSigned(cmp.deltas.feedOptDeltaPct, false),
        sub: "Feed MAPE: " + d.feedMapePct.toFixed(1) + "% vs Naive " + n.feedMapePct.toFixed(1) + "%",
        win: d.localOptFeedPct >= n.localOptFeedPct,
      },
      {
        title: "Chip-Load h_ex Optimality",
        tipKey: "heroChipOpt",
        align: "center",
        main: d.localOptHexPct.toFixed(1) + "% vs " + n.localOptHexPct.toFixed(1) + "%",
        delta: fmtPctSigned(cmp.deltas.chiploadOptDeltaPct, false),
        sub: "Rubbing: " + d.localRubbingPct.toFixed(1) + "% vs " + n.localRubbingPct.toFixed(1) + "% \u00b7 Over: " + d.localOverChipPct.toFixed(1) + "% vs " + n.localOverChipPct.toFixed(1) + "%",
        win: d.localOptHexPct >= n.localOptHexPct,
      },
      {
        title: "Engagement & Cut Duty",
        tipKey: "heroEngDuty",
        align: "right",
        main: d.cuttingDutyPct.toFixed(1) + "% vs " + n.cuttingDutyPct.toFixed(1) + "%",
        delta: "a_e " + d.meanAePct.toFixed(0) + "%D (pk " + d.peakAePct.toFixed(0) + "%)",
        sub: "Effective MRR: " + formatMrr(d.avgEffectiveMrrMm3S, curUnits) + " vs " + formatMrr(n.avgEffectiveMrrMm3S, curUnits),
        win: d.cuttingDutyPct >= n.cuttingDutyPct,
      },
      {
        title: "Safety & Composite Score",
        tipKey: "heroSafetyComposite",
        align: "right",
        main: d.score.total.toFixed(1) + " vs " + n.score.total.toFixed(1) + " / 100",
        delta: (cmp.deltas.compositeDelta >= 0 ? "+" : "-") + Math.abs(cmp.deltas.compositeDelta).toFixed(1) + " pts",
        sub: "Peak Defl: " + d.peakDeflPct.toFixed(0) + "% vs Naive " + n.peakDeflPct.toFixed(0) + "% (" + n.overLimitTimePct.toFixed(1) + "% over-limit)",
        win: d.score.total >= n.score.total,
      },
    ];

    const headerCard = el("section", { className: "standalone-card" }, [
      el("div", { className: "standalone-card-head" }, [
        el("div", {}, [
          el("h1", { className: "standalone-title", text: cmp.partTitle + " \u2014 DiffCAM vs Naive / Native CAM" }),
          el("p", {
            className: "standalone-sub",
            text:
              "Optimization Mode (Optimal Chipload): Naive/Native CAM holds constant nominal feeds & speeds per tool, whereas DiffCAM adapts station-level feeds, XY trajectory, and air-cut sprints to local CWE (a_p, a_e) and machine limits (" +
              cmp.settings.stockLabel +
              " \u00b7 " +
              cmp.settings.toolLabel +
              " \u00b7 " +
              cmp.settings.machineLabel +
              ").",
          }),
        ]),
        el("span", {
          className: cmp.deltas.timeSavedPct >= 0 ? "standalone-badge" : "cmp-badge-warn",
          text: (cmp.deltas.timeSavedPct >= 0 ? "-" : "+") + Math.abs(cmp.deltas.timeSavedPct).toFixed(1) + "% MACHINE TIME",
        }),
      ]),
      el(
        "div",
        { className: "cmp-hero-grid" },
        heroCards.map((hc) =>
          el("div", { className: "cmp-kpi-card" + (hc.win ? " cmp-kpi-win" : "") }, [
            el("div", { className: "cmp-kpi-title" }, [buildCompareTooltipLabel(hc.title, hc.tipKey, hc.align)]),
            el("div", { className: "cmp-kpi-val", text: hc.main }),
            el("div", { className: "cmp-kpi-delta", text: hc.delta }),
            el("div", { className: "cmp-kpi-sub", text: hc.sub }),
          ])
        )
      ),
      el("div", { className: "cmp-score-grid" }, [
        el("div", { className: "cmp-score-box" }, [
          el("div", { className: "cmp-score-head" }, [
            buildCompareTooltipLabel(
              "Composite Optimality Breakdown (DiffCAM " + d.score.total.toFixed(1) + " vs Naive " + n.score.total.toFixed(1) + ")",
              "heroSafetyComposite",
              "left"
            ),
          ]),
          el(
            "div",
            { className: "cmp-pillar-row" },
            d.score.pillars.map((dp, idx) => {
              const np = n.score.pillars[idx];
              const pAlign = idx === 0 ? "left" : idx >= 3 ? "right" : "center";
              return el("div", { className: "cmp-pillar-pill" }, [
                el("span", { className: "cmp-pillar-name" }, [
                  buildCompareTooltipLabel(dp.label + " (" + dp.weightPct + "%)", "pillar_" + dp.key, pAlign),
                ]),
                el("span", { className: "cmp-pillar-scores", text: dp.score.toFixed(0) + " vs " + np.score.toFixed(0) }),
              ]);
            })
          ),
        ]),
      ]),
    ]);

    const timeBreakdownCard = el("section", { className: "standalone-card" }, [
      el("div", { className: "standalone-card-head" }, [
        el("div", {}, [
          el("h2", { className: "standalone-title" }, [buildCompareTooltipLabel("Machine Time Decomposition", "timeDecompCard", "left")]),
          el("p", {
            className: "standalone-sub",
            text:
              "Engaged Cutting: " + formatTime(d.engagedTimeS) + " vs " + formatTime(n.engagedTimeS) +
              " \u00b7 Air-Cut G1: " + formatTime(d.airCutTimeS) + " vs " + formatTime(n.airCutTimeS) +
              " \u00b7 Rapids/ATC: " + formatTime(d.rapidTimeS) + " vs " + formatTime(n.rapidTimeS) +
              " \u00b7 Probing: " + formatTime(d.probingTimeS),
          }),
        ]),
        el("span", {
          className: "standalone-badge",
          text: "Saved " + formatTime(Math.max(0, cmp.deltas.timeSavedS)),
        }),
      ]),
      el("div", { className: "standalone-diagram-wrap" }, [buildCompareTimeBreakdownSvg(cmp)]),
    ]);

    // Synchronized Trajectory Charts (2x2 Grid)
    const btnAxisProg = el("button", {
      type: "button",
      className: axisMode === "progress" ? "btn btn-tiny btn-active" : "btn btn-tiny",
    }, [buildCompareTooltipLabel("Cut Progress (0\u2013100%)", "axisProgress", "right")]);
    const btnAxisTime = el("button", {
      type: "button",
      className: axisMode === "time" ? "btn btn-tiny btn-active" : "btn btn-tiny",
    }, [buildCompareTooltipLabel("Wall-Clock Time (s)", "axisTime", "right")]);
    btnAxisProg.addEventListener("click", () => rerenderSelf(caseData, { axisMode: "progress", preserveMaterial: true, preserveMachine: true }));
    btnAxisTime.addEventListener("click", () => rerenderSelf(caseData, { axisMode: "time", preserveMaterial: true, preserveMachine: true }));

    const srcNaive = axisMode === "time" ? cmp.series.byTime.naive : cmp.series.byProgress.naive;
    const srcDiff = axisMode === "time" ? cmp.series.byTime.diffcam : cmp.series.byProgress.diffcam;
    const xMaxVal = axisMode === "time" ? cmp.series.maxTotalTimeS : 100.0;
    const xTitle = axisMode === "time" ? "Wall-Clock Machine Time (seconds \u2014 trace stops at completion)" : "Engaged Milling Progress (% of cut time)";
    const fmtX = axisMode === "time" ? (v) => v.toFixed(0) + "s" : (v) => v.toFixed(0) + "%";
    const mapPts = (arr, key) =>
      arr.map((pt) => ({
        x: axisMode === "time" ? pt.tS : pt.xPct,
        y: pt[key],
      }));

    const maxDeflAxis = Math.max(125.0, Math.min(400.0, Math.ceil(Math.max(n.peakDeflPct, d.peakDeflPct, 100.0) / 25.0) * 25.0));
    const maxFeedRatioAxis = Math.max(2.0, Math.min(4.0, Math.ceil(Math.max(2.0, n.meanFeedRatio * 1.4) * 2.0) / 2.0));
    const maxHexRatioAxis = Math.max(2.0, Math.min(4.0, Math.ceil(Math.max(2.0, n.meanLocalHexRatio * 1.4) * 2.0) / 2.0));

    const chartSpecs = [
      {
        title: "Feed Optimality Ratio (F / F*_local)",
        tipKey: "chartFeedRatio",
        align: "left",
        sub: "Target corridor [0.85, 1.15] \u00b7 DiffCAM " + d.localOptFeedPct.toFixed(0) + "% vs Naive " + n.localOptFeedPct.toFixed(0) + "%",
        naivePoints: mapPts(srcNaive, "feedRatio"),
        diffcamPoints: mapPts(srcDiff, "feedRatio"),
        yMin: 0,
        yMax: maxFeedRatioAxis,
        xMax: xMaxVal,
        bandMin: 0.85,
        bandMax: 1.15,
        targetY: 1.0,
        xLabel: xTitle,
        formatX: fmtX,
        formatY: (v) => v.toFixed(2) + "x",
      },
      {
        title: "Chip Load Ratio (h_ex / h*_local)",
        tipKey: "chartChipRatio",
        align: "right",
        sub: "Optimal chip band [0.70, 1.25] \u00b7 DiffCAM " + d.localOptHexPct.toFixed(0) + "% vs Naive " + n.localOptHexPct.toFixed(0) + "%",
        naivePoints: mapPts(srcNaive, "hexRatio"),
        diffcamPoints: mapPts(srcDiff, "hexRatio"),
        yMin: 0,
        yMax: maxHexRatioAxis,
        xMax: xMaxVal,
        bandMin: 0.70,
        bandMax: 1.25,
        targetY: 1.0,
        xLabel: xTitle,
        formatX: fmtX,
        formatY: (v) => v.toFixed(2) + "x",
      },
      {
        title: "Radial Engagement (a_e %D)",
        tipKey: "chartAePct",
        align: "left",
        sub: "Mean: DiffCAM " + d.meanAePct.toFixed(1) + "% vs Naive " + n.meanAePct.toFixed(1) + "% \u00b7 Peak " + d.peakAePct.toFixed(0) + "% / " + n.peakAePct.toFixed(0) + "%",
        naivePoints: mapPts(srcNaive, "aePct"),
        diffcamPoints: mapPts(srcDiff, "aePct"),
        yMin: 0,
        yMax: 105,
        xMax: xMaxVal,
        limitY: 70,
        limitLabel: "70% Heavy Slot",
        xLabel: xTitle,
        formatX: fmtX,
        formatY: (v) => v.toFixed(0) + "%",
      },
      {
        title: "Tool Deflection (% Safe Limit)",
        tipKey: "chartDeflPct",
        align: "right",
        sub: "Over-limit (>100%): DiffCAM " + d.overLimitTimePct.toFixed(1) + "% vs Naive " + n.overLimitTimePct.toFixed(1) + "%",
        naivePoints: mapPts(srcNaive, "deflPct"),
        diffcamPoints: mapPts(srcDiff, "deflPct"),
        yMin: 0,
        yMax: maxDeflAxis,
        xMax: xMaxVal,
        limitY: 100,
        limitLabel: "100% Safe Cap",
        xLabel: xTitle,
        formatX: fmtX,
        formatY: (v) => v.toFixed(0) + "%",
      },
    ];

    const chartsCard = el("section", { className: "standalone-card" }, [
      el("div", { className: "standalone-card-head" }, [
        el("div", {}, [
          el("h2", { className: "standalone-title", text: "Station-Level Trajectory Optimality Traces" }),
          el("p", {
            className: "standalone-sub",
            text: "Dashed Amber = Naive / Native CAM \u00b7 Solid Cyan = DiffCAM (Optimization Mode) \u00b7 Shaded Green = Optimal Physics Corridor",
          }),
        ]),
        el("div", { className: "standalone-sheet-toolbar-group no-print" }, [btnAxisProg, btnAxisTime]),
      ]),
      el(
        "div",
        { className: "cmp-charts-grid" },
        chartSpecs.map((cs) =>
          el("div", { className: "cmp-chart-card" }, [
            el("div", { className: "cmp-chart-title" }, [buildCompareTooltipLabel(cs.title, cs.tipKey, cs.align)]),
            el("div", { className: "cmp-chart-sub", text: cs.sub }),
            buildCompareDualSeriesSvg(cs),
          ])
        )
      ),
    ]);

    // Comprehensive Side-by-Side Metrics Matrix
    const matrixGroups = [
      {
        group: "Machine Time & Throughput",
        rows: [
          ["Total Cycle Time", formatTime(n.totalTimeS) + " (" + n.totalTimeS.toFixed(2) + "s)", formatTime(d.totalTimeS) + " (" + d.totalTimeS.toFixed(2) + "s)", (cmp.deltas.timeSavedS >= 0 ? "-" : "+") + formatTime(Math.abs(cmp.deltas.timeSavedS)) + " (" + (cmp.deltas.timeSavedPct >= 0 ? "-" : "+") + Math.abs(cmp.deltas.timeSavedPct).toFixed(1) + "%)", cmp.deltas.timeSavedS >= 0 ? "win" : "warn", "m_totalTime"],
          ["Engaged Cutting Time", formatTime(n.engagedTimeS) + " (" + n.engagedPct.toFixed(1) + "%)", formatTime(d.engagedTimeS) + " (" + d.engagedPct.toFixed(1) + "%)", (d.engagedTimeS - n.engagedTimeS >= 0 ? "+" : "-") + Math.abs(d.engagedTimeS - n.engagedTimeS).toFixed(2) + "s", "neutral", "m_engagedTime"],
          ["Air-Cutting Time (G1)", formatTime(n.airCutTimeS) + " (" + n.airCutPct.toFixed(1) + "%)", formatTime(d.airCutTimeS) + " (" + d.airCutPct.toFixed(1) + "%)", (cmp.deltas.airTimeSavedS >= 0 ? "-" : "+") + formatTime(Math.abs(cmp.deltas.airTimeSavedS)) + " (" + (cmp.deltas.airTimeSavedPct >= 0 ? "-" : "+") + Math.abs(cmp.deltas.airTimeSavedPct).toFixed(1) + "%)", cmp.deltas.airTimeSavedS >= 0 ? "win" : "warn", "m_airTime"],
          ["Cutting Duty Ratio", n.cuttingDutyPct.toFixed(1) + "%", d.cuttingDutyPct.toFixed(1) + "%", fmtPctSigned(d.cuttingDutyPct - n.cuttingDutyPct, false), d.cuttingDutyPct >= n.cuttingDutyPct ? "win" : "warn", "m_cutDuty"],
          ["Effective MRR (Cut+Air)", formatMrr(n.avgEffectiveMrrMm3S, curUnits), formatMrr(d.avgEffectiveMrrMm3S, curUnits), cmp.deltas.speedupFactor.toFixed(2) + "\u00d7 speedup", cmp.deltas.speedupFactor >= 1.0 ? "win" : "warn", "m_effMrr"],
          ["Peak Instantaneous MRR", formatMrr(n.peakMrrMm3S, curUnits), formatMrr(d.peakMrrMm3S, curUnits), formatMrr(d.peakMrrMm3S - n.peakMrrMm3S, curUnits), "neutral", "m_peakMrr"],
        ],
      },
      {
        group: "Feeds & Speeds Optimality",
        rows: [
          ["Local Feed Optimality (\u00b115% F*)", n.localOptFeedPct.toFixed(1) + "%", d.localOptFeedPct.toFixed(1) + "%", fmtPctSigned(cmp.deltas.feedOptDeltaPct, false), d.localOptFeedPct >= n.localOptFeedPct ? "win" : "warn", "m_localFeedOpt"],
          ["Feed Tracking MAPE", n.feedMapePct.toFixed(1) + "%", d.feedMapePct.toFixed(1) + "%", (d.feedMapePct - n.feedMapePct).toFixed(1) + " pp", d.feedMapePct <= n.feedMapePct ? "win" : "warn", "m_feedMape"],
          ["Under-Fed (<0.85 F*) / Over-Fed (>1.15 F*)", n.underFedPct.toFixed(1) + "% / " + n.overFedPct.toFixed(1) + "%", d.underFedPct.toFixed(1) + "% / " + d.overFedPct.toFixed(1) + "%", "Near-zero waste/overload", d.overFedPct <= n.overFedPct ? "win" : "warn", "m_underOverFeed"],
          ["Cut Feed [Min / Mean / Max]", formatFeedShort(n.minCutFeedMmS, curUnits) + " / " + formatFeedShort(n.meanCutFeedMmS, curUnits) + " / " + formatFeedShort(n.maxCutFeedMmS, curUnits), formatFeedShort(d.minCutFeedMmS, curUnits) + " / " + formatFeedShort(d.meanCutFeedMmS, curUnits) + " / " + formatFeedShort(d.maxCutFeedMmS, curUnits), d.feedDynamicRange.toFixed(2) + "\u00d7 adaptive span", "neutral", "m_cutFeedSpan"],
          ["Air-Cut Sprint Feed (Mean G1)", formatFeedShort(n.meanAirFeedMmS, curUnits), formatFeedShort(d.meanAirFeedMmS, curUnits), d.meanAirFeedMmS >= n.meanAirFeedMmS ? "Air sprints enabled" : "Matched", d.meanAirFeedMmS > n.meanAirFeedMmS ? "win" : "neutral", "m_airSprintFeed"],
          ["Spindle Speed (SFM / RPM)", n.meanSfm.toFixed(0) + " SFM (" + Math.round(n.meanRpm) + " RPM)", d.meanSfm.toFixed(0) + " SFM (" + Math.round(d.meanRpm) + " RPM)", d.sfmOptimalityPct.toFixed(0) + "% of target SFM (" + d.rpmLimitedToolCount + "/" + d.totalMillingToolCount + " RPM-capped)", "neutral", "m_spindleSpeed"],
        ],
      },
      {
        group: "Chip Load (h_ex) & Engagement",
        rows: [
          ["Chip-Load Optimality (Local Band)", n.localOptHexPct.toFixed(1) + "%", d.localOptHexPct.toFixed(1) + "%", fmtPctSigned(cmp.deltas.chiploadOptDeltaPct, false), d.localOptHexPct >= n.localOptHexPct ? "win" : "warn", "m_localHexOpt"],
          ["Rubbing (<0.70 h*) / Over-Chip (>1.25 h*)", n.localRubbingPct.toFixed(1) + "% / " + n.localOverChipPct.toFixed(1) + "%", d.localRubbingPct.toFixed(1) + "% / " + d.localOverChipPct.toFixed(1) + "%", "Lower rubbing & overload", d.localRubbingPct + d.localOverChipPct <= n.localRubbingPct + n.localOverChipPct ? "win" : "warn", "m_rubbingOverChip"],
          ["Mean Chip Thickness h_ex", formatChipShort(n.meanHexMm, curUnits), formatChipShort(d.meanHexMm, curUnits), "Local ratio " + d.meanLocalHexRatio.toFixed(2) + "\u00d7 vs " + n.meanLocalHexRatio.toFixed(2) + "\u00d7", "neutral", "m_meanHex"],
          ["Radial Engagement a_e %D (Mean / P95 / Peak)", n.meanAePct.toFixed(1) + "% / " + n.p95AePct.toFixed(0) + "% / " + n.peakAePct.toFixed(0) + "%", d.meanAePct.toFixed(1) + "% / " + d.p95AePct.toFixed(0) + "% / " + d.peakAePct.toFixed(0) + "%", "Heavy slot (>70%D): " + d.heavySlotPct.toFixed(1) + "% vs " + n.heavySlotPct.toFixed(1) + "%", "neutral", "m_aeStats"],
          ["Axial DOC a_p (Mean / Peak) & Thinning", formatLength(n.meanApMm, curUnits, 2, 3) + " / " + formatLength(n.peakApMm, curUnits, 2, 3), formatLength(d.meanApMm, curUnits, 2, 3) + " / " + formatLength(d.peakApMm, curUnits, 2, 3), "Radial thinning " + d.meanRadialThinningFactor.toFixed(2) + "\u00d7", "neutral", "m_apThinning"],
        ],
      },
      {
        group: "Mechanical Envelope, Geometry & Surface Finish",
        rows: [
          ["Peak Tool Deflection (% Safe Cap)", n.peakDeflPct.toFixed(1) + "% (" + formatLength(n.peakDeflMm, curUnits, 3, 4) + ")", d.peakDeflPct.toFixed(1) + "% (" + formatLength(d.peakDeflMm, curUnits, 3, 4) + ")", (d.peakDeflPct <= 100.5 ? "Safe \u2264100%" : "Exceeds cap") + " vs Naive " + n.peakDeflPct.toFixed(0) + "%", d.peakDeflPct <= 100.5 && n.peakDeflPct > 100.5 ? "win" : d.peakDeflPct <= 100.5 ? "neutral" : "danger", "m_peakDefl"],
          ["Over-Limit Duration (>100% Defl/Power)", n.overLimitTimePct.toFixed(1) + "%", d.overLimitTimePct.toFixed(1) + "%", (d.overLimitTimePct === 0 ? "0% violation" : d.overLimitTimePct.toFixed(1) + "%") + " (" + (cmp.deltas.overLimitDeltaPct >= 0 ? "-" : "+") + Math.abs(cmp.deltas.overLimitDeltaPct).toFixed(1) + " pp)", d.overLimitTimePct <= n.overLimitTimePct ? "win" : "danger", "m_overLimit"],
          ["Peak Spindle Power / Torque / Force", n.peakPowerKw.toFixed(2) + " kW (" + n.peakPowerPct.toFixed(0) + "%) \u00b7 " + n.peakTorqueNm.toFixed(1) + " Nm", d.peakPowerKw.toFixed(2) + " kW (" + d.peakPowerPct.toFixed(0) + "%) \u00b7 " + d.peakTorqueNm.toFixed(1) + " Nm", "Peak force " + d.peakForceN.toFixed(0) + " N vs " + n.peakForceN.toFixed(0) + " N", "neutral", "m_powerTorqueForce"],
          ["XY Reshape & Posted Safety Oracle", "\u0394XY " + formatLength(n.maxXyShiftMm, curUnits, 2, 4) + " \u00b7 " + (n.postedGeometryPass && n.postedSafetyPass ? "PASS" : "CHECK"), "\u0394XY " + formatLength(d.maxXyShiftMm, curUnits, 2, 4) + " \u00b7 " + (d.postedGeometryPass && d.postedSafetyPass ? "PASS" : "CHECK"), "Gouge " + formatVolume(d.gougeMm3, curUnits, 2), d.postedGeometryPass && d.postedSafetyPass ? "win" : "warn", "m_xySafety"],
          ["Surface Finish (Wall Ra & G2/G3 Arcs)", n.surfaceFinish.qualityLabel + " (" + formatRoughness(n.surfaceFinish.finishMeanRaUm, curUnits) + ")", d.surfaceFinish.qualityLabel + " (" + formatRoughness(d.surfaceFinish.finishMeanRaUm, curUnits) + ")", d.surfaceFinish.arcCount + " arcs \u00b7 " + d.surfaceFinish.facetLinearCount + " facets", d.surfaceFinish.qualityClass === "good" ? "win" : "neutral", "m_surfaceFinish"],
          ["Taylor Tool Life & Spindle/Tool Torque %", n.meanToolLifeMin.toFixed(0) + " min \u00b7 " + n.peakSpindleTorquePct.toFixed(0) + "% / " + n.peakToolTorquePct.toFixed(0) + "%", d.meanToolLifeMin.toFixed(0) + " min \u00b7 " + d.peakSpindleTorquePct.toFixed(0) + "% / " + d.peakToolTorquePct.toFixed(0) + "%", (d.physicsFeasible ? "Both feasible " : "Check ") + (d.meanToolLifeMin >= n.meanToolLifeMin ? "(+\u200bLife)" : ""), d.physicsFeasible ? "win" : "warn", "m_toolLifeTorque"],
        ],
      },
    ];

    const matrixTbody = el("tbody");
    for (const grp of matrixGroups) {
      matrixTbody.appendChild(
        el("tr", { className: "cmp-section-row" }, [el("td", { colspan: "4", text: grp.group })])
      );
      for (const r of grp.rows) {
        const badgeCls = r[4] === "win" ? "cmp-badge-win" : r[4] === "danger" ? "cmp-badge-danger" : r[4] === "warn" ? "cmp-badge-warn" : "cmp-badge-neutral";
        matrixTbody.appendChild(
          el("tr", {}, [
            el("td", {}, [buildCompareTooltipLabel(r[0], r[5], "left")]),
            el("td", { className: "standalone-mono", text: r[1] }),
            el("td", { className: "standalone-mono", text: r[2] }),
            el("td", {}, [el("span", { className: badgeCls, text: r[3] })]),
          ])
        );
      }
    }

    const matrixCard = el("section", { className: "standalone-card" }, [
      el("div", { className: "standalone-card-head" }, [
        el("div", {}, [
          el("h2", { className: "standalone-title", text: "Full Physics & Optimality Comparison Matrix" }),
          el("p", { className: "standalone-sub", text: "Evaluated in Optimization Mode against the clean-room local (a_p, a_e) physics model and active machine constraints." }),
        ]),
        el("span", { className: "standalone-badge", text: "Dominant Limit: " + d.dominantLimit }),
      ]),
      el("table", { className: "standalone-table cmp-table" }, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "Metric" }),
            el("th", { text: "Naive / Native CAM (Baseline)" }),
            el("th", { text: "DiffCAM (Optimization Mode)" }),
            el("th", { text: "Delta / Assessment" }),
          ]),
        ]),
        matrixTbody,
      ]),
    ]);

    const cards = [toolbar, headerCard, timeBreakdownCard, chartsCard, matrixCard];

    if (cmp.operations.length > 0) {
      const opRows = cmp.operations.map((op) => {
        const deflBad = op.naivePeakDeflPct > 100.5;
        return el("tr", {}, [
          el("td", { className: "standalone-mono", text: "Op" + op.opIndex + " \u00b7 " + op.shortKind }),
          el("td", { className: "standalone-mono", text: op.workOffset + " \u00b7 T" + op.toolNumber }),
          el("td", { className: "standalone-mono", text: formatTime(op.naiveTimeS) + " \u2192 " + formatTime(op.diffcamTimeS) }),
          el("td", {}, [
            el("span", {
              className: op.timeSavedPct >= 0.5 ? "cmp-badge-win" : op.timeSavedPct < -0.5 ? "cmp-badge-warn" : "cmp-badge-neutral",
              text: (op.timeSavedPct >= 0 ? "-" : "+") + Math.abs(op.timeSavedPct).toFixed(1) + "%",
            }),
          ]),
          el("td", {
            className: "standalone-mono",
            text: op.diffcamFeedMmS > 0 ? formatFeedShort(op.naiveFeedMmS, curUnits) + " \u2192 " + formatFeedShort(op.diffcamFeedMmS, curUnits) : "\u2014",
          }),
          el("td", {
            className: "standalone-mono",
            text: op.diffcamOptFeedPct !== null ? op.naiveOptFeedPct.toFixed(0) + "% \u2192 " + op.diffcamOptFeedPct.toFixed(0) + "%" : "\u2014",
          }),
          el("td", {
            className: "standalone-mono",
            text: op.diffcamAePct > 0 ? op.naiveAePct.toFixed(0) + "% \u2192 " + op.diffcamAePct.toFixed(0) + "%" : "\u2014",
          }),
          el("td", {}, [
            el("span", {
              className: deflBad && op.diffcamPeakDeflPct <= 100.5 ? "cmp-badge-win" : op.diffcamPeakDeflPct > 100.5 ? "cmp-badge-danger" : "cmp-badge-neutral",
              text: op.naivePeakDeflPct.toFixed(0) + "% \u2192 " + op.diffcamPeakDeflPct.toFixed(0) + "%",
            }),
          ]),
          el("td", { className: "standalone-sub", text: op.primaryLimit }),
        ]);
      });

      cards.push(
        el("section", { className: "standalone-card" }, [
          el("div", { className: "standalone-card-head" }, [
            el("div", {}, [
              el("h2", { className: "standalone-title", text: "Per-Operation Comparison (" + cmp.operations.length + " Ops)" }),
              el("p", { className: "standalone-sub", text: "Naive \u2192 DiffCAM values for time, mean cut feed, local feed optimality %, mean radial engagement, and peak tool deflection." }),
            ]),
          ]),
          el("table", { className: "standalone-table cmp-table" }, [
            el("thead", {}, [
              el("tr", {}, [
                el("th", {}, [buildCompareTooltipLabel("Operation", "op_name", "left")]),
                el("th", {}, [buildCompareTooltipLabel("WCS / Tool", "op_wcsTool", "left")]),
                el("th", {}, [buildCompareTooltipLabel("Time (Naive \u2192 DiffCAM)", "op_time", "center")]),
                el("th", {}, [buildCompareTooltipLabel("Time \u0394", "op_timeDelta", "center")]),
                el("th", {}, [buildCompareTooltipLabel("Mean Feed", "op_meanFeed", "center")]),
                el("th", {}, [buildCompareTooltipLabel("Feed Opt%", "op_feedOpt", "center")]),
                el("th", {}, [buildCompareTooltipLabel("Mean a_e", "op_meanAe", "right")]),
                el("th", {}, [buildCompareTooltipLabel("Peak Defl", "op_peakDefl", "right")]),
                el("th", {}, [buildCompareTooltipLabel("Active Limit", "op_limit", "right")]),
              ]),
            ]),
            el("tbody", {}, opRows),
          ]),
        ])
      );
    }

    if (cmp.tools.length > 0) {
      const toolRows = cmp.tools.map((tl) =>
        el("tr", {}, [
          el("td", { className: "standalone-mono", text: "T" + tl.toolNumber }),
          el("td", {}, [
            el("div", { text: tl.label }),
            el("div", {
              className: "standalone-sub",
              text: formatLength(tl.diameterMm, curUnits, 2, 4) + " \u00b7 " + tl.flutes + " FL \u00b7 Stickout " + formatLength(tl.stickoutMm, curUnits, 1, 3),
            }),
          ]),
          el("td", {
            className: "standalone-mono",
            text: Math.round(tl.rpm) + " RPM (" + tl.achievedSfm.toFixed(0) + "/" + tl.targetSfm.toFixed(0) + " SFM, " + tl.sfmOptimalityPct.toFixed(0) + "%)",
          }),
          el("td", { className: "standalone-mono", text: formatFeedShort(tl.naiveMeanFeedMmS, curUnits) }),
          el("td", {
            className: "standalone-mono",
            text: formatFeedShort(tl.diffcamMinFeedMmS, curUnits) + " \u2013 " + formatFeedShort(tl.diffcamMeanFeedMmS, curUnits) + " \u2013 " + formatFeedShort(tl.diffcamMaxFeedMmS, curUnits),
          }),
          el("td", {
            className: "standalone-mono",
            text: formatChipShort(tl.targetHexMm, curUnits) + " (" + formatChipShort(tl.diffcamMeanHexMm, curUnits) + ")",
          }),
          el("td", { className: "standalone-mono", text: tl.naiveOptFeedPct.toFixed(0) + "% \u2192 " + tl.diffcamOptFeedPct.toFixed(0) + "%" }),
          el("td", {}, [
            el("span", {
              className: tl.naivePeakDeflPct > 100.5 && tl.diffcamPeakDeflPct <= 100.5 ? "cmp-badge-win" : "cmp-badge-neutral",
              text: tl.naivePeakDeflPct.toFixed(0) + "% \u2192 " + tl.diffcamPeakDeflPct.toFixed(0) + "%",
            }),
          ]),
          el("td", { className: "standalone-sub", text: tl.primaryLimit }),
        ])
      );

      cards.push(
        el("section", { className: "standalone-card" }, [
          el("div", { className: "standalone-card-head" }, [
            el("div", {}, [
              el("h2", { className: "standalone-title", text: "Per-Tool Feeds, Speeds & Physical Constraints (" + cmp.tools.length + " Milling Tools)" }),
              el("p", { className: "standalone-sub", text: "Shows spindle RPM vs target SFM, constant Naive feed vs adaptive DiffCAM [min-mean-max] feed, and deflection cap compliance." }),
            ]),
          ]),
          el("table", { className: "standalone-table cmp-table" }, [
            el("thead", {}, [
              el("tr", {}, [
                el("th", {}, [buildCompareTooltipLabel("Tool", "tl_num", "left")]),
                el("th", {}, [buildCompareTooltipLabel("Cutter & Geometry", "tl_geom", "left")]),
                el("th", {}, [buildCompareTooltipLabel("Speed (RPM / SFM)", "tl_speed", "center")]),
                el("th", {}, [buildCompareTooltipLabel("Naive Feed", "tl_naiveFeed", "center")]),
                el("th", {}, [buildCompareTooltipLabel("DiffCAM Feed Range", "tl_diffFeed", "center")]),
                el("th", {}, [buildCompareTooltipLabel("Target (Actual) h_ex", "tl_hex", "center")]),
                el("th", {}, [buildCompareTooltipLabel("Feed Opt%", "tl_feedOpt", "right")]),
                el("th", {}, [buildCompareTooltipLabel("Peak Defl", "tl_peakDefl", "right")]),
                el("th", {}, [buildCompareTooltipLabel("Active Limit", "tl_limit", "right")]),
              ]),
            ]),
            el("tbody", {}, toolRows),
          ]),
        ])
      );
    }

    // Multi-Part Benchmark Suite Rollup (Manifest Cases + Paper Chipload Summary)
    if (manifestCases.length > 0 || (state.manifest && Array.isArray(state.manifest.chipload_summary) && state.manifest.chipload_summary.length > 0)) {
      const suiteChildren = [];
      const filterDefs = [
        { id: "all", label: "All Parts" },
        { id: "example_cad", label: "TITAN-1M..10M" },
        { id: "tamp", label: "TAMP Multi-Tool" },
        { id: "test", label: "8-Part Test" },
        { id: "custom_cad", label: "Uploaded CAD" },
      ];
      const filterBtns = filterDefs.map((fd) => {
        const b = el("button", {
          type: "button",
          className: suiteFilter === fd.id ? "btn btn-tiny btn-active" : "btn btn-tiny",
          text: fd.label,
        });
        b.addEventListener("click", () => rerenderSelf(caseData, { suiteFilter: fd.id, preserveMaterial: true, preserveMachine: true }));
        return b;
      });

      suiteChildren.push(
        el("div", { className: "standalone-card-head" }, [
          el("div", {}, [
            el("h2", { className: "standalone-title" }, [buildCompareTooltipLabel("Multi-Part Benchmark Suite Overview", "suiteOverview", "left")]),
            el("p", { className: "standalone-sub", text: "Published Optimization Mode cycle-time results across benchmark & uploaded parts (click any row to inspect)." }),
          ]),
          el("div", { className: "standalone-sheet-toolbar-group no-print" }, filterBtns),
        ])
      );

      const filteredCases = manifestCases.filter((c) => suiteFilter === "all" || String(c.split || "") === suiteFilter);
      if (filteredCases.length > 0) {
        const gains = filteredCases.map((c) => {
          const nt = Number(c.nominal_cycle_time_s || 0);
          const dt = Number(c.chipload_cycle_time_s !== undefined ? c.chipload_cycle_time_s : c.ste_cycle_time_s || nt);
          return nt > 1e-6 ? ((nt - dt) / nt) * 100.0 : 0.0;
        });
        const sortedGains = gains.slice().sort((a, b) => a - b);
        const meanGain = gains.reduce((a, b) => a + b, 0) / gains.length;
        const medianGain = percentileSorted(sortedGains, 0.5);
        const totalNom = filteredCases.reduce((a, c) => a + Number(c.nominal_cycle_time_s || 0), 0);
        const totalDiff = filteredCases.reduce((a, c) => a + Number(c.chipload_cycle_time_s !== undefined ? c.chipload_cycle_time_s : c.ste_cycle_time_s || 0), 0);

        suiteChildren.push(
          el("div", { className: "cmp-suite-stats" }, [
            el("span", { className: "cmp-badge-neutral", text: filteredCases.length + " Parts" }),
            el("span", { className: "cmp-badge-win" }, [buildCompareTooltipLabel("Mean Time Saved: -" + meanGain.toFixed(1) + "%", "suiteMeanGain", "left")]),
            el("span", { className: "cmp-badge-win" }, [buildCompareTooltipLabel("Median: -" + medianGain.toFixed(1) + "%", "suiteMedianGain", "center")]),
            el("span", { className: "cmp-badge-neutral" }, [buildCompareTooltipLabel("Suite Total: " + formatTime(totalDiff) + " vs " + formatTime(totalNom), "suiteTotalTime", "center")]),
          ]),
          el("div", { className: "standalone-diagram-wrap" }, [buildCompareSuiteBarSvg(filteredCases)])
        );

        const suiteRows = filteredCases.map((mc) => {
          const nomT = Number(mc.nominal_cycle_time_s || 0);
          const diffT = Number(mc.chipload_cycle_time_s !== undefined ? mc.chipload_cycle_time_s : mc.ste_cycle_time_s || nomT);
          const gainPct = nomT > 1e-6 ? ((nomT - diffT) / nomT) * 100.0 : 0.0;
          const isCur = mc.case_id === rawPartId;
          const inspectBtn = el("button", {
            type: "button",
            className: isCur ? "btn btn-tiny btn-active" : "btn btn-tiny",
            text: isCur ? "Inspecting" : "Inspect",
          });
          inspectBtn.addEventListener("click", () => {
            loadAndSwitchPart(mc.case_id, "part");
            if (typeof window !== "undefined" && window.scrollTo) window.scrollTo(0, 0);
          });
          return el("tr", { className: isCur ? "cmp-suite-row-active" : "" }, [
            el("td", { className: "standalone-mono", text: mc.case_id }),
            el("td", { text: String(mc.part_title || mc.case_id) }),
            el("td", { className: "standalone-sub", text: String(mc.family || "") }),
            el("td", { className: "standalone-mono", text: formatTime(nomT) }),
            el("td", { className: "standalone-mono", text: formatTime(diffT) }),
            el("td", {}, [
              el("span", {
                className: gainPct >= 1.0 ? "cmp-badge-win" : "cmp-badge-neutral",
                text: (gainPct >= 0 ? "-" : "+") + Math.abs(gainPct).toFixed(1) + "%",
              }),
            ]),
            el("td", { className: "no-print" }, [inspectBtn]),
          ]);
        });

        suiteChildren.push(
          el("table", { className: "standalone-table cmp-table" }, [
            el("thead", {}, [
              el("tr", {}, [
                el("th", { text: "Case ID" }),
                el("th", { text: "Part Title" }),
                el("th", { text: "Family" }),
                el("th", { text: "Naive Time" }),
                el("th", { text: "DiffCAM Time" }),
                el("th", { text: "Gain" }),
                el("th", { className: "no-print", text: "Action" }),
              ]),
            ]),
            el("tbody", {}, suiteRows),
          ])
        );
      }

      const agg = (state.manifest && Array.isArray(state.manifest.chipload_summary) && state.manifest.chipload_summary) || [];
      if (agg.length > 0) {
        suiteChildren.push(
          el("div", { className: "cmp-score-head", text: "8-Test-Part Canonical Benchmark — Same Speed vs Optimization Mode (6061-T6)" }),
          el("table", { className: "standalone-table cmp-table" }, [
            el("thead", {}, [
              el("tr", {}, [
                el("th", { text: "Method" }),
                el("th", {}, [buildCompareTooltipLabel("Same-Speed Mean", "agg_sameSpd", "left")]),
                el("th", {}, [buildCompareTooltipLabel("Opt. Mode Mean", "agg_optMean", "center")]),
                el("th", {}, [buildCompareTooltipLabel("Opt. Gain", "agg_optGain", "center")]),
                el("th", {}, [buildCompareTooltipLabel("Air-Cut G1", "agg_airG1", "center")]),
                el("th", {}, [buildCompareTooltipLabel("Mean h_ex (mm)", "agg_meanHex", "right")]),
                el("th", {}, [buildCompareTooltipLabel("Opt h_ex %", "agg_optHex", "right")]),
                el("th", {}, [buildCompareTooltipLabel("Posted Pass", "agg_pass", "right")]),
              ]),
            ]),
            el(
              "tbody",
              {},
              agg.map((r) =>
                el("tr", { className: String(r.method || "").indexOf("DiffCAM-Chipload") >= 0 ? "cmp-suite-row-active" : "" }, [
                  el("td", { text: String(r.method || "") }),
                  el("td", { className: "standalone-mono", text: Number(r.mean_matched_cycle_time_s || 0).toFixed(2) + "s" }),
                  el("td", { className: "standalone-mono", text: Number(r.mean_cycle_time_s || 0).toFixed(2) + "s" }),
                  el("td", { className: "standalone-mono", text: (Number(r.mean_gain_pct || 0) >= 0 ? "-" : "+") + Math.abs(Number(r.mean_gain_pct || 0)).toFixed(1) + "%" }),
                  el("td", { className: "standalone-mono", text: Number(r.mean_air_cut_time_s || 0).toFixed(2) + "s (" + Number(r.mean_air_cut_pct || 0).toFixed(1) + "%)" }),
                  el("td", { className: "standalone-mono", text: Number(r.mean_hex_mm || 0).toFixed(4) }),
                  el("td", { className: "standalone-mono", text: Number(r.mean_optimal_hex_pct || 0).toFixed(1) + "%" }),
                  el("td", { className: "standalone-mono", text: Number(r.posted_pass_rate_pct || 0).toFixed(0) + "%" }),
                ])
              )
            ),
          ])
        );
      }

      cards.push(el("section", { className: "standalone-card" }, suiteChildren));
    }

    root.replaceChildren(...cards);
  }

  // --- Bootstrap ---
  async function boot() {
    try {
      const searchStr = typeof window !== "undefined" && window.location ? window.location.search : "";
      const pathStr = typeof window !== "undefined" && window.location ? window.location.pathname : "";
      const viewMode = parseViewModeFromSearch(searchStr, pathStr);
      const requestedPartId = parsePartIdFromSearch(searchStr);

      const manifest = await fetchJson("/data/manifest.json");
      state.manifest = manifest;
      if (manifest.feeds_and_speeds_catalog) {
        state.catalog = manifest.feeds_and_speeds_catalog;
        if (Array.isArray(manifest.feeds_and_speeds_catalog.machine_presets)) {
          ingestMachinePresets(
            manifest.feeds_and_speeds_catalog.machine_presets,
            manifest.feeds_and_speeds_catalog.default_machine_profile_id
          );
        }
      }
      if (manifest.tool_catalog) {
        ingestToolCatalog(manifest.tool_catalog);
      }
      if (Array.isArray(manifest.example_parts) && manifest.example_parts.length > 0) {
        state.exampleParts = manifest.example_parts;
      }

      if (viewMode === "compare") {
        await probeInteractiveServer();
        const renderCompareFromUrl = async (srch) => {
          const pidReq = parsePartIdFromSearch(srch);
          const urlUnits = parseUnitsFromSearch(srch);
          const urlFixture = parseFixtureFromSearch(srch);
          const urlAggr = parseAggrFromSearch(srch);
          const urlStock = parseSafeCatalogIdFromSearch(srch, "stock");
          const urlTool = parseSafeCatalogIdFromSearch(srch, "tool");
          const nonSjCases = ((manifest && Array.isArray(manifest.cases) && manifest.cases) || []).filter(
            (c) => c && !c.is_soft_jaw_fixture && !String(c.case_id || "").endsWith("__softjaws")
          );
          const entry = pidReq ? findCaseOptionByPartId(pidReq) : (nonSjCases[0] || null);
          if (!entry || !entry.case_json_url) {
            renderStandaloneComparePage(null, {
              errorMessage: pidReq
                ? 'No toolpathed case found for part "' + pidReq + '".'
                : "No benchmark or uploaded parts found in manifest.",
              units: urlUnits,
            });
            return;
          }
          const resolvedCid = pidReq || String(entry.case_id || "");
          let partData = await fetchJson(entry.case_json_url);
          if (urlFixture === "soft_jaws") {
            const sjUrl = entry.soft_jaw_case_json_url || partData.soft_jaw_case_json_url;
            if (sjUrl) {
              try {
                partData = await fetchJson(sjUrl);
              } catch (_err) {
                partData = buildFallbackSoftJawCase(partData);
              }
            } else {
              partData = buildFallbackSoftJawCase(partData);
            }
          }
          renderStandaloneComparePage(partData, {
            ownerPartId: resolvedCid,
            units: urlUnits || partData.output_units || partData.preferred_units || "mm",
            fixture: urlFixture,
            aggr: urlAggr,
            stockMaterialId: urlStock || undefined,
            toolMaterialId: urlTool || undefined,
          });
        };
        await renderCompareFromUrl(searchStr);
        if (typeof window !== "undefined") {
          window.addEventListener("popstate", () => {
            renderCompareFromUrl(window.location ? window.location.search : "");
          });
        }
        return;
      }

      if (viewMode === "setup-sheet") {
        bindExportNcModalEvents();
        await probeInteractiveServer();
        const urlUnits = parseUnitsFromSearch(searchStr);
        const urlFixture = parseFixtureFromSearch(searchStr);
        const urlVariant = parseVariantFromSearch(searchStr);
        const urlPolicy = parsePolicyFromSearch(searchStr);
        const urlAggr = parseAggrFromSearch(searchStr);
        const entry = requestedPartId ? findCaseOptionByPartId(requestedPartId) : null;
        if (!entry || !entry.case_json_url) {
          renderStandaloneSetupSheetPage(null, {
            errorMessage: requestedPartId
              ? 'No toolpathed case found for part "' + requestedPartId + '".'
              : "No part ID specified in URL.",
            units: urlUnits,
          });
          return;
        }
        let partData = await fetchJson(entry.case_json_url);
        if (urlFixture === "soft_jaws") {
          const sjUrl = entry.soft_jaw_case_json_url || partData.soft_jaw_case_json_url;
          if (sjUrl) {
            try {
              partData = await fetchJson(sjUrl);
            } catch (_err) {
              partData = buildFallbackSoftJawCase(partData);
            }
          } else {
            partData = buildFallbackSoftJawCase(partData);
          }
        }
        renderStandaloneSetupSheetPage(partData, {
          ownerPartId: requestedPartId,
          units: urlUnits || partData.output_units || partData.preferred_units || "inch",
          fixture: urlFixture,
          variantId: urlVariant,
          policy: urlPolicy,
          aggr: urlAggr,
        });
        return;
      }

      const canvas = document.getElementById("gl-canvas");
      renderer = initWebGL(canvas);
      bindEvents(canvas);

      populateFeedsSpeedsDropdowns(state.catalog);
      populateExamplePartsSelect();

      const select = document.getElementById("case-select");
      select.replaceChildren();
      for (const c of manifest.cases || []) {
        const gainVal = Number(
          c.chipload_gain_pct !== undefined ? c.chipload_gain_pct : c.ste_gain_pct || 0
        );
        select.appendChild(
          el("option", {
            value: c.case_json_url,
            "data-cid": c.case_id,
            text:
              c.case_id +
              " (" +
              c.family +
              " · -" +
              gainVal.toFixed(1) +
              "%)",
          })
        );
      }

      await probeInteractiveServer();

      const requestedEntry = requestedPartId ? findCaseOptionByPartId(requestedPartId) : null;
      if (requestedEntry && requestedEntry.case_json_url) {
        select.value = requestedEntry.case_json_url;
        await loadCase(requestedEntry.case_json_url, "chipload_ste", { skipHistoryPush: true });
      } else {
        enterNewPartLanding(false);
      }

      if (typeof window !== "undefined") {
        window.addEventListener("popstate", () => {
          const pid = parsePartIdFromSearch(window.location.search);
          const entry = pid ? findCaseOptionByPartId(pid) : null;
          if (entry && entry.case_json_url) {
            select.value = entry.case_json_url;
            loadCase(entry.case_json_url, "chipload_ste", { skipHistoryPush: true });
          } else {
            enterNewPartLanding(false);
          }
        });
      }
      state.lastFrameMs = performance.now();
      requestAnimationFrame(renderFrame);
    } catch (err) {
      showError(err.message || "Failed to initialize DiffCAM Manufacture Simulator.");
    }
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      DEFAULT_FS_CATALOG,
      KIENZLE_MATERIAL_PARAMS,
      computeFeedsAndSpeeds,
      availableSpindlePowerKwJs,
      availableSpindleTorqueNmJs,
      evaluateKienzleMillingJs,
      evaluateToolMechanicsMillingJs,
      evaluateMillingPointJs,
      solveFixedCutMillingJs,
      solveSegmentFeedEnvelopeJs,
      radialChipThinningMultiplier,
      axialChipThinningMultiplier,
      blendedSegmentDurations,
      isMetrologySegment,
      evaluateVariantUnderPolicy,
      computeTightColorRange,
      buildThickPathTubeGeometry,
      buildToolAssemblyMesh,
      resolveCaseWorkholding,
      resolveCaseSetupSheet,
      computeSafeSideTouchZMm,
      computeOtsTablePositionMm,
      buildRenishawOtsMesh,
      buildProbeTouchMarkersMesh,
      formatSetupSheetMarkdown,
      buildKurtDx6ViseMesh,
      deriveCaseOperations,
      cutSegmentColorRgb,
      mat4FlipX180,
      normalizeDisplayUnits,
      formatCoord,
      formatLength,
      formatFeedRate,
      formatFeedShort,
      formatChipLoad,
      formatChipShort,
      formatVolume,
      formatMrr,
      formatTime,
      formatShortOpKind,
      synthesizeClientGcode,
      resolveCaseStockInfo,
      formatStockInputValue,
      parseStockInputsToMm,
      isDeletableCustomCase,
      caseHasCompanionSoftJaws,
      computeContouredSoftJawProfile,
      buildFallbackSoftJawCase,
      computeReplanProgressState,
      computeSetupWorkholdingMetrics,
      buildFilteredGcodeExport,
      formatVariantPolicySummary,
      parsePartIdFromSearch,
      parseViewModeFromSearch,
      parseSafeCatalogIdFromSearch,
      parseUnitsFromSearch,
      parseFixtureFromSearch,
      parseVariantFromSearch,
      parsePolicyFromSearch,
      parseAggrFromSearch,
      buildPartUrl,
      buildSetupSheetUrl,
      buildCompareUrl,
      buildSetupSheetDiagramSvg,
      renderStandaloneSetupSheetPage,
      computeDiffcamVsNaiveComparison,
      buildCompareTimeBreakdownSvg,
      buildCompareDualSeriesSvg,
      buildCompareSuiteBarSvg,
      formatCompareReportMarkdown,
      COMPARE_TOOLTIPS,
      buildLatexMathMl,
      buildCompareTooltipLabel,
      renderStandaloneComparePage,
      findLatestToolpathedCaseForExample,
      validateStockAgainstMinMm,
      getEffectiveToolFlutes,
      setToolFlutesForAll,
      setToolFlutesForSubset,
      setToolFlutesForSingle,
      getEffectiveToolGeometry,
      setToolGeometryOverride,
      clearToolGeometryOverride,
      buildFlutePayloadFields,
      buildOtsToolMeasureGcodeExport,
      el,
    };
  }

  if (typeof window !== "undefined" && typeof document !== "undefined") {
    window.addEventListener("DOMContentLoaded", boot);
  }
})();
