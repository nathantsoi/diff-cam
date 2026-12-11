# SPDX-License-Identifier: MIT
"""Hardened loopback-only HTTP server for the DiffCAM 3D Toolpath, Stock & CAD Simulator.

Security posture:
- Binds strictly to ``127.0.0.1``, ``::1``, or ``localhost``; refuses ``0.0.0.0`` and non-loopback binds.
- Per-route HTTP method allow-list (``GET``, ``HEAD`` on static assets & ``/api/session``; ``POST`` only on
  ``/api/machine-part`` and ``/api/delete-part``; ``405`` with accurate ``Allow`` header on all other verbs).
- Strict ``Content-Security-Policy`` (no ``unsafe-inline`` or ``unsafe-eval``), ``X-Frame-Options: DENY``,
  ``X-Content-Type-Options: nosniff``, ``Permissions-Policy``, ``Cache-Control: no-store``, and COOP/CORP.
- Expiring ``HttpOnly; SameSite=Strict`` server-side sessions + HMAC-bound Synchronizer CSRF token
  (``X-CSRF-Token`` verified via ``hmac.compare_digest``) + strict ``Origin`` / ``Sec-Fetch-Site`` validation.
- Hardened CAD file upload (``.step``, ``.stp``, ``.stl`` allow-list, <= 10 MiB limit, magic-byte & structural
  parser verification, random UUID4 quarantine filename in ``0o700`` directory outside web roots with ``0o600`` mode).
- All served file paths resolved via ``safe_resolve_under`` with trailing ``os.sep`` boundary verification,
  symlink escape prevention, and dual sliding-window rate limiters (static read + CAD compute).
"""

# TODO(security): This server is scoped as a local loopback-only (127.0.0.1 / ::1) single-operator scientific
# CAM workstation. If ever deployed beyond localhost:
#   1. Terminate TLS 1.3+ at a reverse proxy so session cookies always enforce `__Host-` + `Secure`.
#   2. Add OAuth 2.0 / OIDC authentication with MFA, leaked-password checks, and server-side RBAC ownership.
#   3. Integrate sandboxed antivirus / CDR malware scanning on quarantined CAD uploads prior to persistence.

from __future__ import annotations

import argparse
import base64
import binascii
import collections
import hashlib
import hmac
import http.cookies
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import socket
import sys
import threading
import time
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePath
from typing import Any, Deque, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cam.feeds_and_speeds import (
    DEFAULT_MACHINE_PROFILE_ID,
    MACHINE_PRESETS,
    STOCK_MATERIALS,
    TOOL_MATERIALS,
    CutterGeometrySpec,
    resolve_machine_profile,
)
from cam.multi_dialect_post import SUPPORTED_MULTI_DIALECTS
from cam.physics_optimizer import (
    ALL_GOALS,
    KIENZLE_MATERIALS,
    evaluate_milling_point,
    minimum_chip_thickness_mm,
    solve_fixed_cut_milling,
    solve_segment_feed_band,
    strategy_and_goal_for_op_kind,
)
from cam.probing import PROBING_DRIVERS
from cam.sc_export import export_sc_project
from cam.step_brep import is_step_payload
from cam.tamp_planner import (
    MAX_CUSTOM_STOCK_XY_MM,
    MAX_CUSTOM_STOCK_Z_MM,
    MAX_STOCK_TOP_MARGIN_MM,
    MIN_CUSTOM_STOCK_XY_MM,
    MIN_CUSTOM_STOCK_Z_MM,
    StockSizingError,
    execute_tamp_pipeline,
    export_tamp_result_to_viewer_bundle,
    inspect_unmatched_cad_drills,
    load_stl_mesh,
    preview_cad_part_setup,
)
from cam.tool_library import (
    DEFAULT_TOOL_LIBRARY,
    normalize_tool_flute_overrides,
    normalize_tool_geometry_overrides,
)
from verification.simulator_export import safe_resolve_under

LOGGER = logging.getLogger("diffcam.simulator_http")

ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_SERVED_BYTES = 64 * 1024 * 1024  # 64 MiB defensive static ceiling
MAX_JSON_BODY_BYTES = 15 * 1024 * 1024  # 15 MiB max JSON envelope (covers 10 MiB base64 CAD)
MAX_DELETE_BODY_BYTES = 16 * 1024  # 16 KiB max JSON body for /api/delete-part
MAX_PHYSICS_BODY_BYTES = 64 * 1024  # 64 KiB max JSON body for /api/evaluate-physics
MAX_UPLOAD_CAD_BYTES = 10 * 1024 * 1024  # 10 MiB max decoded CAD binary/STEP payload

RATE_LIMIT_MAX_REQUESTS = 240
RATE_LIMIT_WINDOW_S = 10.0
COMPUTE_RATE_LIMIT_MAX = 15
COMPUTE_RATE_LIMIT_WINDOW_S = 60.0

SESSION_TTL_S = 1800  # 30-minute session expiration
MAX_ACTIVE_SESSIONS = 256

SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CUSTOM_CASE_ID_RE = re.compile(r"^custom-[A-Za-z0-9][A-Za-z0-9_-]{0,56}$")
SAFE_TITLE_CHARS_RE = re.compile(r"[^A-Za-z0-9 _.#+/()-]+")

ALLOWED_CAD_EXTENSIONS = frozenset({".step", ".stp", ".stl"})
ALLOWED_UNIT_SYSTEMS = frozenset({"inches", "millimeters", "both"})
ALLOWED_OUTPUT_UNITS = frozenset({"mm", "inch"})
ALLOWED_SETUP_MODES = frozenset({"auto", "single_op1", "dual_op1_op2"})
ALLOWED_CRIB_MODES = frozenset({"selected_crib", "all_unit", "full_unit_library"})
ALLOWED_STOCK_MODES = frozenset({"auto", "custom"})

EXTENSION_CONTENT_TYPES: Dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".stl": "application/octet-stream",
    ".sc": "application/octet-stream",
    ".rustcnc": "application/octet-stream",
    ".camotics": "application/json; charset=utf-8",
    ".nc": "text/plain; charset=utf-8",
    ".ngc": "text/plain; charset=utf-8",
    ".eia": "text/plain; charset=utf-8",
}

SECURITY_HEADERS: Tuple[Tuple[str, str], ...] = (
    (
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'self'; "
        "form-action 'none'; frame-ancestors 'none'",
    ),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=(), usb=()"),
    ("Referrer-Policy", "no-referrer"),
    ("Cache-Control", "no-store"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
)

EXAMPLE_PARTS_ALLOWLIST: Dict[str, Tuple[str, str]] = {
    f"titan-m{i}": (f"Titan-M{i}.step", f"TITAN-{i}M Building Block")
    for i in range(1, 11)
}


def _resolve_session_secret() -> bytes:
    """Multi-tiered secret resolution without any hardcoded literal fallback."""
    env_val = os.getenv("DIFFCAM_SESSION_SECRET", "").strip()
    if len(env_val) >= 32:
        return env_val.encode("utf-8")
    secret_file = Path(os.getenv("DIFFCAM_SESSION_SECRET_FILE", "")).expanduser() if os.getenv("DIFFCAM_SESSION_SECRET_FILE") else None
    if secret_file and secret_file.is_file():
        raw = secret_file.read_text(encoding="utf-8").strip()
        if len(raw) >= 32:
            return raw.encode("utf-8")
    LOGGER.warning(
        "DIFFCAM_SESSION_SECRET not configured; generating ephemeral 256-bit OS CSPRNG secret (instance-isolated)."
    )
    return secrets.token_bytes(32)


def _atomic_write_json(target_path: Path, payload: Dict[str, Any], *, mode: int = 0o644) -> None:
    """Atomically write a JSON dictionary to ``target_path`` via a sibling temp file."""
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    tmp_path = safe_resolve_under(target_path.parent, f".{target_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        view = memoryview(raw)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
    finally:
        os.close(fd)
    try:
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def validate_loopback_host(host: str) -> str:
    """Ensure ``host`` resolves strictly to a loopback interface (never ``0.0.0.0`` or ``::``)."""
    if not isinstance(host, str):
        raise ValueError("Host must be a string.")
    cleaned = host.strip().lower()
    if cleaned in ALLOWED_LOOPBACK_HOSTS:
        return cleaned
    try:
        ip = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Refusing non-loopback bind host {host!r}; use '127.0.0.1', '::1', or 'localhost'."
        ) from exc
    if not ip.is_loopback or ip.is_unspecified:
        raise ValueError(
            f"Refusing non-loopback bind address {host!r}; servers MUST listen on 127.0.0.1 or localhost."
        )
    return cleaned


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = RATE_LIMIT_MAX_REQUESTS, window_s: float = RATE_LIMIT_WINDOW_S) -> None:
        self._max_requests = int(max_requests)
        self._window_s = float(window_s)
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = collections.defaultdict(collections.deque)

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self._window_s
        with self._lock:
            q = self._hits[client_key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self._max_requests:
                return False
            q.append(now)
            return True


class SessionStore:
    """Expiring server-side session & Synchronizer CSRF token manager."""

    def __init__(self, secret_key: bytes, ttl_s: float = SESSION_TTL_S) -> None:
        self._secret = bytes(secret_key)
        self._ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        self._sessions: Dict[str, Tuple[str, float]] = {}  # sid -> (csrf_nonce, expires_monotonic)

    def _derive_csrf(self, sid: str, nonce: str) -> str:
        msg = f"{sid}:{nonce}".encode("ascii")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def _prune_unlocked(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._sessions.items() if exp <= now]
        for k in expired:
            self._sessions.pop(k, None)
        while len(self._sessions) >= MAX_ACTIVE_SESSIONS:
            oldest_sid = next(iter(self._sessions))
            self._sessions.pop(oldest_sid, None)

    def get_or_create(self, incoming_sid: Optional[str]) -> Tuple[str, str, bool]:
        """Return ``(sid, csrf_token, is_new_cookie)``."""
        now = time.monotonic()
        with self._lock:
            self._prune_unlocked(now)
            if incoming_sid and SAFE_ID_RE.fullmatch(incoming_sid) and incoming_sid in self._sessions:
                nonce, _ = self._sessions[incoming_sid]
                self._sessions[incoming_sid] = (nonce, now + self._ttl_s)
                return incoming_sid, self._derive_csrf(incoming_sid, nonce), False
            sid = secrets.token_hex(24)
            nonce = secrets.token_hex(24)
            self._sessions[sid] = (nonce, now + self._ttl_s)
            return sid, self._derive_csrf(sid, nonce), True

    def verify_csrf(self, incoming_sid: Optional[str], presented_token: Optional[str]) -> bool:
        if not incoming_sid or not presented_token:
            return False
        if not SAFE_ID_RE.fullmatch(incoming_sid) or len(presented_token) != 64:
            return False
        now = time.monotonic()
        with self._lock:
            self._prune_unlocked(now)
            rec = self._sessions.get(incoming_sid)
            if rec is None:
                return False
            nonce, exp = rec
            if exp <= now:
                self._sessions.pop(incoming_sid, None)
                return False
            expected = self._derive_csrf(incoming_sid, nonce)
            if not hmac.compare_digest(expected, presented_token):
                return False
            self._sessions[incoming_sid] = (nonce, now + self._ttl_s)
            return True


class SimulatorHTTPServer(ThreadingHTTPServer):
    """Loopback HTTP server holding immutable root paths, session store, and rate limiters."""

    def __init__(
        self,
        server_address: Tuple[str, int],
        viewer_root: Path,
        run_dir: Path,
        rate_limiter: Optional[SlidingWindowRateLimiter] = None,
        compute_rate_limiter: Optional[SlidingWindowRateLimiter] = None,
        example_parts_dir: Optional[Path] = None,
    ) -> None:
        host, port = server_address
        validated_host = validate_loopback_host(host)
        if validated_host == "::1":
            self.address_family = socket.AF_INET6
        self.viewer_root = Path(viewer_root).resolve()
        self.run_dir = Path(run_dir).resolve()
        self.sim_data_root = safe_resolve_under(self.run_dir, "simulator_viewer")
        self.rustcnc_root = safe_resolve_under(self.run_dir, "rustcnc_projects")
        self.sc_root = safe_resolve_under(self.run_dir, "sc_projects")
        self.sc_root.mkdir(parents=True, exist_ok=True)
        self.camotics_root = safe_resolve_under(self.run_dir, "camotics_projects")
        self.haas_root = safe_resolve_under(self.run_dir, "haas_ngc_packets")
        self.tamp_packets_root = safe_resolve_under(self.run_dir, "tamp_shop_packets")

        # Isolated non-executable quarantine directory OUTSIDE viewer_root and sim_data_root
        self.quarantine_root = safe_resolve_under(self.run_dir, "uploads_quarantine")
        self.quarantine_root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.quarantine_root, 0o700)
        except OSError:
            pass

        self.example_parts_root = (
            Path(example_parts_dir).resolve()
            if example_parts_dir is not None
            else (WORKSPACE_ROOT / "example_parts").resolve()
        )
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter()
        self.compute_rate_limiter = compute_rate_limiter or SlidingWindowRateLimiter(
            max_requests=COMPUTE_RATE_LIMIT_MAX, window_s=COMPUTE_RATE_LIMIT_WINDOW_S
        )
        self.sessions = SessionStore(_resolve_session_secret(), ttl_s=SESSION_TTL_S)
        self.tool_catalog_cache: Dict[str, Any] = DEFAULT_TOOL_LIBRARY.export_viewer_catalog()
        self.valid_tool_ids = frozenset(t.tool_id for t in DEFAULT_TOOL_LIBRARY.tools)

        self.state_lock = threading.Lock()
        self.quarantine_index_path = safe_resolve_under(self.run_dir, ".quarantine_index.json")
        self.cad_registry: Dict[str, Tuple[Path, str]] = {}
        self.dynamic_cases: Dict[str, Dict[str, Any]] = {}
        self.next_program_number: int = 2401
        self._load_persisted_custom_state()
        super().__init__((validated_host, int(port)), SimulatorRequestHandler)

    def _is_quarantined_file(self, candidate: Path) -> bool:
        try:
            if candidate.is_symlink():
                return False
            expected = safe_resolve_under(self.quarantine_root, candidate.name)
            return expected == candidate.resolve()
        except (OSError, ValueError):
            return False

    @staticmethod
    def _manifest_entry_from_case_doc(cid: str, doc: Dict[str, Any]) -> Dict[str, Any]:
        """Reconstruct a viewer manifest case entry from a saved ``cases/<cid>.json`` document."""
        nom_s = same_s = same_gain = opt_s = opt_gain = 0.0
        bench = doc.get("benchmark_table")
        if isinstance(bench, list):
            for row in bench:
                if not isinstance(row, dict):
                    continue
                method = str(row.get("method") or "").lower()
                if "naive" in method:
                    nom_s = float(row.get("cycle_time_mean_s") or 0.0)
                elif "same speed" in method:
                    same_s = float(row.get("cycle_time_mean_s") or 0.0)
                    same_gain = float(row.get("gain_mean_pct") or 0.0)
                elif "optimal chipload" in method:
                    opt_s = float(row.get("cycle_time_mean_s") or 0.0)
                    opt_gain = float(row.get("gain_mean_pct") or 0.0)
        if nom_s == 0.0 and opt_s == 0.0 and isinstance(doc.get("variants"), list):
            for var in doc["variants"]:
                if not isinstance(var, dict):
                    continue
                vid = str(var.get("id") or "")
                metrics = var.get("metrics") or {}
                if not isinstance(metrics, dict):
                    continue
                if vid == "nominal_cam":
                    nom_s = float(metrics.get("cycle_time_s") or 0.0)
                elif vid == "shac_chipload":
                    same_s = float(metrics.get("cycle_time_s") or 0.0)
                    same_gain = float(metrics.get("cycle_time_reduction_pct") or 0.0)
                elif vid == "chipload_ste":
                    opt_s = float(metrics.get("cycle_time_s") or 0.0)
                    opt_gain = float(metrics.get("cycle_time_reduction_pct") or 0.0)

        entry: Dict[str, Any] = {
            "case_id": cid,
            "part_title": str(doc.get("part_title") or cid),
            "family": str(doc.get("family") or "Custom CAD"),
            "split": str(doc.get("split") or "custom_cad"),
            "source_cad_id": str(doc.get("source_cad_id") or cid),
            "can_replan": bool(doc.get("can_replan", True)),
            "deletable": bool(doc.get("deletable", True)),
            "nominal_cycle_time_s": nom_s,
            "ste_cycle_time_s": same_s,
            "ste_gain_pct": same_gain,
            "chipload_cycle_time_s": opt_s,
            "chipload_gain_pct": opt_gain,
            "shac_cycle_time_s": same_s,
            "shac_gain_pct": same_gain,
            "sc_download_url": str(doc.get("sc_download_url") or f"/downloads/sc/{cid}.sc"),
            "rustcnc_download_url": str(doc.get("rustcnc_download_url") or doc.get("sc_download_url") or f"/downloads/sc/{cid}.sc"),
            "haas_nc_url": str(doc.get("haas_nc_url") or ""),
            "case_json_url": f"/data/cases/{cid}.json",
        }
        if doc.get("has_soft_jaw_fixture"):
            entry["has_soft_jaw_fixture"] = True
            for sj_key in (
                "soft_jaw_case_id",
                "soft_jaw_case_json_url",
                "soft_jaw_sc_download_url",
                "soft_jaw_haas_nc_url",
                "soft_jaw_haas_nc_mm_url",
                "soft_jaw_haas_nc_inch_url",
                "soft_jaw_summary",
            ):
                if doc.get(sj_key) is not None:
                    entry[sj_key] = doc[sj_key]
        return entry

    def _save_quarantine_index_unlocked(self) -> None:
        """Persist quarantined CAD mappings to a private 0o600 index outside quarantine_root."""
        entries: Dict[str, Dict[str, str]] = {}
        for key, (cad_path, fname_hint) in self.cad_registry.items():
            if not SAFE_ID_RE.fullmatch(key):
                continue
            if not self._is_quarantined_file(cad_path) or not cad_path.is_file():
                continue
            entries[key] = {
                "q_name": cad_path.name,
                "filename": PurePath(str(fname_hint or cad_path.name)).name,
            }
        _atomic_write_json(self.quarantine_index_path, {"entries": entries}, mode=0o600)

    def _load_persisted_custom_state(self) -> None:
        """Restore persisted quarantine CAD mappings and previously uploaded ``custom-*`` cases."""
        if self.quarantine_index_path.is_file() and not self.quarantine_index_path.is_symlink():
            try:
                raw_idx = json.loads(self.quarantine_index_path.read_text(encoding="utf-8"))
                entries = raw_idx.get("entries") if isinstance(raw_idx, dict) else None
                if isinstance(entries, dict):
                    for key, rec in entries.items():
                        if not isinstance(key, str) or not SAFE_ID_RE.fullmatch(key) or not isinstance(rec, dict):
                            continue
                        q_name = str(rec.get("q_name") or "").strip()
                        if not SAFE_FILENAME_RE.fullmatch(q_name):
                            continue
                        try:
                            q_path = safe_resolve_under(self.quarantine_root, q_name)
                        except ValueError:
                            continue
                        if q_path.is_file() and not q_path.is_symlink():
                            clean_fname = PurePath(str(rec.get("filename") or q_name)).name or q_name
                            self.cad_registry[key] = (q_path, clean_fname)
            except Exception as exc:
                LOGGER.warning("Ignoring unreadable quarantine index %s: %s", self.quarantine_index_path, type(exc).__name__)

        try:
            cases_dir = safe_resolve_under(self.sim_data_root, "cases")
        except ValueError:
            return
        if not cases_dir.is_dir() or cases_dir.is_symlink():
            return

        cand_files: List[Tuple[float, str, Path]] = []
        for p in cases_dir.glob("custom-*.json"):
            try:
                if not p.is_file() or p.is_symlink():
                    continue
                if safe_resolve_under(cases_dir, p.name) != p.resolve():
                    continue
                if not CUSTOM_CASE_ID_RE.fullmatch(p.stem):
                    continue
                cand_files.append((p.stat().st_mtime, p.name, p))
            except (OSError, ValueError):
                continue

        cand_files.sort(key=lambda item: (item[0], item[1]))
        for mtime, _, p in cand_files:
            cid = p.stem
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict) or doc.get("case_id") != cid or doc.get("deletable", True) is False:
                continue
            entry = self._manifest_entry_from_case_doc(cid, doc)
            entry["updated_at"] = round(float(mtime), 3)
            self.dynamic_cases[cid] = entry
            src_cad_id = entry["source_cad_id"]
            if src_cad_id in self.cad_registry and cid not in self.cad_registry:
                self.cad_registry[cid] = self.cad_registry[src_cad_id]
            nc_hint = str(
                entry.get("haas_nc_url")
                or doc.get("haas_nc_url")
                or doc.get("haas_nc_mm_url")
                or entry.get("rustcnc_download_url")
                or ""
            )
            m_prog = re.search(r"/O(\d{5})_", nc_hint)
            if m_prog:
                self.next_program_number = max(self.next_program_number, int(m_prog.group(1)) + 1)

    def _manifest_contains_case_unlocked(self, case_id: str) -> bool:
        try:
            manifest_path = safe_resolve_under(self.sim_data_root, "manifest.json")
        except ValueError:
            return False
        if not manifest_path.is_file() or manifest_path.is_symlink():
            return False
        try:
            doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        cases = doc.get("cases") if isinstance(doc, dict) else None
        return isinstance(cases, list) and any(isinstance(c, dict) and c.get("case_id") == case_id for c in cases)

    def _sync_manifest_custom_case_unlocked(self, case_id: str, entry: Optional[Dict[str, Any]]) -> None:
        """Upsert or remove ``case_id`` in ``simulator_viewer/manifest.json`` atomically."""
        manifest_path = safe_resolve_under(self.sim_data_root, "manifest.json")
        if not manifest_path.is_file() or manifest_path.is_symlink():
            return
        try:
            doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(doc, dict) or not isinstance(doc.get("cases"), list):
            return

        cases_list = [c for c in doc["cases"] if isinstance(c, dict)]
        if entry is None:
            filtered = [c for c in cases_list if c.get("case_id") != case_id]
            if len(filtered) == len(cases_list):
                return
            doc["cases"] = filtered
        else:
            updated = False
            for idx, existing in enumerate(cases_list):
                if existing.get("case_id") == case_id:
                    cases_list[idx] = dict(entry)
                    updated = True
                    break
            if not updated:
                cases_list.insert(0, dict(entry))
            doc["cases"] = cases_list
        _atomic_write_json(manifest_path, doc, mode=0o644)

    def allowed_origins(self) -> Tuple[str, ...]:
        port = int(self.server_address[1])
        return (
            f"http://127.0.0.1:{port}",
            f"http://localhost:{port}",
            f"http://[::1]:{port}",
            f"https://127.0.0.1:{port}",
            f"https://localhost:{port}",
            f"https://[::1]:{port}",
        )


class SimulatorRequestHandler(BaseHTTPRequestHandler):
    """Hardened HTTP handler enforcing CSP, CSRF, Origin checks, upload quarantine, and path containment."""

    server_version = "DiffCAMSimulator/2.0"
    sys_version = ""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        sys.stderr.write(f"[SimulatorHTTP] {self.address_string()} - {format % args}\n")

    def _send_security_headers(self) -> None:
        for k, v in SECURITY_HEADERS:
            self.send_header(k, v)

    def _is_tls_request(self) -> bool:
        proto = (self.headers.get("X-Forwarded-Proto") or "").strip().lower()
        return proto == "https"

    def _extract_session_id(self) -> Optional[str]:
        raw_cookie = self.headers.get("Cookie")
        if not raw_cookie or len(raw_cookie) > 4096:
            return None
        jar = http.cookies.SimpleCookie()
        try:
            jar.load(raw_cookie)
        except http.cookies.CookieError:
            return None
        for cname in ("__Host-diffcam_sid", "diffcam_sid"):
            morsel = jar.get(cname)
            if morsel is not None and SAFE_ID_RE.fullmatch(morsel.value):
                return morsel.value
        return None

    def _send_session_cookie(self, sid: str) -> None:
        # Upgrade cookie to __Host- + Secure automatically over HTTPS; use HttpOnly + SameSite=Strict on HTTP loopback
        if self._is_tls_request():
            cookie_val = (
                f"__Host-diffcam_sid={sid}; Path=/; Max-Age={SESSION_TTL_S}; HttpOnly; Secure; SameSite=Strict"
            )
        else:
            cookie_val = f"diffcam_sid={sid}; Path=/; Max-Age={SESSION_TTL_S}; HttpOnly; SameSite=Strict"
        self.send_header("Set-Cookie", cookie_val)

    def _send_plain_error(
        self, status: HTTPStatus, message: str, *, allow_methods: Optional[str] = None
    ) -> None:
        body = (message + "\n").encode("utf-8")
        self.send_response(int(status))
        self._send_security_headers()
        if allow_methods:
            self.send_header("Allow", allow_methods)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(
        self, status: HTTPStatus, payload: Dict[str, Any], *, set_sid: Optional[str] = None
    ) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(int(status))
        self._send_security_headers()
        if set_sid is not None:
            self._send_session_cookie(set_sid)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _clean_path_segments(self, raw_target: str) -> Tuple[Optional[List[str]], Optional[HTTPStatus]]:
        if not raw_target or len(raw_target) > 512:
            return None, HTTPStatus.BAD_REQUEST
        parsed = urllib.parse.urlsplit(raw_target)
        unquoted = urllib.parse.unquote(parsed.path)
        if not unquoted.startswith("/") or "\x00" in unquoted or "\\" in unquoted:
            return None, HTTPStatus.BAD_REQUEST
        segments = [seg for seg in unquoted.split("/") if seg != ""]
        if any(seg in (".", "..") for seg in segments):
            return None, HTTPStatus.FORBIDDEN
        return segments, None

    def _resolve_route(self, raw_target: str) -> Tuple[Optional[Path], bool, Optional[HTTPStatus]]:
        """Map an untrusted static URI to ``(resolved_path, force_attachment, error_status)``."""
        segments, path_err = self._clean_path_segments(raw_target)
        if path_err is not None or segments is None:
            return None, False, path_err

        srv: SimulatorHTTPServer = self.server  # type: ignore[assignment]
        try:
            if len(segments) == 0 or segments == ["index.html"] or segments == ["compare"]:
                return safe_resolve_under(srv.viewer_root, "index.html"), False, None
            if segments == ["styles.css"]:
                return safe_resolve_under(srv.viewer_root, "styles.css"), False, None
            if segments == ["app.js"]:
                return safe_resolve_under(srv.viewer_root, "app.js"), False, None

            if segments == ["data", "manifest.json"]:
                return safe_resolve_under(srv.sim_data_root, "manifest.json"), False, None
            if len(segments) == 3 and segments[0] == "data" and segments[1] == "cases":
                fname = segments[2]
                if not SAFE_FILENAME_RE.fullmatch(fname) or not fname.endswith(".json"):
                    return None, False, HTTPStatus.NOT_FOUND
                return safe_resolve_under(srv.sim_data_root, f"cases/{fname}"), False, None
            if len(segments) == 3 and segments[0] == "data" and segments[1] == "meshes":
                fname = segments[2]
                if not SAFE_FILENAME_RE.fullmatch(fname) or not fname.endswith(".stl"):
                    return None, False, HTTPStatus.NOT_FOUND
                return safe_resolve_under(srv.sim_data_root, f"meshes/{fname}"), False, None

            if len(segments) == 3 and segments[0] == "downloads":
                bucket, fname = segments[1], segments[2]
                if not SAFE_FILENAME_RE.fullmatch(fname):
                    return None, False, HTTPStatus.NOT_FOUND
                if bucket == "sc" and fname.endswith(".sc"):
                    return self._resolve_sc_download(raw_target, fname)
                if bucket == "rustcnc" and fname.endswith(".rustcnc"):
                    return safe_resolve_under(srv.rustcnc_root, fname), True, None
                if bucket == "camotics" and fname.endswith((".camotics", ".nc")):
                    return safe_resolve_under(srv.camotics_root, fname), True, None
                if bucket == "haas" and fname.endswith((".nc", ".ngc", ".eia")):
                    return safe_resolve_under(srv.haas_root, fname), True, None
                return None, False, HTTPStatus.NOT_FOUND
        except ValueError:
            return None, False, HTTPStatus.FORBIDDEN

        return None, False, HTTPStatus.NOT_FOUND

    def _resolve_sc_download(self, raw_target: str, fname: str) -> Tuple[Optional[Path], bool, Optional[HTTPStatus]]:
        """Validate ``/downloads/sc/<case_id>.sc`` query options and pack/cache an editable ``.sc`` archive."""
        srv: SimulatorHTTPServer = self.server  # type: ignore[assignment]
        case_id = fname[:-3]
        if not SAFE_ID_RE.fullmatch(case_id):
            return None, False, HTTPStatus.NOT_FOUND

        parsed = urllib.parse.urlsplit(raw_target)
        qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
        raw_variant = str((qs.get("variant") or [""])[0] or "").strip()
        if raw_variant and not SAFE_ID_RE.fullmatch(raw_variant):
            return None, False, HTTPStatus.BAD_REQUEST
        raw_sj = str((qs.get("include_soft_jaws") or ["0"])[0] or "0").strip().lower()
        include_sj = raw_sj in ("1", "true", "yes", "on")

        try:
            case_json_path = safe_resolve_under(srv.sim_data_root, f"cases/{case_id}.json")
        except ValueError:
            return None, False, HTTPStatus.FORBIDDEN
        if not case_json_path.is_file() or case_json_path.is_symlink():
            return None, False, HTTPStatus.NOT_FOUND

        try:
            case_doc = json.loads(case_json_path.read_text(encoding="utf-8"))
        except Exception:
            return None, False, HTTPStatus.INTERNAL_SERVER_ERROR
        if not isinstance(case_doc, dict):
            return None, False, HTTPStatus.INTERNAL_SERVER_ERROR

        cache_tag = raw_variant or "default"
        cache_name = f"{case_id}__{cache_tag}__{'sj1' if include_sj else 'sj0'}.sc"
        try:
            cache_path = safe_resolve_under(srv.sc_root, cache_name)
        except ValueError:
            return None, False, HTTPStatus.FORBIDDEN

        need_build = not cache_path.is_file() or cache_path.is_symlink()
        if not need_build:
            try:
                need_build = cache_path.stat().st_mtime < case_json_path.stat().st_mtime
            except OSError:
                need_build = True

        if need_build:
            cad_path: Optional[Path] = None
            target_stl_path: Optional[Path] = None
            soft_jaw_doc: Optional[Dict[str, Any]] = None
            soft_jaw_stl_path: Optional[Path] = None
            with srv.state_lock:
                src_cad_id = str(case_doc.get("source_cad_id") or "").strip()
                reg = srv.cad_registry.get(case_id) or (srv.cad_registry.get(src_cad_id) if src_cad_id else None)
                if reg and reg[0].is_file() and not reg[0].is_symlink():
                    cad_path = reg[0]
            try:
                cand_stl = safe_resolve_under(srv.sim_data_root, f"meshes/{case_id}_target.stl")
                if cand_stl.is_file() and not cand_stl.is_symlink():
                    target_stl_path = cand_stl
            except ValueError:
                pass

            if include_sj and case_doc.get("soft_jaw_case_id"):
                sj_id = str(case_doc.get("soft_jaw_case_id") or "").strip()
                if SAFE_ID_RE.fullmatch(sj_id):
                    try:
                        sj_json_p = safe_resolve_under(srv.sim_data_root, f"cases/{sj_id}.json")
                        if sj_json_p.is_file() and not sj_json_p.is_symlink():
                            loaded_sj = json.loads(sj_json_p.read_text(encoding="utf-8"))
                            if isinstance(loaded_sj, dict):
                                soft_jaw_doc = loaded_sj
                        sj_stl_p = safe_resolve_under(srv.sim_data_root, f"meshes/{sj_id}_target.stl")
                        if sj_stl_p.is_file() and not sj_stl_p.is_symlink():
                            soft_jaw_stl_path = sj_stl_p
                    except Exception:
                        pass

            srv.sc_root.mkdir(parents=True, exist_ok=True)
            tmp_path = srv.sc_root / f".{cache_name}.{secrets.token_hex(6)}.tmp"
            try:
                export_sc_project(
                    case_doc,
                    tmp_path,
                    variant_id=raw_variant or None,
                    include_soft_jaws=include_sj,
                    cad_path=cad_path,
                    target_stl_path=target_stl_path,
                    soft_jaw_doc=soft_jaw_doc,
                    soft_jaw_stl_path=soft_jaw_stl_path,
                )
                os.replace(tmp_path, cache_path)
            except Exception as exc:
                LOGGER.warning("Failed packing .sc archive for %s: %s", case_id, exc)
                tmp_path.unlink(missing_ok=True)
                return None, False, HTTPStatus.INTERNAL_SERVER_ERROR

        return cache_path, True, None

    def _handle_api_session(self) -> None:
        srv: SimulatorHTTPServer = self.server  # type: ignore[assignment]
        incoming_sid = self._extract_session_id()
        sid, csrf_tok, _ = srv.sessions.get_or_create(incoming_sid)

        ex_list: List[Dict[str, str]] = []
        if srv.example_parts_root.is_dir():
            for ex_id, (fname, lbl) in EXAMPLE_PARTS_ALLOWLIST.items():
                try:
                    p = safe_resolve_under(srv.example_parts_root, fname)
                    if p.is_file() and not p.is_symlink():
                        ex_list.append({"id": ex_id, "filename": fname, "label": f"{lbl} ({fname})"})
                except ValueError:
                    continue

        with srv.state_lock:
            dyn_cases = list(srv.dynamic_cases.values())

        self._send_json(
            HTTPStatus.OK,
            {
                "csrf_token": csrf_tok,
                "tool_catalog": srv.tool_catalog_cache,
                "example_parts": ex_list,
                "dynamic_cases": dyn_cases,
                "default_machine_profile_id": DEFAULT_MACHINE_PROFILE_ID,
                "machine_presets": [p.to_dict() for p in MACHINE_PRESETS.values()],
            },
            set_sid=sid,
        )

    def _verify_same_origin_post(self, srv: SimulatorHTTPServer) -> bool:
        sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch and sec_fetch not in ("same-origin", "none"):
            return False
        origin = (self.headers.get("Origin") or "").strip().rstrip("/")
        if origin:
            return origin in srv.allowed_origins()
        referer = (self.headers.get("Referer") or "").strip()
        if referer:
            return any(referer.startswith(ao + "/") or referer == ao for ao in srv.allowed_origins())
        return True

    def _quarantine_uploaded_cad(
        self, srv: SimulatorHTTPServer, raw_filename: str, cad_b64: str
    ) -> Tuple[Optional[Path], Optional[str], Optional[str], Optional[HTTPStatus], str]:
        """Validate extension, size, and magic bytes; write to 0o600 UUID file outside web roots."""
        base_name = PurePath(str(raw_filename or "").replace("\\", "/")).name
        ext = Path(base_name).suffix.lower()
        if not base_name or ext not in ALLOWED_CAD_EXTENSIONS:
            return None, None, None, HTTPStatus.BAD_REQUEST, "Only .step, .stp, and .stl CAD files are permitted."

        if not isinstance(cad_b64, str) or len(cad_b64) == 0:
            return None, None, None, HTTPStatus.BAD_REQUEST, "Missing CAD file payload."
        if len(cad_b64) > (MAX_UPLOAD_CAD_BYTES * 4 // 3) + 4096:
            return None, None, None, HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "CAD upload exceeds 10 MiB limit."

        try:
            raw_bytes = base64.b64decode(cad_b64, validate=True)
        except (binascii.Error, ValueError):
            return None, None, None, HTTPStatus.BAD_REQUEST, "Malformed base64 CAD encoding."

        if len(raw_bytes) == 0 or len(raw_bytes) > MAX_UPLOAD_CAD_BYTES:
            return None, None, None, HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "CAD upload must be between 1 B and 10 MiB."

        # Strict content inspection (magic header + full structural parse check)
        try:
            if ext in (".step", ".stp"):
                if not is_step_payload(raw_bytes):
                    return None, None, None, HTTPStatus.BAD_REQUEST, "File content is not a valid ISO-10303-21 STEP solid."
            else:
                mesh = load_stl_mesh(raw_bytes)
                if mesh.triangle_count < 4:
                    return None, None, None, HTTPStatus.BAD_REQUEST, "STL mesh contains fewer than 4 facets."
        except Exception:
            return None, None, None, HTTPStatus.BAD_REQUEST, "CAD payload failed structural geometry validation."

        cad_id = f"cad-{uuid.uuid4().hex[:12]}"
        q_name = f"{uuid.uuid4().hex}{ext}"
        q_path = safe_resolve_under(srv.quarantine_root, q_name)
        fd = os.open(str(q_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, raw_bytes)
        finally:
            os.close(fd)
        return q_path, base_name, cad_id, None, ""

    def _resolve_replan_or_example_cad(
        self, srv: SimulatorHTTPServer, source_mode: str, req_data: Dict[str, Any]
    ) -> Tuple[Optional[Path], str, str, Optional[HTTPStatus], str]:
        if source_mode == "example":
            ex_id = str(req_data.get("example_id") or "").strip().lower()
            spec = EXAMPLE_PARTS_ALLOWLIST.get(ex_id)
            if spec is None:
                return None, "", "", HTTPStatus.BAD_REQUEST, "Unknown example part identifier."
            fname, _ = spec
            try:
                ex_path = safe_resolve_under(srv.example_parts_root, fname)
            except ValueError:
                return None, "", "", HTTPStatus.FORBIDDEN, "Invalid example path."
            if not ex_path.is_file() or ex_path.is_symlink():
                return None, "", "", HTTPStatus.NOT_FOUND, "Requested example STEP file is unavailable."
            return ex_path, fname, ex_id, None, ""

        # source_mode == "replan_case"
        src_id = str(req_data.get("source_cad_id") or req_data.get("case_id") or "").strip()
        if not SAFE_ID_RE.fullmatch(src_id):
            return None, "", "", HTTPStatus.BAD_REQUEST, "Invalid source_cad_id for re-planning."

        with srv.state_lock:
            reg = srv.cad_registry.get(src_id)
        if reg is not None and reg[0].is_file() and not reg[0].is_symlink():
            return reg[0], reg[1], src_id, None, ""

        src_id_lower = src_id.lower()
        if src_id_lower in EXAMPLE_PARTS_ALLOWLIST:
            fname, _ = EXAMPLE_PARTS_ALLOWLIST[src_id_lower]
            ex_path = safe_resolve_under(srv.example_parts_root, fname)
            if ex_path.is_file() and not ex_path.is_symlink():
                return ex_path, fname, src_id_lower, None, ""

        # Check TAMP STL input packet fallback (e.g. tamp-flanged-bracket)
        try:
            tamp_stl = safe_resolve_under(srv.tamp_packets_root, f"{src_id}_input.stl")
            if tamp_stl.is_file() and not tamp_stl.is_symlink():
                return tamp_stl, tamp_stl.name, src_id, None, ""
        except ValueError:
            pass

        # Fallback to bundled simulator target STL mesh (matches build_example_cases)
        try:
            sim_stl = safe_resolve_under(srv.sim_data_root, f"meshes/{src_id}_target.stl")
            if sim_stl.is_file() and not sim_stl.is_symlink():
                return sim_stl, sim_stl.name, src_id, None, ""
        except ValueError:
            pass

        return None, "", "", HTTPStatus.NOT_FOUND, "Original CAD source not found for re-planning; please upload the CAD file."

    def _read_authenticated_json_post(
        self,
        srv: SimulatorHTTPServer,
        *,
        max_body_bytes: int,
        rate_limiter: SlidingWindowRateLimiter,
        rate_limit_msg: str,
        too_large_msg: str,
    ) -> Optional[Dict[str, Any]]:
        """Enforce Origin, CSRF, rate limit, JSON Content-Type, bounded length, and dict JSON body."""
        client_ip = str(self.client_address[0]) if self.client_address else "local"

        if not self._verify_same_origin_post(srv):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin POST forbidden."})
            return None

        sid = self._extract_session_id()
        csrf_hdr = (self.headers.get("X-CSRF-Token") or "").strip()
        if not srv.sessions.verify_csrf(sid, csrf_hdr):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid or expired session CSRF token."})
            return None

        if not rate_limiter.allow(client_ip):
            self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": rate_limit_msg})
            return None

        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Expected Content-Type: application/json."})
            return None

        try:
            content_len = int(self.headers.get("Content-Length") or "-1")
        except ValueError:
            content_len = -1
        if content_len <= 0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty request body."})
            return None
        if content_len > max_body_bytes:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": too_large_msg})
            return None

        try:
            raw_body = self.rfile.read(content_len)
            req_data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Malformed JSON request payload."})
            return None

        if not isinstance(req_data, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected JSON object body."})
            return None
        return req_data

    def _parse_flute_config(
        self, srv: SimulatorHTTPServer, req_data: Dict[str, Any]
    ) -> Optional[Tuple[Optional[int], Dict[str, int], Dict[str, Dict[str, float]]]]:
        """Parse and validate optional ``default_flutes``, ``tool_flute_overrides``, and ``tool_geometry_overrides`` fields."""
        try:
            norm_default, norm_overrides = normalize_tool_flute_overrides(
                req_data.get("tool_flute_overrides"),
                default_flutes=req_data.get("default_flutes"),
                valid_tool_ids=srv.valid_tool_ids,
            )
            norm_geom = normalize_tool_geometry_overrides(
                req_data.get("tool_geometry_overrides"),
                valid_tool_ids=srv.valid_tool_ids,
            )
            return norm_default, norm_overrides, norm_geom
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return None

    def _handle_machine_part_post(self) -> None:
        srv: SimulatorHTTPServer = self.server  # type: ignore[assignment]
        req_data = self._read_authenticated_json_post(
            srv,
            max_body_bytes=MAX_JSON_BODY_BYTES,
            rate_limiter=srv.compute_rate_limiter,
            rate_limit_msg="Machining rate limit exceeded; please wait a moment.",
            too_large_msg="Request payload exceeds 15 MiB limit.",
        )
        if req_data is None:
            return

        # Strict allow-list validation of all machining options
        source_mode = str(req_data.get("source_mode") or "upload").strip().lower()
        if source_mode not in ("upload", "example", "replan_case"):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid source_mode."})
            return

        unit_sys = str(req_data.get("unit_system") or "inches").strip().lower()
        if unit_sys not in ALLOWED_UNIT_SYSTEMS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid unit_system."})
            return

        raw_out_units = req_data.get("output_units")
        if raw_out_units is not None and str(raw_out_units).strip() != "":
            out_units = str(raw_out_units).strip().lower()
            if out_units not in ALLOWED_OUTPUT_UNITS:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid output_units."})
                return
        else:
            out_units = "inch" if unit_sys == "inches" else "mm"

        crib_mode = str(req_data.get("crib_mode") or "all_unit").strip().lower()
        if crib_mode not in ALLOWED_CRIB_MODES:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid crib_mode."})
            return

        allowed_tool_ids: Optional[List[str]] = None
        if crib_mode == "selected_crib":
            raw_ids = req_data.get("allowed_tool_ids")
            if not isinstance(raw_ids, list) or len(raw_ids) == 0 or len(raw_ids) > 2000:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Select at least one valid tool in the Tool Crib."})
                return
            validated_ids = [str(tid) for tid in raw_ids if isinstance(tid, str) and tid in srv.valid_tool_ids]
            if not validated_ids:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "None of the selected tool IDs belong to the catalog."})
                return
            allowed_tool_ids = validated_ids

        flute_cfg = self._parse_flute_config(srv, req_data)
        if flute_cfg is None:
            return
        req_default_flutes, req_flute_overrides, req_geom_overrides = flute_cfg

        setup_mode = str(req_data.get("setup_mode") or "auto").strip().lower()
        if setup_mode not in ALLOWED_SETUP_MODES:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid setup_mode."})
            return

        stock_mat = str(req_data.get("stock_material_id") or "al_6061_t6").strip()
        if stock_mat not in STOCK_MATERIALS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported stock_material_id."})
            return

        tool_mat = str(req_data.get("tool_material_id") or "carbide_coated").strip()
        if tool_mat not in TOOL_MATERIALS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported tool_material_id."})
            return

        dialect = str(req_data.get("controller_dialect") or "haas_ngc").strip().lower()
        if dialect not in SUPPORTED_MULTI_DIALECTS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported controller_dialect."})
            return

        raw_machine_profile_id = req_data.get("machine_profile_id")
        if raw_machine_profile_id is not None and raw_machine_profile_id != "":
            if not isinstance(raw_machine_profile_id, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported machine_profile_id."})
                return
            machine_profile_id_clean = raw_machine_profile_id.strip().lower()
            if machine_profile_id_clean not in MACHINE_PRESETS and machine_profile_id_clean != "custom":
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported machine_profile_id."})
                return
        else:
            machine_profile_id_clean = DEFAULT_MACHINE_PROFILE_ID

        raw_machine_config = req_data.get("machine_config")
        if raw_machine_config is not None and not isinstance(raw_machine_config, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "machine_config must be a JSON object."})
            return
        try:
            resolved_machine = resolve_machine_profile(machine_profile_id_clean, raw_machine_config)
        except ValueError as mach_err:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(mach_err)})
            return

        try:
            opt_iters = max(4, min(80, int(req_data.get("opt_iters", 28))))
        except (TypeError, ValueError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "opt_iters must be an integer."})
            return

        enable_probing = bool(req_data.get("enable_probing", True))
        enable_ots = bool(req_data.get("enable_ots", True))
        probing_profile = str(req_data.get("probing_profile") or "haas_wips_r").strip().lower()
        if probing_profile not in PROBING_DRIVERS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported probing_profile."})
            return
        enable_chamfer = bool(req_data.get("enable_chamfer", True))
        enable_threading = bool(req_data.get("enable_threading", True))

        stock_mode = str(req_data.get("stock_mode") or "auto").strip().lower()
        if stock_mode not in ALLOWED_STOCK_MODES:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid stock_mode (must be auto or custom)."})
            return

        raw_top_margin = req_data.get("stock_top_margin_mm", 1.5)
        if raw_top_margin is None:
            stock_top_margin_mm = 1.5
        elif isinstance(raw_top_margin, bool):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "stock_top_margin_mm must be a finite number."})
            return
        else:
            try:
                stock_top_margin_mm = float(raw_top_margin)
            except (TypeError, ValueError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "stock_top_margin_mm must be a finite number."})
                return
            if not math.isfinite(stock_top_margin_mm) or stock_top_margin_mm < 0.0 or stock_top_margin_mm > MAX_STOCK_TOP_MARGIN_MM:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"stock_top_margin_mm must be between 0.0 and {MAX_STOCK_TOP_MARGIN_MM:g} mm."},
                )
                return

        custom_stock_dims_mm: Optional[Tuple[float, float, float]] = None
        if stock_mode == "custom":
            raw_dims = req_data.get("stock_dims_mm")
            if not isinstance(raw_dims, (list, tuple)) or len(raw_dims) != 3:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "stock_dims_mm must be a [X, Y, Z] array of 3 dimensions in mm when stock_mode is custom."},
                )
                return
            parsed_dims: List[float] = []
            for item in raw_dims:
                if isinstance(item, bool):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "stock_dims_mm values must be finite numbers."})
                    return
                try:
                    val = float(item)
                except (TypeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "stock_dims_mm values must be finite numbers."})
                    return
                if not math.isfinite(val):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "stock_dims_mm values must be finite numbers."})
                    return
                parsed_dims.append(val)
            sx, sy, sz = parsed_dims[0], parsed_dims[1], parsed_dims[2]
            if (
                sx < MIN_CUSTOM_STOCK_XY_MM
                or sx > MAX_CUSTOM_STOCK_XY_MM
                or sy < MIN_CUSTOM_STOCK_XY_MM
                or sy > MAX_CUSTOM_STOCK_XY_MM
                or sz < MIN_CUSTOM_STOCK_Z_MM
                or sz > MAX_CUSTOM_STOCK_Z_MM
            ):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": (
                            f"stock_dims_mm out of range: XY must be {MIN_CUSTOM_STOCK_XY_MM:g}-{MAX_CUSTOM_STOCK_XY_MM:g} mm, "
                            f"Z must be {MIN_CUSTOM_STOCK_Z_MM:g}-{MAX_CUSTOM_STOCK_Z_MM:g} mm."
                        )
                    },
                )
                return
            custom_stock_dims_mm = (sx, sy, sz)

        raw_prompt_dt = req_data.get("prompt_drill_tolerance", False)
        if not isinstance(raw_prompt_dt, bool):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "prompt_drill_tolerance must be a boolean."})
            return
        prompt_drill_tolerance = raw_prompt_dt

        raw_drill_tol = req_data.get("drill_tolerance_mm", None)
        drill_tolerance_mm: Optional[float] = None
        if raw_drill_tol is not None:
            if isinstance(raw_drill_tol, bool):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "drill_tolerance_mm must be a finite number."})
                return
            try:
                dt_val = float(raw_drill_tol)
            except (TypeError, ValueError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "drill_tolerance_mm must be a finite number."})
                return
            if not math.isfinite(dt_val) or dt_val < 0.0 or dt_val > 5.0:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "drill_tolerance_mm must be between 0.0 and 5.0 mm."},
                )
                return
            drill_tolerance_mm = dt_val

        if source_mode == "upload":
            cad_path, fname_hint, src_cad_id, err_st, err_msg = self._quarantine_uploaded_cad(
                srv, str(req_data.get("filename") or ""), str(req_data.get("cad_base64") or "")
            )
            if err_st is not None or cad_path is None or fname_hint is None or src_cad_id is None:
                self._send_json(err_st or HTTPStatus.BAD_REQUEST, {"error": err_msg})
                return
            with srv.state_lock:
                srv.cad_registry[src_cad_id] = (cad_path, fname_hint)
                srv._save_quarantine_index_unlocked()
        else:
            cad_path, fname_hint, src_cad_id, err_st, err_msg = self._resolve_replan_or_example_cad(
                srv, source_mode, req_data
            )
            if err_st is not None or cad_path is None:
                self._send_json(err_st or HTTPStatus.BAD_REQUEST, {"error": err_msg})
                return

        raw_title = str(req_data.get("part_title") or "").strip()
        if not raw_title:
            raw_title = Path(fname_hint).stem
        clean_title = SAFE_TITLE_CHARS_RE.sub("", raw_title).strip()[:48] or "Custom CAD Part"

        if prompt_drill_tolerance and drill_tolerance_mm is None:
            try:
                drill_check = inspect_unmatched_cad_drills(
                    cad_path,
                    filename_hint=fname_hint,
                    unit_system=None if unit_sys == "both" else unit_sys,
                    allowed_tool_ids=allowed_tool_ids,
                    setup_mode=setup_mode,
                    custom_stock_dims_mm=custom_stock_dims_mm,
                    stock_top_margin_mm=stock_top_margin_mm,
                )
            except StockSizingError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except Exception as exc:
                LOGGER.error("Drill inspection failed for %s: %s", fname_hint, type(exc).__name__)
                self._send_json(
                    HTTPStatus.UNPROCESSABLE_ENTITY,
                    {"error": "Unable to inspect CAD holes for the supplied geometry."},
                )
                return
            if drill_check.get("has_unmatched"):
                raw_cid = str(req_data.get("case_id") or "")
                safe_cid = raw_cid if SAFE_ID_RE.fullmatch(raw_cid) else ""
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": False,
                        "needs_drill_tolerance": True,
                        "source_cad_id": src_cad_id,
                        "case_id": safe_cid,
                        "part_title": clean_title,
                        "unmatched_holes": drill_check["unmatched_holes"],
                        "max_diff_mm": drill_check["max_diff_mm"],
                        "suggested_tolerance_mm": drill_check["suggested_tolerance_mm"],
                    },
                )
                return

        with srv.state_lock:
            prog_num = srv.next_program_number
            srv.next_program_number += 1

        if source_mode == "replan_case" and SAFE_ID_RE.fullmatch(str(req_data.get("case_id") or "")):
            base_cid = str(req_data.get("case_id"))
            part_id = base_cid if base_cid.startswith("custom-") else f"custom-{base_cid[:24]}-{uuid.uuid4().hex[:4]}"
        else:
            slug = re.sub(r"[^a-z0-9]+", "-", clean_title.lower()).strip("-")[:20] or "part"
            part_id = f"custom-{slug}-{uuid.uuid4().hex[:6]}"

        try:
            res = execute_tamp_pipeline(
                cad_path,
                part_id=part_id,
                title=clean_title,
                program_number=prog_num,
                stock_material_id=stock_mat,
                opt_iters_per_op=opt_iters,
                filename_hint=fname_hint,
                unit_system=None if unit_sys == "both" else unit_sys,
                allowed_tool_ids=allowed_tool_ids,
                default_flutes=req_default_flutes,
                tool_flute_overrides=req_flute_overrides or None,
                tool_geometry_overrides=req_geom_overrides or None,
                tool_material_id=tool_mat,
                setup_mode=setup_mode,
                controller_dialect=dialect,
                enable_probing=enable_probing,
                probing_profile=probing_profile,
                enable_ots_tool_setter=enable_ots,
                enable_chamfer=enable_chamfer,
                enable_threading=enable_threading,
                output_units=out_units,
                custom_stock_dims_mm=custom_stock_dims_mm,
                stock_top_margin_mm=stock_top_margin_mm,
                drill_tolerance_mm=drill_tolerance_mm,
                machine_profile=resolved_machine,
            )
            _, manifest_entry = export_tamp_result_to_viewer_bundle(
                res,
                srv.run_dir,
                program_number=prog_num,
                split_name="custom_cad",
                source_cad_id=src_cad_id,
                can_replan=True,
            )
        except StockSizingError as stock_err:
            LOGGER.warning("Custom stock validation failed for %s: %s", part_id, stock_err)
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(stock_err)})
            return
        except Exception as exc:
            LOGGER.error("Automated CAD planning failed for %s: %s", part_id, type(exc).__name__)
            self._send_json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"error": "Unable to synthesize a collision-free machining plan for the supplied CAD geometry."},
            )
            return

        manifest_entry["deletable"] = True
        manifest_entry["updated_at"] = round(time.time(), 3)
        with srv.state_lock:
            srv.cad_registry[part_id] = (cad_path, fname_hint)
            srv.dynamic_cases.pop(part_id, None)
            srv.dynamic_cases[part_id] = manifest_entry
            if srv.sc_root.is_dir():
                sc_re = re.compile(rf"^{re.escape(part_id)}(?:__[A-Za-z0-9_-]+)*\.sc$")
                self._unlink_matching_files(srv.sc_root, sc_re)
            srv._save_quarantine_index_unlocked()
            srv._sync_manifest_custom_case_unlocked(part_id, manifest_entry)

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "case_entry": manifest_entry,
                "case_json_url": manifest_entry["case_json_url"],
                "warnings": res.warnings,
            },
        )

    def _handle_preview_part_post(self) -> None:
        srv: SimulatorHTTPServer = self.server  # type: ignore[assignment]
        req_data = self._read_authenticated_json_post(
            srv,
            max_body_bytes=MAX_JSON_BODY_BYTES,
            rate_limiter=srv.compute_rate_limiter,
            rate_limit_msg="Preview rate limit exceeded. Please wait briefly before retrying.",
            too_large_msg="Uploaded CAD payload exceeds maximum allowed size (15 MB).",
        )
        if req_data is None:
            return

        source_mode = str(req_data.get("source_mode") or "").strip().lower()
        if source_mode not in ("upload", "example", "replan_case"):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported source_mode."})
            return

        unit_sys = str(req_data.get("unit_system") or "inches").strip().lower()
        if unit_sys not in ("inches", "millimeters", "both"):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported unit_system."})
            return

        setup_mode = str(req_data.get("setup_mode") or "auto").strip().lower()
        if setup_mode not in ("auto", "single_op1", "dual_op1_op2"):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported setup_mode."})
            return

        stock_mat = str(req_data.get("stock_material_id") or "al_6061_t6").strip()
        if stock_mat not in STOCK_MATERIALS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported stock_material_id."})
            return

        tool_mat = str(req_data.get("tool_material_id") or "carbide_coated").strip()
        if tool_mat not in TOOL_MATERIALS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported tool_material_id."})
            return

        probing_profile = str(req_data.get("probing_profile") or "haas_wips_r").strip().lower()
        if probing_profile not in PROBING_DRIVERS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported probing_profile."})
            return

        raw_machine_profile_id = req_data.get("machine_profile_id")
        if raw_machine_profile_id is not None and raw_machine_profile_id != "":
            if not isinstance(raw_machine_profile_id, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported machine_profile_id."})
                return
            machine_profile_id_clean = raw_machine_profile_id.strip().lower()
            if machine_profile_id_clean not in MACHINE_PRESETS and machine_profile_id_clean != "custom":
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported machine_profile_id."})
                return
        else:
            machine_profile_id_clean = DEFAULT_MACHINE_PROFILE_ID

        raw_machine_config = req_data.get("machine_config")
        if raw_machine_config is not None and not isinstance(raw_machine_config, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "machine_config must be a JSON object."})
            return
        try:
            resolved_machine = resolve_machine_profile(machine_profile_id_clean, raw_machine_config)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        raw_top_margin = req_data.get("stock_top_margin_mm")
        stock_top_margin_mm = 1.5
        if raw_top_margin is not None and raw_top_margin != "":
            if isinstance(raw_top_margin, bool):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "stock_top_margin_mm must be a finite number."})
                return
            try:
                stock_top_margin_mm = float(raw_top_margin)
            except (TypeError, ValueError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "stock_top_margin_mm must be a finite number."})
                return
            if not math.isfinite(stock_top_margin_mm) or stock_top_margin_mm < 0.0 or stock_top_margin_mm > MAX_STOCK_TOP_MARGIN_MM:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"stock_top_margin_mm must be between 0 and {MAX_STOCK_TOP_MARGIN_MM:g} mm."})
                return

        if source_mode == "upload":
            cad_path, fname_hint, src_cad_id, err_st, err_msg = self._quarantine_uploaded_cad(
                srv, str(req_data.get("filename") or ""), str(req_data.get("cad_base64") or "")
            )
        else:
            cad_path, fname_hint, src_cad_id, err_st, err_msg = self._resolve_replan_or_example_cad(srv, source_mode, req_data)
        if err_st is not None or cad_path is None or fname_hint is None or src_cad_id is None:
            self._send_json(err_st or HTTPStatus.BAD_REQUEST, {"error": err_msg or "Invalid CAD source."})
            return

        if source_mode == "upload":
            with srv.state_lock:
                srv.cad_registry[src_cad_id] = (cad_path, fname_hint)

        flute_cfg = self._parse_flute_config(srv, req_data)
        if flute_cfg is None:
            return
        req_default_flutes, req_flute_overrides, req_geom_overrides = flute_cfg

        try:
            preview = preview_cad_part_setup(
                cad_path,
                filename_hint=fname_hint,
                unit_system=None if unit_sys == "both" else unit_sys,
                stock_material_id=stock_mat,
                tool_material_id=tool_mat,
                setup_mode=setup_mode,
                stock_top_margin_mm=stock_top_margin_mm,
                enable_probing=bool(req_data.get("enable_probing", True)),
                probing_profile=probing_profile,
                enable_ots_tool_setter=bool(req_data.get("enable_ots", True)),
                enable_chamfer=bool(req_data.get("enable_chamfer", True)),
                enable_threading=bool(req_data.get("enable_threading", True)),
                machine_profile=resolved_machine,
                default_flutes=req_default_flutes,
                tool_flute_overrides=req_flute_overrides or None,
                tool_geometry_overrides=req_geom_overrides or None,
            )
        except Exception as exc:
            LOGGER.error("CAD preview failed for %s: %s", fname_hint, type(exc).__name__)
            self._send_json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"error": "Unable to inspect CAD geometry for auto stock and tool preview."},
            )
            return

        preview["source_cad_id"] = src_cad_id
        preview["filename"] = fname_hint
        self._send_json(HTTPStatus.OK, preview)

    @staticmethod
    def _unlink_matching_files(dir_path: Path, name_re: re.Pattern[str]) -> None:
        if not dir_path.is_dir() or dir_path.is_symlink():
            return
        for cand in list(dir_path.iterdir()):
            if not name_re.fullmatch(cand.name) or cand.is_symlink() or not cand.is_file():
                continue
            try:
                resolved = safe_resolve_under(dir_path, cand.name)
                if resolved == cand.resolve():
                    resolved.unlink(missing_ok=True)
            except (OSError, ValueError):
                continue

    @staticmethod
    def _unlink_safe_file(root: Path, rel_path: str) -> None:
        try:
            target = safe_resolve_under(root, rel_path)
            if target.is_file() and not target.is_symlink():
                target.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass

    def _handle_delete_part_post(self) -> None:
        srv: SimulatorHTTPServer = self.server  # type: ignore[assignment]
        req_data = self._read_authenticated_json_post(
            srv,
            max_body_bytes=MAX_DELETE_BODY_BYTES,
            rate_limiter=srv.rate_limiter,
            rate_limit_msg="Rate limit exceeded; please wait a moment.",
            too_large_msg="Request payload exceeds 16 KiB limit.",
        )
        if req_data is None:
            return

        case_id = str(req_data.get("case_id") or "").strip()
        if not SAFE_ID_RE.fullmatch(case_id):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid case_id."})
            return
        if not CUSTOM_CASE_ID_RE.fullmatch(case_id):
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Built-in benchmark and example parts cannot be deleted."},
            )
            return

        escaped_id = re.escape(case_id)
        mesh_re = re.compile(rf"^{escaped_id}_[A-Za-z0-9_-]+\.stl$")
        haas_re = re.compile(rf"^O\d{{5}}_{escaped_id}(?:_softjaws)?(?:_(?:mm|in))?\.nc$")

        with srv.state_lock:
            case_json_path = safe_resolve_under(srv.sim_data_root, f"cases/{case_id}.json")
            sj_case_json_path = safe_resolve_under(srv.sim_data_root, f"cases/{case_id}__softjaws.json")
            case_exists = (
                (case_id in srv.dynamic_cases)
                or (case_json_path.is_file() and not case_json_path.is_symlink())
                or srv._manifest_contains_case_unlocked(case_id)
            )
            if not case_exists:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Uploaded part not found."})
                return

            dyn_entry = srv.dynamic_cases.get(case_id) or {}
            source_cad_id = str(dyn_entry.get("source_cad_id") or "").strip()
            if not source_cad_id and case_json_path.is_file() and not case_json_path.is_symlink():
                try:
                    case_doc = json.loads(case_json_path.read_text(encoding="utf-8"))
                    if isinstance(case_doc, dict):
                        source_cad_id = str(case_doc.get("source_cad_id") or "").strip()
                except Exception:
                    source_cad_id = ""

            srv.dynamic_cases.pop(case_id, None)
            srv.dynamic_cases.pop(f"{case_id}__softjaws", None)
            srv._sync_manifest_custom_case_unlocked(case_id, None)

            if case_json_path.is_file() and not case_json_path.is_symlink():
                case_json_path.unlink(missing_ok=True)
            if sj_case_json_path.is_file() and not sj_case_json_path.is_symlink():
                sj_case_json_path.unlink(missing_ok=True)
            self._unlink_matching_files(safe_resolve_under(srv.sim_data_root, "meshes"), mesh_re)
            self._unlink_matching_files(srv.haas_root, haas_re)
            if srv.sc_root.is_dir():
                sc_del_re = re.compile(rf"^{escaped_id}(?:__[A-Za-z0-9_-]+)*\.sc$")
                self._unlink_matching_files(srv.sc_root, sc_del_re)
            self._unlink_safe_file(srv.rustcnc_root, f"{case_id}.rustcnc")
            self._unlink_safe_file(srv.camotics_root, f"{case_id}.camotics")

            reg_part = srv.cad_registry.pop(case_id, None)
            reg_src = None
            if (
                source_cad_id
                and SAFE_ID_RE.fullmatch(source_cad_id)
                and not any(dc.get("source_cad_id") == source_cad_id for dc in srv.dynamic_cases.values())
            ):
                reg_src = srv.cad_registry.pop(source_cad_id, None)

            still_referenced = {p.resolve() for (p, _) in srv.cad_registry.values()}
            for cand_reg in (reg_part, reg_src):
                if cand_reg is None:
                    continue
                cp = cand_reg[0]
                if srv._is_quarantined_file(cp) and cp.resolve() not in still_referenced and cp.is_file():
                    cp.unlink(missing_ok=True)
            srv._save_quarantine_index_unlocked()
            remaining_cases = list(srv.dynamic_cases.values())

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "deleted_case_id": case_id,
                "dynamic_cases": remaining_cases,
            },
        )

    @staticmethod
    def _cutter_from_tool_dict(tool_dict: Optional[Dict[str, Any]]) -> Tuple[CutterGeometrySpec, str]:
        src = tool_dict if isinstance(tool_dict, dict) else {}
        diam = max(0.5, float(src.get("diameter_mm") or (2.0 * float(src.get("cutter_radius_mm") or 2.5))))
        flute_len = max(1.0, float(src.get("flute_length_mm") or 12.0))
        stickout = max(flute_len + 1.5, float(src.get("stickout_mm") or src.get("holder_bottom_mm") or 14.0))
        shank_d = max(0.5, float(src.get("shank_diameter_mm") or (2.0 * float(src.get("shank_radius_mm") or (0.5 * diam)))))
        etype = str(src.get("entity_type") or "flat end mill").lower()
        is_face = etype == "face mill"
        cutter = CutterGeometrySpec(
            diameter_mm=diam,
            flutes=max(1, int(round(float(src.get("flutes") or 3)))),
            flute_length_mm=flute_len,
            stickout_mm=stickout,
            shank_diameter_mm=shank_d,
            corner_radius_mm=max(0.0, float(src.get("corner_radius_mm") or 0.0)),
            helix_deg=float(src.get("helix_deg") if src.get("helix_deg") is not None else 35.0),
            slot_ipt_factor=0.90 if is_face else 0.80,
            tool_type_ipt=1.15 if is_face else 1.0,
            max_rpm=max(1000.0, float(src.get("max_rpm") or 24000.0)),
        )
        return cutter, etype

    @staticmethod
    def _resolve_tools_lookup(case_doc: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
        out: Dict[int, Dict[str, Any]] = {}
        raw_tbl = case_doc.get("tools_table")
        rows = raw_tbl.values() if isinstance(raw_tbl, dict) else (raw_tbl if isinstance(raw_tbl, list) else [])
        for row in rows:
            if isinstance(row, dict) and row.get("tool_number") is not None:
                out[int(row["tool_number"])] = row
        if not out and isinstance(case_doc.get("tool"), dict):
            t0 = case_doc["tool"]
            out[int(t0.get("tool_number") or 1)] = t0
        return out

    @staticmethod
    def _extract_variant_doc(case_doc: Dict[str, Any], preferred_ids: Tuple[str, ...]) -> Optional[Dict[str, Any]]:
        variants = case_doc.get("variants")
        if isinstance(variants, dict):
            for vid in preferred_ids:
                if isinstance(variants.get(vid), dict):
                    return variants[vid]
            for val in variants.values():
                if isinstance(val, dict):
                    return val
            return None
        if isinstance(variants, list):
            for vid in preferred_ids:
                for item in variants:
                    if isinstance(item, dict) and (item.get("id") == vid or item.get("method") == vid):
                        return item
            for item in variants:
                if isinstance(item, dict):
                    return item
        return None

    @staticmethod
    def _seg_arc_workpiece_dia(seg: Dict[str, Any], tool_diam_mm: float) -> Optional[float]:
        if seg.get("kind") != "arc" or not isinstance(seg.get("arc"), dict):
            return None
        arc = seg["arc"]
        r_center = 0.0
        raw_r = arc.get("radius_mm")
        if raw_r is not None and math.isfinite(float(raw_r)) and float(raw_r) > 0.05:
            r_center = float(raw_r)
        elif isinstance(arc.get("center"), list) and isinstance(seg.get("start"), list) and len(arc["center"]) >= 2 and len(seg["start"]) >= 2:
            r_center = math.hypot(float(seg["start"][0]) - float(arc["center"][0]), float(seg["start"][1]) - float(arc["center"][1]))
        if r_center <= 0.05:
            return None
        r_tool = max(0.0, 0.5 * float(tool_diam_mm or (2.0 * float(seg.get("tool_radius_mm") or 0.0))))
        return 2.0 * (r_center + r_tool)

    @classmethod
    def _evaluate_variant_physics(
        cls,
        *,
        case_doc: Dict[str, Any],
        variant_doc: Optional[Dict[str, Any]],
        is_naive: bool,
        machine: Any,
        kienzle_stock_id: str,
        tool_mat_id: str,
        optimization_goal: str,
        native_mode: str,
        aggressiveness: float,
        rpm_override: Optional[float],
    ) -> Dict[str, Any]:
        plan = (variant_doc.get("plan") if isinstance(variant_doc, dict) else None) or variant_doc or {}
        segs = plan.get("segments") if isinstance(plan, dict) and isinstance(plan.get("segments"), list) else []
        tools_by_num = cls._resolve_tools_lookup(case_doc)
        default_tool_dict = case_doc.get("tool") if isinstance(case_doc.get("tool"), dict) else {}
        nom_doc = max(0.25, float(case_doc.get("nominal_doc_mm") or 3.0))
        nom_woc = max(0.08, float(case_doc.get("nominal_woc_mm") or 1.75))
        rapid_xy = max(10.0, float(case_doc.get("rapid_mm_s") or getattr(machine, "rapid_xy_mm_s", 120.0) or 120.0))
        mach_max_feed = max(5.0, float(getattr(machine, "max_feed_mm_s", 50.0) or 50.0))
        explicit_goal = optimization_goal if optimization_goal in ALL_GOALS else None
        locked_rpm = float(rpm_override) if (rpm_override is not None and rpm_override > 0.0) else None

        ops_meta: Dict[str, Dict[str, Any]] = {}
        ops_by_idx: Dict[int, Dict[str, Any]] = {}
        for row in (case_doc.get("operations_table") or []):
            if not isinstance(row, dict):
                continue
            if row.get("op_id"):
                ops_meta[str(row["op_id"])] = row
            if row.get("op_index") is not None:
                ops_by_idx[int(row["op_index"])] = row

        hole_types = {"drill", "spot drill", "center drill", "reamer", "tap right hand"}
        probe_kinds = {"wips_probe", "ots_tool_set"}

        obs_ap_ae: Dict[str, Tuple[List[float], List[float], int, Optional[int], str]] = {}
        for s in segs:
            if not isinstance(s, dict):
                continue
            ok = str(s.get("op_id") or "").strip() or f"s{int(s.get('setup_index') or 1)}_t{int(s.get('tool_number') or 1)}"
            if ok not in obs_ap_ae:
                obs_ap_ae[ok] = ([], [], int(s.get("tool_number") or 1), s.get("op_index"), str(s.get("op_kind") or ""))
            if s.get("kind") != "rapid" and s.get("engaged"):
                ap_v = float(s.get("ap_mm") or 0.0)
                ae_v = float(s.get("ae_mm") or 0.0)
                if ap_v > 0.05:
                    obs_ap_ae[ok][0].append(ap_v)
                if ae_v > 0.05:
                    obs_ap_ae[ok][1].append(ae_v)

        op_specs: Dict[str, Dict[str, Any]] = {}
        env_cache: Dict[Tuple[Any, ...], Any] = {}
        pt_cache: Dict[Tuple[Any, ...], Any] = {}

        def get_op_spec(ok: str, fallback_t: int, fallback_kind: str, fallback_idx: Optional[int]) -> Dict[str, Any]:
            if ok in op_specs:
                return op_specs[ok]
            obs = obs_ap_ae.get(ok)
            t_num = int((obs[2] if obs else fallback_t) or 1)
            meta = ops_meta.get(ok) or (ops_by_idx.get(int(fallback_idx)) if fallback_idx is not None else None) or (ops_by_idx.get(int(obs[3])) if (obs and obs[3] is not None) else None) or {}
            t_dict = tools_by_num.get(t_num) or default_tool_dict
            cutter, etype = cls._cutter_from_tool_dict(t_dict)
            op_kind = str(meta.get("op_kind") or (obs[4] if obs else "") or fallback_kind or "milling").lower()
            is_metro = (op_kind in probe_kinds) or (etype == "probe") or (t_num >= 90)
            is_hole = etype in hole_types
            if is_metro or is_hole:
                spec = {
                    "op_key": ok, "op_kind": op_kind, "cutter": cutter, "entity_type": etype,
                    "is_non_milling": True, "strategy": "drilling", "goal": "balanced",
                    "doc_mm": nom_doc, "woc_mm": cutter.diameter_mm,
                    "rpm": float(meta.get("spindle_rpm") or 0.0),
                    "nom_feed": max(1.0, float(meta.get("base_feed_mm_s") or 10.0)),
                    "safe_native_feed": None,
                }
                op_specs[ok] = spec
                return spec

            raw_doc = meta.get("doc_mm")
            raw_woc = meta.get("woc_mm")
            if raw_doc is not None and float(raw_doc) > 0.05 and raw_woc is not None and float(raw_woc) > 0.05:
                op_doc, op_woc = float(raw_doc), float(raw_woc)
            elif obs and obs[0] and obs[1]:
                aps_s = sorted(obs[0])
                aes_s = sorted(obs[1])
                op_doc = max(0.25, aps_s[min(len(aps_s) - 1, int(0.75 * (len(aps_s) - 1)))])
                op_woc = max(0.08, min(cutter.diameter_mm, aes_s[len(aes_s) // 2]))
            else:
                op_doc = max(0.25, min(nom_doc, 0.7 * cutter.diameter_mm))
                op_woc = max(0.08, min(nom_woc, 0.38 * cutter.diameter_mm))

            strat, goal = strategy_and_goal_for_op_kind(op_kind, aggressiveness, explicit_goal)
            if meta.get("strategy"):
                strat = str(meta["strategy"])
            if explicit_goal is None and meta.get("goal") in ALL_GOALS:
                goal = str(meta["goal"])
            fc_sol = solve_fixed_cut_milling(
                stock_material_id=kienzle_stock_id, tool_material_id=tool_mat_id, cutter=cutter, machine=machine,
                doc_mm=op_doc, woc_mm=op_woc, entity_type=etype, strategy=strat, goal=goal,
                locked_rpm=locked_rpm, high_res_final=False,
            )
            env_nom = solve_segment_feed_band(
                stock_material_id=kienzle_stock_id, tool_material_id=tool_mat_id, cutter=cutter, machine=machine,
                spindle_rpm=fc_sol.rpm, doc_mm=op_doc, woc_mm=op_woc, entity_type=etype,
                strategy=strat, goal=goal, aggressiveness=aggressiveness,
            )
            spec = {
                "op_key": ok, "op_kind": op_kind, "cutter": cutter, "entity_type": etype,
                "is_non_milling": False, "strategy": strat, "goal": goal,
                "doc_mm": op_doc, "woc_mm": op_woc, "rpm": float(fc_sol.rpm),
                "nom_feed": min(mach_max_feed, max(0.05, float(env_nom.v_opt_mm_s))),
                "safe_native_feed": None,
            }
            op_specs[ok] = spec
            return spec

        def get_env(spec: Dict[str, Any], ap_v: float, ae_v: float, arc_v: Optional[float]) -> Any:
            ck = (spec["op_key"], round(ap_v, 4), round(ae_v, 4), round(arc_v, 3) if arc_v else 0.0)
            if ck not in env_cache:
                env_cache[ck] = solve_segment_feed_band(
                    stock_material_id=kienzle_stock_id, tool_material_id=tool_mat_id,
                    cutter=spec["cutter"], machine=machine, spindle_rpm=spec["rpm"],
                    doc_mm=ap_v, woc_mm=ae_v, entity_type=spec["entity_type"],
                    strategy=spec["strategy"], goal=spec["goal"], aggressiveness=aggressiveness,
                    arc_dia_mm=arc_v, is_external_arc=False,
                )
            return env_cache[ck]

        if is_naive and native_mode == "safe_optimal":
            vmax_by_op: Dict[str, List[float]] = {}
            for s in segs:
                if not isinstance(s, dict) or s.get("kind") == "rapid" or not s.get("engaged"):
                    continue
                ok = str(s.get("op_id") or "").strip() or f"s{int(s.get('setup_index') or 1)}_t{int(s.get('tool_number') or 1)}"
                sp = get_op_spec(ok, int(s.get("tool_number") or 1), str(s.get("op_kind") or ""), s.get("op_index"))
                if sp["is_non_milling"]:
                    continue
                ap_v = max(0.10, float(s.get("ap_mm") or sp["doc_mm"]))
                ae_v = max(0.05, float(s.get("ae_mm") or sp["woc_mm"]))
                arc_v = cls._seg_arc_workpiece_dia(s, sp["cutter"].diameter_mm)
                env = get_env(sp, ap_v, ae_v, arc_v)
                vmax_by_op.setdefault(ok, []).append(float(env.v_max_mm_s))
            for ok, vals in vmax_by_op.items():
                sp = op_specs[ok]
                if vals:
                    sp["safe_native_feed"] = max(0.05, min(sp["nom_feed"], mach_max_feed, min(vals)))
                else:
                    sp["safe_native_feed"] = sp["nom_feed"]

        total_t = 0.0
        eng_t = 0.0
        air_t = 0.0
        rapid_t = 0.0
        mill_eng_t = 0.0
        over_limit_t = 0.0
        rubbing_t = 0.0
        peak_p_pct = 0.0
        peak_st_pct = 0.0
        peak_tt_pct = 0.0
        peak_d_pct = 0.0
        peak_f_pct = 0.0
        life_weighted = 0.0
        limit_t_map: Dict[str, float] = {}
        min_chip_cache = minimum_chip_thickness_mm(tool_mat_id, kienzle_stock_id)

        for s in segs:
            if not isinstance(s, dict):
                continue
            length_mm = max(0.0, float(s.get("length_mm") or 0.0))
            orig_dur = max(0.0, float(s.get("duration_s") or 0.0))
            if s.get("kind") == "rapid":
                is_atc = length_mm <= 1e-6 and orig_dur >= 0.35
                dur = orig_dur if is_atc else (length_mm / rapid_xy if length_mm > 1e-6 else orig_dur)
                total_t += dur
                rapid_t += dur
                continue

            ok = str(s.get("op_id") or "").strip() or f"s{int(s.get('setup_index') or 1)}_t{int(s.get('tool_number') or 1)}"
            sp = get_op_spec(ok, int(s.get("tool_number") or 1), str(s.get("op_kind") or ""), s.get("op_index"))
            if sp["is_non_milling"]:
                dur = orig_dur
                total_t += dur
                if s.get("engaged"):
                    eng_t += dur
                else:
                    air_t += dur
                continue

            orig_feed = max(0.05, float(s.get("feed_mm_s") or sp["nom_feed"]))
            engaged = bool(s.get("engaged"))
            if is_naive:
                if native_mode == "as_programmed":
                    spd = orig_feed
                elif native_mode == "nominal_cut":
                    spd = sp["nom_feed"]
                else:
                    spd = float(sp["safe_native_feed"] if sp["safe_native_feed"] is not None else sp["nom_feed"])
            else:
                if not engaged:
                    spd = min(mach_max_feed, max(sp["nom_feed"] * 2.4, min(35.0, rapid_xy * 0.72, mach_max_feed)))
                else:
                    ap_v = max(0.10, float(s.get("ap_mm") or sp["doc_mm"]))
                    ae_v = max(0.05, float(s.get("ae_mm") or sp["woc_mm"]))
                    arc_v = cls._seg_arc_workpiece_dia(s, sp["cutter"].diameter_mm)
                    env = get_env(sp, ap_v, ae_v, arc_v)
                    target_f = env.v_max_mm_s if sp["goal"] == "max_mrr" else env.v_opt_mm_s
                    spd = max(float(env.v_min_mm_s), min(float(env.v_max_mm_s), float(target_f)))

            dur = (length_mm / spd) if length_mm > 1e-6 else orig_dur
            e_frac = max(0.0, min(1.0, float(s.get("engaged_fraction") if s.get("engaged_fraction") is not None else (1.0 if engaged else 0.0))))
            total_t += dur
            seg_eng = dur * e_frac
            seg_air = dur * (1.0 - e_frac)
            eng_t += seg_eng
            air_t += seg_air

            if not engaged or seg_eng <= 1e-7:
                continue

            ap_v = max(0.10, float(s.get("ap_mm") or sp["doc_mm"]))
            ae_v = max(0.05, float(s.get("ae_mm") or sp["woc_mm"]))
            arc_v = cls._seg_arc_workpiece_dia(s, sp["cutter"].diameter_mm)
            seg_rpm = float(s.get("spindle_rpm") or sp["rpm"]) if (is_naive and native_mode == "as_programmed") else sp["rpm"]
            seg_rpm = max(100.0, seg_rpm)
            fz_act = max(1e-4, spd / max(1.0, (seg_rpm * sp["cutter"].flutes) / 60.0))

            pk = (ok, round(ap_v, 4), round(ae_v, 4), round(arc_v, 3) if arc_v else 0.0, round(fz_act, 5), round(seg_rpm))
            if pk not in pt_cache:
                pt_cache[pk] = evaluate_milling_point(
                    stock_material_id=kienzle_stock_id, tool_material_id=tool_mat_id,
                    cutter=sp["cutter"], machine=machine, rpm=seg_rpm, fz_mm=fz_act,
                    doc_mm=ap_v, woc_mm=ae_v, entity_type=sp["entity_type"],
                    strategy=sp["strategy"], goal=sp["goal"],
                    arc_dia_mm=arc_v, is_external_arc=False, high_res=False, check_rubbing=True,
                )
            sol = pt_cache[pk]
            mill_eng_t += seg_eng
            peak_p_pct = max(peak_p_pct, sol.power_utilization_pct)
            peak_st_pct = max(peak_st_pct, sol.spindle_torque_utilization_pct)
            peak_tt_pct = max(peak_tt_pct, sol.tool_torque_utilization_pct)
            peak_d_pct = max(peak_d_pct, sol.deflection_utilization_pct)
            peak_f_pct = max(peak_f_pct, sol.force_utilization_pct)
            life_weighted += sol.tool_life_min * seg_eng
            limit_t_map[sol.binding_constraint] = limit_t_map.get(sol.binding_constraint, 0.0) + seg_eng
            if sol.max_chip_thickness_mm < min_chip_cache * 0.98:
                rubbing_t += seg_eng
            if (
                sol.deflection_utilization_pct > 100.5
                or sol.power_utilization_pct > 100.5
                or sol.spindle_torque_utilization_pct > 100.5
                or sol.tool_torque_utilization_pct > 100.5
                or sol.force_utilization_pct > 100.5
            ):
                over_limit_t += seg_eng

        dom_limit = max(limit_t_map.items(), key=lambda kv: kv[1])[0] if limit_t_map else "Optimal Chipload"
        return {
            "total_time_s": round(total_t, 4),
            "engaged_time_s": round(eng_t, 4),
            "air_cut_time_s": round(air_t, 4),
            "rapid_time_s": round(rapid_t, 4),
            "over_limit_time_pct": round((100.0 * over_limit_t / mill_eng_t) if mill_eng_t > 1e-6 else 0.0, 3),
            "local_rubbing_pct": round((100.0 * rubbing_t / mill_eng_t) if mill_eng_t > 1e-6 else 0.0, 3),
            "peak_power_pct": round(peak_p_pct, 2),
            "peak_spindle_torque_pct": round(peak_st_pct, 2),
            "peak_tool_torque_pct": round(peak_tt_pct, 2),
            "peak_deflection_pct": round(peak_d_pct, 2),
            "peak_force_pct": round(peak_f_pct, 2),
            "mean_tool_life_min": round((life_weighted / mill_eng_t) if mill_eng_t > 1e-6 else 0.0, 1),
            "dominant_limit": dom_limit,
        }

    def _handle_evaluate_physics_post(self) -> None:
        srv: SimulatorHTTPServer = self.server  # type: ignore[assignment]
        req_data = self._read_authenticated_json_post(
            srv,
            max_body_bytes=MAX_PHYSICS_BODY_BYTES,
            rate_limiter=srv.rate_limiter,
            rate_limit_msg="Rate limit exceeded; please wait a moment.",
            too_large_msg="Request payload exceeds 64 KiB limit.",
        )
        if req_data is None:
            return

        case_id = str(req_data.get("case_id") or "").strip()
        if not SAFE_ID_RE.fullmatch(case_id):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid case_id."})
            return

        try:
            case_path = safe_resolve_under(srv.sim_data_root, f"cases/{case_id}.json")
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid case_id path."})
            return
        if not case_path.is_file() or case_path.is_symlink():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Case JSON not found."})
            return

        try:
            case_doc = json.loads(case_path.read_text(encoding="utf-8"))
        except Exception:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "Unable to parse case JSON."})
            return
        if not isinstance(case_doc, dict):
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "Malformed case JSON."})
            return

        default_stock = str(
            case_doc.get("stock_material_id")
            or (case_doc.get("setup_sheet") or {}).get("stock_material_id")
            or "al_6061_t6"
        )
        stock_mat_id = str(req_data.get("stock_material_id") or default_stock).strip().lower()
        if stock_mat_id not in STOCK_MATERIALS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported stock_material_id."})
            return

        default_tool_mat = str((case_doc.get("tool") or {}).get("tool_material_id") or "carbide_coated")
        tool_mat_id = str(req_data.get("tool_material_id") or default_tool_mat).strip().lower()
        if tool_mat_id not in TOOL_MATERIALS:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported tool_material_id."})
            return

        opt_goal = str(req_data.get("optimization_goal") or "auto").strip().lower()
        if opt_goal not in {"auto", *ALL_GOALS}:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported optimization_goal."})
            return

        native_mode = str(req_data.get("native_mode") or "safe_optimal").strip().lower()
        if native_mode not in {"safe_optimal", "nominal_cut", "as_programmed"}:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported native_mode."})
            return

        try:
            aggressiveness = float(req_data.get("aggressiveness", 1.0))
        except (TypeError, ValueError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "aggressiveness must be numeric."})
            return
        if not math.isfinite(aggressiveness) or aggressiveness < 0.25 or aggressiveness > 2.0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "aggressiveness must be between 0.25 and 2.0."})
            return

        raw_rpm_override = req_data.get("rpm_override")
        rpm_override: Optional[float] = None
        if raw_rpm_override is not None:
            try:
                rpm_val = float(raw_rpm_override)
            except (TypeError, ValueError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "rpm_override must be numeric."})
                return
            if not math.isfinite(rpm_val) or rpm_val < 0.0 or rpm_val > 60000.0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "rpm_override must be in [0, 60000]."})
                return
            rpm_override = rpm_val if rpm_val > 0.0 else None

        case_mach = (
            case_doc.get("machine_config")
            or (case_doc.get("setup_sheet") or {}).get("machine")
            or (case_doc.get("cad_metadata") or {}).get("machine_config")
        )
        raw_mach_id = req_data.get("machine_profile_id")
        if raw_mach_id is not None:
            mach_id_clean = str(raw_mach_id).strip().lower()
            if mach_id_clean not in MACHINE_PRESETS and mach_id_clean != "custom":
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported machine_profile_id."})
                return
        elif isinstance(case_mach, dict) and str(case_mach.get("id") or "").strip().lower() in MACHINE_PRESETS:
            mach_id_clean = str(case_mach["id"]).strip().lower()
        else:
            mach_id_clean = DEFAULT_MACHINE_PROFILE_ID

        raw_mach_cfg = req_data.get("machine_config")
        if raw_mach_cfg is None and isinstance(case_mach, dict):
            raw_mach_cfg = case_mach
        if raw_mach_cfg is not None and not isinstance(raw_mach_cfg, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "machine_config must be a JSON object."})
            return
        try:
            resolved_machine = resolve_machine_profile(mach_id_clean, raw_mach_cfg)
        except ValueError as mach_err:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(mach_err)})
            return

        kienzle_stock_id = stock_mat_id if stock_mat_id in KIENZLE_MATERIALS else "al_6061_t6"
        naive_doc = self._extract_variant_doc(case_doc, ("nominal_cam", "naive", "baseline"))
        diffcam_doc = self._extract_variant_doc(case_doc, ("chipload_ste", "ste_adam", "diffcam"))

        native_res = self._evaluate_variant_physics(
            case_doc=case_doc,
            variant_doc=naive_doc,
            is_naive=True,
            machine=resolved_machine,
            kienzle_stock_id=kienzle_stock_id,
            tool_mat_id=tool_mat_id,
            optimization_goal=opt_goal,
            native_mode=native_mode,
            aggressiveness=aggressiveness,
            rpm_override=rpm_override,
        )
        diffcam_res = self._evaluate_variant_physics(
            case_doc=case_doc,
            variant_doc=diffcam_doc,
            is_naive=False,
            machine=resolved_machine,
            kienzle_stock_id=kienzle_stock_id,
            tool_mat_id=tool_mat_id,
            optimization_goal=opt_goal,
            native_mode=native_mode,
            aggressiveness=aggressiveness,
            rpm_override=rpm_override,
        )
        saved_s = native_res["total_time_s"] - diffcam_res["total_time_s"]
        saved_pct = (100.0 * saved_s / native_res["total_time_s"]) if native_res["total_time_s"] > 1e-6 else 0.0
        speedup_x = (native_res["total_time_s"] / diffcam_res["total_time_s"]) if diffcam_res["total_time_s"] > 1e-6 else 1.0

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "case_id": case_id,
                "settings": {
                    "stock_material_id": stock_mat_id,
                    "kienzle_material_id": kienzle_stock_id,
                    "tool_material_id": tool_mat_id,
                    "machine_profile_id": resolved_machine.id,
                    "optimization_goal": opt_goal,
                    "native_mode": native_mode,
                    "aggressiveness": aggressiveness,
                    "rpm_override": rpm_override,
                },
                "native": native_res,
                "diffcam": diffcam_res,
                "delta": {
                    "time_saved_s": round(saved_s, 4),
                    "time_saved_pct": round(saved_pct, 2),
                    "speedup_factor": round(speedup_x, 3),
                },
            },
        )

    def _handle_read_request(self, send_body: bool) -> None:
        srv: SimulatorHTTPServer = self.server  # type: ignore[assignment]
        client_ip = str(self.client_address[0]) if self.client_address else "local"
        if not srv.rate_limiter.allow(client_ip):
            self._send_plain_error(HTTPStatus.TOO_MANY_REQUESTS, "Rate limit exceeded.")
            return

        segments, path_err = self._clean_path_segments(self.path)
        if path_err is not None or segments is None:
            self._send_plain_error(path_err or HTTPStatus.BAD_REQUEST, "Invalid request URI.")
            return

        if segments == ["api", "session"]:
            self._handle_api_session()
            return
        if segments in (["api", "machine-part"], ["api", "delete-part"], ["api", "evaluate-physics"]):
            self._send_plain_error(HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.", allow_methods="POST")
            return

        target_path, as_attachment, err = self._resolve_route(self.path)
        if err is not None or target_path is None:
            self._send_plain_error(err or HTTPStatus.NOT_FOUND, "Resource unavailable.")
            return

        ext = target_path.suffix.lower()
        content_type = EXTENSION_CONTENT_TYPES.get(ext)
        if content_type is None or not target_path.is_file() or target_path.is_symlink():
            self._send_plain_error(HTTPStatus.NOT_FOUND, "Not found.")
            return

        try:
            stat = target_path.stat()
            if stat.st_size > MAX_SERVED_BYTES:
                self._send_plain_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Artifact exceeds size limit.")
                return
            payload = target_path.read_bytes() if send_body else b""
        except OSError:
            self._send_plain_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Internal server error.")
            return

        self.send_response(int(HTTPStatus.OK))
        self._send_security_headers()
        if target_path.name == "index.html":
            sid, _, is_new = srv.sessions.get_or_create(self._extract_session_id())
            if is_new:
                self._send_session_cookie(sid)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(stat.st_size))
        if as_attachment and SAFE_FILENAME_RE.fullmatch(target_path.name):
            self.send_header("Content-Disposition", f'attachment; filename="{target_path.name}"')
        self.end_headers()
        if send_body:
            self.wfile.write(payload)

    def _allowed_methods_for_current_path(self) -> str:
        segments, err = self._clean_path_segments(self.path)
        if err is None and segments in (
            ["api", "machine-part"],
            ["api", "preview-part"],
            ["api", "delete-part"],
            ["api", "evaluate-physics"],
        ):
            return "POST"
        return "GET, HEAD"

    def do_GET(self) -> None:  # noqa: N802
        self._handle_read_request(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle_read_request(send_body=False)

    def do_POST(self) -> None:  # noqa: N802
        segments, err = self._clean_path_segments(self.path)
        if err is not None or segments is None:
            self._send_plain_error(err or HTTPStatus.BAD_REQUEST, "Invalid request URI.")
            return
        if segments == ["api", "machine-part"]:
            self._handle_machine_part_post()
            return
        if segments == ["api", "preview-part"]:
            self._handle_preview_part_post()
            return
        if segments == ["api", "delete-part"]:
            self._handle_delete_part_post()
            return
        if segments == ["api", "evaluate-physics"]:
            self._handle_evaluate_physics_post()
            return
        self._send_plain_error(HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.", allow_methods="GET, HEAD")

    def do_PUT(self) -> None:  # noqa: N802
        self._send_plain_error(
            HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.", allow_methods=self._allowed_methods_for_current_path()
        )

    def do_DELETE(self) -> None:  # noqa: N802
        self._send_plain_error(
            HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.", allow_methods=self._allowed_methods_for_current_path()
        )

    def do_PATCH(self) -> None:  # noqa: N802
        self._send_plain_error(
            HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.", allow_methods=self._allowed_methods_for_current_path()
        )

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_plain_error(
            HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.", allow_methods=self._allowed_methods_for_current_path()
        )

    def do_TRACE(self) -> None:  # noqa: N802
        self._send_plain_error(
            HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.", allow_methods=self._allowed_methods_for_current_path()
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "pub-v2-20261110",
        help="Campaign run directory containing simulator_viewer/ and rustcnc_projects/.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Loopback address to bind ('127.0.0.1', '::1', or 'localhost' ONLY).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port on loopback interface (0 for ephemeral OS port).",
    )
    args = parser.parse_args()

    host = validate_loopback_host(args.host)
    viewer_root = (PROJECT_ROOT / "viewer").resolve()
    run_dir = args.run_dir.resolve()
    manifest_file = safe_resolve_under(run_dir, "simulator_viewer/manifest.json")
    if not manifest_file.is_file():
        raise SystemExit(
            f"Missing {manifest_file}. Run `python scripts/export_simulator_bundles.py --run-dir {run_dir}` first."
        )

    httpd = SimulatorHTTPServer((host, args.port), viewer_root=viewer_root, run_dir=run_dir)
    bound_host, bound_port = httpd.server_address[:2]
    url_host = f"[{bound_host}]" if ":" in str(bound_host) else str(bound_host)
    print(
        f"DiffCAM 3D Toolpath, Stock & Arbitrary CAD Simulator listening on http://{url_host}:{bound_port}/ "
        f"(run={run_dir.name})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down simulator server.", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
