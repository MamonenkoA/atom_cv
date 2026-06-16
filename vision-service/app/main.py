from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from urllib.parse import quote, urlparse, urlunparse
from uuid import uuid4

import cv2
import numpy as np
from fastapi import Depends, FastAPI, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app import runtime, state
from app.candidates import CandidateStore
from app.common import DATA_DIR as _DATA_DIR
from app.common import STATIC_DIR as _STATIC_DIR
from app.common import iso_now
from app.engine import load_engine
from app.identity import Embedder, IdentityStore
from app.observe import PresenceManager
from app.pipeline import _collect_process_frame
from app.routers import candidates as candidates_routes
from app.routers import demo as demo_routes
from app.routers import observe as observe_routes
from app.routers import people as people_routes
from app.routers import unknowns as unknowns_routes
from app.runtime import (
    get_candidates,
)
from app.schemas import (
    CandidateSampleV1,
    CollectStatsV1,
    ErrorResponseV1,
    IPCamCameraListResponseV1,
    IPCamConfigV1,
    IPCamSessionV1,
    IPCamStatusV1,
    LiveOverlayFrameV1,
)
from app.unknowns import UnknownStore

_IPCAM_CONFIG_PATH = _DATA_DIR / "ipcam_config.json"

_ipcam_config: dict | None = None
_ipcam_state: dict | None = None
_ipcam_session: dict | None = None
_ipcam_running: bool = False
_ipcam_last_frame_jpg: bytes | None = None
_ipcam_rtsp_cap: cv2.VideoCapture | None = None
_ipcam_rtsp_url_opened: str | None = None
_ipcam_rtsp_lock = threading.Lock()
_ipcam_collect_queue: queue.Queue = queue.Queue(maxsize=1)
_ipcam_bg_threads_started: bool = False
_ipcam_store: dict | None = None


def _drain_ipcam_collect_queue() -> None:
    while True:
        try:
            _ipcam_collect_queue.get_nowait()
        except queue.Empty:
            return


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _ipcam_config, _ipcam_store, _ipcam_state, _ipcam_session, _ipcam_running, _ipcam_last_frame_jpg, _ipcam_rtsp_cap, _ipcam_rtsp_url_opened
    runtime.engine = load_engine()
    runtime.embedder = Embedder()
    runtime.store = IdentityStore(_DATA_DIR / "people_db.npz")
    runtime.unknowns = UnknownStore(_DATA_DIR / "unknowns_db.npz")
    runtime.presence_manager = PresenceManager()
    runtime.candidates = CandidateStore(_DATA_DIR / "candidates_db.npz")
    default_cam = _default_ipcam_camera_from_env()
    cfg_disk = _load_ipcam_config_from_disk()
    _ipcam_store = _normalize_ipcam_disk_to_store(cfg_disk, default_cam)
    _sync_ipcam_runtime_from_store()
    _ipcam_state = {
        "connection_state": "disconnected",
        "last_frame_at": None,
        "last_error": None,
        "frames_received": 0,
        "frames_failed": 0,
        "frames_processed": 0,
        "last_processed_at": None,
        "last_processing_ms": None,
        "had_success": False,
    }
    _ipcam_session = None
    _ipcam_running = False
    _ipcam_last_frame_jpg = None
    _start_ipcam_background_threads()
    yield
    _ipcam_running = False
    _drain_ipcam_collect_queue()
    _release_ipcam_rtsp_cap()
    with state.ipcam_overlay_lock:
        state.ipcam_live_overlay = None
    runtime.engine = None
    runtime.embedder = None
    runtime.store = None
    runtime.unknowns = None
    runtime.presence_manager = None
    runtime.candidates = None
    _ipcam_config = None
    _ipcam_store = None
    _ipcam_state = None
    _ipcam_session = None
    _ipcam_running = False
    _ipcam_last_frame_jpg = None
    _ipcam_rtsp_cap = None
    _ipcam_rtsp_url_opened = None


app = FastAPI(
    title="Vision CV Service",
    version="0.1.0",
    lifespan=lifespan,
    description=(
        "YOLO detection/tracking. JSON: InferenceResponseV1 / ErrorResponseV1 "
        "(schema_version 1.0)."
    ),
)
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

# CORS: integrations (llm-service, main project) call this service cross-origin.
# Configure allowed origins via VISION_CORS_ORIGINS (comma-separated); default "*"
# for local dev. Credentials are only enabled when origins are explicitly listed
# (the CORS spec forbids "*" + credentials together).
_cors_raw = os.environ.get("VISION_CORS_ORIGINS", "*").strip()
_cors_origins = ["*"] if _cors_raw in {"", "*"} else [o.strip() for o in _cors_raw.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(demo_routes.router)
app.include_router(people_routes.router)
app.include_router(unknowns_routes.router)
app.include_router(candidates_routes.router)
app.include_router(observe_routes.router)


def _start_ipcam_background_threads() -> None:
    """RTSP/snapshot читаются в одном потоке; YOLO+collect — во втором, чтобы predict не блокировал кадры."""
    global _ipcam_bg_threads_started
    if _ipcam_bg_threads_started:
        return
    _ipcam_bg_threads_started = True

    def collect_worker():
        global _ipcam_last_frame_jpg
        while True:
            try:
                if not _ipcam_running or _ipcam_config is None or _ipcam_state is None:
                    time.sleep(0.2)
                    continue
                if runtime.engine is None or runtime.embedder is None or runtime.candidates is None:
                    time.sleep(0.2)
                    continue
                try:
                    img, ts = _ipcam_collect_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                if not _ipcam_running or img is None or getattr(img, "size", 0) == 0:
                    continue
                t0 = time.time()
                try:
                    _, _, stats, jpg = _collect_process_frame(
                        img,
                        engine=runtime.engine,
                        embedder=runtime.embedder,
                        candidates=runtime.candidates,
                        identity_store=runtime.store,
                        camera_id=str(_ipcam_config.get("camera_id") or "ipcam_1"),
                        source_id="ip_camera",
                        zone_id=None,
                        timestamp=ts,
                        min_similarity=0.88,
                        track_min_similarity=0.84,
                        match_mode="best",
                        max_samples_per_candidate=30,
                        min_sample_interval_ms=600,
                        min_person_height_px=48,
                        min_person_area_ratio=0.003,
                        min_face_size_px=32,
                        min_sharpness=22.0,
                        min_det_conf=0.15,
                        max_overlap_iou=0.35,
                        thumb_sim_threshold=0.985,
                        now_override_ms=None,
                    )
                    dt_ms = float(max(0.0, (time.time() - t0) * 1000.0))
                    _ipcam_state["frames_processed"] = int(_ipcam_state.get("frames_processed") or 0) + 1
                    _ipcam_state["last_processed_at"] = ts
                    _ipcam_state["last_processing_ms"] = dt_ms
                    _ipcam_state["last_error"] = None
                    _ipcam_update_session_from_collect(stats, timestamp=ts)
                    if jpg:
                        _ipcam_last_frame_jpg = jpg
                except Exception as e:
                    _ipcam_state["last_error"] = str(e)
            except Exception as e:
                if _ipcam_state is not None:
                    _ipcam_state["last_error"] = str(e)
                time.sleep(0.5)

    def grab_loop():
        global _ipcam_running, _ipcam_last_frame_jpg
        last_ok_ms = 0
        while True:
            try:
                if _ipcam_config is None or _ipcam_state is None:
                    time.sleep(0.25)
                    continue
                running = _ipcam_running
                can = _ipcam_can_fetch(_ipcam_config)
                if not can:
                    time.sleep(0.25)
                    continue

                if not running:
                    img, err = _grab_snapshot(_ipcam_config)
                    if img is None:
                        _ipcam_state["frames_failed"] = int(_ipcam_state.get("frames_failed") or 0) + 1
                        _ipcam_state["connection_state"] = "reconnecting" if bool(_ipcam_state.get("had_success")) else "disconnected"
                        _ipcam_state["last_error"] = err
                        time.sleep(max(0.1, float(int(_ipcam_config.get("reconnect_backoff_ms") or 1500)) / 1000.0))
                        continue
                    ts = iso_now()
                    _ipcam_state["connection_state"] = "connected"
                    _ipcam_state["last_error"] = None
                    _ipcam_state["last_frame_at"] = ts
                    _ipcam_state["frames_received"] = int(_ipcam_state.get("frames_received") or 0) + 1
                    _ipcam_state["had_success"] = True
                    jpg = _encode_ipcam_jpeg(img)
                    if jpg:
                        _ipcam_last_frame_jpg = jpg
                    h0, w0 = img.shape[:2]
                    with state.ipcam_overlay_lock:
                        state.ipcam_live_overlay = LiveOverlayFrameV1(
                            updated_at=ts,
                            width=int(w0),
                            height=int(h0),
                            people=[],
                        ).model_dump()
                    preview_ms = int(os.environ.get("IPCAM_PREVIEW_INTERVAL_MS", "150") or 150)
                    time.sleep(max(0.08, preview_ms / 1000.0))
                    continue

                img, err = _grab_snapshot(_ipcam_config)
                if img is None:
                    _ipcam_state["frames_failed"] = int(_ipcam_state.get("frames_failed") or 0) + 1
                    _ipcam_state["connection_state"] = "reconnecting" if bool(_ipcam_state.get("had_success")) else "disconnected"
                    _ipcam_state["last_error"] = err
                    time.sleep(max(0.1, float(int(_ipcam_config.get("reconnect_backoff_ms") or 1500)) / 1000.0))
                    continue
                ts = iso_now()
                _ipcam_state["connection_state"] = "connected"
                _ipcam_state["last_error"] = None
                _ipcam_state["last_frame_at"] = ts
                _ipcam_state["frames_received"] = int(_ipcam_state.get("frames_received") or 0) + 1
                _ipcam_state["had_success"] = True

                jpg_quick = _encode_ipcam_jpeg(img)
                if jpg_quick:
                    _ipcam_last_frame_jpg = jpg_quick

                try:
                    _ipcam_collect_queue.put_nowait((img.copy(), ts))
                except queue.Full:
                    try:
                        _ipcam_collect_queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        _ipcam_collect_queue.put_nowait((img.copy(), ts))
                    except queue.Full:
                        pass

                now_ms_local = int(time.time() * 1000)
                min_interval = max(33, int(_ipcam_config.get("poll_interval_ms") or 250))
                fps_lim = float(_ipcam_config.get("fps_limit") or 6.0)
                fps_interval = int(1000.0 / max(0.1, fps_lim))
                wait_ms = max(min_interval, fps_interval)
                sleep_s = max(0.05, wait_ms / 1000.0)
                if last_ok_ms > 0 and now_ms_local - last_ok_ms < wait_ms:
                    sleep_s = max(0.05, float(wait_ms - (now_ms_local - last_ok_ms)) / 1000.0)
                last_ok_ms = int(time.time() * 1000)
                time.sleep(sleep_s)
            except Exception as e:
                if _ipcam_state is not None:
                    _ipcam_state["connection_state"] = "disconnected"
                    _ipcam_state["last_error"] = str(e)
                time.sleep(1.0)

    threading.Thread(target=grab_loop, name="ipcam-grab", daemon=True).start()
    threading.Thread(target=collect_worker, name="ipcam-collect", daemon=True).start()


def _coerce_cfg_bool(val, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    return str(val).strip().lower() not in {"0", "false", "no", "off"}


def _sanitize_ipcam_camera_dict(d: dict) -> dict:
    cid = str(d.get("camera_id") or "ipcam_1").strip() or "ipcam_1"
    st = str(d.get("source_type") or "snapshot").strip().lower()
    if st not in {"snapshot", "rtsp"}:
        st = "snapshot"
    at = str(d.get("auth_type") or "auto").strip().lower() or "auto"
    if at not in {"auto", "basic", "digest"}:
        at = "auto"
    snap = str(d.get("snapshot_url") or "").strip() or None
    stream = str(d.get("stream_url") or "").strip() or None
    if st == "snapshot" and not snap:
        derived = _derive_hikvision_snapshot_url({"stream_url": stream})
        if derived:
            snap = derived
    un = str(d.get("username") or "").strip() or None
    pw_raw = d.get("password")
    if pw_raw is None or str(pw_raw).strip() == "":
        pw = None
    else:
        pw = str(pw_raw).strip()
    nm = str(d.get("camera_name") or "").strip() or None
    try:
        poll = int(d.get("poll_interval_ms", 250))
        poll = max(50, min(600000, poll))
    except Exception:
        poll = 250
    try:
        fps = float(d.get("fps_limit", 6.0))
        fps = max(0.1, min(30.0, fps))
    except Exception:
        fps = 6.0
    try:
        tmo = int(d.get("timeout_ms", 2500))
        tmo = max(200, min(60000, tmo))
    except Exception:
        tmo = 2500
    try:
        rb = int(d.get("reconnect_backoff_ms", 1500))
        rb = max(100, min(60000, rb))
    except Exception:
        rb = 1500
    return {
        "camera_id": cid,
        "camera_name": nm,
        "source_type": st,
        "snapshot_url": snap,
        "stream_url": stream,
        "username": un,
        "password": pw,
        "auth_type": at,
        "verify_ssl": _coerce_cfg_bool(d.get("verify_ssl"), True),
        "poll_interval_ms": poll,
        "fps_limit": fps,
        "timeout_ms": tmo,
        "reconnect_backoff_ms": rb,
    }


def _default_ipcam_camera_from_env() -> dict:
    verify_ssl_raw = str(os.environ.get("IPCAM_VERIFY_SSL", "1") or "1").strip().lower()
    verify_ssl_val = verify_ssl_raw not in {"0", "false", "no", "off"}
    cid = str(os.environ.get("IPCAM_CAMERA_ID", "") or "").strip() or "ipcam_1"
    cname = str(os.environ.get("IPCAM_CAMERA_NAME", "") or "").strip() or "IP Camera"
    st = str(os.environ.get("IPCAM_SOURCE_TYPE", "snapshot") or "snapshot").strip().lower()
    if st not in {"snapshot", "rtsp"}:
        st = "snapshot"
    return _sanitize_ipcam_camera_dict(
        {
            "camera_id": cid,
            "camera_name": cname,
            "source_type": st,
            "snapshot_url": os.environ.get("IPCAM_SNAPSHOT_URL", "").strip() or None,
            "stream_url": os.environ.get("IPCAM_STREAM_URL", "").strip() or None,
            "username": os.environ.get("IPCAM_USER", "").strip() or None,
            "password": os.environ.get("IPCAM_PASS", "").strip() or None,
            "auth_type": os.environ.get("IPCAM_AUTH_TYPE", "").strip().lower() or "auto",
            "verify_ssl": verify_ssl_val,
            "poll_interval_ms": int(os.environ.get("IPCAM_POLL_INTERVAL_MS", "250")),
            "fps_limit": float(os.environ.get("IPCAM_FPS_LIMIT", "6.0")),
            "timeout_ms": int(os.environ.get("IPCAM_TIMEOUT_MS", "2500")),
            "reconnect_backoff_ms": int(os.environ.get("IPCAM_RECONNECT_BACKOFF_MS", "1500")),
        }
    )


def _normalize_ipcam_disk_to_store(disk: dict | None, default_cam: dict) -> dict:
    """Файл: либо один объект камеры (legacy), либо {\"active_camera_id\", \"cameras\": [...] }."""
    if not disk:
        dc = _sanitize_ipcam_camera_dict(default_cam)
        return {"active_camera_id": dc["camera_id"], "cameras": [dc]}
    raw_list = disk.get("cameras")
    if isinstance(raw_list, list) and len(raw_list) > 0:
        cameras = [_sanitize_ipcam_camera_dict(x) for x in raw_list if isinstance(x, dict)]
        if not cameras:
            dc = _sanitize_ipcam_camera_dict(default_cam)
            return {"active_camera_id": dc["camera_id"], "cameras": [dc]}
        active = str(disk.get("active_camera_id") or cameras[0]["camera_id"]).strip()
        ids = {c["camera_id"] for c in cameras}
        if active not in ids:
            active = cameras[0]["camera_id"]
        return {"active_camera_id": active, "cameras": cameras}
    dc = _sanitize_ipcam_camera_dict(disk)
    return {"active_camera_id": dc["camera_id"], "cameras": [dc]}


def _sync_ipcam_runtime_from_store() -> None:
    global _ipcam_config
    if _ipcam_store is None or not _ipcam_store.get("cameras"):
        return
    aid = str(_ipcam_store.get("active_camera_id") or "").strip()
    for c in _ipcam_store["cameras"]:
        if str(c.get("camera_id")) == aid:
            _ipcam_config = dict(c)
            return
    first = dict(_ipcam_store["cameras"][0])
    _ipcam_store["active_camera_id"] = str(first.get("camera_id") or "ipcam_1")
    _ipcam_config = first


def _persist_ipcam_store() -> None:
    if _ipcam_store is None:
        return
    try:
        _IPCAM_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        _IPCAM_CONFIG_PATH.write_text(json.dumps(_ipcam_store, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        return


def _ipcam_stop_collect_pipeline() -> None:
    global _ipcam_running, _ipcam_session
    was = bool(_ipcam_running)
    _ipcam_running = False
    _drain_ipcam_collect_queue()
    if was and _ipcam_session is not None:
        _ipcam_session["status"] = "stopped"
        _ipcam_session["stopped_at"] = iso_now()


def _ipcam_cameras_list_response() -> IPCamCameraListResponseV1:
    if _ipcam_store is None:
        raise HTTPException(status_code=503, detail="ipcam store not ready")
    out: list[IPCamConfigV1] = []
    for c in _ipcam_store["cameras"]:
        row = dict(c)
        row["password"] = None
        out.append(IPCamConfigV1(**row))
    return IPCamCameraListResponseV1(
        active_camera_id=str(_ipcam_store.get("active_camera_id") or ""),
        cameras=out,
    )


def _load_ipcam_config_from_disk() -> dict | None:
    try:
        if not _IPCAM_CONFIG_PATH.is_file():
            return None
        raw = _IPCAM_CONFIG_PATH.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None
        return data
    except Exception:
        return None


def _release_ipcam_rtsp_cap() -> None:
    global _ipcam_rtsp_cap, _ipcam_rtsp_url_opened
    with _ipcam_rtsp_lock:
        if _ipcam_rtsp_cap is not None:
            try:
                _ipcam_rtsp_cap.release()
            except Exception:
                pass
            _ipcam_rtsp_cap = None
        _ipcam_rtsp_url_opened = None


def _encode_ipcam_jpeg(img: np.ndarray, *, quality: int | None = None) -> bytes | None:
    """JPEG for /v1/ipcam/frame.jpg — used even when collect pipeline is off or fails."""
    if quality is None:
        quality = int(os.environ.get("IPCAM_JPEG_QUALITY", "88") or 88)
    quality = max(40, min(98, int(quality)))
    try:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return bytes(buf) if ok else None
    except Exception:
        return None


def _build_rtsp_url(cfg: dict) -> str | None:
    """HiWatch/Hikvision: rtsp://user:pass@HOST:554/Streaming/Channels/101 (main) or ...102 (sub)."""
    raw = str(cfg.get("stream_url") or "").strip()
    if not raw:
        return None
    low = raw.lower()
    if not (low.startswith("rtsp://") or low.startswith("rtsps://")):
        return None
    parsed = urlparse(raw)
    if parsed.username is not None or "@" in (parsed.netloc or ""):
        return raw
    user = str(cfg.get("username") or "").strip()
    pw = str(cfg.get("password") or "").strip()
    if not user:
        return raw
    host = parsed.hostname
    if not host:
        return raw
    port = parsed.port
    auth = f"{quote(user, safe='')}:{quote(pw, safe='')}"
    netloc = f"{auth}@{host}" + (f":{port}" if port else "")
    return urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))


def _grab_rtsp_frame(cfg: dict) -> tuple[np.ndarray | None, str | None]:
    global _ipcam_rtsp_cap, _ipcam_rtsp_url_opened
    url = _build_rtsp_url(cfg)
    if not url:
        return None, "stream_url must be rtsp://... (set stream_url or IPCAM_STREAM_URL)"
    timeout_ms = int(cfg.get("timeout_ms") or 8000)
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "rtsp_transport;tcp|stimeout;5000000|max_delay;500000",
    )
    frame_out: np.ndarray | None = None
    with _ipcam_rtsp_lock:
        reopen = (
            _ipcam_rtsp_cap is None
            or (not _ipcam_rtsp_cap.isOpened())
            or (_ipcam_rtsp_url_opened != url)
        )
        if reopen:
            if _ipcam_rtsp_cap is not None:
                try:
                    _ipcam_rtsp_cap.release()
                except Exception:
                    pass
                _ipcam_rtsp_cap = None
                _ipcam_rtsp_url_opened = None
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            try:
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, max(1000, timeout_ms))
            except Exception:
                pass
            try:
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, max(1000, timeout_ms))
            except Exception:
                pass
            if not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                return None, "rtsp: open failed (URL, login, port 554, or firewall)"
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            _ipcam_rtsp_cap = cap
            _ipcam_rtsp_url_opened = url
        cap = _ipcam_rtsp_cap
        if cap is None:
            return None, "rtsp: no capture"
        ok, frame = cap.read()
        if ok and frame is not None and getattr(frame, "size", 0) > 0:
            drain = int(os.environ.get("IPCAM_RTSP_DRAIN", "0") or 0)
            for _ in range(max(0, min(drain, 8))):
                ok2, frame2 = cap.read()
                if ok2 and frame2 is not None and getattr(frame2, "size", 0) > 0:
                    frame = frame2
                else:
                    break
            frame_out = frame
    if frame_out is not None:
        return frame_out, None
    _release_ipcam_rtsp_cap()
    return None, "rtsp: empty frame or read error"


def _hikvision_channel_from_stream_url(stream_url: str) -> int | None:
    m = re.search(r"/[Cc]hannels/(\d+)", str(stream_url or ""))
    if not m:
        return None
    try:
        ch = int(m.group(1))
    except ValueError:
        return None
    return ch if 1 <= ch <= 999 else None


def _derive_hikvision_snapshot_url(cfg: dict) -> str | None:
    """HiWatch/Hikvision: ISAPI JPEG из RTSP URL (host + номер канала 101/102)."""
    stream = str(cfg.get("stream_url") or "").strip()
    if not stream:
        return None
    low = stream.lower()
    if not (low.startswith("rtsp://") or low.startswith("rtsps://")):
        return None
    parsed = urlparse(stream)
    host = parsed.hostname
    if not host:
        return None
    scheme = "https" if parsed.scheme.lower() == "rtsps" else "http"
    ch = _hikvision_channel_from_stream_url(stream) or 101
    # ISAPI snapshot — обычно порт 80/443, не 554 RTSP.
    if parsed.port and parsed.port not in {554, 8554}:
        netloc = f"{host}:{parsed.port}"
    else:
        netloc = host
    return f"{scheme}://{netloc}/ISAPI/Streaming/channels/{ch}/picture"


def _build_snapshot_url(cfg: dict) -> str | None:
    url = str(cfg.get("snapshot_url") or "").strip()
    if url:
        return url
    su = str(cfg.get("stream_url") or "").strip()
    if not su:
        return None
    if su.startswith("http://") or su.startswith("https://"):
        return su
    return _derive_hikvision_snapshot_url(cfg)


def _grab_snapshot(cfg: dict) -> tuple[np.ndarray | None, str | None]:
    st = str(cfg.get("source_type") or "snapshot").strip().lower()
    if st == "rtsp":
        # HTTP snapshot часто даёт свежий JPEG без блокировок RTSP read(); при ошибке — RTSP.
        snap = str(cfg.get("snapshot_url") or "").strip()
        if snap.startswith(("http://", "https://")):
            cfg_h = dict(cfg)
            cfg_h["source_type"] = "snapshot"
            img, err = _grab_snapshot(cfg_h)
            if img is not None:
                return img, err
        return _grab_rtsp_frame(cfg)
    url = _build_snapshot_url(cfg)
    if not url:
        if _build_rtsp_url(cfg):
            return _grab_rtsp_frame(cfg)
        return None, (
            "snapshot_url is not configured "
            "(HTTP URL, или rtsp://.../Channels/101 — подставим ISAPI snapshot автоматически)"
        )
    timeout_ms = int(cfg.get("timeout_ms") or 2500)
    user = str(cfg.get("username") or "").strip() or None
    pw = str(cfg.get("password") or "").strip() or None
    auth_type = str(cfg.get("auth_type") or "auto").strip().lower() or "auto"
    verify_ssl = bool(cfg.get("verify_ssl") if "verify_ssl" in cfg else True)
    try:
        import requests
    except Exception:
        return None, "requests is not available"
    try:
        import ipaddress
        from urllib.parse import urlparse

        from requests.auth import HTTPBasicAuth, HTTPDigestAuth

        parsed = urlparse(url)
        host = parsed.hostname
        disable_proxy = False
        if host:
            try:
                ip = ipaddress.ip_address(host)
                disable_proxy = bool(ip.is_private or ip.is_loopback or ip.is_link_local)
            except Exception:
                disable_proxy = False

        sess = requests.Session()
        if disable_proxy:
            sess.trust_env = False

        def attempt(auth_obj) -> tuple[np.ndarray | None, str | None, int | None]:
            r = sess.get(
                url,
                timeout=max(0.2, timeout_ms / 1000.0),
                auth=auth_obj,
                verify=verify_ssl,
            )
            if not r.ok:
                ct = str(r.headers.get("Content-Type") or "").strip()
                wa = str(r.headers.get("WWW-Authenticate") or "").strip()
                loc = str(r.headers.get("Location") or "").strip()
                detail = f"snapshot HTTP {r.status_code}"
                if ct:
                    detail += f" ({ct})"
                if loc:
                    detail += f" location={loc}"
                if wa and r.status_code in {401, 403}:
                    detail += f" www_auth={wa[:220]}"
                return None, detail, int(r.status_code)
            raw = bytes(r.content)
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None or getattr(img, "size", 0) == 0:
                ct = str(r.headers.get("Content-Type") or "").strip()
                head = raw[:16].hex() if raw else ""
                detail = "snapshot decode failed"
                if ct:
                    detail += f" ({ct})"
                if head:
                    detail += f" head={head}"
                return None, detail, None
            return img, None, None

        if auth_type not in {"auto", "basic", "digest"}:
            auth_type = "auto"

        if not (user and pw):
            img, err, _ = attempt(None)
            return img, err

        if auth_type == "basic":
            img, err, _ = attempt(HTTPBasicAuth(user, pw))
            return img, err

        if auth_type == "digest":
            img, err, _ = attempt(HTTPDigestAuth(user, pw))
            return img, err

        img, err, code = attempt(HTTPDigestAuth(user, pw))
        if img is not None:
            return img, None
        if code in {401, 403}:
            img2, err2, _ = attempt(HTTPBasicAuth(user, pw))
            return img2, err2
        return None, err
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _ipcam_can_fetch(cfg: dict) -> bool:
    """Есть ли источник кадра: RTSP или HTTP snapshot (частая ошибка — RTSP в stream_url при режиме snapshot)."""
    return bool(_build_rtsp_url(cfg)) or bool(_build_snapshot_url(cfg))


@app.get("/v1/ipcam/config", response_model=IPCamConfigV1)
def ipcam_get_config_v1():
    if _ipcam_config is None:
        raise HTTPException(status_code=503, detail="ipcam config not ready")
    cfg = dict(_ipcam_config)
    cfg["password"] = None
    return IPCamConfigV1(**cfg)


@app.post("/v1/ipcam/config", response_model=IPCamConfigV1, responses={400: {"model": ErrorResponseV1}})
def ipcam_set_config_v1(
    camera_id: str = Form("ipcam_1"),
    camera_name: str = Form("IP Camera"),
    source_type: Literal["snapshot", "rtsp"] = Form("snapshot"),
    snapshot_url: str = Form(""),
    stream_url: str = Form(""),
    username: str = Form(""),
    password: str = Form(""),
    clear_auth: str = Form("false"),
    auth_type: Literal["auto", "basic", "digest"] = Form("auto"),
    verify_ssl: str = Form("true"),
    poll_interval_ms: int = Form(250, ge=50, le=600000),
    fps_limit: float = Form(6.0, ge=0.1, le=30.0),
    timeout_ms: int = Form(2500, ge=200, le=60000),
    reconnect_backoff_ms: int = Form(1500, ge=100, le=60000),
):
    global _ipcam_config, _ipcam_store
    if _ipcam_store is None:
        raise HTTPException(status_code=503, detail="ipcam store not ready")
    cid = str(camera_id or "").strip() or "ipcam_1"
    st = str(source_type or "snapshot").strip().lower()
    if st not in {"snapshot", "rtsp"}:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="source_type must be snapshot|rtsp").model_dump(),
        )
    prev: dict = {}
    for c in _ipcam_store["cameras"]:
        if str(c.get("camera_id")) == cid:
            prev = dict(c)
            break
    u_raw = str(username or "").strip()
    p_raw = str(password or "").strip()
    u_val = (prev.get("username") if u_raw == "" else u_raw) or None
    p_val = (prev.get("password") if p_raw == "" else p_raw) or None
    ca_raw = str(clear_auth or "").strip().lower()
    ca_val = ca_raw in {"1", "true", "yes", "on"}
    if ca_val:
        u_val = None
        p_val = None
    at = str(auth_type or "").strip().lower() or "auto"
    if at not in {"auto", "basic", "digest"}:
        at = "auto"
    vs_raw = str(verify_ssl or "").strip().lower()
    vs_val = vs_raw not in {"0", "false", "no", "off"}
    snap_val = str(snapshot_url or "").strip() or None
    stream_val = str(stream_url or "").strip() or None
    if st == "snapshot" and not snap_val:
        derived = _derive_hikvision_snapshot_url({"stream_url": stream_val})
        if derived:
            snap_val = derived
    new_cfg = {
        "camera_id": cid,
        "camera_name": str(camera_name or "").strip() or None,
        "source_type": st,
        "snapshot_url": snap_val,
        "stream_url": stream_val,
        "username": u_val,
        "password": p_val,
        "auth_type": at,
        "verify_ssl": bool(vs_val),
        "poll_interval_ms": int(poll_interval_ms),
        "fps_limit": float(fps_limit),
        "timeout_ms": int(timeout_ms),
        "reconnect_backoff_ms": int(reconnect_backoff_ms),
    }
    merged = False
    for i, c in enumerate(_ipcam_store["cameras"]):
        if str(c.get("camera_id")) == cid:
            _ipcam_store["cameras"][i] = new_cfg
            merged = True
            break
    if not merged:
        _ipcam_store["cameras"].append(new_cfg)
    _ipcam_store["active_camera_id"] = cid
    _persist_ipcam_store()
    _sync_ipcam_runtime_from_store()
    _release_ipcam_rtsp_cap()
    cfg = dict(_ipcam_config or new_cfg)
    cfg["password"] = None
    return IPCamConfigV1(**cfg)


@app.get("/v1/ipcam/cameras", response_model=IPCamCameraListResponseV1)
def ipcam_list_cameras_v1():
    return _ipcam_cameras_list_response()


@app.post("/v1/ipcam/cameras/select", response_model=IPCamCameraListResponseV1)
def ipcam_cameras_select_v1(camera_id: str = Form(...)):
    global _ipcam_store
    if _ipcam_store is None:
        raise HTTPException(status_code=503, detail="ipcam store not ready")
    cid = str(camera_id or "").strip()
    if not cid:
        raise HTTPException(status_code=400, detail="camera_id is required")
    if not any(str(c.get("camera_id")) == cid for c in _ipcam_store["cameras"]):
        raise HTTPException(status_code=400, detail="camera_id not found")
    _ipcam_stop_collect_pipeline()
    _ipcam_store["active_camera_id"] = cid
    _persist_ipcam_store()
    _sync_ipcam_runtime_from_store()
    _release_ipcam_rtsp_cap()
    return _ipcam_cameras_list_response()


@app.post("/v1/ipcam/cameras/add", response_model=IPCamCameraListResponseV1)
def ipcam_cameras_add_v1(
    camera_id: str = Form(""),
    camera_name: str = Form("Новая камера"),
    clone_active: str = Form("false"),
):
    global _ipcam_store
    if _ipcam_store is None or _ipcam_config is None:
        raise HTTPException(status_code=503, detail="ipcam store not ready")
    do_clone = str(clone_active or "").strip().lower() in {"1", "true", "yes", "on"}
    nid = str(camera_id or "").strip()
    if not nid:
        nid = f"ipcam_{uuid4().hex[:10]}"
    while any(str(c.get("camera_id")) == nid for c in _ipcam_store["cameras"]):
        nid = f"ipcam_{uuid4().hex[:10]}"
    if do_clone:
        base = dict(_ipcam_config)
        base["camera_id"] = nid
        base["camera_name"] = str(camera_name or "").strip() or base.get("camera_name") or "IP Camera"
    else:
        base = _sanitize_ipcam_camera_dict(
            {
                "camera_id": nid,
                "camera_name": str(camera_name or "").strip() or "Новая камера",
                "source_type": "snapshot",
                "snapshot_url": None,
                "stream_url": None,
                "username": None,
                "password": None,
                "auth_type": "auto",
                "verify_ssl": True,
                "poll_interval_ms": 250,
                "fps_limit": 6.0,
                "timeout_ms": 2500,
                "reconnect_backoff_ms": 1500,
            }
        )
    _ipcam_stop_collect_pipeline()
    _ipcam_store["cameras"].append(base)
    _ipcam_store["active_camera_id"] = base["camera_id"]
    _persist_ipcam_store()
    _sync_ipcam_runtime_from_store()
    _release_ipcam_rtsp_cap()
    return _ipcam_cameras_list_response()


@app.delete("/v1/ipcam/cameras/{camera_id}", response_model=IPCamCameraListResponseV1)
def ipcam_cameras_delete_v1(camera_id: str):
    global _ipcam_store
    if _ipcam_store is None:
        raise HTTPException(status_code=503, detail="ipcam store not ready")
    cid = str(camera_id or "").strip()
    if not cid:
        raise HTTPException(status_code=400, detail="camera_id is required")
    cams = [c for c in _ipcam_store["cameras"] if str(c.get("camera_id")) != cid]
    if len(cams) == len(_ipcam_store["cameras"]):
        raise HTTPException(status_code=404, detail="camera_id not found")
    if not cams:
        raise HTTPException(status_code=400, detail="cannot delete the last camera")
    _ipcam_stop_collect_pipeline()
    _ipcam_store["cameras"] = cams
    if str(_ipcam_store.get("active_camera_id")) == cid:
        _ipcam_store["active_camera_id"] = str(cams[0].get("camera_id"))
    _persist_ipcam_store()
    _sync_ipcam_runtime_from_store()
    _release_ipcam_rtsp_cap()
    return _ipcam_cameras_list_response()


@app.get("/v1/ipcam/status", response_model=IPCamStatusV1)
def ipcam_status_v1(store: Annotated[CandidateStore, Depends(get_candidates)]):
    if _ipcam_config is None or _ipcam_state is None:
        raise HTTPException(status_code=503, detail="ipcam not ready")
    sess = None
    if _ipcam_session is not None:
        sess = IPCamSessionV1(**_ipcam_session)
    recent_candidates: list[str] = []
    recent_samples: list[CandidateSampleV1] = []
    key = f"{_ipcam_config.get('camera_id')}|ip_camera"
    raw = state.collect_session_stats.get(key) or {}
    rc = raw.get("recent_candidates")
    if isinstance(rc, list):
        recent_candidates = [str(x) for x in rc[-12:]]
    rs = raw.get("recent_samples")
    if isinstance(rs, list):
        out: list[CandidateSampleV1] = []
        for x in rs[-40:]:
            if isinstance(x, CandidateSampleV1):
                out.append(x)
            elif isinstance(x, dict):
                try:
                    out.append(CandidateSampleV1(**x))
                except Exception:
                    continue
        recent_samples = out[-20:]
    return IPCamStatusV1(
        connection_state=str(_ipcam_state.get("connection_state") or "disconnected"),
        last_frame_at=_ipcam_state.get("last_frame_at"),
        last_error=_ipcam_state.get("last_error"),
        frames_received=int(_ipcam_state.get("frames_received") or 0),
        frames_failed=int(_ipcam_state.get("frames_failed") or 0),
        frames_processed=int(_ipcam_state.get("frames_processed") or 0),
        last_processed_at=_ipcam_state.get("last_processed_at"),
        last_processing_ms=_ipcam_state.get("last_processing_ms"),
        config=IPCamConfigV1(**{**_ipcam_config, "password": None}),
        session=sess,
        recent_candidates=recent_candidates,
        recent_samples=recent_samples,
    )


@app.get("/v1/ipcam/frame.jpg")
def ipcam_frame_jpg_v1():
    if _ipcam_last_frame_jpg is None:
        raise HTTPException(status_code=404, detail="no frame")
    return Response(
        content=_ipcam_last_frame_jpg,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/v1/ipcam/live_overlay.json", response_model=LiveOverlayFrameV1)
def ipcam_live_overlay_v1():
    """Bbox и подписи с последнего кадра collect (имя/фамилия после разметки в People)."""
    with state.ipcam_overlay_lock:
        raw = state.ipcam_live_overlay
    if raw is None:
        return LiveOverlayFrameV1()
    return LiveOverlayFrameV1.model_validate(raw)


@app.post("/v1/ipcam/test_snapshot", response_model=IPCamStatusV1)
def ipcam_test_snapshot_v1(store: Annotated[CandidateStore, Depends(get_candidates)]):
    global _ipcam_last_frame_jpg
    if _ipcam_config is None or _ipcam_state is None:
        raise HTTPException(status_code=503, detail="ipcam not ready")
    img, err = _grab_snapshot(_ipcam_config)
    if img is None:
        _ipcam_state["frames_failed"] = int(_ipcam_state.get("frames_failed") or 0) + 1
        _ipcam_state["last_error"] = err
        _ipcam_state["connection_state"] = "reconnecting" if bool(_ipcam_state.get("had_success")) else "disconnected"
        return ipcam_status_v1(store)
    ts = iso_now()
    _ipcam_state["frames_received"] = int(_ipcam_state.get("frames_received") or 0) + 1
    _ipcam_state["had_success"] = True
    _ipcam_state["last_frame_at"] = ts
    _ipcam_state["last_error"] = None
    _ipcam_state["connection_state"] = "connected"
    jpg = _encode_ipcam_jpeg(img)
    if jpg:
        _ipcam_last_frame_jpg = jpg
    return ipcam_status_v1(store)


def _ipcam_update_session_from_collect(stats: CollectStatsV1, *, timestamp: str) -> None:
    global _ipcam_session
    if _ipcam_session is None:
        return
    _ipcam_session["saved_total"] = int(stats.saved)
    _ipcam_session["rejected_quality"] = int(stats.rejected_quality)
    _ipcam_session["rejected_duplicate"] = int(stats.rejected_duplicate)
    _ipcam_session["new_candidates"] = int(stats.new_candidates_session)
    _ipcam_session["status"] = "running"
    _ipcam_session["stopped_at"] = None
    _ipcam_session["_last_updated_at"] = str(timestamp)


@app.post("/v1/ipcam/session/start", response_model=IPCamSessionV1)
def ipcam_session_start_v1():
    global _ipcam_running, _ipcam_session
    if _ipcam_config is None or _ipcam_state is None:
        raise HTTPException(status_code=503, detail="ipcam not ready")
    if _ipcam_running and _ipcam_session is not None:
        return IPCamSessionV1(**_ipcam_session)
    sid = f"ipcs_{uuid4().hex}"
    ts = iso_now()
    _ipcam_session = {
        "session_id": sid,
        "camera_id": str(_ipcam_config.get("camera_id") or "ipcam_1"),
        "source_type": "ip_camera",
        "started_at": ts,
        "stopped_at": None,
        "status": "running",
        "new_candidates": 0,
        "saved_total": 0,
        "rejected_quality": 0,
        "rejected_duplicate": 0,
    }
    key = f"{_ipcam_config.get('camera_id')}|ip_camera"
    state.collect_session_stats[key] = {
        "saved": 0,
        "rejected_quality": 0,
        "rejected_duplicate": 0,
        "new_candidates_session": 0,
        "seen_candidates": set(),
        "recent_candidates": [],
        "recent_samples": [],
    }
    _ipcam_state["frames_received"] = 0
    _ipcam_state["frames_failed"] = 0
    _ipcam_state["frames_processed"] = 0
    _ipcam_state["last_processed_at"] = None
    _ipcam_state["last_processing_ms"] = None
    _drain_ipcam_collect_queue()
    _ipcam_running = True
    return IPCamSessionV1(**_ipcam_session)


@app.post("/v1/ipcam/session/stop", response_model=IPCamSessionV1)
def ipcam_session_stop_v1():
    global _ipcam_running, _ipcam_session
    if _ipcam_session is None:
        raise HTTPException(status_code=400, detail="session not started")
    _ipcam_running = False
    _drain_ipcam_collect_queue()
    _ipcam_session["status"] = "stopped"
    _ipcam_session["stopped_at"] = iso_now()
    return IPCamSessionV1(**_ipcam_session)


