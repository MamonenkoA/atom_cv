from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4
import time

import numpy as np
import cv2
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from app.candidates import CandidateStore
from app.engine import VisionEngine, decode_image_upload, load_engine, write_temp_video
from app.identity import Embedder, IdentityStore, crop_from_bbox_norm, crop_largest_person
from app.observe import PresenceManager, TrackManager, new_observation_id, now_ms
from app.schemas import (
    AssignUnknownResponseV1,
    CandidateDetailResponseV1,
    CandidateLabelV1,
    CandidateListResponseV1,
    CandidateSampleV1,
    CandidateV1,
    CountResponseV1,
    CollectDetectionV1,
    CollectFrameResponseV1,
    CollectStatsV1,
    DeleteUnknownResponseV1,
    DemoInfoV1,
    EnrollResponseV1,
    ErrorResponseV1,
    ExportResponseV1,
    ExportRowV1,
    IdentifyItemV1,
    IdentifyResponseV1,
    InferenceResponseV1,
    IPCamConfigV1,
    IPCamSessionV1,
    IPCamStatusV1,
    LineNorm,
    ObservationPersonV1,
    ObservationV1,
    ObserveResponseV1,
    PeopleListResponseV1,
    PersonV1,
    PresenceEventV1,
    UnknownProfileV1,
    UnknownListResponseV1,
    UnknownSamplesResponseV1,
    UnknownSampleV1,
    UnknownV1,
)
from app.unknowns import UnknownStore

_engine: VisionEngine | None = None
_store: IdentityStore | None = None
_embedder: Embedder | None = None
_unknowns: UnknownStore | None = None
_candidates: CandidateStore | None = None
_track_managers: dict[str, TrackManager] = {}
_presence_manager: PresenceManager | None = None
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_IPCAM_CONFIG_PATH = _DATA_DIR / "ipcam_config.json"
_collect_track_to_candidate: dict[str, dict[int, str]] = {}
_collect_session_stats: dict[str, dict] = {}
_collect_recent_thumb: dict[str, np.ndarray] = {}

_ipcam_config: dict | None = None
_ipcam_state: dict | None = None
_ipcam_session: dict | None = None
_ipcam_running: bool = False
_ipcam_last_frame_jpg: bytes | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _embedder, _engine, _store, _unknowns, _presence_manager, _candidates, _ipcam_config, _ipcam_state, _ipcam_session, _ipcam_running, _ipcam_last_frame_jpg
    _engine = load_engine()
    _embedder = Embedder()
    _store = IdentityStore(_DATA_DIR / "people_db.npz")
    _unknowns = UnknownStore(_DATA_DIR / "unknowns_db.npz")
    _presence_manager = PresenceManager()
    _candidates = CandidateStore(_DATA_DIR / "candidates_db.npz")
    _ipcam_config = {
        "camera_id": "ipcam_1",
        "camera_name": "IP Camera",
        "source_type": "snapshot",
        "snapshot_url": os.environ.get("IPCAM_SNAPSHOT_URL", "").strip() or None,
        "stream_url": os.environ.get("IPCAM_STREAM_URL", "").strip() or None,
        "username": os.environ.get("IPCAM_USER", "").strip() or None,
        "password": os.environ.get("IPCAM_PASS", "").strip() or None,
        "poll_interval_ms": int(os.environ.get("IPCAM_POLL_INTERVAL_MS", "1000")),
        "fps_limit": float(os.environ.get("IPCAM_FPS_LIMIT", "2.0")),
        "timeout_ms": int(os.environ.get("IPCAM_TIMEOUT_MS", "2500")),
        "reconnect_backoff_ms": int(os.environ.get("IPCAM_RECONNECT_BACKOFF_MS", "1500")),
    }
    cfg_disk = _load_ipcam_config_from_disk()
    if isinstance(cfg_disk, dict) and cfg_disk:
        _ipcam_config.update(cfg_disk)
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
    yield
    _engine = None
    _embedder = None
    _store = None
    _unknowns = None
    _presence_manager = None
    _candidates = None
    _ipcam_config = None
    _ipcam_state = None
    _ipcam_session = None
    _ipcam_running = False
    _ipcam_last_frame_jpg = None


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


@app.on_event("startup")
def _start_ipcam_thread():
    import threading

    def loop():
        global _ipcam_running, _ipcam_last_frame_jpg
        last_ok_ms = 0
        while True:
            try:
                if _ipcam_running and _ipcam_config is not None and _ipcam_state is not None:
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

                    if _engine is not None and _embedder is not None and _candidates is not None:
                        t0 = time.time()
                        try:
                            _, _, stats, jpg = _collect_process_frame(
                                img,
                                engine=_engine,
                                embedder=_embedder,
                                candidates=_candidates,
                                camera_id=str(_ipcam_config.get("camera_id") or "ipcam_1"),
                                source_id="ip_camera",
                                zone_id=None,
                                timestamp=ts,
                                min_similarity=0.88,
                                track_min_similarity=0.84,
                                match_mode="best",
                                max_samples_per_candidate=30,
                                min_sample_interval_ms=900,
                                min_person_height_px=120,
                                min_person_area_ratio=0.02,
                                min_face_size_px=70,
                                min_sharpness=60.0,
                                min_det_conf=0.35,
                                max_overlap_iou=0.35,
                                thumb_sim_threshold=0.985,
                                now_override_ms=None,
                            )
                            dt_ms = float(max(0.0, (time.time() - t0) * 1000.0))
                            _ipcam_state["frames_processed"] = int(_ipcam_state.get("frames_processed") or 0) + 1
                            _ipcam_state["last_processed_at"] = ts
                            _ipcam_state["last_processing_ms"] = dt_ms
                            _ipcam_update_session_from_collect(stats, timestamp=ts)
                            if jpg is not None:
                                _ipcam_last_frame_jpg = jpg
                        except Exception as e:
                            _ipcam_state["last_error"] = str(e)
                    now_ms_local = int(time.time() * 1000)
                    min_interval = max(50, int(_ipcam_config.get("poll_interval_ms") or 1000))
                    fps_lim = float(_ipcam_config.get("fps_limit") or 2.0)
                    fps_interval = int(1000.0 / max(0.1, fps_lim))
                    wait_ms = max(min_interval, fps_interval)
                    sleep_s = max(0.05, (wait_ms) / 1000.0)
                    if last_ok_ms > 0 and now_ms_local - last_ok_ms < wait_ms:
                        sleep_s = max(0.05, float(wait_ms - (now_ms_local - last_ok_ms)) / 1000.0)
                    last_ok_ms = int(time.time() * 1000)
                    time.sleep(sleep_s)
                else:
                    time.sleep(0.25)
            except Exception as e:
                if _ipcam_state is not None:
                    _ipcam_state["connection_state"] = "disconnected"
                    _ipcam_state["last_error"] = str(e)
                time.sleep(1.0)

    t = threading.Thread(target=loop, name="ipcam-loop", daemon=True)
    t.start()


def get_engine() -> VisionEngine:
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not ready")
    return _engine


def get_store() -> IdentityStore:
    if _store is None:
        raise HTTPException(status_code=503, detail="Identity store not ready")
    return _store


def get_embedder() -> Embedder:
    if _embedder is None:
        raise HTTPException(status_code=503, detail="Embedder not ready")
    return _embedder


def get_unknowns() -> UnknownStore:
    if _unknowns is None:
        raise HTTPException(status_code=503, detail="Unknown store not ready")
    return _unknowns


def get_presence_manager() -> PresenceManager:
    if _presence_manager is None:
        raise HTTPException(status_code=503, detail="Presence manager not ready")
    return _presence_manager


def get_candidates() -> CandidateStore:
    if _candidates is None:
        raise HTTPException(status_code=503, detail="Candidate store not ready")
    return _candidates


def parse_class_filter(raw: str | None) -> list[int] | None:
    """YOLO `classes=...`: comma-separated indices, e.g. `0` for COCO person only."""
    if raw is None or not str(raw).strip():
        return None
    out: list[int] = []
    for part in str(raw).split(","):
        p = part.strip()
        if not p:
            continue
        try:
            v = int(p)
        except ValueError:
            raise ValueError(f"Invalid class_filter token: {p!r}")
        if v < 0 or v > 999:
            raise ValueError(f"class id out of range: {v}")
        out.append(v)
    return out or None


def _is_video_type(content_type: str | None, filename: str | None) -> bool:
    ct = (content_type or "").lower()
    if ct.startswith("video/"):
        return True
    ext = (Path(filename or "").suffix or "").lower()
    return ext in {".mp4", ".avi", ".mov", ".webm", ".mkv", ".m4v"}


def parse_line(raw: str) -> LineNorm:
    parts = [p.strip() for p in (raw or "").split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError("line must have 4 comma-separated normalized floats: x1,y1,x2,y2")
    try:
        x1, y1, x2, y2 = [float(p) for p in parts]
    except ValueError as e:
        raise ValueError("line contains non-float values") from e
    return LineNorm(x1=x1, y1=y1, x2=x2, y2=y2)


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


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


def _save_ipcam_config_to_disk(cfg: dict) -> None:
    try:
        _IPCAM_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        _IPCAM_CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        return


def _build_snapshot_url(cfg: dict) -> str | None:
    url = str(cfg.get("snapshot_url") or "").strip()
    if url:
        return url
    su = str(cfg.get("stream_url") or "").strip()
    if not su:
        return None
    if su.startswith("http://") or su.startswith("https://"):
        return su
    return None


def _grab_snapshot(cfg: dict) -> tuple[np.ndarray | None, str | None]:
    url = _build_snapshot_url(cfg)
    if not url:
        return None, "snapshot_url is not configured"
    timeout_ms = int(cfg.get("timeout_ms") or 2500)
    user = str(cfg.get("username") or "").strip() or None
    pw = str(cfg.get("password") or "").strip() or None
    try:
        import requests
    except Exception:
        return None, "requests is not available"
    try:
        auth = (user, pw) if user and pw else None
        r = requests.get(url, timeout=max(0.2, timeout_ms / 1000.0), auth=auth)
        if not r.ok:
            return None, f"snapshot HTTP {r.status_code}"
        raw = bytes(r.content)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or getattr(img, "size", 0) == 0:
            return None, "snapshot decode failed"
        return img, None
    except Exception as e:
        return None, str(e)


def parse_meta(raw: str) -> dict | None:
    s = str(raw or "").strip()
    if not s:
        return None
    v = json.loads(s)
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError("meta must be a JSON object")
    return v


def parse_tags(raw: str) -> list[str]:
    s = str(raw or "").strip()
    if not s:
        return []
    if s.startswith("["):
        v = json.loads(s)
        if not isinstance(v, list):
            raise ValueError("tags must be a JSON list or comma-separated string")
        out: list[str] = []
        for x in v:
            t = str(x or "").strip()
            if t:
                out.append(t)
        return out
    return [t.strip() for t in s.split(",") if t.strip()]


def _yolo_boxes_to_items(res, frame_index: int, width: int, height: int) -> list[IdentifyItemV1]:
    boxes = res.boxes
    if boxes is None or boxes.xyxy is None:
        return []
    names = res.names if isinstance(res.names, dict) else {}
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy() if boxes.conf is not None else None
    cls = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else None
    ids = boxes.id.cpu().numpy().astype(int) if getattr(boxes, "id", None) is not None and boxes.id is not None else None

    out: list[IdentifyItemV1] = []
    for i, (x1, y1, x2, y2) in enumerate(xyxy):
        class_id = int(cls[i]) if cls is not None else -1
        class_name = str(names.get(class_id, f"class_{class_id}"))
        confidence = float(conf[i]) if conf is not None else 0.0
        track_id = int(ids[i]) if ids is not None else None
        x1i = int(max(0, min(width - 1, round(float(x1)))))
        y1i = int(max(0, min(height - 1, round(float(y1)))))
        x2i = int(max(1, min(width, round(float(x2)))))
        y2i = int(max(1, min(height, round(float(y2)))))
        out.append(
            IdentifyItemV1(
                frame_index=frame_index,
                track_id=track_id,
                class_id=class_id,
                class_name=class_name,
                confidence=max(0.0, min(1.0, confidence)),
                bbox=[x1i, y1i, x2i, y2i],
                face_bbox=None,
                bbox_norm={
                    "x1": max(0.0, min(1.0, float(x1) / width)),
                    "y1": max(0.0, min(1.0, float(y1) / height)),
                    "x2": max(0.0, min(1.0, float(x2) / width)),
                    "y2": max(0.0, min(1.0, float(y2) / height)),
                },
                matched=False,
                is_known=None,
                match_score=None,
                threshold_used=None,
                job_id=None,
                camera_id=None,
                zone_id=None,
                source_id=None,
                timestamp=None,
                meta=None,
            )
        )
    return out


def parse_context(
    *,
    job_id: str,
    camera_id: str,
    zone_id: str,
    source_id: str,
    timestamp: str,
    meta: str,
) -> tuple[str, str | None, str, str | None, str | None, dict | None]:
    meta_obj = parse_meta(meta)
    ts = str(timestamp or "").strip() or iso_now()
    ctx_job_id = str(job_id or "").strip() or None
    ctx_camera_id = str(camera_id or "").strip() or "unknown"
    ctx_zone_id = str(zone_id or "").strip() or None
    ctx_source_id = str(source_id or "").strip() or None
    return ts, ctx_job_id, ctx_camera_id, ctx_zone_id, ctx_source_id, meta_obj


def get_track_manager(camera_id: str, source_id: str | None, zone_id: str | None) -> TrackManager:
    key = f"{camera_id}|{source_id or ''}|{zone_id or ''}"
    mgr = _track_managers.get(key)
    if mgr is None:
        mgr = TrackManager()
        _track_managers[key] = mgr
    return mgr


_face_cascade: cv2.CascadeClassifier | None = None


def _get_face_cascade() -> cv2.CascadeClassifier:
    global _face_cascade
    if _face_cascade is not None:
        return _face_cascade
    path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    cas = cv2.CascadeClassifier(path)
    _face_cascade = cas
    return cas


def _detect_largest_face(person_bgr: np.ndarray) -> tuple[list[int] | None, np.ndarray | None, float | None]:
    if person_bgr is None or getattr(person_bgr, "size", 0) == 0:
        return None, None, None
    h, w = person_bgr.shape[:2]
    if h < 40 or w < 40:
        return None, None, None
    gray = cv2.cvtColor(person_bgr, cv2.COLOR_BGR2GRAY)
    faces = _get_face_cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if faces is None or len(faces) == 0:
        return None, None, None
    best = None
    best_area = -1
    for (x, y, fw, fh) in faces:
        area = int(fw) * int(fh)
        if area > best_area:
            best_area = area
            best = (int(x), int(y), int(fw), int(fh))
    if best is None:
        return None, None, None
    x, y, fw, fh = best
    x1 = int(max(0, min(w - 1, x)))
    y1 = int(max(0, min(h - 1, y)))
    x2 = int(max(1, min(w, x + fw)))
    y2 = int(max(1, min(h, y + fh)))
    face = person_bgr[y1:y2, x1:x2].copy()
    score = float((x2 - x1) * (y2 - y1)) / float(max(1, w * h))
    return [x1, y1, x2, y2], face, score


def _laplacian_var(bgr: np.ndarray) -> float | None:
    if bgr is None or getattr(bgr, "size", 0) == 0:
        return None
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    v = cv2.Laplacian(g, cv2.CV_64F).var()
    return float(v)


def _quality_score(
    *,
    det_conf: float,
    frame_w: int,
    frame_h: int,
    person_bbox: list[int],
    face_bbox_in_person: list[int] | None,
    face_score: float | None,
    sharpness: float | None,
) -> float:
    x1, y1, x2, y2 = [int(v) for v in person_bbox]
    area = float(max(1, (x2 - x1) * (y2 - y1)))
    frame_area = float(max(1, frame_w * frame_h))
    size_ratio = area / frame_area
    fs = float(face_score) if face_score is not None else 0.0
    sh = float(sharpness) if sharpness is not None else 0.0
    sh_norm = min(1.0, max(0.0, (sh - 30.0) / 170.0))
    conf = min(1.0, max(0.0, float(det_conf)))
    bonus_face = 0.15 if face_bbox_in_person is not None else 0.0
    return (0.35 * conf) + (0.25 * min(1.0, size_ratio * 6.0)) + (0.25 * fs * 4.0) + (0.15 * sh_norm) + bonus_face


def _thumb_vec(bgr: np.ndarray, *, size: int = 16) -> np.ndarray | None:
    if bgr is None or getattr(bgr, "size", 0) == 0:
        return None
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (int(size), int(size)), interpolation=cv2.INTER_AREA)
    v = small.astype(np.float32).reshape(-1)
    n = float(np.linalg.norm(v) + 1e-8)
    return v / n


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    av = np.asarray(a, dtype=np.float32).reshape(-1)
    bv = np.asarray(b, dtype=np.float32).reshape(-1)
    return float(np.dot(av, bv) / (float(np.linalg.norm(av) + 1e-8) * float(np.linalg.norm(bv) + 1e-8)))


def _bbox_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = [int(x) for x in a]
    bx1, by1, bx2, by2 = [int(x) for x in b]
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return float(inter) / float(max(1, union))


def _collect_process_frame(
    img: np.ndarray,
    *,
    engine: VisionEngine,
    embedder: Embedder,
    candidates: CandidateStore,
    camera_id: str,
    source_id: str | None,
    zone_id: str | None,
    timestamp: str,
    min_similarity: float,
    track_min_similarity: float,
    match_mode: str,
    max_samples_per_candidate: int,
    min_sample_interval_ms: int,
    min_person_height_px: int,
    min_person_area_ratio: float,
    min_face_size_px: int,
    min_sharpness: float,
    min_det_conf: float,
    max_overlap_iou: float,
    thumb_sim_threshold: float,
    now_override_ms: int | None = None,
) -> tuple[list[CollectDetectionV1], list[CandidateSampleV1], CollectStatsV1, bytes | None]:
    h, w = img.shape[:2]
    res = engine.model.predict(img, classes=[0], verbose=False)[0]
    items = _yolo_boxes_to_items(res, frame_index=0, width=w, height=h)
    dets = [it.model_dump() for it in items]
    mgr = get_track_manager(camera_id, source_id, zone_id)
    now = int(now_override_ms) if now_override_ms is not None else now_ms()
    mgr.assign_tracks(dets, now)

    track_key = f"{camera_id}|{source_id or ''}"
    track_map = _collect_track_to_candidate.setdefault(track_key, {})
    sess = _collect_session_stats.setdefault(
        track_key,
        {
            "saved": 0,
            "rejected_quality": 0,
            "rejected_duplicate": 0,
            "new_candidates_session": 0,
            "seen_candidates": set(),
            "recent_candidates": [],
            "recent_samples": [],
        },
    )

    detections: list[CollectDetectionV1] = []
    saved_models: list[CandidateSampleV1] = []

    bboxes_for_overlap: list[list[int]] = []
    for d in dets:
        conf = float(d.get("confidence") or 0.0)
        bbox = d.get("bbox")
        if conf < float(min_det_conf):
            continue
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        bboxes_for_overlap.append([int(v) for v in bbox])

    def sim_to_candidate(emb_vec: np.ndarray, rec) -> float:
        mat = np.asarray(rec.embeddings, dtype=np.float32)
        mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
        e = np.asarray(emb_vec, dtype=np.float32)
        e = e / (float(np.linalg.norm(e) + 1e-8))
        sims = mat @ e
        if str(match_mode).strip().lower() == "mean":
            return float(np.mean(sims))
        return float(np.max(sims))

    for it, d in zip(items, dets, strict=False):
        conf = float(d.get("confidence") or 0.0)
        if conf < float(min_det_conf):
            sess["rejected_quality"] += 1
            continue
        bbox = d.get("bbox") or it.bbox
        if not isinstance(bbox, list) or len(bbox) != 4:
            sess["rejected_quality"] += 1
            continue
        bbox = [int(v) for v in bbox]
        pw = int(bbox[2] - bbox[0])
        ph = int(bbox[3] - bbox[1])
        if int(min_person_height_px) > 0 and ph < int(min_person_height_px):
            sess["rejected_quality"] += 1
            continue
        area_ratio = float(max(1, pw * ph)) / float(max(1, w * h))
        if float(min_person_area_ratio) > 0.0 and area_ratio < float(min_person_area_ratio):
            sess["rejected_quality"] += 1
            continue
        if float(max_overlap_iou) > 0.0:
            max_iou = 0.0
            for b2 in bboxes_for_overlap:
                if b2 == bbox:
                    continue
                max_iou = max(max_iou, _bbox_iou(bbox, b2))
            if max_iou > float(max_overlap_iou):
                sess["rejected_quality"] += 1
                continue

        person_crop = crop_from_bbox_norm(img, d.get("bbox_norm") or {})
        if person_crop is None or getattr(person_crop, "size", 0) == 0:
            sess["rejected_quality"] += 1
            continue

        face_bbox_p, face_crop, face_score = _detect_largest_face(person_crop)
        if face_bbox_p is not None:
            fw = int(face_bbox_p[2] - face_bbox_p[0])
            fh = int(face_bbox_p[3] - face_bbox_p[1])
            if int(min_face_size_px) > 0 and (fw < int(min_face_size_px) or fh < int(min_face_size_px)):
                face_bbox_p = None
                face_crop = None
                face_score = None

        sharp = _laplacian_var(face_crop if face_crop is not None else person_crop)
        if sharp is not None and float(sharp) < float(min_sharpness):
            sess["rejected_quality"] += 1
            continue

        emb_crop = face_crop if face_crop is not None else person_crop
        emb_vec = embedder.embed_bgr(emb_crop)

        tid = d.get("track_id")
        prev_cid = track_map.get(int(tid)) if tid is not None else None
        chosen_id = None
        sim = None

        if prev_cid:
            prev = candidates.get(prev_cid)
            if prev is not None and str(prev.status) not in {"merged", "rejected"}:
                s0 = sim_to_candidate(emb_vec, prev)
                if s0 >= float(track_min_similarity):
                    chosen_id = prev.candidate_id
                    sim = float(s0)

        if chosen_id is None:
            best, best_sim = candidates.match(emb_vec, min_similarity=float(min_similarity), mode=str(match_mode))
            if best is not None:
                chosen_id = best.candidate_id
                sim = float(best_sim) if best_sim is not None else None

        created = False
        if chosen_id is None:
            chosen, sim, created = candidates.match_or_create(
                emb_vec,
                min_similarity=1.01,
                timestamp=timestamp,
                camera_id=camera_id,
                mode=str(match_mode),
            )
            chosen_id = chosen.candidate_id
        else:
            upd = candidates.add_embedding(
                chosen_id,
                emb_vec,
                timestamp=timestamp,
                camera_id=camera_id,
                match_score=sim,
            )
            if upd is None:
                chosen, sim, created = candidates.match_or_create(
                    emb_vec,
                    min_similarity=1.01,
                    timestamp=timestamp,
                    camera_id=camera_id,
                    mode=str(match_mode),
                )
                chosen_id = chosen.candidate_id
            else:
                chosen = upd

        if created:
            seen = sess.get("seen_candidates")
            if isinstance(seen, set):
                if chosen_id not in seen:
                    seen.add(chosen_id)
                    sess["new_candidates_session"] += 1
                    recent = sess.get("recent_candidates")
                    if isinstance(recent, list):
                        recent.append(chosen_id)
                        while len(recent) > 12:
                            recent.pop(0)

        if tid is not None:
            track_map[int(tid)] = str(chosen_id)

        score = _quality_score(
            det_conf=conf,
            frame_w=w,
            frame_h=h,
            person_bbox=bbox,
            face_bbox_in_person=face_bbox_p,
            face_score=face_score,
            sharpness=sharp,
        )

        thumb = _thumb_vec(person_crop)
        last_thumb = _collect_recent_thumb.get(str(chosen_id)) if thumb is not None else None
        if thumb is not None and last_thumb is not None and _cos_sim(thumb, last_thumb) >= float(thumb_sim_threshold):
            sess["rejected_duplicate"] += 1
            detections.append(
                CollectDetectionV1(
                    bbox=bbox,
                    face_bbox=None,
                    candidate_id=str(chosen_id),
                    similarity=float(sim) if sim is not None else None,
                    saved_sample_id=None,
                )
            )
            continue

        saved = candidates.try_add_sample(
            str(chosen_id),
            timestamp=timestamp,
            camera_id=camera_id,
            now_ms=int(now),
            person_bgr=person_crop,
            face_bgr=face_crop,
            score=float(score),
            face_score=face_score,
            sharpness=sharp,
            max_samples=int(max_samples_per_candidate),
            min_interval_ms=int(min_sample_interval_ms),
            embedding=emb_vec,
        )
        if saved is not None and thumb is not None:
            _collect_recent_thumb[str(chosen_id)] = thumb

        face_bbox_abs = None
        if face_bbox_p is not None:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            fx1, fy1, fx2, fy2 = [int(v) for v in face_bbox_p]
            face_bbox_abs = [x1 + fx1, y1 + fy1, x1 + fx2, y1 + fy2]

        detections.append(
            CollectDetectionV1(
                bbox=bbox,
                face_bbox=face_bbox_abs,
                candidate_id=str(chosen_id),
                similarity=float(sim) if sim is not None else None,
                saved_sample_id=(saved.sample_id if saved is not None else None),
            )
        )
        if saved is not None:
            sess["saved"] += 1
            saved_models.append(
                CandidateSampleV1(
                    sample_id=saved.sample_id,
                    candidate_id=saved.candidate_id,
                    timestamp=saved.timestamp,
                    camera_id=saved.camera_id,
                    person_url=f"/v1/candidates/samples/{saved.sample_id}?kind=person",
                    face_url=(f"/v1/candidates/samples/{saved.sample_id}?kind=face" if saved.face_rel_path else None),
                    score=float(saved.score),
                    face_score=saved.face_score,
                    sharpness=saved.sharpness,
                )
            )
            rs = sess.get("recent_samples")
            if isinstance(rs, list):
                rs.append(saved_models[-1])
                while len(rs) > 40:
                    rs.pop(0)

    recent = sess.get("recent_candidates")
    recent_out = list(recent) if isinstance(recent, list) else []
    stats = CollectStatsV1(
        saved=int(sess.get("saved", 0)),
        rejected_quality=int(sess.get("rejected_quality", 0)),
        rejected_duplicate=int(sess.get("rejected_duplicate", 0)),
        new_candidates_session=int(sess.get("new_candidates_session", 0)),
        recent_candidates=[str(x) for x in recent_out[-12:]],
    )

    last_jpg = None
    try:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            last_jpg = bytes(buf)
    except Exception:
        last_jpg = None
    return detections, saved_models, stats, last_jpg


def fill_identity_fields(
    it: IdentifyItemV1,
    *,
    is_known: bool,
    person_id: str | None,
    unknown_id: str | None,
    profile: UnknownProfileV1 | None,
    label: str,
    match_score: float | None,
    threshold_used: float,
    job_id: str | None,
    camera_id: str,
    zone_id: str | None,
    source_id: str | None,
    timestamp: str,
    meta: dict | None,
) -> None:
    it.is_known = bool(is_known)
    it.matched = bool(is_known)
    it.person_id = person_id if is_known else None
    it.label = label if is_known else "unknown"
    it.match_score = match_score
    it.threshold_used = float(threshold_used)
    it.job_id = job_id
    it.camera_id = camera_id
    it.zone_id = zone_id
    it.source_id = source_id
    it.timestamp = timestamp
    it.meta = meta
    it.person = ObservationPersonV1(
        person_id=it.person_id,
        unknown_id=unknown_id if not is_known else None,
        label=it.label or "unknown",
        is_known=bool(it.is_known),
        match_score=it.match_score,
        threshold_used=float(threshold_used),
        profile=profile if not is_known else None,
    )


def build_observations(
    items: list[IdentifyItemV1],
    *,
    job_id: str | None,
    camera_id: str,
    zone_id: str | None,
    source_id: str | None,
    timestamp: str,
    meta: dict | None,
    emit_interval_ms: int,
) -> list[ObservationV1]:
    mgr = get_track_manager(camera_id, source_id, zone_id)
    now = now_ms()
    dets = [it.model_dump() for it in items]
    needs_assign = any(d.get("track_id") is None for d in dets)
    if needs_assign:
        mgr.assign_tracks(dets, now)
        for i, d in enumerate(dets):
            items[i].track_id = int(d.get("track_id")) if d.get("track_id") is not None else None
    else:
        for d in dets:
            tid = d.get("track_id")
            if tid is None:
                continue
            mgr.upsert_track(int(tid), d.get("bbox_norm") or {}, now)

    observations: list[ObservationV1] = []
    for d in dets:
        tid = d.get("track_id")
        if tid is None:
            continue
        person_dict = d.get("person") or {}
        unknown_id = None
        if isinstance(person_dict, dict):
            unknown_id = person_dict.get("unknown_id")
        identity_key = str(d.get("person_id") or unknown_id or "unknown")
        if int(emit_interval_ms) > 0 and not mgr.should_emit(int(tid), identity_key, now, int(emit_interval_ms)):
            continue

        if person_dict:
            person = ObservationPersonV1(**person_dict)
        else:
            is_known = bool(d.get("is_known")) if d.get("is_known") is not None else bool(d.get("matched"))
            label = str(d.get("label") or ("unknown" if not is_known else "unknown"))
            person = ObservationPersonV1(
                person_id=d.get("person_id") if is_known else None,
                unknown_id=d.get("unknown_id") if not is_known else None,
                label=label,
                is_known=is_known,
                match_score=d.get("match_score") or d.get("similarity"),
                threshold_used=float(d.get("threshold_used") or 0.0),
            )

        obs_meta = meta
        if person.unknown_id and person.profile is not None:
            obs_meta = dict(meta or {})
            atomai = obs_meta.get("atomai")
            if not isinstance(atomai, dict):
                atomai = {}
            atomai = dict(atomai)
            atomai["unknown_profile"] = person.profile.model_dump()
            obs_meta["atomai"] = atomai

        observations.append(
            ObservationV1(
                observation_id=new_observation_id(),
                timestamp=timestamp,
                job_id=job_id,
                camera_id=camera_id,
                zone_id=zone_id,
                source_id=source_id,
                track_id=int(tid),
                frame_index=int(d.get("frame_index") or 0),
                person=person,
                bbox=d.get("bbox"),
                face_bbox=d.get("face_bbox"),
                event_type="seen",
                meta=obs_meta,
            )
        )
        if int(emit_interval_ms) > 0:
            mgr.mark_emitted(int(tid), identity_key, now)
    return observations


def new_presence_event_id() -> str:
    return f"pev_{uuid4().hex}"


def build_presence_events(
    items: list[IdentifyItemV1],
    *,
    job_id: str | None,
    camera_id: str,
    zone_id: str | None,
    source_id: str | None,
    timestamp: str,
    heartbeat_interval_ms: int,
    end_timeout_ms: int,
) -> list[PresenceEventV1]:
    mgr = get_presence_manager()
    now = now_ms()
    out: list[PresenceEventV1] = []
    for it in items:
        p = it.person
        if p is None:
            continue
        identity_key = str(p.person_id or p.unknown_id or "").strip()
        if not identity_key:
            continue
        evs = mgr.on_seen(
            identity_key=identity_key,
            person=p.model_dump(),
            timestamp=timestamp,
            camera_id=camera_id,
            zone_id=zone_id,
            source_id=source_id,
            now=now,
            heartbeat_interval_ms=int(heartbeat_interval_ms),
        )
        for e in evs:
            out.append(
                PresenceEventV1(
                    event_id=new_presence_event_id(),
                    timestamp=str(e.get("timestamp") or timestamp),
                    job_id=job_id,
                    camera_id=str(e.get("camera_id") or camera_id),
                    zone_id=e.get("zone_id"),
                    source_id=e.get("source_id"),
                    session_id=str(e.get("session_id") or ""),
                    person=ObservationPersonV1(**(e.get("person") or {})),
                    event_type=str(e.get("event_type") or "present_heartbeat"),
                    started_at=str(e.get("started_at") or timestamp),
                    last_seen_at=str(e.get("last_seen_at") or timestamp),
                    ended_at=e.get("ended_at"),
                    duration_ms=e.get("duration_ms"),
                    reason=e.get("reason"),
                )
            )
    for e in mgr.sweep(timestamp=timestamp, now=now, end_timeout_ms=int(end_timeout_ms)):
        out.append(
            PresenceEventV1(
                event_id=new_presence_event_id(),
                timestamp=str(e.get("timestamp") or timestamp),
                job_id=job_id,
                camera_id=str(e.get("camera_id") or camera_id),
                zone_id=e.get("zone_id"),
                source_id=e.get("source_id"),
                session_id=str(e.get("session_id") or ""),
                person=ObservationPersonV1(**(e.get("person") or {})),
                event_type=str(e.get("event_type") or "present_ended"),
                started_at=str(e.get("started_at") or timestamp),
                last_seen_at=str(e.get("last_seen_at") or timestamp),
                ended_at=e.get("ended_at"),
                duration_ms=e.get("duration_ms"),
                reason=e.get("reason"),
            )
        )
    return out


@app.get("/health")
def health():
    return {"status": "ok", "service": "vision-cv"}


@app.get("/favicon.ico")
def favicon():
    path = _STATIC_DIR / "assets" / "atomai-favicon.svg"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="favicon missing")
    return FileResponse(path, media_type="image/svg+xml")


@app.get("/demo/webcam")
def webcam_demo_page():
    path = _STATIC_DIR / "demo_webcam.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="webcam demo missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.get("/demo")
def demo_index_page():
    path = _STATIC_DIR / "demo_index.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="demo index missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.get("/demo/people")
def people_demo_page():
    path = _STATIC_DIR / "demo_people.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="people demo missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.get("/demo/identify")
def identify_demo_page():
    path = _STATIC_DIR / "demo_identify.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="identify demo missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.get("/v1/people", response_model=PeopleListResponseV1)
def list_people_v1(store: Annotated[IdentityStore, Depends(get_store)]):
    people = [
        PersonV1(person_id=p.person_id, label=p.label, sample_count=int(p.embeddings.shape[0]))
        for p in store.list_people()
    ]
    return PeopleListResponseV1(people=people)


@app.get("/v1/unknowns", response_model=UnknownListResponseV1)
def list_unknowns_v1(store: Annotated[UnknownStore, Depends(get_unknowns)]):
    unknowns = [
        UnknownV1(
            unknown_id=u.unknown_id,
            sample_count=int(u.embeddings.shape[0]),
            first_seen=u.first_seen,
            last_seen=u.last_seen,
            last_camera_id=u.last_camera_id,
            profile=(
                UnknownProfileV1(note=u.note, tags=list(u.tags), action=u.action)
                if (u.note or u.tags or u.action)
                else None
            ),
        )
        for u in store.list_unknowns()
    ]
    return UnknownListResponseV1(unknowns=unknowns)


@app.post(
    "/v1/unknowns/profile",
    response_model=UnknownV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def set_unknown_profile_v1(
    store: Annotated[UnknownStore, Depends(get_unknowns)],
    unknown_id: str = Form(..., description="Unknown cluster id, e.g. unk_xxx"),
    note: str = Form("", description="Optional note (free text)"),
    tags: str = Form("", description="Tags: comma-separated or JSON list"),
    action: str = Form("", description="Optional action hint, e.g. 'alert'"),
):
    uid = str(unknown_id or "").strip()
    if not uid:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="unknown_id is required").model_dump(),
        )
    try:
        tag_list = parse_tags(tags)
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail=str(e)).model_dump(),
        )
    rec = store.set_profile(uid, note=note, tags=tag_list, action=action)
    if rec is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="unknown_id not found").model_dump(),
        )
    prof = UnknownProfileV1(note=rec.note, tags=list(rec.tags), action=rec.action) if (rec.note or rec.tags or rec.action) else None
    return UnknownV1(
        unknown_id=rec.unknown_id,
        sample_count=int(rec.embeddings.shape[0]),
        first_seen=rec.first_seen,
        last_seen=rec.last_seen,
        last_camera_id=rec.last_camera_id,
        profile=prof,
    )


@app.get("/v1/unknowns/{unknown_id}/samples", response_model=UnknownSamplesResponseV1)
def list_unknown_samples_v1(
    store: Annotated[UnknownStore, Depends(get_unknowns)],
    unknown_id: str,
):
    uid = str(unknown_id or "").strip()
    samples = store.list_samples(uid, limit=18)
    out = [
        UnknownSampleV1(
            sample_id=s.sample_id,
            unknown_id=s.unknown_id,
            timestamp=s.timestamp,
            camera_id=s.camera_id,
            url=f"/v1/unknowns/samples/{s.sample_id}",
        )
        for s in samples
    ]
    return UnknownSamplesResponseV1(unknown_id=uid, samples=out)


@app.get("/v1/unknowns/samples/{sample_id}")
def get_unknown_sample_v1(
    store: Annotated[UnknownStore, Depends(get_unknowns)],
    sample_id: str,
):
    s = store.get_sample(sample_id)
    if s is None:
        raise HTTPException(status_code=404, detail="sample not found")
    p = (_DATA_DIR / Path(s.rel_path)).resolve()
    root = (_DATA_DIR / "unknown_samples").resolve()
    if root not in p.parents:
        raise HTTPException(status_code=404, detail="sample not found")
    if not p.is_file():
        raise HTTPException(status_code=404, detail="sample file missing")
    return FileResponse(p, media_type="image/jpeg")


@app.post(
    "/v1/unknowns/assign",
    response_model=AssignUnknownResponseV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def assign_unknown_v1(
    store: Annotated[IdentityStore, Depends(get_store)],
    unknowns: Annotated[UnknownStore, Depends(get_unknowns)],
    unknown_id: str = Form(..., description="Unknown cluster id, e.g. unk_xxx"),
    person_id: str = Form("", description="Existing person_id to merge into"),
    label: str = Form("", description="If person_id empty, create a new person with this label"),
):
    uid = str(unknown_id or "").strip()
    if not uid:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="unknown_id is required").model_dump(),
        )
    rec = unknowns.pop(uid)
    if rec is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="unknown_id not found").model_dump(),
        )
    pid = str(person_id or "").strip() or None
    lbl = str(label or "").strip() or None
    if pid is None and lbl is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="person_id or label is required").model_dump(),
        )
    embeddings = [e.astype(np.float32) for e in rec.embeddings]
    person = store.enroll_many(embeddings, person_id=pid, label=lbl)
    out = PersonV1(person_id=person.person_id, label=person.label, sample_count=int(person.embeddings.shape[0]))
    return AssignUnknownResponseV1(unknown_id=uid, person=out)


@app.post(
    "/v1/unknowns/forget",
    response_model=DeleteUnknownResponseV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def forget_unknown_v1(
    store: Annotated[UnknownStore, Depends(get_unknowns)],
    unknown_id: str = Form(..., description="Unknown cluster id, e.g. unk_xxx"),
):
    uid = str(unknown_id or "").strip()
    if not uid:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="unknown_id is required").model_dump(),
        )
    deleted = bool(store.delete(uid))
    return DeleteUnknownResponseV1(unknown_id=uid, deleted=deleted)


def _candidate_to_v1(store: CandidateStore, r, *, preview: int = 5) -> CandidateV1:
    samples_all = store.list_samples(r.candidate_id)
    samples_preview = samples_all[: int(max(0, preview))]
    face_count = sum(1 for s in samples_all if s.face_rel_path)
    return CandidateV1(
        candidate_id=r.candidate_id,
        status=str(r.status),
        created_at=r.created_at,
        updated_at=r.updated_at,
        samples_count=len(samples_all),
        face_samples_count=int(face_count),
        person_samples_count=len(samples_all),
        best_face_score=r.best_face_score,
        best_match_score=getattr(r, "best_match_score", None),
        last_match_score=getattr(r, "last_match_score", None),
        last_seen_at=getattr(r, "last_seen_at", None),
        source_camera_id=r.source_camera_id,
        merged_into=r.merged_into,
        label=(
            CandidateLabelV1(first_name=r.first_name, last_name=r.last_name, job_title=r.job_title)
            if (r.first_name or r.last_name or r.job_title)
            else None
        ),
        preview_urls=[f"/v1/candidates/samples/{s.sample_id}?kind=person" for s in samples_preview],
    )


@app.get("/v1/candidates", response_model=CandidateListResponseV1)
def list_candidates_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    include_merged: int = 0,
    limit: int = 200,
    preview: int = 5,
):
    inc = bool(int(include_merged))
    lim = max(1, min(2000, int(limit)))
    prv = max(0, min(12, int(preview)))
    out: list[CandidateV1] = []
    for r in store.list_candidates(include_merged=inc)[:lim]:
        out.append(_candidate_to_v1(store, r, preview=prv))
    return CandidateListResponseV1(candidates=out)


@app.get("/v1/candidates/{candidate_id}", response_model=CandidateDetailResponseV1)
def candidate_detail_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    candidate_id: str,
):
    cid = str(candidate_id or "").strip()
    rec = store.get(cid)
    if rec is None:
        raise HTTPException(status_code=404, detail="candidate not found")
    samples = store.list_samples(cid)
    sample_models = [
        CandidateSampleV1(
            sample_id=s.sample_id,
            candidate_id=s.candidate_id,
            timestamp=s.timestamp,
            camera_id=s.camera_id,
            person_url=f"/v1/candidates/samples/{s.sample_id}?kind=person",
            face_url=(f"/v1/candidates/samples/{s.sample_id}?kind=face" if s.face_rel_path else None),
            score=float(s.score),
            face_score=s.face_score,
            sharpness=s.sharpness,
        )
        for s in samples
    ]
    cand = _candidate_to_v1(store, rec, preview=5)
    return CandidateDetailResponseV1(candidate=cand, best_samples=sample_models[:5], samples=sample_models)


@app.get("/v1/candidates/samples/{sample_id}")
def get_candidate_sample_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    sample_id: str,
    kind: Literal["person", "face"] = "person",
):
    s = store.get_sample(sample_id)
    if s is None:
        raise HTTPException(status_code=404, detail="sample not found")
    rp = s.person_rel_path if kind == "person" else (s.face_rel_path or "")
    if not rp:
        raise HTTPException(status_code=404, detail="sample not found")
    p = (_DATA_DIR / Path(rp)).resolve()
    root = (_DATA_DIR / "collected_people").resolve()
    if root not in p.parents:
        raise HTTPException(status_code=404, detail="sample not found")
    if not p.is_file():
        raise HTTPException(status_code=404, detail="sample file missing")
    return FileResponse(p, media_type="image/webp")


@app.post(
    "/v1/candidates/{candidate_id}/label",
    response_model=CandidateV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def label_candidate_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    candidate_id: str,
    first_name: str = Form("", description="First name"),
    last_name: str = Form("", description="Last name"),
    job_title: str = Form("", description="Job title"),
    updated_at: str = Form("", description="Optional ISO timestamp"),
):
    cid = str(candidate_id or "").strip()
    ts = str(updated_at or "").strip() or iso_now()
    rec = store.set_label(cid, first_name=first_name, last_name=last_name, job_title=job_title, updated_at=ts)
    if rec is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="candidate_id not found").model_dump(),
        )
    return _candidate_to_v1(store, rec, preview=5)


@app.post(
    "/v1/candidates/{candidate_id}/status",
    response_model=CandidateV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def set_candidate_status_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    candidate_id: str,
    status: Literal["unlabeled", "labeled", "rejected"] = Form(...),
    updated_at: str = Form("", description="Optional ISO timestamp"),
):
    cid = str(candidate_id or "").strip()
    ts = str(updated_at or "").strip() or iso_now()
    rec = store.set_status(cid, status=str(status), updated_at=ts)
    if rec is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="candidate_id not found").model_dump(),
        )
    return _candidate_to_v1(store, rec, preview=5)


@app.post(
    "/v1/candidates/merge",
    response_model=CandidateV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def merge_candidates_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    src_candidate_id: str = Form(..., description="Candidate A (source)"),
    dst_candidate_id: str = Form(..., description="Candidate B (destination)"),
    updated_at: str = Form("", description="Optional ISO timestamp"),
):
    ts = str(updated_at or "").strip() or iso_now()
    rec = store.merge(src_candidate_id=src_candidate_id, dst_candidate_id=dst_candidate_id, updated_at=ts)
    if rec is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="merge failed").model_dump(),
        )
    return _candidate_to_v1(store, rec, preview=5)


@app.get("/v1/candidates_export", response_model=ExportResponseV1)
def export_candidates_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    only: Literal["all", "labeled"] = "all",
):
    rows: list[ExportRowV1] = []
    root = (_DATA_DIR / "collected_people").resolve()
    for r in store.list_candidates(include_merged=True):
        st = str(r.status or "").strip().lower() or "unlabeled"
        if only == "labeled" and st != "labeled":
            continue
        folder = (root / r.candidate_id).resolve()
        if root not in folder.parents and folder != root:
            continue
        rows.append(
            ExportRowV1(
                candidate_id=r.candidate_id,
                first_name=r.first_name,
                last_name=r.last_name,
                job_title=r.job_title,
                status=st,
                samples_count=len(store.list_samples(r.candidate_id)),
                folder_path=str(folder),
            )
        )
    return ExportResponseV1(rows=rows)


def _csv_cell(v: str | None) -> str:
    s = "" if v is None else str(v)
    s = s.replace('"', '""')
    return f"\"{s}\""


@app.get("/v1/candidates_export.csv")
def export_candidates_csv_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    only: Literal["all", "labeled"] = "all",
):
    root = (_DATA_DIR / "collected_people").resolve()
    lines = ["candidate_id,first_name,last_name,job_title,status,samples_count,folder_path"]
    for r in store.list_candidates(include_merged=True):
        st = str(r.status or "").strip().lower() or "unlabeled"
        if only == "labeled" and st != "labeled":
            continue
        folder = (root / r.candidate_id).resolve()
        if root not in folder.parents and folder != root:
            continue
        sc = len(store.list_samples(r.candidate_id))
        lines.append(
            ",".join(
                [
                    _csv_cell(r.candidate_id),
                    _csv_cell(r.first_name),
                    _csv_cell(r.last_name),
                    _csv_cell(r.job_title),
                    _csv_cell(st),
                    str(int(sc)),
                    _csv_cell(str(folder)),
                ]
            )
        )
    return PlainTextResponse("\n".join(lines), media_type="text/csv; charset=utf-8")


@app.get("/v1/demo/info", response_model=DemoInfoV1)
def demo_info_v1(store: Annotated[CandidateStore, Depends(get_candidates)]):
    root = (_DATA_DIR / "collected_people").resolve()
    all_recs = store.list_candidates(include_merged=True)
    total = len(all_recs)
    labeled = sum(1 for r in all_recs if str(r.status) == "labeled")
    unlabeled = sum(1 for r in all_recs if str(r.status) == "unlabeled")
    rejected = sum(1 for r in all_recs if str(r.status) == "rejected")
    merged = sum(1 for r in all_recs if str(r.status) == "merged")
    return DemoInfoV1(
        storage_root=str(root),
        candidates_total=int(total),
        candidates_labeled=int(labeled),
        candidates_unlabeled=int(unlabeled),
        candidates_rejected=int(rejected),
        candidates_merged=int(merged),
    )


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
    poll_interval_ms: int = Form(1000, ge=50, le=600000),
    fps_limit: float = Form(2.0, ge=0.1, le=30.0),
    timeout_ms: int = Form(2500, ge=200, le=60000),
    reconnect_backoff_ms: int = Form(1500, ge=100, le=60000),
):
    global _ipcam_config
    cid = str(camera_id or "").strip() or "ipcam_1"
    st = str(source_type or "snapshot").strip().lower()
    if st not in {"snapshot", "rtsp"}:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="source_type must be snapshot|rtsp").model_dump(),
        )
    prev = dict(_ipcam_config or {})
    u_raw = str(username or "").strip()
    p_raw = str(password or "").strip()
    u_val = (prev.get("username") if u_raw == "" else u_raw) or None
    p_val = (prev.get("password") if p_raw == "" else p_raw) or None
    _ipcam_config = {
        "camera_id": cid,
        "camera_name": str(camera_name or "").strip() or None,
        "source_type": st,
        "snapshot_url": str(snapshot_url or "").strip() or None,
        "stream_url": str(stream_url or "").strip() or None,
        "username": u_val,
        "password": p_val,
        "poll_interval_ms": int(poll_interval_ms),
        "fps_limit": float(fps_limit),
        "timeout_ms": int(timeout_ms),
        "reconnect_backoff_ms": int(reconnect_backoff_ms),
    }
    _save_ipcam_config_to_disk(_ipcam_config)
    cfg = dict(_ipcam_config)
    cfg["password"] = None
    return IPCamConfigV1(**cfg)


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
    raw = _collect_session_stats.get(key) or {}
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
    return Response(content=_ipcam_last_frame_jpg, media_type="image/jpeg")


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
    try:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            _ipcam_last_frame_jpg = bytes(buf)
    except Exception:
        pass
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
    _collect_session_stats[key] = {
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
    _ipcam_running = True
    return IPCamSessionV1(**_ipcam_session)


@app.post("/v1/ipcam/session/stop", response_model=IPCamSessionV1)
def ipcam_session_stop_v1():
    global _ipcam_running, _ipcam_session
    if _ipcam_session is None:
        raise HTTPException(status_code=400, detail="session not started")
    _ipcam_running = False
    _ipcam_session["status"] = "stopped"
    _ipcam_session["stopped_at"] = iso_now()
    return IPCamSessionV1(**_ipcam_session)


@app.post(
    "/v1/candidates/{candidate_id}/delete",
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def delete_candidate_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    candidate_id: str,
):
    cid = str(candidate_id or "").strip()
    if not cid:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="candidate_id is required").model_dump(),
        )
    deleted = bool(store.delete(cid))
    return {"candidate_id": cid, "deleted": deleted}


@app.post(
    "/v1/collect/frame",
    response_model=CollectFrameResponseV1,
    responses={400: {"model": ErrorResponseV1}, 413: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
async def collect_frame_v1(
    engine: Annotated[VisionEngine, Depends(get_engine)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    candidates: Annotated[CandidateStore, Depends(get_candidates)],
    file: UploadFile = File(..., description="Image file"),
    camera_id: str = Form(..., description="Camera identifier"),
    zone_id: str = Form("", description="Optional zone id"),
    source_id: str = Form("", description="Optional source id"),
    timestamp: str = Form("", description="Optional ISO timestamp"),
    meta: str = Form("", description="Optional JSON object"),
    min_similarity: float = Form(0.88, description="Cosine similarity threshold for candidate matching (strong), 0..1"),
    track_min_similarity: float = Form(
        0.84,
        description="Cosine similarity threshold for continuing the same candidate for the same track, 0..1",
    ),
    match_mode: Literal["best", "mean"] = Form("best", description="best|max similarity; mean|average over samples"),
    max_samples_per_candidate: int = Form(30, ge=1, le=60),
    min_sample_interval_ms: int = Form(900, ge=0, le=60000),
    min_person_height_px: int = Form(120, ge=0, le=2000),
    min_person_area_ratio: float = Form(0.02, ge=0.0, le=1.0),
    min_face_size_px: int = Form(70, ge=0, le=500),
    min_sharpness: float = Form(60.0, ge=0.0, le=2000.0),
    min_det_conf: float = Form(0.35, ge=0.0, le=1.0),
    max_overlap_iou: float = Form(0.35, ge=0.0, le=1.0),
    thumb_sim_threshold: float = Form(0.985, ge=0.0, le=1.0),
):
    cam_raw = str(camera_id or "").strip()
    if not cam_raw:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="camera_id is required").model_dump(),
        )
    max_mb = int(os.environ.get("MAX_UPLOAD_MB", "200"))
    raw = await file.read()
    if len(raw) > max_mb * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content=ErrorResponseV1(error="payload_too_large", detail=f"Max {max_mb} MB").model_dump(),
        )
    if min_similarity < 0.0 or min_similarity > 1.0:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="min_similarity must be 0..1").model_dump(),
        )

    try:
        ts, _, ctx_camera_id, ctx_zone_id, ctx_source_id, _ = parse_context(
            job_id="",
            camera_id=cam_raw,
            zone_id=zone_id,
            source_id=source_id,
            timestamp=timestamp,
            meta=meta,
        )
        img = decode_image_upload(raw)
        detections, saved_models, stats, _ = _collect_process_frame(
            img,
            engine=engine,
            embedder=embedder,
            candidates=candidates,
            camera_id=ctx_camera_id,
            source_id=ctx_source_id,
            zone_id=ctx_zone_id,
            timestamp=ts,
            min_similarity=float(min_similarity),
            track_min_similarity=float(track_min_similarity),
            match_mode=str(match_mode),
            max_samples_per_candidate=int(max_samples_per_candidate),
            min_sample_interval_ms=int(min_sample_interval_ms),
            min_person_height_px=int(min_person_height_px),
            min_person_area_ratio=float(min_person_area_ratio),
            min_face_size_px=int(min_face_size_px),
            min_sharpness=float(min_sharpness),
            min_det_conf=float(min_det_conf),
            max_overlap_iou=float(max_overlap_iou),
            thumb_sim_threshold=float(thumb_sim_threshold),
        )
        return CollectFrameResponseV1(detections=detections, saved_samples=saved_models, stats=stats)
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail=str(e)).model_dump(),
        )
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content=ErrorResponseV1(error="collect_failed", detail=str(e)).model_dump(),
        )


@app.post(
    "/v1/people/enroll",
    response_model=EnrollResponseV1,
    responses={
        400: {"model": ErrorResponseV1},
        413: {"model": ErrorResponseV1},
        503: {"model": ErrorResponseV1},
    },
)
async def enroll_person_v1(
    engine: Annotated[VisionEngine, Depends(get_engine)],
    store: Annotated[IdentityStore, Depends(get_store)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    file: UploadFile = File(None, description="Single image with a person"),
    files: list[UploadFile] = File(None, description="Multiple images with a person"),
    label: str = Form("", description="Person label, e.g. 'Ivan'"),
    person_id: str = Form("", description="Existing person_id to add samples to"),
):
    max_mb = int(os.environ.get("MAX_UPLOAD_MB", "200"))
    uploads: list[UploadFile] = []
    if files:
        uploads.extend(files)
    if file is not None:
        uploads.append(file)
    if not uploads:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="file or files is required").model_dump(),
        )

    try:
        target_label = str(label or "").strip() or None
        target_person_id = str(person_id or "").strip() or None
        embeddings: list = []
        for up in uploads:
            raw = await up.read()
            if len(raw) > max_mb * 1024 * 1024:
                return JSONResponse(
                    status_code=413,
                    content=ErrorResponseV1(
                        error="payload_too_large",
                        detail=f"Max {max_mb} MB per file",
                    ).model_dump(),
                )
            img = decode_image_upload(raw)
            h, w = img.shape[:2]
            res = engine.model.predict(img, classes=[0], verbose=False)[0]
            items = _yolo_boxes_to_items(res, frame_index=0, width=w, height=h)
            crop = crop_largest_person(img, [x.model_dump() for x in items])
            if crop is None:
                crop = img
            embeddings.append(embedder.embed_bgr(crop))
        rec = store.enroll_many(embeddings, label=target_label, person_id=target_person_id)
        return EnrollResponseV1(
            person=PersonV1(
                person_id=rec.person_id,
                label=rec.label,
                sample_count=int(rec.embeddings.shape[0]),
            ),
            embedding_dim=int(rec.embeddings.shape[1]),
            sample_count=int(rec.embeddings.shape[0]),
        )
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail=str(e)).model_dump(),
        )
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content=ErrorResponseV1(error="enroll_failed", detail=str(e)).model_dump(),
        )


@app.post(
    "/v1/infer",
    response_model=InferenceResponseV1,
    responses={
        400: {"model": ErrorResponseV1},
        413: {"model": ErrorResponseV1},
        503: {"model": ErrorResponseV1},
    },
)
async def infer_v1(
    engine: Annotated[VisionEngine, Depends(get_engine)],
    file: UploadFile = File(..., description="Image or video file"),
    task: Literal["detect", "track"] = Form(
        "detect",
        description="detect | track (ByteTrack ids when task=track)",
    ),
    class_filter: str = Form(
        "",
        description="Optional comma-separated class ids (COCO). Example: 0 = person only. Empty = all classes.",
    ),
):
    max_mb = int(os.environ.get("MAX_UPLOAD_MB", "200"))
    raw = await file.read()
    if len(raw) > max_mb * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content=ErrorResponseV1(
                error="payload_too_large",
                detail=f"Max {max_mb} MB",
            ).model_dump(),
        )

    is_video = _is_video_type(file.content_type, file.filename)

    try:
        classes = parse_class_filter(class_filter)
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail=str(e)).model_dump(),
        )

    try:
        if is_video:
            suffix = Path(file.filename or "video.bin").suffix or ".mp4"
            tmp = write_temp_video(suffix, raw)
            try:
                return engine.infer_video_path(tmp, task=task, classes=classes)
            finally:
                tmp.unlink(missing_ok=True)
        img = decode_image_upload(raw)
        return engine.infer_image(img, task=task, classes=classes)
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail=str(e)).model_dump(),
        )
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content=ErrorResponseV1(error="inference_failed", detail=str(e)).model_dump(),
        )


@app.post(
    "/v1/identify",
    response_model=IdentifyResponseV1,
    responses={
        400: {"model": ErrorResponseV1},
        413: {"model": ErrorResponseV1},
        503: {"model": ErrorResponseV1},
    },
)
async def identify_v1(
    engine: Annotated[VisionEngine, Depends(get_engine)],
    store: Annotated[IdentityStore, Depends(get_store)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    unknowns: Annotated[UnknownStore, Depends(get_unknowns)],
    file: UploadFile = File(..., description="Image or video file"),
    min_similarity: float = Form(0.75, description="Cosine similarity threshold, 0..1"),
    match_mode: Literal["best", "mean"] = Form("best", description="best|max similarity; mean|average over samples"),
    emit_interval_ms: int = Form(
        2000,
        description="Emit interval for observations[] (debounce per track_id). 0 disables anti-spam.",
        ge=0,
    ),
    presence_heartbeat_ms: int = Form(
        10000,
        description="Presence session heartbeat interval. 0 disables present_heartbeat.",
        ge=0,
    ),
    presence_end_timeout_ms: int = Form(
        30000,
        description="Presence session end timeout (no detections). 0 disables present_ended.",
        ge=0,
    ),
    frame_stride: int = Form(5, description="Process every Nth frame for videos", ge=1),
    max_items: int = Form(600, description="Hard limit for returned items", ge=1),
    job_id: str = Form("", description="Optional integration job id"),
    camera_id: str = Form("", description="Optional camera id"),
    zone_id: str = Form("", description="Optional zone id"),
    source_id: str = Form("", description="Optional source id"),
    timestamp: str = Form("", description="Optional ISO timestamp"),
    meta: str = Form("", description="Optional JSON object"),
):
    max_mb = int(os.environ.get("MAX_UPLOAD_MB", "200"))
    raw = await file.read()
    if len(raw) > max_mb * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content=ErrorResponseV1(
                error="payload_too_large",
                detail=f"Max {max_mb} MB",
            ).model_dump(),
        )
    if min_similarity < 0.0 or min_similarity > 1.0:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="min_similarity must be 0..1").model_dump(),
        )

    try:
        is_video = _is_video_type(file.content_type, file.filename)
        ts, ctx_job_id, ctx_camera_id, ctx_zone_id, ctx_source_id, meta_obj = parse_context(
            job_id=job_id,
            camera_id=camera_id,
            zone_id=zone_id,
            source_id=source_id,
            timestamp=timestamp,
            meta=meta,
        )

        if not is_video:
            img = decode_image_upload(raw)
            h, w = img.shape[:2]
            res = engine.model.predict(img, classes=[0], verbose=False)[0]
            items = _yolo_boxes_to_items(res, frame_index=0, width=w, height=h)
            for it in items[:max_items]:
                crop = crop_from_bbox_norm(img, it.model_dump()["bbox_norm"])
                emb = embedder.embed_bgr(crop)
                rec, sim = store.match(emb, min_similarity=min_similarity, mode=match_mode)
                it.similarity = sim
                if rec is not None:
                    fill_identity_fields(
                        it,
                        is_known=True,
                        person_id=rec.person_id,
                        unknown_id=None,
                        profile=None,
                        label=rec.label,
                        match_score=sim,
                        threshold_used=float(min_similarity),
                        job_id=ctx_job_id,
                        camera_id=ctx_camera_id,
                        zone_id=ctx_zone_id,
                        source_id=ctx_source_id,
                        timestamp=ts,
                        meta=meta_obj,
                    )
                else:
                    urec, _, _ = unknowns.match_or_create(
                        emb,
                        min_similarity=float(min_similarity),
                        timestamp=ts,
                        camera_id=ctx_camera_id,
                        mode=match_mode,
                    )
                    unknowns.add_sample_image(
                        urec.unknown_id,
                        crop,
                        timestamp=ts,
                        camera_id=ctx_camera_id,
                        now_ms=now_ms(),
                    )
                    fill_identity_fields(
                        it,
                        is_known=False,
                        person_id=None,
                        unknown_id=urec.unknown_id,
                        profile=(
                            UnknownProfileV1(note=urec.note, tags=list(urec.tags), action=urec.action)
                            if (urec.note or urec.tags or urec.action)
                            else None
                        ),
                        label="unknown",
                        match_score=sim,
                        threshold_used=float(min_similarity),
                        job_id=ctx_job_id,
                        camera_id=ctx_camera_id,
                        zone_id=ctx_zone_id,
                        source_id=ctx_source_id,
                        timestamp=ts,
                        meta=meta_obj,
                    )

            observations = build_observations(
                items[:max_items],
                job_id=ctx_job_id,
                camera_id=ctx_camera_id,
                zone_id=ctx_zone_id,
                source_id=ctx_source_id,
                timestamp=ts,
                meta=meta_obj,
                emit_interval_ms=int(emit_interval_ms),
            )
            presence_events = build_presence_events(
                items[:max_items],
                job_id=ctx_job_id,
                camera_id=ctx_camera_id,
                zone_id=ctx_zone_id,
                source_id=ctx_source_id,
                timestamp=ts,
                heartbeat_interval_ms=int(presence_heartbeat_ms),
                end_timeout_ms=int(presence_end_timeout_ms),
            )
            return IdentifyResponseV1(
                model_name=engine.model_name,
                media={"kind": "image", "width": w, "height": h, "frame_count": 1},
                min_similarity=float(min_similarity),
                items=items[:max_items],
                observations=observations,
                presence_events=presence_events,
            )

        suffix = Path(file.filename or "video.bin").suffix or ".mp4"
        tmp = write_temp_video(suffix, raw)
        try:
            import cv2

            cap = cv2.VideoCapture(str(tmp))
            if not cap.isOpened():
                raise ValueError("Cannot open uploaded video")
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            cap.release()

            results = engine.model.track(
                str(tmp),
                stream=True,
                persist=True,
                classes=[0],
                verbose=False,
                tracker="bytetrack.yaml",
            )

            items: list[IdentifyItemV1] = []
            track_cache: dict[int, tuple[bool, str | None, str, float | None, str | None]] = {}
            frame_index = 0
            for res in results:
                if frame_index % frame_stride != 0:
                    frame_index += 1
                    continue
                frame = getattr(res, "orig_img", None)
                if frame is None:
                    frame_index += 1
                    continue
                frame_items = _yolo_boxes_to_items(res, frame_index=frame_index, width=width, height=height)
                for it in frame_items:
                    if len(items) >= max_items:
                        break
                    if it.track_id is not None and it.track_id in track_cache:
                        is_known, pid, lbl, sim, unk_id = track_cache[it.track_id]
                        prof = None
                        if not bool(is_known) and unk_id:
                            urec = unknowns.get(unk_id)
                            if urec is not None and (urec.note or urec.tags or urec.action):
                                prof = UnknownProfileV1(note=urec.note, tags=list(urec.tags), action=urec.action)
                        it.similarity = sim
                        fill_identity_fields(
                            it,
                            is_known=bool(is_known),
                            person_id=pid,
                            unknown_id=unk_id if not bool(is_known) else None,
                            profile=prof,
                            label=lbl,
                            match_score=sim,
                            threshold_used=float(min_similarity),
                            job_id=ctx_job_id,
                            camera_id=ctx_camera_id,
                            zone_id=ctx_zone_id,
                            source_id=ctx_source_id,
                            timestamp=ts,
                            meta=meta_obj,
                        )
                        items.append(it)
                        continue
                    crop = crop_from_bbox_norm(frame, it.model_dump()["bbox_norm"])
                    emb = embedder.embed_bgr(crop)
                    rec, sim = store.match(emb, min_similarity=min_similarity, mode=match_mode)
                    it.similarity = sim
                    if rec is not None:
                        fill_identity_fields(
                            it,
                            is_known=True,
                            person_id=rec.person_id,
                            unknown_id=None,
                            profile=None,
                            label=rec.label,
                            match_score=sim,
                            threshold_used=float(min_similarity),
                            job_id=ctx_job_id,
                            camera_id=ctx_camera_id,
                            zone_id=ctx_zone_id,
                            source_id=ctx_source_id,
                            timestamp=ts,
                            meta=meta_obj,
                        )
                        if it.track_id is not None:
                            track_cache[it.track_id] = (True, rec.person_id, rec.label, sim, None)
                    else:
                        urec, _, _ = unknowns.match_or_create(
                            emb,
                            min_similarity=float(min_similarity),
                            timestamp=ts,
                            camera_id=ctx_camera_id,
                            mode=match_mode,
                        )
                        unknowns.add_sample_image(
                            urec.unknown_id,
                            crop,
                            timestamp=ts,
                            camera_id=ctx_camera_id,
                            now_ms=now_ms(),
                        )
                        fill_identity_fields(
                            it,
                            is_known=False,
                            person_id=None,
                            unknown_id=urec.unknown_id,
                            profile=(
                                UnknownProfileV1(note=urec.note, tags=list(urec.tags), action=urec.action)
                                if (urec.note or urec.tags or urec.action)
                                else None
                            ),
                            label="unknown",
                            match_score=sim,
                            threshold_used=float(min_similarity),
                            job_id=ctx_job_id,
                            camera_id=ctx_camera_id,
                            zone_id=ctx_zone_id,
                            source_id=ctx_source_id,
                            timestamp=ts,
                            meta=meta_obj,
                        )
                        if it.track_id is not None:
                            track_cache[it.track_id] = (False, None, "unknown", sim, urec.unknown_id)
                    items.append(it)
                if len(items) >= max_items:
                    break
                frame_index += 1

            observations = build_observations(
                items,
                job_id=ctx_job_id,
                camera_id=ctx_camera_id,
                zone_id=ctx_zone_id,
                source_id=ctx_source_id,
                timestamp=ts,
                meta=meta_obj,
                emit_interval_ms=int(emit_interval_ms),
            )
            presence_events = build_presence_events(
                items,
                job_id=ctx_job_id,
                camera_id=ctx_camera_id,
                zone_id=ctx_zone_id,
                source_id=ctx_source_id,
                timestamp=ts,
                heartbeat_interval_ms=int(presence_heartbeat_ms),
                end_timeout_ms=int(presence_end_timeout_ms),
            )
            return IdentifyResponseV1(
                model_name=engine.model_name,
                media={"kind": "video", "width": width, "height": height, "frame_count": frame_count},
                min_similarity=float(min_similarity),
                items=items,
                observations=observations,
                presence_events=presence_events,
            )
        finally:
            tmp.unlink(missing_ok=True)
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail=str(e)).model_dump(),
        )
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content=ErrorResponseV1(error="identify_failed", detail=str(e)).model_dump(),
        )


@app.post(
    "/v1/observe",
    response_model=ObserveResponseV1,
    responses={
        400: {"model": ErrorResponseV1},
        413: {"model": ErrorResponseV1},
        503: {"model": ErrorResponseV1},
    },
)
async def observe_v1(
    engine: Annotated[VisionEngine, Depends(get_engine)],
    store: Annotated[IdentityStore, Depends(get_store)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    unknowns: Annotated[UnknownStore, Depends(get_unknowns)],
    file: UploadFile = File(..., description="Image file"),
    camera_id: str = Form(..., description="Camera identifier"),
    job_id: str = Form("", description="Optional integration job id"),
    zone_id: str = Form("", description="Optional zone id"),
    source_id: str = Form("", description="Optional source id"),
    timestamp: str = Form("", description="Optional ISO timestamp"),
    meta: str = Form("", description="Optional JSON object"),
    emit_interval_ms: int = Form(2000, description="Min interval per track_id", ge=0),
    presence_heartbeat_ms: int = Form(
        10000,
        description="Presence session heartbeat interval. 0 disables present_heartbeat.",
        ge=0,
    ),
    presence_end_timeout_ms: int = Form(
        30000,
        description="Presence session end timeout (no detections). 0 disables present_ended.",
        ge=0,
    ),
    min_similarity: float = Form(0.75, description="Cosine similarity threshold, 0..1"),
    match_mode: Literal["best", "mean"] = Form("best", description="best|max similarity; mean|average over samples"),
):
    cam_raw = str(camera_id or "").strip()
    if not cam_raw:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="camera_id is required").model_dump(),
        )
    max_mb = int(os.environ.get("MAX_UPLOAD_MB", "200"))
    raw = await file.read()
    if len(raw) > max_mb * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content=ErrorResponseV1(
                error="payload_too_large",
                detail=f"Max {max_mb} MB",
            ).model_dump(),
        )
    if min_similarity < 0.0 or min_similarity > 1.0:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="min_similarity must be 0..1").model_dump(),
        )

    try:
        if _is_video_type(file.content_type, file.filename):
            return JSONResponse(
                status_code=400,
                content=ErrorResponseV1(error="bad_request", detail="observe expects an image").model_dump(),
            )

        ts, ctx_job_id, ctx_camera_id, ctx_zone_id, ctx_source_id, meta_obj = parse_context(
            job_id=job_id,
            camera_id=cam_raw,
            zone_id=zone_id,
            source_id=source_id,
            timestamp=timestamp,
            meta=meta,
        )

        img = decode_image_upload(raw)
        h, w = img.shape[:2]
        res = engine.model.predict(img, classes=[0], verbose=False)[0]
        items = _yolo_boxes_to_items(res, frame_index=0, width=w, height=h)
        for it in items:
            crop = crop_from_bbox_norm(img, it.model_dump()["bbox_norm"])
            emb = embedder.embed_bgr(crop)
            rec, sim = store.match(emb, min_similarity=min_similarity, mode=match_mode)
            it.similarity = sim
            if rec is not None:
                fill_identity_fields(
                    it,
                    is_known=True,
                    person_id=rec.person_id,
                    unknown_id=None,
                    profile=None,
                    label=rec.label,
                    match_score=sim,
                    threshold_used=float(min_similarity),
                    job_id=ctx_job_id,
                    camera_id=ctx_camera_id,
                    zone_id=ctx_zone_id,
                    source_id=ctx_source_id,
                    timestamp=ts,
                    meta=meta_obj,
                )
            else:
                urec, _, _ = unknowns.match_or_create(
                    emb,
                    min_similarity=float(min_similarity),
                    timestamp=ts,
                    camera_id=ctx_camera_id,
                    mode=match_mode,
                )
                unknowns.add_sample_image(
                    urec.unknown_id,
                    crop,
                    timestamp=ts,
                    camera_id=ctx_camera_id,
                    now_ms=now_ms(),
                )
                fill_identity_fields(
                    it,
                    is_known=False,
                    person_id=None,
                    unknown_id=urec.unknown_id,
                    profile=(
                        UnknownProfileV1(note=urec.note, tags=list(urec.tags), action=urec.action)
                        if (urec.note or urec.tags or urec.action)
                        else None
                    ),
                    label="unknown",
                    match_score=sim,
                    threshold_used=float(min_similarity),
                    job_id=ctx_job_id,
                    camera_id=ctx_camera_id,
                    zone_id=ctx_zone_id,
                    source_id=ctx_source_id,
                    timestamp=ts,
                    meta=meta_obj,
                )

        observations = build_observations(
            items,
            job_id=ctx_job_id,
            camera_id=ctx_camera_id,
            zone_id=ctx_zone_id,
            source_id=ctx_source_id,
            timestamp=ts,
            meta=meta_obj,
            emit_interval_ms=int(emit_interval_ms),
        )
        presence_events = build_presence_events(
            items,
            job_id=ctx_job_id,
            camera_id=ctx_camera_id,
            zone_id=ctx_zone_id,
            source_id=ctx_source_id,
            timestamp=ts,
            heartbeat_interval_ms=int(presence_heartbeat_ms),
            end_timeout_ms=int(presence_end_timeout_ms),
        )
        return ObserveResponseV1(observations=observations, presence_events=presence_events)
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail=str(e)).model_dump(),
        )
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content=ErrorResponseV1(error="observe_failed", detail=str(e)).model_dump(),
        )


@app.post(
    "/v1/count",
    response_model=CountResponseV1,
    responses={
        400: {"model": ErrorResponseV1},
        413: {"model": ErrorResponseV1},
        503: {"model": ErrorResponseV1},
    },
)
async def count_v1(
    engine: Annotated[VisionEngine, Depends(get_engine)],
    file: UploadFile = File(..., description="Video file"),
    line: str = Form(
        ...,
        description="Normalized counting line: x1,y1,x2,y2 (0..1)",
    ),
    class_filter: str = Form(
        "0",
        description="Optional comma-separated class ids, default 0=person",
    ),
):
    max_mb = int(os.environ.get("MAX_UPLOAD_MB", "200"))
    raw = await file.read()
    if len(raw) > max_mb * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content=ErrorResponseV1(
                error="payload_too_large",
                detail=f"Max {max_mb} MB",
            ).model_dump(),
        )

    if not _is_video_type(file.content_type, file.filename):
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="count expects a video file").model_dump(),
        )

    try:
        classes = parse_class_filter(class_filter)
        line_norm = parse_line(line)
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail=str(e)).model_dump(),
        )

    suffix = Path(file.filename or "video.bin").suffix or ".mp4"
    tmp = write_temp_video(suffix, raw)
    try:
        return engine.count_video_crossing(tmp, line_norm=line_norm, classes=classes)
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content=ErrorResponseV1(error="count_failed", detail=str(e)).model_dump(),
        )
    finally:
        tmp.unlink(missing_ok=True)
