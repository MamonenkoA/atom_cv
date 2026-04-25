from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.engine import VisionEngine, decode_image_upload, load_engine, write_temp_video
from app.identity import Embedder, IdentityStore, crop_from_bbox_norm, crop_largest_person
from app.observe import TrackManager, new_observation_id, now_ms
from app.schemas import (
    AssignUnknownResponseV1,
    CountResponseV1,
    DeleteUnknownResponseV1,
    EnrollResponseV1,
    ErrorResponseV1,
    IdentifyItemV1,
    IdentifyResponseV1,
    InferenceResponseV1,
    LineNorm,
    ObservationPersonV1,
    ObservationV1,
    ObserveResponseV1,
    PeopleListResponseV1,
    PersonV1,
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
_track_managers: dict[str, TrackManager] = {}
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _embedder, _engine, _store, _unknowns
    _engine = load_engine()
    _embedder = Embedder()
    _store = IdentityStore(_DATA_DIR / "people_db.npz")
    _unknowns = UnknownStore(_DATA_DIR / "unknowns_db.npz")
    yield
    _engine = None
    _embedder = None
    _store = None
    _unknowns = None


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
            return IdentifyResponseV1(
                model_name=engine.model_name,
                media={"kind": "image", "width": w, "height": h, "frame_count": 1},
                min_similarity=float(min_similarity),
                items=items[:max_items],
                observations=observations,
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
            return IdentifyResponseV1(
                model_name=engine.model_name,
                media={"kind": "video", "width": width, "height": height, "frame_count": frame_count},
                min_similarity=float(min_similarity),
                items=items,
                observations=observations,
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
        return ObserveResponseV1(observations=observations)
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
