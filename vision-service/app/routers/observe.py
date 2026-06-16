"""/v1/observe, /v1/identify, /v1/infer, /v1/count, /v1/collect/frame.

The HTTP layer over the detection/identification pipeline plus the small request
parsers and observation/presence builders used only by these routes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse

from app.candidates import CandidateStore
from app.common import iso_now
from app.cv_utils import _yolo_boxes_to_items
from app.engine import VisionEngine, decode_image_upload, write_temp_video
from app.identity import (
    Embedder,
    IdentityStore,
    crop_from_bbox_norm,
)
from app.observe import new_observation_id, now_ms
from app.pipeline import _collect_process_frame
from app.runtime import (
    get_candidates,
    get_embedder,
    get_engine,
    get_presence_manager,
    get_store,
    get_unknowns,
)
from app.schemas import (
    CollectFrameResponseV1,
    CountResponseV1,
    ErrorResponseV1,
    IdentifyItemV1,
    IdentifyResponseV1,
    InferenceResponseV1,
    LineNorm,
    ObservationPersonV1,
    ObservationV1,
    ObserveResponseV1,
    PresenceEventV1,
    UnknownProfileV1,
)
from app.state import get_track_manager
from app.unknowns import UnknownStore

router = APIRouter()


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
            raise ValueError(f"Invalid class_filter token: {p!r}") from None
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


@router.post(
    "/v1/collect/frame",
    response_model=CollectFrameResponseV1,
    responses={400: {"model": ErrorResponseV1}, 413: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
async def collect_frame_v1(
    engine: Annotated[VisionEngine, Depends(get_engine)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    candidates: Annotated[CandidateStore, Depends(get_candidates)],
    id_store: Annotated[IdentityStore, Depends(get_store)],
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
            identity_store=id_store,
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


@router.post(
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


@router.post(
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


@router.post(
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


@router.post(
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
