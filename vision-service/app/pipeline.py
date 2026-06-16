"""Frame -> candidate collect pipeline.

`_collect_process_frame` is the single inference function shared by the
`/v1/collect/frame` route and the IP-camera background collect thread, so it
lives here rather than in either caller.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from app import state
from app.candidates import CandidateStore
from app.common import iso_now
from app.cv_utils import (
    _bbox_iou,
    _cos_sim,
    _detect_largest_face,
    _laplacian_var,
    _quality_score,
    _thumb_vec,
    _yolo_boxes_to_items,
    _yolo_predict_persons,
)
from app.engine import VisionEngine
from app.identity import Embedder, IdentityStore, crop_from_bbox_norm, expand_bbox_norm
from app.observe import now_ms
from app.schemas import (
    CandidateSampleV1,
    CollectDetectionV1,
    CollectStatsV1,
    LiveOverlayFrameV1,
    LiveOverlayPersonV1,
)
from app.state import get_track_manager


def _collect_process_frame(
    img: np.ndarray,
    *,
    engine: VisionEngine,
    embedder: Embedder,
    candidates: CandidateStore,
    identity_store: IdentityStore | None,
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
    res = _yolo_predict_persons(engine, img, min_det_conf=min_det_conf)
    items = _yolo_boxes_to_items(res, frame_index=0, width=w, height=h)
    dets = [it.model_dump() for it in items]
    mgr = get_track_manager(camera_id, source_id, zone_id)
    now = int(now_override_ms) if now_override_ms is not None else now_ms()
    mgr.assign_tracks(dets, now)

    track_key = f"{camera_id}|{source_id or ''}"
    track_map = state.collect_track_to_candidate.setdefault(track_key, {})
    sess = state.collect_session_stats.setdefault(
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

        bn = d.get("bbox_norm") or {}
        margin = float(os.environ.get("COLLECT_BBOX_MARGIN", "0.08") or 0.08)
        person_crop = crop_from_bbox_norm(img, expand_bbox_norm(bn, margin=margin))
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
        last_thumb = state.collect_recent_thumb.get(str(chosen_id)) if thumb is not None else None
        has_saved_samples = bool(candidates.list_samples(str(chosen_id)))
        if (
            thumb is not None
            and last_thumb is not None
            and has_saved_samples
            and _cos_sim(thumb, last_thumb) >= float(thumb_sim_threshold)
        ):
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
            state.collect_recent_thumb[str(chosen_id)] = thumb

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

    overlay_people: list[LiveOverlayPersonV1] = []
    overlay_min_det_conf = min(float(min_det_conf), 0.12)
    for _it, d in zip(items, dets, strict=False):
        conf = float(d.get("confidence") or 0.0)
        if conf < overlay_min_det_conf:
            continue
        bbox = d.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        tid = d.get("track_id")
        cid = None
        if tid is not None:
            cid = track_map.get(int(tid))
        rec = candidates.get(str(cid)) if cid else None
        pid: str | None = None
        if rec is not None and getattr(rec, "person_id", None):
            ps = str(rec.person_id).strip()
            pid = ps or None

        fn = (rec.first_name if rec else None) or None
        ln = (rec.last_name if rec else None) or None
        job = (rec.job_title if rec else None) or None
        st = str(rec.status) if rec else None

        if pid:
            role = "employee"
            display = None
            if identity_store is not None:
                try:
                    ip = identity_store.get(pid)
                    if ip is not None and str(ip.label or "").strip():
                        display = str(ip.label).strip()
                except Exception:
                    display = None
            if not display:
                parts = [p for p in [(fn or "").strip(), (ln or "").strip()] if p]
                display = " ".join(parts) if parts else (pid[:12] + "…" if len(pid) > 12 else pid)
        elif cid:
            role = "candidate"
            parts = [p for p in [(fn or "").strip(), (ln or "").strip()] if p]
            if parts:
                display = " ".join(parts)
            else:
                short = str(cid).replace("-", "")[:8]
                display = f"Канд. {short}"
        else:
            role = "unknown"
            display = "?"

        overlay_people.append(
            LiveOverlayPersonV1(
                bbox=[int(v) for v in bbox],
                track_id=int(tid) if tid is not None else None,
                candidate_id=str(cid) if cid else None,
                person_id=pid,
                role=role,
                display_name=display,
                first_name=fn,
                last_name=ln,
                job_title=job,
                candidate_status=st,
            )
        )
    with state.ipcam_overlay_lock:
        state.ipcam_live_overlay = LiveOverlayFrameV1(
            updated_at=iso_now(),
            width=w,
            height=h,
            people=overlay_people,
        ).model_dump()

    last_jpg = None
    try:
        oq = int(os.environ.get("IPCAM_JPEG_QUALITY", "88") or 88)
        oq = max(40, min(98, oq))
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), oq])
        if ok:
            last_jpg = bytes(buf)
    except Exception:
        last_jpg = None
    return detections, saved_models, stats, last_jpg
