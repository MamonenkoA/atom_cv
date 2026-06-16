"""Pure computer-vision / geometry helpers (no shared runtime state).

Extracted from app.main to keep the FastAPI app module focused on wiring and
routes. Every function here is referentially transparent given its arguments
(the only module-level state is a lazily-built Haar cascade cache).
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from app.engine import VisionEngine
from app.schemas import IdentifyItemV1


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


def _yolo_predict_persons(engine: VisionEngine, img: np.ndarray, *, min_det_conf: float):
    """Ultralytics по умолчанию conf=0.25 — на широком кадре люди часто 0.12–0.20."""
    h, w = img.shape[:2]
    predict_conf = min(float(min_det_conf), 0.12)
    kwargs: dict = {"classes": [0], "conf": predict_conf, "verbose": False}
    imgsz = int(os.environ.get("IPCAM_YOLO_IMGSZ", "1280") or 1280)
    if max(h, w) >= 960 and imgsz > 0:
        kwargs["imgsz"] = imgsz
    return engine.model.predict(img, **kwargs)[0]
