from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from ultralytics import YOLO

from app.schemas import (
    BBoxNorm,
    CountEvent,
    CountResponseV1,
    CounterSummary,
    DetectionItem,
    InferenceResponseV1,
    LineNorm,
    MediaInfo,
)


def decode_image_upload(raw: bytes) -> np.ndarray:
    """Decode uploaded bytes into BGR image."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unsupported or corrupted image")
    return img


def write_temp_video(suffix: str, raw: bytes) -> Path:
    fd, path = tempfile.mkstemp(prefix="vision_", suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
    return Path(path)


@dataclass
class VisionEngine:
    model: YOLO
    model_name: str

    def infer_image(
        self,
        image_bgr: np.ndarray,
        task: Literal["detect", "track"] = "detect",
        classes: list[int] | None = None,
    ) -> InferenceResponseV1:
        h, w = image_bgr.shape[:2]
        if task == "track":
            results = self.model.track(
                image_bgr,
                persist=False,
                classes=classes,
                verbose=False,
                tracker="bytetrack.yaml",
            )
        else:
            results = self.model.predict(image_bgr, classes=classes, verbose=False)

        detections = _collect_detections(results, frame_index=0, width=w, height=h)
        return InferenceResponseV1(
            task=task,
            model_name=self.model_name,
            media=MediaInfo(kind="image", width=w, height=h, frame_count=1),
            detections=detections,
        )

    def infer_video_path(
        self,
        video_path: Path,
        task: Literal["detect", "track"] = "detect",
        classes: list[int] | None = None,
    ) -> InferenceResponseV1:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Cannot open uploaded video")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1
        cap.release()

        if task == "track":
            results = self.model.track(
                str(video_path),
                stream=True,
                persist=True,
                classes=classes,
                verbose=False,
                tracker="bytetrack.yaml",
            )
        else:
            results = self.model.predict(
                str(video_path),
                stream=True,
                classes=classes,
                verbose=False,
            )

        detections: list[DetectionItem] = []
        frame_index = 0
        for res in results:
            detections.extend(
                _collect_detections([res], frame_index=frame_index, width=width, height=height)
            )
            frame_index += 1

        if frame_index == 0:
            frame_index = 1
        return InferenceResponseV1(
            task=task,
            model_name=self.model_name,
            media=MediaInfo(kind="video", width=width, height=height, frame_count=frame_index),
            detections=detections,
        )

    def count_video_crossing(
        self,
        video_path: Path,
        line_norm: LineNorm,
        classes: list[int] | None = None,
        hysteresis_px: float = 6.0,
    ) -> CountResponseV1:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Cannot open uploaded video")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1
        cap.release()

        line_px = (
            line_norm.x1 * width,
            line_norm.y1 * height,
            line_norm.x2 * width,
            line_norm.y2 * height,
        )

        results = self.model.track(
            str(video_path),
            stream=True,
            persist=True,
            classes=classes,
            verbose=False,
            tracker="bytetrack.yaml",
        )

        prev_side: dict[int, float] = {}
        events: list[CountEvent] = []
        frame_index = 0

        for res in results:
            names = res.names if isinstance(res.names, dict) else {}
            for track_id, class_id, cx, cy in _iter_tracks(res):
                side = _point_side(line_px, cx, cy)
                last = prev_side.get(track_id)
                if last is not None:
                    crosses = (last < -hysteresis_px and side > hysteresis_px) or (
                        last > hysteresis_px and side < -hysteresis_px
                    )
                    if crosses:
                        direction = "in" if last < 0 else "out"
                        events.append(
                            CountEvent(
                                frame_index=frame_index,
                                track_id=track_id,
                                direction=direction,
                                class_id=class_id,
                                class_name=str(names.get(class_id, f"class_{class_id}")),
                            )
                        )
                prev_side[track_id] = side
            frame_index += 1

        if frame_index == 0:
            frame_index = 1

        total_in = sum(1 for e in events if e.direction == "in")
        total_out = sum(1 for e in events if e.direction == "out")
        return CountResponseV1(
            task="count",
            model_name=self.model_name,
            media=MediaInfo(kind="video", width=width, height=height, frame_count=frame_index),
            line_norm=line_norm,
            class_filter=classes or [],
            summary=CounterSummary(
                total_in=total_in,
                total_out=total_out,
                net=total_in - total_out,
                unique_tracks_seen=len(prev_side),
            ),
            events=events,
        )


def _collect_detections(
    results: list,
    frame_index: int,
    width: int,
    height: int,
) -> list[DetectionItem]:
    out: list[DetectionItem] = []
    for res in results:
        names = res.names if isinstance(res.names, dict) else {}
        boxes = res.boxes
        if boxes is None:
            continue

        xyxy = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else np.empty((0, 4))
        conf = boxes.conf.cpu().numpy() if boxes.conf is not None else np.empty((0,))
        cls = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else np.empty((0,))
        track_ids = (
            boxes.id.cpu().numpy().astype(int)
            if getattr(boxes, "id", None) is not None
            else np.array([None] * len(xyxy), dtype=object)
        )

        for i, (x1, y1, x2, y2) in enumerate(xyxy):
            class_id = int(cls[i]) if i < len(cls) else -1
            class_name = str(names.get(class_id, f"class_{class_id}"))
            confidence = float(conf[i]) if i < len(conf) else 0.0
            track_id = int(track_ids[i]) if i < len(track_ids) and track_ids[i] is not None else None
            out.append(
                DetectionItem(
                    frame_index=frame_index,
                    track_id=track_id,
                    class_id=class_id,
                    class_name=class_name,
                    confidence=max(0.0, min(1.0, confidence)),
                    bbox_norm=BBoxNorm(
                        x1=max(0.0, min(1.0, float(x1) / width)),
                        y1=max(0.0, min(1.0, float(y1) / height)),
                        x2=max(0.0, min(1.0, float(x2) / width)),
                        y2=max(0.0, min(1.0, float(y2) / height)),
                    ),
                )
            )
    return out


def _iter_tracks(res) -> list[tuple[int, int, float, float]]:
    boxes = res.boxes
    if boxes is None or boxes.xyxy is None:
        return []
    if getattr(boxes, "id", None) is None or boxes.id is None:
        return []

    xyxy = boxes.xyxy.cpu().numpy()
    ids = boxes.id.cpu().numpy().astype(int)
    cls = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else np.array([-1] * len(ids))
    out: list[tuple[int, int, float, float]] = []
    for i, (x1, y1, x2, y2) in enumerate(xyxy):
        cx = float((x1 + x2) * 0.5)
        cy = float((y1 + y2) * 0.5)
        out.append((int(ids[i]), int(cls[i]), cx, cy))
    return out


def _point_side(line: tuple[float, float, float, float], x: float, y: float) -> float:
    x1, y1, x2, y2 = line
    return (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)


def load_engine() -> VisionEngine:
    model_name = "yolov8n.pt"
    model = YOLO(model_name)
    return VisionEngine(model=model, model_name=model_name)
