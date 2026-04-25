from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import cv2
import requests


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float


def _to_px(box: Box, w: int, h: int) -> tuple[int, int, int, int]:
    x1 = int(max(0, min(w - 1, round(box.x1 * w))))
    y1 = int(max(0, min(h - 1, round(box.y1 * h))))
    x2 = int(max(1, min(w, round(box.x2 * w))))
    y2 = int(max(1, min(h, round(box.y2 * h))))
    return x1, y1, x2, y2


def _jpeg(frame_bgr, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    return bytes(buf)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8002")
    p.add_argument("--mode", choices=("infer", "identify", "observe"), default="observe")
    p.add_argument("--task", choices=("detect", "track"), default="detect")
    p.add_argument("--min-similarity", type=float, default=0.75)
    p.add_argument("--camera-id", default="webcam_0")
    p.add_argument("--zone-id", default="")
    p.add_argument("--source-id", default="")
    p.add_argument("--emit-interval-ms", type=int, default=2000)
    p.add_argument("--every-ms", type=int, default=350)
    p.add_argument("--jpeg-quality", type=int, default=80)
    p.add_argument("--cam-index", type=int, default=0)
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    cap = cv2.VideoCapture(int(args.cam_index))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open webcam index {args.cam_index}")

    last = 0.0
    win = "webcam"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.time()
            if (now - last) * 1000.0 >= float(args.every_ms):
                last = now
                jpg = _jpeg(frame, quality=args.jpeg_quality)
                files = {"file": ("frame.jpg", jpg, "image/jpeg")}
                if args.mode == "infer":
                    url = f"{args.base_url}/v1/infer"
                    data = {"task": args.task, "class_filter": "0"}
                    r = requests.post(url, files=files, data=data, timeout=30)
                    payload = r.json()
                    detections = payload.get("detections", [])
                    if args.show:
                        h, w = frame.shape[:2]
                        for d in detections:
                            b = d.get("bbox_norm") or {}
                            box = Box(float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"]))
                            x1, y1, x2, y2 = _to_px(box, w, h)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                            cv2.putText(
                                frame,
                                f'{d.get("class_name","person")} {float(d.get("confidence",0)):.2f}',
                                (x1, max(15, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 220, 0),
                                1,
                                cv2.LINE_AA,
                            )
                elif args.mode == "identify":
                    url = f"{args.base_url}/v1/identify"
                    data = {
                        "min_similarity": str(args.min_similarity),
                        "frame_stride": "1",
                        "max_items": "50",
                    }
                    r = requests.post(url, files=files, data=data, timeout=60)
                    payload = r.json()
                    items = payload.get("items", [])
                    if args.show:
                        h, w = frame.shape[:2]
                        for it in items:
                            b = it.get("bbox_norm") or {}
                            box = Box(float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"]))
                            x1, y1, x2, y2 = _to_px(box, w, h)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (220, 180, 0), 2)
                            if it.get("matched"):
                                label = it.get("label") or it.get("person_id") or "matched"
                                sim = it.get("similarity")
                                txt = f"{label} {float(sim):.2f}" if sim is not None else str(label)
                            else:
                                sim = it.get("similarity")
                                txt = f"unknown {float(sim):.2f}" if sim is not None else "unknown"
                            cv2.putText(
                                frame,
                                txt,
                                (x1, max(15, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (220, 180, 0),
                                1,
                                cv2.LINE_AA,
                            )
                else:
                    url = f"{args.base_url}/v1/observe"
                    data = {
                        "camera_id": args.camera_id,
                        "zone_id": args.zone_id,
                        "source_id": args.source_id,
                        "emit_interval_ms": str(args.emit_interval_ms),
                        "min_similarity": str(args.min_similarity),
                    }
                    r = requests.post(url, files=files, data=data, timeout=60)
                    payload = r.json()
                    observations = payload.get("observations", [])
                    if observations:
                        print(observations[-1])
                    if args.show:
                        for obs in observations:
                            b = obs.get("bbox") or None
                            if not b or len(b) != 4:
                                continue
                            x1, y1, x2, y2 = [int(v) for v in b]
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
                            person = obs.get("person") or {}
                            label = person.get("label") or "unknown"
                            score = person.get("match_score")
                            txt = f"{label} {float(score):.2f}" if score is not None else str(label)
                            cv2.putText(
                                frame,
                                txt,
                                (x1, max(15, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 200, 255),
                                1,
                                cv2.LINE_AA,
                            )

            if args.show:
                cv2.imshow(win, frame)
                k = cv2.waitKey(1) & 0xFF
                if k == 27 or k == ord("q"):
                    break
            else:
                time.sleep(0.01)
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
