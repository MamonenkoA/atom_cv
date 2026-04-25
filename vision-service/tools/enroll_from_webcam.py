from __future__ import annotations

import argparse

import cv2
import requests


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8002")
    p.add_argument("--label", required=True)
    p.add_argument("--cam-index", type=int, default=0)
    p.add_argument("--jpeg-quality", type=int, default=90)
    args = p.parse_args()

    cap = cv2.VideoCapture(int(args.cam_index))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open webcam index {args.cam_index}")

    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Cannot read frame from webcam")

    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)])
    if not ok:
        raise SystemExit("Failed to encode JPEG")

    files = {"file": ("enroll.jpg", bytes(buf), "image/jpeg")}
    data = {"label": args.label}
    r = requests.post(f"{args.base_url}/v1/people/enroll", files=files, data=data, timeout=120)
    r.raise_for_status()
    print(r.json())


if __name__ == "__main__":
    main()

