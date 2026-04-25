from __future__ import annotations

import argparse
import io
import sys

import requests
from PIL import Image


def make_jpeg(w: int = 640, h: int = 480) -> bytes:
    img = Image.new("RGB", (w, h), (0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8002")
    args = p.parse_args()

    base = args.base_url.rstrip("/")

    r = requests.get(f"{base}/health", timeout=10)
    r.raise_for_status()

    r = requests.get(f"{base}/v1/people", timeout=10)
    r.raise_for_status()
    assert "people" in r.json()

    jpg = make_jpeg()

    files = {"file": ("frame.jpg", jpg, "image/jpeg")}
    data = {
        "camera_id": "smoke_cam",
        "zone_id": "smoke_zone",
        "source_id": "smoke_source",
        "job_id": "smoke_job",
        "emit_interval_ms": "2000",
        "min_similarity": "0.75",
        "match_mode": "best",
        "meta": '{"smoke": true}',
    }

    r = requests.post(f"{base}/v1/observe", files=files, data=data, timeout=60)
    r.raise_for_status()
    payload = r.json()
    assert "observations" in payload

    r = requests.post(f"{base}/v1/identify", files=files, data=data | {"max_items": "10", "frame_stride": "1"}, timeout=60)
    r.raise_for_status()
    payload = r.json()
    assert "items" in payload
    assert "observations" in payload

    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

