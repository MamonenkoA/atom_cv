from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.candidates import CandidateStore


class CandidateStoreTests(unittest.TestCase):
    def test_limit_and_replace(self):
        ok, _ = cv2.imencode(".webp", np.zeros((64, 64, 3), dtype=np.uint8))
        if not ok:
            self.skipTest("OpenCV build has no WEBP encoder")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = CandidateStore(root / "candidates_db.npz")
            emb1 = np.random.RandomState(0).randn(512).astype(np.float32)
            rec, _, _ = store.match_or_create(emb1, min_similarity=0.99, timestamp="2026-04-28T00:00:00Z", camera_id="cam1")

            img = np.zeros((120, 90, 3), dtype=np.uint8)
            e1 = np.random.RandomState(1).randn(512).astype(np.float32)
            e2 = np.random.RandomState(2).randn(512).astype(np.float32)
            e3 = np.random.RandomState(3).randn(512).astype(np.float32)

            s1 = store.try_add_sample(
                rec.candidate_id,
                timestamp="2026-04-28T00:00:01Z",
                camera_id="cam1",
                now_ms=1,
                person_bgr=img,
                face_bgr=None,
                score=0.10,
                face_score=None,
                sharpness=100.0,
                max_samples=2,
                min_interval_ms=0,
                embedding=e1,
            )
            self.assertIsNotNone(s1)

            s2 = store.try_add_sample(
                rec.candidate_id,
                timestamp="2026-04-28T00:00:02Z",
                camera_id="cam1",
                now_ms=2,
                person_bgr=img,
                face_bgr=None,
                score=0.20,
                face_score=None,
                sharpness=120.0,
                max_samples=2,
                min_interval_ms=0,
                embedding=e2,
            )
            self.assertIsNotNone(s2)

            s3 = store.try_add_sample(
                rec.candidate_id,
                timestamp="2026-04-28T00:00:03Z",
                camera_id="cam1",
                now_ms=3,
                person_bgr=img,
                face_bgr=None,
                score=0.50,
                face_score=None,
                sharpness=130.0,
                max_samples=2,
                min_interval_ms=0,
                embedding=e3,
            )
            self.assertIsNotNone(s3)

            samples = store.list_samples(rec.candidate_id)
            self.assertEqual(len(samples), 2)
            kept_ids = {s.sample_id for s in samples}
            self.assertIn(s2.sample_id, kept_ids)
            self.assertIn(s3.sample_id, kept_ids)

    def test_merge(self):
        ok, _ = cv2.imencode(".webp", np.zeros((64, 64, 3), dtype=np.uint8))
        if not ok:
            self.skipTest("OpenCV build has no WEBP encoder")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = CandidateStore(root / "candidates_db.npz")

            emb_a = np.random.RandomState(10).randn(512).astype(np.float32)
            emb_b = np.random.RandomState(20).randn(512).astype(np.float32)
            a, _, _ = store.match_or_create(emb_a, min_similarity=0.99, timestamp="2026-04-28T00:00:00Z", camera_id="cam1")
            b, _, _ = store.match_or_create(emb_b, min_similarity=0.99, timestamp="2026-04-28T00:00:00Z", camera_id="cam1")

            img = np.zeros((120, 90, 3), dtype=np.uint8)
            sa = store.try_add_sample(
                a.candidate_id,
                timestamp="2026-04-28T00:00:01Z",
                camera_id="cam1",
                now_ms=1,
                person_bgr=img,
                face_bgr=None,
                score=0.30,
                face_score=None,
                sharpness=100.0,
                max_samples=30,
                min_interval_ms=0,
                embedding=np.random.RandomState(11).randn(512).astype(np.float32),
            )
            sb = store.try_add_sample(
                b.candidate_id,
                timestamp="2026-04-28T00:00:02Z",
                camera_id="cam1",
                now_ms=2,
                person_bgr=img,
                face_bgr=None,
                score=0.40,
                face_score=None,
                sharpness=100.0,
                max_samples=30,
                min_interval_ms=0,
                embedding=np.random.RandomState(21).randn(512).astype(np.float32),
            )
            self.assertIsNotNone(sa)
            self.assertIsNotNone(sb)

            out = store.merge(src_candidate_id=a.candidate_id, dst_candidate_id=b.candidate_id, updated_at="2026-04-28T00:00:10Z")
            self.assertIsNotNone(out)

            src_after = store.get(a.candidate_id)
            self.assertIsNotNone(src_after)
            self.assertEqual(src_after.status, "merged")
            self.assertEqual(src_after.merged_into, b.candidate_id)

            dst_samples = store.list_samples(b.candidate_id)
            self.assertEqual(len(dst_samples), 2)
            for s in dst_samples:
                self.assertEqual(s.candidate_id, b.candidate_id)


if __name__ == "__main__":
    unittest.main()

