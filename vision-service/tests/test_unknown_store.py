from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.unknowns import UnknownStore


class UnknownStoreTests(unittest.TestCase):
    def test_match_or_create_and_persist(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "unknowns.npz"
            store = UnknownStore(db)

            e1 = np.zeros((8,), dtype=np.float32)
            e1[0] = 1.0
            r1, sim1, created1 = store.match_or_create(
                e1,
                min_similarity=0.9,
                timestamp="2026-04-25T00:00:00Z",
                camera_id="cam_1",
                mode="best",
            )
            self.assertTrue(created1)
            self.assertIsNone(sim1)
            self.assertTrue(r1.unknown_id.startswith("unk_"))
            self.assertEqual(int(r1.embeddings.shape[0]), 1)

            e2 = np.zeros((8,), dtype=np.float32)
            e2[0] = 0.999
            r2, sim2, created2 = store.match_or_create(
                e2,
                min_similarity=0.9,
                timestamp="2026-04-25T00:00:02Z",
                camera_id="cam_1",
                mode="best",
            )
            self.assertFalse(created2)
            self.assertEqual(r2.unknown_id, r1.unknown_id)
            self.assertIsNotNone(sim2)
            self.assertGreaterEqual(float(sim2), 0.9)
            self.assertEqual(int(r2.embeddings.shape[0]), 2)

            store2 = UnknownStore(db)
            got = store2.get(r1.unknown_id)
            self.assertIsNotNone(got)
            self.assertEqual(int(got.embeddings.shape[0]), 2)
            self.assertEqual(got.last_camera_id, "cam_1")

    def test_add_sample_image(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "unknowns.npz"
            store = UnknownStore(db)
            e1 = np.zeros((8,), dtype=np.float32)
            e1[0] = 1.0
            r1, _, _ = store.match_or_create(
                e1,
                min_similarity=0.9,
                timestamp="2026-04-25T00:00:00Z",
                camera_id="cam_1",
                mode="best",
            )
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            img[:, :, 2] = 255
            s = store.add_sample_image(
                r1.unknown_id,
                img,
                timestamp="2026-04-25T00:00:01Z",
                camera_id="cam_1",
                now_ms=10_000,
            )
            self.assertIsNotNone(s)
            samples = store.list_samples(r1.unknown_id, limit=10)
            self.assertGreaterEqual(len(samples), 1)
            self.assertTrue((Path(td) / samples[0].rel_path).is_file())

    def test_profile_persist(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "unknowns.npz"
            store = UnknownStore(db)
            e1 = np.zeros((8,), dtype=np.float32)
            e1[0] = 1.0
            r1, _, _ = store.match_or_create(
                e1,
                min_similarity=0.9,
                timestamp="2026-04-25T00:00:00Z",
                camera_id="cam_1",
                mode="best",
            )
            updated = store.set_profile(r1.unknown_id, note="VIP", tags=["vip", "vip", "blacklist"], action="alert")
            self.assertIsNotNone(updated)
            self.assertEqual(updated.note, "VIP")
            self.assertEqual(list(updated.tags), ["vip", "blacklist"])
            self.assertEqual(updated.action, "alert")

            store2 = UnknownStore(db)
            got = store2.get(r1.unknown_id)
            self.assertIsNotNone(got)
            self.assertEqual(got.note, "VIP")
            self.assertEqual(list(got.tags), ["vip", "blacklist"])
            self.assertEqual(got.action, "alert")


if __name__ == "__main__":
    unittest.main()
