from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.identity import IdentityStore


class IdentityStoreTests(unittest.TestCase):
    def test_enroll_many_and_match_best(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "db.npz"
            store = IdentityStore(db)

            a1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            a2 = np.array([0.8, 0.2, 0.0], dtype=np.float32)
            rec = store.enroll_many([a1, a2], label="Alice", person_id=None)
            self.assertEqual(rec.label, "Alice")
            self.assertEqual(int(rec.embeddings.shape[0]), 2)

            q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            found, sim = store.match(q, min_similarity=0.1, mode="best")
            self.assertIsNotNone(found)
            self.assertEqual(found.person_id, rec.person_id)
            self.assertIsNotNone(sim)
            self.assertGreater(sim, 0.9)

    def test_match_unknown_returns_score(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "db.npz"
            store = IdentityStore(db)
            store.enroll_many([np.array([1.0, 0.0, 0.0], dtype=np.float32)], label="Alice", person_id=None)

            q = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
            found, sim = store.match(q, min_similarity=0.99, mode="best")
            self.assertIsNone(found)
            self.assertIsNotNone(sim)


if __name__ == "__main__":
    unittest.main()

