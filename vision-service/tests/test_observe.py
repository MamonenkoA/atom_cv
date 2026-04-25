from __future__ import annotations

import unittest

from app.observe import TrackManager


class TrackManagerTests(unittest.TestCase):
    def test_emit_interval_blocks_repeats(self):
        mgr = TrackManager()
        now = 1_000
        mgr.upsert_track(10, {"x1": 0.1, "y1": 0.1, "x2": 0.2, "y2": 0.2}, now)

        self.assertTrue(mgr.should_emit(10, "unknown", now, 2000))
        mgr.mark_emitted(10, "unknown", now)
        self.assertFalse(mgr.should_emit(10, "unknown", now + 1000, 2000))
        self.assertTrue(mgr.should_emit(10, "unknown", now + 2000, 2000))

    def test_identity_change_emits_immediately(self):
        mgr = TrackManager()
        now = 1_000
        mgr.upsert_track(7, {"x1": 0.1, "y1": 0.1, "x2": 0.2, "y2": 0.2}, now)
        mgr.mark_emitted(7, "unknown", now)

        self.assertTrue(mgr.should_emit(7, "person_A", now + 200, 2000))

    def test_assign_tracks_sets_track_id(self):
        mgr = TrackManager()
        dets = [
            {"bbox_norm": {"x1": 0.1, "y1": 0.1, "x2": 0.2, "y2": 0.2}},
            {"bbox_norm": {"x1": 0.7, "y1": 0.1, "x2": 0.8, "y2": 0.2}},
        ]
        mgr.assign_tracks(dets, 1_000)
        self.assertIsInstance(dets[0].get("track_id"), int)
        self.assertIsInstance(dets[1].get("track_id"), int)
        self.assertNotEqual(dets[0]["track_id"], dets[1]["track_id"])


if __name__ == "__main__":
    unittest.main()

