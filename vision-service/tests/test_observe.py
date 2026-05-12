from __future__ import annotations

import unittest

from app.observe import PresenceManager, TrackManager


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

    def test_presence_sessions(self):
        mgr = PresenceManager()
        p = {"person_id": "p1", "unknown_id": None, "label": "Ivan", "is_known": True, "threshold_used": 0.75}

        ev1 = mgr.on_seen(
            identity_key="p1",
            person=p,
            timestamp="2026-04-25T00:00:00Z",
            camera_id="cam_1",
            zone_id="zone_a",
            source_id="src_1",
            now=0,
            heartbeat_interval_ms=1000,
        )
        self.assertEqual([e["event_type"] for e in ev1], ["present_started"])

        ev2 = mgr.on_seen(
            identity_key="p1",
            person=p,
            timestamp="2026-04-25T00:00:00Z",
            camera_id="cam_1",
            zone_id="zone_a",
            source_id="src_1",
            now=500,
            heartbeat_interval_ms=1000,
        )
        self.assertEqual(ev2, [])

        ev3 = mgr.on_seen(
            identity_key="p1",
            person=p,
            timestamp="2026-04-25T00:00:01Z",
            camera_id="cam_1",
            zone_id="zone_a",
            source_id="src_1",
            now=1000,
            heartbeat_interval_ms=1000,
        )
        self.assertEqual([e["event_type"] for e in ev3], ["present_heartbeat"])

        ev4 = mgr.sweep(timestamp="2026-04-25T00:00:05Z", now=5000, end_timeout_ms=3000)
        self.assertEqual([e["event_type"] for e in ev4], ["present_ended"])
        self.assertEqual(ev4[0].get("reason"), "timeout")

    def test_presence_moved_between_zones(self):
        mgr = PresenceManager()
        p = {"person_id": None, "unknown_id": "unk_1", "label": "unknown", "is_known": False, "threshold_used": 0.75}

        ev1 = mgr.on_seen(
            identity_key="unk_1",
            person=p,
            timestamp="2026-04-25T00:00:00Z",
            camera_id="cam_1",
            zone_id="zone_a",
            source_id="src_1",
            now=0,
            heartbeat_interval_ms=1000,
        )
        self.assertEqual([e["event_type"] for e in ev1], ["present_started"])

        ev2 = mgr.on_seen(
            identity_key="unk_1",
            person=p,
            timestamp="2026-04-25T00:00:02Z",
            camera_id="cam_1",
            zone_id="zone_b",
            source_id="src_1",
            now=2000,
            heartbeat_interval_ms=1000,
        )
        self.assertEqual([e["event_type"] for e in ev2], ["present_ended", "present_started"])
        self.assertEqual(ev2[0].get("reason"), "moved")


if __name__ == "__main__":
    unittest.main()
