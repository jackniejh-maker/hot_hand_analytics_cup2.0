"""Tests for ingest.opendata. Network tests run only with HOT_HAND_NETWORK_TESTS=1."""
import os
import unittest
from unittest import mock

from ingest import opendata

R = opendata.REMOTE_ROOT
EVENTS = "data/matches/114086/114086_dynamic_events.json"
TRACKING = "data/matches/114086/114086_tracking_data.jsonl.gz"


class Paths(unittest.TestCase):
    def test_rel_normalizes_windows_joins(self):
        joined = os.path.join(R + "data", "matches") + "\\114086/114086_dynamic_events.json"
        self.assertEqual(opendata.rel(joined), EVENTS)

    def test_manifest_is_pinned_and_complete(self):
        m = opendata.manifest()
        self.assertEqual(len(m["ref"]), 40)
        self.assertEqual(sum(p.endswith("_dynamic_events.json") for p in m["files"]), 10)
        self.assertEqual(sum("lfs_sha256" in e for e in m["files"].values()), 10)

    def test_remote_file_system_answers_from_manifest(self):
        self.assertTrue(opendata.isfile(R + EVENTS))
        self.assertFalse(opendata.isfile(R + "data/matches/1/1_dynamic_events.json"))
        self.assertTrue(opendata.isdir(R + "data/matches"))
        self.assertGreater(opendata.getsize(R + TRACKING), 1_000_000)
        self.assertEqual(len([p for p in opendata.walk_files(R + "data/matches") if p.endswith(".gz")]), 10)

    def test_mode_switch(self):
        with mock.patch.dict(os.environ, {"HOT_HAND_DATA": "remote"}):
            self.assertEqual(opendata.root(), R)
        with mock.patch.dict(os.environ, {"HOT_HAND_DATA": "local"}):
            self.assertEqual(opendata.root(), opendata.LOCAL_ROOT)
        with mock.patch.dict(os.environ, {"HOT_HAND_DATA": "bogus"}):
            with self.assertRaises(ValueError):
                opendata.mode()

    def test_size_check_rejects_truncated_payload(self):
        with self.assertRaises(IOError):
            opendata._check(EVENTS, b"{}")


@unittest.skipUnless(os.environ.get("HOT_HAND_NETWORK_TESTS") == "1", "network tests disabled")
class Network(unittest.TestCase):
    def test_events_and_first_tracking_lines(self):
        events = opendata.read_json(R + EVENTS)
        self.assertIn("shots", events)
        with opendata.open_gzip_text(R + TRACKING) as f:
            self.assertTrue(f.readline().startswith('{"frameIdx"'))


if __name__ == "__main__":
    unittest.main()
