#!/usr/bin/env python3
"""Unit tests for cache_bust_xray."""

import json
import tempfile
import unittest
from pathlib import Path

import cache_bust_xray as xray


class TestCacheBustXray(unittest.TestCase):
    def _write_jsonl(self, tmpdir: Path, name: str, rows: list[dict]) -> Path:
        p = tmpdir / name
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return p

    def test_claude_streaming_dedup_and_idle_ttl(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._write_jsonl(
                Path(td),
                "session-abc.jsonl",
                [
                    # Turn 1 streamed twice with same message id -> must NOT double-count
                    {
                        "timestamp": "2026-12-10T10:00:00Z",
                        "message": {
                            "id": "msg_1",
                            "model": "claude-opus-4-6",
                            "usage": {
                                "input_tokens": 10,
                                "cache_creation_input_tokens": 20000,
                                "cache_read_input_tokens": 0,
                                "output_tokens": 50,
                                "cache_creation": {
                                    "ephemeral_1h_input_tokens": 20000,
                                    "ephemeral_5m_input_tokens": 0,
                                },
                            },
                        },
                    },
                    {
                        "timestamp": "2026-12-10T10:00:02Z",
                        "message": {
                            "id": "msg_1",
                            "model": "claude-opus-4-6",
                            "usage": {
                                "input_tokens": 10,
                                "cache_creation_input_tokens": 20000,
                                "cache_read_input_tokens": 0,
                                "output_tokens": 180,
                                "cache_creation": {
                                    "ephemeral_1h_input_tokens": 20000,
                                    "ephemeral_5m_input_tokens": 0,
                                },
                            },
                        },
                    },
                    # Turn 2 warm read 1m later
                    {
                        "timestamp": "2026-12-10T10:01:00Z",
                        "message": {
                            "id": "msg_2",
                            "model": "claude-opus-4-6",
                            "usage": {
                                "input_tokens": 5,
                                "cache_creation_input_tokens": 1200,
                                "cache_read_input_tokens": 20000,
                                "output_tokens": 90,
                                "cache_creation": {
                                    "ephemeral_1h_input_tokens": 1200,
                                    "ephemeral_5m_input_tokens": 0,
                                },
                            },
                        },
                    },
                    # Turn 3 idle > 1h -> full cache rebuild
                    {
                        "timestamp": "2026-12-10T12:15:00Z",
                        "message": {
                            "id": "msg_3",
                            "model": "claude-opus-4-6",
                            "usage": {
                                "input_tokens": 5,
                                "cache_creation_input_tokens": 25000,
                                "cache_read_input_tokens": 0,
                                "output_tokens": 100,
                                "cache_creation": {
                                    "ephemeral_1h_input_tokens": 25000,
                                    "ephemeral_5m_input_tokens": 0,
                                },
                            },
                        },
                    },
                    # Turn 4 mid-session model switch
                    {
                        "timestamp": "2026-12-10T12:16:00Z",
                        "message": {
                            "id": "msg_4",
                            "model": "claude-sonnet-4-6",
                            "usage": {
                                "input_tokens": 5,
                                "cache_creation_input_tokens": 26000,
                                "cache_read_input_tokens": 0,
                                "output_tokens": 70,
                                "cache_creation": {
                                    "ephemeral_5m_input_tokens": 26000,
                                    "ephemeral_1h_input_tokens": 0,
                                },
                            },
                        },
                    },
                    # Compaction boundary + rebuild
                    {"type": "system", "subtype": "compact_boundary", "timestamp": "2026-12-10T12:17:00Z"},
                    {
                        "timestamp": "2026-12-10T12:17:10Z",
                        "message": {
                            "id": "msg_5",
                            "model": "claude-sonnet-4-6",
                            "usage": {
                                "input_tokens": 5,
                                "cache_creation_input_tokens": 12000,
                                "cache_read_input_tokens": 0,
                                "output_tokens": 60,
                                "cache_creation": {
                                    "ephemeral_5m_input_tokens": 12000,
                                    "ephemeral_1h_input_tokens": 0,
                                },
                            },
                        },
                    },
                ],
            )
            turns = xray.parse_claude_file(p)
            self.assertEqual(len(turns), 5)
            self.assertEqual(turns[0].output_tokens, 180)
            rep = xray.analyze_sessions({("claude", "session-abc"): turns}, bust_threshold=5000)
            self.assertEqual(rep["totals"]["turns"], 5)
            self.assertEqual(rep["reasons"]["session_cold_start"]["turns"], 1)
            self.assertEqual(rep["reasons"]["idle_ttl_gt_1h"]["turns"], 1)
            self.assertEqual(rep["reasons"]["idle_ttl_gt_1h"]["tokens"], 25000)
            self.assertEqual(rep["reasons"]["model_switch"]["turns"], 1)
            self.assertEqual(rep["reasons"]["compaction_rebuild"]["turns"], 1)
            self.assertEqual(rep["summary"]["avoidable_bust_turns"], 3)

    def test_codex_parsing_and_prefix_bust(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._write_jsonl(
                Path(td),
                "rollout-2026-12-10-test.jsonl",
                [
                    {
                        "timestamp": "2026-12-10T10:00:00Z",
                        "type": "world_state",
                        "payload": {"state": {"collaboration_mode": {"model": "gpt-6-luna"}}},
                    },
                    {
                        "timestamp": "2026-12-10T10:00:01Z",
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "info": {
                                "total_token_usage": {"input_tokens": 20000, "cached_input_tokens": 0, "output_tokens": 50},
                                "last_token_usage": {"input_tokens": 20000, "cached_input_tokens": 0, "output_tokens": 50},
                            },
                        },
                    },
                    # Duplicate total_token_usage snapshot should be skipped
                    {
                        "timestamp": "2026-12-10T10:00:02Z",
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "info": {
                                "total_token_usage": {"input_tokens": 20000, "cached_input_tokens": 0, "output_tokens": 50},
                                "last_token_usage": {"input_tokens": 20000, "cached_input_tokens": 0, "output_tokens": 50},
                            },
                        },
                    },
                    # Warm turn
                    {
                        "timestamp": "2026-12-10T10:00:10Z",
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "info": {
                                "total_token_usage": {"input_tokens": 41000, "cached_input_tokens": 19500, "output_tokens": 100},
                                "last_token_usage": {"input_tokens": 21000, "cached_input_tokens": 19500, "output_tokens": 50},
                            },
                        },
                    },
                    # Mid-session prefix bust (cached drops to 1000 out of 22000)
                    {
                        "timestamp": "2026-12-10T10:00:30Z",
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "info": {
                                "total_token_usage": {"input_tokens": 63000, "cached_input_tokens": 20500, "output_tokens": 160},
                                "last_token_usage": {"input_tokens": 22000, "cached_input_tokens": 1000, "output_tokens": 60},
                            },
                        },
                    },
                ],
            )
            turns = xray.parse_codex_file(p)
            self.assertEqual(len(turns), 3)
            rep = xray.analyze_sessions({("codex", "rollout-test"): turns}, bust_threshold=5000)
            self.assertEqual(rep["reasons"]["session_cold_start"]["turns"], 1)
            self.assertEqual(rep["reasons"]["prefix_bust_mid_session"]["turns"], 1)
            self.assertEqual(rep["reasons"]["prefix_bust_mid_session"]["tokens"], 21000)
            out = xray.render_report(rep)
            self.assertIn("THE CACHE-HIT ILLUSION", out)
            self.assertIn("prefix_bust_mid_session", out)


if __name__ == "__main__":
    unittest.main()
