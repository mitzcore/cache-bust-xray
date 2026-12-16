---
name: cache-bust-xray
description: Audit local Claude Code and Codex JSONL session transcripts for silent prompt-cache invalidations, idle TTL cliffs (5m/1h), compaction rebuilds, and mid-session model switches.
---

# Skill: `cache-bust-xray`

Run zero-dependency prompt-cache forensics on the user's local coding agent logs to expose the gap between headline token cache-hit rate and real input cost share.

## Command

```bash
python3 cache_bust_xray.py
```

Useful flags:
- `--claude-only` or `--codex-only`
- `--threshold 5000` (minimum write tokens to classify as a large rebuild)
- `--top 10` (worst single-turn busts)
- `--json` (structured report)

## Reporting Guidance

1. Contrast headline token cache-hit rate against actual input cost share (writes cost 12.5x–20x reads on Claude, 10x on Codex).
2. Highlight the top avoidable root causes (`idle_ttl_gt_1h`, `model_switch`, `prefix_bust_mid_session`, `compaction_rebuild`).
3. Recommend concrete workflow fixes (compact or fresh thread before resuming >1h idle sessions with large context; spawn a subagent instead of switching models mid-thread; keep MCP tool lists static).
