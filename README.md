# cache-bust-xray

Zero-dependency prompt-cache forensics for **Claude Code** (`~/.claude/projects`) and **Codex** (`~/.codex/sessions`) local JSONL transcripts.

A 97% token cache-hit rate looks healthy until you price the asymmetry:
- Claude `1h` cache writes cost **20x** cache reads (`2.0x` vs `0.1x` base input).
- Claude `5m` cache writes cost **12.5x** cache reads (`1.25x` vs `0.1x`).
- OpenAI/Codex uncached input costs **10x** cached reads.

One idle session resumed after the TTL window expires — or one mid-session model switch — silently rewrites a 200k–500k prefix at full write price. `cache-bust-xray` scans all your local sessions in under a second and shows **which exact turns** caused the spend.

## 30-Second Quickstart

```bash
git clone https://github.com/mitzcore/cache-bust-xray.git
cd cache-bust-xray
python3 cache_bust_xray.py
```

No `pip install`, no API keys, no network calls. Standard library Python 3.10+.

## Usage

```bash
# Audit both Claude Code (~/.claude/projects) and Codex (~/.codex/sessions)
python3 cache_bust_xray.py

# Audit only one harness
python3 cache_bust_xray.py --claude-only
python3 cache_bust_xray.py --codex-only

# Audit specific files or directories
python3 cache_bust_xray.py ~/.claude/projects/my-repo --top 15

# Machine-readable JSON output for CI or dashboards
python3 cache_bust_xray.py --json > cache-report.json
```

## Real Output Example (278 Local Sessions, 15,755 Turns)

```text
cache-bust-xray v0.1.0  |  Prompt-Cache Forensics
========================================================================
Scanned: 278 sessions  |  15,755 unique turns  |  3.09B prompt tokens

1) THE CACHE-HIT ILLUSION (TOKENS vs REAL INPUT COST)
   Token cache hit rate :  97.56%  (read 3.01B / write 59.19M / uncached 16.08M)
   Input cost share     : writes  24.9%  |  reads  71.3%  |  uncached   3.8%
   Claude write tiers   : 1h tier (20x read) = 41.31M  |  5m tier (12.5x read) = 17.88M
   Non-growth cache busts: 273 turns (1.73% of turns) -> 26.98M tokens (35.9% of all writes, ~$172.19 est. list API)

2) BREAKDOWN BY AGENT HARNESS
   claude     249 sessions | 12,301 turns | hit 97.82% | write+uncached cost share  28.3%
   codex       29 sessions |  3,454 turns | hit 95.69% | write+uncached cost share  31.0%

3) LARGE CACHE REBUILDS (>= 5k TOKENS) BY ROOT CAUSE
   context_growth_write      2,161 turns  |    22.03M tok  (29.3% of writes)  |  ~$ 129.71
   idle_ttl_gt_1h               88 turns  |    15.77M tok  (21.0% of writes)  |  ~$ 114.15
   compaction_rebuild          102 turns  |     5.93M tok  ( 7.9% of writes)  |  ~$  47.63
   session_cold_start          130 turns  |     4.33M tok  ( 5.8% of writes)  |  ~$  30.66
   prefix_bust_mid_session      45 turns  |     2.52M tok  ( 3.3% of writes)  |  ~$   4.15
   idle_ttl_5m_to_1h            31 turns  |     1.84M tok  ( 2.5% of writes)  |  ~$   2.51
   model_switch                  7 turns  |    920.0k tok  ( 1.2% of writes)  |  ~$   3.74
```

## What It Classifies

1. **`idle_ttl_gt_1h` / `idle_ttl_5m_to_1h`**: Resuming an old thread after the prompt-cache TTL expired, rewriting the whole conversation prefix.
2. **`compaction_rebuild`**: Re-seeding cache after auto-compact or `/compact`.
3. **`model_switch`**: Changing models mid-thread (invalidates the prior model's prefix cache).
4. **`prefix_bust_mid_session`**: Cached reads dropped >50% vs prior turn context without an idle timeout (usually dynamic system prompts, injected timestamps, or changing MCP tool schemas).
5. **`session_cold_start`**: Expected Turn 1 cache creation.
6. **`context_growth_write`**: Normal incremental writes as new tool output appends to the conversation.

Streaming assistant chunks are deduplicated by `(session, message.id / requestId)` for Claude Code and by `total_token_usage` snapshots for Codex so nothing is double-counted.

## Install as a Claude Code / Codex Skill

```bash
mkdir -p ~/.claude/skills/cache-bust-xray
cp SKILL.md cache_bust_xray.py ~/.claude/skills/cache-bust-xray/
```

Then ask your agent: *"Run cache-bust-xray on my recent sessions and tell me where I'm losing prompt cache."*

## Run Tests

```bash
python3 -m unittest discover -v
```

## License

MIT
