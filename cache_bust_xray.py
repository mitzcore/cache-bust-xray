#!/usr/bin/env python3
"""cache-bust-xray: Zero-dependency prompt-cache forensics for Claude Code and Codex logs.

Finds silent prompt-cache invalidations, idle TTL cliffs (5m / 1h), mid-session model
switches, and compaction prefix rebuilds in local agent JSONL transcripts.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

VERSION = "0.1.0"

# Relative input token price multipliers (normalized to 1.0x uncached input)
# Anthropic Claude pricing ratios:
#   uncached input = 1.0x, 5m cache write = 1.25x, 1h cache write = 2.0x, cache read = 0.1x
# OpenAI / Codex pricing ratios:
#   uncached input = 1.0x, cached input = 0.1x (approximate standard cached discount)
CLAUDE_MULT = {"input": 1.0, "write_5m": 1.25, "write_1h": 2.0, "read": 0.1}
CODEX_MULT = {"input": 1.0, "write": 1.0, "read": 0.1}

# Approximate reference $/MTok base input prices for optional USD estimates
MODEL_BASE_INPUT_USD_PER_M = {
    "opus": 5.0,
    "sonnet": 3.0,
    "haiku": 1.0,
    "gpt-5": 1.25,
    "gpt-6": 2.0,
    "o3": 2.0,
    "o4": 1.1,
}


@dataclass
class TurnRecord:
    source: str  # "claude" or "codex"
    session_id: str
    ts: float
    model: str
    input_tokens: int
    cache_write_tokens: int
    cache_write_5m: int
    cache_write_1h: int
    cache_read_tokens: int
    output_tokens: int
    compacted_before: bool = False


@dataclass
class CacheBustEvent:
    source: str
    session_id: str
    timestamp_iso: str
    reason: str
    model: str
    prev_model: str
    idle_seconds: float | None
    prev_context_tokens: int
    cache_read_tokens: int
    busted_tokens: int
    write_tier: str  # "1h", "5m", or "uncached"
    cost_multiplier_vs_read: float


def parse_iso_ts(val: Any) -> float | None:
    if not val or not isinstance(val, str):
        return None
    try:
        return datetime.fromisoformat(val.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    h = s // 3600
    m = (s % 3600) // 60
    if h < 24:
        return f"{h}h{m:02d}m"
    d = h // 24
    return f"{d}d{h % 24}h"


def fmt_tokens(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def estimate_base_usd_per_m(model: str) -> float:
    low = (model or "").lower()
    for key, price in MODEL_BASE_INPUT_USD_PER_M.items():
        if key in low:
            return price
    return 3.0


def parse_claude_file(path: Path) -> list[TurnRecord]:
    """Parse one Claude Code JSONL session, deduplicating streaming chunks by message/request id."""
    session_id = path.stem
    dedup: dict[str, TurnRecord] = {}
    order: list[str] = []
    saw_compact = False
    seq_idx = 0

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev_type = obj.get("type")
            subtype = obj.get("subtype")
            if ev_type == "system" and subtype in ("compact_boundary", "microcompact_boundary"):
                saw_compact = True
                continue
            if obj.get("isCompactSummary"):
                saw_compact = True

            msg = obj.get("message")
            if not isinstance(msg, dict):
                continue
            usage = msg.get("usage")
            if not isinstance(usage, dict):
                continue

            inp = int(usage.get("input_tokens") or 0)
            cc = int(usage.get("cache_creation_input_tokens") or 0)
            cr = int(usage.get("cache_read_input_tokens") or 0)
            out = int(usage.get("output_tokens") or 0)
            if inp == 0 and cc == 0 and cr == 0 and out == 0:
                continue

            cc_detail = usage.get("cache_creation")
            if isinstance(cc_detail, dict):
                c5 = int(cc_detail.get("ephemeral_5m_input_tokens") or 0)
                c1 = int(cc_detail.get("ephemeral_1h_input_tokens") or 0)
            else:
                c5, c1 = 0, 0
            # If detailed split isn't present, attribute cc to 5m tier by default
            if cc > 0 and (c5 + c1) == 0:
                c5 = cc

            key = str(msg.get("id") or obj.get("requestId") or obj.get("uuid") or f"line-{seq_idx}")
            seq_idx += 1
            ts = parse_iso_ts(obj.get("timestamp")) or 0.0
            model = str(msg.get("model") or "")

            existing = dedup.get(key)
            if existing is None:
                order.append(key)
                dedup[key] = TurnRecord(
                    source="claude",
                    session_id=session_id,
                    ts=ts,
                    model=model,
                    input_tokens=inp,
                    cache_write_tokens=cc,
                    cache_write_5m=c5,
                    cache_write_1h=c1,
                    cache_read_tokens=cr,
                    output_tokens=out,
                    compacted_before=saw_compact,
                )
                saw_compact = False
            else:
                # Streaming chunks share the same message id; keep the richest/final counts
                existing.ts = ts or existing.ts
                existing.model = model or existing.model
                existing.input_tokens = max(existing.input_tokens, inp)
                existing.cache_write_tokens = max(existing.cache_write_tokens, cc)
                existing.cache_write_5m = max(existing.cache_write_5m, c5)
                existing.cache_write_1h = max(existing.cache_write_1h, c1)
                existing.cache_read_tokens = max(existing.cache_read_tokens, cr)
                existing.output_tokens = max(existing.output_tokens, out)

    turns = [dedup[k] for k in order]
    turns.sort(key=lambda t: t.ts)
    return turns


def parse_codex_file(path: Path) -> list[TurnRecord]:
    """Parse one Codex JSONL session via event_msg token_count records."""
    session_id = path.stem
    turns: list[TurnRecord] = []
    current_model = ""
    saw_compact = False
    last_total_sig: tuple[int, int, int] | None = None

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev_type = obj.get("type")
            payload = obj.get("payload")
            if ev_type == "compacted":
                saw_compact = True
                continue
            if not isinstance(payload, dict):
                continue

            if ev_type == "world_state":
                cm = ((payload.get("state") or {}).get("collaboration_mode") or {})
                if cm.get("model"):
                    current_model = str(cm["model"])
                continue
            if ev_type == "turn_context" and payload.get("model"):
                current_model = str(payload["model"])
                continue

            if ev_type == "event_msg" and payload.get("type") == "token_count":
                info = payload.get("info")
                if not isinstance(info, dict):
                    continue
                tot = info.get("total_token_usage") or {}
                sig = (
                    int(tot.get("input_tokens") or 0),
                    int(tot.get("cached_input_tokens") or 0),
                    int(tot.get("output_tokens") or 0),
                )
                if sig == last_total_sig:
                    continue
                last_total_sig = sig

                last = info.get("last_token_usage") or {}
                inp_total = int(last.get("input_tokens") or 0)
                cached = int(last.get("cached_input_tokens") or 0)
                cw = int(last.get("cache_write_input_tokens") or 0)
                out = int(last.get("output_tokens") or 0)
                if inp_total == 0 and cached == 0 and out == 0:
                    continue

                uncached = max(0, inp_total - cached)
                ts = parse_iso_ts(obj.get("timestamp")) or 0.0
                turns.append(
                    TurnRecord(
                        source="codex",
                        session_id=session_id,
                        ts=ts,
                        model=current_model or "codex",
                        input_tokens=uncached,
                        cache_write_tokens=cw,
                        cache_write_5m=cw,
                        cache_write_1h=0,
                        cache_read_tokens=cached,
                        output_tokens=out,
                        compacted_before=saw_compact,
                    )
                )
                saw_compact = False

    turns.sort(key=lambda t: t.ts)
    return turns


def detect_file_source(path: Path) -> str:
    s = str(path)
    if "/.codex/" in s or path.name.startswith("rollout-"):
        return "codex"
    return "claude"


def discover_files(
    paths: list[str] | None,
    include_claude: bool,
    include_codex: bool,
) -> list[Path]:
    found: list[Path] = []
    if paths:
        for raw in paths:
            p = Path(os.path.expanduser(raw))
            if p.is_file():
                found.append(p)
            elif p.is_dir():
                found.extend(sorted(p.rglob("*.jsonl")))
            else:
                for m in sorted(glob.glob(os.path.expanduser(raw), recursive=True)):
                    mp = Path(m)
                    if mp.is_file():
                        found.append(mp)
        return found

    if include_claude:
        cdir = Path(os.path.expanduser("~/.claude/projects"))
        if cdir.is_dir():
            found.extend(sorted(cdir.rglob("*.jsonl")))
    if include_codex:
        xdir = Path(os.path.expanduser("~/.codex/sessions"))
        if xdir.is_dir():
            found.extend(sorted(xdir.rglob("*.jsonl")))
    return found


def analyze_sessions(
    all_turns_by_session: dict[tuple[str, str], list[TurnRecord]],
    bust_threshold: int = 5000,
    idle_5m_sec: int = 300,
    idle_1h_sec: int = 3600,
) -> dict[str, Any]:
    totals = {
        "sessions": 0,
        "turns": 0,
        "input_tokens": 0,
        "cache_write_tokens": 0,
        "cache_write_5m": 0,
        "cache_write_1h": 0,
        "cache_read_tokens": 0,
        "output_tokens": 0,
        "cost_units_read": 0.0,
        "cost_units_write": 0.0,
        "cost_units_uncached": 0.0,
        "est_usd_read": 0.0,
        "est_usd_write": 0.0,
        "est_usd_uncached": 0.0,
    }
    by_source: dict[str, dict[str, Any]] = {}
    reasons: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"turns": 0, "tokens": 0, "cost_units": 0.0, "est_usd": 0.0}
    )
    events: list[CacheBustEvent] = []

    for (source, session_id), turns in all_turns_by_session.items():
        if not turns:
            continue
        totals["sessions"] += 1
        src_bucket = by_source.setdefault(
            source,
            {
                "sessions": 0,
                "turns": 0,
                "input_tokens": 0,
                "cache_write_tokens": 0,
                "cache_read_tokens": 0,
                "cost_units_read": 0.0,
                "cost_units_write": 0.0,
                "cost_units_uncached": 0.0,
            },
        )
        src_bucket["sessions"] += 1

        prev_ts: float | None = None
        prev_model = ""
        prev_ctx = 0

        for idx, t in enumerate(turns):
            totals["turns"] += 1
            totals["input_tokens"] += t.input_tokens
            totals["cache_write_tokens"] += t.cache_write_tokens
            totals["cache_write_5m"] += t.cache_write_5m
            totals["cache_write_1h"] += t.cache_write_1h
            totals["cache_read_tokens"] += t.cache_read_tokens
            totals["output_tokens"] += t.output_tokens

            src_bucket["turns"] += 1
            src_bucket["input_tokens"] += t.input_tokens
            src_bucket["cache_write_tokens"] += t.cache_write_tokens
            src_bucket["cache_read_tokens"] += t.cache_read_tokens

            base_usd = estimate_base_usd_per_m(t.model) / 1_000_000.0
            if source == "claude":
                u_read = t.cache_read_tokens * CLAUDE_MULT["read"]
                u_write = (
                    t.cache_write_5m * CLAUDE_MULT["write_5m"]
                    + t.cache_write_1h * CLAUDE_MULT["write_1h"]
                )
                u_uncached = t.input_tokens * CLAUDE_MULT["input"]
                busted_toks = t.cache_write_tokens
                write_tier = "1h" if t.cache_write_1h >= t.cache_write_5m and t.cache_write_1h > 0 else "5m"
                mult_vs_read = (CLAUDE_MULT["write_1h"] if write_tier == "1h" else CLAUDE_MULT["write_5m"]) / CLAUDE_MULT["read"]
                turn_bust_units = u_write
            else:
                u_read = t.cache_read_tokens * CODEX_MULT["read"]
                u_write = t.cache_write_tokens * CODEX_MULT["write"]
                u_uncached = t.input_tokens * CODEX_MULT["input"]
                busted_toks = t.input_tokens + t.cache_write_tokens
                write_tier = "uncached"
                mult_vs_read = CODEX_MULT["input"] / CODEX_MULT["read"]
                turn_bust_units = u_uncached + u_write

            totals["cost_units_read"] += u_read
            totals["cost_units_write"] += u_write
            totals["cost_units_uncached"] += u_uncached
            totals["est_usd_read"] += u_read * base_usd
            totals["est_usd_write"] += u_write * base_usd
            totals["est_usd_uncached"] += u_uncached * base_usd

            src_bucket["cost_units_read"] += u_read
            src_bucket["cost_units_write"] += u_write
            src_bucket["cost_units_uncached"] += u_uncached

            ctx_now = t.input_tokens + t.cache_write_tokens + t.cache_read_tokens
            gap = (t.ts - prev_ts) if (prev_ts and t.ts and t.ts >= prev_ts) else None

            if busted_toks >= bust_threshold:
                if idx == 0:
                    reason = "session_cold_start"
                elif t.compacted_before:
                    reason = "compaction_rebuild"
                elif prev_model and t.model and t.model != prev_model:
                    reason = "model_switch"
                elif gap is not None and gap > idle_1h_sec:
                    reason = "idle_ttl_gt_1h"
                elif gap is not None and gap > idle_5m_sec and (source == "codex" or t.cache_write_5m > 0 or t.cache_read_tokens < prev_ctx * 0.5):
                    reason = "idle_ttl_5m_to_1h"
                elif prev_ctx > 10_000 and t.cache_read_tokens < prev_ctx * 0.5:
                    reason = "prefix_bust_mid_session"
                else:
                    reason = "context_growth_write"

                reasons[reason]["turns"] += 1
                reasons[reason]["tokens"] += busted_toks
                reasons[reason]["cost_units"] += turn_bust_units
                reasons[reason]["est_usd"] += turn_bust_units * base_usd

                if reason != "context_growth_write":
                    ts_iso = (
                        datetime.fromtimestamp(t.ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                        if t.ts > 0
                        else "unknown"
                    )
                    events.append(
                        CacheBustEvent(
                            source=source,
                            session_id=session_id[:12],
                            timestamp_iso=ts_iso,
                            reason=reason,
                            model=t.model or "unknown",
                            prev_model=prev_model or "-",
                            idle_seconds=gap,
                            prev_context_tokens=prev_ctx,
                            cache_read_tokens=t.cache_read_tokens,
                            busted_tokens=busted_toks,
                            write_tier=write_tier,
                            cost_multiplier_vs_read=round(mult_vs_read, 1),
                        )
                    )

            prev_ts = t.ts or prev_ts
            prev_model = t.model or prev_model
            prev_ctx = ctx_now

    total_prompt_tokens = totals["input_tokens"] + totals["cache_write_tokens"] + totals["cache_read_tokens"]
    hit_rate = (totals["cache_read_tokens"] / total_prompt_tokens * 100.0) if total_prompt_tokens else 0.0
    total_units = totals["cost_units_read"] + totals["cost_units_write"] + totals["cost_units_uncached"]

    totals["total_prompt_tokens"] = total_prompt_tokens
    totals["token_cache_hit_rate_pct"] = round(hit_rate, 2)
    totals["cost_share_read_pct"] = round(totals["cost_units_read"] / total_units * 100.0, 1) if total_units else 0.0
    totals["cost_share_write_pct"] = round(totals["cost_units_write"] / total_units * 100.0, 1) if total_units else 0.0
    totals["cost_share_uncached_pct"] = round(totals["cost_units_uncached"] / total_units * 100.0, 1) if total_units else 0.0

    # Avoidable busts = idle TTL + model switch + prefix bust + compaction
    avoidable_keys = ("idle_ttl_gt_1h", "idle_ttl_5m_to_1h", "model_switch", "prefix_bust_mid_session", "compaction_rebuild")
    avoidable_turns = sum(reasons[k]["turns"] for k in avoidable_keys if k in reasons)
    avoidable_tokens = sum(reasons[k]["tokens"] for k in avoidable_keys if k in reasons)
    avoidable_units = sum(reasons[k]["cost_units"] for k in avoidable_keys if k in reasons)
    avoidable_usd = sum(reasons[k]["est_usd"] for k in avoidable_keys if k in reasons)
    total_nonread_tokens = totals["cache_write_tokens"] + totals["input_tokens"]

    summary = {
        "avoidable_bust_turns": avoidable_turns,
        "avoidable_bust_turn_pct": round(avoidable_turns / max(1, totals["turns"]) * 100.0, 2),
        "avoidable_bust_tokens": avoidable_tokens,
        "avoidable_share_of_writes_pct": round(avoidable_tokens / max(1, total_nonread_tokens) * 100.0, 1),
        "avoidable_share_of_input_cost_pct": round(avoidable_units / max(1e-9, total_units) * 100.0, 1),
        "avoidable_est_usd": round(avoidable_usd, 2),
    }

    events.sort(key=lambda e: e.busted_tokens, reverse=True)
    return {
        "version": VERSION,
        "totals": totals,
        "summary": summary,
        "by_source": by_source,
        "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1]["tokens"])),
        "top_events": [asdict(e) for e in events],
    }


def render_report(report: dict[str, Any], top_n: int = 8) -> str:
    t = report["totals"]
    s = report["summary"]
    lines = []
    lines.append(f"cache-bust-xray v{report['version']}  |  Prompt-Cache Forensics")
    lines.append("=" * 72)
    lines.append(
        f"Scanned: {t['sessions']} sessions  |  {t['turns']:,} unique turns  |  "
        f"{fmt_tokens(t['total_prompt_tokens'])} prompt tokens"
    )
    lines.append("")
    lines.append("1) THE CACHE-HIT ILLUSION (TOKENS vs REAL INPUT COST)")
    lines.append(
        f"   Token cache hit rate : {t['token_cache_hit_rate_pct']:6.2f}%  "
        f"(read {fmt_tokens(t['cache_read_tokens'])} / write {fmt_tokens(t['cache_write_tokens'])} / uncached {fmt_tokens(t['input_tokens'])})"
    )
    lines.append(
        f"   Input cost share     : writes {t['cost_share_write_pct']:5.1f}%  |  "
        f"reads {t['cost_share_read_pct']:5.1f}%  |  uncached {t['cost_share_uncached_pct']:5.1f}%"
    )
    if t["cache_write_1h"] or t["cache_write_5m"]:
        lines.append(
            f"   Claude write tiers   : 1h tier (20x read) = {fmt_tokens(t['cache_write_1h'])}  |  "
            f"5m tier (12.5x read) = {fmt_tokens(t['cache_write_5m'])}"
        )
    lines.append(
        f"   Non-growth cache busts: {s['avoidable_bust_turns']:,} turns ({s['avoidable_bust_turn_pct']:.2f}% of turns) "
        f"-> {fmt_tokens(s['avoidable_bust_tokens'])} tokens ({s['avoidable_share_of_writes_pct']:.1f}% of all writes, "
        f"~${s['avoidable_est_usd']:,.2f} est. list API)"
    )

    if len(report["by_source"]) > 1:
        lines.append("")
        lines.append("2) BREAKDOWN BY AGENT HARNESS")
        for src, b in report["by_source"].items():
            tot_p = b["input_tokens"] + b["cache_write_tokens"] + b["cache_read_tokens"]
            hr = (b["cache_read_tokens"] / tot_p * 100.0) if tot_p else 0.0
            tu = b["cost_units_read"] + b["cost_units_write"] + b["cost_units_uncached"]
            non_read_cost = ((b["cost_units_write"] + b["cost_units_uncached"]) / tu * 100.0) if tu else 0.0
            lines.append(
                f"   {src:8s}  {b['sessions']:4d} sessions | {b['turns']:6,d} turns | "
                f"hit {hr:5.2f}% | write+uncached cost share {non_read_cost:5.1f}%"
            )

    lines.append("")
    lines.append("3) LARGE CACHE REBUILDS (>= 5k TOKENS) BY ROOT CAUSE")
    total_nonread = max(1, t["cache_write_tokens"] + t["input_tokens"])
    for reason, stats in report["reasons"].items():
        share = stats["tokens"] / total_nonread * 100.0
        lines.append(
            f"   {reason:24s}  {stats['turns']:5,d} turns  |  {fmt_tokens(stats['tokens']):>8s} tok  "
            f"({share:4.1f}% of writes)  |  ~${stats['est_usd']:7.2f}"
        )

    events = [e for e in report["top_events"] if e["reason"] != "session_cold_start"][:top_n]
    if events:
        lines.append("")
        lines.append(f"4) TOP {len(events)} WORST SINGLE-TURN CACHE BUSTS")
        for e in events:
            lines.append(
                f"   [{e['source']:6s}] {e['timestamp_iso']}  {e['reason']:23s}  "
                f"rewrote {fmt_tokens(e['busted_tokens']):>7s} ({e['cost_multiplier_vs_read']:4.1f}x)  "
                f"idle={fmt_duration(e['idle_seconds']):>7s}  session={e['session_id']}"
            )

    lines.append("")
    lines.append("5) PRACTICAL FIXES")
    if "idle_ttl_gt_1h" in report["reasons"]:
        lines.append("   - Before resuming a session idle >1h with >60k context, run /compact or start fresh.")
    if "model_switch" in report["reasons"]:
        lines.append("   - Avoid switching models mid-session; spawn a subagent or fresh thread instead.")
    if "prefix_bust_mid_session" in report["reasons"]:
        lines.append("   - Keep tool schemas, MCP servers, and system prompts static inside an active session.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cache-bust-xray",
        description="Audit Claude Code and Codex JSONL logs for silent prompt-cache busts and TTL cliffs.",
    )
    parser.add_argument("paths", nargs="*", help="Optional JSONL files or directories to scan.")
    parser.add_argument("--claude-only", action="store_true", help="Scan only ~/.claude/projects logs.")
    parser.add_argument("--codex-only", action="store_true", help="Scan only ~/.codex/sessions logs.")
    parser.add_argument("--threshold", type=int, default=5000, help="Min write tokens to classify as a rebuild (default: 5000).")
    parser.add_argument("--top", type=int, default=8, help="Number of worst single-turn busts to print (default: 8).")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    args = parser.parse_args(argv)

    include_claude = not args.codex_only
    include_codex = not args.claude_only

    files = discover_files(args.paths or None, include_claude=include_claude, include_codex=include_codex)
    if not files:
        print("No session JSONL files found.", file=sys.stderr)
        return 1

    all_turns: dict[tuple[str, str], list[TurnRecord]] = {}
    for fp in files:
        src = detect_file_source(fp)
        turns = parse_codex_file(fp) if src == "codex" else parse_claude_file(fp)
        if turns:
            all_turns[(src, fp.stem)] = turns

    report = analyze_sessions(all_turns, bust_threshold=args.threshold)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_report(report, top_n=args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
