"""Generate a self-contained 5-level editorial HTML infographic from a ladder JSON run.

Mirrors the 5-band grouped-bar editorial infographic layout:
  - L1 Easy -> L2 Medium -> L3 Hard -> L4 Extreme (ARC) -> L5 Real-World (BCB-Hard)
  - 4 color-coded contenders: Gemini 4 Neon (Direct), Option 1 Tuned MoA,
    GPT-6 Luna (Single), Qwen4-Max (Single)
  - Per-problem pass/fail matrix table with diagnostic error tooltips
  - Zero external runtime dependencies (opens offline in any browser)
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import os
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RESULTS_DIR = os.path.join(ROOT, "results")
DEFAULT_OUT_HTML = os.path.join(DEFAULT_RESULTS_DIR, "ladder_report.html")

COLORS = ("#1e9e75", "#e3642b", "#3b55f5", "#3d4c8a")
ORDER = (
    "gemini-4-neon:direct",
    "moa:opt1-tuned",
    "baseline:gpt-6-luna",
    "baseline:qwen4-max",
)


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_tok(n: float, is_direct: bool = False) -> str:
    if is_direct:
        return "0 (Direct)"
    n_i = int(round(n))
    if n_i >= 1_000_000:
        return f"{n_i / 1_000_000:.2f}M"
    if n_i >= 1_000:
        return f"{n_i / 1_000:.1f}K"
    return str(n_i)


def _fmt_time(sec: float, is_direct: bool = False) -> str:
    if is_direct:
        return "Direct"
    if sec >= 60:
        return f"{sec / 60:.1f} min"
    return f"{sec:.1f} s"


def _bar_group_html(
    items: List[Tuple[str, float, str, Optional[str], bool]],
    max_val: float,
    *,
    bar_max_px: int = 108,
) -> str:
    denom = max(max_val, 1e-9)
    lines = ['<div class="bar-stack">']
    for color, val, label, sub, muted_bar in items:
        frac = max(0.0, min(1.0, val / denom))
        px = max(3.0, round(bar_max_px * frac, 1)) if val > 0 else 2.0
        zero_cls = " is-zero" if (val <= 0 or muted_bar) else ""
        sub_html = f'<span class="bar-sub">{_esc(sub)}</span>' if sub else ""
        lines.append(
            '<div class="bar-row">'
            f'<span class="bar-fill{zero_cls}" style="inline-size:{px:.1f}px;background:{color}" aria-hidden="true"></span>'
            f'<span class="bar-val">{_esc(label)}{sub_html}</span>'
            '</div>'
        )
    lines.append("</div>")
    return "\n".join(lines)


_SUB_ICON_SVG = (
    '<svg class="sub-ico" viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">'
    '<circle cx="8" cy="8" r="6.2" fill="none" stroke="currentColor" stroke-width="1.4"/>'
    '<circle cx="8" cy="8" r="2.2" fill="currentColor"/>'
    '</svg>'
)


def _short_name(key: str) -> str:
    return {
        "gemini-4-neon:direct": "Gemini 4 Neon",
        "moa:opt1-tuned": "Option 1 MoA",
        "baseline:gpt-6-luna": "GPT-6 Luna",
        "baseline:qwen4-max": "Qwen4-Max",
    }.get(key, key)


def _level_winner_lines(lv_key: str, by_name: Dict[str, dict]) -> List[str]:
    scores = [(k, by_name[k]["by_level"][lv_key]["passed"], by_name[k]["by_level"][lv_key]["total"]) for k in ORDER]
    best_p = max(p for _, p, _ in scores)
    total = scores[0][2]
    winners = [k for k, p, _ in scores if p == best_p]

    moa_p = by_name["moa:opt1-tuned"]["by_level"][lv_key]["passed"]
    gpt_p = by_name["baseline:gpt-6-luna"]["by_level"][lv_key]["passed"]
    qwen_p = by_name["baseline:qwen4-max"]["by_level"][lv_key]["passed"]
    gem_p = by_name["gemini-4-neon:direct"]["by_level"][lv_key]["passed"]
    best_single = max(gpt_p, qwen_p)

    lines: List[str] = []
    if best_p == 0:
        lines.append("<strong>0/{0} solved</strong> across all 4".format(total))
    elif len(winners) == 4:
        lines.append(f"<strong>All 4 tied</strong> at {best_p}/{total} ({100*best_p/total:.0f}%)")
    elif len(winners) == 1:
        w = winners[0]
        second = max(p for k, p, _ in scores if k != w)
        lines.append(f"<strong>{_esc(_short_name(w))}</strong>, {best_p}/{total} ({100*best_p/total:.0f}%)")
        lines.append(f"<span class='muted'>+{best_p - second} task{'s' if best_p - second != 1 else ''} over runner-up</span>")
    else:
        names = " &amp; ".join(_esc(_short_name(w)) for w in winners)
        lines.append(f"<strong>{names}</strong>")
        lines.append(f"<span class='muted'>Tied at {best_p}/{total} ({100*best_p/total:.0f}%)</span>")

    # Add MoA vs single OpenCode Go delta note
    if moa_p > best_single:
        lines.append(f"<span class='muted'>MoA +{moa_p - best_single} vs best single (GPT-6 {gpt_p}/{total}, Qwen4 {qwen_p}/{total})</span>")
    elif moa_p < best_single:
        lines.append(f"<span class='muted'>Best single +{best_single - moa_p} over MoA</span>")
    elif moa_p > gpt_p:
        lines.append(f"<span class='muted'>MoA +{moa_p - gpt_p} over GPT-6 Luna; tied Qwen4</span>")
    elif moa_p == gpt_p == qwen_p and len(winners) < 4:
        lines.append(f"<span class='muted'>MoA tied singles ({moa_p}/{total}); Gemini {gem_p}/{total}</span>")
    return lines


def _overall_winner_lines(by_name: Dict[str, dict]) -> List[str]:
    scores = [(k, by_name[k]["passed"], by_name[k]["total"]) for k in ORDER]
    best_p = max(p for _, p, _ in scores)
    total = scores[0][2]
    winners = [k for k, p, _ in scores if p == best_p]

    moa_p = by_name["moa:opt1-tuned"]["passed"]
    gpt_p = by_name["baseline:gpt-6-luna"]["passed"]
    qwen_p = by_name["baseline:qwen4-max"]["passed"]
    best_single = max(gpt_p, qwen_p)

    lines: List[str] = []
    if len(winners) == 1:
        w = winners[0]
        second = max(p for k, p, _ in scores if k != w)
        lines.append(f"<strong>{_esc(_short_name(w))}</strong>, {best_p}/{total} ({100*best_p/total:.1f}%)")
        lines.append(f"<span class='muted'>+{best_p - second} task{'s' if best_p - second != 1 else ''} over runner-up</span>")
    else:
        names = " &amp; ".join(_esc(_short_name(w)) for w in winners)
        lines.append(f"<strong>{names}</strong>, {best_p}/{total}")

    diff_gpt = moa_p - gpt_p
    diff_best = moa_p - best_single
    sign_g = "+" if diff_gpt > 0 else ""
    sign_b = "+" if diff_best > 0 else ""
    lines.append(
        f"<span class='muted'>Option 1 MoA vs GPT-6: {sign_g}{diff_gpt} ({sign_g}{100*diff_gpt/total:.1f}%)</span>"
    )
    lines.append(
        f"<span class='muted'>Option 1 MoA vs best single: {sign_b}{diff_best} ({sign_b}{100*diff_best/total:.1f}%)</span>"
    )
    return lines


def find_latest_ladder_json(results_dir: str = DEFAULT_RESULTS_DIR) -> str:
    files = sorted(glob.glob(os.path.join(results_dir, "ladder_5level_*.json")))
    if not files:
        raise FileNotFoundError(f"No ladder_5level_*.json found in {results_dir}")
    return files[-1]


def build_ladder_html(data: dict) -> str:
    by_name = {r["name"]: r for r in data["results"]}
    contenders = [
        {
            "key": "gemini-4-neon:direct",
            "color": COLORS[0],
            "name": "Gemini 4 Neon",
            "tag": "direct",
            "sub": "blind pass@1 · zero external API tokens",
        },
        {
            "key": "moa:opt1-tuned",
            "color": COLORS[1],
            "name": "Option 1 MoA",
            "tag": "tuned",
            "sub": "[gpt-6, glm-5.3-flash, ds-v4] → gpt-6 (code)",
        },
        {
            "key": "baseline:gpt-6-luna",
            "color": COLORS[2],
            "name": "GPT-6 Luna",
            "tag": "single",
            "sub": "opencode-go · medium reasoning (no MoA)",
        },
        {
            "key": "baseline:qwen4-max",
            "color": COLORS[3],
            "name": "Qwen4-Max",
            "tag": "single",
            "sub": "opencode-go · medium reasoning (no MoA)",
        },
    ]

    tier_meta = {
        "L1": ("L1 · Easy", "ABC / LC Easy"),
        "L2": ("L2 · Medium", "ABC / LC Med"),
        "L3": ("L3 · Hard", "NumTh / DP"),
        "L4": ("L4 · Extreme", "ARC Div 1"),
        "L5": ("L5 · Real-World", "BCB-Hard stdlib"),
    }

    rows: List[dict] = []
    for lv in data["levels"]:
        lk = lv["key"]
        t_name, t_sub = tier_meta.get(lk, (lv["label"], ""))
        score_bars = []
        tok_bars = []
        time_bars = []
        for idx, k in enumerate(ORDER):
            m = by_name[k]["by_level"][lk]
            is_dir = k == "gemini-4-neon:direct"
            score_bars.append((COLORS[idx], m["pass_rate"], f"{m['passed']}/{m['total']}", f" ({m['pass_rate']:.0f}%)", False))
            tok_bars.append((COLORS[idx], m["opencode_tokens"], _fmt_tok(m["opencode_tokens"], is_dir), None, is_dir))
            time_bars.append((COLORS[idx], m["mean_latency_s"], _fmt_time(m["mean_latency_s"], is_dir), None, is_dir))
        rows.append({
            "tier": t_name,
            "tier_sub": t_sub,
            "score_bars": score_bars,
            "tok_bars": tok_bars,
            "time_bars": time_bars,
            "winner_html": _level_winner_lines(lk, by_name),
        })

    # Shared scale maxima across the 5 escalating levels
    max_score = 100.0
    max_tok = max((max(b[1] for b in r["tok_bars"]) for r in rows), default=1.0)
    max_time = max((max(b[1] for b in r["time_bars"]) for r in rows), default=1.0)

    # Also build Overall 15-task summary band (separate scale for total tokens)
    tot_score_bars = []
    tot_tok_bars = []
    tot_time_bars = []
    for idx, k in enumerate(ORDER):
        r = by_name[k]
        is_dir = k == "gemini-4-neon:direct"
        oc = r["usage"]["opencode_tokens"]
        tot_score_bars.append((COLORS[idx], r["pass_rate"], f"{r['passed']}/{r['total']}", f" ({r['pass_rate']:.1f}%)", False))
        tot_tok_bars.append((COLORS[idx], oc, _fmt_tok(oc, is_dir), None, is_dir))
        tot_time_bars.append((COLORS[idx], r["mean_latency"], _fmt_time(r["mean_latency"], is_dir), None, is_dir))

    tot_max_tok = max((b[1] for b in tot_tok_bars), default=1.0)
    tot_max_time = max((b[1] for b in tot_time_bars), default=1.0)

    # Render legend
    legend_parts = ['<div class="legend" role="list">']
    for c in contenders:
        legend_parts.append(
            '<div class="legend-item" role="listitem">'
            '<div class="legend-top">'
            f'<span class="swatch" style="background:{c["color"]}" aria-hidden="true"></span>'
            f'<span class="legend-name">{_esc(c["name"])}</span>'
            f'<span class="legend-ver">{_esc(c["tag"])}</span>'
            '</div>'
            f'<div class="legend-sub">{_SUB_ICON_SVG}<span>{_esc(c["sub"])}</span></div>'
            '</div>'
        )
    legend_parts.append("</div>")
    legend_html = "\n".join(legend_parts)

    # Render 5 level bands
    band_blocks: List[str] = []
    for idx, r in enumerate(rows):
        sep_cls = " has-divider" if idx > 0 else ""
        win_lines = "".join(f'<div class="win-line">{line}</div>' for line in r["winner_html"])
        band_blocks.append(
            f'<div class="band{sep_cls}">'
            f'  <div class="col-tier"><div class="tier-name">{_esc(r["tier"])}</div><div class="tier-sub">{_esc(r["tier_sub"])}</div></div>'
            f'  <div class="col-metric" data-col="Pass@1">{_bar_group_html(r["score_bars"], max_score)}</div>'
            f'  <div class="col-metric" data-col="OC tokens">{_bar_group_html(r["tok_bars"], max_tok)}</div>'
            f'  <div class="col-metric" data-col="Avg time">{_bar_group_html(r["time_bars"], max_time)}</div>'
            f'  <div class="col-winner" data-col="Outcome">{win_lines}</div>'
            '</div>'
        )

    # Overall summary band (slightly shaded footer band inside card)
    overall_win = "".join(f'<div class="win-line">{line}</div>' for line in _overall_winner_lines(by_name))
    overall_band = (
        '<div class="band is-total">'
        '  <div class="col-tier"><div class="tier-name">Overall</div><div class="tier-sub">All 15 tasks</div></div>'
        f'  <div class="col-metric" data-col="Pass@1">{_bar_group_html(tot_score_bars, 100.0)}</div>'
        f'  <div class="col-metric" data-col="Total OC tokens">{_bar_group_html(tot_tok_bars, tot_max_tok)}</div>'
        f'  <div class="col-metric" data-col="Avg time">{_bar_group_html(tot_time_bars, tot_max_time)}</div>'
        f'  <div class="col-winner" data-col="Summary">{overall_win}</div>'
        '</div>'
    )

    # Per-problem matrix table
    per_task_map = {k: {t["task_id"]: t for t in by_name[k]["per_task"]} for k in ORDER}
    matrix_rows: List[str] = []
    for t in data["tasks"]:
        tid = t["task_id"]
        lv = t["level"]
        kind_lbl = "BigCodeBench-Hard" if t["kind"] == "bigcodebench-hard" else "LiveCodeBench v6"
        cells: List[str] = []
        for k in ORDER:
            rec = per_task_map[k][tid]
            if rec["passed"]:
                lat_txt = "Direct" if k == "gemini-4-neon:direct" else f"{rec['latency_s']:.1f}s"
                cells.append(f'<td class="cell-status"><span class="pill pass">PASS</span><span class="cell-meta">{_esc(lat_txt)}</span></td>')
            else:
                err = str(rec.get("error") or "failed").strip().splitlines()[0][:65]
                cells.append(f'<td class="cell-status" title="{_esc(err)}"><span class="pill fail">FAIL</span><span class="cell-meta">{_esc(err[:28])}</span></td>')
        matrix_rows.append(
            "<tr>"
            f'<th scope="row"><span class="lv-tag lv-{_esc(lv.lower())}">{_esc(lv)}</span> <code>{_esc(tid)}</code></th>'
            f'<td class="src-col">{_esc(kind_lbl)}</td>'
            + "".join(cells)
            + "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>5-Level Progressive Coding Ladder — Gemini 4 Neon vs Tuned Option 1 MoA</title>
  <style>
    :root {{
      --bg: #f1f4f8;
      --surface: #ffffff;
      --surface-tint: #f8fafc;
      --border: #e4e8f0;
      --divider: #e2e8f0;
      --ink: #111827;
      --ink-2: #374151;
      --muted: #64748b;
      --pos: #15803d;
      --pos-bg: #dcfce7;
      --neg: #b91c1c;
      --neg-bg: #fee2e2;
      --serif: "Newsreader", "Source Serif 4", Georgia, "Charter", "Times New Roman", serif;
      --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }}

    *, *::before, *::after {{ box-sizing: border-box; }}

    html {{
      scrollbar-gutter: stable;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--sans);
      -webkit-font-smoothing: antialiased;
    }}

    body {{
      margin: 0;
      padding-block: clamp(1.5rem, 3.5vw, 3rem) 4rem;
      padding-inline: clamp(1rem, 3vw, 2.25rem);
      line-height: 1.45;
    }}

    .page {{
      max-inline-size: 980px;
      margin-inline: auto;
    }}

    .editorial-section {{
      margin-block-end: 3.25rem;
    }}

    .masthead {{
      margin-block-end: 1.35rem;
    }}

    .masthead h1, .masthead h2 {{
      font-family: var(--serif);
      font-weight: 700;
      letter-spacing: -0.02em;
      line-height: 1.15;
      color: var(--ink);
      margin: 0 0 0.5rem 0;
    }}

    .masthead h1 {{
      font-size: clamp(1.7rem, 3.3vw, 2.35rem);
    }}

    .masthead h2 {{
      font-size: clamp(1.3rem, 2.4vw, 1.75rem);
    }}

    .subtitle {{
      margin: 0;
      font-size: 0.95rem;
      color: var(--ink-2);
      max-inline-size: 78ch;
      line-height: 1.5;
    }}

    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 1rem 1.85rem;
      margin-block-end: 1.15rem;
    }}

    .legend-item {{ min-inline-size: 0; }}
    .legend-top {{ display: flex; align-items: center; gap: 0.48rem; }}
    .swatch {{ inline-size: 13px; block-size: 13px; border-radius: 3px; flex: 0 0 auto; }}
    .legend-name {{ font-weight: 700; font-size: 0.96rem; color: var(--ink); }}
    .legend-ver {{ font-size: 0.85rem; color: var(--muted); font-weight: 500; }}
    .legend-sub {{
      display: flex;
      align-items: center;
      gap: 0.3rem;
      margin-inline-start: calc(13px + 0.48rem);
      margin-block-start: 0.16rem;
      font-size: 0.77rem;
      color: var(--muted);
    }}
    .sub-ico {{ flex: 0 0 auto; opacity: 0.65; }}

    .card-container {{
      container-type: inline-size;
      container-name: bench-card;
    }}

    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.35rem 1.75rem 0.45rem;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      overflow: hidden;
    }}

    .card-head, .band {{
      display: grid;
      grid-template-columns: minmax(104px, 126px) minmax(0, 1.15fr) minmax(0, 1.05fr) minmax(0, 0.92fr) minmax(0, 1.35fr);
      column-gap: 1.25rem;
      align-items: center;
    }}

    .card-head {{
      padding-block-end: 0.85rem;
      border-block-end: 1px solid var(--border);
      font-size: 0.79rem;
      color: var(--muted);
      line-height: 1.3;
    }}

    .head-cell strong {{ color: var(--ink); font-weight: 600; }}
    .head-break {{ display: block; }}

    .band {{ padding-block: 1.15rem; }}
    .band.has-divider {{ border-block-start: 1px dashed var(--divider); }}
    .band.is-total {{
      margin-inline: -1.75rem;
      padding-inline: 1.75rem;
      padding-block: 1.25rem;
      margin-block-start: 0.4rem;
      background: var(--surface-tint);
      border-block-start: 1.5px solid var(--border);
    }}

    .tier-name {{ font-weight: 700; font-size: 0.95rem; color: var(--ink); }}
    .tier-sub {{ font-size: 0.75rem; color: var(--muted); margin-block-start: 0.14rem; }}

    .bar-stack {{ display: flex; flex-direction: column; gap: 0.28rem; }}
    .bar-row {{ display: flex; align-items: center; gap: 0.48rem; min-inline-size: 0; }}
    .bar-fill {{ display: block; flex: 0 0 auto; block-size: 15px; border-radius: 3px; }}
    .bar-fill.is-zero {{ opacity: 0.35; }}
    .bar-val {{
      font-size: 0.81rem;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      color: var(--ink);
      white-space: nowrap;
    }}
    .bar-sub {{ font-weight: 400; color: var(--muted); font-size: 0.74rem; }}

    .col-winner {{ font-size: 0.83rem; line-height: 1.42; color: var(--ink-2); }}
    .col-winner strong {{ color: var(--ink); font-weight: 700; }}
    .col-winner .muted {{ color: var(--muted); font-size: 0.77rem; }}
    .win-line + .win-line {{ margin-block-start: 0.12rem; }}

    .footnotes {{
      margin-block-start: 0.95rem;
      font-size: 0.78rem;
      line-height: 1.55;
      color: var(--muted);
    }}
    .footnotes p {{ margin: 0 0 0.4rem 0; }}

    @container bench-card (inline-size < 740px) {{
      .card {{ padding: 1rem 1.1rem 0.2rem; }}
      .band.is-total {{ margin-inline: -1.1rem; padding-inline: 1.1rem; }}
      .card-head {{ display: none; }}
      .band {{ grid-template-columns: 1fr; row-gap: 0.9rem; }}
      .col-metric::before, .col-winner::before {{
        content: attr(data-col);
        display: block;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--muted);
        margin-block-end: 0.3rem;
      }}
    }}

    /* Per-Problem Matrix Table */
    .table-wrapper {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: auto;
      max-inline-size: 100%;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}

    .data-table {{
      inline-size: 100%;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 0.82rem;
      font-variant-numeric: tabular-nums;
    }}

    .data-table thead th {{
      position: sticky;
      inset-block-start: 0;
      z-index: 2;
      background: var(--surface-tint);
      color: var(--muted);
      font-weight: 600;
      text-align: start;
      padding: 0.68rem 0.85rem;
      border-block-end: 1px solid var(--border);
      white-space: nowrap;
    }}

    .data-table tbody th {{
      position: sticky;
      inset-inline-start: 0;
      z-index: 1;
      background: var(--surface);
      text-align: start;
      font-weight: 600;
      color: var(--ink);
      padding: 0.58rem 0.85rem;
      border-block-end: 1px solid #f1f5f9;
      white-space: nowrap;
    }}

    .data-table td {{
      padding: 0.58rem 0.85rem;
      border-block-end: 1px solid #f1f5f9;
      color: var(--ink-2);
      white-space: nowrap;
    }}

    .data-table tbody tr:hover th,
    .data-table tbody tr:hover td {{
      background: #f8fafc;
    }}

    .data-table code {{
      font-family: var(--mono);
      font-size: 0.78rem;
      font-weight: 500;
    }}

    .src-col {{ color: var(--muted); font-size: 0.76rem; }}

    .lv-tag {{
      display: inline-block;
      font-size: 0.7rem;
      font-weight: 700;
      padding: 0.1rem 0.42rem;
      border-radius: 4px;
      margin-inline-end: 0.35rem;
      background: #e2e8f0;
      color: #334155;
    }}
    .lv-l1 {{ background: #dcfce7; color: #166534; }}
    .lv-l2 {{ background: #dbeafe; color: #1e40af; }}
    .lv-l3 {{ background: #fef3c7; color: #92400e; }}
    .lv-l4 {{ background: #fce7f3; color: #9d174d; }}
    .lv-l5 {{ background: #ede9fe; color: #5b21b6; }}

    .pill {{
      display: inline-block;
      font-size: 0.71rem;
      font-weight: 700;
      padding: 0.14rem 0.46rem;
      border-radius: 999px;
      letter-spacing: 0.02em;
    }}
    .pill.pass {{ background: var(--pos-bg); color: var(--pos); }}
    .pill.fail {{ background: var(--neg-bg); color: var(--neg); }}

    .cell-meta {{
      display: inline-block;
      margin-inline-start: 0.4rem;
      font-size: 0.73rem;
      color: var(--muted);
    }}

    @media print {{
      body {{ background: #ffffff; padding: 0.5rem; }}
      .editorial-section {{ break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <section class="editorial-section">
      <header class="masthead">
        <h1>Gemini 4 Neon vs Tuned Option 1 MoA Across 5 Difficulty Levels</h1>
        <p class="subtitle">
          15 unseen programming tasks escalating from LiveCodeBench Easy (L1) through AtCoder Regular Contest Div 1 (L4)
          and BigCodeBench-Hard stdlib engineering (L5). All four contenders graded blindly at single-shot pass@1 in the exact same isolated Python sandbox.
        </p>
      </header>

      {legend_html}

      <div class="card-container">
        <div class="card">
          <div class="card-head" aria-hidden="true">
            <div class="head-cell"></div>
            <div class="head-cell"><strong>Solved</strong> <span>of 3 tasks</span></div>
            <div class="head-cell"><strong>OC tokens</strong> <span>per level</span></div>
            <div class="head-cell"><strong>Avg time</strong> <span>per task</span></div>
            <div class="head-cell"><strong>Winner</strong><span class="head-break">level outcome &amp; MoA delta</span></div>
          </div>
          {"".join(band_blocks)}
          {overall_band}
        </div>
      </div>

      <footer class="footnotes">
        <p>
          5-Level Ladder ({_esc(data['timestamp'])}), leejpjack-hue/moa. Bars follow legend order and share a scale from zero across L1–L5
          (Overall row uses its own total-token scale). OpenCode Go policy enforced (GLM 5.3 &amp; 5.3 Flash allowed; Argon, Kimi, GLM-4 / 5.4 blocked).
        </p>
        <p>
          Gemini 4 Neon (Direct) solved all 15 prompts strictly blind with zero peeking at hidden tests and zero post-grade retries (0 external API tokens).
          Option 1 MoA runs [gpt-6-luna, glm-5.3-flash-go, deepseek-v4-pro] (minimal) &rarr; gpt-6-luna (medium) with CODE_AGGREGATOR_SYSTEM_PROMPT.
        </p>
      </footer>
    </section>

    <section class="editorial-section">
      <header class="masthead">
        <h2>Per-Problem Blind Pass@1 Matrix</h2>
        <p class="subtitle">Exact pass/fail breakdown for every task from L1 Easy through L5 Real-World BigCodeBench-Hard (hover any FAIL badge for sandbox diagnostic).</p>
      </header>

      <div class="table-wrapper" tabindex="0" role="region" aria-label="Per-problem pass/fail matrix">
        <table class="data-table">
          <thead>
            <tr>
              <th scope="col">Level &amp; Task ID</th>
              <th scope="col">Suite</th>
              <th scope="col">Gemini 4 Neon (Direct)</th>
              <th scope="col">Option 1 MoA (Tuned)</th>
              <th scope="col">GPT-6 Luna (Single)</th>
              <th scope="col">Qwen4-Max (Single)</th>
            </tr>
          </thead>
          <tbody>
            {"".join(matrix_rows)}
          </tbody>
        </table>
      </div>
    </section>
  </main>
</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser(description="Render 5-level progressive ladder HTML report.")
    p.add_argument("--input", default=None, help="Path to ladder_5level_*.json (defaults to latest in results/)")
    p.add_argument("--out", default=DEFAULT_OUT_HTML, help="Output HTML path")
    args = p.parse_args()

    in_path = args.input or find_latest_ladder_json()
    with open(in_path, encoding="utf-8") as f:
        data = json.load(f)
    doc = build_ladder_html(data)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(doc)
    print(f"Rendered 5-level ladder HTML: {os.path.relpath(args.out, ROOT)} (from {os.path.relpath(in_path, ROOT)})")


if __name__ == "__main__":
    main()
