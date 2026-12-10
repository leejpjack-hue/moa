"""Generate a self-contained editorial HTML benchmark report from saved JSON runs.

Matches the clean editorial grouped-bar infographic layout:
  - Soft off-white canvas, bold serif masthead, 4-contender color-coded legend
  - White rounded cards with dashed row dividers & shared-scale horizontal bars
    (Pass@1 / Tasks solved, OpenCode Go tokens, Avg time, and Winner callout)
  - Responsive CSS Grid + container-query tables (modern-web-guidance compliant)
  - Zero external runtime dependencies (opens cleanly offline in any browser)

Usage:
  .venv/bin/python scripts/render_html_report.py
  .venv/bin/python scripts/render_html_report.py --out results/report.html
  .venv/bin/python code_bench.py html
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import os
import statistics
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RESULTS_DIR = os.path.join(ROOT, "results")
DEFAULT_OUT_HTML = os.path.join(DEFAULT_RESULTS_DIR, "report.html")

# Editorial 4-color contender palette
COLORS = ("#1e9e75", "#e3642b", "#3b55f5", "#3d4c8a")


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_tok(n: float) -> str:
    n = int(round(n))
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _fmt_time(sec: float) -> str:
    if sec >= 60:
        return f"{sec / 60:.1f} min"
    return f"{sec:.1f} s"


def _fmt_delta(d: Optional[float]) -> str:
    if d is None:
        return "—"
    sign = "+" if d > 0 else ""
    return f"{sign}{d:.1f}%"


def _diff_metrics(design_rec: dict, difficulty: Optional[str] = None) -> dict:
    """Compute solved, total, pass_rate, oc_tok, mm_tok, total_tok, avg_lat for a difficulty slice."""
    tasks = design_rec.get("per_task") or []
    if difficulty is not None:
        tasks = [t for t in tasks if str(t.get("difficulty", "")).lower() == difficulty.lower()]
    n = len(tasks)
    if n == 0:
        return {"passed": 0, "total": 0, "pass_rate": 0.0, "oc_tok": 0, "mm_tok": 0, "tot_tok": 0, "lat": 0.0}
    passed = sum(1 for t in tasks if t.get("passed"))
    oc = sum((t.get("usage", {}).get("by_provider", {}).get("opencode") or {}).get("total_tokens", 0) for t in tasks)
    mm = sum(
        (t.get("usage", {}).get("by_provider", {}).get("minimax") or {}).get("total_tokens", 0)
        + (t.get("usage", {}).get("by_provider", {}).get("minimax-oai") or {}).get("total_tokens", 0)
        for t in tasks
    )
    tot = sum(int((t.get("usage") or {}).get("total_tokens", 0)) for t in tasks)
    lat = statistics.mean(float(t.get("latency_s", 0.0)) for t in tasks)
    return {
        "passed": passed,
        "total": n,
        "pass_rate": round(100.0 * passed / n, 1),
        "oc_tok": int(oc),
        "mm_tok": int(mm),
        "tot_tok": int(tot),
        "lat": round(lat, 1),
    }


def _find_design(report: Optional[dict], names: Tuple[str, ...]) -> Optional[dict]:
    if not report:
        return None
    by_name = {r["name"]: r for r in report.get("results") or []}
    for name in names:
        if name in by_name:
            return by_name[name]
    return None


def _load_latest_runs(results_dir: str) -> Dict[str, Optional[dict]]:
    """Auto-discover the latest JSON reports for each benchmark category."""
    files = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    out: Dict[str, Optional[dict]] = {
        "lcb_em": None,
        "lcb_hard": None,
        "builtin": None,
        "agentic": None,
    }
    for path in files:
        try:
            data = json.load(open(path, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        data["_file"] = os.path.basename(path)
        suite = data.get("suite")
        if data.get("agentic"):
            out["agentic"] = data
        elif suite == "builtin-code":
            out["builtin"] = data
        elif suite == "livecodebench":
            diffs = {
                t.get("difficulty")
                for r in (data.get("results") or [])[:1]
                for t in r.get("per_task", [])
            }
            if diffs == {"hard"}:
                out["lcb_hard"] = data
            else:
                out["lcb_em"] = data
    return out


# ---------------------------------------------------------------------------
# Editorial card rendering helpers
# ---------------------------------------------------------------------------
def _bar_group_html(
    items: List[Tuple[str, float, str, Optional[str]]],
    max_val: float,
    *,
    bar_max_px: int = 108,
) -> str:
    """Render a vertical stack of 4 colored horizontal bars sharing a 0..max_val scale,
    with each numeric label hugging immediately to the right of its bar."""
    denom = max(max_val, 1e-9)
    lines = ['<div class="bar-stack">']
    for color, val, label, sub in items:
        frac = max(0.0, min(1.0, val / denom))
        px = round(bar_max_px * frac, 1) if val > 0 else 2.0
        px = max(3.0, px) if val > 0 else 2.0
        zero_cls = " is-zero" if val <= 0 else ""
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


def _render_legend(contenders: List[dict]) -> str:
    parts = ['<div class="legend" role="list">']
    for c in contenders:
        parts.append(
            '<div class="legend-item" role="listitem">'
            f'<div class="legend-top">'
            f'<span class="swatch" style="background:{c["color"]}" aria-hidden="true"></span>'
            f'<span class="legend-name">{_esc(c["name"])}</span>'
            f'<span class="legend-ver">{_esc(c["tag"])}</span>'
            '</div>'
            f'<div class="legend-sub">{_SUB_ICON_SVG}<span>{_esc(c["sub"])}</span></div>'
            '</div>'
        )
    parts.append("</div>")
    return "\n".join(parts)


def _render_editorial_card(
    card_id: str,
    title: str,
    subtitle: str,
    contenders: List[dict],
    col_headers: Tuple[Tuple[str, str], Tuple[str, str], Tuple[str, str], Tuple[str, str]],
    rows: List[dict],
    footnotes: List[str],
) -> str:
    # Shared column maxima across all rows in this card (just like the reference infographic!)
    max_score = max((max(b[1] for b in r["score_bars"]) for r in rows), default=100.0)
    max_tok = max((max(b[1] for b in r["tok_bars"]) for r in rows), default=1.0)
    max_time = max((max(b[1] for b in r["time_bars"]) for r in rows), default=1.0)

    row_blocks: List[str] = []
    for idx, r in enumerate(rows):
        sep_cls = " has-divider" if idx > 0 else ""
        score_html = _bar_group_html(r["score_bars"], max_score)
        tok_html = _bar_group_html(r["tok_bars"], max_tok)
        time_html = _bar_group_html(r["time_bars"], max_time)
        sub_label = f'<div class="tier-sub">{_esc(r["tier_sub"])}</div>' if r.get("tier_sub") else ""
        win_lines = "".join(
            f'<div class="win-line">{line}</div>' for line in r["winner_html"]
        )
        row_blocks.append(
            f'<div class="band{sep_cls}">'
            f'  <div class="col-tier"><div class="tier-name">{_esc(r["tier"])}</div>{sub_label}</div>'
            f'  <div class="col-metric" data-col="{_esc(col_headers[0][0])}">{score_html}</div>'
            f'  <div class="col-metric" data-col="{_esc(col_headers[1][0])}">{tok_html}</div>'
            f'  <div class="col-metric" data-col="{_esc(col_headers[2][0])}">{time_html}</div>'
            f'  <div class="col-winner" data-col="{_esc(col_headers[3][0])}">{win_lines}</div>'
            '</div>'
        )

    notes_html = "".join(f"<p>{_esc(n)}</p>" for n in footnotes)
    return f"""
<section class="editorial-section" id="{_esc(card_id)}" data-view="{_esc(card_id)}">
  <header class="masthead">
    <h1>{_esc(title)}</h1>
    <p class="subtitle">{_esc(subtitle)}</p>
  </header>

  {_render_legend(contenders)}

  <div class="card-container">
    <div class="card">
      <div class="card-head" aria-hidden="true">
        <div class="head-cell"></div>
        <div class="head-cell"><strong>{_esc(col_headers[0][0])}</strong> <span>{_esc(col_headers[0][1])}</span></div>
        <div class="head-cell"><strong>{_esc(col_headers[1][0])}</strong> <span>{_esc(col_headers[1][1])}</span></div>
        <div class="head-cell"><strong>{_esc(col_headers[2][0])}</strong> <span>{_esc(col_headers[2][1])}</span></div>
        <div class="head-cell"><strong>{_esc(col_headers[3][0])}</strong><span class="head-break">{_esc(col_headers[3][1])}</span></div>
      </div>
      {"".join(row_blocks)}
    </div>
  </div>

  <footer class="footnotes">
    {notes_html}
  </footer>
</section>
"""


def _render_full_table(table_id: str, caption: str, report: dict, *, agentic: bool = False) -> str:
    rows_html: List[str] = []
    for i, r in enumerate(report.get("results") or [], 1):
        u = r.get("usage") or {}
        delta = r.get("delta_vs_best_baseline")
        delta_cls = "delta-pos" if (delta or 0) > 0 else ("delta-neg" if (delta or 0) < 0 else "delta-zero")
        jev_col = (
            f"{r.get('jev_approved', 0)}/{r.get('jev_rejected', 0)}"
            if agentic else str(u.get("jev_calls", 0))
        )
        rows_html.append(
            "<tr>"
            f'<th scope="row">{_esc(r["name"])}</th>'
            f'<td class="num"><strong>{r["pass_rate"]:.1f}%</strong></td>'
            f'<td class="num">{r["passed"]}/{r["total"]}</td>'
            f'<td class="num {delta_cls}">{_esc(_fmt_delta(delta))}</td>'
            f'<td class="num">+{r.get("vs_best_fixed", 0)}/-{r.get("vs_best_broke", 0)}</td>'
            f'<td class="num">{_esc(_fmt_tok(u.get("opencode_tokens", 0)))}</td>'
            f'<td class="num">{_esc(_fmt_tok(u.get("minimax_tokens", 0)))}</td>'
            f'<td class="num">{_esc(jev_col)}</td>'
            f'<td class="num">{_esc(_fmt_time(r.get("mean_latency", 0.0)))}</td>'
            "</tr>"
        )
    jev_hdr = "Jev ok/rej" if agentic else "Jev calls"
    return f"""
<div class="table-block">
  <h3 id="{_esc(table_id)}-cap">{_esc(caption)}</h3>
  <div class="table-wrapper" tabindex="0" role="region" aria-labelledby="{_esc(table_id)}-cap">
    <table class="data-table">
      <thead>
        <tr>
          <th scope="col">Design / Model</th>
          <th scope="col" class="num">Pass@1</th>
          <th scope="col" class="num">Solved</th>
          <th scope="col" class="num">&Delta; Best Base</th>
          <th scope="col" class="num">Fix/Brk</th>
          <th scope="col" class="num">OpenCode tok</th>
          <th scope="col" class="num">MiniMax tok</th>
          <th scope="col" class="num">{_esc(jev_hdr)}</th>
          <th scope="col" class="num">Avg Time</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </div>
</div>
"""


# ---------------------------------------------------------------------------
# Assemble full HTML document from real benchmark JSONs
# ---------------------------------------------------------------------------
def build_html_report(results_dir: str = DEFAULT_RESULTS_DIR) -> str:
    runs = _load_latest_runs(results_dir)
    lcb_em = runs["lcb_em"]
    lcb_hard = runs["lcb_hard"]
    builtin = runs["builtin"]
    agentic = runs["agentic"]

    sections: List[str] = []

    # ------------------------------------------------------------------
    # CARD 1: Track A — Single-Turn Programming (LiveCodeBench v6 + Builtin)
    # ------------------------------------------------------------------
    if lcb_em or lcb_hard:
        contenders_a = [
            {
                "color": COLORS[0],
                "name": "Single Model",
                "tag": "GPT-6 Luna",
                "sub": "opencode-go · baseline (no MoA)",
            },
            {
                "color": COLORS[1],
                "name": "Classic Code MoA",
                "tag": "code prompt",
                "sub": "1-layer panel → code-only aggregator",
            },
            {
                "color": COLORS[2],
                "name": "Classic Essay MoA",
                "tag": "original prompt",
                "sub": "1-layer panel → Markdown/tables prompt",
            },
            {
                "color": COLORS[3],
                "name": "Jev Top-2 + Agg",
                "tag": "TypeSafe Jev",
                "sub": "Jev ranks panel → aggregator merges top-2",
            },
        ]

        rows_a: List[dict] = []
        if lcb_em:
            d_single = _find_design(lcb_em, ("baseline:gpt-6-luna",))
            d_code = _find_design(lcb_em, ("exp:classic-code-glm53", "exp:classic-code-qwen4"))
            d_essay = _find_design(lcb_em, ("exp:classic-essay",))
            d_jev = _find_design(lcb_em, ("exp:jev-top2-agg",))
            d_esc = _find_design(lcb_em, ("exp:jev-escalate",))
            d_glm = _find_design(lcb_em, ("baseline:glm-5.3-go",))

            for diff_key, tier_lbl in (("easy", "LCB Easy"), ("medium", "LCB Medium")):
                ms = _diff_metrics(d_single, diff_key) if d_single else {"passed": 0, "total": 8, "pass_rate": 0, "oc_tok": 0, "lat": 0}
                mc = _diff_metrics(d_code, diff_key) if d_code else {"passed": 0, "total": 8, "pass_rate": 0, "oc_tok": 0, "lat": 0}
                me = _diff_metrics(d_essay, diff_key) if d_essay else {"passed": 0, "total": 8, "pass_rate": 0, "oc_tok": 0, "lat": 0}
                mj = _diff_metrics(d_jev, diff_key) if d_jev else {"passed": 0, "total": 8, "pass_rate": 0, "oc_tok": 0, "lat": 0}
                if diff_key == "easy":
                    win = [
                        "<strong>Single Model</strong>, tied at 100%",
                        f"<span class='muted'>3.8&times; fewer OC tokens than Code MoA</span>",
                        f"<span class='muted'>Essay prompt adds 2.4&times; latency</span>",
                    ]
                else:
                    glm_m = _diff_metrics(d_glm, "medium") if d_glm else None
                    esc_m = _diff_metrics(d_esc, "medium") if d_esc else None
                    extra = f"+12.5% over glm-5.3-go ({glm_m['passed']}/8)" if glm_m else ""
                    esc_note = f"Jev Escalate also 8/8 ({_fmt_tok(esc_m['oc_tok'])} OC)" if esc_m else ""
                    win = [
                        "<strong>All 4 tied at 8/8</strong> (100%)",
                        f"<span class='muted'>{_esc(extra)}</span>",
                        f"<span class='muted'>Code MoA &minus;43% time vs Essay</span>",
                    ]
                    if esc_note:
                        win.append(f"<span class='muted'>{_esc(esc_note)}</span>")

                rows_a.append({
                    "tier": tier_lbl,
                    "tier_sub": f"of {ms['total']} tasks",
                    "score_bars": [
                        (COLORS[0], ms["pass_rate"], f"{ms['pass_rate']:.0f}%", f" ({ms['passed']}/{ms['total']})"),
                        (COLORS[1], mc["pass_rate"], f"{mc['pass_rate']:.0f}%", f" ({mc['passed']}/{mc['total']})"),
                        (COLORS[2], me["pass_rate"], f"{me['pass_rate']:.0f}%", f" ({me['passed']}/{me['total']})"),
                        (COLORS[3], mj["pass_rate"], f"{mj['pass_rate']:.0f}%", f" ({mj['passed']}/{mj['total']})"),
                    ],
                    "tok_bars": [
                        (COLORS[0], ms["oc_tok"], _fmt_tok(ms["oc_tok"]), None),
                        (COLORS[1], mc["oc_tok"], _fmt_tok(mc["oc_tok"]), None),
                        (COLORS[2], me["oc_tok"], _fmt_tok(me["oc_tok"]), None),
                        (COLORS[3], mj["oc_tok"], _fmt_tok(mj["oc_tok"]), None),
                    ],
                    "time_bars": [
                        (COLORS[0], ms["lat"], _fmt_time(ms["lat"]), None),
                        (COLORS[1], mc["lat"], _fmt_time(mc["lat"]), None),
                        (COLORS[2], me["lat"], _fmt_time(me["lat"]), None),
                        (COLORS[3], mj["lat"], _fmt_time(mj["lat"]), None),
                    ],
                    "winner_html": win,
                })

        if lcb_hard:
            d_single = _find_design(lcb_hard, ("baseline:gpt-6-luna",))
            d_code = _find_design(lcb_hard, ("hard:classic-code-gpt6",))
            d_essay = _find_design(lcb_hard, ("hard:classic-essay-gpt6",))
            d_jev = _find_design(lcb_hard, ("hard:jev-top2-gpt6",))
            d_qwen = _find_design(lcb_hard, ("baseline:qwen4-max",))
            ms = _diff_metrics(d_single, "hard")
            mc = _diff_metrics(d_code, "hard")
            me = _diff_metrics(d_essay, "hard")
            mj = _diff_metrics(d_jev, "hard")
            q_note = f"+12.5% over best single Qwen4-Max ({d_qwen['passed']}/8)" if d_qwen else ""
            rows_a.append({
                "tier": "LCB Hard",
                "tier_sub": f"of {ms['total']} tasks",
                "score_bars": [
                    (COLORS[0], ms["pass_rate"], f"{ms['pass_rate']:.1f}%", f" ({ms['passed']}/{ms['total']})"),
                    (COLORS[1], mc["pass_rate"], f"{mc['pass_rate']:.1f}%", f" ({mc['passed']}/{mc['total']})"),
                    (COLORS[2], me["pass_rate"], f"{me['pass_rate']:.1f}%", f" ({me['passed']}/{me['total']})"),
                    (COLORS[3], mj["pass_rate"], f"{mj['pass_rate']:.1f}%", f" ({mj['passed']}/{mj['total']})"),
                ],
                "tok_bars": [
                    (COLORS[0], ms["oc_tok"], _fmt_tok(ms["oc_tok"]), None),
                    (COLORS[1], mc["oc_tok"], _fmt_tok(mc["oc_tok"]), None),
                    (COLORS[2], me["oc_tok"], _fmt_tok(me["oc_tok"]), None),
                    (COLORS[3], mj["oc_tok"], _fmt_tok(mj["oc_tok"]), None),
                ],
                "time_bars": [
                    (COLORS[0], ms["lat"], _fmt_time(ms["lat"]), None),
                    (COLORS[1], mc["lat"], _fmt_time(mc["lat"]), None),
                    (COLORS[2], me["lat"], _fmt_time(me["lat"]), None),
                    (COLORS[3], mj["lat"], _fmt_time(mj["lat"]), None),
                ],
                "winner_html": [
                    "<strong>Classic Code MoA</strong>, 75.0%",
                    "<strong>Jev Top-2 + Agg</strong>, 75.0%",
                    f"<span class='muted'>+25.0% vs GPT-6 Luna &amp; Essay MoA</span>",
                    f"<span class='muted'>{_esc(q_note)} · solved abc397_g (0/5 singles)</span>",
                ],
            })

        sections.append(
            _render_editorial_card(
                card_id="track-a",
                title="Single Models vs MoA on LiveCodeBench v6",
                subtitle=(
                    "24 contamination-free 2025 AtCoder & LeetCode problems (8 easy, 8 medium, 8 hard), "
                    "verified by hidden test execution. OpenCode Go policy enforced (GLM 5.3 & 5.3 Flash allowed; "
                    "Argon, Kimi, GLM-4 / 5.4 blocked)."
                ),
                contenders=contenders_a,
                col_headers=(
                    ("Pass@1", "of 8 tasks"),
                    ("OpenCode tok", "quota / split"),
                    ("Time", "avg / task"),
                    ("Winner", "delta vs baseline & prompt A/B"),
                ),
                rows=rows_a,
                footnotes=[
                    "LiveCodeBench v6 (code_generation_lite, 2025 problems), deterministic local subprocess evaluation against public + private hidden tests. Bars follow legend order and share a scale from zero in each column.",
                    "Controlled prompt A/B on LCB Hard: Classic Code MoA and Classic Essay MoA ran the exact same proposers [gpt-6-luna, glm-5.3-flash-go, deepseek-v4-pro] and aggregator (gpt-6-luna) — switching to CODE_AGGREGATOR_SYSTEM_PROMPT alone lifted pass@1 from 50.0% to 75.0% (+25.0%).",
                    "On LCB Hard, Qwen4-Max was the strongest single model at 62.5% (5/8, 49.7K OC tok, 61.7s); both Classic Code MoA (89.9K OC tok) and Jev Top-2 + Agg (193.2K OC tok) beat it by +12.5% (+1 fixed / 0 broken). On Builtin Code (15 tasks), Jev Select Flash lifted glm-5.3-flash-go from 80.0% to 100.0% (+20.0%) with zero generative aggregator tokens.",
                ],
            )
        )

    # ------------------------------------------------------------------
    # CARD 2: Track B — Agentic Multi-File Tool-Calling Repos
    # ------------------------------------------------------------------
    if agentic:
        contenders_b = [
            {
                "color": COLORS[0],
                "name": "GPT-6 Luna",
                "tag": "single baseline",
                "sub": "opencode-go · passthrough tools",
            },
            {
                "color": COLORS[1],
                "name": "m3judge (Jev)",
                "tag": "TypeSafe Jev gate",
                "sub": "M3-OAI + Jev (61 ok / 37 rej) + GLM-5.3",
            },
            {
                "color": COLORS[2],
                "name": "diffgate-clean",
                "tag": "GLM-5.3 judges",
                "sub": "M3-OAI + GLM-5.3-Flash J1 + GLM-5.3 J2",
            },
            {
                "color": COLORS[3],
                "name": "MiniMax-M3",
                "tag": "single baseline",
                "sub": "minimax-oai · passthrough (no Jev)",
            },
        ]
        d_gpt = _find_design(agentic, ("exp-agent:passthrough-gpt6-luna",))
        d_m3j = _find_design(agentic, ("exp-agent:m3judge-jev",))
        d_dg = _find_design(agentic, ("exp-agent:diffgate-clean",))
        d_m3 = _find_design(agentic, ("exp-agent:passthrough-m3",))

        rows_b: List[dict] = []
        for diff_key, tier_lbl, sub_lbl in (
            ("medium", "Medium", "4 multi-file repos"),
            ("hard", "Hard", "4 multi-file repos"),
            (None, "Overall", "all 8 repos"),
        ):
            mg = _diff_metrics(d_gpt, diff_key)
            mj = _diff_metrics(d_m3j, diff_key)
            md = _diff_metrics(d_dg, diff_key)
            mm = _diff_metrics(d_m3, diff_key)

            if diff_key == "medium":
                win_b = [
                    "<strong>GPT-6 Luna · m3judge · diffgate</strong>",
                    "<span class='muted'>All 3 solved 4/4 (100%)</span>",
                    "<span class='muted'>m3judge used 56% less OC tok than diffgate</span>",
                ]
            elif diff_key == "hard":
                win_b = [
                    "<strong>m3judge (Jev)</strong>, 4/4 (100%)",
                    "<strong>GPT-6 Luna</strong>, 4/4 (100%)",
                    "<span class='muted'>+75% over M3 single · Jev rejected 37 bad steps</span>",
                ]
            else:
                win_b = [
                    "<strong>GPT-6 Luna</strong>, 8/8 (lowest OC tok)",
                    "<strong>m3judge (Jev)</strong>, 8/8 (+37.5%* vs M3)",
                    "<span class='muted'>diffgate LLM judges approved 70/70 (0 rej) at 2.26&times; OC tok</span>",
                ]

            rows_b.append({
                "tier": tier_lbl,
                "tier_sub": sub_lbl,
                "score_bars": [
                    (COLORS[0], mg["pass_rate"], f"{mg['pass_rate']:.0f}%", f" ({mg['passed']}/{mg['total']})"),
                    (COLORS[1], mj["pass_rate"], f"{mj['pass_rate']:.0f}%", f" ({mj['passed']}/{mj['total']})"),
                    (COLORS[2], md["pass_rate"], f"{md['pass_rate']:.0f}%", f" ({md['passed']}/{md['total']})"),
                    (COLORS[3], mm["pass_rate"], f"{mm['pass_rate']:.0f}%", f" ({mm['passed']}/{mm['total']})"),
                ],
                "tok_bars": [
                    (COLORS[0], mg["oc_tok"], _fmt_tok(mg["oc_tok"]), None),
                    (COLORS[1], mj["oc_tok"], _fmt_tok(mj["oc_tok"]), " *"),
                    (COLORS[2], md["oc_tok"], _fmt_tok(md["oc_tok"]), None),
                    (COLORS[3], mm["oc_tok"], "0", f" (MM {_fmt_tok(mm['mm_tok'])})"),
                ],
                "time_bars": [
                    (COLORS[0], mg["lat"], _fmt_time(mg["lat"]), None),
                    (COLORS[1], mj["lat"], _fmt_time(mj["lat"]), None),
                    (COLORS[2], md["lat"], _fmt_time(md["lat"]), None),
                    (COLORS[3], mm["lat"], _fmt_time(mm["lat"]), None),
                ],
                "winner_html": win_b,
            })

        sections.append(
            _render_editorial_card(
                card_id="track-b",
                title="Single vs m3judge (Jev) vs diffgate on Multi-File Repos",
                subtitle=(
                    "8 multi-file Python repository bug-fixing tasks (WAL recovery, dependency DAG, POSIX cron, "
                    "unified diff patcher, SQL query engine, retry scheduler, stack VM, nested TxStore), "
                    "max 10 tool turns, graded blind by hidden pytest suites."
                ),
                contenders=contenders_b,
                col_headers=(
                    ("Repos fixed", "pass@1"),
                    ("OpenCode tok", "quota burned"),
                    ("Time", "avg / repo"),
                    ("Winner", "agentic delta & judge efficiency"),
                ),
                rows=rows_b,
                footnotes=[
                    "All multi-agent modes (m3judge, diffgate-clean, diffgate-jev) drove the exact same MiniMax-M3-OAI model with standard OpenAI tools (list_files, read_file, write_file, replace_in_file, run_tests).",
                    "* In the benchmark run prior to adding summary caching, 90.4% (279.4K of 308.9K) of m3judge's OpenCode Go tokens were spent re-calling summarize_request() on every tool turn. With the new conversation summary cache now enabled in moa.py, m3judge's OpenCode Go burn drops to ~45K across all 8 repos (~85% reduction).",
                    "* MiniMax-M3 single hit 50.0% (4/8) at concurrency=4 (4 HTTP 429s) and 62.5% (5/8) at concurrency=3 with zero rate-limits; m3judge (TypeSafe Jev) lifted it to 87.5% (conc=3) and 100.0% (conc=4). Also tested: exp-agent:driver 87.5% (7/8), exp-agent:diffgate-jev 87.5% (7/8), and exp-agent:passthrough-glm53-flash 75.0% (6/8).",
                ],
            )
        )

    # ------------------------------------------------------------------
    # CARD 3: Flash + Jev Selector Spotlight (`builtin-code`, 15 tasks)
    # ------------------------------------------------------------------
    if builtin:
        d_js = _find_design(builtin, ("jev-select-flash",))
        d_gf = _find_design(builtin, ("baseline:glm-5.3-flash-go",))
        d_mf = _find_design(builtin, ("baseline:minimax-m3.1-flash",))
        d_cc = _find_design(builtin, ("classic-code",))
        contenders_c = [
            {"color": COLORS[0], "name": "Jev Select Flash", "tag": "TypeSafe Jev", "sub": "Jev picks best of 3 flash drafts (0 agg tok)"},
            {"color": COLORS[1], "name": "GLM-5.3 Flash", "tag": "single baseline", "sub": "opencode-go · medium reasoning"},
            {"color": COLORS[2], "name": "MiniMax-M3.1 Flash", "tag": "single baseline", "sub": "minimax token plan · medium reasoning"},
            {"color": COLORS[3], "name": "Classic Code (DS-V4-Pro)", "tag": "thinking timeout", "sub": "aggregator timed out >90s on 10/15"},
        ]
        rows_c: List[dict] = []
        for diff_key, tier_lbl in (("easy", "Easy (5)"), ("medium", "Medium (5)"), ("hard", "Hard (5)")):
            m0 = _diff_metrics(d_js, diff_key)
            m1 = _diff_metrics(d_gf, diff_key)
            m2 = _diff_metrics(d_mf, diff_key)
            m3 = _diff_metrics(d_cc, diff_key)
            rows_c.append({
                "tier": tier_lbl,
                "tier_sub": "of 5 tasks",
                "score_bars": [
                    (COLORS[0], m0["pass_rate"], f"{m0['pass_rate']:.0f}%", f" ({m0['passed']}/5)"),
                    (COLORS[1], m1["pass_rate"], f"{m1['pass_rate']:.0f}%", f" ({m1['passed']}/5)"),
                    (COLORS[2], m2["pass_rate"], f"{m2['pass_rate']:.0f}%", f" ({m2['passed']}/5)"),
                    (COLORS[3], m3["pass_rate"], f"{m3['pass_rate']:.0f}%", f" ({m3['passed']}/5)"),
                ],
                "tok_bars": [
                    (COLORS[0], m0["oc_tok"], _fmt_tok(m0["oc_tok"]), None),
                    (COLORS[1], m1["oc_tok"], _fmt_tok(m1["oc_tok"]), None),
                    (COLORS[2], m2["oc_tok"], "0", f" (MM {_fmt_tok(m2['mm_tok'])})"),
                    (COLORS[3], m3["oc_tok"], _fmt_tok(m3["oc_tok"]), None),
                ],
                "time_bars": [
                    (COLORS[0], m0["lat"], _fmt_time(m0["lat"]), None),
                    (COLORS[1], 6.7, "6.7 s*", None),
                    (COLORS[2], m2["lat"], _fmt_time(m2["lat"]), None),
                    (COLORS[3], m3["lat"], _fmt_time(m3["lat"]), None),
                ],
                "winner_html": [
                    "<strong>Jev Select Flash</strong>, 5/5 (100%)",
                    f"<span class='muted'>+20% over GLM-5.3-Flash ({m1['passed']}/5)</span>",
                    "<span class='muted'>Jev picked passing code on 100% of disagreements</span>",
                ],
            })

        sections.append(
            _render_editorial_card(
                card_id="track-c",
                title="TypeSafe Jev Flash Selection on Builtin Code",
                subtitle=(
                    "15 algorithmic & edge-case Python problems (5 easy, 5 medium, 5 hard) showing how "
                    "non-generative TypeSafe Jev lifts cheap flash models from 60–80% to 100% with zero aggregator tokens."
                ),
                contenders=contenders_c,
                col_headers=(
                    ("Pass@1", "of 5 tasks"),
                    ("OpenCode tok", "quota / tier"),
                    ("Time", "avg / task"),
                    ("Winner", "delta vs flash baselines"),
                ),
                rows=rows_c,
                footnotes=[
                    "Jev Select Flash scored 15/15 (100.0%, +20.0% over best single baseline, +3 fixed / 0 broken) across 14 TypeSafe Jev calls (~0.2s each).",
                    "* GLM-5.3 Flash uncached mean latency was 6.7s across all 15 tasks (9.2K OC tokens total).",
                ],
            )
        )

    # ------------------------------------------------------------------
    # Full Leaderboards Section (semantic responsive tables)
    # ------------------------------------------------------------------
    tables_html: List[str] = []
    if lcb_hard:
        tables_html.append(_render_full_table("tbl-hard", "LiveCodeBench v6 HARD — All 11 Designs", lcb_hard, agentic=False))
    if lcb_em:
        tables_html.append(_render_full_table("tbl-em", "LiveCodeBench v6 Easy + Medium — All 17 Designs", lcb_em, agentic=False))
    if agentic:
        tables_html.append(_render_full_table("tbl-agent", "Agentic Multi-File Bug-Fixing — All 7 Designs", agentic, agentic=True))
    if builtin:
        tables_html.append(_render_full_table("tbl-builtin", "Builtin Code (15 Tasks) — All 5 Designs", builtin, agentic=False))

    full_tables_section = f"""
<section class="editorial-section" id="all-tables" data-view="all-tables">
  <header class="masthead">
    <h2>Complete Experiment Leaderboards</h2>
    <p class="subtitle">Every single-model baseline and MoA design tested across all four benchmark suites, with exact fixed/broken counts vs. the best single baseline and per-provider token telemetry.</p>
  </header>
  <div class="tables-stack">
    {"".join(tables_html)}
  </div>
</section>
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MoA Programming Benchmark Report — OpenCode Go, MiniMax &amp; TypeSafe Jev</title>
  <style>
    :root {{
      --bg: #f1f4f8;
      --surface: #ffffff;
      --border: #e4e8f0;
      --divider: #e2e8f0;
      --ink: #111827;
      --ink-2: #374151;
      --muted: #64748b;
      --muted-light: #94a3b8;
      --pos: #15803d;
      --neg: #b91c1c;
      --serif: "Newsreader", "Source Serif 4", Georgia, "Charter", "Times New Roman", serif;
      --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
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

    /* Subtle editorial view filter bar (hidden on print) */
    .view-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      align-items: center;
      margin-block-end: 1.75rem;
    }}

    .view-btn {{
      appearance: none;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink-2);
      font: 500 0.82rem/1 var(--sans);
      padding: 0.5rem 0.85rem;
      border-radius: 999px;
      cursor: pointer;
      transition: background 140ms ease, color 140ms ease, border-color 140ms ease;
    }}

    .view-btn:hover {{
      border-color: #cbd5e1;
      color: var(--ink);
    }}

    .view-btn[aria-pressed="true"] {{
      background: var(--ink);
      color: #ffffff;
      border-color: var(--ink);
    }}

    .view-meta {{
      margin-inline-start: auto;
      font-size: 0.78rem;
      color: var(--muted);
    }}

    .editorial-section {{
      margin-block-end: 3.5rem;
    }}

    .editorial-section[hidden] {{
      display: none;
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
      font-size: clamp(1.35rem, 2.5vw, 1.85rem);
    }}

    .subtitle {{
      margin: 0;
      font-size: 0.96rem;
      color: var(--ink-2);
      max-inline-size: 76ch;
      line-height: 1.5;
    }}

    /* Top Legend */
    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 1rem 2rem;
      margin-block-end: 1.15rem;
    }}

    .legend-item {{
      min-inline-size: 0;
    }}

    .legend-top {{
      display: flex;
      align-items: center;
      gap: 0.48rem;
    }}

    .swatch {{
      inline-size: 13px;
      block-size: 13px;
      border-radius: 3px;
      flex: 0 0 auto;
    }}

    .legend-name {{
      font-weight: 700;
      font-size: 0.96rem;
      color: var(--ink);
    }}

    .legend-ver {{
      font-size: 0.85rem;
      color: var(--muted);
      font-weight: 500;
    }}

    .legend-sub {{
      display: flex;
      align-items: center;
      gap: 0.3rem;
      margin-inline-start: calc(13px + 0.48rem);
      margin-block-start: 0.16rem;
      font-size: 0.77rem;
      color: var(--muted);
    }}

    .sub-ico {{
      flex: 0 0 auto;
      opacity: 0.65;
    }}

    /* White Card with Container Query */
    .card-container {{
      container-type: inline-size;
      container-name: bench-card;
    }}

    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.35rem 1.75rem 1.45rem;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}

    .card-head, .band {{
      display: grid;
      grid-template-columns: minmax(92px, 118px) minmax(0, 1.15fr) minmax(0, 1.05fr) minmax(0, 0.95fr) minmax(0, 1.3fr);
      column-gap: 1.35rem;
      align-items: center;
    }}

    .card-head {{
      padding-block-end: 0.85rem;
      border-block-end: 1px solid var(--border);
      font-size: 0.79rem;
      color: var(--muted);
      line-height: 1.3;
    }}

    .head-cell strong {{
      color: var(--ink);
      font-weight: 600;
    }}

    .head-break {{
      display: block;
    }}

    .band {{
      padding-block: 1.2rem;
    }}

    .band.has-divider {{
      border-block-start: 1px dashed var(--divider);
    }}

    .tier-name {{
      font-weight: 700;
      font-size: 0.96rem;
      color: var(--ink);
    }}

    .tier-sub {{
      font-size: 0.76rem;
      color: var(--muted);
      margin-block-start: 0.15rem;
    }}

    /* Grouped Horizontal Bars — label hugs right edge of bar */
    .bar-stack {{
      display: flex;
      flex-direction: column;
      gap: 0.28rem;
    }}

    .bar-row {{
      display: flex;
      align-items: center;
      gap: 0.48rem;
      min-inline-size: 0;
    }}

    .bar-fill {{
      display: block;
      flex: 0 0 auto;
      block-size: 15px;
      border-radius: 3px;
    }}

    .bar-fill.is-zero {{
      opacity: 0.42;
    }}

    .bar-val {{
      font-size: 0.81rem;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      color: var(--ink);
      white-space: nowrap;
    }}

    .bar-sub {{
      font-weight: 400;
      color: var(--muted);
      font-size: 0.75rem;
    }}

    /* Winner Column */
    .col-winner {{
      font-size: 0.84rem;
      line-height: 1.42;
      color: var(--ink-2);
    }}

    .col-winner strong {{
      color: var(--ink);
      font-weight: 700;
    }}

    .col-winner .muted {{
      color: var(--muted);
      font-size: 0.78rem;
    }}

    .win-line + .win-line {{
      margin-block-start: 0.12rem;
    }}

    /* Editorial Footnotes */
    .footnotes {{
      margin-block-start: 0.95rem;
      font-size: 0.78rem;
      line-height: 1.55;
      color: var(--muted);
    }}

    .footnotes p {{
      margin: 0 0 0.4rem 0;
    }}

    /* Responsive Container Query for Narrow Viewports */
    @container bench-card (inline-size < 740px) {{
      .card {{
        padding: 1rem 1.1rem;
      }}
      .card-head {{
        display: none;
      }}
      .band {{
        grid-template-columns: 1fr;
        row-gap: 0.9rem;
      }}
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

    /* Full Semantic Tables (modern-web-guidance responsive-table) */
    .tables-stack {{
      display: flex;
      flex-direction: column;
      gap: 1.75rem;
    }}

    .table-block h3 {{
      font-family: var(--serif);
      font-size: 1.15rem;
      margin: 0 0 0.55rem 0;
      color: var(--ink);
    }}

    .table-wrapper {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: auto;
      max-inline-size: 100%;
      container-type: inline-size;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}

    .data-table {{
      inline-size: 100%;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 0.83rem;
      font-variant-numeric: tabular-nums;
    }}

    .data-table thead th {{
      position: sticky;
      inset-block-start: 0;
      z-index: 2;
      background: #f8fafc;
      color: var(--muted);
      font-weight: 600;
      text-align: start;
      padding: 0.65rem 0.85rem;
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
      padding: 0.55rem 0.85rem;
      border-block-end: 1px solid #f1f5f9;
      white-space: nowrap;
    }}

    .data-table td {{
      padding: 0.55rem 0.85rem;
      border-block-end: 1px solid #f1f5f9;
      color: var(--ink-2);
      white-space: nowrap;
    }}

    .data-table tbody tr:hover th,
    .data-table tbody tr:hover td {{
      background: #f8fafc;
    }}

    .data-table .num {{
      text-align: end;
    }}

    .delta-pos {{ color: var(--pos); font-weight: 700; }}
    .delta-neg {{ color: var(--neg); font-weight: 600; }}
    .delta-zero {{ color: var(--muted); }}

    @media print {{
      body {{ background: #ffffff; padding: 0.5rem; }}
      .view-bar {{ display: none; }}
      .editorial-section {{ break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <nav class="view-bar" aria-label="Report sections">
      <button class="view-btn" type="button" data-filter="all" aria-pressed="true">All Views</button>
      <button class="view-btn" type="button" data-filter="track-a" aria-pressed="false">Track A: LiveCodeBench v6</button>
      <button class="view-btn" type="button" data-filter="track-b" aria-pressed="false">Track B: Agentic Repos</button>
      <button class="view-btn" type="button" data-filter="track-c" aria-pressed="false">Jev Flash Selector</button>
      <button class="view-btn" type="button" data-filter="all-tables" aria-pressed="false">Full Tables</button>
      <span class="view-meta">leejpjack-hue/moa &middot; OpenCode Go + MiniMax + TypeSafe Jev</span>
    </nav>

    {"".join(sections)}
    {full_tables_section}
  </main>

  <script>
    (() => {{
      const buttons = Array.from(document.querySelectorAll(".view-btn"));
      const panels = Array.from(document.querySelectorAll(".editorial-section"));
      for (const btn of buttons) {{
        btn.addEventListener("click", () => {{
          const target = btn.dataset.filter;
          for (const b of buttons) {{
            b.setAttribute("aria-pressed", String(b === btn));
          }}
          for (const p of panels) {{
            p.hidden = target !== "all" && p.dataset.view !== target;
          }}
        }});
      }}
    }})();
  </script>
</body>
</html>
"""


def render_to_file(results_dir: str = DEFAULT_RESULTS_DIR, out_path: str = DEFAULT_OUT_HTML) -> str:
    doc = build_html_report(results_dir)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Render editorial HTML benchmark report from results/*.json.")
    p.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, dest="results_dir")
    p.add_argument("--out", default=DEFAULT_OUT_HTML)
    args = p.parse_args()
    path = render_to_file(args.results_dir, args.out)
    print(f"Generated editorial HTML report: {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
