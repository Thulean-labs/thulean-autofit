"""Single-file Thulean-branded dark-mode HTML report & report_facts.json generator."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _svg_trajectory(experiments: list[dict[str, Any]], ensemble_score: float | None, higher_is_better: bool) -> str:
    if not experiments:
        return ""
    scores = [float(e["cv_score"]) for e in experiments]
    labels = [str(e["id"]) for e in experiments]
    all_vals = list(scores) + ([float(ensemble_score)] if ensemble_score is not None else [])
    lo, hi = min(all_vals), max(all_vals)
    span = max(hi - lo, 1e-6)
    pad = span * 0.12
    ymin, ymax = lo - pad, hi + pad

    w, h = 760, 220
    left, right, top, bottom = 58, 24, 18, 34
    pw, ph = w - left - right, h - top - bottom

    def sx(i: int) -> float:
        if len(scores) == 1:
            return left + pw / 2.0
        return left + (i / (len(scores) - 1)) * pw

    def sy(v: float) -> float:
        return top + (1.0 - (v - ymin) / (ymax - ymin)) * ph

    pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(scores))
    circles = []
    best_so_far: float | None = None
    for i, (lab, v) in enumerate(zip(labels, scores, strict=True)):
        improved = best_so_far is None or (v > best_so_far if higher_is_better else v < best_so_far)
        if improved:
            best_so_far = v
        fill = "#34d399" if improved else "#5fa8d3"
        circles.append(
            f'<circle cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="4.5" fill="{fill}" stroke="#070d18" stroke-width="1.5">'
            f"<title>{html.escape(lab)}: {v:.5f}</title></circle>"
        )

    ens_line = ""
    if ensemble_score is not None:
        ey = sy(float(ensemble_score))
        ens_line = (
            f'<line x1="{left}" y1="{ey:.1f}" x2="{w - right}" y2="{ey:.1f}" '
            f'stroke="#34d399" stroke-dasharray="5,4" stroke-width="1.5" />'
            f'<text x="{w - right - 4}" y="{ey - 5:.1f}" text-anchor="end" fill="#34d399" '
            f'font-size="11" font-family="monospace">Ensemble {ensemble_score:.5f}</text>'
        )

    y_ticks = [ymin + (ymax - ymin) * f for f in (0.0, 0.5, 1.0)]
    grid = "".join(
        f'<line x1="{left}" y1="{sy(t):.1f}" x2="{w - right}" y2="{sy(t):.1f}" stroke="rgba(255,255,255,0.08)" />'
        f'<text x="{left - 8}" y="{sy(t) + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10" font-family="monospace">{t:.4f}</text>'
        for t in y_ticks
    )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;display:block">'
        f"{grid}{ens_line}"
        f'<polyline fill="none" stroke="#5fa8d3" stroke-width="2" points="{pts}" />'
        f'{"".join(circles)}'
        f"</svg>"
    )


def build_report(session_dir: Path) -> tuple[Path, Path]:
    """Write ``report_facts.json`` and single-file ``autofit-report.html`` inside ``session_dir``."""
    manifest = json.loads((session_dir / "manifest.json").read_text())
    lb_path = session_dir / "leaderboard.json"
    experiments: list[dict[str, Any]] = json.loads(lb_path.read_text()) if lb_path.is_file() else []
    ens_path = session_dir / "ensemble.json"
    ensemble: dict[str, Any] | None = json.loads(ens_path.read_text()) if ens_path.is_file() else None

    metric = manifest["metric"]
    higher = bool(manifest["higher_is_better"])
    baseline = next((e for e in experiments if e["id"] == "exp_000_baseline"), experiments[0] if experiments else None)
    sorted_exps = sorted(experiments, key=lambda e: float(e["cv_score"]), reverse=higher)
    best_exp = sorted_exps[0] if sorted_exps else None

    final_score = (
        float(ensemble["final_score"])
        if ensemble is not None
        else (float(best_exp["cv_score"]) if best_exp is not None else None)
    )
    baseline_score = float(baseline["cv_score"]) if baseline is not None else None
    delta = (
        round(final_score - baseline_score, 6)
        if (final_score is not None and baseline_score is not None)
        else None
    )

    facts = {
        "session_id": manifest["session_id"],
        "dataset": manifest["dataset_path"],
        "target": manifest["target"],
        "task": manifest["task"],
        "metric": metric,
        "higher_is_better": higher,
        "cv": manifest["cv"],
        "audit": manifest["audit"],
        "baseline_score": baseline_score,
        "best_single_experiment": best_exp["id"] if best_exp else None,
        "best_single_score": float(best_exp["cv_score"]) if best_exp else None,
        "ensemble": ensemble,
        "final_score": final_score,
        "delta_vs_baseline": delta,
        "experiments": experiments,
    }
    facts_path = session_dir / "report_facts.json"
    facts_path.write_text(json.dumps(facts, indent=2) + "\n")

    rows_html = []
    for rank, e in enumerate(sorted_exps, start=1):
        d = (float(e["cv_score"]) - baseline_score) if baseline_score is not None else 0.0
        d_str = f"{d:+.5f}"
        rows_html.append(
            "<tr>"
            f"<td>{rank}</td>"
            f"<td><code>{html.escape(str(e['id']))}</code></td>"
            f"<td><strong>{float(e['cv_score']):.5f}</strong></td>"
            f"<td>{d_str}</td>"
            f"<td><code>{html.escape(str(e.get('preset') or e.get('members')))}</code></td>"
            f"<td>{float(e.get('elapsed_seconds', 0)):.1f}s</td>"
            f"<td>{html.escape(str(e.get('hypothesis', '')))}</td>"
            "</tr>"
        )

    ens_html = ""
    if ensemble:
        w_items = "".join(
            f"<li><code>{html.escape(eid)}</code>: <strong>{float(w) * 100:.1f}%</strong></li>"
            for eid, w in ensemble.get("weights", {}).items()
        )
        pp = ensemble.get("postprocess", {})
        ens_html = (
            '<section class="card">'
            "<h2>Final Out-of-Fold Ensemble</h2>"
            f"<p>Ensemble score: <strong>{float(ensemble['final_score']):.5f}</strong> "
            f"(raw blend: {float(ensemble['oof_score']):.5f}, post-processing: <code>{html.escape(str(pp))}</code>)</p>"
            f"<ul>{w_items}</ul>"
            "</section>"
        )

    warn_items = "".join(
        f"<li>{html.escape(w)}</li>" for w in manifest.get("audit", {}).get("warnings", [])
    )
    warn_html = f'<section class="card"><h2>Dataset Audit Notes</h2><ul>{warn_items}</ul></section>' if warn_items else ""

    svg = _svg_trajectory(
        experiments,
        float(ensemble["final_score"]) if ensemble else None,
        higher,
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Thulean Autofit Report &mdash; {html.escape(manifest['session_id'])}</title>
<style>
  body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: #070d18; color: #eef3f9; line-height: 1.55; }}
  main {{ max-width: 1020px; margin: 0 auto; padding: 36px 24px 72px; }}
  h1 {{ margin: 0 0 6px; font-size: 28px; }}
  h2 {{ margin: 0 0 12px; font-size: 18px; color: #dbeafe; }}
  .sub {{ font-family: ui-monospace, monospace; font-size: 12px; color: #94a3b8; margin-bottom: 24px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .card {{ background: #0f1b2d; border: 1px solid rgba(230,235,241,0.14); border-radius: 12px; padding: 18px 20px; margin-bottom: 18px; }}
  .kpi-label {{ font-family: ui-monospace, monospace; font-size: 11px; text-transform: uppercase; color: #94a3b8; }}
  .kpi-val {{ font-size: 24px; font-weight: 700; margin-top: 4px; color: #fff; }}
  .accent {{ color: #5fa8d3; }}
  .green {{ color: #34d399; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid rgba(230,235,241,0.1); }}
  th {{ font-family: ui-monospace, monospace; font-size: 11px; text-transform: uppercase; color: #94a3b8; }}
  code {{ font-family: ui-monospace, monospace; font-size: 12px; background: #050a12; padding: 2px 6px; border-radius: 5px; color: #93c5fd; }}
</style>
</head>
<body>
<main>
  <h1>Thulean Autofit Report</h1>
  <div class="sub">Session: {html.escape(manifest['session_id'])} &middot; Task: {html.escape(manifest['task'])} &middot; Metric: {html.escape(metric)} ({'higher' if higher else 'lower'} is better) &middot; CV: {html.escape(manifest['cv']['strategy'])} ({manifest['cv']['n_folds']} folds)</div>

  <div class="kpis">
    <div class="card"><div class="kpi-label">Baseline ({html.escape(metric)})</div><div class="kpi-val">{f'{baseline_score:.5f}' if baseline_score is not None else 'n/a'}</div></div>
    <div class="card"><div class="kpi-label">Final Score</div><div class="kpi-val green">{f'{final_score:.5f}' if final_score is not None else 'n/a'}</div></div>
    <div class="card"><div class="kpi-label">Delta vs Baseline</div><div class="kpi-val accent">{f'{delta:+.5f}' if delta is not None else 'n/a'}</div></div>
    <div class="card"><div class="kpi-label">Experiments</div><div class="kpi-val">{len(experiments)}</div></div>
  </div>

  <section class="card">
    <h2>Experiment Trajectory</h2>
    {svg}
  </section>

  {ens_html}

  <section class="card">
    <h2>Leaderboard</h2>
    <table>
      <thead><tr><th>#</th><th>Experiment</th><th>CV {html.escape(metric)}</th><th>Delta</th><th>Preset</th><th>Time</th><th>Hypothesis</th></tr></thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>
  </section>

  {warn_html}
</main>
</body>
</html>
"""
    report_path = session_dir / "autofit-report.html"
    report_path.write_text(page)
    return report_path, facts_path
