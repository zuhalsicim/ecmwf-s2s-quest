"""Generate a deterministic 2-panel SVG summary from results/loyo_cv_summary.json."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_JSON = REPO_ROOT / "results" / "loyo_cv_summary.json"
OUT_SVG = REPO_ROOT / "docs" / "loyo_rpss_summary.svg"

TARGET_ORDER = [
    ("tas_p1", "tas P1 (d19-25)", "#2563eb"),
    ("tas_p2", "tas P2 (d26-32)", "#3b82f6"),
    ("mslp_p1", "mslp P1 (d19-25)", "#0f766e"),
    ("mslp_p2", "mslp P2 (d26-32)", "#14b8a6"),
    ("pr_p1", "pr P1 (d19-25)", "#7c3aed"),
    ("pr_p2", "pr P2 (d26-32)", "#8b5cf6"),
]


def render_summary_svg(summary: dict) -> str:
    """Render a zero-dependency two-panel SVG chart of LOYO RPSS and live quintiles."""
    results = summary["results"]
    fc_date = summary["fc_start_date"]
    team = summary["team"]
    model = summary["model"]

    w, h = 980, 420
    lines: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            'role="img" aria-label="ECMWF AI Weather Quest 21-winter LOYO RPSS and live quintile calibration">'
        ),
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; fill: #0f172a; }",
        "  .title { font-size: 16px; font-weight: 700; }",
        "  .subtitle { font-size: 12px; fill: #475569; }",
        "  .panel { font-size: 13px; font-weight: 600; }",
        "  .label { font-size: 11px; fill: #334155; }",
        "  .val { font-size: 11px; font-weight: 600; fill: #0f172a; }",
        "  .tick { font-size: 10px; fill: #64748b; }",
        "</style>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        f'<text x="24" y="30" class="title">ECMWF AI Weather Quest ({fc_date}) - {team}/{model}</text>',
        (
            '<text x="24" y="48" class="subtitle">'
            "Strictly causal baseline (inputs &lt;= 2026-12-20): 21-winter LOYO RPSS (2005-2025) and live DJF 2026/2027 quintile shifts"
            "</text>"
        ),
    ]

    # Panel A: LOYO Pooled RPSS horizontal bar chart
    p1_x0, p1_y0, p1_w = 135, 92, 260
    rpss_max = 0.05
    row_h = 44

    lines.append('<text x="24" y="76" class="panel">A. 21-Winter LOYO Pooled RPSS (vs 0.000 climatology)</text>')
    for tick in [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]:
        gx = p1_x0 + (tick / rpss_max) * p1_w
        stroke = "#475569" if tick == 0.0 else "#e2e8f0"
        sw = "1.4" if tick == 0.0 else "1"
        lines.append(f'<line x1="{gx:.1f}" y1="{p1_y0 - 6}" x2="{gx:.1f}" y2="{p1_y0 + 6 * row_h - 8}" stroke="{stroke}" stroke-width="{sw}"/>')
        lines.append(f'<text x="{gx:.1f}" y="{p1_y0 + 6 * row_h + 10}" text-anchor="middle" class="tick">{tick:.2f}</text>')
    lines.append(f'<text x="{p1_x0 + p1_w / 2:.1f}" y="{p1_y0 + 6 * row_h + 26}" text-anchor="middle" class="tick">Pooled LOYO RPSS (higher is better)</text>')

    for idx, (key, label, color) in enumerate(TARGET_ORDER):
        rec = results[key]
        rpss = float(rec["loyo_rpss"])
        pos_yrs = str(rec["positive_years"])
        y = p1_y0 + idx * row_h
        bw = max(2.0, (rpss / rpss_max) * p1_w)
        lines.append(f'<text x="{p1_x0 - 8}" y="{y + 18}" text-anchor="end" class="label">{label}</text>')
        lines.append(f'<rect x="{p1_x0}" y="{y + 4}" width="{bw:.1f}" height="22" fill="{color}" rx="3" opacity="0.9"/>')
        lines.append(
            f'<text x="{p1_x0 + bw + 6:.1f}" y="{y + 19}" class="val">+{rpss:.4f} ({pos_yrs})</text>'
        )

    # Panel B: Live DJF 20261224 mean quintile probabilities (Q1..Q5 vs 0.20 climatology)
    p2_x0, p2_y0, p2_w, p2_h = 545, 92, 405, 256
    p_min, p_max = 0.12, 0.36
    lines.append('<text x="520" y="76" class="panel">B. Live 20261224 Mean Quintile Probabilities (vs 0.20 uniform)</text>')
    lines.append(f'<rect x="{p2_x0}" y="{p2_y0}" width="{p2_w}" height="{p2_h}" fill="#f8fafc" stroke="#e2e8f0" rx="4"/>')

    for ptick in [0.15, 0.20, 0.25, 0.30, 0.35]:
        py = p2_y0 + p2_h - ((ptick - p_min) / (p_max - p_min)) * p2_h
        is_clim = abs(ptick - 0.20) < 1e-9
        stroke = "#0f172a" if is_clim else "#e2e8f0"
        dash = ' stroke-dasharray="5,4"' if is_clim else ""
        lines.append(f'<line x1="{p2_x0}" y1="{py:.1f}" x2="{p2_x0 + p2_w}" y2="{py:.1f}" stroke="{stroke}" stroke-width="1.1"{dash}/>')
        lines.append(f'<text x="{p2_x0 - 6}" y="{py + 3:.1f}" text-anchor="end" class="tick">{ptick:.2f}</text>')

    q_xs = [p2_x0 + 36 + i * ((p2_w - 72) / 4.0) for i in range(5)]
    for qi, qx in enumerate(q_xs):
        lines.append(f'<text x="{qx:.1f}" y="{p2_y0 + p2_h + 16}" text-anchor="middle" class="label">Q{qi + 1}</text>')
    lines.append(f'<text x="{p2_x0 + p2_w / 2:.1f}" y="{p2_y0 + p2_h + 32}" text-anchor="middle" class="tick">Official 20-year quintile bins (Q1 lowest, Q5 highest)</text>')

    for idx, (key, label, color) in enumerate(TARGET_ORDER):
        qvals = [float(v) for v in results[key]["live_stats"]["mean_by_quintile"]]
        pts = []
        for qi, qv in enumerate(qvals):
            qx = q_xs[qi]
            qy = p2_y0 + p2_h - ((qv - p_min) / (p_max - p_min)) * p2_h
            pts.append((qx, qy))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="4,3"' if key.endswith("_p2") else ""
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{dash} points="{poly}"/>')
        for x, y in pts:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{color}"/>')

    # Compact legend under Panel B
    leg_y = 398
    for idx, (key, label, color) in enumerate(TARGET_ORDER):
        lx = 520 + (idx % 3) * 150
        ly = leg_y - (16 if idx < 3 else 0)
        dash = ' stroke-dasharray="4,2"' if key.endswith("_p2") else ""
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{color}" stroke-width="2.4"{dash}/>')
        short_lbl = label.split(" (")[0]
        lines.append(f'<text x="{lx + 24}" y="{ly}" class="tick">{short_lbl}</text>')

    lines.append("</svg>\n")
    return "\n".join(lines)


def main() -> None:
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(render_summary_svg(summary), encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_SVG} ({OUT_SVG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
