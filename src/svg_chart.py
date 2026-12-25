"""Tiny dependency-free horizontal bar chart for indicator AUCs (SVG)."""
from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Iterable


def render_auc_chart_svg(
    items: Iterable[dict],
    title: str,
    subtitle: str,
    out_path: Path,
) -> dict:
    """items: {"label": str, "auc": float, "highlight": bool, "note": str|None}."""
    rows = list(items)
    width, row_h, top, left, right = 900, 34, 96, 265, 90
    height = top + row_h * len(rows) + 44
    plot_w = width - left - right

    def x_of(auc: float) -> float:
        v = (min(max(auc, 0.5), 1.0) - 0.5) / 0.5
        return left + v * plot_w

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="24" y="34" font-size="18" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="24" y="58" font-size="12" fill="#64748b">{escape(subtitle)}</text>',
    ]
    # grid
    for tick in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        x = x_of(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top - 10}" x2="{x:.1f}" y2="{top + row_h * len(rows) + 4}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + row_h * len(rows) + 22}" font-size="11" '
            f'fill="#64748b" text-anchor="middle">{tick:.1f}</text>'
        )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{top + row_h * len(rows) + 38}" font-size="11" '
        f'fill="#64748b" text-anchor="middle">AUC oriented by train-split direction (chance = 0.50)</text>'
    )
    for i, item in enumerate(rows):
        y = top + i * row_h
        auc = float(item["auc"])
        color = "#2563eb" if item.get("highlight") else "#0d9488"
        bar_w = max(0.0, x_of(auc) - left)
        label = str(item["label"])
        if len(label) > 30:
            label = label[:29] + "…"
        parts.append(
            f'<text x="{left - 10}" y="{y + 17}" font-size="12" fill="#1e293b" '
            f'text-anchor="end">{escape(label)}</text>'
        )
        parts.append(f'<rect x="{left}" y="{y + 5}" width="{plot_w}" height="17" rx="3" fill="#f1f5f9"/>')
        if bar_w > 0:
            parts.append(
                f'<rect x="{left}" y="{y + 5}" width="{bar_w:.1f}" height="17" rx="3" fill="{color}"/>'
            )
        note = item.get("note")
        text = f"{auc:.3f}" + (f"  {note}" if note else "")
        weight = ' font-weight="700"' if item.get("highlight") else ""
        colour = "#0f172a" if item.get("highlight") else "#334155"
        parts.append(
            f'<text x="{left + plot_w + 8}" y="{y + 17}" font-size="12" '
            f'fill="{colour}"{weight}>{escape(text)}</text>'
        )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n")
    return {"path": str(out_path), "rows": len(rows), "width": width, "height": height}
