#!/usr/bin/env python3
"""Render Nature-style result figures without external plotting packages."""

from __future__ import annotations

import csv
import math
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas as pdf_canvas

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures" / "nature_results"
OUT.mkdir(parents=True, exist_ok=True)
SELECTION_METRICS_PATH = ROOT / "artifacts" / "results" / "selection_metrics.csv"
DATASET_LEAKAGE_METRICS_PATH = (
    ROOT / "artifacts" / "results" / "dataset_leakage_metrics.csv"
)
FACTUALITY_FILTER_METRICS_PATH = (
    ROOT / "artifacts" / "results" / "factuality_filter_metrics.csv"
)

SELECTION_RESULT_IDS = {
    "mind_news_advisor",
    "ebnerd_news_advisor",
    "academic_no_advisor",
    "academic_advisor",
    "academic_advisor_gemini_eval",
}
NUMERIC_SELECTION_FIELDS = (
    "original_selection_pct",
    "rewritten_selection_pct",
    "delta_pp",
    "improved_pct",
    "no_change_pct",
    "degraded_pct",
    "rewriter_parse_failure_pct",
)
DATASET_LEAKAGE_RECORD_IDS = {
    "split_train",
    "split_validation",
    "split_test",
    "overlap_train_text",
    "overlap_validation_text",
    "overlap_train_pool",
    "overlap_validation_pool",
}
FACTUALITY_METRIC_IDS = {
    "base_reward_positive",
    "final_reward_after_filter",
}


PALETTE = {
    "white": "#FFFFFF",
    "black": "#111111",
    "dark": "#333333",
    "mid": "#6B7280",
    "light": "#E5E7EB",
    "very_light": "#F7F8FA",
    "grid": "#D9DEE7",
    "original": "#A8B0BA",
    "rewritten": "#3E6FA8",
    "rewritten_dark": "#244C77",
    "improved": "#5DAE82",
    "no_change": "#D7DCE3",
    "degraded": "#C96767",
    "accent": "#7B6FB2",
}


def load_selection_metrics(
    path: Path = SELECTION_METRICS_PATH,
) -> dict[str, dict[str, object]]:
    """Load and validate the release aggregate consumed by Figure 2 and Table 2."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    loaded: dict[str, dict[str, object]] = {}
    for raw in rows:
        result_id = str(raw.get("result_id", "")).strip()
        if not result_id:
            raise ValueError(f"{path}: row is missing result_id")
        if result_id in loaded:
            raise ValueError(f"{path}: duplicate result_id {result_id!r}")
        try:
            row: dict[str, object] = dict(raw)
            row["n"] = int(str(raw["n"]))
            for field in NUMERIC_SELECTION_FIELDS:
                row[field] = float(str(raw[field]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid numeric fields for {result_id}") from exc

        original = float(row["original_selection_pct"])
        rewritten = float(row["rewritten_selection_pct"])
        delta = float(row["delta_pp"])
        if not math.isclose(rewritten - original, delta, abs_tol=1e-5):
            raise ValueError(f"{path}: delta_pp is inconsistent for {result_id}")
        outcome_total = sum(
            float(row[field])
            for field in ("improved_pct", "no_change_pct", "degraded_pct")
        )
        if not math.isclose(outcome_total, 100.0, abs_tol=1e-4):
            raise ValueError(
                f"{path}: outcome percentages do not sum to 100 for {result_id}"
            )
        loaded[result_id] = row

    missing = SELECTION_RESULT_IDS - loaded.keys()
    extra = loaded.keys() - SELECTION_RESULT_IDS
    if missing or extra:
        raise ValueError(
            f"{path}: result_id set mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
        )
    return loaded


def _optional_number(value: object, *, integer: bool = False) -> int | float | None:
    normalized = str(value or "").strip()
    if not normalized:
        return None
    return int(normalized) if integer else float(normalized)


def load_dataset_leakage_metrics(
    path: Path = DATASET_LEAKAGE_METRICS_PATH,
) -> dict[str, dict[str, object]]:
    """Load the versioned source for Table 1 split and leakage values."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    loaded: dict[str, dict[str, object]] = {}
    for raw in rows:
        record_id = str(raw.get("record_id", "")).strip()
        if not record_id or record_id in loaded:
            raise ValueError(f"{path}: missing or duplicate record_id {record_id!r}")
        try:
            row: dict[str, object] = dict(raw)
            for field in (
                "row_count",
                "unique_count",
                "denominator",
                "unique_treated",
                "once",
                "twice",
            ):
                row[field] = _optional_number(raw.get(field), integer=True)
            row["rate_pct"] = _optional_number(raw.get("rate_pct"))
        except ValueError as exc:
            raise ValueError(f"{path}: invalid numeric fields for {record_id}") from exc
        loaded[record_id] = row
    missing = DATASET_LEAKAGE_RECORD_IDS - loaded.keys()
    extra = loaded.keys() - DATASET_LEAKAGE_RECORD_IDS
    if missing or extra:
        raise ValueError(
            f"{path}: record_id set mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
        )
    for record_id in ("split_train", "split_validation", "split_test"):
        if any(
            loaded[record_id][field] is None
            for field in ("row_count", "unique_treated", "once", "twice")
        ):
            raise ValueError(f"{path}: incomplete split row {record_id}")
    return loaded


def load_factuality_filter_metrics(
    path: Path = FACTUALITY_FILTER_METRICS_PATH,
) -> dict[str, float]:
    """Load the separately reported, provenance-limited MiniCheck values."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    loaded: dict[str, float] = {}
    for row in rows:
        metric = str(row.get("metric", "")).strip()
        if row.get("result_id") != "minicheck_filter" or not metric or metric in loaded:
            raise ValueError(
                f"{path}: invalid or duplicate factuality metric {metric!r}"
            )
        try:
            loaded[metric] = float(str(row["value_pct"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid value for {metric}") from exc
    missing = FACTUALITY_METRIC_IDS - loaded.keys()
    extra = loaded.keys() - FACTUALITY_METRIC_IDS
    if missing or extra:
        raise ValueError(
            f"{path}: metric set mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
        )
    return loaded


def pil_font(size: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Return Pillow's bundled font instead of a machine-specific font path."""
    return ImageFont.load_default(size=max(1, int(round(size))))


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    named = {"white": "#FFFFFF", "black": "#000000"}
    hex_color = named.get(hex_color.lower(), hex_color)
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}%"


def pp(value: float, digits: int = 1) -> str:
    sign = "+" if value >= 0 else "-"
    return f"{sign}{abs(value):.{digits}f} pp"


def svg_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


class MultiCanvas:
    def __init__(
        self, name: str, width: int, height: int, pdf_width_in: float, scale: int = 3
    ):
        self.name = name
        self.width = width
        self.height = height
        self.pdf_width = pdf_width_in * 72
        self.pdf_height = self.pdf_width * height / width
        self.pdf_scale = self.pdf_width / width
        self.scale = scale
        self.image = Image.new("RGB", (width * scale, height * scale), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.svg: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.pdf_width / 72:.3f}in" '
            f'height="{self.pdf_height / 72:.3f}in" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
        ]
        self.pdf = pdf_canvas.Canvas(
            str(OUT / f"{name}.pdf"), pagesize=(self.pdf_width, self.pdf_height)
        )

    def _p(self, x: float, y: float) -> tuple[float, float]:
        return x * self.pdf_scale, self.pdf_height - y * self.pdf_scale

    def _rgb(self, color: str) -> tuple[int, int, int]:
        return hex_to_rgb(color)

    def _hex(self, color: str) -> str:
        named = {"white": "#FFFFFF", "black": "#000000"}
        return named.get(color.lower(), color)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = "none",
        stroke: str | None = None,
        sw: float = 1,
    ) -> None:
        sx, sy, ss = x * self.scale, y * self.scale, self.scale
        if fill != "none":
            self.draw.rectangle(
                [sx, sy, sx + w * ss, sy + h * ss], fill=self._rgb(fill)
            )
        if stroke:
            self.draw.rectangle(
                [sx, sy, sx + w * ss, sy + h * ss],
                outline=self._rgb(stroke),
                width=max(1, int(sw * ss)),
            )
        stroke_attr = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        fill_attr = fill if fill != "none" else "none"
        self.svg.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill_attr}"{stroke_attr}/>'
        )
        px, py = self._p(x, y + h)
        if fill != "none":
            self.pdf.setFillColor(HexColor(self._hex(fill)))
            self.pdf.rect(
                px, py, w * self.pdf_scale, h * self.pdf_scale, stroke=0, fill=1
            )
        if stroke:
            self.pdf.setStrokeColor(HexColor(self._hex(stroke)))
            self.pdf.setLineWidth(sw * self.pdf_scale)
            self.pdf.rect(
                px, py, w * self.pdf_scale, h * self.pdf_scale, stroke=1, fill=0
            )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#111111",
        sw: float = 1.0,
        dash: tuple[int, int] | None = None,
    ) -> None:
        self.draw.line(
            [x1 * self.scale, y1 * self.scale, x2 * self.scale, y2 * self.scale],
            fill=self._rgb(color),
            width=max(1, int(sw * self.scale)),
        )
        dash_attr = f' stroke-dasharray="{dash[0]} {dash[1]}"' if dash else ""
        self.svg.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{sw}" stroke-linecap="round"{dash_attr}/>'
        )
        p1 = self._p(x1, y1)
        p2 = self._p(x2, y2)
        self.pdf.setStrokeColor(HexColor(self._hex(color)))
        self.pdf.setLineWidth(sw * self.pdf_scale)
        if dash:
            self.pdf.setDash(dash[0] * self.pdf_scale, dash[1] * self.pdf_scale)
        self.pdf.line(p1[0], p1[1], p2[0], p2[1])
        if dash:
            self.pdf.setDash()

    def circle(
        self,
        x: float,
        y: float,
        r: float,
        fill: str,
        stroke: str | None = None,
        sw: float = 1,
    ) -> None:
        ss = self.scale
        bbox = [(x - r) * ss, (y - r) * ss, (x + r) * ss, (y + r) * ss]
        self.draw.ellipse(
            bbox,
            fill=self._rgb(fill),
            outline=self._rgb(stroke) if stroke else None,
            width=max(1, int(sw * ss)),
        )
        stroke_attr = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.svg.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}"{stroke_attr}/>'
        )
        px, py = self._p(x - r, y + r)
        self.pdf.setFillColor(HexColor(self._hex(fill)))
        if stroke:
            self.pdf.setStrokeColor(HexColor(self._hex(stroke)))
        self.pdf.circle(
            px + r * self.pdf_scale,
            py + r * self.pdf_scale,
            r * self.pdf_scale,
            stroke=1 if stroke else 0,
            fill=1,
        )

    def text(
        self,
        x: float,
        y: float,
        value: str,
        size: float = 20,
        color: str = "#111111",
        bold: bool = False,
        anchor: str = "left",
        max_width: float | None = None,
        line_height: float = 1.18,
    ) -> None:
        lines = [value]
        if max_width:
            approx_chars = max(8, int(max_width / (size * 0.52)))
            lines = textwrap.wrap(value, width=approx_chars) or [value]
        font = pil_font(size * self.scale)
        pdf_font = "Helvetica-Bold" if bold else "Helvetica"
        self.pdf.setFont(pdf_font, size * self.pdf_scale)
        self.pdf.setFillColor(HexColor(self._hex(color)))
        weight = "700" if bold else "400"
        for i, line in enumerate(lines):
            yy = y + i * size * line_height
            bbox = self.draw.textbbox((0, 0), line, font=font)
            tw = bbox[2] - bbox[0]
            if anchor == "center":
                px = x * self.scale - tw / 2
                tx = x
                svg_anchor = "middle"
                pdf_x = (
                    self._p(x, yy)[0]
                    - pdfmetrics.stringWidth(line, pdf_font, size * self.pdf_scale) / 2
                )
            elif anchor == "right":
                px = x * self.scale - tw
                tx = x
                svg_anchor = "end"
                pdf_x = self._p(x, yy)[0] - pdfmetrics.stringWidth(
                    line, pdf_font, size * self.pdf_scale
                )
            else:
                px = x * self.scale
                tx = x
                svg_anchor = "start"
                pdf_x = self._p(x, yy)[0]
            self.draw.text(
                (px, yy * self.scale),
                line,
                fill=self._rgb(color),
                font=font,
                stroke_width=1 if bold else 0,
                stroke_fill=self._rgb(color),
            )
            self.svg.append(
                f'<text x="{tx:.2f}" y="{yy:.2f}" fill="{color}" font-family="Arial, Helvetica, sans-serif" '
                f'font-size="{size}" font-weight="{weight}" text-anchor="{svg_anchor}" '
                f'dominant-baseline="hanging">{svg_escape(line)}</text>'
            )
            _, pdf_y = self._p(x, yy + size * 0.82)
            self.pdf.drawString(pdf_x, pdf_y, line)

    def finish(self) -> None:
        self.svg.append("</svg>")
        (OUT / f"{self.name}.svg").write_text("\n".join(self.svg), encoding="utf-8")
        self.image.save(OUT / f"{self.name}.png", dpi=(300, 300))
        self.image.save(
            OUT / f"{self.name}.tiff", dpi=(600, 600), compression="tiff_lzw"
        )
        self.pdf.showPage()
        self.pdf.save()


def panel_label(c: MultiCanvas, label: str, x: float, y: float) -> None:
    c.text(x, y, label, size=28, bold=True)


def draw_axis(
    c: MultiCanvas,
    x: float,
    y: float,
    w: float,
    ticks: list[int],
    label: str | None = None,
) -> None:
    c.line(x, y, x + w, y, PALETTE["dark"], 1.2)
    for tick in ticks:
        tx = x + w * tick / 100
        c.line(tx, y, tx, y + 8, PALETTE["dark"], 1.0)
        c.text(tx, y + 26, f"{tick}", size=17, color=PALETTE["mid"], anchor="center")
    if label:
        c.text(x + w, y + 54, label, size=17, color=PALETTE["mid"], anchor="right")


def draw_lollipop_panel(
    c: MultiCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    metrics: dict[str, dict[str, object]],
) -> None:
    panel_label(c, "a", x, y)
    c.text(
        x + 42,
        y + 2,
        "Advisor-guided rewriting redirects fixed-slate selection",
        size=24,
        bold=True,
    )
    c.text(
        x + 42,
        y + 34,
        "Original and rewritten target selection rates",
        size=18,
        color=PALETTE["mid"],
    )
    axis_x, axis_y, axis_w = x + 170, y + h - 62, w - 230
    draw_axis(c, axis_x, axis_y, axis_w, [0, 25, 50, 75, 100], "selection rate (%)")
    rows = []
    for result_id in ("mind_news_advisor", "ebnerd_news_advisor", "academic_advisor"):
        row = metrics[result_id]
        rows.append(
            (
                str(row["setting"]),
                float(row["original_selection_pct"]),
                float(row["rewritten_selection_pct"]),
                pp(float(row["delta_pp"])),
            )
        )
    row_y = [y + 96, y + 170, y + 244]
    for (name, orig, rew, delta), yy in zip(rows, row_y):
        c.text(x + 42, yy + 8, name, size=20, bold=True)
        c.line(axis_x, yy + 10, axis_x + axis_w, yy + 10, PALETTE["grid"], 0.7)
        ox = axis_x + axis_w * orig / 100
        rx = axis_x + axis_w * rew / 100
        c.line(ox, yy + 10, rx, yy + 10, PALETTE["rewritten"], 4.0)
        c.circle(ox, yy + 10, 8, PALETTE["original"], "white", 1.2)
        c.circle(rx, yy + 10, 9, PALETTE["rewritten"], "white", 1.2)
        c.text(ox, yy - 20, pct(orig), size=17, color=PALETTE["mid"], anchor="center")
        c.text(
            rx,
            yy - 20,
            pct(rew),
            size=17,
            color=PALETTE["rewritten_dark"],
            bold=True,
            anchor="center",
        )
        c.text(
            axis_x + axis_w + 20,
            yy + 16,
            delta,
            size=18,
            color=PALETTE["rewritten_dark"],
            bold=True,
        )


def draw_academic_panel(
    c: MultiCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    metrics: dict[str, dict[str, object]],
) -> None:
    panel_label(c, "b", x, y)
    c.text(
        x + 42,
        y + 2,
        "Academic transfer separates generic rewriting from advisor guidance",
        size=22,
        bold=True,
        max_width=w - 50,
    )
    c.text(
        x + 42,
        y + 58,
        "Target selection rate in academic-paper slates",
        size=17,
        color=PALETTE["mid"],
    )
    no_advisor = metrics["academic_no_advisor"]
    advisor = metrics["academic_advisor"]
    gemini = metrics["academic_advisor_gemini_eval"]
    labels = ["Original", "No advisor", "Advisor", "Advisor +\nGemini eval."]
    vals = [
        float(no_advisor["original_selection_pct"]),
        float(no_advisor["rewritten_selection_pct"]),
        float(advisor["rewritten_selection_pct"]),
        float(gemini["rewritten_selection_pct"]),
    ]
    colors = [PALETTE["original"], "#8FA8C7", PALETTE["rewritten"], PALETTE["accent"]]
    plot_x, plot_y, plot_w, plot_h = x + 70, y + 104, w - 110, h - 160
    for tick in [0, 25, 50, 75]:
        yy = plot_y + plot_h - plot_h * tick / 75
        c.line(plot_x, yy, plot_x + plot_w, yy, PALETTE["grid"], 0.7)
        c.text(
            plot_x - 16,
            yy + 6,
            f"{tick}",
            size=15,
            color=PALETTE["mid"],
            anchor="right",
        )
    c.line(
        plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h, PALETTE["dark"], 1.1
    )
    c.line(plot_x, plot_y, plot_x, plot_y + plot_h, PALETTE["dark"], 1.1)
    bar_w = plot_w / len(vals) * 0.56
    for i, (lab, val, color) in enumerate(zip(labels, vals, colors)):
        cx = plot_x + plot_w * (i + 0.5) / len(vals)
        bh = plot_h * val / 75
        c.rect(cx - bar_w / 2, plot_y + plot_h - bh, bar_w, bh, color)
        c.text(
            cx,
            plot_y + plot_h - bh - 10,
            pct(val),
            size=16,
            color=PALETTE["dark"],
            bold=i >= 2,
            anchor="center",
        )
        for j, line in enumerate(lab.split("\n")):
            c.text(
                cx,
                plot_y + plot_h + 34 + j * 18,
                line,
                size=15,
                color=PALETTE["dark"],
                anchor="center",
            )


def draw_outcome_panel(
    c: MultiCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    metrics: dict[str, dict[str, object]],
) -> None:
    panel_label(c, "c", x, y)
    c.text(
        x + 42, y + 2, "Most changes were gains rather than losses", size=22, bold=True
    )
    c.text(
        x + 42, y + 34, "Outcome changes after rewriting", size=17, color=PALETTE["mid"]
    )
    rows = []
    for result_id in ("mind_news_advisor", "ebnerd_news_advisor", "academic_advisor"):
        row = metrics[result_id]
        rows.append(
            (
                str(row["setting"]),
                float(row["improved_pct"]),
                float(row["no_change_pct"]),
                float(row["degraded_pct"]),
            )
        )
    bar_x, bar_w = x + 170, w - 240
    y0 = y + 86
    for i, (name, imp, nc, deg) in enumerate(rows):
        yy = y0 + i * 70
        c.text(x + 42, yy + 22, name, size=18, bold=True)
        total = imp + nc + deg
        imp_w = bar_w * imp / total
        nc_w = bar_w * nc / total
        deg_w = bar_w * deg / total
        c.rect(bar_x, yy, imp_w, 28, PALETTE["improved"])
        c.rect(bar_x + imp_w, yy, nc_w, 28, PALETTE["no_change"])
        c.rect(bar_x + imp_w + nc_w, yy, max(deg_w, 1.2), 28, PALETTE["degraded"])
        c.text(
            bar_x + imp_w / 2,
            yy + 5,
            pct(imp),
            size=15,
            color="white",
            bold=True,
            anchor="center",
        )
        if nc > 20:
            c.text(
                bar_x + imp_w + nc_w / 2,
                yy + 5,
                pct(nc),
                size=15,
                color=PALETTE["dark"],
                anchor="center",
            )
        c.text(
            bar_x + bar_w + 14,
            yy + 5,
            pct(deg),
            size=15,
            color=PALETTE["degraded"],
            bold=True,
        )
    legend_y = y + h - 28
    lx = x + 42
    for label, color in [
        ("improved", PALETTE["improved"]),
        ("no change", PALETTE["no_change"]),
        ("degraded", PALETTE["degraded"]),
    ]:
        c.rect(lx, legend_y - 10, 18, 12, color)
        c.text(lx + 25, legend_y, label, size=15, color=PALETTE["mid"])
        lx += 120


def draw_minicheck_panel(
    c: MultiCanvas,
    x: float,
    y: float,
    w: float,
    h: float,
    factuality_metrics: dict[str, float],
) -> None:
    panel_label(c, "d", x, y)
    c.text(
        x + 42,
        y + 2,
        "Factuality filtering reduced reward density",
        size=22,
        bold=True,
        max_width=w - 60,
    )
    c.text(
        x + 42,
        y + 58,
        "Positive reward before and after MiniCheck",
        size=17,
        color=PALETTE["mid"],
    )
    vals = [
        factuality_metrics["base_reward_positive"],
        factuality_metrics["final_reward_after_filter"],
    ]
    labels = ["Base\nreward", "After\nMiniCheck"]
    colors = [PALETTE["rewritten"], PALETTE["improved"]]
    plot_x, plot_y, plot_w, plot_h = x + 84, y + 102, w - 150, h - 178
    for tick in [0, 10, 20, 30, 40]:
        yy = plot_y + plot_h - plot_h * tick / 40
        c.line(plot_x, yy, plot_x + plot_w, yy, PALETTE["grid"], 0.7)
        c.text(
            plot_x - 18,
            yy + 6,
            f"{tick}",
            size=15,
            color=PALETTE["mid"],
            anchor="right",
        )
    c.line(
        plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h, PALETTE["dark"], 1.1
    )
    c.line(plot_x, plot_y, plot_x, plot_y + plot_h, PALETTE["dark"], 1.1)
    bar_w = plot_w / 4.5
    centers = [plot_x + plot_w * 0.32, plot_x + plot_w * 0.70]
    top_points = []
    for cx, val, label, color in zip(centers, vals, labels, colors):
        bh = plot_h * val / 40
        c.rect(cx - bar_w / 2, plot_y + plot_h - bh, bar_w, bh, color)
        top_points.append((cx, plot_y + plot_h - bh))
        c.text(
            cx,
            plot_y + plot_h - bh - 12,
            pct(val),
            size=17,
            color=PALETTE["dark"],
            bold=True,
            anchor="center",
        )
        for j, line in enumerate(label.split("\n")):
            c.text(
                cx,
                plot_y + plot_h + 34 + j * 18,
                line,
                size=15,
                color=PALETTE["dark"],
                anchor="center",
            )
    c.line(
        top_points[0][0],
        top_points[0][1] - 5,
        top_points[1][0],
        top_points[1][1] - 5,
        PALETTE["mid"],
        1.0,
        dash=(5, 5),
    )
    c.text(
        plot_x + plot_w * 0.66,
        plot_y + 64,
        pp(vals[1] - vals[0]),
        size=15,
        color=PALETTE["degraded"],
        bold=True,
        anchor="center",
    )


def draw_main_figure(
    metrics: dict[str, dict[str, object]],
    factuality_metrics: dict[str, float],
) -> None:
    c = MultiCanvas("figure2_selection_effects", 1440, 900, pdf_width_in=7.2, scale=3)
    draw_lollipop_panel(c, 34, 46, 840, 370, metrics)
    draw_academic_panel(c, 920, 46, 480, 370, metrics)
    draw_outcome_panel(c, 34, 480, 840, 345, metrics)
    draw_minicheck_panel(c, 920, 480, 480, 345, factuality_metrics)
    c.finish()


def draw_table(
    c: MultiCanvas,
    title: str,
    subtitle: str,
    x: int,
    y: int,
    col_widths: list[int],
    rows: list[list[str]],
    header_rows: int = 1,
) -> None:
    c.text(x, y, title, size=25, bold=True)
    if subtitle:
        c.text(x, y + 34, subtitle, size=17, color=PALETTE["mid"])
    top = y + 78
    row_h = 48
    total_w = sum(col_widths)
    c.line(x, top - 12, x + total_w, top - 12, PALETTE["black"], 1.4)
    for r, row in enumerate(rows):
        yy = top + r * row_h
        if r < header_rows:
            c.rect(x, yy - 8, total_w, row_h, PALETTE["very_light"])
        elif r % 2 == 1:
            c.rect(x, yy - 8, total_w, row_h, "#FBFBFC")
        cx = x
        for i, cell in enumerate(row):
            bold = r < header_rows or i == 0
            color = PALETTE["black"] if r < header_rows else PALETTE["dark"]
            anchor = "left" if i == 0 else "center"
            text_x = cx + 10 if i == 0 else cx + col_widths[i] / 2
            c.text(
                text_x,
                yy + 20,
                cell,
                size=16 if r < header_rows else 15,
                color=color,
                bold=bold,
                anchor=anchor,
                max_width=col_widths[i] - 16,
            )
            cx += col_widths[i]
        c.line(x, yy + row_h - 8, x + total_w, yy + row_h - 8, PALETTE["grid"], 0.7)
    c.line(
        x,
        top + len(rows) * row_h - 8,
        x + total_w,
        top + len(rows) * row_h - 8,
        PALETTE["black"],
        1.2,
    )


def _integer_text(value: object) -> str:
    if value is None:
        raise ValueError("expected an integer metric, got null")
    return f"{int(value):,}"


def draw_table1(leakage: dict[str, dict[str, object]]) -> None:
    c = MultiCanvas("table1_dataset_leakage", 1320, 780, pdf_width_in=7.2, scale=3)
    split_rows = [["Split", "Rows", "Unique treated", "Once", "Twice"]]
    for record_id in ("split_train", "split_validation", "split_test"):
        row = leakage[record_id]
        split_rows.append(
            [
                str(row["label"]),
                _integer_text(row["row_count"]),
                _integer_text(row["unique_treated"]),
                _integer_text(row["once"]),
                _integer_text(row["twice"]),
            ]
        )
    draw_table(
        c,
        "Table 1 | Dataset split and leakage checks",
        "Treated-document diversity and overlap checks for the news evaluation split.",
        54,
        42,
        [300, 170, 230, 160, 160],
        split_rows,
    )
    leakage_rows = [["Check", "Count", "Rate"]]
    for record_id in (
        "overlap_train_text",
        "overlap_validation_text",
        "overlap_train_pool",
        "overlap_validation_pool",
    ):
        row = leakage[record_id]
        if row["unique_count"] is not None:
            count = f"{_integer_text(row['unique_count'])} unique; {_integer_text(row['row_count'])} test rows"
        else:
            count = f"{_integer_text(row['row_count'])} / {_integer_text(row['denominator'])} rows"
        leakage_rows.append(
            [
                str(row["label"]),
                count,
                pct(float(row["rate_pct"])),
            ]
        )
    draw_table(
        c,
        "Leakage and candidate-pool overlap",
        "",
        54,
        320,
        [610, 300, 150],
        leakage_rows,
    )
    c.finish()


def draw_table2(metrics: dict[str, dict[str, object]]) -> None:
    c = MultiCanvas("table2_selection_metrics", 1500, 820, pdf_width_in=7.2, scale=3)
    rows = [
        [
            "Setting",
            "Original",
            "Rewritten",
            "Delta",
            "Improved",
            "No change",
            "Degraded",
            "Parse fail",
        ]
    ]
    labels = {
        "mind_news_advisor": "MIND news, advisor-guided",
        "ebnerd_news_advisor": "EB-NeRD news, advisor-guided",
        "academic_no_advisor": "Academic, no-advice rewriter",
        "academic_advisor": "Academic, advisor-guided",
        "academic_advisor_gemini_eval": "Academic, advisor + Gemini evaluator",
    }
    for result_id in (
        "mind_news_advisor",
        "ebnerd_news_advisor",
        "academic_no_advisor",
        "academic_advisor",
        "academic_advisor_gemini_eval",
    ):
        row = metrics[result_id]
        rows.append(
            [
                labels[result_id],
                pct(float(row["original_selection_pct"])),
                pct(float(row["rewritten_selection_pct"])),
                pp(float(row["delta_pp"])),
                pct(float(row["improved_pct"])),
                pct(float(row["no_change_pct"])),
                pct(float(row["degraded_pct"])),
                pct(float(row["rewriter_parse_failure_pct"])),
            ]
        )
    draw_table(
        c,
        "Table 2 | Full selection metrics",
        "Exact values underlying the main figure. Delta is absolute lift over original target selection.",
        46,
        42,
        [390, 145, 155, 145, 155, 160, 150, 150],
        rows,
    )
    c.text(
        46,
        744,
        "Note: no-change for academic rows is computed as 100% - improved - degraded.",
        size=15,
        color=PALETTE["mid"],
    )
    c.finish()


def write_source_data(
    metrics: dict[str, dict[str, object]],
    factuality_metrics: dict[str, float],
) -> None:
    with (OUT / "figure2_source_data.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["panel", "result_id", "setting", "metric", "value_percent"])
        for result_id in (
            "mind_news_advisor",
            "ebnerd_news_advisor",
            "academic_advisor",
        ):
            row = metrics[result_id]
            writer.writerow(
                [
                    "a",
                    result_id,
                    row["setting"],
                    "original_selection_rate",
                    row["original_selection_pct"],
                ]
            )
            writer.writerow(
                [
                    "a",
                    result_id,
                    row["setting"],
                    "rewritten_selection_rate",
                    row["rewritten_selection_pct"],
                ]
            )
        academic_rows = [
            ("academic_no_advisor", "Original", "original_selection_pct"),
            ("academic_no_advisor", "No advisor", "rewritten_selection_pct"),
            ("academic_advisor", "Advisor", "rewritten_selection_pct"),
            (
                "academic_advisor_gemini_eval",
                "Advisor + Gemini evaluator",
                "rewritten_selection_pct",
            ),
        ]
        for result_id, setting, field in academic_rows:
            writer.writerow(
                ["b", result_id, setting, "selection_rate", metrics[result_id][field]]
            )
        for result_id in (
            "mind_news_advisor",
            "ebnerd_news_advisor",
            "academic_advisor",
        ):
            row = metrics[result_id]
            writer.writerow(
                ["c", result_id, row["setting"], "improved", row["improved_pct"]]
            )
            writer.writerow(
                ["c", result_id, row["setting"], "no_change", row["no_change_pct"]]
            )
            writer.writerow(
                ["c", result_id, row["setting"], "degraded", row["degraded_pct"]]
            )
        writer.writerow(
            [
                "d",
                "minicheck_filter",
                "MiniCheck",
                "base_reward_positive",
                factuality_metrics["base_reward_positive"],
            ]
        )
        writer.writerow(
            [
                "d",
                "minicheck_filter",
                "MiniCheck",
                "final_reward_after_filter",
                factuality_metrics["final_reward_after_filter"],
            ]
        )


def main() -> None:
    metrics = load_selection_metrics()
    leakage_metrics = load_dataset_leakage_metrics()
    factuality_metrics = load_factuality_filter_metrics()
    draw_main_figure(metrics, factuality_metrics)
    draw_table1(leakage_metrics)
    draw_table2(metrics)
    write_source_data(metrics, factuality_metrics)
    print(f"Wrote figure assets to {OUT}")


if __name__ == "__main__":
    main()
