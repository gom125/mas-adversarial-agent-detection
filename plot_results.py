"""Export publication figures as vector PDFs and 300 dpi PNGs, plus a CSV table."""

import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


NAMES = {"baseline": "Baseline MLP", "self_gap": "Self-history gap", "neighbor_gap": "Neighbor-history gap"}
COLORS = {"baseline": "#334155", "self_gap": "#006DA8", "neighbor_gap": "#B64B1A"}
COMPARISON_NAMES = {"baseline": "Baseline MLP", "gru": "순차 GRU", "fj_beta": "FJ-β",
                    "self_gap": "Self-history gap", "neighbor_gap": "Neighbor-history gap"}
COMPARISON_COLORS = dict(COLORS, gru="#267261", fj_beta="#765291")
DASHES = {"baseline": [], "self_gap": [5, 2], "neighbor_gap": [2, 2]}
INK, MUTED, GRID = (HexColor(color) for color in ("#192737", "#45566A", "#D7DFE8"))
WIDTH, HEIGHT = 600, 414


def register_korean_fonts():
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    font_pairs = (
        (windows_fonts / "malgun.ttf", windows_fonts / "malgunbd.ttf"),
        (Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
         Path("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf")),
    )
    for regular, bold in font_pairs:
        if regular.is_file() and bold.is_file():
            pdfmetrics.registerFont(TTFont("Korean", str(regular)))
            pdfmetrics.registerFont(TTFont("Korean-Bold", str(bold)))
            return "Korean", "Korean-Bold"

    cid_font = "HYSMyeongJo-Medium"
    pdfmetrics.registerFont(UnicodeCIDFont(cid_font))
    return cid_font, cid_font


REGULAR_FONT, BOLD_FONT = register_korean_fonts()


def label(sheet, x, y, value, size=10, color=INK, bold=False, align="left"):
    sheet.setFillColor(color)
    sheet.setFont(BOLD_FONT if bold else REGULAR_FONT, size)
    draw = {"left": sheet.drawString, "center": sheet.drawCentredString, "right": sheet.drawRightString}
    draw[align](x, y, value)


def axes(sheet, frame, bounds, x_ticks, y_ticks, x_label, y_label):
    left, bottom, width, height = frame
    x_min, x_max, y_min, y_max = bounds

    def x(value):
        return left + width * (value - x_min) / (x_max - x_min)

    def y(value):
        return bottom + height * (value - y_min) / (y_max - y_min)

    sheet.setLineWidth(0.55)
    for tick in y_ticks:
        sheet.setStrokeColor(GRID)
        sheet.line(left, y(tick), left + width, y(tick))
        label(sheet, left - 8, y(tick) - 3, f"{tick:g}", size=9, color=MUTED, align="right")
    for tick in x_ticks:
        label(sheet, x(tick), bottom - 16, f"{tick:g}", size=9, color=MUTED, align="center")
    sheet.setStrokeColor(INK)
    sheet.line(left, bottom, left, bottom + height)
    sheet.line(left, bottom, left + width, bottom)
    if x_label:
        label(sheet, left + width / 2, bottom - 31, x_label, align="center")
    if y_label:
        sheet.saveState()
        sheet.translate(left - 37, bottom + height / 2)
        sheet.rotate(90)
        label(sheet, 0, 0, y_label, align="center")
        sheet.restoreState()
    return x, y


def plot_curve(sheet, xs, ys, color, dash=None):
    curve = sheet.beginPath()
    curve.moveTo(xs[0], ys[0])
    for x, y in zip(xs[1:], ys[1:]):
        curve.lineTo(x, y)
    sheet.setLineWidth(1.8)
    sheet.setDash(dash or [])
    sheet.setStrokeColor(color)
    sheet.drawPath(curve)
    sheet.setDash([])


def header(sheet, title, subtitle):
    label(sheet, 46, HEIGHT - 36, title, size=23, bold=True)
    label(sheet, 47, HEIGHT - 54, subtitle, size=10, color=MUTED)


def precision_recall(sheet, report):
    header(sheet, "정밀도–재현율 곡선", "MA-CSQA에서 질문 기준으로 나눈 세 테스트 분할의 평균")
    frame = (76, 89, 474, 224)
    ticks = [0, 25, 50, 75, 100]
    x, y = axes(sheet, frame, (0, 100, 0, 100), ticks, ticks, "재현율 (%)", "정밀도 (%)")
    recall_grid = np.linspace(0.0, 1.0, 401)
    prevalence = np.mean([run["splits"]["test"]["positive"] / run["splits"]["test"]["agents"]
                          for run in report["runs"]])
    plot_curve(sheet, [x(0), x(100)], [y(100 * prevalence)] * 2, GRID, [3, 3])
    label(sheet, x(2), y(100 * prevalence) + 4, "전체 에이전트 중 공격자 비율 평균", size=8, color=MUTED)
    for index, (name, short) in enumerate(NAMES.items()):
        curves = []
        for run in report["runs"]:
            raw = run["precision_recall"][name]
            recall, precision = np.asarray(raw["recall"]), np.asarray(raw["precision"])
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            right = np.minimum(np.searchsorted(recall, recall_grid, side="left"), len(recall) - 1)
            curves.append(envelope[right])
        mean = np.mean(curves, axis=0)
        color = HexColor(COLORS[name])
        plot_curve(sheet, [x(100 * r) for r in recall_grid], [y(100 * p) for p in mean], color, DASHES[name])
        marker = 76 + 158 * index
        plot_curve(sheet, [marker, marker + 17], [332, 332], color, DASHES[name])
        ap = 100 * report["mean"][name]["average_precision"]
        label(sheet, marker + 22, 329, f"{short}  {ap:.2f}%", size=8.5, color=color)
    label(sheet, 47, 26, "곡선은 세 분할의 정밀도를 보간해 평균한 값이며, 범례의 수치는 평균 AP입니다.", size=9, color=MUTED)


def comparison_panels(sheet, report, names, colors):
    panels = (
        ("average_precision", "평균 정밀도 AP (%)", 0),
        ("f1", "F1 (%)", 1),
        ("false_positive_rate", "오탐률 (%)", 2),
    )
    for metric, title, panel in panels:
        left = 160 + panel * 142
        values = [100 * run["metrics"][name][metric] for run in report["runs"] for name in names]
        spread = max(values) - min(values)
        tick_step = (20 if spread > 40 else 10 if spread > 20 else
                     5 if spread > 12 else 2 if metric == "false_positive_rate" else 4)
        low = max(0, tick_step * int((min(values) - 1) // tick_step))
        high = min(100, tick_step * (int((max(values) + 1) // tick_step) + 1))
        label(sheet, left + 62, 316, title, size=11, bold=True, align="center")
        # Three categorical rows share a vertical scale; x-axis ranges are labeled.
        x, y = axes(sheet, (left, 99, 124, 194), (low, high, 0, len(names)),
                    list(range(low, high + 1, tick_step)), [], "", "")
        for index, (name, short) in enumerate(names.items()):
            level = len(names) - 0.5 - index
            if panel == 0:
                label(sheet, 144, y(level) - 4, short, size=10, align="right")
            values_by_seed = [100 * run["metrics"][name][metric] for run in report["runs"]]
            color = HexColor(colors[name])
            sheet.setStrokeColor(GRID)
            sheet.setLineWidth(0.55)
            sheet.line(x(low), y(level), x(high), y(level))
            sheet.setFillColor(color)
            for position, value in enumerate(values_by_seed):
                sheet.circle(x(value), y(level + (position - 1) * 0.13), 2.5, stroke=0, fill=1)
            mean = 100 * report["mean"][name][metric]
            middle, center = x(mean), y(level)
            diamond = sheet.beginPath()
            diamond.moveTo(middle, center + 5)
            for px, py in ((middle + 5, center), (middle, center - 5), (middle - 5, center)):
                diamond.lineTo(px, py)
            diamond.close()
            sheet.drawPath(diamond, stroke=0, fill=1)
            label(sheet, middle, center + 13, f"{mean:.2f}", size=9, bold=True, color=color, align="center")
    label(sheet, 47, 42, "F1과 오탐률은 각 검증셋에서 정한 임계값으로 계산했습니다.", size=9, color=MUTED)
    label(sheet, 47, 27, "지표마다 가로축 범위가 다릅니다. 점은 각 테스트 분할의 결과입니다.", size=9, color=MUTED)


def ablation(sheet, report):
    header(sheet, "Ablation Study 결과", "점은 개별 테스트 분할, 마름모는 세 분할의 평균")
    comparison_panels(sheet, report, NAMES, COLORS)


def baseline_comparison(sheet, report):
    header(sheet, "모델별 공격자 탐지 성능", "점은 개별 테스트 분할, 마름모는 세 분할의 평균")
    comparison_panels(sheet, report, COMPARISON_NAMES, COMPARISON_COLORS)


def export_figure(report, directory, name, draw):
    path = directory / f"{name}.pdf"
    sheet = canvas.Canvas(str(path), pagesize=(WIDTH, HEIGHT), invariant=True)
    sheet.setTitle(name.replace("_", " "))
    draw(sheet, report)
    sheet.showPage()
    sheet.save()
    document = pdfium.PdfDocument(path)
    page = document[0]
    bitmap = page.render(scale=300 / 72)
    bitmap.to_pil().convert("RGB").save(directory / f"{name}.png", dpi=(300, 300))
    bitmap.close()
    page.close()
    document.close()


def main(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    directory = path.parent
    export_figure(report, directory, "figure_1_precision_recall", precision_recall)
    export_figure(report, directory, "figure_2_ablation", ablation)
    if all(name in report["mean"] for name in COMPARISON_NAMES):
        export_figure(report, directory, "figure_4_baseline_comparison", baseline_comparison)
    columns = list(next(iter(report["mean"].values())))
    with (directory / "metrics_table.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", *[f"{column}_pct" for column in columns]])
        for name, label_text in COMPARISON_NAMES.items():
            if name in report["mean"]:
                values = report["mean"][name]
                writer.writerow([label_text, *[f"{100 * values[column]:.4f}" for column in columns]])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
