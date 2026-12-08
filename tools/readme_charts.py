"""Charts for README.md, drawn from outputs/reports/evaluation_suite.json.

    python tools/readme_charts.py   ->  docs/images/chart_*.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"
# Status palette (good / warning / critical); every segment is also labelled with its count.
GOOD, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"
INK, MUTED, GRID = "#14273e", "#5f6b7a", "#e7e7e7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK})


def stacked(rows, title, subtitle, legend, fname):
    """rows: (label, n, a, b, c) with a/b/c = good / warning / critical counts."""
    fig, ax = plt.subplots(figsize=(9.5, 0.46 * len(rows) + 1.9), dpi=150)
    y = range(len(rows))[::-1]
    for yi, (lab, n, a, b, c) in zip(y, rows):
        left = 0.0
        for v, col, txt in ((a, GOOD, "white"), (b, WARN, "#0b0b0b"), (c, BAD, "white")):
            w = 100.0 * v / n
            if w > 0:
                ax.barh(yi, w - 0.4, left=left + 0.2, height=0.62, color=col, linewidth=0)
                if w >= 7:
                    ax.text(left + w / 2, yi, str(v), ha="center", va="center", color=txt, fontsize=10,
                            fontweight="bold")
            left += w
        ax.text(101.5, yi, f"n = {n}", va="center", color=MUTED, fontsize=10)
    ax.set_yticks(list(y), [r[0] for r in rows])
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(axis="y", length=0)
    fig.suptitle(title, x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK, y=0.985)
    ax.set_title(subtitle, loc="left", fontsize=10.5, color=MUTED, pad=24)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GOOD, WARN, BAD)]
    ax.legend(handles, legend, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=10,
              handlelength=1.2, borderaxespad=0.2)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / fname, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / fname)


def main():
    su = json.loads((ROOT / "outputs" / "reports" / "evaluation_suite.json").read_text(encoding="utf-8"))
    sd = su["tracks"]["synthetic_defects"]["by_condition"]
    names = {"missing_single": "Missing part (single)", "missing_multiple": "Missing parts (several)",
             "opening_clearance": "Empty clearance hole", "opening_boss": "Empty hole in a boss",
             "opening_large": "Large opening (0.90×)", "wrong_size_small": "Wrong size (0.80×)",
             "wrong_size_large": "Wrong size (1.25×)", "defaced": "Defaced (scribbled) head"}
    rows = []
    for k, lab in names.items():
        m = next(v for cls, v in sd[k].items() if cls not in ("PRESENT", "SHIFTED", "OCCLUDED"))
        rows.append((lab, m["n"], m["pred_absent"], m["pred_review"], m["pred_present"]))
    stacked(rows, "Synthetic defects: missing parts are caught, holes and defacement are not yet",
            "What InspectAI reported for each planted defect (77 edited copies of the held-out photos)",
            ["Reported missing", "Sent to review", "Passed as present (defect missed)"], "chart_synthetic_defects.png")
    st = su["tracks"]["stress"]["by_condition"]
    rows = sorted(((k.replace("_", " "), m["PRESENT"]["n"], m["PRESENT"]["pred_present"], m["PRESENT"]["pred_review"],
                    m["PRESENT"]["pred_absent"]) for k, m in st.items()), key=lambda r: -r[2] / r[1])
    stacked(rows, "Stress conditions: robust to noise, colour and camera moves; blur and darkness cause false alarms",
            "Outcome for parts that are present, under each image condition (52 edited held-out photos)",
            ["Present (correct)", "Sent to review", "Wrongly reported missing"], "chart_stress.png")


if __name__ == "__main__":
    main()
