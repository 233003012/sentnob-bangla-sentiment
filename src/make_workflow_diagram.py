"""
Generates a clean Methodology Workflow Diagram for Final Report Section 4.1.

Output:
    outputs/figures/methodology_workflow.png

Run from project root:
    python src/make_workflow_diagram.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, subtitle, facecolor, edgecolor="#1e293b", title_color="#0f172a"):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.005,rounding_size=0.022",
        linewidth=1.5,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=8.0, color="#334155")


def draw_arrow(ax, x1, y1, x2, y2):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=4",
        linewidth=1.6,
        color="#334155",
        mutation_scale=1.1,
    )
    ax.add_patch(arr)


def main():
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(
        0.5,
        0.92,
        "End-to-End Methodology Pipeline — SentNoB Bangla Sentiment Analysis",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.5,
        0.86,
        "Strict anti-leakage design: deduplication before splitting; TF-IDF vectorization fit on Train set only (seed = 42)",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#475569",
    )

    # Row 1 (Left -> Right)
    r1_y = 0.54
    bh = 0.21
    bw = 0.155
    xs = [0.025, 0.223, 0.421, 0.619, 0.817]

    draw_box(ax, xs[0], r1_y, bw, bh, "1. Raw Data", "SentNoB CSVs\n15,728 rows (3 classes)", "#e0f2fe", "#0284c7")
    draw_box(ax, xs[1], r1_y, bw, bh, "2. EDA & Cleaning", "NFC norm, URL/HTML,\n226 conflicts, 2,243 dups", "#fef3c7", "#d97706")
    draw_box(ax, xs[2], r1_y, bw, bh, "3. Stratified Split", "80 / 10 / 10 (seed=42)\n10,400 / 1,300 / 1,301\n0 cross-split overlap", "#dcfce7", "#16a34a")
    draw_box(ax, xs[3], r1_y, bw, bh, "4. Feature Ext.", "Word (1,2) + Char (3,5)\nTF-IDF (fit on Train)", "#ede9fe", "#7c3aed")
    draw_box(ax, xs[4], r1_y, bw, bh, "5. Models", "Dummy, MNB, LogReg,\nLinear SVM (+BanglaBERT)", "#fee2e2", "#dc2626")

    for i in range(4):
        draw_arrow(ax, xs[i] + bw + 0.008, r1_y + bh / 2, xs[i + 1] - 0.008, r1_y + bh / 2)

    # Connector down from Box 5 to Row 2
    draw_arrow(ax, xs[4] + bw / 2, r1_y - 0.012, xs[4] + bw / 2, 0.365)

    # Row 2 (Right -> Left)
    r2_y = 0.14
    draw_box(ax, xs[4], r2_y, bw, bh, "6. Tuning", "Select best params on\nVal Macro F1 ONLY", "#fce7f3", "#db2777")
    draw_box(ax, xs[3], r2_y, bw, bh, "7. Final Eval", "Single Test run: Macro F1\nCM, ROC/PR, Ablation", "#e0e7ff", "#4f46e5")
    draw_box(ax, xs[2], r2_y, bw, bh, "8. Error Analysis", "20 top errors, sarcasm,\nlabel noise & weights", "#ffedd5", "#ea580c")
    draw_box(ax, xs[1], r2_y, bw, bh, "9. Save Artifacts", "best_model.joblib\nlogreg_word.joblib\nno retraining on start", "#f1f5f9", "#475569")
    draw_box(ax, xs[0], r2_y, bw, bh, "10. Streamlit UI", "Bangla input → Label,\nConfidence & Word\nContribution + Charts", "#ccfbf1", "#0d9488")

    for i in range(4, 0, -1):
        draw_arrow(ax, xs[i] - 0.008, r2_y + bh / 2, xs[i - 1] + bw + 0.008, r2_y + bh / 2)

    # Footer note
    ax.text(
        0.5,
        0.055,
        "Best Classical Model: Logistic Regression (Word+Char TF-IDF, C=0.5, class_weight='balanced')  |  Test Macro F1 = 0.648  |  Test Accuracy = 0.669  |  Test Macro AUC = 0.840",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#0f172a",
    )

    out_path = FIG_DIR / "methodology_workflow.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved workflow diagram to: {out_path}")


if __name__ == "__main__":
    main()
