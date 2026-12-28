"""Step 2: Exploratory Data Analysis (EDA) for the raw SentNoB CSV splits."""

import json, re, sys
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR, FIG_DIR, TAB_DIR = ROOT / "data" / "raw", ROOT / "outputs" / "figures", ROOT / "outputs" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP = {0: "Neutral", 1: "Positive", 2: "Negative"}
LABEL_ORDER = ["Neutral", "Positive", "Negative"]
PALETTE = {"Neutral": "#64748b", "Positive": "#16a34a", "Negative": "#dc2626"}
NOISE_PATTERNS = {
    "has_url": re.compile(r"https?://\S+|www\.\S+", re.I),
    "has_html": re.compile(r"<[^>]+>"),
    "has_digits": re.compile(r"[0-9০-৯]+"),
    "has_english": re.compile(r"[A-Za-z]+"),
    "has_symbols_or_emoji": re.compile(r"[^\u0980-\u09FF\w\s.,!?।;:\-'\"]"),
}


def set_bangla_font() -> str | None:
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in ("Nirmala UI", "Noto Sans Bengali", "Kalpurush", "Vrinda", "SolaimanLipi"):
        if name in installed:
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def inspect_split(name: str, df: pd.DataFrame) -> dict:
    txt = df["Data"].dropna().astype(str)
    w_len, c_len = txt.str.split().str.len(), txt.str.len()
    counts = df["Label"].map(LABEL_MAP).value_counts().reindex(LABEL_ORDER, fill_value=0)
    return {
        "split": name,
        "rows": len(df),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "unique_labels": sorted(df["Label"].dropna().unique().tolist()),
        "missing_text": int(df["Data"].isna().sum()),
        "missing_label": int(df["Label"].isna().sum()),
        "empty_text": int((txt.str.strip() == "").sum()),
        "duplicate_rows_within_split": int(df.duplicated().sum()),
        "duplicate_texts_within_split": int(txt.str.strip().duplicated().sum()),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "class_pct": {k: round(float(v / len(df) * 100), 2) for k, v in counts.items()},
        "imbalance_ratio": round(float(counts.max() / counts.min()), 3),
        "word_len": {
            "min": int(w_len.min()), "max": int(w_len.max()), "mean": round(float(w_len.mean()), 2),
            "median": round(float(w_len.median()), 2), "std": round(float(w_len.std()), 2),
            "p95": round(float(w_len.quantile(0.95)), 2),
        },
        "char_len": {
            "min": int(c_len.min()), "max": int(c_len.max()), "mean": round(float(c_len.mean()), 2),
            "median": round(float(c_len.median()), 2), "std": round(float(c_len.std()), 2),
        },
        "noise": {k: int(txt.str.contains(pat).sum()) for k, pat in NOISE_PATTERNS.items()},
    }


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    font = set_bangla_font()
    splits = {n: pd.read_csv(RAW_DIR / f"{n}.csv") for n in ("Train", "Val", "Test")}
    stats = {n: inspect_split(n, df) for n, df in splits.items()}

    # Check exact text overlap across splits (data leakage check)
    sets = {n: set(df["Data"].dropna().astype(str).str.strip()) - {""} for n, df in splits.items()}
    overlap = {
        "train_val_overlap": len(sets["Train"] & sets["Val"]),
        "train_test_overlap": len(sets["Train"] & sets["Test"]),
        "val_test_overlap": len(sets["Val"] & sets["Test"]),
    }

    tr = splits["Train"].dropna(subset=["Data", "Label"]).copy()
    tr["clean_raw"] = tr["Data"].astype(str).str.strip()
    tr["Class"] = tr["Label"].map(LABEL_MAP)
    tr["word_count"] = tr["clean_raw"].str.split().str.len()
    conflicts = int((tr.groupby("clean_raw")["Label"].nunique() > 1).sum())
    tokens = [w for s in tr["clean_raw"] for w in s.split()]

    # Class distribution CSV & summary JSON
    total_all = sum(len(df) for df in splits.values())
    rows = []
    for c in LABEL_ORDER:
        t, v, te = stats["Train"]["class_counts"][c], stats["Val"]["class_counts"][c], stats["Test"]["class_counts"][c]
        rows.append({"Class": c, "Train": t, "Validation": v, "Test": te, "Total": t + v + te,
                     "Percentage": round((t + v + te) / total_all * 100, 2)})
    dist_df = pd.DataFrame(rows)
    dist_df.to_csv(TAB_DIR / "class_distribution.csv", index=False)

    summary = {
        "total_samples": total_all, "train_vocab_size_raw": len(set(tokens)),
        "train_total_tokens_raw": len(tokens), "train_conflicting_label_texts": conflicts,
        "cross_split_overlap": overlap, "splits": stats, "label_map": LABEL_MAP, "plot_font": font,
    }
    (TAB_DIR / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Total={total_all:,} | Vocab={len(set(tokens)):,} | Conflicts(Train)={conflicts} | Overlap={overlap}")

    # Figure 1: Class distribution
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    melted = dist_df.melt(id_vars="Class", value_vars=["Train", "Validation", "Test"], var_name="Split", value_name="Count")
    sns.barplot(data=melted, x="Split", y="Count", hue="Class", hue_order=LABEL_ORDER, palette=PALETTE, ax=ax[0])
    ax[0].set(title="Class Counts by Split", ylabel="Number of Comments")
    for cont in ax[0].containers:
        ax[0].bar_label(cont, fontsize=8, padding=2)
    pcts = [stats["Train"]["class_pct"][c] for c in LABEL_ORDER]
    bars = ax[1].bar(LABEL_ORDER, pcts, color=[PALETTE[c] for c in LABEL_ORDER], width=0.55)
    ax[1].set(title="Training Set Class Share (%)", ylabel="Percentage (%)", ylim=(0, max(pcts) + 12))
    ax[1].bar_label(bars, fmt="%.1f%%", fontsize=10, padding=3)
    plt.suptitle("SentNoB Dataset: Class Distribution", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "eda_01_class_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Comment length histogram & boxplot
    clip_val = int(tr["word_count"].quantile(0.99))
    sub = tr[tr["word_count"] <= clip_val]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.histplot(data=sub, x="word_count", bins=35, kde=True, color="#2563eb", ax=ax[0])
    ax[0].axvline(tr["word_count"].mean(), color="#dc2626", ls="--", label=f"Mean = {tr['word_count'].mean():.1f}")
    ax[0].axvline(tr["word_count"].median(), color="#16a34a", ls="-.", label=f"Median = {tr['word_count'].median():.1f}")
    ax[0].set(title="Comment Length Distribution (<= 99th pct)", xlabel="Word Count", ylabel="Count")
    ax[0].legend()
    sns.boxplot(data=sub, x="Class", y="word_count", order=LABEL_ORDER, hue="Class", palette=PALETTE, legend=False, ax=ax[1])
    ax[1].set(title="Comment Word Length by Class", xlabel="Sentiment Class", ylabel="Word Count")
    plt.suptitle("SentNoB Training Set: Text Length Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "eda_02_text_length_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Top 15 raw tokens per class
    strip_p = re.compile(r"[.,!?।;:\-—_'\"()\[\]{}]+")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    for ax_i, label in zip(axes, LABEL_ORDER):
        words_cnt = Counter(
            w for s in tr.loc[tr["Class"] == label, "clean_raw"] for w in strip_p.sub(" ", s).split() if len(w) >= 2
        ).most_common(15)
        ax_i.barh([w for w, _ in words_cnt][::-1], [c for _, c in words_cnt][::-1], color=PALETTE[label], alpha=0.9)
        ax_i.set(title=f"{label} (Top 15 Tokens)", xlabel="Frequency")
    plt.suptitle("Most Frequent Raw Tokens per Class (Train Set)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "eda_03_top_words_per_class.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Noise & quality overview
    ts = stats["Train"]
    items = [
        ("Duplicate rows (Train)", ts["duplicate_rows_within_split"]),
        ("Duplicate texts (Train)", ts["duplicate_texts_within_split"]),
        ("Contains English letters", ts["noise"]["has_english"]),
        ("Contains digits (0-9/০-৯)", ts["noise"]["has_digits"]),
        ("Contains symbols / emoji", ts["noise"]["has_symbols_or_emoji"]),
        ("Contains URL", ts["noise"]["has_url"]),
        ("Contains HTML", ts["noise"]["has_html"]),
    ][::-1]
    pct_vals = [v / ts["rows"] * 100 for _, v in items]
    fig, ax_n = plt.subplots(figsize=(10.5, 4.8))
    bars = ax_n.barh([k for k, _ in items], pct_vals, color="#0284c7", alpha=0.9)
    for bar, (_, count), pct in zip(bars, items, pct_vals):
        ax_n.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2, f"{count:,} ({pct:.1f}%)", va="center")
    ax_n.set(xlim=(0, max(pct_vals) + 12), xlabel="Percentage of Training Comments (%)",
             title="SentNoB Training Set: Data Quality & Noise Profile")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "eda_04_noise_and_quality_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved EDA figures & tables.")


if __name__ == "__main__":
    main()
