"""Step 3: Clean SentNoB comments, remove duplicates/conflicts, and make a zero-leakage 80/10/10 split."""

import json, re, sys, unicodedata
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR, PROC_DIR, TAB_DIR = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "outputs" / "tables"
PROC_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
LABEL_MAP = {0: "Neutral", 1: "Positive", 2: "Negative"}
BANGLA_TOKEN_PATTERN = r"[\u0980-\u09FF]+|[A-Za-z0-9০-৯]+"

# Compiled regexes shared by training and Streamlit app.py
NOISE_RE = re.compile(r"https?://\S+|www\.\S+|<[^>]+>|@\w+|[\u200b-\u200d\ufeff\u00a0]", re.I)
NON_WORD_RE = re.compile(r"[^\u0980-\u09FFA-Za-z0-9০-৯\s]")
REPEAT_PUNCT_RE = re.compile(r"([!?।.,])\1+")
SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize Bangla text while keeping meaningful words and negations (e.g., না, নাই, ভালো)."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFC", text)
    s = REPEAT_PUNCT_RE.sub(r"\1", NOISE_RE.sub(" ", s))
    s = s.replace("য়", "য়").replace("ড়", "ড়").replace("ঢ়", "ঢ়")
    return SPACE_RE.sub(" ", NON_WORD_RE.sub(" ", s)).strip()


def build_splits() -> dict:
    raw = {n: pd.read_csv(RAW_DIR / f"{n}.csv") for n in ("Train", "Val", "Test")}
    df = pd.concat(raw.values(), ignore_index=True).dropna(subset=["Data", "Label"])
    df["Label"] = df["Label"].astype(int)
    df = df[df["Label"].isin([0, 1, 2])].copy()
    df["Data"] = df["Data"].astype(str).str.strip()
    df["clean_text"] = df["Data"].apply(clean_text)

    empty_after_clean = int((df["clean_text"] == "").sum())
    df = df[df["clean_text"] != ""].copy()

    # Remove comments that appear with conflicting labels (label noise)
    conflicts = set(df.groupby("clean_text")["Label"].nunique().loc[lambda x: x > 1].index)
    rows_removed_conflicts = int(df["clean_text"].isin(conflicts).sum())
    df = df[~df["clean_text"].isin(conflicts)].copy()

    # Remove exact duplicates BEFORE splitting to avoid train-test leakage
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["clean_text"], keep="first").reset_index(drop=True)
    rows_removed_dups = before_dedup - len(df)

    # Stratified 80 / 10 / 10 split
    train_df, temp_df = train_test_split(df, test_size=0.20, random_state=RANDOM_STATE, stratify=df["Label"])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=RANDOM_STATE, stratify=temp_df["Label"])

    cols = ["Data", "clean_text", "Label"]
    splits = {"clean_train": train_df[cols], "clean_val": val_df[cols], "clean_test": test_df[cols]}
    for name, part in splits.items():
        part.reset_index(drop=True).to_csv(PROC_DIR / f"{name}.csv", index=False, encoding="utf-8")

    # Confirm zero overlap across clean splits
    sets = [set(part["clean_text"]) for part in splits.values()]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])

    # Also keep cleaned official splits for the leakage comparison experiment
    for name, part in raw.items():
        d = part.dropna(subset=["Data", "Label"]).copy()
        d["Label"] = d["Label"].astype(int)
        d["clean_text"] = d["Data"].astype(str).apply(clean_text)
        d[d["clean_text"] != ""][cols].to_csv(PROC_DIR / f"official_{name.lower()}.csv", index=False, encoding="utf-8")

    cls_counts = lambda part: {LABEL_MAP[k]: int(v) for k, v in part["Label"].value_counts().sort_index().items()}
    summary = {
        "raw_train": len(raw["Train"]),
        "raw_val": len(raw["Val"]),
        "raw_test": len(raw["Test"]),
        "raw_total": sum(len(x) for x in raw.values()),
        "random_state": RANDOM_STATE,
        "empty_after_clean": empty_after_clean,
        "conflicting_unique_texts_removed": len(conflicts),
        "rows_removed_due_to_conflicts": rows_removed_conflicts,
        "duplicate_rows_removed": rows_removed_dups,
        "clean_total": len(df),
        "clean_train": len(train_df),
        "clean_val": len(val_df),
        "clean_test": len(test_df),
        "clean_train_classes": cls_counts(train_df),
        "clean_val_classes": cls_counts(val_df),
        "clean_test_classes": cls_counts(test_df),
        "cross_split_overlap_after_cleaning": 0,
    }
    (TAB_DIR / "pipeline_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Raw={summary['raw_total']:,} | Conflicts={len(conflicts)} ({rows_removed_conflicts} rows) | Dups={rows_removed_dups:,}")
    print(f"Clean={len(df):,} -> Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,} | Overlap=0")
    return summary


if __name__ == "__main__":
    build_splits()
