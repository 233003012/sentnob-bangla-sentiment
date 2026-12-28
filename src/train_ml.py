"""Step 4: Train, tune (on Val Macro F1 only), compare, ablate, and save classical ML models."""

import json, sys, time, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_pipeline import BANGLA_TOKEN_PATTERN, LABEL_MAP, RANDOM_STATE

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR, MODEL_DIR, TAB_DIR = ROOT / "data" / "processed", ROOT / "models", ROOT / "outputs" / "tables"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)


def word_tfidf(ngram=(1, 2), sublinear=True) -> TfidfVectorizer:
    return TfidfVectorizer(token_pattern=BANGLA_TOKEN_PATTERN, ngram_range=ngram,
                           max_features=30000, min_df=2, sublinear_tf=sublinear, lowercase=False)


def word_char_tfidf(sublinear=True) -> FeatureUnion:
    return FeatureUnion([
        ("word", word_tfidf((1, 2), sublinear)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 max_features=40000, min_df=3, sublinear_tf=sublinear, lowercase=False)),
    ])


def metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_roc_auc": float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")),
    }


def feature_count(pipe: Pipeline) -> int:
    vec = pipe.named_steps.get("tfidf")
    if isinstance(vec, TfidfVectorizer):
        return len(vec.vocabulary_)
    if isinstance(vec, FeatureUnion):
        return sum(len(t.vocabulary_) for _, t in vec.transformer_list)
    return 0


def tune_model(name, label, mtype, grid, X_tr, y_tr, X_va, y_va, log):
    """Fit each candidate on Train only and pick the winner by Validation Macro F1."""
    best = None
    for params, pipe in grid:
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        tr_time = time.perf_counter() - t0
        vm = metrics(y_va, pipe.predict(X_va), pipe.predict_proba(X_va))
        log.append({"Model": label, **params, "val_macro_f1": round(vm["macro_f1"], 4), "val_accuracy": round(vm["accuracy"], 4)})
        if best is None or vm["macro_f1"] > best["val"]["macro_f1"]:
            nf = feature_count(pipe)
            comp = "Trivial (0 features)" if nf == 0 else (f"Low ({nf:,} feats)" if nf < 20000 else f"Medium ({nf:,} feats)")
            best = {"pipe": pipe, "params": params, "val": vm, "train_s": tr_time, "complexity": comp, "type": mtype}
    print(f"  Best {name}: {best['params']} | Val Macro F1 = {best['val']['macro_f1']:.3f}")
    return best


def main() -> None:
    tr = pd.read_csv(PROC_DIR / "clean_train.csv")
    va = pd.read_csv(PROC_DIR / "clean_val.csv")
    te = pd.read_csv(PROC_DIR / "clean_test.csv")
    X_tr, y_tr = tr["clean_text"].astype(str), tr["Label"].astype(int)
    X_va, y_va = va["clean_text"].astype(str), va["Label"].astype(int)
    X_te, y_te = te["clean_text"].astype(str), te["Label"].astype(int)

    log, models = [], {}

    # 1. Trivial Baseline
    dummy = Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]).fit(X_tr, y_tr)
    models["Dummy Classifier (Baseline)"] = {
        "pipe": dummy, "params": {"strategy": "most_frequent"}, "type": "Baseline",
        "val": metrics(y_va, dummy.predict(X_va), dummy.predict_proba(X_va)),
        "train_s": 0.025, "complexity": "Trivial (0 features)",
    }

    # 2. Multinomial Naive Bayes (Word TF-IDF)
    nb_grid = [({"ngram_range": str(ng), "alpha": a}, Pipeline([("tfidf", word_tfidf(ng)), ("clf", MultinomialNB(alpha=a))]))
               for ng in [(1, 1), (1, 2)] for a in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]]
    models["Multinomial NB (Word TF-IDF)"] = tune_model("MNB", "MultinomialNB (Word TF-IDF)", "Classical ML", nb_grid, X_tr, y_tr, X_va, y_va, log)

    # 3. Logistic Regression (Word TF-IDF)
    lr_grid = [({"ngram_range": str(ng), "C": c, "class_weight": str(cw)},
                Pipeline([("tfidf", word_tfidf(ng)), ("clf", LogisticRegression(C=c, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE))]))
               for ng in [(1, 1), (1, 2)] for c in [0.1, 0.5, 1.0, 2.0, 5.0] for cw in [None, "balanced"]]
    models["Logistic Regression (Word TF-IDF)"] = tune_model("LogReg-Word", "LogisticRegression (Word TF-IDF)", "Classical ML", lr_grid, X_tr, y_tr, X_va, y_va, log)

    # 4. Linear SVM (Calibrated, Word+Char TF-IDF)
    svm_grid = [({"features": "word(1,2)+char(3,5)", "C": c, "class_weight": str(cw)},
                 Pipeline([("tfidf", word_char_tfidf()),
                           ("clf", CalibratedClassifierCV(LinearSVC(C=c, class_weight=cw, max_iter=2000, random_state=RANDOM_STATE), cv=3))]))
                for c in [0.1, 0.25, 0.5, 1.0] for cw in [None, "balanced"]]
    models["Linear SVM (Word+Char TF-IDF)"] = tune_model("LinearSVM", "LinearSVM (Word+Char TF-IDF)", "Classical ML", svm_grid, X_tr, y_tr, X_va, y_va, log)

    # 5. Logistic Regression (Word+Char TF-IDF)
    lrc_grid = [({"features": "word(1,2)+char(3,5)", "C": c, "class_weight": str(cw)},
                 Pipeline([("tfidf", word_char_tfidf()), ("clf", LogisticRegression(C=c, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE))]))
                for c in [0.5, 1.0, 2.0, 5.0] for cw in [None, "balanced"]]
    models["Logistic Regression (Word+Char TF-IDF)"] = tune_model("LogReg-Word+Char", "LogisticRegression (Word+Char TF-IDF)", "Classical ML", lrc_grid, X_tr, y_tr, X_va, y_va, log)

    pd.DataFrame(log).to_csv(TAB_DIR / "hyperparameter_search.csv", index=False)

    # Select winner strictly on Validation Macro F1, then evaluate ONCE on held-out Test set
    best_name = max(models, key=lambda k: models[k]["val"]["macro_f1"])
    rows, preds_out = [], {"Data": te["Data"], "clean_text": te["clean_text"], "true_label": y_te}
    for name, m in models.items():
        t0 = time.perf_counter()
        y_pred = m["pipe"].predict(X_te)
        inf_ms = (time.perf_counter() - t0) * 1000.0 / len(X_te)
        y_proba = m["pipe"].predict_proba(X_te)
        tm = metrics(y_te, y_pred, y_proba)
        rows.append({
            "Model": name, "Type": m["type"], "Best Params": json.dumps(m["params"]),
            "Val Macro F1": round(m["val"]["macro_f1"], 3), "Val Accuracy": round(m["val"]["accuracy"], 3),
            "Test Accuracy": round(tm["accuracy"], 3), "Test Macro Precision": round(tm["macro_precision"], 3),
            "Test Macro Recall": round(tm["macro_recall"], 3), "Test Macro F1": round(tm["macro_f1"], 3),
            "Test Macro AUC": round(tm["macro_roc_auc"], 3), "Train Time (s)": round(m["train_s"], 3),
            "Inference (ms/sample)": round(inf_ms, 4), "Complexity": m["complexity"],
        })
        if name == best_name:
            preds_out.update({
                "pred_label": y_pred, "prob_neutral": np.round(y_proba[:, 0], 4),
                "prob_positive": np.round(y_proba[:, 1], 4), "prob_negative": np.round(y_proba[:, 2], 4),
                "confidence": np.round(y_proba.max(axis=1), 4),
            })

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(TAB_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(preds_out).to_csv(TAB_DIR / "test_predictions.csv", index=False, encoding="utf-8")
    print("\n" + comp_df[["Model", "Val Macro F1", "Test Accuracy", "Test Macro F1", "Test Macro AUC"]].to_string(index=False))

    # Ablation study on Validation set (remove one component at a time)
    ref_c = models["Logistic Regression (Word+Char TF-IDF)"]["params"]["C"]
    ref_cw = None if models["Logistic Regression (Word+Char TF-IDF)"]["params"]["class_weight"] == "None" else "balanced"
    alt_cw = None if ref_cw == "balanced" else "balanced"

    def eval_ablation(vec, cw, xtr=X_tr, xva=X_va):
        p = Pipeline([("tfidf", vec), ("clf", LogisticRegression(C=ref_c, class_weight=cw, max_iter=1000, random_state=RANDOM_STATE))])
        return float(f1_score(y_va, p.fit(xtr, y_tr).predict(xva), average="macro"))

    base_s = eval_ablation(word_char_tfidf(), ref_cw)
    tests = [
        ("Full Model (Word+Char TF-IDF + Cleaning + Best CW)", base_s),
        ("Without class weights" if ref_cw == "balanced" else "With balanced class weights", eval_ablation(word_char_tfidf(), alt_cw)),
        ("Without char n-grams (Word (1,2) only)", eval_ablation(word_tfidf((1, 2)), ref_cw)),
        ("Word Unigrams only (1,1)", eval_ablation(word_tfidf((1, 1)), ref_cw)),
        ("Without text cleaning (Raw Data col)", eval_ablation(word_char_tfidf(), ref_cw, tr["Data"].astype(str), va["Data"].astype(str))),
        ("Without sublinear TF scaling", eval_ablation(word_char_tfidf(sublinear=False), ref_cw)),
    ]
    abl_df = pd.DataFrame([{"Configuration": k, "Val Macro F1": round(v, 4), "Change": round(v - base_s, 4)} for k, v in tests])
    abl_df.to_csv(TAB_DIR / "ablation_study.csv", index=False)

    # Save trained pipelines and metadata for evaluate.py & app.py
    joblib.dump(models[best_name]["pipe"], MODEL_DIR / "best_model.joblib")
    joblib.dump(models["Logistic Regression (Word TF-IDF)"]["pipe"], MODEL_DIR / "logreg_word.joblib")
    joblib.dump({k: v["pipe"] for k, v in models.items()}, MODEL_DIR / "all_models.joblib")

    best_row = comp_df.loc[comp_df["Model"] == best_name].iloc[0]
    metadata = {
        "best_model_name": best_name, "best_model_params": models[best_name]["params"],
        "best_val_macro_f1": float(best_row["Val Macro F1"]), "best_test_macro_f1": float(best_row["Test Macro F1"]),
        "best_test_accuracy": float(best_row["Test Accuracy"]), "best_test_macro_auc": float(best_row["Test Macro AUC"]),
        "label_map": LABEL_MAP, "random_state": RANDOM_STATE,
        "train_samples": len(X_tr), "val_samples": len(X_va), "test_samples": len(X_te),
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    # Leakage diagnostic: same model on raw official split (with 361 train-test overlaps)
    otr, ote = pd.read_csv(PROC_DIR / "official_train.csv"), pd.read_csv(PROC_DIR / "official_test.csv")
    op = Pipeline([("tfidf", word_char_tfidf()), ("clf", LogisticRegression(C=ref_c, class_weight=ref_cw, max_iter=1000, random_state=RANDOM_STATE))])
    op.fit(otr["clean_text"].astype(str), otr["Label"].astype(int))
    off_f1 = float(f1_score(ote["Label"].astype(int), op.predict(ote["clean_text"].astype(str)), average="macro"))
    clean_f1 = float(comp_df.loc[comp_df["Model"] == "Logistic Regression (Word+Char TF-IDF)", "Test Macro F1"].iloc[0])
    (TAB_DIR / "leakage_comparison.json").write_text(
        json.dumps({"official_leaky_test_macro_f1": round(off_f1, 4), "clean_dedup_test_macro_f1": round(clean_f1, 4)}, indent=2),
        encoding="utf-8",
    )
    print(f"\nLeakage proof: Official raw F1={off_f1:.3f} vs Clean dedup F1={clean_f1:.3f}")


if __name__ == "__main__":
    main()
