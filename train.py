"""
Train + evaluate two models on the ALEA 'fr_doctype' task (Rule / Proposed rule / Notice).

Run:   python train.py                       (downloads the data from Hugging Face)
or:    python train.py --csv my_copy.csv     (if you saved the data locally)
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from preprocess import clean_text, extract_passage, has_leak

warnings.filterwarnings("ignore", category=FutureWarning)

DATASET = "alea-institute/alea-doc-classify"
KIND = "fr_doctype"
OUT = Path("artifacts")
OUT.mkdir(exist_ok=True)


def load_data(csv_path=None):
    if csv_path:
        df = pd.read_parquet(csv_path) if csv_path.endswith(".parquet") else pd.read_csv(csv_path)
    else:
        from datasets import load_dataset
        df = load_dataset(DATASET, split="train").to_pandas()
    print(f"Full dataset: {len(df)} rows, task types: {sorted(df['kind'].unique())}")
    return df[df["kind"] == KIND].reset_index(drop=True)


def main(csv_path):
    # ---------- 1. Load + dataset information ----------
    df = load_data(csv_path)
    print("\n=== DATASET INFO (fr_doctype subset) ===")
    df.info()
    print("\nInput column : text   |   Target column : label")

    # ---------- 2. Class distribution ----------
    dist = df["label"].value_counts()
    print("\n=== CLASS DISTRIBUTION ===\n", dist)
    ax = dist.plot(kind="bar", color=["#4C72B0", "#55A868", "#C44E52"], rot=0)
    ax.set_title("Class distribution (fr_doctype)")
    ax.set_ylabel("Number of samples")
    plt.tight_layout(); plt.savefig(OUT / "class_distribution.png", dpi=150); plt.close()

    # ---------- 3. Missing values + duplicates ----------
    print("\n=== MISSING VALUES ===\n", df[["text", "label"]].isna().sum())
    gold_col = df["gold"] if "gold" in df.columns else [None] * len(df)
    df["passage"] = [extract_passage(t, g) for t, g in zip(df["text"], gold_col)]
    print("Empty passages after extraction:", (df["passage"].str.len() == 0).sum())
    before = len(df)
    df = df[df["passage"].str.len() > 0].dropna(subset=["label"])
    dups = df.duplicated(subset="passage").sum()
    df = df.drop_duplicates(subset="passage").reset_index(drop=True)
    print(f"Duplicate passages found and removed: {dups} (rows {before} -> {len(df)})")

    # ---------- 4. Cleaning (EYEBALL THESE SAMPLES!) ----------
    df["clean"] = df["passage"].apply(clean_text)
    print("\n=== 5 SAMPLE PASSAGES AFTER EXTRACTION (check no instructions/options remain) ===")
    for i in range(min(5, len(df))):
        print(f"[{df['label'][i]}] {df['passage'][i][:220]}...\n")
    leaks = df["passage"].apply(has_leak)
    if leaks.any():
        print(f"WARNING: {leaks.sum()} passages still contain instruction/options/answer text. Examples:")
        for p in df.loc[leaks, "passage"].head(3):
            print("   ...", p[-200:])
        raise SystemExit("Stopping: fix the cleaning first, otherwise the model would see the answer.")
    print("Leak check passed: no options or answers left inside the passages.")

    # ---------- 5. Split + TF-IDF ----------
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["clean"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)
    print(f"\nTrain: {len(X_tr)}  Test: {len(X_te)}")

    def new_vec():
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)

    vectorizer = new_vec()
    Xtr_vec = vectorizer.fit_transform(X_tr)
    Xte_vec = vectorizer.transform(X_te)
    print("TF-IDF matrix:", Xtr_vec.shape)

    # ---------- 6. Train + evaluate two models ----------
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=10),
    }
    labels = sorted(df["label"].unique())
    rows, fitted = [], {}
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for name, clf in models.items():
        clf.fit(Xtr_vec, y_tr)
        pred = clf.predict(Xte_vec)
        p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
        cv = cross_val_score(make_pipeline(new_vec(), type(clf)(**clf.get_params())), X_tr, y_tr,
                             cv=skf, scoring="f1_macro").mean()
        rows.append({"model": name, "accuracy": accuracy_score(y_te, pred), "precision_macro": p,
                     "recall_macro": r, "f1_macro": f, "cv_f1_macro_5fold": cv})
        fitted[name] = clf
        print(f"\n=== {name} ===\n", classification_report(y_te, pred, zero_division=0))
        cm = confusion_matrix(y_te, pred, labels=labels)
        disp = ConfusionMatrixDisplay(cm, display_labels=labels)
        disp.plot(cmap="Blues", colorbar=False)
        plt.title(f"Confusion matrix - {name}")
        plt.tight_layout()
        plt.savefig(OUT / f"confusion_{name.replace(' ', '_').lower()}.png", dpi=150); plt.close()

    results = pd.DataFrame(rows).round(4)
    print("\n=== MODEL COMPARISON ===\n", results.to_string(index=False))
    results.to_csv(OUT / "model_comparison.csv", index=False)

    # ---------- 7. Pick best + save ----------
    best_name = results.sort_values(["f1_macro", "accuracy"], ascending=False).iloc[0]["model"]
    print("\nBest model:", best_name)
    joblib.dump(fitted[best_name], OUT / "best_model.joblib")
    joblib.dump(vectorizer, OUT / "tfidf_vectorizer.joblib")
    for name, clf in fitted.items():
        joblib.dump(clf, OUT / f"{name.replace(' ', '_').lower()}.joblib")
    meta = {"best_model": best_name, "classes": labels, "n_samples": int(len(df)),
            "dataset": DATASET, "task": KIND,
            "best_metrics": results[results.model == best_name].iloc[0].drop("model").to_dict()}
    (OUT / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved model, vectorizer and metrics in ./{OUT}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None, help="optional local .csv/.parquet copy of the dataset")
    main(ap.parse_args().csv)
