"""
train_models.py - train, compare and save the distraction-level classifier.

Run it from the project folder:

    python train_models.py

What this script does, step by step
-----------------------------------
1. Loads data/student_distraction_data.csv (the existing dataset).
2. Checks for missing values, duplicate rows and impossible values.
3. Splits the data into a training set (80%) and a test set (20%).
4. Trains SIX classification algorithms on the training set.
5. Evaluates each one on the untouched test set
   (accuracy, precision, recall, F1-score and a confusion matrix).
6. Chooses the final model using cross-validation on the TRAINING data only,
   so the test set never influences the choice.
7. Saves the final model to models/trained_model.pkl and all results to
   models/model_report.json (the website reads both files).

How data leakage is avoided
---------------------------
* The data is split BEFORE any learning happens.
* Imputing and scaling live inside a scikit-learn Pipeline, so they are
  fitted on training data only (and only on the training folds during
  cross-validation).
* The test set is used once per model, for reporting - never for choosing.
"""

import json
import math
import re
import sys
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config

warnings.filterwarnings("ignore", category=FutureWarning)


# ==========================================================================
# STEP 1 - Load the dataset and make the column names predictable
# ==========================================================================
def find_csv_file():
    """Return the path of the dataset CSV (with a friendly fallback)."""
    if config.DATA_FILE.exists():
        return config.DATA_FILE

    # The file has a different name? Use it if it is the only CSV in data/.
    csv_files = sorted(config.DATA_DIR.glob("*.csv"))
    if len(csv_files) == 1:
        print(f"Note: {config.DATA_FILE.name} not found, using {csv_files[0].name} instead.")
        return csv_files[0]

    sys.exit(
        f"\nERROR: could not find the dataset at:\n  {config.DATA_FILE}\n"
        "Run  python data/generate_data.py  first, or place your CSV in the data folder."
    )


def normalise_name(name):
    """'Study Hours (per day)' -> 'study_hours_per_day' (lower-case, underscores)."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def standardise_columns(df):
    """
    Rename the CSV columns to the clean names in config.py.

    This lets the project work even if your CSV uses names like "Study_Hours"
    or "social media hours". If a column cannot be matched we stop with a clear
    message that lists the columns we found.
    """
    normalised = {col: normalise_name(col) for col in df.columns}
    rename, used = {}, set()

    # --- target column ---
    target_matches = [c for c, n in normalised.items() if n == config.TARGET]
    if not target_matches:
        target_matches = [c for c, n in normalised.items() if "distraction" in n]
    if not target_matches:
        sys.exit(
            f"\nERROR: no target column like '{config.TARGET}' found.\n"
            f"Columns in your CSV: {list(df.columns)}"
        )
    rename[target_matches[0]] = config.TARGET
    used.add(target_matches[0])

    # --- feature columns ---
    # Order matters: match the most specific names first and "phone" last.
    match_order = [
        "social_media_hours",
        "gaming_hours",
        "sleep_hours",
        "study_hours",
        "phone_usage_hours",
    ]
    features_by_key = {f["key"]: f for f in config.FEATURES}

    for key in match_order:
        feature = features_by_key[key]
        available = [c for c in df.columns if c not in used]

        exact = [c for c in available if normalised[c] == key]
        if exact:
            chosen = exact[0]
        else:
            candidates = [
                c for c in available
                if any(word in normalised[c] for word in feature["keywords"])
            ]
            if len(candidates) > 1:
                with_hours = [c for c in candidates if "hour" in normalised[c]]
                if len(with_hours) == 1:
                    candidates = with_hours
            if len(candidates) != 1:
                sys.exit(
                    f"\nERROR: could not find a column for '{feature['label']}'.\n"
                    f"Columns in your CSV: {list(df.columns)}\n"
                    f"Fix: rename the column to '{key}' or edit FEATURES in config.py."
                )
            chosen = candidates[0]

        rename[chosen] = key
        used.add(chosen)

    ignored = [c for c in df.columns if c not in used]
    if ignored:
        print(f"Note: ignoring extra columns that are not used for training: {ignored}")

    cleaned = df.rename(columns=rename)[config.FEATURE_KEYS + [config.TARGET]].copy()
    return cleaned


def clean_target_labels(series):
    """Make sure the target only contains Low / Medium / High."""
    if pd.api.types.is_numeric_dtype(series):
        values = sorted(series.dropna().unique())
        if len(values) != len(config.LEVELS):
            sys.exit(
                f"\nERROR: the numeric target has {len(values)} distinct values, "
                f"expected {len(config.LEVELS)}."
            )
        mapping = dict(zip(values, config.LEVELS))
        print(f"Note: numeric target detected. Mapping used (smallest to largest): {mapping}")
        return series.map(mapping)

    cleaned = series.map(lambda v: str(v).strip().title() if pd.notna(v) else np.nan)
    unknown = set(cleaned.dropna().unique()) - set(config.LEVELS)
    if unknown:
        sys.exit(
            f"\nERROR: unexpected values in '{config.TARGET}': {sorted(unknown)}. "
            f"Expected only {config.LEVELS}."
        )
    return cleaned


# ==========================================================================
# STEP 2 - Data quality checks and cleaning
# ==========================================================================
def check_and_clean(df):
    """
    Report missing values, duplicates and impossible values, then clean.

    Returns the cleaned DataFrame and a dictionary of the findings, which is
    saved in the report and shown on the website.
    """
    quality = {"rows_in_file": int(len(df))}

    # Any non-numeric text in a feature column becomes "missing".
    for key in config.FEATURE_KEYS:
        df[key] = pd.to_numeric(df[key], errors="coerce")
    df[config.TARGET] = clean_target_labels(df[config.TARGET])

    # --- missing values ---
    missing = df.isna().sum()
    quality["missing_values_by_column"] = {c: int(n) for c, n in missing.items()}
    quality["missing_values_total"] = int(missing.sum())

    # Rows without a target label cannot be used for training.
    no_label = df[config.TARGET].isna()
    quality["rows_dropped_missing_target"] = int(no_label.sum())
    df = df[~no_label]

    # --- impossible values (negative hours, or more than 24 hours in a day) ---
    features = df[config.FEATURE_KEYS]
    impossible = ((features < 0) | (features > config.MAX_HOURS)).any(axis=1)
    quality["rows_dropped_impossible_values"] = int(impossible.sum())
    df = df[~impossible]

    # --- duplicates ---
    quality["duplicate_rows_found"] = int(df.duplicated().sum())
    if config.DROP_DUPLICATES:
        df = df.drop_duplicates()
        quality["duplicate_rows_removed"] = quality["duplicate_rows_found"]
    else:
        quality["duplicate_rows_removed"] = 0

    df = df.reset_index(drop=True)
    quality["rows_used"] = int(len(df))
    quality["remaining_missing_feature_values"] = int(df[config.FEATURE_KEYS].isna().sum().sum())
    quality["missing_value_handling"] = (
        "Any remaining missing feature values are filled with the training-set median "
        "inside the model pipeline (fitted on training data only)."
    )

    print("\nData quality report")
    print("-------------------")
    print(f"Rows in file:                 {quality['rows_in_file']}")
    print(f"Missing values (total):       {quality['missing_values_total']}")
    print(f"Rows dropped (no label):      {quality['rows_dropped_missing_target']}")
    print(f"Rows dropped (impossible):    {quality['rows_dropped_impossible_values']}")
    print(f"Duplicate rows found/removed: {quality['duplicate_rows_found']}/{quality['duplicate_rows_removed']}")
    print(f"Rows used for modelling:      {quality['rows_used']}")
    return df, quality


# ==========================================================================
# STEP 3 - Define the six models
# ==========================================================================
def build_models():
    """
    Return {name: (estimator, needs_scaling)}.

    Feature scaling (StandardScaler) is used for the models that depend on
    distances or gradient-based optimisation: Logistic Regression, KNN and SVM.
    Trees, Random Forest and Naive Bayes do not need it.

    The settings below are sensible fixed defaults. They are NOT tuned, which
    keeps the comparison simple and beginner-friendly.
    """
    rs = config.RANDOM_STATE
    return {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=rs), True),
        "Decision Tree": (DecisionTreeClassifier(max_depth=5, random_state=rs), False),
        "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=rs), False),
        "K-Nearest Neighbors": (KNeighborsClassifier(n_neighbors=7), True),
        "Support Vector Machine": (SVC(kernel="rbf", probability=True, random_state=rs), True),
        "Naive Bayes": (GaussianNB(), False),
    }


def make_pipeline(estimator, needs_scaling):
    """Imputer -> (optional) scaler -> model, all fitted on training data only."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if needs_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


# ==========================================================================
# STEP 4 - Evaluate the models
# ==========================================================================
def evaluate_on_test_set(pipeline, X_test, y_test):
    """Accuracy, macro precision/recall/F1 and confusion matrix on the test set."""
    predictions = pipeline.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, labels=config.LEVELS, average="macro", zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=config.LEVELS)
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": matrix.tolist(),
    }


def train_and_compare(X_train, X_test, y_train, y_test):
    """Train every model, cross-validate on the training data, test once."""
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    results, fitted = [], {}

    for name, (estimator, needs_scaling) in build_models().items():
        pipeline = make_pipeline(estimator, needs_scaling)

        # Cross-validation uses ONLY the training data.
        cv_scores = cross_validate(
            pipeline, X_train, y_train, cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
        )

        # Fit on the full training set, then score once on the test set.
        pipeline.fit(X_train, y_train)
        scores = evaluate_on_test_set(pipeline, X_test, y_test)

        scores.update({
            "name": name,
            "uses_scaling": needs_scaling,
            "description": config.ALGORITHM_NOTES.get(name, ""),
            "cv_accuracy_mean": float(cv_scores["test_accuracy"].mean()),
            "cv_f1_mean": float(cv_scores["test_f1_macro"].mean()),
            "cv_f1_std": float(cv_scores["test_f1_macro"].std()),
        })
        results.append(scores)
        fitted[name] = pipeline

    return results, fitted


def print_results_table(results):
    print("\nModel comparison (test set, macro-averaged precision/recall/F1)")
    print("-" * 92)
    print(f"{'Algorithm':<24}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}{'CV F1 (mean +/- sd)':>28}")
    print("-" * 92)
    for r in results:
        cv_text = f"{r['cv_f1_mean']:.3f} +/- {r['cv_f1_std']:.3f}"
        print(f"{r['name']:<24}{r['accuracy']:>10.3f}{r['precision']:>11.3f}{r['recall']:>9.3f}{r['f1']:>9.3f}{cv_text:>28}")

    print("\nConfusion matrices (rows = actual, columns = predicted)")
    for r in results:
        print(f"\n{r['name']}")
        print(f"{'':>16}" + "".join(f"{lvl:>9}" for lvl in config.LEVELS))
        for level, row in zip(config.LEVELS, r["confusion_matrix"]):
            print(f"{'actual ' + level:>16}" + "".join(f"{n:>9}" for n in row))


# ==========================================================================
# STEP 5 - Choose the final model and explain the choice
# ==========================================================================
def choose_best_model(results):
    """
    Pick the model with the highest mean macro-F1 in cross-validation on the
    training data. Ties are broken by lower variation between folds, then by
    the test-set F1.
    """
    return sorted(results, key=lambda r: (-r["cv_f1_mean"], r["cv_f1_std"], -r["f1"]))[0]


def explain_choice(best, results):
    """Build a short plain-English explanation from the real numbers."""
    by_cv = sorted(results, key=lambda r: -r["cv_f1_mean"])
    others = [r for r in by_cv if r["name"] != best["name"]]
    runner_up = others[0] if others else None
    reasons = []

    reasons.append(
        f"{best['name']} was selected because it had the highest mean macro F1-score "
        f"in {config.CV_FOLDS}-fold cross-validation on the training data "
        f"({best['cv_f1_mean']:.3f}). Macro F1 gives Low, Medium and High equal weight, "
        "so a model cannot score well by ignoring one class."
    )

    if runner_up is not None:
        gap = best["cv_f1_mean"] - runner_up["cv_f1_mean"]
        if gap < 0.01:
            reasons.append(
                f"The margin over {runner_up['name']} ({runner_up['cv_f1_mean']:.3f}) is only "
                f"{gap:.3f}, so the two perform very similarly on this dataset."
            )
        else:
            reasons.append(
                f"It finished {gap:.3f} ahead of the runner-up, {runner_up['name']} "
                f"({runner_up['cv_f1_mean']:.3f})."
            )

    reasons.append(
        f"On the held-out test set it scored accuracy {best['accuracy']:.3f}, "
        f"precision {best['precision']:.3f}, recall {best['recall']:.3f} and "
        f"F1 {best['f1']:.3f} (precision, recall and F1 are macro averages)."
    )

    best_on_test = max(results, key=lambda r: r["f1"])
    if best_on_test["name"] != best["name"] and best_on_test["f1"] > best["f1"]:
        reasons.append(
            f"{best_on_test['name']} scored slightly higher on the test set "
            f"(F1 {best_on_test['f1']:.3f}). The test set was deliberately not used to choose the "
            "model, because choosing on it would make the reported score overly optimistic."
        )

    # Where does the selected model make its mistakes?
    matrix = np.array(best["confusion_matrix"])
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    if off_diagonal.sum() == 0:
        reasons.append("It made no mistakes on the test set.")
    else:
        i, j = np.unravel_index(off_diagonal.argmax(), off_diagonal.shape)
        reasons.append(
            f"Its most common mistake was predicting {config.LEVELS[j]} for students whose "
            f"label is {config.LEVELS[i]} ({int(off_diagonal[i, j])} of {int(matrix.sum())} test rows)."
        )

    reasons.append(
        "These numbers come from a synthetic dataset, so they show how well each algorithm "
        "recovers the patterns in generated data. They are not a claim about accuracy on real students."
    )
    return reasons


# ==========================================================================
# STEP 6 - Numbers for the website (feature ranges and dashboard charts)
# ==========================================================================
def build_feature_stats(df):
    """Min / max / mean for each input. Used for form hints and explanations."""
    stats = []
    for feature in config.FEATURES:
        column = df[feature["key"]]
        maximum = float(column.max())
        stats.append({
            "key": feature["key"],
            "label": feature["label"],
            "hint": feature["hint"],
            "min": round(float(column.min()), 2),
            "max": round(maximum, 2),
            "mean": round(float(column.mean()), 3),
            "median": round(float(column.median()), 2),
            "std": round(float(column.std()), 3),
            # Upper end of the slider on the prediction page.
            "slider_max": int(min(config.MAX_HOURS, math.ceil(maximum) + 2)),
        })
    return stats


def build_analysis(df, best_pipeline, X_test, y_test):
    """Summaries used by the dashboard page."""
    class_counts = {lvl: int((df[config.TARGET] == lvl).sum()) for lvl in config.LEVELS}

    # Average of each input within each distraction level.
    means = df.groupby(config.TARGET)[config.FEATURE_KEYS].mean()
    feature_means = {
        lvl: {key: round(float(means.loc[lvl, key]), 2) for key in config.FEATURE_KEYS}
        for lvl in config.LEVELS if lvl in means.index
    }

    # Histogram of each input, split by distraction level (8 equal-width bins).
    histograms = {}
    for key in config.FEATURE_KEYS:
        low, high = float(df[key].min()), float(df[key].max())
        if high == low:
            high = low + 1.0
        edges = np.linspace(low, high, 9)
        labels = [f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in range(8)]
        counts = {}
        for lvl in config.LEVELS:
            values = df.loc[df[config.TARGET] == lvl, key]
            counts[lvl] = [int(c) for c in np.histogram(values, bins=edges)[0]]
        histograms[key] = {"bins": labels, "counts": counts}

    # Permutation importance: how much does test accuracy drop when one input
    # is shuffled? A bigger drop means the model relies on that input more.
    importance = permutation_importance(
        best_pipeline, X_test, y_test, scoring="accuracy",
        n_repeats=10, random_state=config.RANDOM_STATE,
    )
    labels_by_key = {f["key"]: f["label"] for f in config.FEATURES}
    importance_list = sorted(
        [
            {
                "key": key,
                "label": labels_by_key[key],
                "importance": round(float(importance.importances_mean[i]), 4),
                "std": round(float(importance.importances_std[i]), 4),
            }
            for i, key in enumerate(config.FEATURE_KEYS)
        ],
        key=lambda item: -item["importance"],
    )

    return {
        "class_counts": class_counts,
        "feature_means_by_level": feature_means,
        "histograms": histograms,
        "permutation_importance": importance_list,
    }


# ==========================================================================
# Main program
# ==========================================================================
def main():
    print("Student Distraction Analyzer - model training")
    print("=============================================")

    # 1. Load -----------------------------------------------------------
    csv_path = find_csv_file()
    print(f"Loading: {csv_path}")
    raw = pd.read_csv(csv_path)
    df = standardise_columns(raw)

    # 2. Check and clean -----------------------------------------------
    df, quality = check_and_clean(df)
    if df[config.TARGET].nunique() < len(config.LEVELS):
        sys.exit("\nERROR: the cleaned data does not contain all three distraction levels.")

    # 3. Split BEFORE any fitting (avoids leakage) ------------------------
    X = df[config.FEATURE_KEYS]
    y = df[config.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,          # keep the Low/Medium/High mix the same in both sets
    )
    print(f"\nTraining rows: {len(X_train)}   Test rows: {len(X_test)}   random_state={config.RANDOM_STATE}")

    # 4. Train and compare ----------------------------------------------
    print("Training and evaluating six algorithms (this takes a few seconds)...")
    results, fitted = train_and_compare(X_train, X_test, y_train, y_test)
    print_results_table(results)

    # 5. Choose the final model -------------------------------------------
    best = choose_best_model(results)
    reasons = explain_choice(best, results)
    print(f"\nSelected model: {best['name']}")
    for line in reasons:
        print(f"  - {line}")

    best_pipeline = fitted[best["name"]]

    # 6. Save everything the website needs ---------------------------------
    analysis = build_analysis(df, best_pipeline, X_test, y_test)

    report = {
        "meta": {
            "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "scikit_learn_version": sklearn.__version__,
            "random_state": config.RANDOM_STATE,
            "test_size": config.TEST_SIZE,
            "cv_folds": config.CV_FOLDS,
            "rows_total": int(len(df)),
            "rows_train": int(len(X_train)),
            "rows_test": int(len(X_test)),
            "dataset_file": csv_path.name,
            "dataset_is_synthetic": True,
        },
        "levels": config.LEVELS,
        "data_quality": quality,
        "features": build_feature_stats(df),
        "models": results,
        "selected_model": {"name": best["name"], "reasons": reasons},
        "analysis": analysis,
    }

    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(best_pipeline, config.MODEL_FILE)
    with open(config.REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(f"\nSaved model:  {config.MODEL_FILE}")
    print(f"Saved report: {config.REPORT_FILE}")
    print("\nDone. Start the website with:  python app.py")


if __name__ == "__main__":
    main()
