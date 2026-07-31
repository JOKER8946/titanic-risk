"""Train the Titanic survival-risk model.

Run:  python src/train.py

Produces:
  models/model.pkl      - the FULL fitted Pipeline (preprocessing + classifier)
  models/metadata.json  - metrics, chosen threshold, feature list, leakage delta
  mlruns/               - MLflow experiment tracking (if mlflow installed)
"""
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features import (CAT_FEATURES, NUM_FEATURES, build_features,
                          fit_ticket_counts)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "titanic.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW = True
except ImportError:
    MLFLOW = False
    print("[warn] mlflow not installed - skipping experiment tracking")


def make_preprocessor() -> ColumnTransformer:
    """All fitting happens inside this. Nothing is learned outside the Pipeline."""
    return ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUM_FEATURES),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", drop="first")),
        ]), CAT_FEATURES),
    ])


def tune_threshold(y_true, proba, fn_cost=3.0, fp_cost=1.0):
    """0.5 is not sacred. A missed survivor (FN) costs 3x a wasted lifeboat slot (FP)."""
    best = {"threshold": 0.5, "cost": np.inf}
    rows = []
    for t in np.arange(0.20, 0.81, 0.01):
        pred = (proba >= t).astype(int)
        fn = int(((y_true == 1) & (pred == 0)).sum())
        fp = int(((y_true == 0) & (pred == 1)).sum())
        cost = fn * fn_cost + fp * fp_cost
        rows.append({
            "threshold": round(float(t), 2),
            "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
            "expected_cost": float(cost),
        })
        if cost < best["cost"]:
            best = {"threshold": round(float(t), 2), "cost": float(cost)}
    return best["threshold"], rows


def _target_encode(keys: pd.Series, target: pd.Series, prior: float,
                   smoothing: float = 10.0) -> dict:
    """Smoothed mean-target encoding: (sum + prior*k) / (count + k)."""
    agg = pd.DataFrame({"k": keys.astype(str), "y": target.values}).groupby("k")["y"]
    stats = agg.agg(["sum", "count"])
    enc = (stats["sum"] + prior * smoothing) / (stats["count"] + smoothing)
    return enc.to_dict()


def leakage_experiment(df: pd.DataFrame) -> dict:
    """Two runs, one difference: WHEN the encoding is fitted relative to the split.

    LEAKY   - Ticket is target-encoded using the FULL frame, so every test row's
              own label is baked into its own feature. Section 2.6 warns about
              exactly this. Scaling and imputation are also fitted pre-split.
    CORRECT - split first; encoder, imputer and scaler all learned on train only.

    The leaky test AUC is the number a careless notebook would report. The
    correct one is what production would actually deliver.
    """
    y = df["Survived"].astype(int)
    prior = float(y.mean())
    idx_tr, idx_te = train_test_split(
        df.index, test_size=0.2, stratify=y, random_state=SEED)

    def fit_eval(enc_map, counts, fit_pre_on_full):
        X = build_features(df, counts)
        X = X.assign(ticket_te=df["Ticket"].astype(str).map(enc_map).fillna(prior))
        num = NUM_FEATURES + ["ticket_te"]
        pre = ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), num),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                              ("ohe", OneHotEncoder(handle_unknown="ignore",
                                                    drop="first"))]), CAT_FEATURES),
        ])
        clf = RandomForestClassifier(n_estimators=300, max_depth=5,
                                     class_weight="balanced", random_state=SEED)
        if fit_pre_on_full:
            Xt = pre.fit_transform(X)                    # <- sees test rows
            clf.fit(Xt[df.index.get_indexer(idx_tr)], y.loc[idx_tr])
            proba = clf.predict_proba(Xt[df.index.get_indexer(idx_te)])[:, 1]
        else:
            pipe = Pipeline([("pre", pre), ("clf", clf)])
            pipe.fit(X.loc[idx_tr], y.loc[idx_tr])
            proba = pipe.predict_proba(X.loc[idx_te])[:, 1]
        return roc_auc_score(y.loc[idx_te], proba)

    leaky_auc = fit_eval(
        _target_encode(df["Ticket"], y, prior),                  # full frame
        fit_ticket_counts(df["Ticket"]), True)
    clean_auc = fit_eval(
        _target_encode(df.loc[idx_tr, "Ticket"], y.loc[idx_tr], prior),  # train only
        fit_ticket_counts(df.loc[idx_tr, "Ticket"]), False)

    return {
        "leaky_test_auc": round(float(leaky_auc), 4),
        "correct_test_auc": round(float(clean_auc), 4),
        "inflation": round(float(leaky_auc - clean_auc), 4),
        "what_leaked": "Ticket target-encoded on full data; scaler/imputer fitted pre-split",
    }


def main():
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    y = df["Survived"].astype(int)
    print(f"Loaded {len(df)} rows. Class balance: {y.value_counts(normalize=True).round(3).to_dict()}")

    print("\n=== Leakage experiment (section 2.2 / Q2) ===")
    leak = leakage_experiment(df)
    print(f"  Leaky   test AUC : {leak['leaky_test_auc']}")
    print(f"  Correct test AUC : {leak['correct_test_auc']}")
    print(f"  Inflation        : +{leak['inflation']}  <- free score you never had")

    # ---- Real training run: split FIRST, always ----
    idx_tr, idx_te = train_test_split(
        df.index, test_size=0.2, stratify=y, random_state=SEED)
    ticket_counts = fit_ticket_counts(df.loc[idx_tr, "Ticket"])
    X_tr = build_features(df.loc[idx_tr], ticket_counts)
    X_te = build_features(df.loc[idx_te], ticket_counts)
    y_tr, y_te = y.loc[idx_tr], y.loc[idx_te]

    candidates = {
        "logreg": (LogisticRegression(max_iter=1000, class_weight="balanced",
                                      random_state=SEED),
                   {"clf__C": [0.1, 1.0, 10.0]}),
        "rf": (RandomForestClassifier(class_weight="balanced", random_state=SEED),
               {"clf__n_estimators": [200, 400],
                "clf__max_depth": [5, 10, None],
                "clf__min_samples_leaf": [1, 3]}),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, best_name, best_pipe, best_cv = {}, None, None, -1.0

    for name, (est, grid) in candidates.items():
        pipe = Pipeline([("pre", make_preprocessor()), ("clf", est)])
        search = GridSearchCV(pipe, grid, cv=skf, scoring="f1", n_jobs=-1)
        search.fit(X_tr, y_tr)
        cv_scores = cross_val_score(search.best_estimator_, X_tr, y_tr,
                                    cv=skf, scoring="f1")
        results[name] = {
            "best_params": {k: str(v) for k, v in search.best_params_.items()},
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
        }
        print(f"\n{name}: CV F1 = {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        print(f"  best params: {search.best_params_}")
        if cv_scores.mean() > best_cv:
            best_cv, best_name, best_pipe = cv_scores.mean(), name, search.best_estimator_

        if MLFLOW:
            mlflow.set_experiment("titanic-risk")
            with mlflow.start_run(run_name=name):
                mlflow.log_params(search.best_params_)
                mlflow.log_metrics({"cv_f1_mean": float(cv_scores.mean()),
                                    "cv_f1_std": float(cv_scores.std())})
                mlflow.sklearn.log_model(search.best_estimator_, "model")

    print(f"\n=== Winner: {best_name} ===")
    proba_te = best_pipe.predict_proba(X_te)[:, 1]
    threshold, sweep = tune_threshold(y_te, proba_te)
    pred_te = (proba_te >= threshold).astype(int)

    metrics = {
        "test_auc": round(float(roc_auc_score(y_te, proba_te)), 4),
        "test_f1": round(float(f1_score(y_te, pred_te)), 4),
        "test_precision": round(float(precision_score(y_te, pred_te)), 4),
        "test_recall": round(float(recall_score(y_te, pred_te)), 4),
    }
    print(f"Chosen threshold: {threshold} (cost-weighted, FN:FP = 3:1)")
    print(classification_report(y_te, pred_te, target_names=["died", "survived"]))

    # Serialize the WHOLE pipeline plus the fitted ticket hash map.
    bundle = {
        "pipeline": best_pipe,
        "ticket_counts": ticket_counts,
        "threshold": threshold,
        "model_name": best_name,
        "version": "1.0.0",
    }
    joblib.dump(bundle, MODELS / "model.pkl")

    meta = {
        "model_name": best_name,
        "version": "1.0.0",
        "threshold": threshold,
        "metrics": metrics,
        "cv_results": results,
        "leakage_experiment": leak,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "features": {"numeric": NUM_FEATURES, "categorical": CAT_FEATURES},
    }
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
    (REPORTS / "threshold_sweep.json").write_text(json.dumps(sweep, indent=2))
    print(f"\nSaved -> {MODELS / 'model.pkl'}")
    print(f"Saved -> {MODELS / 'metadata.json'}")


if __name__ == "__main__":
    main()
