import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

AGE_CATEGORY_MAP = {
    "18-24": 0,
    "25-29": 1,
    "30-34": 2,
    "35-39": 3,
    "40-44": 4,
    "45-49": 5,
    "50-54": 6,
    "55-59": 7,
    "60-64": 8,
    "65-69": 9,
    "70-74": 10,
    "75-79": 11,
    "80 or older": 12,
}

GEN_HEALTH_MAP = {
    "Poor": 0,
    "Fair": 1,
    "Good": 2,
    "Very good": 3,
    "Excellent": 4,
}

FEATURE_ORDER = [
    "bmi",
    "smoking",
    "alcohol_drinking",
    "physical_health_days",
    "mental_health_days",
    "diff_walking",
    "is_male",
    "age_bracket",
    "physical_activity",
    "gen_health_score",
    "sleep_hours",
]

TARGETS = {
    "heart_disease": ("HeartDisease", "Heart Disease"),
    "diabetes": ("Diabetic", "Diabetes"),
    "stroke": ("Stroke", "Stroke"),
    "asthma": ("Asthma", "Asthma"),
    "kidney_disease": ("KidneyDisease", "Kidney Disease"),
}


def locate_csv(explicit_path: str | None) -> Path:
    if explicit_path:
        path = Path(explicit_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV not found at: {path}")
        return path

    import kagglehub

    print("Downloading CDC BRFSS dataset via kagglehub...")
    dataset_dir = Path(
        kagglehub.dataset_download(
            "kamilpytlak/personal-key-indicators-of-heart-disease"
        )
    )
    matches = list(dataset_dir.rglob("heart_2020_cleaned.csv"))
    if not matches:
        raise FileNotFoundError(
            f"heart_2020_cleaned.csv not found inside {dataset_dir}"
        )
    print(f"Located dataset at: {matches[0]}")
    return matches[0]


def preprocess_features(df: pd.DataFrame) -> pd.DataFrame:
    yes_no = lambda s: (s.astype(str).str.strip().str.lower() == "yes").astype(int)

    features = pd.DataFrame(
        {
            "bmi": pd.to_numeric(df["BMI"], errors="coerce"),
            "smoking": yes_no(df["Smoking"]),
            "alcohol_drinking": yes_no(df["AlcoholDrinking"]),
            "physical_health_days": pd.to_numeric(
                df["PhysicalHealth"], errors="coerce"
            ),
            "mental_health_days": pd.to_numeric(df["MentalHealth"], errors="coerce"),
            "diff_walking": yes_no(df["DiffWalking"]),
            "is_male": (
                df["Sex"].astype(str).str.strip().str.lower() == "male"
            ).astype(int),
            "age_bracket": df["AgeCategory"].map(AGE_CATEGORY_MAP),
            "physical_activity": yes_no(df["PhysicalActivity"]),
            "gen_health_score": df["GenHealth"].map(GEN_HEALTH_MAP),
            "sleep_hours": pd.to_numeric(df["SleepTime"], errors="coerce"),
        }
    )
    return features[FEATURE_ORDER]


def build_candidate_models(pos_weight: float):
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=500, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=10,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.06,
            max_depth=5,
            class_weight="balanced",
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            learning_rate=0.06,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        ),
    }


def extract_feature_importances(model, feature_names: list[str]) -> dict:
    estimator = model.named_steps["classifier"] if isinstance(model, Pipeline) else model
    if hasattr(estimator, "feature_importances_"):
        raw = np.array(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw = np.abs(estimator.coef_[0]).astype(float)
    else:
        return {}

    total = raw.sum()
    normalized = (raw / total) if total > 0 else raw
    ranked = sorted(
        zip(feature_names, normalized), key=lambda pair: pair[1], reverse=True
    )
    return {name: round(float(score), 4) for name, score in ranked}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional local path to heart_2020_cleaned.csv",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=80000,
        help="Max deduplicated rows to use (0 = all rows)",
    )
    args = parser.parse_args()

    csv_path = locate_csv(args.csv)
    raw_df = pd.read_csv(csv_path)
    original_rows = len(raw_df)
    raw_df = raw_df.drop_duplicates().reset_index(drop=True)
    print(f"Loaded {original_rows:,} rows -> {len(raw_df):,} unique rows.")

    X_all = preprocess_features(raw_df)
    valid_mask = X_all.notna().all(axis=1)
    raw_df = raw_df.loc[valid_mask].reset_index(drop=True)
    X_all = X_all.loc[valid_mask].reset_index(drop=True)

    if args.max_rows > 0 and len(raw_df) > args.max_rows:
        sample_idx = raw_df.sample(n=args.max_rows, random_state=42).index
        raw_df = raw_df.loc[sample_idx].reset_index(drop=True)
        X_all = X_all.loc[sample_idx].reset_index(drop=True)
        print(f"Sampled {len(raw_df):,} rows for fast CPU training.")

    saved_models = {}
    metrics_report = {
        "dataset": {
            "name": "CDC BRFSS 2020 Personal Key Indicators",
            "original_rows": int(original_rows),
            "used_rows": int(len(raw_df)),
            "features": FEATURE_ORDER,
            "diseases_predicted": [label for _, label in TARGETS.values()],
        },
        "selection_criterion": "3-fold Stratified CV ROC-AUC",
        "diseases": {},
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    for disease_key, (col_name, display_name) in TARGETS.items():
        # For Diabetic, treat diagnosed "Yes" as positive (1)
        y = (raw_df[col_name].astype(str).str.strip() == "Yes").astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y, test_size=0.2, stratify=y, random_state=42
        )

        neg = int((y_train == 0).sum())
        pos = int((y_train == 1).sum())
        pos_weight = neg / max(pos, 1)

        print(f"\n=== {display_name} (Positive rate: {y.mean()*100:.2f}%) ===")
        candidates = build_candidate_models(pos_weight)

        comparison = []
        best_name = None
        best_cv_auc = -1.0
        best_model = None

        for model_name, model in candidates.items():
            cv_auc = cross_val_score(
                model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

            entry = {
                "model_name": model_name,
                "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
                "cv_roc_auc_std": round(float(cv_auc.std()), 4),
                "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "test_precision": round(
                    float(precision_score(y_test, y_pred, zero_division=0)), 4
                ),
                "test_recall": round(float(recall_score(y_test, y_pred)), 4),
                "test_f1": round(float(f1_score(y_test, y_pred)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
                "confusion_matrix": {
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                },
            }
            comparison.append(entry)
            print(
                f"  {model_name:22s} | CV AUC: {entry['cv_roc_auc_mean']:.4f} "
                f"| Test AUC: {entry['test_roc_auc']:.4f} "
                f"| Recall: {entry['test_recall']:.4f}"
            )

            if entry["cv_roc_auc_mean"] > best_cv_auc:
                best_cv_auc = entry["cv_roc_auc_mean"]
                best_name = model_name
                best_model = model

        saved_models[disease_key] = {
            "display_name": display_name,
            "model_name": best_name,
            "model": best_model,
            "positive_rate": round(float(y.mean()), 4),
            "feature_importances": extract_feature_importances(
                best_model, FEATURE_ORDER
            ),
        }
        metrics_report["diseases"][disease_key] = {
            "display_name": display_name,
            "positive_rate": round(float(y.mean()), 4),
            "selected_model": best_name,
            "feature_importances": saved_models[disease_key]["feature_importances"],
            "model_comparison": sorted(
                comparison, key=lambda r: r["cv_roc_auc_mean"], reverse=True
            ),
        }

    artifacts_dir = Path(__file__).resolve().parents[2] / "backend" / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifacts_dir / "brfss_multidisease_models.joblib"
    metrics_path = artifacts_dir / "brfss_multidisease_metrics.json"

    joblib.dump(
        {"feature_order": FEATURE_ORDER, "models": saved_models},
        model_path,
        compress=3,
    )
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2)

    print(f"\nSaved 5 trained models -> {model_path}")
    print(f"Saved comparison report -> {metrics_path}")


if __name__ == "__main__":
    main()
