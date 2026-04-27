import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
except ImportError:
    SMOTE = None
    ImbPipeline = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a fraud detection model on credit card transactions."
    )
    parser.add_argument(
        "--data-path",
        default="data/creditcard",
        help="Path to the dataset (with or without .csv).",
    )
    parser.add_argument(
        "--target-col",
        default="is_fraud",
        help="Target column name.",
    )
    parser.add_argument(
        "--model",
        choices=["logreg", "rf"],
        default="logreg",
        help="Model type to train.",
    )
    parser.add_argument(
        "--rf-estimators",
        type=int,
        default=300,
        help="Number of trees for RandomForest (rf only).",
    )
    parser.add_argument(
        "--rf-max-depth",
        type=int,
        default=None,
        help="Max depth for RandomForest (rf only).",
    )
    parser.add_argument(
        "--rf-min-samples-leaf",
        type=int,
        default=1,
        help="Min samples per leaf for RandomForest (rf only).",
    )
    parser.add_argument(
        "--class-weight",
        choices=["balanced", "none"],
        default="balanced",
        help="Class weight strategy for imbalance.",
    )
    parser.add_argument(
        "--smote",
        action="store_true",
        help="Use SMOTE oversampling before training.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data to use for testing.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def build_model(
    model_name,
    class_weight,
    random_state,
    rf_estimators,
    rf_max_depth,
    rf_min_samples_leaf,
):
    if model_name == "logreg":
        return LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
        )
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=rf_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=rf_min_samples_leaf,
            random_state=random_state,
            class_weight=class_weight,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def build_preprocessor(features):
    numeric_cols = features.select_dtypes(include=["number"]).columns.tolist()
    non_numeric = [col for col in features.columns if col not in numeric_cols]
    if non_numeric:
        print(f"Dropping non-numeric columns: {', '.join(non_numeric)}")
    if not numeric_cols:
        raise ValueError("No numeric feature columns found after dropping target.")

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[("num", numeric_pipeline, numeric_cols)],
        remainder="drop",
    )


def get_proba(estimator, features):
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(features)
        if proba.ndim == 2 and proba.shape[1] > 1:
            return proba[:, 1]
    return None


def resolve_data_path(path_text):
    path = Path(path_text)
    if path.exists():
        return path
    csv_path = path.with_suffix(".csv")
    if csv_path.exists():
        return csv_path
    raise FileNotFoundError(f"Dataset not found at {path} (also checked {csv_path})")


def main():
    args = parse_args()
    data_path = resolve_data_path(args.data_path)

    df = pd.read_csv(data_path)
    if args.target_col not in df.columns:
        raise ValueError(
            f"Target column '{args.target_col}' not found. Columns: {', '.join(df.columns)}"
        )

    target = df[args.target_col]
    features = df.drop(columns=[args.target_col])

    if target.nunique() != 2:
        print("Warning: target is not binary; metrics assume binary classification.")

    if not np.issubdtype(target.dtype, np.number) and target.nunique() == 2:
        categories = pd.Categorical(target)
        mapping = dict(enumerate(categories.categories))
        target = pd.Series(categories.codes, index=target.index)
        print(f"Label mapping used: {mapping}")

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=target,
    )

    class_weight = None if args.class_weight == "none" else "balanced"
    model = build_model(
        args.model,
        class_weight,
        args.random_state,
        args.rf_estimators,
        args.rf_max_depth,
        args.rf_min_samples_leaf,
    )
    preprocessor = build_preprocessor(X_train)

    if args.smote:
        if SMOTE is None or ImbPipeline is None:
            raise ImportError(
                "SMOTE requires imbalanced-learn. Install it or rerun without --smote."
            )
        pipeline = ImbPipeline(
            steps=[
                ("preprocess", preprocessor),
                ("smote", SMOTE(random_state=args.random_state)),
                ("model", model),
            ]
        )
    else:
        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    print("Classification report:")
    print(classification_report(y_test, predictions, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    probabilities = get_proba(pipeline, X_test)
    if probabilities is not None:
        roc_auc = roc_auc_score(y_test, probabilities)
        pr_auc = average_precision_score(y_test, probabilities)
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"PR-AUC: {pr_auc:.4f}")
    else:
        print("Probability predictions unavailable; skipping ROC-AUC and PR-AUC.")


if __name__ == "__main__":
    main()
