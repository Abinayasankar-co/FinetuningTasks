"""Baseline 1: TF-IDF (word + char n-grams) + Logistic Regression on CPU."""

from __future__ import annotations

import time

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from finetuning_tasks.experiments.data_utils import (
    MODEL_ROOT,
    OUTPUT_ROOT,
    save_evaluation,
)

EXP_NAME = "exp01_tfidf_logreg"


def build_pipeline(max_word_features: int = 50_000, max_char_features: int = 50_000, c: float = 4.0) -> Pipeline:
    """Build combined word + char_wb TF-IDF + Logistic Regression pipeline."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_word_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    min_df=2,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=max_char_features,
                    sublinear_tf=True,
                    min_df=3,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("tfidf", features),
            ("clf", LogisticRegression(C=c, max_iter=1000, solver="lbfgs")),
        ]
    )


def run(
    config: dict,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    run_id: str,
) -> dict:
    config = config or {}
    c = float(config.get("C", 4.0))
    max_word_features = int(config.get("max_word_features", 50_000))
    max_char_features = int(config.get("max_char_features", 50_000))
    run_name = str(config.get("run_name", EXP_NAME))
    model_dir = MODEL_ROOT / run_name / run_id
    output_dir = OUTPUT_ROOT / run_name / run_id
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    pipeline = build_pipeline(max_word_features, max_char_features, c)
    pipeline.fit(train_df["text"], train_df["label_id"])
    train_seconds = round(time.time() - start, 2)

    test_pred = pipeline.predict(test_df["text"])

    joblib.dump(pipeline, model_dir / "model.joblib")

    metrics = save_evaluation(
        experiment_name=EXP_NAME,
        y_true=test_df["label_id"].to_numpy(),
        y_pred=test_pred,
        output_dir=output_dir,
    )
    print(f"[{EXP_NAME}] Done in {train_seconds}s | Metrics: {metrics}")
    return metrics


