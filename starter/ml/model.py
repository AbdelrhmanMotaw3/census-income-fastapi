from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "model" / "census_model.joblib"


@dataclass(frozen=True)
class ModelArtifacts:
    model: RandomForestClassifier
    encoder: OneHotEncoder
    label_binarizer: LabelBinarizer


def train_model(
    X_train: np.ndarray, y_train: np.ndarray
) -> RandomForestClassifier:
    """Fit a reproducible random forest on the processed training examples."""
    model = RandomForestClassifier(
        n_estimators=120, max_depth=16, min_samples_leaf=4, random_state=42
    )
    return model.fit(X_train, y_train)


def compute_model_metrics(
    y: np.ndarray, preds: np.ndarray
) -> tuple[float, float, float]:
    """Return precision, recall, and F1 for the positive income class."""
    precision = precision_score(y, preds, zero_division=0)
    recall = recall_score(y, preds, zero_division=0)
    f1 = f1_score(y, preds, zero_division=0)
    return float(precision), float(recall), float(f1)


def inference(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """Predict binarized income labels from processed features."""
    return model.predict(X)


def save_artifacts(artifacts: ModelArtifacts, path: Path = MODEL_PATH) -> None:
    """Save the model and its fitted preprocessors together."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, path, compress=3)


def load_artifacts(path: Path = MODEL_PATH) -> ModelArtifacts:
    """Load the trusted model and fitted preprocessors shipped with the app."""
    return joblib.load(path)


def compute_slice_metrics(
    data: pd.DataFrame, feature: str, y: np.ndarray, preds: np.ndarray
) -> pd.DataFrame:
    """Score each observed value of a feature against aligned holdout labels."""
    if len(data) != len(y) or len(data) != len(preds):
        raise ValueError("Data, labels, and predictions must have equal lengths.")

    results = []
    for value, positions in data.groupby(
        feature, sort=True, dropna=False
    ).indices.items():
        slice_labels = y[positions]
        precision, recall, f1 = compute_model_metrics(slice_labels, preds[positions])
        results.append((
            value, len(positions), int(slice_labels.sum()), precision, recall, f1
        ))
    return pd.DataFrame(
        results,
        columns=[feature, "support", "positive_support", "precision", "recall", "f1"],
    )
