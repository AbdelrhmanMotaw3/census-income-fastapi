import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from starter.ml.data import process_data
from starter.ml.model import (
    ModelArtifacts,
    compute_model_metrics,
    compute_slice_metrics,
    inference,
    load_artifacts,
    save_artifacts,
    train_model,
)


@pytest.fixture
def training_set():
    data = pd.DataFrame({
        "age": [25] * 15 + [55] * 15,
        "education": ["HS-grad"] * 15 + ["Masters"] * 15,
        "salary": ["<=50K"] * 15 + [">50K"] * 15,
    })
    return process_data(data, categorical_features=["education"], label="salary")


def test_train_model(training_set):
    features, labels, _, _ = training_set
    model = train_model(features, labels)
    assert isinstance(model, RandomForestClassifier)
    assert model.n_features_in_ == features.shape[1]
    np.testing.assert_array_equal(model.classes_, [0, 1])


def test_compute_model_metrics():
    labels = np.array([1, 1, 1, 0, 0])
    predictions = np.array([1, 1, 0, 1, 0])
    assert compute_model_metrics(labels, predictions) == pytest.approx((2 / 3,) * 3)
    assert compute_model_metrics(np.zeros(2), np.zeros(2)) == (0.0, 0.0, 0.0)


def test_inference(training_set):
    features, labels, _, _ = training_set
    model = train_model(features, labels)
    predictions = inference(model, features[[0, -1]])
    assert isinstance(predictions, np.ndarray)
    np.testing.assert_array_equal(predictions, [0, 1])


def test_artifacts_round_trip(training_set, tmp_path):
    features, labels, encoder, lb = training_set
    path = tmp_path / "census_model.joblib"
    save_artifacts(ModelArtifacts(train_model(features, labels), encoder, lb), path)
    restored = load_artifacts(path)

    examples = pd.DataFrame({"age": [25, 55], "education": ["HS-grad", "unknown"]})
    transformed, y, _, _ = process_data(
        examples, categorical_features=["education"], training=False,
        encoder=restored.encoder, lb=restored.label_binarizer,
    )
    assert y.size == 0
    assert transformed.shape == (2, features.shape[1])
    np.testing.assert_array_equal(transformed[1, 1:], [0, 0])
    predictions = inference(restored.model, transformed)
    np.testing.assert_array_equal(
        restored.label_binarizer.inverse_transform(predictions),
        ["<=50K", ">50K"],
    )


def test_compute_slice_metrics():
    data = pd.DataFrame(
        {"education": ["Masters", "HS-grad", "Masters"]}, index=[9, 4, 2]
    )
    slices = compute_slice_metrics(
        data, "education", np.array([1, 0, 1]), np.array([1, 0, 0])
    ).set_index("education")
    assert slices.index.tolist() == ["HS-grad", "Masters"]
    assert slices.loc["HS-grad", "positive_support"] == 0
    assert slices.loc["Masters", "support"] == 2
    metrics = slices.loc["Masters", ["precision", "recall", "f1"]].tolist()
    assert metrics == pytest.approx([1.0, 0.5, 2 / 3])
