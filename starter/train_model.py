import pandas as pd
from sklearn.model_selection import train_test_split

from starter.ml.data import CAT_FEATURES, FEATURE_COLUMNS, LABEL, process_data
from starter.ml.model import (
    PROJECT_ROOT,
    ModelArtifacts,
    compute_model_metrics,
    compute_slice_metrics,
    inference,
    save_artifacts,
    train_model,
)


def main() -> None:
    """Train the classifier and report performance on a stratified holdout."""
    data = pd.read_csv(PROJECT_ROOT / "data" / "census.csv")
    data = data.loc[:, [*FEATURE_COLUMNS, LABEL]]
    train, test = train_test_split(
        data, test_size=0.20, random_state=42, stratify=data[LABEL]
    )

    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label=LABEL
    )
    X_test, y_test, _, _ = process_data(
        test, categorical_features=CAT_FEATURES, label=LABEL,
        training=False, encoder=encoder, lb=lb,
    )
    model = train_model(X_train, y_train)
    predictions = inference(model, X_test)
    precision, recall, f1 = compute_model_metrics(y_test, predictions)
    print(f"Training examples: {len(train)}; holdout examples: {len(test)}")
    print(f"Precision: {precision:.4f}; recall: {recall:.4f}; F1: {f1:.4f}")

    slices = compute_slice_metrics(test, "education", y_test, predictions)
    report = (
        "Holdout metrics by education (positive class: >50K)\n"
        + slices.to_string(index=False, float_format=lambda score: f"{score:.4f}")
    )
    print(report)
    (PROJECT_ROOT / "slice_output.txt").write_text(report + "\n", encoding="utf-8")
    save_artifacts(ModelArtifacts(model, encoder, lb))


if __name__ == "__main__":
    main()
