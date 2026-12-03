import numpy as np
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder


CAT_FEATURES = (
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
)
FEATURE_COLUMNS = (
    "age", "workclass", "fnlgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
)
LABEL = "salary"


def process_data(
    X, categorical_features=(), label=None, training=True,
    encoder=None, lb=None
):
    """ Process the data used in the machine learning pipeline.

    Uses one hot encoding for categorical features and a label binarizer
    for the labels. This can be used in either training or
    inference/validation.

    Note: depending on the type of model used, you may want to add in
    functionality that scales the continuous data.

    Inputs
    ------
    X : pd.DataFrame
        Dataframe containing the features and label. Columns in
        `categorical_features`
    categorical_features: list[str]
        Names of the categorical features (no categorical features by default).
    label : str
        Name of the label column in `X`. If None, then an empty array will be
        returned for y (default=None)
    training : bool
        Indicator if training mode or inference/validation mode.
    encoder : sklearn.preprocessing._encoders.OneHotEncoder
        Trained sklearn OneHotEncoder, only used if training=False.
    lb : sklearn.preprocessing._label.LabelBinarizer
        Trained sklearn LabelBinarizer, only used if training=False.

    Returns
    -------
    X : np.array
        Processed data.
    y : np.array
        Processed labels if labeled=True, otherwise empty np.array.
    encoder : sklearn.preprocessing._encoders.OneHotEncoder
        Trained OneHotEncoder if training is True, otherwise returns the
        encoder passed in.
    lb : sklearn.preprocessing._label.LabelBinarizer
        Trained LabelBinarizer if training is True, otherwise returns the
        binarizer passed in.
    """

    y = np.array([], dtype=int)
    if label is not None:
        if training:
            lb = LabelBinarizer().fit(X[label])
        y = lb.transform(X[label]).ravel()
        X = X.drop(columns=label)

    categorical_features = list(categorical_features)
    numeric = X.drop(columns=categorical_features).to_numpy()
    if not categorical_features:
        return numeric, y, encoder, lb

    categorical = X[categorical_features]
    if training:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        encoder.fit(categorical)
    features = np.concatenate([numeric, encoder.transform(categorical)], axis=1)
    return features, y, encoder, lb
