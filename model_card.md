# Model Card

This card follows the supplied template and the [Model Cards for Model Reporting paper](https://arxiv.org/abs/1810.03993).

## Model Details

This project uses a scikit-learn random forest with 120 trees, a maximum depth of 16, and at least four samples per leaf. The random seed is 42. The model predicts whether annual income is `<=50K` or `>50K`. The committed artifact contains the forest, the fitted one-hot encoder, and the fitted label binarizer.

## Intended Use

The model is an educational example of training, evaluating, and serving a binary classifier. The API accepts the 14 census fields and returns one income category. This model should not be used to make decisions about employment, credit, insurance, benefits, or individuals' finances.

## Training Data

The starter CSV contains 32,561 records from the 1994 U.S. Census-derived Adult dataset. Leading whitespace was removed from the CSV headers and fields. The original column names and the `?` marker for missing categorical values were retained. The stratified 80/20 split with seed 42 placed 26,048 records in training. The categorical encoder and label binarizer were fitted on these training records. [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult)

## Evaluation Data

The remaining 6,513 records formed the holdout, including 1,568 records labeled `>50K`. The holdout used the preprocessors fitted on the training split. The education breakdown covers all 16 education levels, with total and positive-class counts for each level. [Slice evaluation](slice_output.txt)

## Metrics

The positive class is `>50K`. Precision measures the share of predicted positives that are correct. Recall measures the share of actual positives identified. F1 is the harmonic mean of precision and recall.

| Holdout precision | Holdout recall | Holdout F1 |
| ---: | ---: | ---: |
| 0.7930 | 0.5886 | 0.6757 |

Recall was 0.2389 for `HS-grad` and 0.8627 for `Bachelors`. The slice report records zero when a metric has no defined denominator. Some slices, including `Preschool`, had no positive examples in the holdout.

## Ethical Considerations

The feature set includes race, sex, age, and marital status. Predictions can reflect historical disparities in income and differences in what the census records capture. The education breakdown reports group-level performance for that feature. A separate evaluation would be needed to assess disparities by other characteristics or intersections.

## Caveats and Recommendations

The income threshold and feature distributions reflect historical U.S. data. Performance may differ on current populations or in other regions. Interpret metrics alongside slice support because small groups have more uncertain estimates. The encoder accepts unseen categories by leaving their associated one-hot indicators at zero. Use representative current data and evaluate subgroup performance before considering any new application.
