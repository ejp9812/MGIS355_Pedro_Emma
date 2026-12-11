# Verification log

## Two traced app numbers

1. **Test purchase rate: 15.49%.** Independently recomputed as `382 / 2,466 = 0.1549067` from the fixed holdout labels. The app displays this rate; the notebook prints the held-out target rate directly.
2. **Majority-baseline test accuracy: 84.51%.** Predicting `False` for each of the 2,466 test cases gets 2,084 correct: `2,084 / 2,466 = 0.8450933`. The notebook fits `DummyClassifier(strategy="most_frequent")` using training data only and reports this test result.

The app also displays the model and baseline average precision. The notebook reports test average precision **0.2806** for the random forest and **0.1549** for the majority baseline.

The app's model comparison is independently reproduced in the notebook from `X_test`, `y_test`, and the saved entry-time pipeline; the app does not import notebook code.

## Leakage check

The entry-time logistic model has test average precision **0.2690** and ROC-AUC **0.6995**. Refitting that same model on the same split with `PageValues` added raises average precision to **0.6304** and ROC-AUC to **0.8842**. This large gain is a warning, not proof by itself: `PageValues` is unavailable at session entry and plausibly reflects information close to the purchase outcome, so it remains excluded from the deployable feature set.

## Assumed equal-cost threshold

At the assumed 0.50 threshold, the test confusion matrix is `[[1354, 730], [137, 245]]` in `[TN, FP; FN, TP]` order. There are **730 false positives** and **137 false negatives**. The 1:1 cost assumption makes them equally weighted, so this threshold is a transparent placeholder rather than an economically optimized recommendation.

## Reproducibility

`model.ipynb` uses `random_state=355`, stratification, and one random-forest worker. Run it from the project folder after installing `requirements.txt`; it writes `model.joblib`. The notebook was executed top-to-bottom in the workspace virtual environment. The selected model beats the majority baseline on average precision (0.2806 vs. 0.1549), but performance is not evidence of discount lift.
