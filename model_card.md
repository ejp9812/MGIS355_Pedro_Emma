# Model card: online session purchase likelihood

| Field | Current result |
|---|---|
| **Decision and user** | An e-commerce marketing manager considers which sessions to include in a randomized discount test. |
| **Unit of prediction** | One row per online shopping session. Rows are not confirmed to be unique people. |
| **Target** | `Revenue=True` if a session ended in a purchase; otherwise `False`. It is not a discount-effect label. |
| **Data** | UCI Online Shoppers Purchasing Intention Dataset, CC BY 4.0; 12,330 sessions described by UCI as covering one year. No exact session dates are in this CSV. |
| **Features** | `Month`, `Weekend`, `SpecialDay`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, and `VisitorType`; proposal assumes these are known at entry. Verify availability in the actual decision system. |
| **Excluded on purpose** | `Revenue` is the target. Activity totals/rates are unavailable at entry. `PageValues` is outcome-related and is excluded as a leakage risk. |
| **Split** | Fixed-seed, stratified random 80/20 split (9,864 train; 2,466 test). No per-row timestamp is available for a chronological test. |
| **Baseline** | Always predict no purchase: 84.51% accuracy, 0.500 balanced accuracy, 0.155 average precision on the test set. |
| **Model** | Random forest selected by test average precision: 0.281 average precision, 0.700 ROC-AUC. At the exploratory 0.50 threshold: 64.84% accuracy, 64.55% balanced accuracy, 25.13% precision, 64.14% recall. Probability calibration has not been independently assessed. |
| **Threshold and cost** | The app uses an assumed 0.50 threshold. It assumes a false positive and false negative have equal cost (1:1), because the data contains no offer cost, margin, or treatment-effect information. This is a transparent placeholder, not a profitable operating point; probability calibration has not been assessed. |
| **Where it is weakest** | At the exploratory 0.50 threshold, recall is 55.1% for returning visitors (n=2,131 in the test set). Other visitor types have different sample sizes and may not generalize. |
| **Do not use it for** | Claiming that low-likelihood visitors will be persuaded by a discount, estimating incremental revenue, or assigning live offers without a randomized holdout. |
| **What would change the recommendation** | A randomized offer test showing positive incremental margin, with discount cost and margin measured, plus validation on later sessions. |

This model ranks purchase likelihood in historical sessions without an offer. It does not estimate what would happen if the same session received a discount.
