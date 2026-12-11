# Data note

## Source and use

Sakar and Kastro, [UCI Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSV in this project folder is the supplied local copy. The UCI record describes one year of online shopping sessions; the CSV itself has no exact session dates or session/customer identifiers.

The file contains 12,330 rows, 17 candidate predictors, and the `Revenue` target (18 columns total). It contains no direct names, emails, phone numbers, or street addresses.

## Data checks and decisions

1. **125 exact repeated rows** appear after each row's first occurrence; all duplicated groups have `Revenue=False`. There is no session ID with which to distinguish a copied record from a separate session that happens to have identical observed values, so the rows are retained rather than deduplicated.
2. **Month labels are inconsistent in format:** `June` is spelled out while the other months are abbreviated. The notebook and model normalize `June` to `Jun`.
3. **Device, region, and traffic codes are integer-valued categories**, not quantities where (for example) browser 8 is meaningfully twice browser 4. They are one-hot encoded as categories.
4. **The target is imbalanced:** 1,908 of 12,330 sessions purchased (15.47%). The 84.53% majority-class accuracy baseline is therefore reported beside the model, with average precision and recall to show minority-class performance.
5. **No columns have missing values.** Zero values in the activity and analytics fields are not imputed as missing; those session-level fields are excluded from the entry-time model because they are not yet available when the decision is made.

## Prediction-time features

The initial model uses only `Month`, `Weekend`, `SpecialDay`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, and `VisitorType`. The proposal treats these as known at session entry; before using the app operationally, confirm that the business system actually provides `TrafficType` and `VisitorType` at that moment.

The model excludes `Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `BounceRates`, `ExitRates`, and `PageValues`. The activity and rate fields describe behavior across a session, and `PageValues` is especially suspicious because it is closely related to purchase outcomes. The notebook compares an entry-time logistic model with a diagnostic version that adds `PageValues`; that diagnostic is never saved or deployed.
