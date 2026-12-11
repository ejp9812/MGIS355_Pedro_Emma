from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.joblib"

st.set_page_config(page_title="Online Shopping Purchase Likelihood", layout="wide")


@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "model.joblib is missing. Run model.ipynb from the project folder first."
        )
    return joblib.load(MODEL_PATH)


artifact = load_artifact()
model = artifact["model"]
features = artifact["features"]
domains = artifact["input_domains"]
X_test = artifact["X_test"]
y_test = artifact["y_test"]
test_probabilities = model.predict_proba(X_test)[:, 1]
operating_threshold = float(
    artifact.get("operating_threshold", artifact.get("exploratory_threshold", 0.50))
)
cost_assumption = artifact.get("cost_assumption", "equal")

st.title("Session purchase likelihood")
st.write(
    "For an e-commerce marketing manager deciding which sessions to include in a "
    "randomized discount test."
)
st.warning(
    "This predicts purchase likelihood without an offer. It does not estimate who "
    "will be persuaded by a discount. Do not use it as a live discount policy."
)

threshold = st.sidebar.slider(
    "Assumed equal-cost threshold",
    min_value=0.05,
    max_value=0.95,
    value=operating_threshold,
    step=0.01,
    help=(
        "A session below this probability is marked as a candidate for a randomized "
        "offer test. The default assumes equal false-positive and false-negative costs "
        "and is not financially optimized."
    ),
)

prediction_tab, evaluation_tab, limits_tab = st.tabs(
    ["Try a session", "How good is this?", "Limits"]
)

with prediction_tab:
    st.subheader("Enter information available at session entry")
    st.caption(
        "Choose only values observed in the training data. No in-session behavior "
        "or outcome fields are used."
    )
    with st.form("session_inputs"):
        columns = st.columns(2)
        input_values = {}
        for index, feature in enumerate(features):
            options = domains[feature]
            with columns[index % 2]:
                if feature == "SpecialDay":
                    selected = st.selectbox(
                        "SpecialDay",
                        options=options,
                        format_func=lambda value: f"{value:g}",
                    )
                else:
                    selected = st.selectbox(feature, options=options)
                input_values[feature] = selected
        submitted = st.form_submit_button("Estimate purchase likelihood")

    if submitted:
        case = pd.DataFrame([input_values], columns=features)
        probability = float(model.predict_proba(case)[0, 1])
        if not np.isfinite(probability):
            st.error("The model returned an invalid probability; no action is suggested.")
        else:
            st.metric("Estimated purchase likelihood without an offer", f"{probability:.1%}")
            if probability < threshold:
                st.info(
                    "Under this exploratory cutoff, this session is a candidate for "
                    "a randomized offer test—not a proven discount target."
                )
            else:
                st.info(
                    "Under this exploratory cutoff, do not prioritize this session "
                    "for the offer test."
                )

with evaluation_tab:
    st.subheader("Held-out test set")
    test_predictions = (test_probabilities >= threshold).astype(int)
    test_metrics = {
        "accuracy": accuracy_score(y_test, test_predictions),
        "balanced accuracy": balanced_accuracy_score(y_test, test_predictions),
        "precision": precision_score(y_test, test_predictions, zero_division=0),
        "recall": recall_score(y_test, test_predictions, zero_division=0),
        "F1": f1_score(y_test, test_predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, test_probabilities),
        "average precision": average_precision_score(y_test, test_probabilities),
    }
    majority_prediction = np.zeros(len(y_test), dtype=int)
    baseline_accuracy = accuracy_score(y_test, majority_prediction)
    metric_columns = st.columns(6)
    metric_columns[0].metric("Model accuracy", f"{test_metrics['accuracy']:.1%}")
    metric_columns[1].metric("Majority baseline accuracy", f"{baseline_accuracy:.1%}")
    metric_columns[2].metric("Test purchase rate", f"{float(np.mean(y_test)):.1%}")
    metric_columns[3].metric("Model average precision", f"{test_metrics['average precision']:.3f}")
    metric_columns[4].metric("Baseline average precision", f"{average_precision_score(y_test, np.zeros(len(y_test))):.3f}")
    metric_columns[5].metric("ROC-AUC", f"{test_metrics['ROC-AUC']:.3f}")

    st.write(f"Current exploratory threshold: **{threshold:.2f}**")
    st.write(
        "Confusion matrix at this threshold (rows = actual no-purchase/purchase; "
        "columns = predicted no-purchase/purchase):"
    )
    tn, fp, fn, tp = confusion_matrix(
        y_test, test_predictions, labels=[0, 1]
    ).ravel()
    st.dataframe(
        pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["Actual no purchase", "Actual purchase"],
            columns=["Predicted no purchase", "Predicted purchase"],
        ),
        width="stretch",
    )
    st.write(
        f"At this cutoff, **{fn:,} false negatives** would direct offers toward "
        "sessions that actually purchased, while **{fp:,} false positives** would "
        "withhold priority from sessions that did not purchase."
    )
    st.caption(
        "Cost assumption: false positives and false negatives are weighted equally "
        "(1.0 to 1.0). Dollar costs are not calculated because the dataset has no "
        "discount, margin, or randomized offer outcomes. Move the threshold to inspect "
        "the count trade-off; do not interpret it as a profitable operating point. "
        "Model probabilities have not been independently calibrated."
    )

    below_cutoff = test_probabilities < threshold
    flagged_count = int(below_cutoff.sum())
    flagged_purchases = int(np.asarray(y_test)[below_cutoff].sum())
    st.info(
        f"At this cutoff, {flagged_count:,} of {len(y_test):,} held-out sessions "
        f"({flagged_count / len(y_test):.1%}) fall below the purchase-probability "
        f"threshold; {flagged_purchases:,} of those sessions actually purchased. "
        "That describes historical targeting, not the causal effect of an offer."
    )

with limits_tab:
    st.subheader("When not to trust this estimate")
    st.write(
        "- Do not treat purchase likelihood as discount responsiveness or incremental lift.\n"
        "- Do not use it to set a real discount policy before a randomized offer test.\n"
        "- The split is a random holdout, not a future-time validation; performance may change over time.\n"
        "- The data contains no person or session identifiers, so repeated customers cannot be separated."
    )

    segment_rows = []
    test_frame = X_test.copy()
    test_frame["_actual"] = np.asarray(y_test)
    test_frame["_predicted"] = test_predictions
    for visitor_type, group in test_frame.groupby("VisitorType", observed=True):
        if len(group) < 100:
            continue
        segment_rows.append(
            {
                "VisitorType": visitor_type,
                "sessions": len(group),
                "purchase_rate": group["_actual"].mean(),
                "recall_at_threshold": recall_score(
                    group["_actual"], group["_predicted"], zero_division=0
                ),
            }
        )
    if segment_rows:
        weakest = min(segment_rows, key=lambda row: row["recall_at_threshold"])
        st.write(
            f"Among VisitorType groups with at least 100 test sessions, the lowest "
            f"recall at the current threshold is **{weakest['recall_at_threshold']:.1%}** "
            f"for **{weakest['VisitorType']}** (n={weakest['sessions']:,})."
        )
        st.dataframe(pd.DataFrame(segment_rows), hide_index=True, width="stretch")

    st.write(
        f"The current threshold assumes **{cost_assumption}** relative mistake costs "
        "(false positive : false negative = 1 : 1)."
    )
    st.write("Training-observed input values:")
    for feature in features:
        st.write(f"- **{feature}:** {', '.join(map(str, domains[feature]))}")
    st.caption(
        "Real UCI data. The source CSV spans one year but contains no exact session "
        "dates in this local file."
    )
