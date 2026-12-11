# MGIS 355 Project 2

**Description:** A session-entry model that estimates online purchase likelihood and explores a cautious hypothesis for selecting sessions for a randomized discount test.

- **Deployed app:** https://mgis355pedroemma-nvt7xb27fwid3pfta4ntj4.streamlit.app/
- **Repository:** https://github.com/ejp9812/MGIS355_Pedro_Emma.git
- **Video:** https://youtu.be/fEA8llY0yzQ

## Run locally

1. Install the packages in `requirements.txt`.
2. Run all cells in `model.ipynb` from this folder to create `model.joblib`.
3. Run `streamlit run app.py`.

The app loads the saved model; it does not retrain on each interaction. It uses an assumed 0.50 equal-cost threshold as a transparent placeholder. The slider shows how the confusion matrix changes; no threshold is financially optimized because this dataset contains no offer costs, margins, or randomized treatment outcomes.

## Project files

- `model.ipynb`: data checks, fixed train/test split, baseline, model comparison, leakage check, and artifact creation.
- `model_card.md`: decision framing, test results, and limits.
- `data.md`: source, license, checks, and feature-timing decisions.
- `verification.md`: traced metrics and the PageValues diagnostic.
- `disclosure.md`: AI-use disclosure; review and update it before submission.
