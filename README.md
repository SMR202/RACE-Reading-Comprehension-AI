# RACE Reading Comprehension AI

Classical machine-learning project for RACE reading comprehension:

- Model A: partner-owned answer verification/question generation artifacts.
- Model B: distractor generation and hint generation.
- UI: Streamlit app with article input, quiz, hints, and analytics tabs.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The repo expects the RACE CSV files at `data/raw/train.csv`, `data/raw/val.csv`, and `data/raw/test.csv`. In this workspace those paths are symlinks to the existing root-level CSVs.

## Train Model A

`model_a_final.txt` is the partner's Colab-style source. The local project version is implemented in `src/model_a_train.py` and saves artifacts using the same names expected by the app.

Fast local smoke training:

```bash
python3 -m src.model_a_train --rows 1500 --val-rows 500 --max-features 5000 --ohe-vocab-size 2500 --skip-unsupervised
```

Fuller run for report numbers:

```bash
python3 -m src.model_a_train --rows 10000 --val-rows 2000 --max-features 10000 --ohe-vocab-size 5000
```

Saved files include:

- `models/model_a/traditional/tfidf_vectorizer.pkl`
- `models/model_a/traditional/ohe_vocab.pkl`
- `models/model_a/traditional/logistic_regression.pkl`
- `models/model_a/traditional/lr_classifier.pkl`
- `models/model_a/traditional/svm.pkl`
- `models/model_a/traditional/svm_classifier.pkl`
- `models/model_a/traditional/naive_bayes.pkl`
- `models/model_a/traditional/random_forest.pkl`
- `models/model_a/traditional/soft_voting_ensemble.pkl`
- `models/model_a/traditional/model_a_metrics.json`

## Train Model B

Fast local smoke training:

```bash
python3 -m src.model_b_train --distractor-rows 1000 --hint-rows 600 --max-vocab 2500
```

Fuller run for report numbers:

```bash
python3 -m src.model_b_train --distractor-rows 8000 --hint-rows 4000 --max-vocab 5000
```

Saved files:

- `models/model_b/traditional/distractor_ranker.pkl`
- `models/model_b/traditional/hint_scorer.pkl`
- `models/model_b/traditional/vocab_b.pkl`
- `models/model_b/traditional/distractor_bank.pkl`
- `models/model_b/traditional/distractor_retriever.pkl`

The distractor bank/retriever is a classical TF-IDF retrieval layer built only from the RACE train split's human-written wrong options. It is used to improve candidate quality before the Random Forest ranker selects final distractors.

Rebuild only the bank/retriever without retraining the ranker:

```bash
python3 -m src.model_b_train --build-bank-only
```

## Evaluate

The instructor update says generation tasks should be evaluated with BLEU,
ROUGE, and METEOR. This command writes those primary generation metrics for
Model A questions/answers, Model B distractors, and Model B hints to
`report/evaluation_metrics.json`. Model A verifier accuracy/F1 and Model B
ranker checks are kept as secondary diagnostics because those are classifier
subtasks inside the pipeline.

```bash
python3 -m src.evaluate --samples 200 --split test --model all
```

## Run UI

```bash
streamlit run ui/app.py
```

If Model B artifacts are missing, the UI uses a heuristic fallback so the workflow still runs. If Model A artifacts are missing, answer verification is skipped and question generation falls back to the template generator.

## Submission Artifacts

- `report/final_report.md` and `report/final_report.pdf` contain the paper-style final report.
- `report/rubric_self_evaluation.md` maps the project to the grading rubric.
- `report/evaluation_metrics.json` stores BLEU/ROUGE/METEOR and secondary diagnostics.
- `report/figures/` contains EDA visualizations.
- `report/screenshots/` contains the validated Streamlit UI screens.
- `tests/test_inference.py` and `tests/e2e_app.spec.js` cover backend and browser-level app checks.
