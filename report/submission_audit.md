# Submission Audit Checklist

This file maps the rubric to concrete project evidence.

| Rubric Area | Status | Evidence |
|---|---|---|
| Data overview, missing values, statistics | Complete | `report/dataset_summary.csv`, `report/dataset_analysis.md`, `notebooks/EDA.ipynb`, `report/final_report.md` |
| Visualizations: distributions, correlation, feature relationships | Complete | `report/figures/answer_distribution.png`, `passage_length_distribution.png`, `question_type_distribution.png`, `feature_correlation_heatmap.png`, `option_length_relationship.png` |
| Preprocessing pipeline | Complete | `src/preprocessing.py`, `src/model_a_train.py`, `src/model_b_train.py`, saved OHE/TF-IDF artifacts |
| Model A: at least two traditional classifiers | Complete | LR, SVM, NB, RF, soft voting, stacking in `src/model_a_train.py`; artifacts in `models/model_a/traditional/` |
| Model A: feature engineering | Complete | TF-IDF, OHE vocab, sparse vectors, SVD dense features, option expansion |
| Model A: question generation and answer verification | Complete | `ModelAInference`, `generate_questions_from_article`, UI model outputs |
| Model A: comparison metrics | Complete | `models/model_a/traditional/model_a_metrics.json`, report comparison table |
| Model A: unsupervised/semi-supervised | Complete | K-Means, GMM, Label Propagation artifacts in `models/model_a/unsupervised/` |
| Model A: ensemble | Complete | `soft_voting_ensemble.pkl`, `stacking_ensemble.pkl`, comparison in report |
| Model B: candidate extraction | Complete | `extract_candidate_phrases`, train-only distractor bank/retriever |
| Model B: distractor features | Complete | OHE cosine, character match, word overlap, frequency, position, length features in `src/preprocessing.py` |
| Model B: ML ranker and diversity | Complete | RF and LR rankers in `src/model_b_train.py`, diversity filter in `src/model_b_inference.py` |
| Model B: BLEU/ROUGE/METEOR | Complete | `report/evaluation_metrics.json`, `src/evaluate.py`, report metrics tables |
| Model B: hint scorer and graduated hints | Complete | LR hint scorer, 3 ordered hints, no-skip UI gating |
| UI Screen 1: article input | Complete | Paste/upload/random sample, submit, loading indicator in `ui/app.py` |
| UI Screen 2: quiz view | Complete | Original RACE choices plus AI distractor mode, check answer, color-coded feedback |
| UI Screen 3: hints | Complete | Three progressive hints, reveal answer only after all hints |
| UI Screen 4: analytics | Complete | Metrics, latency, session log, CSV export |
| UX and error handling | Complete | Empty-input errors, model fallback handling, loading spinner, tested browser flow |
| Final report | Complete | `report/final_report.md`, `report/final_report.pdf` |
| Code quality and reproducibility | Complete | Modular `src/` and `ui/`, checkpoints/joblib artifacts, README, pytest, Playwright |

Latest verification:

```text
python3 -m compileall src ui tests && python3 -m pytest -q
2 passed

npx playwright test tests/e2e_app.spec.js --browser=chromium --reporter=line
1 passed
```
