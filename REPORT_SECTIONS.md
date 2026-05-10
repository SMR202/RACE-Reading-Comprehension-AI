# Report Sections: Model B and UI

## Section 6: Model B Design, Training, Results

Model B generates three plausible distractors and three graduated hints for a given reading passage, question, and correct answer. The core distractor pipeline extracts candidate phrases from the passage, filters candidates that duplicate or contain the correct answer, scores candidates with a Random Forest ranker, and applies a diversity penalty before returning the top three. A classical TF-IDF retrieval layer, fitted only on the RACE training split's human-written wrong options, is used as an optional candidate-quality booster. This stays within the project constraints because TF-IDF is optional, all candidates come from training data only, and the final selector is still a classical ML ranker with OHE-style handcrafted features.

Distractor features:

| # | Feature | Purpose |
|---|---------|---------|
| 1 | candidate-answer OHE cosine | Controls semantic/lexical closeness to correct answer |
| 2 | candidate-article OHE cosine | Rewards passage-grounded candidates |
| 3 | candidate-question OHE cosine | Rewards question-relevant candidates |
| 4 | character Jaccard with answer | Catches near-duplicates |
| 5 | word Jaccard with answer | Catches answer overlap |
| 6 | normalized article frequency | Rewards salient passage terms |
| 7 | normalized candidate length | Keeps options answer-like |
| 8 | exact answer match | Prevents leakage |
| 9 | substring relation with answer | Prevents partial leakage |
| 10 | question word overlap | Rewards relevance |
| 11 | first article position | Captures passage salience |

Current automated metrics on the saved test evaluation sample:

| Metric | Value |
|--------|-------|
| No correct-answer leakage | 1.000 |
| BLEU | 0.065 |
| ROUGE-L | 0.174 |
| METEOR | 0.186 |
| Pairwise diversity | 0.919 |
| Hint best-of-3 ROUGE-L | 0.356 |

Accuracy/F1-style ranker checks remain in `report/evaluation_metrics.json` as secondary diagnostics, but BLEU/ROUGE/METEOR are now the primary report metrics for generated text.

## Section 7: User Interface

The UI is a Streamlit app with four required screens:

| Screen | File | Function |
|--------|------|----------|
| Article Input | `ui/app.py` | Load/paste passage, run Model A and Model B |
| Quiz View | `ui/components/quiz_view.py` | Answer a generated multiple-choice question |
| Hint Panel | `ui/components/hint_panel.py` | Reveal three graduated hints and the answer |
| Analytics | `ui/components/dashboard.py` | Show attempts, accuracy, latency, export CSV |

Streamlit was selected because it is Python-native, quick to deploy locally, and integrates directly with saved scikit-learn/joblib models without a JavaScript backend.

## Section 8: Evaluation and Discussion

Model A is adapted from `model_a_final.txt` into `src/model_a_train.py`. It trains Logistic Regression, Linear SVM, Complement Naive Bayes, Random Forest, soft voting, stacking, K-Means, GMM, and Label Propagation artifacts.

Current Model A generation metrics on the saved test evaluation sample:

| Metric | BLEU | ROUGE-L | METEOR |
|---|---:|---:|---:|
| Question Top-1 | 0.033 | 0.131 | 0.141 |
| Answer Top-1 | 0.034 | 0.178 | 0.180 |
| Question Best-of-3 | 0.048 | 0.209 | 0.221 |
| Answer Best-of-3 | 0.038 | 0.211 | 0.209 |

The answer verifier is still evaluated as a secondary classifier subtask: exact match = 0.320, binary accuracy = 0.475, macro F1 = 0.451.

Model B inference is fast enough for interactive use on local hardware. Current UI analytics records Model A latency, Model B latency, question-generation latency, user answers, correctness, and hint usage.

## Section 9: Limitations

OHE and TF-IDF lose word order, so generated distractors can be lexically plausible while remaining grammatically awkward. The hint scorer uses weak labels based on answer-token overlap, so passages where the answer is implied rather than directly stated are difficult. BLEU/ROUGE/METEOR can also under-score valid distractors because many plausible wrong answers differ from the original RACE distractors.

## Updated Instructor Metric Note

The instructor clarified that generation tasks should be evaluated primarily with BLEU, ROUGE, and METEOR. The current primary generation metrics are saved in `report/evaluation_metrics.json`:

| Component | BLEU | ROUGE-L | METEOR |
|---|---:|---:|---:|
| Model A Question Top-1 | 0.033 | 0.131 | 0.141 |
| Model A Answer Top-1 | 0.034 | 0.178 | 0.180 |
| Model B Distractors | 0.065 | 0.174 | 0.186 |
| Model B Near-Explicit Hint | 0.144 | 0.234 | 0.302 |

Accuracy/F1 are retained only as secondary diagnostics for answer verification and ranker training.
