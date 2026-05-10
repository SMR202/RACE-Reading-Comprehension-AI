# Rubric Self-Evaluation Sheet

| Component | Marks | Self-Evaluation Evidence | Self Marks |
|---|---:|---|---:|
| Data Analysis and Preprocessing | 10 | EDA notebook, dataset summary CSV, missing-value handling, statistical analysis, answer distribution, passage length, question type, correlation heatmap, feature-relationship plot, cleaning/OHE/TF-IDF pipeline | 10 |
| Model A Traditional ML | 20 | LR, SVM, NB, RF, soft voting, stacking; answer verification; template question generation; model comparison table; BLEU/ROUGE/METEOR generation metrics; secondary classification metrics | 20 |
| Model A Unsupervised / Semi-Supervised | 10 | KMeans, GMM, Label Propagation artifacts and metrics saved in model_a_metrics.json | 10 |
| Model A Ensemble | 5 | Soft voting and stacking implemented and persisted; comparison available in logs/model_a output | 5 |
| Model B Distractor Generation | 20 | Candidate extraction, OHE feature ranker, RF ranker, diversity penalty, train-only TF-IDF distractor retriever, BLEU/ROUGE/METEOR metrics, no-answer-leak check | 20 |
| Model B Hint Generation | 10 | LR hint scorer with keyword/position/length features; 3 graduated hints in UI; hint generation BLEU/ROUGE/METEOR metrics | 10 |
| User Interface | 15 | Four Streamlit screens, upload/paste/random sample, quiz, hints, analytics, latency, CSV export, screenshots, E2E test | 15 |
| Final Report | 5 | final_report.md and final_report.pdf with all 11 sections and references | 5 |
| Code Quality | 5 | Modular src/ui/tests structure, requirements, persisted checkpoints, README, automated unit and E2E tests | 5 |
| Total | 100 |  | 100 |

Note: These are claimed self-evaluation marks based on rubric coverage. Final marks still depend on instructor judgment and live demo performance.
