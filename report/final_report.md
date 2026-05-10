# Intelligent Reading Comprehension and Quiz Generation System

**Course:** Artificial Intelligence, BS(CS) Spring 2026  
**Institution:** FAST-NUCES Islamabad  
**Dataset:** RACE Reading Comprehension  
**System:** Model A Question/Answer Generator and Verifier + Model B Distractor and Hint Generator + Streamlit UI

## 1. Abstract

This project implements a classical machine-learning reading-comprehension system on the RACE dataset. Model A verifies answer options and generates template-based questions and answers from passages. Model B generates distractors and graduated hints using One-Hot/TF-IDF features, handcrafted similarity scores, Random Forest ranking, and extractive sentence scoring. A Streamlit interface integrates article input, quiz answering, hints, and analytics. Evaluation follows the updated instructor guidance by reporting BLEU, ROUGE-L, and METEOR for generated questions, answers, distractors, and hints, while classification metrics are retained as secondary evidence for the answer-verification subtask. The system is fully runnable locally with persisted joblib checkpoints, automated tests, browser-based end-to-end validation, report figures, and UI screenshots.

## 2. Introduction and Motivation

Reading comprehension systems are useful for educational practice, automated quiz generation, and interactive learning support. The RACE dataset is challenging because many questions require reasoning over long passages rather than simple keyword matching. This project focuses on a traditional ML solution rather than neural fine-tuning so the pipeline remains explainable, fast, and feasible on university hardware.

The system has three major goals:

- Generate or verify questions and answers from a passage.
- Produce plausible but incorrect distractors for multiple-choice quizzes.
- Provide graduated hints that guide users without immediately revealing the answer.

## 3. Related Work

RACE was introduced by Lai et al. (2017) as a large-scale reading-comprehension dataset from real examinations. Question generation has been studied using neural sequence models by Du et al. (2017), while distractor generation for reading-comprehension questions was examined by Guo et al. (2016). BLEU (Papineni et al., 2002), ROUGE (Lin, 2004), and METEOR (Banerjee and Lavie, 2005) are common text-generation evaluation metrics. BERT (Devlin et al., 2019) is a strong modern baseline for language understanding, but transformer fine-tuning is outside this project's traditional-ML implementation constraint.

## 4. Dataset Analysis

The project uses the local RACE CSV split with columns `id`, `article`, `question`, `A`, `B`, `C`, `D`, and `answer`.

```text
split,rows,article_words_mean,article_words_median,question_words_mean,question_words_median,answer_A,answer_B,answer_C,answer_D
train,70289,274.88,279.0,10.01,10.0,15425,18155,19078,17631
val,8777,274.98,279.0,9.99,10.0,1850,2347,2374,2206
test,8786,275.88,280.0,10.02,10.0,1867,2220,2435,2264
```

Key observations:

- The local training split contains 70,289 rows, validation has 8,777 rows, and test has 8,786 rows.
- Answer labels are mildly imbalanced, with option C most frequent and option A least frequent.
- Passage lengths are long-tailed, so sparse vectorization and feature selection are important.
- Most questions are `what`, `which`, or other generic question forms.
- Correlation analysis shows that option lengths are related to each other and to the correct-option length, but answer label itself has weak correlation with simple length features. This supports using lexical similarity and ranker features rather than naive answer-position rules.
- Preprocessing includes missing-value removal, lowercasing, punctuation removal, train/validation/test split preservation, One-Hot vocabulary construction, TF-IDF feature selection, sparse binary encoding, SVD transformation for Random Forest, and handcrafted similarity features. Feature scaling is not separately applied to sparse binary/TF-IDF vectors because cosine-normalized sparse representations already control magnitude; dense SVD features are bounded through the decomposition.

![Answer distribution](figures/answer_distribution.png)

![Passage length distribution](figures/passage_length_distribution.png)

![Question type distribution](figures/question_type_distribution.png)

![Feature correlation heatmap](figures/feature_correlation_heatmap.png)

![Option length relationship](figures/option_length_relationship.png)

## 5. Model A: Design, Training, Results

Model A performs two tasks: answer verification and question/answer generation. For answer verification, each row is expanded into four binary training examples, one per option. The feature text is `(article + article + question + option)`. The repeated article gives passage context more weight.

Implemented traditional models:

- Logistic Regression
- Linear SVM
- Complement Naive Bayes
- Random Forest with TruncatedSVD dense features
- Soft Voting Ensemble
- Stacking Ensemble

Feature engineering includes text cleaning, TF-IDF vectorization, One-Hot vocabulary persistence, sparse feature matrices, and SVD-reduced dense features for Random Forest.

Model A generation uses sentence selection plus Wh-word templates. Candidate sentences are scored with answer overlap and TF-IDF similarity, then converted into question/answer pairs.

### Model A Verifier Comparison

The verifier is a classification subtask inside Model A, so these metrics are reported as secondary diagnostics alongside the primary generation scores.

| Model | Accuracy | Macro F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.507 | 0.472 | 0.503 | 0.504 |
| Linear SVM | 0.508 | 0.473 | 0.504 | 0.505 |
| Complement Naive Bayes | 0.510 | 0.473 | 0.502 | 0.503 |
| Random Forest | 0.750 | 0.438 | 0.650 | 0.504 |
| Soft Voting Ensemble | 0.508 | 0.472 | 0.503 | 0.504 |

The soft-voting ensemble matches the best linear baselines on macro behavior while preserving calibrated probability-style outputs for option ranking. Random Forest achieves higher binary accuracy mainly by predicting the majority class, so macro F1 and exact-match behavior are more informative for the quiz task.

### Model A Generation Metrics

| Metric | BLEU | ROUGE-L | METEOR |
|---|---:|---:|---:|
| Question Top-1 | 0.033 | 0.131 | 0.141 |
| Answer Top-1 | 0.034 | 0.178 | 0.180 |
| Question Best-of-3 | 0.048 | 0.209 | 0.221 |
| Answer Best-of-3 | 0.038 | 0.211 | 0.209 |

Secondary answer-verification metrics are retained because the verifier is a classification subtask: exact match = 0.320, binary accuracy = 0.475, macro F1 = 0.451.

### Unsupervised and Semi-Supervised Model A

| Approach | Metric | Value |
|---|---|---:|
| K-Means | Silhouette | 0.005 |
| GMM | Silhouette | 0.035 |
| Label Propagation | Accuracy | 0.683 |
| Label Propagation | Macro F1 | 0.478 |

These baselines show that sparse lexical clusters are weak on their own, while semi-supervised propagation can recover some signal from nearby examples.

## 6. Model B: Design, Training, Results

Model B generates distractors and hints. The core distractor pipeline extracts phrase candidates, computes One-Hot cosine similarities, character/word overlap, candidate length, passage frequency, question overlap, and position features. A Random Forest ranker scores candidates, and diversity filtering prevents near-duplicates.

To improve plausibility, a classical TF-IDF retrieval layer is built only from train-split human-written wrong options. This is allowed by the project because TF-IDF is optional, all data comes from the training split, and the final scoring remains a traditional ML ranking pipeline. The retriever proposes answer-like candidates before the RF ranker and diversity penalty select the final three.

### Distractor Generation Metrics

| Metric | Value |
|---|---:|
| BLEU | 0.065 |
| ROUGE-L | 0.174 |
| METEOR | 0.186 |
| No-answer-leak check | 1.000 |
| Pairwise diversity | 0.919 |

### Hint Generation Metrics

Hints are generated by scoring article sentences using keyword overlap, OHE cosine similarity, sentence position, length, question coverage, and term-frequency features. Three hints are returned from general to near-explicit.

| Hint Metric | BLEU | ROUGE-L | METEOR |
|---|---:|---:|---:|
| Near-explicit hint | 0.144 | 0.234 | 0.302 |
| Best-of-3 hint | 0.247 | 0.356 | 0.420 |

## 7. User Interface Description

The UI is implemented in Streamlit with four required screens. It supports pasted passages, uploaded `.txt`/`.md` files, random RACE samples, model inference, quiz answering, progressive hints, and analytics.

The submit action runs the integrated inference pipeline for Model A and Model B, shows a loading indicator, displays generated question candidates, verifies answer options when original choices exist, and stores latency values for the analytics dashboard.

![Article input](screenshots/01_article_input_loaded.png)

![Model outputs](screenshots/02_article_input_outputs.png)

![Quiz with original choices](screenshots/03_quiz_original_choices.png)

![Quiz with AI distractors](screenshots/04_quiz_ai_distractors.png)

![Hint panel](screenshots/05_hint_panel_revealed.png)

![Analytics dashboard](screenshots/06_analytics_dashboard.png)

## 8. Evaluation and Discussion

The updated instructor guidance says generation tasks should be evaluated with BLEU, ROUGE, and METEOR. Therefore, these metrics are primary for question generation, answer generation, distractor generation, and hint generation. Accuracy/F1 are kept only as secondary evidence for answer verification and ranker training diagnostics.

The results show that extractive hints achieve stronger ROUGE/METEOR than generated questions because hints are selected from passage sentences and often overlap the gold answer sentence. Distractor generation benefits from the train-only TF-IDF retrieval layer: generated options are more grammatical and answer-like than raw passage n-grams, although BLEU/ROUGE remain limited because many valid distractors can differ from the original RACE distractors.

Model A verification remains challenging: exact match is modest, reflecting the difficulty of RACE and the limitation of sparse lexical features. The project prioritizes interpretability and classical ML compliance over transformer-level accuracy.

## 9. Limitations and Future Work

- Sparse OHE/TF-IDF features do not capture deep semantics or word order.
- Template-generated questions can sound awkward.
- BLEU/ROUGE may under-score valid distractors that are plausible but worded differently from reference options.
- Hint quality depends on whether the passage explicitly states the answer.
- Future work could add better syntactic filtering, Word2Vec nearest-neighbor distractors, calibrated probabilities, and larger hyperparameter sweeps.

## 10. Conclusion

The project implements a complete traditional-ML reading-comprehension quiz system with persisted models, generation metrics, a Streamlit UI, automated tests, EDA artifacts, and report-ready outputs. The system satisfies the core requirements for Model A, Model B, UI integration, and updated generation evaluation using BLEU, ROUGE, and METEOR.

## 11. References

1. Lai, G., Xie, Q., Liu, H., Yang, Y., and Hovy, E. (2017). RACE: Large-scale ReAding Comprehension Dataset From Examinations. EMNLP 2017.
2. Du, X., Shao, J., and Cardie, C. (2017). Learning to Ask: Neural Question Generation for Reading Comprehension. ACL 2017.
3. Guo, Q., Zhu, X., Chao, W., and Ye, Z. (2016). Generating Distractors for Reading Comprehension Questions from Real Examinations. AAAI 2016.
4. Papineni, K., Roukos, S., Ward, T., and Zhu, W. J. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. ACL 2002.
5. Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. ACL Workshop 2004.
6. Banerjee, S., and Lavie, A. (2005). METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments. ACL Workshop 2005.
7. Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019.
