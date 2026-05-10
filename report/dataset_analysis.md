# Dataset Analysis Summary

## Split Summary
| split   |   rows |   article_words_mean |   article_words_median |   question_words_mean |   question_words_median |   answer_A |   answer_B |   answer_C |   answer_D |
|:--------|-------:|---------------------:|-----------------------:|----------------------:|------------------------:|-----------:|-----------:|-----------:|-----------:|
| train   |  70289 |               274.88 |                    279 |                 10.01 |                      10 |      15425 |      18155 |      19078 |      17631 |
| val     |   8777 |               274.98 |                    279 |                  9.99 |                      10 |       1850 |       2347 |       2374 |       2206 |
| test    |   8786 |               275.88 |                    280 |                 10.02 |                      10 |       1867 |       2220 |       2435 |       2264 |

## Observations
- The available local RACE split has 70,289 train rows, 8,777 validation rows, and 8,786 test rows.
- Answer labels are mildly imbalanced, with C most frequent and A least frequent in all splits.
- Passage length is long-tailed, so sparse representations and truncation-aware feature engineering are important.
- Most questions are what/which style, while who/where/when/why are less frequent.