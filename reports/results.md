## Test set results

| Model | Accuracy | F1 |
|---|---|---|
| TF-IDF + logistic regression | 0.9155 | 0.9170 |

## Error rate by type of review

| Group | Reviews | TF-IDF + logistic regression |
|---|---|---|
| All reviews | 4958 | 8.5% |
| Short (up to 150 words) | 2038 | 7.9% |
| Medium (151 to 400 words) | 2273 | 9.5% |
| Long (over 400 words) | 647 | 6.8% |
| Heavy negation (top quarter) | 1240 | 7.1% |
| Less negation | 3718 | 8.9% |

## Hand-written probes (correct / total)

| Category | TF-IDF + logistic regression |
|---|---|
| negation | 3 / 6 |
| sarcasm | 4 / 6 |
| mixed | 1 / 4 |
