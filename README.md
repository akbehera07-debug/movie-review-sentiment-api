# Review sentiment API

Reading thousands of reviews by hand is slow. This project labels a movie review as positive or negative and returns a confidence score through a FastAPI endpoint.

It has two models: TF-IDF with logistic regression (trained and included, so the API runs straight away) and a training script for `distilbert-base-uncased`.

## Run the API

Needs Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs, expand `POST /predict`, click "Try it out", edit the text and click "Execute".

Or from a terminal:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The acting was superb and I was never bored."}'
```

```json
{"label": "positive", "confidence": 0.7206, "model": "tfidf-logreg"}
```

`confidence` is the model's probability for the label it returned. It has not been calibrated.

## Data

50,000 IMDB reviews with balanced labels (Maas et al., "Learning Word Vectors for Sentiment Analysis", ACL 2011). The CSV is not stored here. Save it as `data/IMDB_Dataset.csv` with the columns `review` and `sentiment`.

Preparation decodes HTML entities, removes tags, then drops duplicates. This leaves 49,578 reviews, split with stratification into 39,662 for training, 4,958 for validation and 4,958 for testing.

## Reproduce

```bash
python -m src.prepare_data
python -m src.train_baseline
python -m src.evaluate
```

For DistilBERT, use a GPU. `notebooks/train_distilbert_colab.ipynb` runs every step on Google Colab. On your own GPU:

```bash
pip install -r requirements-bert.txt
python -m src.train_distilbert
python -m src.evaluate
```

The API uses DistilBERT when `models/distilbert/` exists and the baseline otherwise. Set `MODEL=baseline` or `MODEL=distilbert` to choose. The DistilBERT weights are too large for a normal GitHub repository, so that folder is in `.gitignore`.

## Results

The baseline reaches 0.9155 accuracy and 0.9170 F1 on the test set. [reports/results.md](reports/results.md) has the tables by review type and is rewritten by `src.evaluate`, which adds DistilBERT once it is trained. [reports/error_analysis.md](reports/error_analysis.md) looks at what the baseline gets wrong.

## Design choices

- Stop words are kept, because words such as "not" and "never" change the meaning.
- Duplicates are removed after cleaning, so two copies that differ only in markup cannot land in both training and test data.
- Reviews too long for DistilBERT keep their beginning and end, since the verdict is often in the last lines.

## Layout

```
app/          API and model loading
src/          data preparation, training, evaluation
data/         probes.csv (hand-written test sentences)
models/       baseline.joblib
reports/      results, error analysis, misclassified reviews
tests/        API tests (pytest)
notebooks/    Colab notebook for DistilBERT
```

## Limits

The models were built for English movie reviews and may do poorly on other text. There is no neutral class, so a mixed or factual sentence still gets one of the two labels.
