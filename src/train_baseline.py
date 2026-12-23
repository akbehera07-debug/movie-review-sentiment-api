"""TF-IDF + logistic regression. C is chosen on the validation set."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    val = pd.read_csv(ROOT / "data" / "val.csv")

    best_score, best_model = 0.0, None
    for c in (0.5, 1, 2, 4, 8):
        model = Pipeline([
            # Stop words stay in: removing "not" and "never" would lose negation.
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                      max_features=100_000, sublinear_tf=True)),
            ("clf", LogisticRegression(C=c, max_iter=1000)),
        ])
        model.fit(train["review"], train["label"])
        score = model.score(val["review"], val["label"])
        print(f"C={c}: validation accuracy {score:.4f}")
        if score > best_score:
            best_score, best_model = score, model

    path = ROOT / "models" / "baseline.joblib"
    joblib.dump(best_model, path, compress=3)
    print(f"Saved {path.name} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
