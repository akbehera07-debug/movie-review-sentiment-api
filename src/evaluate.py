"""Compare the saved models on the test set and study their mistakes."""
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from app.model import MODELS, Baseline, DistilBert

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
NEGATION = re.compile(r"\b(?:not|no|never|nothing|neither|nor|cannot)\b|n't\b", re.I)


def slices(df):
    words = df["review"].str.split().str.len()
    negations_per_100 = df["review"].str.count(NEGATION) / words * 100
    heavy = negations_per_100 >= negations_per_100.quantile(0.75)
    return {
        "All reviews": words > 0,
        "Short (up to 150 words)": words <= 150,
        "Medium (151 to 400 words)": (words > 150) & (words <= 400),
        "Long (over 400 words)": words > 400,
        "Heavy negation (top quarter)": heavy,
        "Less negation": ~heavy,
    }


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines)


def main():
    test = pd.read_csv(ROOT / "data" / "test.csv")
    probes = pd.read_csv(ROOT / "data" / "probes.csv")
    models = {"TF-IDF + logistic regression": Baseline()}
    if (MODELS / "distilbert").is_dir():
        models["DistilBERT"] = DistilBert()

    metrics, errors = {}, {}
    for name, model in models.items():
        prob = pd.Series(model.predict_proba(test["review"]), index=test.index)
        pred = (prob >= 0.5).astype(int)
        errors[name] = pred != test["label"]
        metrics[name] = {
            "accuracy": accuracy_score(test["label"], pred),
            "f1": f1_score(test["label"], pred),
            "confusion_matrix": confusion_matrix(test["label"], pred).tolist(),
        }

        wrong = test[errors[name]].assign(p_positive=prob[errors[name]].round(4))
        wrong["words"] = wrong["review"].str.split().str.len()
        # Most confident mistakes first.
        order = (wrong["p_positive"] - 0.5).abs().sort_values(ascending=False).index
        slug = "distilbert" if name == "DistilBERT" else "baseline"
        wrong.loc[order].to_csv(REPORTS / f"errors_{slug}.csv", index=False)

        probes[slug] = [int(p >= 0.5) for p in model.predict_proba(probes["review"])]

    names = list(models)
    parts = ["## Test set results", table(
        ["Model", "Accuracy", "F1"],
        [[n, f"{metrics[n]['accuracy']:.4f}", f"{metrics[n]['f1']:.4f}"] for n in names])]

    parts += ["## Error rate by type of review", table(
        ["Group", "Reviews"] + names,
        [[group, int(mask.sum())] + [f"{errors[n][mask].mean():.1%}" for n in names]
         for group, mask in slices(test).items()])]

    slugs = ["distilbert" if n == "DistilBERT" else "baseline" for n in names]
    parts += ["## Hand-written probes (correct / total)", table(
        ["Category"] + names,
        [[cat] + [f"{(g[s] == g['label']).sum()} / {len(g)}" for s in slugs]
         for cat, g in probes.groupby("category", sort=False)])]

    report = "\n\n".join(parts) + "\n"
    (REPORTS / "results.md").write_text(report)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    probes.to_csv(REPORTS / "probe_predictions.csv", index=False)
    print(report)


if __name__ == "__main__":
    main()
