"""Fine-tune distilbert-base-uncased. Keeps the epoch with the best validation F1."""
import argparse
import json
import random
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from src.bert import encode, pad, predict_proba

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--limit", type=int, help="use only N rows per split (quick check)")
    parser.add_argument("--output", default=ROOT / "models" / "distilbert")
    args = parser.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}")

    train = pd.read_csv(ROOT / "data" / "train.csv")
    val = pd.read_csv(ROOT / "data" / "val.csv")
    if args.limit:
        train, val = train.head(args.limit), val.head(args.limit)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2).to(device)

    rows = encode(tokenizer, train["review"], args.max_len)
    labels = train["label"].tolist()
    steps = args.epochs * ((len(rows) + args.batch_size - 1) // args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    best_f1, history = -1.0, []
    order = list(range(len(rows)))
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(order)
        total = 0.0
        for step, start in enumerate(range(0, len(order), args.batch_size), 1):
            batch = order[start:start + args.batch_size]
            input_ids, mask = pad([rows[i] for i in batch], tokenizer.pad_token_id)
            target = torch.tensor([labels[i] for i in batch]).to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = model(input_ids=input_ids.to(device),
                             attention_mask=mask.to(device), labels=target).loss
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
            if step % 100 == 0:
                print(f"epoch {epoch} step {step}: loss {total / step:.4f}")

        probs = predict_proba(model, tokenizer, val["review"], args.max_len)
        preds = [int(p >= 0.5) for p in probs]
        acc = accuracy_score(val["label"], preds)
        f1 = f1_score(val["label"], preds)
        history.append({"epoch": epoch, "val_accuracy": acc, "val_f1": f1})
        print(f"epoch {epoch}: validation accuracy {acc:.4f}, F1 {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained(args.output)
            tokenizer.save_pretrained(args.output)
            (Path(args.output) / "settings.json").write_text(
                json.dumps({"max_len": args.max_len}))

    (ROOT / "reports" / "distilbert_history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
