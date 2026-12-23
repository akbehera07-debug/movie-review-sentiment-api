"""DistilBERT helpers shared by training, evaluation and the API."""
import torch

# Share of the token budget taken from the start of a long review.
# The rest comes from the end, where reviewers often give their verdict.
HEAD_SHARE = 0.25


def encode(tokenizer, texts, max_len):
    """Tokenise texts, keeping the head and tail of any that are too long."""
    room = max_len - 2  # [CLS] and [SEP]
    head = int(room * HEAD_SHARE)
    tail = room - head
    rows = []
    for ids in tokenizer(list(texts), add_special_tokens=False, verbose=False)["input_ids"]:
        if len(ids) > room:
            ids = ids[:head] + ids[-tail:]
        rows.append([tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id])
    return rows


def pad(rows, pad_id):
    width = max(len(r) for r in rows)
    input_ids = torch.tensor([r + [pad_id] * (width - len(r)) for r in rows])
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])
    return input_ids, mask


@torch.no_grad()
def predict_proba(model, tokenizer, texts, max_len, batch_size=32):
    """Return P(positive) for each text."""
    model.eval()
    device = next(model.parameters()).device
    rows = encode(tokenizer, texts, max_len)
    probs = []
    for i in range(0, len(rows), batch_size):
        input_ids, mask = pad(rows[i:i + batch_size], tokenizer.pad_token_id)
        logits = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
        probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].tolist())
    return probs
