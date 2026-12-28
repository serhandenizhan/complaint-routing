"""Fine-tune BERTurk, the second half of the routing model."""
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from berturk import MAX_LENGTH, BerturkModel
from ensemble import BERTURK_PATH
from evaluate import load_sets

MODEL_NAME = "dbmdz/bert-base-turkish-cased"
SEED, EPOCHS, BATCH_SIZE, LEARNING_RATE = 42, 3, 16, 3e-5


def make_batches(lengths: np.ndarray, rng) -> list[np.ndarray]:
    """Shuffle the rows, then put texts of similar length together. Less padding, faster training."""
    order = rng.permutation(len(lengths))
    batches = []
    for start in range(0, len(order), BATCH_SIZE * 20):
        chunk = order[start:start + BATCH_SIZE * 20]
        chunk = chunk[np.argsort(lengths[chunk])]
        batches += [chunk[i:i + BATCH_SIZE] for i in range(0, len(chunk), BATCH_SIZE)]
    rng.shuffle(batches)
    return batches


def train_berturk(texts, labels) -> BerturkModel:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    texts, labels = list(texts), list(labels)
    classes = sorted(set(labels))
    targets = torch.tensor([classes.index(label) for label in labels])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    network = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(classes), id2label=dict(enumerate(classes)),
        label2id={name: i for i, name in enumerate(classes)})

    # Az örnekli birimlerin hatası daha pahalı olsun
    counts = torch.bincount(targets).float()
    loss_fn = torch.nn.CrossEntropyLoss(weight=counts.sum() / (len(classes) * counts))
    optimizer = torch.optim.AdamW(network.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    steps = EPOCHS * ((len(texts) - 1) // BATCH_SIZE + 1)
    # Öğrenme hızını sona doğru sıfıra indir
    schedule = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.0, total_iters=steps)

    lengths = np.array([len(text) for text in texts])
    network.train()
    for epoch in range(EPOCHS):
        losses = []
        for rows in make_batches(lengths, rng):
            batch = tokenizer([texts[i] for i in rows], truncation=True, max_length=MAX_LENGTH,
                              padding=True, return_tensors="pt")
            # 16 bit hesap, destekleyen işlemcide eğitimi hızlandırır
            with torch.autocast("cpu", torch.bfloat16):
                logits = network(**batch).logits
            loss = loss_fn(logits.float(), targets[rows])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        print(f"epoch {epoch + 1}: loss {np.mean(losses):.3f}", flush=True)
    return BerturkModel(network, tokenizer)


def main() -> None:
    train, _ = load_sets()
    train_berturk(train["clean"], train["label"]).save(BERTURK_PATH)
    print(f"saved {BERTURK_PATH}")


if __name__ == "__main__":
    main()
