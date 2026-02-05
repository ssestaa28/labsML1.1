import argparse
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import youtokentome as yttm

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .utils import load_config, set_seed, ensure_dir, pick_device
from .dataset import TextDataset, collate_fn
from .model import BiLSTMClassifier


def compute_class_weights_from_csv(train_csv_path: str, device: torch.device) -> torch.Tensor:

    df = pd.read_csv(train_csv_path)
    if "label" not in df.columns:
        raise ValueError("train.csv must contain 'label' column")

    y = df["label"].astype(int).values
    n0 = int((y == 0).sum())
    n1 = int((y == 1).sum())
    n = n0 + n1
    if n0 == 0 or n1 == 0:
        return torch.tensor([1.0, 1.0], device=device)

    k = 2
    w0 = n / (k * n0)
    w1 = n / (k * n1)
    return torch.tensor([w0, w1], dtype=torch.float32, device=device)


def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "loss": 0.0,
        "acc": accuracy_score(y_true, y_pred),

        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),

        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),

        # Оставим бинарный F1 по классу 1, но НЕ используем его для отбора best
        "f1_pos": f1_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0),
    }


@torch.no_grad()
def eval_epoch(
    model,
    loader,
    device: torch.device,
    crit: Optional[nn.Module] = None
) -> Dict[str, float]:
    model.eval()
    ys, preds = [], []
    total_loss = 0.0

    if crit is None:
        crit = nn.CrossEntropyLoss()

    for batch in loader:
        x = batch.x.to(device)
        y = batch.y.to(device)
        lengths = batch.lengths.to(device)

        logits, _ = model(x, lengths)
        loss = crit(logits, y)
        total_loss += float(loss.item()) * x.size(0)

        p = torch.argmax(logits, dim=1)
        ys.extend(y.cpu().tolist())
        preds.extend(p.cpu().tolist())

    n = len(ys)
    m = compute_metrics(ys, preds)
    m["loss"] = total_loss / max(1, n)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    pcfg = cfg["preprocess"]
    tcfg = cfg["train"]
    bcfg = cfg["bpe"]

    device = pick_device(str(tcfg["device"]))
    ensure_dir("checkpoints")
    ensure_dir(str(tcfg["log_dir"]))

    train_path = f"{pcfg['out_dir']}/{pcfg['train_file']}"
    test_path = f"{pcfg['out_dir']}/{pcfg['test_file']}"

    bpe = yttm.BPE(model=str(bcfg["model_path"]))
    vocab_size = bpe.vocab_size()
    pad_id = bpe.subword_to_id("<PAD>") if "<PAD>" in bpe.vocab() else 0

    train_ds = TextDataset(train_path, bpe=bpe, max_len=int(tcfg["max_len"]))
    test_ds = TextDataset(test_path, bpe=bpe, max_len=int(tcfg["max_len"]))

    train_loader = DataLoader(
        train_ds,
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn(pad_id),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(tcfg["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn(pad_id),
    )

    model = BiLSTMClassifier(
        vocab_size=vocab_size,
        pad_id=pad_id,
        embedding_dim=int(tcfg["embedding_dim"]),
        lstm_hidden=int(tcfg["lstm_hidden"]),
        lstm_layers=int(tcfg["lstm_layers"]),
        bidirectional=bool(tcfg["bidirectional"]),
        dropout=float(tcfg["dropout"]),
        mlp_hidden=list(tcfg["mlp_hidden"]),
    ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )


    use_class_weights = bool(tcfg.get("use_class_weights", True))
    if use_class_weights:
        class_weights = compute_class_weights_from_csv(train_path, device=device)
        crit = nn.CrossEntropyLoss(weight=class_weights)
        print("Class weights:", class_weights.detach().cpu().tolist())
    else:
        crit = nn.CrossEntropyLoss()

    writer = SummaryWriter(log_dir=str(tcfg["log_dir"]))

    best_score = -1.0
    global_step = 0

    for epoch in range(1, int(tcfg["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        ys, preds = [], []

        for batch in train_loader:
            x = batch.x.to(device)
            y = batch.y.to(device)
            lengths = batch.lengths.to(device)

            opt.zero_grad(set_to_none=True)
            logits, _ = model(x, lengths)
            loss = crit(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += float(loss.item()) * x.size(0)
            p = torch.argmax(logits, dim=1)
            ys.extend(y.detach().cpu().tolist())
            preds.extend(p.detach().cpu().tolist())

            if global_step % 50 == 0:
                writer.add_scalar("train/loss_step", float(loss.item()), global_step)
            global_step += 1

        train_metrics = compute_metrics(ys, preds)
        train_metrics["loss"] = total_loss / max(1, len(ys))

        test_metrics = eval_epoch(model, test_loader, device, crit=crit)

        for k, v in train_metrics.items():
            writer.add_scalar(f"train/{k}", v, epoch)
        for k, v in test_metrics.items():
            writer.add_scalar(f"test/{k}", v, epoch)

        print(f"Epoch {epoch}")
        print("  train:", train_metrics)
        print("  test :", test_metrics)

        score = float(test_metrics["f1_macro"])
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg,
                    "vocab_size": vocab_size,
                    "pad_id": pad_id,
                },
                str(tcfg["ckpt_path"]),
            )
            print(f"  saved best -> {tcfg['ckpt_path']} (f1_macro={best_score:.4f})")

    writer.close()


if __name__ == "__main__":
    main()
