import argparse

import torch
import youtokentome as yttm
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from .utils import load_config, pick_device
from .dataset import TextDataset, collate_fn
from .model import BiLSTMClassifier


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pcfg = cfg["preprocess"]
    tcfg = cfg["train"]
    bcfg = cfg["bpe"]

    device = pick_device(str(tcfg["device"]))

    ckpt = torch.load(str(tcfg["ckpt_path"]), map_location="cpu")
    bpe = yttm.BPE(model=str(bcfg["model_path"]))
    pad_id = ckpt["pad_id"]
    vocab_size = ckpt["vocab_size"]

    test_path = f"{pcfg['out_dir']}/{pcfg['test_file']}"
    test_ds = TextDataset(test_path, bpe=bpe, max_len=int(tcfg["max_len"]))
    test_loader = DataLoader(
        test_ds, batch_size=int(tcfg["batch_size"]), shuffle=False, collate_fn=collate_fn(pad_id)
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
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ys, preds = [], []
    for batch in test_loader:
        x = batch.x.to(device)
        lengths = batch.lengths.to(device)
        logits, _ = model(x, lengths)
        p = torch.argmax(logits, dim=1).cpu().tolist()
        preds.extend(p)
        ys.extend(batch.y.tolist())

    print("Confusion matrix:\n", confusion_matrix(ys, preds))
    print("\nReport:\n", classification_report(ys, preds, digits=4))


if __name__ == "__main__":
    main()
