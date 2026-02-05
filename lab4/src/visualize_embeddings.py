import argparse

import numpy as np
import torch
import youtokentome as yttm
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from .utils import load_config, pick_device, ensure_dir
from .dataset import TextDataset, collate_fn
from .model import BiLSTMClassifier


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--method", choices=["pca", "tsne"], default="pca")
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
    ds = TextDataset(test_path, bpe=bpe, max_len=int(tcfg["max_len"]))
    loader = DataLoader(ds, batch_size=int(tcfg["batch_size"]), shuffle=False, collate_fn=collate_fn(pad_id))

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

    Z = []
    Y = []
    for batch in loader:
        x = batch.x.to(device)
        lengths = batch.lengths.to(device)
        _, z = model(x, lengths)
        Z.append(z.cpu().numpy())
        Y.append(batch.y.numpy())

    Z = np.concatenate(Z, axis=0)
    Y = np.concatenate(Y, axis=0)

    if args.method == "pca":
        proj = PCA(n_components=2, random_state=int(cfg["seed"])).fit_transform(Z)
    else:
        proj = TSNE(n_components=2, random_state=int(cfg["seed"]), init="pca", learning_rate="auto").fit_transform(Z)

    ensure_dir("artifacts")
    out = "artifacts/embeddings_2d.npy"
    np.save(out, {"xy": proj, "y": Y}, allow_pickle=True)
    print(f"Saved 2D embeddings to {out}")
    print("Дальше можно рисовать любым способом (matplotlib/plotly) из этого npy.")


if __name__ == "__main__":
    main()
