import argparse
import pandas as pd
import youtokentome as yttm

from .utils import load_config, ensure_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pcfg = cfg["preprocess"]
    bcfg = cfg["bpe"]

    train_path = f"{pcfg['out_dir']}/{pcfg['train_file']}"
    model_path = bcfg["model_path"]
    ensure_dir(pcfg["out_dir"])

    df = pd.read_csv(train_path)
    tmp_txt = f"{pcfg['out_dir']}/bpe_train.txt"

    with open(tmp_txt, "w", encoding="utf-8") as f:
        for t in df["text"].astype(str).tolist():
            f.write(t.replace("\n", " ").strip() + "\n")

    yttm.BPE.train(
        data=tmp_txt,
        model=model_path,
        vocab_size=int(bcfg["vocab_size"]),
        coverage=0.9995,
    )

    print(f"Trained BPE model -> {model_path}")


if __name__ == "__main__":
    main()
