import argparse
import json
from typing import List, Dict

import pandas as pd
from sklearn.model_selection import train_test_split

from .utils import load_config, ensure_dir, clean_text


def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)

    raw_path = f"{cfg['data']['out_dir']}/{cfg['data']['raw_file']}"
    pcfg = cfg["preprocess"]
    ensure_dir(pcfg["out_dir"])

    rows = read_jsonl(raw_path)
    items = []
    for r in rows:
        text = clean_text(r.get("review", ""))
        if len(text) < int(pcfg["min_chars"]):
            continue
        if len(text) > int(pcfg["max_chars"]):
            text = text[: int(pcfg["max_chars"])]

        # target: voted_up -> 1/0
        y = 1 if bool(r.get("voted_up", False)) else 0

        items.append(
            {
                "text": text,
                "label": y,
                "votes_up": int(r.get("votes_up", 0)),
                "language": r.get("language", ""),
                "timestamp_created": int(r.get("timestamp_created", 0)),
            }
        )

    df = pd.DataFrame(items).dropna()
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    train_df, test_df = train_test_split(
        df,
        train_size=float(pcfg["train_ratio"]),
        random_state=int(cfg["seed"]),
        stratify=df["label"],
    )

    train_path = f"{pcfg['out_dir']}/{pcfg['train_file']}"
    test_path = f"{pcfg['out_dir']}/{pcfg['test_file']}"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Prepared train: {len(train_df)} rows -> {train_path}")
    print(f"Prepared test : {len(test_df)} rows -> {test_path}")
    print("Label balance (train):")
    print(train_df["label"].value_counts(normalize=True))


if __name__ == "__main__":
    main()
