from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import youtokentome as yttm


@dataclass
class Batch:
    x: torch.Tensor
    y: torch.Tensor
    lengths: torch.Tensor


class TextDataset(Dataset):
    def __init__(self, csv_path: str, bpe: yttm.BPE, max_len: int):
        self.df = pd.read_csv(csv_path)
        self.bpe = bpe
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[List[int], int]:
        text = str(self.df.iloc[idx]["text"])
        y = int(self.df.iloc[idx]["label"])
        ids = self.bpe.encode(text, output_type=yttm.OutputType.ID)

        if len(ids) > self.max_len:
            ids = ids[: self.max_len]

        return ids, y


def collate_fn(pad_id: int):
    def _collate(batch):
        seqs, ys = zip(*batch)
        lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
        max_len = int(lengths.max().item()) if len(seqs) else 0

        x = torch.full((len(seqs), max_len), fill_value=pad_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, : len(s)] = torch.tensor(s, dtype=torch.long)

        y = torch.tensor(ys, dtype=torch.long)
        return Batch(x=x, y=y, lengths=lengths)

    return _collate
