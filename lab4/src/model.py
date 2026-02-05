from typing import List

import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        embedding_dim: int,
        lstm_hidden: int,
        lstm_layers: int,
        bidirectional: bool,
        dropout: float,
        mlp_hidden: List[int],
        num_classes: int = 2,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        out_dim = lstm_hidden * (2 if bidirectional else 1)

        layers = []
        prev = out_dim
        for h in mlp_hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h

        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(prev, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        emb = self.embedding(x)

        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, (h_n, c_n) = self.lstm(packed)

        if self.lstm.bidirectional:

            fw = h_n[-2]
            bw = h_n[-1]
            feats = torch.cat([fw, bw], dim=1)
        else:
            feats = h_n[-1]

        z = self.mlp(feats) if len(self.mlp) else feats
        logits = self.head(z)
        return logits, z
