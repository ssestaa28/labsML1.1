import os
import random
import numpy as np
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import librosa
import soundfile as sf
from tqdm import tqdm

@dataclass
class Config:
    sample_rate: int = 16000
    segment_seconds: float = 3.0
    n_mels: int = 64
    n_fft: int = 1024
    hop_length: int = 320

    max_hours_per_class: float = 4.0
    batch_size: int = 64
    num_epochs: int = 25
    lr: float = 1e-3

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

CFG = Config()
CFG
