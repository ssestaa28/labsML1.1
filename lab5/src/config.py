import os, time, json, random
from dataclasses import dataclass
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

import torchvision
from torchvision import transforms
from torchvision.utils import make_grid

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix, roc_curve

import matplotlib.pyplot as plt

try:
    import umap
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False
from sklearn.manifold import TSNE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", DEVICE)

CFG = {
    "seed": 42,
    "data_root": "./data",
    "runs_dir": "./runs_quick",
    "img_size_cls": 160,
    "img_size_vae": 64,
    "batch_size": 128,
    "num_workers": 2,
    "val_ratio": 0.15,

    
    "epochs_cnn": 32,
    "epochs_transfer": 20,
    "epochs_vae": 25,

    "lr": 3e-4,
    "weight_decay": 1e-4,
    "dropout": 0.30,
}

os.makedirs(CFG["data_root"], exist_ok=True)
os.makedirs(CFG["runs_dir"], exist_ok=True)

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



seed_everything(CFG["seed"])
