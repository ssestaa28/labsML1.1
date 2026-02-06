import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import torchvision
from torchvision import datasets, transforms

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
