from .config import *

class MelDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


FEATURE_DIR = "lab6/features"

X = np.load(os.path.join(FEATURE_DIR, "X.npy"))
y = np.load(os.path.join(FEATURE_DIR, "y.npy"))

idx = np.random.permutation(len(y))
split = int(0.8 * len(idx))

train_idx, val_idx = idx[:split], idx[split:]

train_ds = MelDataset(X[train_idx], y[train_idx])
val_ds   = MelDataset(X[val_idx], y[val_idx])

train_loader = DataLoader(train_ds, batch_size=CFG.batch_size, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=CFG.batch_size)
