from .config import *
CAT_BREEDS = {
    "Abyssinian","Bengal","Birman","Bombay","British Shorthair",
    "Egyptian Mau","Maine Coon","Persian","Ragdoll","Russian Blue",
    "Siamese","Sphynx"
}

def make_tfms(img_size: int, train: bool):
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(0.2,0.2,0.2,0.1)], p=0.5),
            transforms.ToTensor(),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

class PetBinary(Dataset):
    def __init__(self, base_ds, use_gt=True):
        self.base_ds = base_ds
        self.classes = base_ds.classes

    def __len__(self): return len(self.base_ds)

    def _gt(self, breed_idx: int) -> int:
        breed = self.classes[int(breed_idx)]
        return 0 if breed in CAT_BREEDS else 1

    def __getitem__(self, idx):
        img, breed_idx = self.base_ds[idx]
        y = self._gt(breed_idx)
        return img, torch.tensor(y, dtype=torch.long)

trainval_raw = torchvision.datasets.OxfordIIITPet(
    root=CFG["data_root"], split="trainval", target_types="category",
    download=True, transform=make_tfms(CFG["img_size_cls"], train=True)
)
test_raw = torchvision.datasets.OxfordIIITPet(
    root=CFG["data_root"], split="test", target_types="category",
    download=True, transform=make_tfms(CFG["img_size_cls"], train=False)
)

trainval = PetBinary(trainval_raw)
test_ds = PetBinary(test_raw)

y_all = np.array([trainval[i][1].item() for i in range(len(trainval))])
idx_all = np.arange(len(trainval))

idx0 = idx_all[y_all == 0].tolist()
idx1 = idx_all[y_all == 1].tolist()
random.shuffle(idx0); random.shuffle(idx1)

val_size = int(len(trainval) * CFG["val_ratio"])
val_idx = idx0[:val_size//2] + idx1[:val_size - (val_size//2)]
train_idx = idx0[val_size//2:] + idx1[val_size - (val_size//2):]

train_ds = Subset(trainval, train_idx)
val_ds = Subset(trainval, val_idx)

def make_loader(ds, shuffle: bool):
    return DataLoader(
        ds,
        batch_size=CFG["batch_size"],
        shuffle=shuffle,
        num_workers=CFG["num_workers"],
        pin_memory=True,
        persistent_workers=(CFG["num_workers"]>0),
    )

train_loader = make_loader(train_ds, True)
val_loader   = make_loader(val_ds, False)
test_loader  = make_loader(test_ds, False)

print("train:", len(train_ds), "val:", len(val_ds), "test:", len(test_ds))
