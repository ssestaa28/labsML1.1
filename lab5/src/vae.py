from .config import *

vae_tfms = transforms.Compose([
    transforms.Resize((CFG["img_size_vae"], CFG["img_size_vae"])),
    transforms.ToTensor(),
])

trainval_raw_vae = torchvision.datasets.OxfordIIITPet(
    root=CFG["data_root"], split="trainval", target_types="category",
    download=True, transform=vae_tfms
)

idx = list(range(len(trainval_raw_vae)))
random.shuffle(idx)
val_size = int(len(idx) * CFG["val_ratio"])
val_idx, tr_idx = idx[:val_size], idx[val_size:]

vae_train = Subset(trainval_raw_vae, tr_idx)
vae_val   = Subset(trainval_raw_vae, val_idx)

vae_train_loader = DataLoader(vae_train, batch_size=CFG["batch_size"], shuffle=True,
                              num_workers=CFG["num_workers"], pin_memory=True, persistent_workers=(CFG["num_workers"]>0))
vae_val_loader   = DataLoader(vae_val, batch_size=CFG["batch_size"], shuffle=False,
                              num_workers=CFG["num_workers"], pin_memory=True, persistent_workers=(CFG["num_workers"]>0))

class ConvVAE(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(True),
            nn.Flatten(),
        )
        self.enc_out = 256 * 4 * 4
        self.fc_mu = nn.Linear(self.enc_out, latent_dim)
        self.fc_lv = nn.Linear(self.enc_out, latent_dim)

        self.fc_z = nn.Linear(latent_dim, self.enc_out)
        self.dec = nn.Sequential(
            nn.Unflatten(1, (256,4,4)),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_lv(h)

    def reparam(self, mu, lv):
        std = torch.exp(0.5 * lv)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.dec(self.fc_z(z))

    def forward(self, x):
        mu, lv = self.encode(x)
        z = self.reparam(mu, lv)
        xhat = self.decode(z)
        return xhat, mu, lv

def vae_loss(x, xhat, mu, lv, beta=1.0):
    recon = F.mse_loss(xhat, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
    return recon + beta*kl, recon, kl

def run_vae_epoch(model, loader, opt, scaler, train: bool, beta=1.0):
    model.train() if train else model.eval()
    tot, rec, klv = [], [], []
    for xb, _ in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=(DEVICE.type=="cuda")):
            xhat, mu, lv = model(xb)
            loss, r, k = vae_loss(xb, xhat, mu, lv, beta=beta)
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        tot.append(loss.detach().cpu().item())
        rec.append(r.detach().cpu().item())
        klv.append(k.detach().cpu().item())
    return {"loss": float(np.mean(tot)), "recon": float(np.mean(rec)), "kl": float(np.mean(klv))}

@torch.no_grad()
def vae_samples(model, latent_dim=128, n=16):
    z = torch.randn(n, latent_dim, device=DEVICE)
    return model.decode(z)

vae = ConvVAE(latent_dim=128).to(DEVICE)
opt = torch.optim.AdamW(vae.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type=="cuda"))

run_name = "vae_pets"
run_dir = os.path.join(CFG["runs_dir"], run_name)
os.makedirs(run_dir, exist_ok=True)
writer = SummaryWriter(run_dir)

best = 1e9
best_path = os.path.join(run_dir, "best_vae.pt")
hist = []

t0 = time.perf_counter()
for ep in range(1, CFG["epochs_vae"]+1):
    tr_m = run_vae_epoch(vae, vae_train_loader, opt, scaler, True, beta=1.0)
    va_m = run_vae_epoch(vae, vae_val_loader, opt, scaler, False, beta=1.0)
    hist.append({"epoch": ep, **{f"train_{k}": v for k,v in tr_m.items()}, **{f"val_{k}": v for k,v in va_m.items()}})

    for k,v in tr_m.items(): writer.add_scalar(f"train/{k}", v, ep)
    for k,v in va_m.items(): writer.add_scalar(f"val/{k}", v, ep)

    if ep % 5 == 0:
        xb, _ = next(iter(vae_val_loader))
        xb = xb.to(DEVICE)[:16]
        xhat, _, _ = vae(xb)
        writer.add_image("vae/recon_input", make_grid(xb, nrow=8), ep)
        writer.add_image("vae/recon_output", make_grid(xhat, nrow=8), ep)
        samp = vae_samples(vae, latent_dim=128, n=16)
        writer.add_image("vae/random_samples", make_grid(samp, nrow=8), ep)

    if va_m["loss"] < best:
        best = va_m["loss"]
        torch.save(vae.state_dict(), best_path)

total_time = float(time.perf_counter() - t0)
pd.DataFrame(hist).to_csv(os.path.join(run_dir, "history_vae.csv"), index=False)
with open(os.path.join(run_dir, "metrics_vae.json"), "w", encoding="utf-8") as f:
    json.dump({"run_name": run_name, "device": str(DEVICE), "total_time_sec": total_time, "best_val_loss": best, "best_ckpt": best_path}, f, ensure_ascii=False, indent=2)

writer.close()
print("VAE done. best_val_loss:", best, "time_sec:", total_time)
