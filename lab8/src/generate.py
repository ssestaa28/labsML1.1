from .config import *
from .dataset import *
from .train import *

model.eval()

x, _ = next(iter(test_loader))
x = x.to(device)

with torch.no_grad():
    recon = model(x)

x = x.cpu()
recon = recon.cpu()

fig, axes = plt.subplots(2, 8, figsize=(16, 4))
for i in range(8):
    axes[0, i].imshow(x[i][0], cmap="gray")
    axes[0, i].axis("off")
    axes[1, i].imshow(recon[i][0], cmap="gray")
    axes[1, i].axis("off")

axes[0, 0].set_ylabel("Original")
axes[1, 0].set_ylabel("Reconstructed")
plt.show()

model.eval()

z = torch.randn(16, latent_dim).to(device)

with torch.no_grad():
    samples = model.decoder(z)
    samples = samples.view(-1, 1, 28, 28)

samples = samples.cpu()

fig, axes = plt.subplots(2, 8, figsize=(16, 4))
for i in range(16):
    axes[i // 8, i % 8].imshow(samples[i][0], cmap="gray")
    axes[i // 8, i % 8].axis("off")

plt.suptitle("Generated samples from random latent vectors")
plt.show()
