from .config import *
from .dataset import *
from .train import *

train_losses = []

epochs = 10

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for x, _ in train_loader:
        x = x.to(device)

        optimizer.zero_grad()
        recon = model(x)
        loss = criterion(recon, x)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    train_losses.append(avg_loss)

    print(f"Epoch {epoch+1}/{epochs} | L1 loss: {avg_loss:.6f}")

plt.figure(figsize=(6, 4))
plt.plot(range(1, epochs + 1), train_losses, marker="o")
plt.xlabel("Epoch")
plt.ylabel("L1 loss")
plt.title("Training loss dynamics")
plt.grid(True)
plt.show()

model.eval()
test_loss = 0.0

with torch.no_grad():
    for x, _ in test_loader:
        x = x.to(device)
        recon = model(x)
        loss = criterion(recon, x)
        test_loss += loss.item()

test_loss /= len(test_loader)
print(f"Test L1 reconstruction error: {test_loss:.6f}")

errors = []

model.eval()
with torch.no_grad():
    for x, _ in test_loader:
        x = x.to(device)
        recon = model(x)
        batch_error = torch.mean(torch.abs(recon - x), dim=[1,2,3])
        errors.extend(batch_error.cpu().numpy())

plt.figure(figsize=(6, 4))
plt.hist(errors, bins=50)
plt.xlabel("Reconstruction error (L1)")
plt.ylabel("Number of samples")
plt.title("Distribution of reconstruction errors")
plt.grid(True)
plt.show()

import math

def psnr_per_image(x, recon):
    mse = torch.mean((x - recon) ** 2, dim=[1,2,3])
    psnr = 10 * torch.log10(1.0 / mse)
    return psnr

psnr_values = []

model.eval()
with torch.no_grad():
    for x, _ in test_loader:
        x = x.to(device)
        recon = model(x)
        batch_psnr = psnr_per_image(x, recon)
        psnr_values.extend(batch_psnr.cpu().numpy())

avg_psnr = sum(psnr_values) / len(psnr_values)
print(f"Average PSNR on test set: {avg_psnr:.2f} dB")
