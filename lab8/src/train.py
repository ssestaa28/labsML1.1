from .config import *
from .dataset import *
from .model import *

latent_dim = 32

model = AutoEncoder(latent_dim=latent_dim).to(device)
criterion = nn.L1Loss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

epochs = 10

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for x, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
        x = x.to(device)

        optimizer.zero_grad()
        recon = model(x)
        loss = criterion(recon, x)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}: L1 loss = {avg_loss:.6f}")
