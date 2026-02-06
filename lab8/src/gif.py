from .config import *
from .dataset import *
from .train import *

import imageio

model.eval()

x1, _ = test_dataset[0]
x2, _ = test_dataset[1]

x1 = x1.unsqueeze(0).to(device)
x2 = x2.unsqueeze(0).to(device)

with torch.no_grad():
    z1 = model.encoder(x1)
    z2 = model.encoder(x2)

alphas = torch.linspace(0, 1, steps=25).to(device)

frames = []

with torch.no_grad():
    for a in alphas:
        z = (1 - a) * z1 + a * z2
        img = model.decoder(z)
        img = img.view(28, 28).cpu().numpy()
        frames.append((img * 255).astype(np.uint8))

imageio.mimsave("latent_interpolation.gif", frames, fps=5)
