from .config import *
from .dataset import *
from .train import *

from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

model.eval()
embeddings = []
labels_vis = []

with torch.no_grad():
    for x, y in val_loader:
        x = x.to(CFG.device)
        feats = model.net(x.unsqueeze(1))
        feats = feats.view(feats.size(0), -1)
        embeddings.append(feats.cpu())
        labels_vis.append(y)

embeddings = torch.cat(embeddings).numpy()
labels_vis = torch.cat(labels_vis).numpy()

tsne = TSNE(n_components=2, perplexity=30)
emb_2d = tsne.fit_transform(embeddings)

plt.figure(figsize=(6, 6))
plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c=labels_vis, cmap="coolwarm")
plt.title("t-SNE of audio embeddings")
plt.show()
