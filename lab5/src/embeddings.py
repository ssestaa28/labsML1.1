from .config import *
from .dataset import *
from .models import *

@torch.no_grad()
def collect_embeddings(model, loader, max_points=2000):
    model.eval()
    embs, ys = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        z = model.embed(xb).detach().cpu().numpy()
        embs.append(z)
        ys.append(yb.numpy())
        if sum(len(a) for a in ys) >= max_points:
            break
    embs = np.concatenate(embs)[:max_points]
    ys = np.concatenate(ys)[:max_points]
    return embs, ys

def reduce_2d(embs):
    if HAS_UMAP:
        reducer = umap.UMAP(n_neighbors=20, min_dist=0.1, random_state=CFG["seed"])
        return reducer.fit_transform(embs), "umap"
    reducer = TSNE(n_components=2, random_state=CFG["seed"], perplexity=30, init="pca")
    return reducer.fit_transform(embs), "tsne"

def save_scatter(points2d, y, title, path):
    fig = plt.figure()
    plt.scatter(points2d[:,0], points2d[:,1], c=y, s=8)
    plt.title(title)
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)

def embeddings_for_run(model, run_name):
    run_dir = os.path.join(CFG["runs_dir"], run_name)
    os.makedirs(run_dir, exist_ok=True)

    embs, ys = collect_embeddings(model, test_loader, max_points=2000)
    pts, method = reduce_2d(embs)
    out_path = os.path.join(run_dir, f"embeddings_{method}.png")
    save_scatter(pts, ys, f"{run_name} embeddings ({method})", out_path)

    writer = SummaryWriter(run_dir)
    img = plt.imread(out_path)
    writer.add_image(f"embeddings/{method}", img, 0, dataformats="HWC")
    writer.close()
    return out_path

cnn_best = CNNModel(dropout=CFG["dropout"]).to(DEVICE)
cnn_best.load_state_dict(torch.load(os.path.join(CFG["runs_dir"], "cnn_scratch", "best.pt"), map_location=DEVICE))

tr_best = TransferResNet(dropout=CFG["dropout"], freeze_backbone=True).to(DEVICE)
tr_best.load_state_dict(torch.load(os.path.join(CFG["runs_dir"], "resnet_transfer", "best.pt"), map_location=DEVICE))

p1 = embeddings_for_run(cnn_best, "cnn_scratch")
p2 = embeddings_for_run(tr_best, "resnet_transfer")
p1, p2
