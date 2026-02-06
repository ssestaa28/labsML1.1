from .config import *
from .dataset import *

from transformers import CLIPProcessor, CLIPModel

trainval_raw_pil = torchvision.datasets.OxfordIIITPet(
    root=CFG["data_root"], split="trainval", target_types="category",
    download=True, transform=None
)
test_raw_pil = torchvision.datasets.OxfordIIITPet(
    root=CFG["data_root"], split="test", target_types="category",
    download=True, transform=None
)

def gt_binary(ds, idx):
    breed = ds.classes[int(ds[idx][1])]
    return 0 if breed in CAT_BREEDS else 1

clip_name = "openai/clip-vit-base-patch32"
processor = CLIPProcessor.from_pretrained(clip_name)
model = CLIPModel.from_pretrained(clip_name).to(DEVICE)
model.eval()

texts = ["a photo of a cat", "a photo of a dog"]

def clip_autolabel(ds, tag):
    paths, y_gt, y_pred = [], [], []
    batch_imgs, batch_paths, batch_gt = [], [], []

    for i in tqdm(range(len(ds)), desc=f"CLIP autolabel {tag}"):
        img, _ = ds[i]
        path = str(ds._images[i])
        batch_imgs.append(img)
        batch_paths.append(path)
        batch_gt.append(gt_binary(ds, i))

        if len(batch_imgs) == 64 or i == len(ds)-1:
            inputs = processor(text=texts, images=batch_imgs, return_tensors="pt", padding=True).to(DEVICE)
            with torch.no_grad():
                out = model(**inputs)

                pred = out.logits_per_image.argmax(dim=1).detach().cpu().numpy()

            paths.extend(batch_paths)
            y_gt.extend(batch_gt)
            y_pred.extend(pred.tolist())

            batch_imgs, batch_paths, batch_gt = [], [], []

    return pd.DataFrame({"path": paths, "label_gt": y_gt, "label_pred": y_pred})

df_tv = clip_autolabel(trainval_raw_pil, "trainval")
df_te = clip_autolabel(test_raw_pil, "test")
df = pd.concat([df_tv, df_te], ignore_index=True)

acc = float(accuracy_score(df["label_gt"], df["label_pred"]))
report = {
    "model": clip_name,
    "total_rows": int(len(df)),
    "known_labels_rows": int(len(df)),
    "autolabel_accuracy_on_known": acc,
    "csv": os.path.join(CFG["data_root"], "autolabels_clip.csv")
}

df.to_csv(report["csv"], index=False)
with open(os.path.join(CFG["data_root"], "autolabel_report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

report
