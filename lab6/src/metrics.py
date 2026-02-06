from .config import *
from .dataset import *
from .model import *

model = SimpleCNN().to(CFG.device)
model.load_state_dict(torch.load(os.path.join("lab6", "features", "model.pt"), map_location=CFG.device))
model.eval()


import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import pandas as pd

model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for x, y in val_loader:
        x = x.to(CFG.device)
        logits = model(x)
        preds = logits.argmax(dim=1).cpu().numpy()

        y_true.extend(y.numpy())
        y_pred.extend(preds)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

acc  = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred)
rec  = recall_score(y_true, y_pred)
f1   = f1_score(y_true, y_pred)

acc, prec, rec, f1


from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

cm = confusion_matrix(y_true, y_pred)
cm

plt.figure(figsize=(4, 4))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks([0, 1], ["Noise", "Speech"])
plt.yticks([0, 1], ["Noise", "Speech"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

from sklearn.metrics import roc_curve, auc

y_score = []

model.eval()
with torch.no_grad():
    for x, _ in val_loader:
        x = x.to(CFG.device)
        probs = torch.softmax(model(x), dim=1)[:, 1]
        y_score.extend(probs.cpu().numpy())

y_score = np.array(y_score)

fpr, tpr, _ = roc_curve(y_true, y_score)
roc_auc = auc(fpr, tpr)

metrics_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-score", "ROC AUC"],
    "Value": [acc, prec, rec, f1, roc_auc]
})

metrics_df

roc_auc

plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

train_acc_hist = []
val_acc_hist = []

for epoch in range(CFG.num_epochs):
    tr_loss, tr_acc = run_epoch(train_loader, True)
    va_loss, va_acc = run_epoch(val_loader, False)

    train_acc_hist.append(tr_acc)
    val_acc_hist.append(va_acc)

    print(
        f"Epoch {epoch+1:02d} | "
        f"Train acc {tr_acc:.3f} | Val acc {va_acc:.3f}"
    )

plt.figure(figsize=(6, 4))
plt.plot(train_acc_hist, label="Train accuracy")
plt.plot(val_acc_hist, label="Validation accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training dynamics")
plt.legend()
plt.show()
