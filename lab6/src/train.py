from .config import *
from .dataset import *
from .model import *

model = SimpleCNN().to(CFG.device)
optimizer = torch.optim.Adam(model.parameters(), lr=CFG.lr)
criterion = nn.CrossEntropyLoss()

def run_epoch(loader, train=True):
    model.train(train)
    total_loss, correct, total = 0, 0, 0

    for x, y in loader:
        x, y = x.to(CFG.device), y.to(CFG.device)

        if train:
            optimizer.zero_grad()

        logits = model(x)
        loss = criterion(logits, y)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total

for epoch in range(CFG.num_epochs):
    tr_loss, tr_acc = run_epoch(train_loader, True)
    va_loss, va_acc = run_epoch(val_loader, False)

    print(
        f"Epoch {epoch+1:02d} | "
        f"Train acc {tr_acc:.3f} | Val acc {va_acc:.3f}"
    )
torch.save(model.state_dict(), os.path.join("lab6", "features", "model.pt"))
