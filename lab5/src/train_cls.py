from .config import *
from .dataset import *
from .metrics import *
def run_epoch(model, loader, optimizer, scaler, train: bool):
    model.train() if train else model.eval()

    losses, y_true, y_prob = [], [], []
    ce = nn.CrossEntropyLoss()

    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        yb = yb.to(DEVICE, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=(DEVICE.type=="cuda")):
            logits = model(xb)
            loss = ce(logits, yb)

        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        losses.append(loss.detach().cpu().item())
        y_true.append(yb.detach().cpu().numpy())
        y_prob.append(probs_from_logits(logits))
    y_true = np.concatenate(y_true)
    y_prob = np.concatenate(y_prob)
    m = bin_metrics(y_true, y_prob)
    m["loss"] = float(np.mean(losses))
    return m, y_true, y_prob

def train_model(model, run_name: str, epochs: int):
    run_dir = os.path.join(CFG["runs_dir"], run_name)
    os.makedirs(run_dir, exist_ok=True)
    writer = SummaryWriter(run_dir)

    x0, _ = next(iter(val_loader))
    writer.add_image("data/sample_inputs", make_grid(x0[:16], nrow=8), 0)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type=="cuda"))

    best_val_f1 = -1.0
    best_path = os.path.join(run_dir, "best.pt")
    history = []

    t0 = time.perf_counter()
    for ep in range(1, epochs+1):
        tr_m, _, _ = run_epoch(model, train_loader, optimizer, scaler, train=True)
        va_m, yv, pv = run_epoch(model, val_loader, optimizer, scaler, train=False)

        history.append({"epoch": ep, **{f"train_{k}": v for k,v in tr_m.items()}, **{f"val_{k}": v for k,v in va_m.items()}})

        for k,v in tr_m.items(): writer.add_scalar(f"train/{k}", v, ep)
        for k,v in va_m.items(): writer.add_scalar(f"val/{k}", v, ep)

        if va_m["f1"] > best_val_f1:
            best_val_f1 = va_m["f1"]
            torch.save(model.state_dict(), best_path)

    total_time = float(time.perf_counter() - t0)

    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    tr_final, yt_tr, yp_tr = run_epoch(model, train_loader, optimizer, scaler, train=False)
    te_final, yt_te, yp_te = run_epoch(model, test_loader, optimizer, scaler, train=False)
    plot_confusion(yt_te, yp_te, f"{run_name} test confusion", os.path.join(run_dir, "confusion_test.png"))
    plot_roc(yt_te, yp_te, f"{run_name} test ROC", os.path.join(run_dir, "roc_test.png"))
    hist_path = os.path.join(run_dir, "history.csv")
    pd.DataFrame(history).to_csv(hist_path, index=False)

    metrics = {
        "run_name": run_name,
        "device": str(DEVICE),
        "total_time_sec": total_time,
        "params_total": count_params(model),
        "params_trainable": count_trainable(model),
        "best_val_f1": float(best_val_f1),
        "final_train": tr_final,
        "final_test": te_final,
        "best_ckpt": best_path,
        "history_csv": hist_path,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    writer.close()
    return metrics
