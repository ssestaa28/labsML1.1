from .config import *
from .models import *
from .metrics import *
from .train_cls import *

tr = TransferResNet(dropout=CFG["dropout"], freeze_backbone=True).to(DEVICE)
print("Transfer total params:", count_params(tr), "trainable:", count_trainable(tr))

tr_metrics = train_model(tr, run_name="resnet_transfer", epochs=CFG["epochs_transfer"])
tr_metrics
