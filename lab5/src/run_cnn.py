from .config import *
from .models import *
from .metrics import *
from .train_cls import *
cnn = CNNModel(dropout=CFG["dropout"]).to(DEVICE)
print("CNN total params:", count_params(cnn), "trainable:", count_trainable(cnn))

cnn_metrics = train_model(cnn, run_name="cnn_scratch", epochs=CFG["epochs_cnn"])
cnn_metrics
