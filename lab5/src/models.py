from .config import *
def conv_block(cin, cout, dropout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout(dropout),
    )

class CNNModel(nn.Module):
    def __init__(self, dropout=0.3, emb_dim=256):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32, dropout),
            conv_block(32, 64, dropout),
            conv_block(64, 128, dropout),
            conv_block(128, 256, dropout),
        )
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.embed_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, emb_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.cls = nn.Linear(emb_dim, 2)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        z = self.embed_head(x)
        return self.cls(z)

    @torch.no_grad()
    def embed(self, x):
        x = self.features(x)
        x = self.pool(x)
        z = self.embed_head(x)
        return z

class TransferResNet(nn.Module):
    def __init__(self, dropout=0.3, emb_dim=256, freeze_backbone=True):
        super().__init__()
        resnet = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, emb_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, 2),
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.head(x)

    @torch.no_grad()
    def embed(self, x):
        x = self.backbone(x)
        x = torch.flatten(x, 1)
        z = self.head[1](x)
        z = F.relu(z, inplace=True)
        return z
