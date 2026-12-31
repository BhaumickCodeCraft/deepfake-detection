import timm
import torch.nn as nn


class Meso4(nn.Module):
    """Compact network after Afchar et al. (MesoNet, 2018)."""
    def __init__(self, num_classes=2):
        super().__init__()

        def block(i, o, k, pool):
            return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False),
                                 nn.ReLU(), nn.BatchNorm2d(o), nn.MaxPool2d(pool))

        self.features = nn.Sequential(block(3, 8, 3, 2), block(8, 8, 5, 2),
                                      block(8, 16, 5, 2), block(16, 16, 5, 4))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(16 * 8 * 8, 16),
                                        nn.LeakyReLU(0.1), nn.Dropout(0.5), nn.Linear(16, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


SIZES = {"xception": 299, "meso4": 256}


def build(name, pretrained=True):
    if name == "meso4":
        return Meso4()
    return timm.create_model("legacy_xception", pretrained=pretrained, num_classes=2, drop_rate=0.5)
