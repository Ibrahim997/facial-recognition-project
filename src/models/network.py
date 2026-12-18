import torch
from torch import nn
from torch.nn import functional as F


def conv(cin, cout, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class MixedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = conv(64, 24, 1)
        self.context = nn.Sequential(conv(64, 32, 1), conv(32, 48))
        self.smooth = nn.Sequential(nn.AvgPool2d(3, 1, 1), conv(64, 24, 1))

    def forward(self, x):
        return torch.cat((self.local(x), self.context(x), self.smooth(x)), dim=1)


class FaceEncoder(nn.Module):
    def __init__(self, dim=128, dropout=0.1):
        super().__init__()
        self.features = nn.Sequential(
            conv(3, 16, 5, 2),
            conv(16, 24),
            nn.MaxPool2d(2),
            conv(24, 32),
            conv(32, 48),
            nn.MaxPool2d(2),
            conv(48, 64),
            MixedBlock(),
            conv(96, 64, 1),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 * 5 * 5, dim, bias=False),
            nn.BatchNorm1d(dim, affine=False),
        )

        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            elif isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)

    def forward(self, x):
        return F.normalize(self.head(self.features(x)), p=2, dim=1)


def pixels(x, scale=127.5):
    x = x.float().permute(0, 3, 1, 2) / scale - 1
    std, mean = torch.std_mean(x, dim=(1, 2, 3), keepdim=True, unbiased=False)
    return (x - mean) / std.clamp_min(0.1)


@torch.inference_mode()
def embed(model, x):
    model.eval()
    device = next(model.parameters()).device
    return torch.cat([model(b.to(device)).cpu() for b in x.split(128)]).numpy()
