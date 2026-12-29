"""Student network: ResNet1D-Wang with a class head and a latent head on its last hidden layer.

The backbone is adapted from https://github.com/helme/ecg_ptbxl_benchmarking (GPL-3.0 License).
"""
import torch
import torch.nn as nn

CROP = 250          # 2.5 s at 100 Hz
STRIDE = 125        # 1.25 s between inference windows
HIDDEN = 128


class ResidualBlock(nn.Module):
    def __init__(self, channels, stride):
        super().__init__()
        shortcut = None
        if stride > 1:
            shortcut = nn.Sequential(nn.Conv1d(channels, channels, 1, stride=stride, bias=False),
                                     nn.BatchNorm1d(channels))
        self.conv1 = nn.Conv1d(channels, channels, 5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.shortcut = shortcut

    def forward(self, x):
        residual = x if self.shortcut is None else self.shortcut(x)
        x = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(x)) + residual)


class ConcatPool(nn.Module):
    """Global max and average pooling, concatenated."""

    def forward(self, x):
        return torch.cat([x.amax(-1), x.mean(-1)], dim=1)


def init_weights(module):
    if isinstance(module, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class Student(nn.Module):
    def __init__(self, n_classes, n_targets, dropout, channels=128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(12, channels, 7, padding=3, bias=False), nn.BatchNorm1d(channels), nn.ReLU(),
            ResidualBlock(channels, stride=1),
            ResidualBlock(channels, stride=2),
            ResidualBlock(channels, stride=2),
            ConcatPool(),
            nn.BatchNorm1d(2 * channels), nn.Dropout(dropout / 2), nn.Linear(2 * channels, HIDDEN), nn.ReLU(),
            nn.BatchNorm1d(HIDDEN), nn.Dropout(dropout))
        self.class_head = nn.Linear(HIDDEN, n_classes)
        self.latent_head = nn.Linear(HIDDEN, n_targets)
        self.apply(init_weights)

    def forward(self, x):
        """Class logits and predicted latent targets of a batch of crops (batch, 12, time)."""
        h = self.body(x)
        return self.class_head(h), self.latent_head(h)


@torch.no_grad()
def predict(model, signals, device, batch_size=256):
    """Class probabilities of whole records (record, time, lead), averaged over the windows of each record."""
    model.eval()
    probs = []
    for start in range(0, len(signals), batch_size):
        x = torch.from_numpy(signals[start:start + batch_size]).to(device).transpose(1, 2)
        windows = x.unfold(-1, CROP, STRIDE).transpose(1, 2)            # (record, window, lead, time)
        n, w = windows.shape[:2]
        logits, _ = model(windows.reshape(n * w, 12, CROP))
        probs.append(torch.sigmoid(logits.double()).view(n, w, -1).mean(1).cpu())
    return torch.cat(probs).numpy()
