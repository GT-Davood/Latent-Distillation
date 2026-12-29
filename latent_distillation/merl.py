"""ECG encoder of MERL up to its 256-dimensional shared embedding.

Adapted from https://github.com/cheliu-computation/MERL-ICML2024 (MIT License, Copyright (c) 2024 Che Liu; see
LICENSE-MERL).
"""
import numpy as np
import torch
import torch.nn as nn

# PTB-XL and CSN store the leads as ... aVR, aVL, aVF ...; MERL was trained with aVF before aVL.
LEAD_ORDER = [0, 1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11]


class BasicBlock(nn.Module):
    def __init__(self, in_channels, channels, stride):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != channels:
            self.shortcut = nn.Sequential(nn.Conv1d(in_channels, channels, 1, stride=stride, bias=False),
                                          nn.BatchNorm1d(channels))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(out)) + self.shortcut(x))


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(12, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.layer1 = nn.Sequential(BasicBlock(64, 64, 1), BasicBlock(64, 64, 1))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128, 1))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256, 1))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512, 1))

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


class AttentionPool(nn.Module):
    def __init__(self, length=313, dim=256, heads=4):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.zeros(1, length + 1, dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.mhsa = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.c_proj = nn.Linear(dim, dim)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        # The class token receives its positional embedding twice, as in the released weights.
        cls = (self.cls_token + self.positional_embedding[:, :1]).expand(len(x), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.positional_embedding
        x, _ = self.mhsa(x[:, :1], x, x)
        return self.c_proj(x).squeeze(1)


class MERLEncoder(nn.Module):
    """(batch, 12, 5000) records at 500 Hz -> (batch, 256) embeddings."""

    def __init__(self):
        super().__init__()
        self.ecg_encoder = ResNet18()
        self.downconv = nn.Conv1d(512, 256, 1)
        self.att_pool_head = AttentionPool()

    def forward(self, x):
        return self.att_pool_head(self.downconv(self.ecg_encoder(x)))


def load_merl(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder = MERLEncoder()
    encoder.load_state_dict({k: v for k, v in state.items()
                             if k.startswith(("ecg_encoder.", "downconv.", "att_pool_head."))
                             and not k.startswith("ecg_encoder.linear.")})
    return encoder.eval().requires_grad_(False)


def merl_input(signal):
    """(12, 5000) record -> network input: min-max normalization over the whole record, then MERL's lead order."""
    low, high = signal.min(), signal.max()
    return ((signal - low) / (high - low + 1e-8)).astype(np.float32)[LEAD_ORDER]
