"""Temporal convolutional network (TCN) and the TCN with phenology features.

TemporalBlock and TCNClassifier are kept exactly as used for the paper, so the released weights load unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, d=1, dropout=0.1):
        super().__init__()
        pad = (k - 1) * d // 2                       # symmetric (non-causal) padding
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=pad, dilation=d)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=pad, dilation=d)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        out = self.dropout(F.relu(self.bn1(self.conv1(x))))
        out = self.dropout(F.relu(self.bn2(self.conv2(out))))
        res = x if self.downsample is None else self.downsample(x)
        return F.relu(out + res)


class TCNClassifier(nn.Module):
    """Four residual blocks, widths base x (1, 2, 4, 8), dilations 1, 2, 4, 8; average pooling; two-layer head."""

    def __init__(self, in_ch, n_classes, n_blocks=4, base_ch=64, dropout=0.1):
        super().__init__()
        layers, ch = [], in_ch
        for b in range(n_blocks):
            layers.append(TemporalBlock(ch, base_ch * (2 ** b), d=2 ** b, dropout=dropout))
            ch = base_ch * (2 ** b)
        self.tcn = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(ch, ch // 2), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(ch // 2, n_classes))

    def forward(self, x):                            # x: batch x channels x time
        return self.head(self.pool(self.tcn(x)))


class TCNPhenology(nn.Module):
    """TCN whose pooled temporal features are joined with hand-crafted phenology features before the head."""

    def __init__(self, in_ch, n_classes, n_hand, base_ch, dropout):
        super().__init__()
        self.t = TCNClassifier(in_ch=in_ch, n_classes=n_classes, n_blocks=4, base_ch=base_ch, dropout=dropout)
        ch = base_ch * 8
        self.head = nn.Sequential(nn.Linear(ch + n_hand, ch // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ch // 2, n_classes))

    def forward(self, x, h):
        return self.head(torch.cat([self.t.pool(self.t.tcn(x)).flatten(1), h], 1))
