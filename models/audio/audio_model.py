import torch
import torch.nn as nn


class MFM(nn.Module):
    def forward(self, x):
        out_channels = x.shape[1] // 2
        x1 = x[:, :out_channels, :, :]
        x2 = x[:, out_channels:, :, :]
        return torch.maximum(x1, x2)


class MFMBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels * 2,
            kernel_size=3, stride=1, padding=1
        )
        self.mfm = MFM()
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.bn(self.mfm(self.conv(x))))


class LCNN_LFCC(nn.Module):
    """Architecture reproduced from AUDIO_DEEPFAKE.ipynb."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            MFMBlock(1, 32),
            MFMBlock(32, 48),
            MFMBlock(48, 64),
            MFMBlock(64, 96),
        )
        self.global_pool = nn.AdaptiveAvgPool2d((3, 3))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96 * 3 * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        return self.classifier(self.global_pool(self.features(x)))
