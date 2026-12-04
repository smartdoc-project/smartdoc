# Building blocks shared by the encoder and the decoder (NAFNet, arXiv 2204.04676).
import torch
from torch import nn


class LayerNorm2d(nn.LayerNorm):
    # LayerNorm over channels at each pixel
    def forward(self, x):
        # (B, C, H, W) -> (B, H, W, C): the built-in kernel is ~2.5x faster on MPS.
        x = super().forward(x.permute(0, 2, 3, 1))
        return x.permute(0, 3, 1, 2).contiguous()


class SimpleGate(nn.Module):
    # Split channels in two halves and multiply them: replaces the activation function.
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    # Residual block: norm -> 1x1 -> depthwise 3x3 -> gate -> 1x1, then a gated 1x1 feed-forward.
    # The simplified channel attention of NAFNet is left out: its global pooling makes a
    # patch depend on the whole input, which breaks tiling and spatially local latents.
    def __init__(self, channels, expansion=2):
        super().__init__()
        hidden = channels * expansion
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.depthwise = nn.Conv2d(
            hidden, hidden, kernel_size=3, padding=1, groups=hidden
        )
        self.conv2 = nn.Conv2d(hidden // 2, channels, kernel_size=1)
        self.norm2 = LayerNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.conv4 = nn.Conv2d(hidden // 2, channels, kernel_size=1)
        self.gate = SimpleGate()
        # Residual scales start at zero so each block starts as the identity.
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        y = self.gate(self.depthwise(self.conv1(self.norm1(x))))
        x = x + self.beta * self.conv2(y)
        y = self.gate(self.conv3(self.norm2(x)))
        return x + self.gamma * self.conv4(y)
