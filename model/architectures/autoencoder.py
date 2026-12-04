import torch
from torch import nn

from architectures.decoder import Decoder
from architectures.encoder import Encoder


class AutoEncoder(nn.Module):
    # Nothing bypasses the latent: the decoder only sees z, so storing z is enough to
    # rebuild the page (compression extension). Latent size per image:
    # latent_channels * (H / factor) * (W / factor) values, factor = 2 ** len(channels).
    def __init__(
        self,
        latent_channels=8,
        channels=(32, 64, 128),
        encoder_blocks=(1, 2, 4),
        decoder_blocks=(4, 2, 1),
        levels=None,
    ):
        super().__init__()
        if levels is not None and (levels < 3 or levels % 2 == 0):
            raise ValueError(f"levels must be an odd integer >= 3, got {levels}")
        self.config = {
            "latent_channels": latent_channels,
            "channels": tuple(channels),
            "encoder_blocks": tuple(encoder_blocks),
            "decoder_blocks": tuple(decoder_blocks),
            "levels": levels,
        }
        self.factor = 2 ** len(channels)
        self.levels = levels
        self.encoder = Encoder(
            out_channels=tuple(channels),
            blocks=tuple(encoder_blocks),
            latent_channels=latent_channels,
        )
        self.decoder = Decoder(
            in_channels=tuple(channels)[::-1],
            blocks=tuple(decoder_blocks),
            latent_channels=latent_channels,
        )
        for module in self.modules():
            # Variance-preserving init. The default PyTorch init shrinks the signal ~3x
            # per convolution: through ~10 convolutions the input barely reaches the
            # decoder at the start of training.
            if isinstance(module, nn.Conv2d) and module.groups == 1:
                nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
                nn.init.zeros_(module.bias)

    def encode(self, x):
        if x.shape[-1] % self.factor or x.shape[-2] % self.factor:
            raise ValueError(
                f"Image size must be a multiple of {self.factor}, got {tuple(x.shape[-2:])}"
            )
        # Work on ink density (paper = 0, ink = 1) rather than brightness: the blank
        # paper, most of a page, becomes a zero signal and the network spends its
        # capacity on the characters. Much faster to train than on raw pixels.
        z = self.encoder(1 - x)
        if self.levels is None:
            return z
        # Finite scalar quantization (arXiv 2309.15505): bound each value to
        # [-(L-1)/2, (L-1)/2] and round it. The straight-through estimator copies the
        # gradient through the rounding. The latent is then a grid of small integers.
        half = (self.levels - 1) / 2
        z = torch.tanh(z) * half
        return z + (torch.round(z) - z).detach()

    def decode(self, z):
        if self.levels is not None:
            z = z / ((self.levels - 1) / 2)
        return 1 - self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        y = self.decode(z)
        return y
