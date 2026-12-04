from torch import nn

from architectures.blocks import NAFBlock


class Decoder(nn.Module):
    # Mirror of the encoder: spatial latent -> (B, out_channels, H, W).
    def __init__(
        self,
        out_channels=1,
        in_channels=(128, 64, 32),
        blocks=(4, 2, 1),
        latent_channels=8,
    ):
        super().__init__()
        self.projection = nn.Conv2d(
            latent_channels, in_channels[0], kernel_size=3, padding=1
        )
        self.target_channels = in_channels[1:] + (out_channels,)
        self.stages = nn.ModuleList()
        for channels, target, count in zip(in_channels, self.target_channels, blocks):
            layers = [NAFBlock(channels) for _ in range(count)]
            # Sub-pixel upsampling (conv to 4x channels then PixelShuffle) avoids the
            # checkerboard artifacts of ConvTranspose2d (arXiv 1609.05158).
            layers += [
                nn.Conv2d(
                    channels,
                    target * 4,
                    kernel_size=3 if target == out_channels else 1,
                    padding="same",
                ),
                nn.PixelShuffle(2),
            ]
            self.stages.append(nn.Sequential(*layers))

    def forward(self, z):
        z = self.projection(z)  # (B,latent_channels,16,16) -> (B,128,16,16)
        for stage in self.stages:
            z = stage(z)  # ... -> (B,1,128,128)
        # Clip to [0, 1] but let the gradient through unchanged (straight-through).
        # A sigmoid only reaches the white background (1.0) with huge logits: it then
        # saturates, the gradient vanishes and training gets stuck on blank pages.
        return z + (z.clamp(0, 1) - z).detach()
