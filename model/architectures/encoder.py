from torch import nn

from architectures.blocks import NAFBlock


class Encoder(nn.Module):
    # Fully convolutional: (B, 1, H, W) -> spatial latent (B, latent_channels, H/f, W/f)
    # with f = 2 ** len(out_channels). Each latent vector only describes its own region
    # of the page, so any image size that is a multiple of f can be encoded.
    def __init__(
        self,
        in_channels=1,
        out_channels=(32, 64, 128),
        blocks=(1, 2, 4),
        latent_channels=8,
    ):
        super().__init__()
        # PixelUnshuffle moves 2x2 pixels to channels: halves the resolution without losing information.
        self.stem = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(in_channels * 4, out_channels[0], kernel_size=3, padding=1),
        )
        self.stages = nn.ModuleList()
        for index, (channels, count) in enumerate(zip(out_channels, blocks)):
            layers = [NAFBlock(channels) for _ in range(count)]
            if index + 1 < len(out_channels):
                # Strided 2x2 convolution: learned downsampling.
                layers.append(
                    nn.Conv2d(
                        channels, out_channels[index + 1], kernel_size=2, stride=2
                    )
                )
            self.stages.append(nn.Sequential(*layers))
        self.projection = nn.Conv2d(out_channels[-1], latent_channels, kernel_size=1)

    def forward(self, x):
        x = self.stem(x)  # (B,1,128,128) -> (B,32,64,64)
        for stage in self.stages:
            x = stage(x)  # ... -> (B,128,16,16)
        return self.projection(x)  # (B,128,16,16) -> (B,latent_channels,16,16)
