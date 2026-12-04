import pytest
import torch

from architectures.autoencoder import AutoEncoder


def test_autoencoder_shape():
    for latent_channels in (4, 16):
        ae = AutoEncoder(latent_channels=latent_channels)
        x = torch.rand((4, 1, 128, 128))
        assert ae(x).shape == x.shape
        assert ae.encode(x).shape == (4, latent_channels, 16, 16)


def test_autoencoder_any_multiple_of_factor():
    ae = AutoEncoder(
        channels=(16, 32, 64, 128),
        encoder_blocks=(1, 1, 1, 1),
        decoder_blocks=(1, 1, 1, 1),
    )
    x = torch.rand((1, 1, 96, 208))
    assert ae.factor == 16
    assert ae(x).shape == x.shape
    with pytest.raises(ValueError):
        ae(torch.rand((1, 1, 104, 104)))


def test_quantized_latent_is_integer_and_differentiable():
    ae = AutoEncoder(latent_channels=4, levels=15)
    x = torch.rand((2, 1, 64, 64))
    z = ae.encode(x)
    assert torch.equal(z, z.round()) and z.abs().max() <= 7
    ae(x).mean().backward()
    assert ae.encoder.projection.weight.grad.abs().sum() > 0


def test_patch_matches_full_image():
    # Fully convolutional and no global pooling: a region far from the borders is
    # restored the same way alone or inside a larger image.
    torch.manual_seed(0)
    ae = AutoEncoder().eval()
    for p in ae.parameters():
        p.data.normal_(0, 0.05)
    page = torch.rand((1, 1, 256, 256))
    with torch.no_grad():
        full = ae(page)[..., 64:192, 64:192]
        alone = ae(page[..., 64:192, 64:192])
    torch.testing.assert_close(full[..., 48:80, 48:80], alone[..., 48:80, 48:80])
