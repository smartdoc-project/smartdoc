import numpy as np
import torch

from architectures.autoencoder import AutoEncoder
from architectures.page import restore_page
from export import export
from inference import Restorer


def test_onnx_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    model = AutoEncoder(latent_channels=4, channels=(8, 16, 32), encoder_blocks=(1, 1, 1), decoder_blocks=(1, 1, 1))
    for parameter in model.parameters():  # zero-initialized residual scales would hide the blocks
        parameter.data.add_(torch.randn_like(parameter) * 0.05)
    path = tmp_path / "model.onnx"
    export(model.eval(), path, "9.9.9")
    restorer = Restorer(path, tile=64, overlap=16)
    assert restorer.version == "9.9.9" and restorer.factor == 8

    x = torch.rand(2, 1, 64, 96)
    with torch.no_grad():
        expected = model(x).numpy()
    np.testing.assert_allclose(restorer.session.run(None, {"image": x.numpy()})[0], expected, atol=1e-4)

    page = np.random.default_rng(0).integers(0, 256, (150, 110), dtype=np.uint8)
    expected = restore_page(model, torch.from_numpy(page.astype(np.float32) / 255)[None], 64, 16)
    expected = np.uint8(expected[0].clamp(0, 1).numpy() * 255 + 0.5)
    restored = restorer.restore(page)
    assert restored.shape == page.shape and restored.dtype == np.uint8
    assert np.abs(restored.astype(int) - expected).max() <= 1
