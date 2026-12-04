import torch
from torch import nn

from architectures.page import restore_page


def test_restore_page_preserves_edges_and_small_pages():
    for height, width in ((301, 517), (27, 105)):
        page = torch.linspace(0, 1, height * width).reshape(1, height, width)
        restored = restore_page(nn.Identity(), page, patch_size=128, batch_size=3)
        torch.testing.assert_close(restored, page)


def test_restore_page_uses_overlapping_tiles():
    page = torch.zeros(1, 200, 200)

    def restore_tile(batch):
        batch = torch.ones_like(batch)
        batch[:, :, 0] = 0
        batch[:, :, -1] = 0
        batch[:, :, :, 0] = 0
        batch[:, :, :, -1] = 0
        return batch

    restored = restore_page(restore_tile, page, patch_size=128)
    assert restored[0, 72, 100] > 0.99
