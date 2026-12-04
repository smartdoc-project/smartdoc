# Restore a full-resolution grayscale page with overlapping model inputs.
from collections.abc import Callable

import torch
from torch.nn.functional import pad


@torch.inference_mode()
def restore_page(
    predict: Callable[[torch.Tensor], torch.Tensor],
    page: torch.Tensor,
    patch_size: int,
    overlap: int = 32,
    batch_size: int = 16,
) -> torch.Tensor:
    if page.ndim != 3 or page.shape[0] != 1 or min(page.shape[-2:]) < 1:
        raise ValueError(f"Expected page shape (1, H, W), got {tuple(page.shape)}")
    if not 0 <= overlap < patch_size or batch_size < 1:
        raise ValueError(
            f"Invalid patch_size={patch_size}, overlap={overlap}, batch_size={batch_size}"
        )

    height, width = page.shape[-2:]
    padded = pad(
        page, (0, max(0, patch_size - width), 0, max(0, patch_size - height)), value=1
    )
    last_y = padded.shape[-2] - patch_size
    last_x = padded.shape[-1] - patch_size
    stride = patch_size - overlap
    ys = [*range(0, last_y, stride), last_y]
    xs = [*range(0, last_x, stride), last_x]
    tiles = [
        (slice(y, y + patch_size), slice(x, x + patch_size)) for y in ys for x in xs
    ]

    window = torch.hann_window(patch_size + 2, periodic=False, device=page.device)[1:-1]
    weight = torch.outer(window, window).clamp_min(0.001)
    result = torch.zeros_like(padded, dtype=torch.float32)
    total_weight = torch.zeros_like(result)
    for start in range(0, len(tiles), batch_size):
        regions = tiles[start : start + batch_size]
        batch = torch.stack([padded[:, y, x] for y, x in regions])  # (B, 1, H, W)
        restored = predict(batch)
        if restored.shape != batch.shape:
            raise ValueError(
                f"Expected restored batch of shape {batch.shape}, got {restored.shape}"
            )
        for tile, (y, x) in zip(restored, regions):
            result[:, y, x] += tile * weight
            total_weight[:, y, x] += weight
    return (result / total_weight)[:, :height, :width]
