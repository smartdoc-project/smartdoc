# Image quality measures on (B, 1, H, W) tensors in [0, 1].
import torch
from torch.nn.functional import conv2d, max_pool2d


def psnr(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Per-image PSNR in dB, shape (B,).
    mse = (prediction - target).pow(2).flatten(1).mean(1)
    return 10 * torch.log10(1 / mse.clamp_min(1e-10))


def text_psnr(
    prediction: torch.Tensor, target: torch.Tensor, threshold: float = 0.7
) -> torch.Tensor:
    # PSNR only around the ink of the clean image (dilated by 2 px), shape (B,). On a page
    # most pixels are blank paper: a model that erases the text still gets a high global
    # PSNR, but not a high text PSNR. Images without ink give NaN.
    mask = max_pool2d((target < threshold).float(), 5, stride=1, padding=2)
    error = ((prediction - target).pow(2) * mask).flatten(1).sum(1)
    mse = error / mask.flatten(1).sum(1)
    return 10 * torch.log10(1 / mse.clamp_min(1e-10))


def gaussian_window(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    return torch.outer(g, g)[None, None]  # (1, 1, size, size)


def ssim(
    prediction: torch.Tensor, target: torch.Tensor, size: int = 11
) -> torch.Tensor:
    # Per-image structural similarity (Wang et al. 2004), shape (B,).
    window = gaussian_window(size, device=prediction.device).to(prediction.dtype)
    c1, c2 = 0.01**2, 0.03**2
    mu_x = conv2d(prediction, window)
    mu_y = conv2d(target, window)
    var_x = conv2d(prediction * prediction, window) - mu_x**2
    var_y = conv2d(target * target, window) - mu_y**2
    cov = conv2d(prediction * target, window) - mu_x * mu_y
    value = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    )
    return value.flatten(1).mean(1)


def gradients(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Horizontal and vertical finite differences: the edges of the characters.
    return image[..., :, 1:] - image[..., :, :-1], image[..., 1:, :] - image[
        ..., :-1, :
    ]
