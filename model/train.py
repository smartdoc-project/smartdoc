# Train the restoration autoencoder on random crops of full pages. Run from model:
#   uv run --locked python train.py --data data/v3 --latent-channels 8 --name ae-c8
# Several GPUs or machines (e.g. two DGX Spark, one GPU each):
#   torchrun --nnodes 2 --nproc-per-node 1 --node-rank 0|1 --master-addr <ip of node 0> \
#       --master-port 29500 train.py --data data/v3 --name ae-c8
import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.nn.functional import l1_loss, max_pool2d
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from architectures.autoencoder import AutoEncoder
from datasets.document import DocumentDataset, PageDataset
from metrics import gradients, ssim

RUNS = Path(__file__).resolve().parent / "runs"


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def restoration_loss(
    prediction, target, ssim_weight=0.0, edge_weight=0.5, ink_weight=0.0
):
    # L1 rather than MSE (Zhao et al., arXiv 1511.08861): MSE converges to blank white
    # pages. The gradient term targets the edges of the characters, which L1/L2
    # regression tends to blur (DocDiff, arXiv 2305.03892). The (1 - SSIM) term of Zhao
    # et al. is optional: with weight 0.84 or 0.2 it made training diverge on our pages.
    # ink_weight > 0 gives more weight to the pixels around the characters: on a page
    # most pixels are blank paper, so plain L1 mostly rewards a clean background.
    weight = 1.0
    if ink_weight:
        ink = max_pool2d((target < 0.7).float(), 5, stride=1, padding=2)
        weight = 1 + ink_weight * ink
    loss = (1 - ssim_weight) * (weight * (prediction - target).abs()).mean()
    if ssim_weight:
        loss = loss + ssim_weight * (1 - ssim(prediction, target).mean())
    if edge_weight:
        for p, t in zip(gradients(prediction), gradients(target)):
            loss = loss + edge_weight * l1_loss(p, t) / 2
    return loss


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    # PSNR from the mean squared error of the whole set: the mean of per-patch PSNR
    # is dominated by blank patches restored exactly (infinite PSNR, capped at 100 dB).
    # Text PSNR uses the squared error around the ink only, also over the whole set.
    model.eval()
    sums = {key: 0.0 for key in ("mse", "ssim", "text_error", "text_pixels")}
    sums |= {f"input_{key}": 0.0 for key in sums}
    count = 0
    for noisy, clean in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        restored = model(noisy).float().clamp(0, 1)
        ink = max_pool2d((clean < 0.7).float(), 5, stride=1, padding=2)
        for prefix, image in (("", restored), ("input_", noisy)):
            error = (image - clean).pow(2)
            sums[prefix + "mse"] += error.flatten(1).mean(1).sum().item()
            sums[prefix + "ssim"] += ssim(image, clean).sum().item()
            sums[prefix + "text_error"] += (error * ink).sum().item()
            sums[prefix + "text_pixels"] += ink.sum().item()
        count += len(noisy)
    metrics = {}
    for prefix in ("", "input_"):
        metrics[prefix + "psnr"] = 10 * math.log10(count / sums[prefix + "mse"])
        metrics[prefix + "ssim"] = sums[prefix + "ssim"] / count
        metrics[prefix + "text_psnr"] = 10 * math.log10(sums[prefix + "text_pixels"] / sums[prefix + "text_error"])
    return metrics


def load_model(path: Path, device="cpu") -> AutoEncoder:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = AutoEncoder(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def save_samples(model, noisy, clean, path: Path):
    # Rows of (degraded | restored | clean) patches.
    with torch.no_grad():
        restored = model(noisy).float().clamp(0, 1)
    rows = torch.cat((noisy, restored, clean), dim=-1)[:, 0].cpu().numpy()
    Image.fromarray(np.uint8(np.concatenate(rows) * 255 + 0.5)).save(path)


@torch.no_grad()
def update_ema(ema, model, step, decay):
    # Exponential moving average of the weights, with a short warmup so that early
    # evaluations are not dominated by the random initialization.
    decay = min(decay, (1 + step) / (10 + step))
    for average, parameter in zip(ema.parameters(), model.parameters()):
        average.lerp_(parameter, 1 - decay)


def parameter_groups(model, weight_decay):
    # No weight decay on norms, biases and residual scales.
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        small = parameter.ndim <= 1 or name.endswith(("beta", "gamma"))
        (no_decay if small else decay).append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def main():
    parser = argparse.ArgumentParser(description="Train the SmartDoc autoencoder.")
    parser.add_argument("--data", type=Path, default=Path("data/v3"))
    parser.add_argument("--name", default="ae")
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--channels", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--encoder-blocks", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--decoder-blocks", type=int, nargs="+", default=[4, 2, 1])
    parser.add_argument(
        "--levels", type=int, help="Quantize the latent to this many levels (odd)"
    )
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32, help="Per process")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--ssim-weight", type=float, default=0.0)
    parser.add_argument("--edge-weight", type=float, default=0.5)
    parser.add_argument(
        "--ink-weight", type=float, default=0.0, help="Extra L1 weight near the ink"
    )
    parser.add_argument(
        "--fresh", type=float, default=0.5, help="Share of re-degraded crops"
    )
    parser.add_argument(
        "--identity", type=float, default=0.03, help="Share of clean -> clean crops"
    )
    parser.add_argument("--text-bias", type=float, default=0.8)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-patches", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="bfloat16 autocast (default on CUDA)",
    )
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--channels-last",
        action="store_true",
        help="NHWC memory format (faster on CUDA)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue from runs/NAME/last.pt"
    )
    args = parser.parse_args()

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl")
        else:
            device = torch.device("cpu")
            dist.init_process_group("gloo")
    else:
        device = pick_device(args.device)
    main_process = rank == 0
    amp = device.type == "cuda" if args.amp is None else args.amp
    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    run = RUNS / args.name
    if main_process:
        run.mkdir(parents=True, exist_ok=args.resume)
        (run / "args.json").write_text(json.dumps(vars(args), default=str, indent=2))

    model = AutoEncoder(
        latent_channels=args.latent_channels,
        channels=args.channels,
        encoder_blocks=args.encoder_blocks,
        decoder_blocks=args.decoder_blocks,
        levels=args.levels,
    ).to(device)
    memory_format = (
        torch.channels_last if args.channels_last else torch.contiguous_format
    )
    model = model.to(memory_format=memory_format)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        parameter_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.9)
    )

    def schedule(step):
        # Linear warmup, then cosine decay to min_lr (SGDR without restarts).
        if step < args.warmup:
            return (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        floor = args.min_lr / args.lr
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    step, best = 0, -math.inf
    if args.resume:
        checkpoint = torch.load(run / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["raw"])
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        step, best = checkpoint["step"], checkpoint["best"]

    train_set = PageDataset(
        "train",
        root=args.data,
        patch_size=args.patch_size,
        length=args.steps * args.batch_size,
        fresh=args.fresh,
        identity=args.identity,
        text_bias=args.text_bias,
        seed=args.seed * 1000 + rank,
    )
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=range(step * args.batch_size, len(train_set)),  # each index is a seed
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_set = DocumentDataset("val", root=args.data)
    val_indices = (
        np.linspace(0, len(val_set) - 1, min(args.eval_patches, len(val_set)))
        .astype(int)
        .tolist()
    )
    val_loader = DataLoader(
        torch.utils.data.Subset(val_set, val_indices), batch_size=32
    )
    sample_noisy, sample_clean = (
        torch.stack(t) for t in zip(*(val_set[i] for i in val_indices[1::64][:8]))
    )
    sample_noisy, sample_clean = sample_noisy.to(device), sample_clean.to(device)

    train_model = DistributedDataParallel(model) if distributed else model
    if args.compile:
        train_model = torch.compile(train_model)
    parameters = sum(p.numel() for p in model.parameters())
    if main_process:
        latent = (
            args.latent_channels,
            args.patch_size // model.factor,
            args.patch_size // model.factor,
        )
        print(
            f"Device: {device}, processes: {dist.get_world_size() if distributed else 1}, amp: {amp}"
        )
        print(
            f"Parameters: {parameters / 1e6:.2f}M, latent per {args.patch_size}px patch: {latent}"
        )

    model.train()
    started, seen = time.time(), 0
    for noisy, clean in loader:
        noisy = noisy.to(device, non_blocking=True, memory_format=memory_format)
        clean = clean.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            prediction = train_model(noisy)
        loss = restoration_loss(
            prediction.float(),
            clean,
            args.ssim_weight,
            args.edge_weight,
            args.ink_weight,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        update_ema(ema, model, step, args.ema)
        step += 1
        seen += len(noisy)

        if main_process and step % 100 == 0:
            rate = (
                seen
                * (dist.get_world_size() if distributed else 1)
                / (time.time() - started)
            )
            print(
                f"step {step} loss {loss.item():.4f} lr {scheduler.get_last_lr()[0]:.2e} {rate:.0f} patches/s",
                flush=True,
            )
        if step % args.eval_every == 0 or step == args.steps:
            if main_process:
                metrics = {
                    "step": step,
                    "loss": loss.item(),
                    **evaluate(ema, val_loader, device),
                }
                print(json.dumps(metrics), flush=True)
                with (run / "metrics.jsonl").open("a") as log:
                    print(json.dumps(metrics), file=log)
                save_samples(ema, sample_noisy, sample_clean, run / "samples.png")
                state = {
                    "config": model.config,
                    "model": ema.state_dict(),
                    "step": step,
                    "metrics": metrics,
                }
                if metrics["psnr"] > best:
                    best = metrics["psnr"]
                    torch.save(state, run / "best.pt")
                torch.save(
                    {
                        **state,
                        "raw": model.state_dict(),
                        "ema": ema.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "best": best,
                    },
                    run / "last.pt",
                )
            model.train()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
