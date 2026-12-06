# Evaluate a checkpoint on full test pages against naive baselines. Run from model:
#   uv run --locked python evaluate.py runs/ae-c8/best.pt --data data/v5
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from architectures.page import restore_page
from datasets.generate import IMAGE_SUFFIXES
from metrics import psnr, ssim, text_psnr
from train import load_model, pick_device


def load(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return torch.from_numpy(np.asarray(image.convert("L"), np.float32) / 255)[None]


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the autoencoder on full pages."
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/v5"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--pages", type=int, default=0, help="0 for all pages")
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--device")
    parser.add_argument(
        "--save",
        type=int,
        default=3,
        help="Restored pages written next to the checkpoint",
    )
    args = parser.parse_args()

    device = pick_device(args.device)
    model = load_model(args.checkpoint, device)
    names = sorted(p for p in (args.data / args.split / "clean").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if args.pages:
        names = names[: args.pages]
    manifest = {}
    manifest_path = args.data / args.split / "manifest.jsonl"
    if manifest_path.exists():
        for line in manifest_path.read_text().splitlines():
            record = json.loads(line)
            manifest[record["filename"]] = record["profile"]

    methods = ("degraded", "median", "autoencoder")
    rows, seconds = [], []
    for index, clean_path in enumerate(names):
        clean = load(clean_path)
        noisy = load(clean_path.parent.parent / "noisy" / clean_path.name)
        median = noisy.mul(255).round().byte().squeeze(0).numpy()
        median = torch.from_numpy(
            np.asarray(
                Image.fromarray(median).filter(ImageFilter.MedianFilter(3)), np.float32
            )
            / 255
        )[None]
        started = time.perf_counter()
        restored = (
            restore_page(model, noisy.to(device), args.patch_size, args.overlap)
            .cpu()
            .clamp(0, 1)
        )
        seconds.append(time.perf_counter() - started)
        row = {"page": clean_path.name, "profile": manifest.get(clean_path.name)}
        for method, image in zip(methods, (noisy, median, restored)):
            row[f"{method}_psnr"] = psnr(image[None], clean[None]).item()
            row[f"{method}_ssim"] = ssim(image[None], clean[None]).item()
            row[f"{method}_text_psnr"] = text_psnr(image[None], clean[None]).item()
        rows.append(row)
        if index < args.save:
            pair = torch.cat((noisy, restored), dim=-1)[0].numpy()
            Image.fromarray(np.uint8(pair * 255 + 0.5)).save(
                args.checkpoint.with_name(f"{args.data.name}_{args.split}_page_{index}.png")
            )

    config = model.config
    height, width = clean.shape[-2:]
    latent_values = (
        config["latent_channels"]
        * math.ceil(height / model.factor)
        * math.ceil(width / model.factor)
    )
    summary = {
        "checkpoint": str(args.checkpoint),
        "pages": len(rows),
        "parameters": sum(p.numel() for p in model.parameters()),
        "latent_values_per_page": latent_values,
        "values_per_pixel": latent_values / (height * width),
        "bits_per_pixel": latent_values * math.log2(config["levels"]) / (height * width)
        if config["levels"]
        else None,
        "seconds_per_page": float(np.median(seconds)),
        "device": str(device),
    }
    for key in rows[0]:
        if key.endswith(("_psnr", "_ssim")):
            summary[key] = float(np.nanmean([row[key] for row in rows]))
    profiles = sorted({row["profile"] for row in rows if row["profile"]})
    summary["by_profile"] = {
        profile: {
            key: float(np.mean([row[key] for row in rows if row["profile"] == profile]))
            for key in (
                "degraded_psnr",
                "median_psnr",
                "autoencoder_psnr",
                "degraded_text_psnr",
                "autoencoder_text_psnr",
                "autoencoder_ssim",
            )
        }
        for profile in profiles
    }
    print(json.dumps(summary, indent=2))
    output = args.checkpoint.with_name(f"evaluation_{args.data.name}_{args.split}.json")
    output.write_text(json.dumps({"summary": summary, "pages": rows}, indent=2))


if __name__ == "__main__":
    main()
