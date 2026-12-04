# Export a checkpoint to ONNX and check that ONNX Runtime matches PyTorch. Run from model:
#   uv run --locked python export.py runs/ae-c8/best.pt --version 1.0.0
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from PIL import Image

from architectures.page import restore_page
from inference import Restorer
from train import load_model


def export(model, output: Path, version: str):
    # Dynamic batch, height and width; height and width are multiples of the
    # downsampling factor of the model.
    model = model.eval().cpu()
    example = torch.rand(2, 1, 2 * model.factor * 4, 3 * model.factor * 4)
    dims = {
        0: torch.export.Dim("batch", min=1, max=64),
        2: model.factor * torch.export.Dim("rows", min=1, max=1024),
        3: model.factor * torch.export.Dim("columns", min=1, max=1024),
    }
    program = torch.onnx.export(
        model,
        (example,),
        input_names=["image"],
        output_names=["restored"],
        dynamic_shapes=({**dims},),
        dynamo=True,
        external_data=False,
    )
    program.save(str(output))
    proto = onnx.load(str(output))
    metadata = {
        "version": version,
        "factor": str(model.factor),
        "config": json.dumps(model.config),
        "input": "image: (B, 1, H, W) float32 grayscale in [0, 1], H and W multiples of factor",
        "output": "restored: (B, 1, H, W) float32 in [0, 1]",
    }
    for key, value in metadata.items():
        proto.metadata_props.add(key=key, value=value)
    onnx.checker.check_model(proto)
    onnx.save(proto, str(output))


def main():
    parser = argparse.ArgumentParser(description="Export the autoencoder to ONNX.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("../api/models/smartdoc_ae.onnx"))
    parser.add_argument("--version", default="1.0.0", help="Semantic version stored in the ONNX metadata")
    parser.add_argument("--page", type=Path, help="Page used to compare full-page restoration")
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(model, args.output, args.version)

    # Same output as PyTorch on random tiles of several sizes...
    restorer = Restorer(args.output)
    errors, page_error = [], 0
    for shape in ((1, 1, 256, 256), (3, 1, 128, 384)):
        x = torch.rand(shape)
        with torch.no_grad():
            expected = model(x).numpy()
        actual = restorer.session.run(None, {"image": x.numpy()})[0]
        errors.append(float(np.abs(actual - expected).max()))
    # ... and on a whole page, tiled the same way.
    if args.page:
        with Image.open(args.page) as image:
            page = np.asarray(image.convert("L"))
        expected = restore_page(model, torch.from_numpy(page.astype(np.float32) / 255)[None], 256)
        expected = np.uint8(expected[0].clamp(0, 1).numpy() * 255 + 0.5)
        page_error = int(np.abs(restorer.restore(page).astype(int) - expected).max())
    size = args.output.stat().st_size / 1e6
    report = {"output": str(args.output), "version": args.version, "megabytes": round(size, 2)}
    report["tile_max_error"] = max(errors)
    if args.page:
        report["page_max_error_levels"] = page_error  # out of 255, rounding only
    print(json.dumps(report))
    if max(errors) > 1e-4 or (args.page and page_error > 1):
        raise SystemExit(f"ONNX Runtime differs from PyTorch: {report}")


if __name__ == "__main__":
    main()
