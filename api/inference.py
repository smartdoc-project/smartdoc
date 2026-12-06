# Restore a full page with the exported ONNX model, using only numpy and onnxruntime.
# The API can use this module as is: it does not need PyTorch.
#   restorer = Restorer("models/smartdoc_ae.onnx")
#   restored = restorer.restore(np.asarray(image.convert("L")))  # (H, W) uint8
from pathlib import Path

import numpy as np
import onnxruntime as ort


class Restorer:
    # batch_size=1: measured in a 0.25 vCPU / 512 MiB container (Azure Container Apps),
    # one tile at a time is faster than 4 (27.7 s vs 35.8 s per A4 page) and peaks at
    # 218 MiB instead of 497 MiB.
    def __init__(self, path: str | Path, tile: int = 256, overlap: int = 32, batch_size: int = 1, threads: int = 0):
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.version = metadata.get("version", "unknown")
        self.factor = int(metadata.get("factor", 8))
        if tile % self.factor or not 0 <= overlap < tile or batch_size < 1:
            raise ValueError(f"Invalid tile={tile}, overlap={overlap}, batch_size={batch_size}")
        self.tile, self.overlap, self.batch_size = tile, overlap, batch_size
        # Overlapping tiles are blended with a Hann window, as in architectures/page.py.
        window = np.hanning(tile + 2)[1:-1].astype(np.float32)
        self.weight = np.maximum(np.outer(window, window), 0.001)

    def restore(self, page: np.ndarray) -> np.ndarray:
        # page: (H, W) uint8 grayscale. Returns the restored page, same shape and dtype.
        if page.ndim != 2 or page.dtype != np.uint8 or min(page.shape) < 1:
            raise ValueError(f"Expected a (H, W) uint8 page, got {page.shape} {page.dtype}")
        height, width = page.shape
        tile, stride = self.tile, self.tile - self.overlap
        pixels = np.pad(
            page.astype(np.float32) / 255,
            ((0, max(0, tile - height)), (0, max(0, tile - width))),
            constant_values=1,  # white paper
        )
        last_y, last_x = pixels.shape[0] - tile, pixels.shape[1] - tile
        positions = [(y, x) for y in [*range(0, last_y, stride), last_y] for x in [*range(0, last_x, stride), last_x]]
        result = np.zeros_like(pixels)
        total = np.zeros_like(pixels)
        for start in range(0, len(positions), self.batch_size):
            batch = positions[start : start + self.batch_size]
            tiles = np.stack([pixels[y : y + tile, x : x + tile] for y, x in batch])[:, None]
            restored = self.session.run(None, {"image": tiles})[0][:, 0]
            for (y, x), values in zip(batch, restored):
                result[y : y + tile, x : x + tile] += values * self.weight
                total[y : y + tile, x : x + tile] += self.weight
        restored = (result / total)[:height, :width]
        return np.uint8(np.clip(restored, 0, 1) * 255 + 0.5)
