import numpy as np
import torch
from PIL import Image

from datasets.document import PageDataset
from datasets.generate import degrade, render_page


def test_page_dataset_crops(tmp_path):
    for split in ("train",):
        for side in ("clean", "noisy"):
            (tmp_path / split / side).mkdir(parents=True)
        for index in range(2):
            page, _ = render_page("invoice", index, np.random.default_rng(index))
            clean = np.asarray(page)[:600, :500]
            noisy, _ = degrade(clean, "office_scan", np.random.default_rng(index))
            Image.fromarray(clean).save(tmp_path / split / "clean" / f"p{index}.png")
            Image.fromarray(noisy).save(tmp_path / split / "noisy" / f"p{index}.png")
    dataset = PageDataset("train", root=tmp_path, patch_size=128, length=20)
    assert (tmp_path / "train" / "pages.npy").exists()
    for index in range(20):
        noisy, clean = dataset[index]
        assert noisy.shape == clean.shape == (1, 128, 128)
        assert 0 <= noisy.min() and clean.max() <= 1
    first, second = dataset[3], dataset[3]
    assert torch.equal(first[0], second[0])
