import numpy as np
import torch
from PIL import Image, ImageFilter
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from architectures.autoencoder import AutoEncoder
from datasets.dataset import SmartDocDataset

test = SmartDocDataset("test")
model = AutoEncoder()
model.load_state_dict(torch.load("checkpoints/ae.pt"))
model.eval()

scores = {"degradee": [], "median": [], "ae": []}

with torch.no_grad():
    for i in range(len(test)):
        abime, propre = test[i]
        a = abime[0].numpy()
        p = propre[0].numpy()

        img = Image.fromarray((a * 255).astype(np.uint8))
        median = np.array(img.filter(ImageFilter.MedianFilter(3))) / 255.0
        ae = model(abime.unsqueeze(0))[0, 0].numpy()

        for nom, sortie in [("degradee", a), ("median", median), ("ae", ae)]:
            scores[nom].append((psnr(p, sortie, data_range=1), ssim(p, sortie, data_range=1)))

for nom, liste in scores.items():
    m = np.mean(liste, axis=0)
    print(f"{nom:10s} PSNR = {m[0]:.2f} dB   SSIM = {m[1]:.3f}")