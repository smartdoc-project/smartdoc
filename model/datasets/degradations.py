import random

import numpy as np
from PIL import Image, ImageFilter


def abimer(page):
    page = page.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
    img = np.array(page) / 255.0
    img = 1 - (1 - img) * random.uniform(0.5, 0.9)
    img = img + np.random.normal(0, random.uniform(0.02, 0.1), img.shape)
    img = np.clip(img, 0, 1)
    return Image.fromarray((img * 255).astype(np.uint8))