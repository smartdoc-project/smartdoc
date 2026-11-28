import glob
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from datasets.degradations import abimer

TAILLE = 128


class SmartDocDataset(Dataset):
    def __init__(self, split):
        self.split = split
        self.pages = sorted(glob.glob(f"data/{split}/clean/*.png"))
        self.par_ligne = 5   
        self.par_colonne = 7   
        self.par_page = self.par_ligne * self.par_colonne   

    def __len__(self):
        return len(self.pages) * self.par_page

    def __getitem__(self, idx):
        page = Image.open(self.pages[idx // self.par_page]).convert("L")
        k = idx % self.par_page
        x = (k % self.par_ligne) * TAILLE
        y = (k // self.par_ligne) * TAILLE
        propre = page.crop((x, y, x + TAILLE, y + TAILLE))

        if self.split != "train":
            np.random.seed(idx)
            random.seed(idx)
        abime = abimer(propre)

        abime = torch.from_numpy(np.array(abime) / 255.0).float().unsqueeze(0)
        propre = torch.from_numpy(np.array(propre) / 255.0).float().unsqueeze(0)
        return abime, propre