import os

import torch
from torch.utils.data import DataLoader

from architectures.autoencoder import AutoEncoder
from datasets.dataset import SmartDocDataset

EPOCHS = 5
BATCH = 32
LR = 1e-3

torch.manual_seed(0)

train = DataLoader(SmartDocDataset("train"), batch_size=BATCH, shuffle=True)
val = DataLoader(SmartDocDataset("val"), batch_size=BATCH)

model = AutoEncoder()
optim = torch.optim.Adam(model.parameters(), lr=LR)
perte = torch.nn.MSELoss()
os.makedirs("checkpoints", exist_ok=True)
meilleure = float("inf")

for epoch in range(EPOCHS):
    model.train()
    for abime, propre in train:
        optim.zero_grad()
        loss = perte(model(abime), propre)
        loss.backward()
        optim.step()

    model.eval()
    total = 0.0
    with torch.no_grad():
        for abime, propre in val:
            total += perte(model(abime), propre).item()
    val_loss = total / len(val)
    print(f"epoch {epoch + 1} : val_loss = {val_loss:.4f}")

    if val_loss < meilleure:
        meilleure = val_loss
        torch.save(model.state_dict(), "checkpoints/ae.pt")

print("entraînement terminé, modèle dans checkpoints/ae.pt")