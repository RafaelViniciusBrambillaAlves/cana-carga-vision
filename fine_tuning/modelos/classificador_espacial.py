"""Rede neural para classificação espacial da carga."""

import torch
from torch import nn


class ClassificadorEspacial(nn.Module):
    def __init__(self, dimensao):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(dimensao, 48, 1), nn.GroupNorm(8, 48), nn.GELU(),
        )
        self.contexto = nn.Sequential(
            nn.Linear(dimensao, 48), nn.LayerNorm(48), nn.GELU(),
        )
        self.rede = nn.Sequential(
            nn.Conv2d(96, 64, 3, padding=1), nn.GroupNorm(8, 64),
            nn.GELU(), nn.Dropout2d(0.10),
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 5, 1),
        )

    def forward(self, local, contexto):
        local = self.local(local)
        global_ = self.contexto(contexto)[:, :, None, None].expand(-1, -1, 6, 24)
        saida = self.rede(torch.cat((local, global_), dim=1))
        return saida[:, :3], saida[:, 3], saida[:, 4].sigmoid()
