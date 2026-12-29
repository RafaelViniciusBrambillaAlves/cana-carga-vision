"""Rede neural para localização dos quatro cantos da carroceria."""

import torch
from torch import nn
from torch.nn import functional as F

GRADE = (28, 48)


class LocalizadorCarroceria(nn.Module):
    def __init__(self, dimensao):
        super().__init__()
        y, x = torch.meshgrid(
            (torch.arange(GRADE[0]) + .5) / GRADE[0],
            (torch.arange(GRADE[1]) + .5) / GRADE[1],
            indexing="ij",
        )
        self.register_buffer("grade", torch.stack((x, y))[None], persistent=False)
        self.projecao = nn.Sequential(
            nn.Conv2d(dimensao, 48, 1), nn.GroupNorm(8, 48), nn.GELU(),
        )
        self.rede = nn.Sequential(
            nn.Conv2d(50, 64, 3, padding=1), nn.GroupNorm(8, 64),
            nn.GELU(), nn.Dropout2d(.1),
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64),
            nn.GELU(), nn.Conv2d(64, 4, 1),
        )

    def forward(self, mapa):
        local = self.projecao(mapa)
        grade = self.grade.expand(mapa.shape[0], -1, -1, -1)
        return self.rede(torch.cat((local, grade), dim=1))

    def coordenadas(self, logits):
        probabilidades = logits.flatten(2).softmax(-1)
        return probabilidades @ self.grade.reshape(2, -1).T


def mapa_localizador(mapa):
    mapa = F.interpolate(mapa, size=GRADE, mode="bilinear", align_corners=False)
    return F.normalize(mapa, dim=1) * mapa.shape[1] ** .5
