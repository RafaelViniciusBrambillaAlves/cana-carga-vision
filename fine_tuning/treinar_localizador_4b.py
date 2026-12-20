"""Treina a localização da carroceria e incorpora o melhor classificador espacial."""

import argparse
import json
from time import perf_counter
from datetime import datetime
from html import escape
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from localizar_carroceria import marcar_grade, imagem_html
from treinar_4b_qlora import PASTA, carregar_fotos
from treinar_espacial_4b import (
    ClassificadorEspacial, checkpoint_visual, carregar_visao,
    extrair_mapa, extrair_foto, prever, metricas,
)

MODELO = PASTA.parent / "pesos_4b"
ESPACIAL = PASTA / "execucoes_espaciais_4b/20261218-225707-889033/classificador.pt"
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


def aumentar(mapas, cantos):
    n = mapas.shape[0]
    escala = .85 + .30 * torch.rand(n, 1, 1, device=mapas.device)
    alvos = (cantos - .5) * escala + .5
    deslocamento = (torch.rand(n, 2, device=mapas.device) - .5) * .20
    minimo = -alvos.amin(dim=1)
    maximo = 1 - alvos.amax(dim=1)
    deslocamento = torch.maximum(torch.minimum(deslocamento, maximo), minimo)
    theta = mapas.new_zeros((n, 2, 3))
    theta[:, 0, 0] = theta[:, 1, 1] = 1 / escala[:, 0, 0]
    theta[:, :, 2] = -2 * deslocamento / escala[:, 0]
    grade = F.affine_grid(theta, mapas.shape, align_corners=False)
    transformados = F.grid_sample(
        mapas, grade, padding_mode="border", align_corners=False,
    )
    return transformados, alvos + deslocamento[:, None, :]


def perda_localizador(modelo, logits, cantos):
    posicoes = modelo.grade.reshape(2, -1).T
    distancia = (posicoes[None, None] - cantos[:, :, None]).square().sum(-1)
    alvo = torch.exp(-distancia / (2 * .025 ** 2))
    alvo = alvo / alvo.sum(-1, keepdim=True)
    perda_mapa = -(alvo * logits.flatten(2).log_softmax(-1)).sum(-1).mean()
    coordenadas = modelo.coordenadas(logits)
    perda_pontos = F.smooth_l1_loss(coordenadas, cantos, beta=.03)
    return perda_mapa + 20 * perda_pontos


def treinar_localizador(modelo, mapas, cantos, epocas, dispositivo):
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=5e-4, weight_decay=1e-3)
    perdas = []
    for epoca in range(epocas):
        modelo.train()
        soma = 0
        for indices in torch.randperm(len(mapas)).split(4):
            lote = torch.stack([mapas[i] for i in indices]).to(dispositivo, dtype=torch.float32)
            alvos = cantos[indices].to(dispositivo)
            lote, alvos = aumentar(lote, alvos)
            perda = perda_localizador(modelo, modelo(lote), alvos)
            otimizador.zero_grad(set_to_none=True)
            perda.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0, error_if_nonfinite=True)
            otimizador.step()
            soma += perda.item() * len(indices)
        perdas.append(soma / len(mapas))
        print(f"Época {epoca + 1}/{epocas} | perda {perdas[-1]:.4f}", flush=True)
    return perdas


def contorno_valido(cantos):
    return (cantos.shape == (4, 2) and np.isfinite(cantos).all()
            and np.all((cantos >= 0) & (cantos <= 1))
            and cv2.isContourConvex(cantos) and cv2.contourArea(cantos) > .01)


@torch.no_grad()
def prever_foto(encoder, processador, localizador, espacial, foto, dispositivo, tempos=None):
    if tempos is not None:
        torch.cuda.synchronize(dispositivo)
        inicio = perf_counter()
    with Image.open(foto) as arquivo:
        original = arquivo.convert("RGB")
    mapa = extrair_mapa(encoder, processador, original, dispositivo)
    logits = localizador(mapa_localizador(mapa))
    cantos = localizador.coordenadas(logits)[0].cpu().numpy().astype(np.float32)
    valido = contorno_valido(cantos)
    if tempos is not None:
        torch.cuda.synchronize(dispositivo)
        fim_localizacao = perf_counter()
        tempos["localizacao_s"] = fim_localizacao - inicio
    if not valido:
        return cantos, None, None
    atributos = extrair_foto(encoder, processador, foto, cantos, dispositivo, mapa)
    classes, alturas = prever(espacial, atributos, dispositivo)
    if tempos is not None:
        torch.cuda.synchronize(dispositivo)
        tempos["espacial_s"] = perf_counter() - fim_localizacao
    return cantos, classes, alturas


def carregar_modelo_final(arquivo, dispositivo):
    salvo = torch.load(arquivo, map_location="cpu", weights_only=True)
    config, arquivos = checkpoint_visual(MODELO)
    encoder, processador = carregar_visao(MODELO, config, arquivos, dispositivo)
    espacial_salvo = salvo["espacial"]
    processador.size = {**processador.size, "longest_edge": espacial_salvo["max_pixels"]}
    localizador = LocalizadorCarroceria(salvo["dimensao_localizador"]).to(dispositivo)
    localizador.load_state_dict(salvo["localizador"])
    espacial = ClassificadorEspacial(espacial_salvo["dimensao"]).to(dispositivo)
    espacial.load_state_dict(espacial_salvo["estado"])
    return encoder, processador, localizador.eval(), espacial.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epocas", type=int, default=80)
    args = parser.parse_args()
    if args.epocas < 1:
        parser.error("Use pelo menos uma época.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("O encoder requer CUDA com bfloat16.")
    dispositivo = torch.device("cuda")
    torch.manual_seed(42)

    treino, teste = carregar_fotos(PASTA.parent / "imgs_parciais", com_faixas=True)
    espacial_salvo = torch.load(ESPACIAL, map_location="cpu", weights_only=True)
    config, arquivos = checkpoint_visual(MODELO)
    encoder, processador = carregar_visao(MODELO, config, arquivos, dispositivo)
    processador.size = {**processador.size, "longest_edge": espacial_salvo["max_pixels"]}
    mapas = []
    cantos_treino = []
    for foto, cantos, _, _, _ in treino:
        print(f"Extraindo mapa visual: {foto.name}", flush=True)
        with Image.open(foto) as arquivo:
            mapa = extrair_mapa(encoder, processador, arquivo.convert("RGB"), dispositivo)
        mapas.append(mapa_localizador(mapa)[0].cpu().half())
        cantos_treino.append(cantos)

    dimensao = mapas[0].shape[0]
    localizador = LocalizadorCarroceria(dimensao).to(dispositivo)
    perdas = treinar_localizador(
        localizador, mapas, torch.from_numpy(np.stack(cantos_treino)),
        args.epocas, dispositivo,
    )
    localizador.eval()
    espacial = ClassificadorEspacial(espacial_salvo["dimensao"]).to(dispositivo)
    espacial.load_state_dict(espacial_salvo["estado"])
    espacial.eval()

    saida = PASTA / "execucoes_localizador_4b" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    saida.mkdir(parents=True, exist_ok=False)
    torch.save({
        "localizador": localizador.state_dict(),
        "dimensao_localizador": dimensao,
        "espacial": espacial_salvo,
        "epocas": args.epocas,
    }, saida / "modelo_final.pt")

    revisao, artigos, erros, ious = [], [], [], []
    for foto, cantos, classes, alturas, faixas in teste:
        print(f"Avaliando localização e carga: {foto.name}", flush=True)
        previstos, classes_previstas, valores = prever_foto(
            encoder, processador, localizador, espacial, foto, dispositivo,
        )
        imagem = cv2.imread(str(foto))
        h, w = imagem.shape[:2]
        erro = float(np.linalg.norm(
            (cantos - previstos) * np.array([w - 1, h - 1]), axis=1,
        ).mean())
        erros.append(erro)
        valido = classes_previstas is not None
        iou = 0.0
        if valido:
            intersecao, _ = cv2.intersectConvexConvex(cantos, previstos)
            uniao = cv2.contourArea(cantos) + cv2.contourArea(previstos) - intersecao
            iou = float(intersecao / uniao) if uniao > 0 else 0.0
        ious.append(iou)
        revisao.append({
            "nome": foto.name, "cantos_anotados": cantos.tolist(),
            "cantos_previstos": previstos.tolist(), "contorno_valido": valido,
            "erro_cantos_px": erro, "iou_contorno": iou,
            "anotacao": alturas, "faixas": faixas, "classes_anotadas": classes,
            "classes_previstas": classes_previstas if valido else [None] * 144,
            "previsto": valores if valido else [None] * 144,
        })
        referencia = imagem_html(marcar_grade(imagem, cantos))
        estimada = imagem_html(marcar_grade(imagem, previstos) if valido else imagem)
        artigos.append(
            f'<article><h2>{escape(foto.name)} · erro médio {erro:.1f} px · IoU {iou:.1%}</h2>'
            f'<div><figure><figcaption>Contorno anotado</figcaption><img src="{referencia}"></figure>'
            f'<figure><figcaption>Contorno previsto</figcaption><img src="{estimada}"></figure></div></article>'
        )

    resumo = {
        "localizacao": {
            "erro_medio_cantos_px": float(np.mean(erros)),
            "iou_medio": float(np.mean(ious)),
            "contornos_validos": sum(item["contorno_valido"] for item in revisao),
            "total_fotos": len(revisao),
        },
        "espacial_com_localizacao": metricas(revisao, "classes_previstas", "previsto"),
        "perdas_treino": perdas,
    }
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")
    (saida / "avaliacao.json").write_text(json.dumps(revisao, indent=2), encoding="utf-8")
    (saida / "localizacao.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Localizador espacial 4B</title>'
        '<style>body{background:#eff2ea;font:16px system-ui;padding:20px}'
        'article div{display:grid;grid-template-columns:1fr 1fr;gap:12px}'
        'figure{margin:0}img{width:100%}</style><h1>Localização nas nove fotos de teste</h1>'
        + "".join(artigos), encoding="utf-8",
    )
    print(json.dumps(resumo["localizacao"], indent=2))
    print(json.dumps(resumo["espacial_com_localizacao"], indent=2))
    print(f"Modelo final: {saida / 'modelo_final.pt'}", flush=True)
    print(f"Diagnóstico: {saida / 'localizacao.html'}", flush=True)


if __name__ == "__main__":
    main()
