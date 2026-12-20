"""Localiza o quadrilátero da carroceria nas imagens da câmera 83."""

import base64
from datetime import datetime
from html import escape
from pathlib import Path

import cv2
import numpy as np

PASTA = Path(__file__).resolve().parent
LARGURA, ALTURA = 1280, 720


def mapas_bordas(imagem):
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    cinza = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cinza)
    gx = cv2.Sobel(cinza, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(cinza, cv2.CV_32F, 0, 1, ksize=3)
    mapas = []
    for gradiente in (np.abs(gy + .22 * gx), np.abs(gx - .20 * gy)):
        intensidade = np.minimum(gradiente / 180, 1)
        mapas.append(cv2.GaussianBlur(intensidade, (0, 0), 1.2))
    return mapas


def linhas_longas(mapa, minimo, maximo):
    xs = np.arange(450, 1051, 3)
    alturas = np.arange(minimo, maximo + 1)
    candidatas = []
    for inclinacao in np.linspace(-.30, -.14, 33):
        ys = np.rint(alturas[:, None] + inclinacao * (xs - 700)).astype(int)
        notas = mapa[ys, xs].mean(axis=1)
        candidatas.extend(
            (float(nota), inclinacao, altura - inclinacao * 700)
            for nota, altura in zip(notas, alturas)
        )
    return sorted(candidatas, reverse=True)[:150]


def selecionar_laterais(mapa):
    superiores = linhas_longas(mapa, 245, 350)
    inferiores = linhas_longas(mapa, 420, 535)
    melhor = None
    for a, m1, b1 in superiores:
        for b, m2, b2 in inferiores:
            distancia = (m2 - m1) * 700 + b2 - b1
            if not 145 <= distancia <= 205 or abs(m1 - m2) > .07:
                continue
            nota = a + 1.2 * b - abs(distancia - 175) * .003
            if melhor is None or nota > melhor[0]:
                melhor = (nota, (m1, b1), (m2, b2))
    if melhor is None:
        raise ValueError("Laterais longitudinais incompatíveis.")
    return melhor[1:]


def intersecao(lateral, extremidade):
    m, b = lateral
    k, c = extremidade
    x = (k * b + c) / (1 - k * m)
    return np.array([x, m * x + b])


def linhas_curtas(mapa, superior, inferior, minimo, maximo):
    candidatas = []
    proporcoes = np.linspace(.06, .94, 60)
    for inclinacao in np.linspace(.10, .35, 26):
        for x in range(minimo, maximo + 1, 2):
            linha = (inclinacao, x - inclinacao * 450)
            a = intersecao(superior, linha)
            b = intersecao(inferior, linha)
            pontos = np.rint(a + proporcoes[:, None] * (b - a)).astype(int)
            if (np.any(pontos < 0) or np.any(pontos[:, 0] >= LARGURA)
                    or np.any(pontos[:, 1] >= ALTURA)):
                continue
            nota = float(mapa[pontos[:, 1], pontos[:, 0]].mean())
            candidatas.append((nota, a, b))
    return sorted(candidatas, key=lambda item: item[0], reverse=True)[:150]


def localizar_contorno(imagem):
    redimensionada = cv2.resize(imagem, (LARGURA, ALTURA))
    longas, curtas = mapas_bordas(redimensionada)
    superior, inferior = selecionar_laterais(longas)
    esquerdas = linhas_curtas(curtas, superior, inferior, 265, 445)
    direitas = linhas_curtas(curtas, superior, inferior, 1090, 1300)
    melhor = None
    for a, se, ie in esquerdas:
        for b, sd, id_ in direitas:
            comprimento = sd[0] - se[0]
            if not 750 <= comprimento <= 880:
                continue
            nota = a + b - abs(comprimento - 815) * .002
            if melhor is None or nota > melhor[0]:
                melhor = nota, np.array([se, sd, id_, ie], dtype=np.float32)
    if melhor is None:
        raise ValueError("Extremidades da carroceria não identificadas.")
    cantos = melhor[1] / np.array([LARGURA - 1, ALTURA - 1], dtype=np.float32)
    if not np.all((cantos >= 0) & (cantos <= 1)) or not cv2.isContourConvex(cantos):
        raise ValueError("Contorno fora da imagem ou inválido.")
    return cantos


def marcar_grade(imagem, cantos, mostrar_grade=True):
    h, w = imagem.shape[:2]
    destino = cantos * np.array([w - 1, h - 1], dtype=np.float32)
    marcada = imagem.copy()
    if mostrar_grade:
        origem = np.array([[0, 0], [24, 0], [24, 6], [0, 6]], dtype=np.float32)
        matriz = cv2.getPerspectiveTransform(origem, destino)
        linhas = [(x, 0, x, 6) for x in range(25)] + [(0, y, 24, y) for y in range(7)]
        pontos = np.array(linhas, dtype=np.float32).reshape(-1, 1, 2)
        linhas = cv2.perspectiveTransform(pontos, matriz).reshape(-1, 2, 2)
        for a, b in np.rint(linhas).astype(int):
            cv2.line(marcada, tuple(a), tuple(b), (255, 154, 39), 1)
    vertices = np.rint(destino).astype(np.int32)
    cv2.polylines(marcada, [vertices], True, (0, 255, 255), 3)
    for indice, (x, y) in enumerate(vertices, 1):
        cv2.circle(marcada, (x, y), 9, (0, 0, 0), -1)
        cv2.circle(marcada, (x, y), 7, (0, 255, 255), -1)
        cv2.putText(marcada, str(indice), (x + 12, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4)
        cv2.putText(marcada, str(indice), (x + 12, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
    return marcada


def imagem_html(imagem):
    ok, jpeg = cv2.imencode(".jpg", imagem, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Não foi possível gerar a imagem.")
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def main():
    fotos = sorted((PASTA.parent / "novas_imagens").glob("*.png"))
    artigos = []
    for foto in fotos:
        imagem = cv2.imread(str(foto))
        if imagem is None:
            print(f"Erro de leitura: {foto.name}", flush=True)
            continue
        try:
            cantos = localizar_contorno(imagem)
            print(f"{foto.name}: {cantos.round(4).tolist()}", flush=True)
            marcada = marcar_grade(imagem, cantos)
        except ValueError as erro:
            print(f"{foto.name}: {erro}", flush=True)
            marcada = imagem
        artigos.append(
            f"<article><h2>{escape(foto.name)}</h2>"
            f'<img src="{imagem_html(imagem)}">'
            f'<img src="{imagem_html(marcada)}"></article>'
        )
    saida = PASTA / f"diagnostico_contornos_{datetime.now():%Y%m%d-%H%M%S}.html"
    saida.write_text(
        '<!doctype html><meta charset="utf-8"><title>Diagnóstico de contornos</title>'
        '<style>body{font:16px system-ui;background:#eff2ea;padding:20px}'
        'article{margin:20px 0}img{width:49%;margin-right:1%}</style>'
        '<h1>Diagnóstico da localização da carroceria</h1>' + "".join(artigos),
        encoding="utf-8",
    )
    print(f"Diagnóstico: {saida}", flush=True)


if __name__ == "__main__":
    main()
