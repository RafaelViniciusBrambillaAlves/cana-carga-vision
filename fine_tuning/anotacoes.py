"""Leitura e validação das anotações de carga."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np

LETRAS = "ABCDEF"
ALTURAS = dict(zip(LETRAS, (0, 20, 50, 90, None, None)))
TESTE = (
    "madrugada_000120s.jpg", "madrugada_000380s.jpg", "madrugada_000540s.jpg",
    "madrugada_000560s.jpg", "madrugada_001340s.jpg", "madrugada_001480s.jpg",
    "manha_022180s.jpg", "manha_022580s.jpg", "manha_022720s.jpg",
)


def rotulo(celula):
    if celula is None or celula["tipo"] == "incerto":
        return None, None
    if celula["tipo"] == "faixa":
        minimo, maximo = celula["minimo"], celula["maximo"]
        if not 1 <= minimo <= maximo <= 100:
            raise ValueError(f"Faixa de altura inválida: {celula}")
        altura = (minimo + maximo) / 2
        return ("B" if altura <= 30 else "C" if altura < 75 else "D"), altura
    classe = {"piso": "A", "ilegivel": "E", "fora": "F"}[celula["tipo"]]
    return classe, ALTURAS[classe]


def carregar_fotos(pasta, *, com_faixas=False, passagens_teste=None, divisao=None):
    selecionadas = None
    if divisao is not None:
        if passagens_teste is not None:
            raise ValueError("Use --divisao ou --passagens-teste.")
        grupos = divisao if isinstance(divisao, dict) else json.loads(divisao.read_bytes())
        nomes_teste = grupos["teste"]
        nomes_treino = grupos["treino"]
        selecionadas = set(nomes_treino + nomes_teste)
        tamanhos = (len(nomes_treino), len(nomes_teste))
        if tamanhos not in ((40, 10), (44, 14)) or len(selecionadas) != sum(tamanhos):
            raise ValueError("Use 44/14 ou 40/10 com fotos distintas entre treino e teste.")
    exemplos, vistos = {}, set()
    passagens = {}
    arquivos = sorted(pasta.glob("anotado_*.json"), key=lambda p: (" copy" in p.stem, p.name))
    for arquivo in arquivos:
        dados = json.loads(arquivo.read_bytes())
        if selecionadas is not None and dados["imagem"] not in selecionadas:
            continue
        foto = pasta / dados["imagem"]
        sha = hashlib.sha256(foto.read_bytes()).hexdigest()
        cantos = np.array(dados["cantos"], dtype=np.float32)
        if (dados["versao"] != 1 or sha != dados["sha256"]
                or (dados["fileiras"], dados["colunas"], len(dados["celulas"])) != (6, 24, 144)
                or cantos.shape != (4, 2) or not np.all((cantos >= 0) & (cantos <= 1))
                or not cv2.isContourConvex(cantos)):
            raise ValueError(f"Anotação incompatível com a foto: {arquivo.name}")
        if sha in vistos:
            if selecionadas is not None:
                raise ValueError(f"Foto duplicada na divisão: {foto.name}")
            continue
        vistos.add(sha)
        if selecionadas is not None and any(c is None or c["tipo"] == "incerto" for c in dados["celulas"]):
            raise ValueError(f"Anotação incompleta: {foto.name}")
        if passagens_teste is not None:
            passagem = dados.get("passagem", "").strip()
            if not passagem or any(c is None for c in dados["celulas"]):
                raise ValueError(f"Complete a anotação e o ID da passagem: {foto.name}")
            passagens[foto.name] = passagem
        classes, alturas = zip(*(rotulo(c) for c in dados["celulas"]))
        if not any(classes):
            raise ValueError(f"Foto sem células rotuladas: {foto.name}")
        exemplo = (foto, cantos, classes, alturas)
        if com_faixas:
            faixas = tuple(
                (c["minimo"], c["maximo"])
                if c and c["tipo"] in ("piso", "faixa") else None
                for c in dados["celulas"]
            )
            exemplo += (faixas,)
        exemplos[foto.name] = exemplo
    if selecionadas is not None:
        ausentes = selecionadas - exemplos.keys()
        if ausentes:
            raise ValueError(f"Fotos sem anotação: {', '.join(sorted(ausentes))}")
        return [exemplos[nome] for nome in nomes_treino], [exemplos[nome] for nome in nomes_teste]
    nomes_teste = TESTE
    if passagens_teste is not None:
        formatos = {".png", ".jpg", ".jpeg", ".webp"}
        fotos = {p.name for p in pasta.iterdir() if p.is_file() and p.suffix.lower() in formatos}
        if fotos != exemplos.keys():
            raise ValueError(f"Fotos sem anotação ou duplicadas: {', '.join(sorted(fotos - exemplos.keys()))}")
        desconhecidas = set(passagens_teste) - set(passagens.values())
        if desconhecidas:
            raise ValueError(f"Passagens desconhecidas: {', '.join(sorted(desconhecidas))}")
        nomes_teste = tuple(nome for nome, passagem in passagens.items() if passagem in passagens_teste)
        if len(nomes_teste) != 14:
            raise ValueError(f"Selecione passagens com exatamente 14 fotos de teste. Total: {len(nomes_teste)}")
    ausentes = set(nomes_teste) - exemplos.keys()
    if ausentes:
        raise ValueError(f"Fotos de teste sem anotação: {', '.join(sorted(ausentes))}")
    treino = [exemplo for nome, exemplo in exemplos.items() if nome not in nomes_teste]
    if not treino:
        raise ValueError("Nenhuma foto de treino disponível.")
    return treino, [exemplos[nome] for nome in nomes_teste]


def criar_divisao(pasta, destino, n_treino, n_teste):
    raiz = pasta.parent
    anteriores = {p.name for p in (raiz / "imgs_parciais").iterdir()}
    novas = {p.name for p in (raiz / "novas_imagens").iterdir()} - anteriores
    completas = set()
    for arquivo in pasta.glob("anotado_*.json"):
        dados = json.loads(arquivo.read_bytes())
        celulas = dados["celulas"]
        if len(celulas) == 144 and all(c and c["tipo"] != "incerto" for c in celulas):
            completas.add(dados["imagem"])
    if (n_treino, n_teste) == (44, 14):
        formatos = {".png", ".jpg", ".jpeg", ".webp"}
        fotos = {p.name for p in pasta.iterdir() if p.is_file() and p.suffix.lower() in formatos}
        pendentes = fotos - completas
        if pendentes:
            raise ValueError("Complete as anotações de:\n" + "\n".join(sorted(pendentes)))
        if len(fotos) != 58 or completas != fotos:
            raise ValueError(f"Esperadas 58 fotos com anotação. Fotos: {len(fotos)}. Completas: {len(completas)}.")
    candidatas = completas & novas
    if len(completas) < n_treino + n_teste or len(candidatas) < n_teste:
        raise ValueError(f"Fotos completas: {len(completas)}. Novas completas: {len(candidatas)}.")
    sorteio = random.Random(42)
    teste = sorted(sorteio.sample(sorted(candidatas), n_teste))
    treino = sorted(sorteio.sample(sorted(completas - set(teste)), n_treino))
    grupos = {"treino": treino, "teste": teste}
    carregar_fotos(pasta, divisao=grupos)
    with destino.open("x", encoding="utf-8") as arquivo:
        json.dump(grupos, arquivo, indent=2, ensure_ascii=False)
    print(f"Treino: {len(treino)} | teste: {len(teste)} | reserva: {len(completas) - len(treino) - len(teste)}")
    print(f"Divisão: {destino}")
    print("Fotos de teste:", *teste, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Separa as fotos de treino e teste.")
    parser.add_argument("--separar", type=int, nargs=2, metavar=("TREINO", "TESTE"), default=(44, 14))
    args = parser.parse_args()
    n_treino, n_teste = args.separar
    if (n_treino, n_teste) not in ((44, 14), (40, 10)):
        parser.error("Use --separar 44 14 ou --separar 40 10.")
    raiz = Path(__file__).resolve().parent.parent
    destino = raiz / f"divisao_{n_treino}_{n_teste}.json"
    try:
        criar_divisao(raiz / "imgs_reclassificacao", destino, n_treino, n_teste)
    except FileExistsError:
        parser.error(f"Divisão já criada. Reutilize {destino}")
    except ValueError as erro:
        parser.error(str(erro))
