"""Compara limites de presença ou dois classificadores sem retreinar."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from anotacoes import carregar_fotos, rotulo
from treinar_espacial_4b import ClassificadorEspacial, extrair_conjunto, lote


RAIZ = Path(__file__).resolve().parents[1]
EXECUCAO = RAIZ / "fine_tuning/execucoes_espaciais_4b/20261227-233331-879887"
AJUSTADO = RAIZ / "fine_tuning/execucoes_espaciais_4b/20261228-133643-511430"
LIMITES = (-2, -1.5, -1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.5, 2)


def fotos_validacao(pasta):
    """Lê fotos de passagens novas, com anotações completas e cantos manuais."""
    exemplos = []
    vistos = set()
    for arquivo in sorted(pasta.glob("anotado_*.json")):
        dados = json.loads(arquivo.read_bytes())
        foto = pasta / dados["imagem"]
        if not dados.get("passagem", "").strip():
            raise ValueError(f"Informe o ID da passagem em {arquivo.name}")
        if dados["sha256"] in vistos:
            raise ValueError(f"Foto duplicada: {foto.name}")
        vistos.add(dados["sha256"])
        celulas = dados["celulas"]
        if len(celulas) != 144 or any(not c or c["tipo"] == "incerto" for c in celulas):
            raise ValueError(f"Anotação incompleta: {foto.name}")
        classes, alturas = zip(*(rotulo(c) for c in celulas))
        faixas = tuple(
            (c["minimo"], c["maximo"]) if c["tipo"] in ("piso", "faixa") else None
            for c in celulas
        )
        cantos = np.asarray(dados["cantos"], dtype=np.float32)
        if cantos.shape != (4, 2) or not np.all((cantos >= 0) & (cantos <= 1)):
            raise ValueError(f"Cantos inválidos: {foto.name}")
        exemplos.append((foto, cantos, classes, alturas, faixas))
    if not exemplos:
        raise ValueError(f"Nenhuma anotação encontrada em {pasta}")
    return exemplos


@torch.inference_mode()
def prever_uma_vez(modelo, atributos, exemplos, dispositivo):
    celulas = []
    for exemplo, caracteristicas in zip(exemplos, atributos, strict=True):
        _, _, classes, alturas, faixas = exemplo
        vis, presenca, altura = modelo(*lote([caracteristicas], [0], dispositivo))
        for classe, ref, faixa, v, p, h in zip(
            classes, alturas, faixas, vis.argmax(1).flatten().tolist(),
            presenca.flatten().tolist(), altura.flatten().tolist(), strict=True,
        ):
            if classe in ("A", "B", "C", "D"):
                celulas.append((classe, ref, faixa, v == 0, p, round(h * 100, 2)))
    return celulas


def medir(celulas, limite):
    falso_positivo = falso_negativo = sem_leitura = 0
    erros = []
    abaixo = 0
    for classe, ref, faixa, legivel, ponto, altura in celulas:
        if not legivel:
            sem_leitura += 1
            continue
        cana = ponto > limite
        falso_positivo += classe == "A" and cana
        falso_negativo += classe != "A" and not cana
        if classe == "C":
            prevista = altura if cana else 0
            erros.append(abs(prevista - ref))
            abaixo += prevista < faixa[0]
    erro = f"{np.mean(erros):.2f}" if erros else "—"
    return falso_positivo, falso_negativo, sem_leitura, abaixo, len(erros), erro


def comparar_altura(args, exemplos, atributos, dispositivo, anteriores):
    salvo = torch.load(AJUSTADO / "classificador.pt", map_location="cpu", weights_only=True)
    if Path(salvo["modelo_base"]).resolve() != args.modelo.resolve():
        raise ValueError("O classificador ajustado usa outros pesos do Qwen.")
    if salvo["max_pixels"] != args.max_pixels:
        raise ValueError("Os classificadores usam resoluções diferentes.")
    modelo = ClassificadorEspacial(salvo["dimensao"])
    modelo.load_state_dict(salvo["estado"])
    modelo.to(dispositivo).eval()
    ajustadas = prever_uma_vez(modelo, atributos, exemplos, dispositivo)

    print(f"\nFotos: {len(exemplos)} | Limite de presença: 0")
    for nome, celulas in (("Anterior", anteriores), ("Ajustado", ajustadas)):
        fp, fn, ausentes, _, _, _ = medir(celulas, 0)
        print(f"\n{nome} | Piso→cana: {fp} | Cana→piso: {fn} | Sem leitura: {ausentes}")
        for classe, faixa in zip("BCD", ("Baixa", "Intermediária", "Alta")):
            grupo = [c for c in celulas if c[0] == classe]
            erros = []
            abaixo = 0
            for _, referencia, limites, legivel, ponto, altura in grupo:
                if not legivel:
                    continue
                prevista = altura if ponto > 0 else 0
                erros.append(abs(prevista - referencia))
                abaixo += prevista < limites[0]
            media = f"{np.mean(erros):.2f} pp" if erros else "sem previsão"
            print(f"{faixa}: {len(erros)}/{len(grupo)} com altura | "
                  f"{abaixo} abaixo da faixa | Erro médio: {media}")

    mudancas = sum(
        antes[3] != depois[3] or (antes[3] and (antes[4] > 0) != (depois[4] > 0))
        for antes, depois in zip(anteriores, ajustadas, strict=True)
    )
    print(f"\nCélulas com mudança de presença ou legibilidade: {mudancas}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validacao", type=Path, help="Pasta de novas passagens anotadas.")
    parser.add_argument(
        "--comparar-altura", action="store_true",
        help="Compara os classificadores de 27/12 e 28/12 com limite zero.",
    )
    args = parser.parse_args()
    args.modelo = RAIZ / "pesos_4b"
    if args.validacao:
        exemplos = fotos_validacao(args.validacao)
    else:
        _, exemplos = carregar_fotos(
            RAIZ / "imgs_reclassificacao", com_faixas=True,
            divisao=RAIZ / "divisao_44_14.json",
        )
    salvo = torch.load(EXECUCAO / "classificador.pt", map_location="cpu", weights_only=True)
    if Path(salvo["modelo_base"]).resolve() != args.modelo.resolve():
        raise ValueError("Os pesos locais diferem dos usados pelo classificador.")
    args.max_pixels = salvo["max_pixels"]
    dispositivo = torch.device("cuda")
    modelo = ClassificadorEspacial(salvo["dimensao"])
    modelo.load_state_dict(salvo["estado"])
    modelo.to(dispositivo).eval()
    atributos = extrair_conjunto(args, exemplos, dispositivo)
    celulas = prever_uma_vez(modelo, atributos, exemplos, dispositivo)
    if not args.validacao and medir(celulas, 0)[:2] != (40, 88):
        raise ValueError(f"Limite zero divergente: {medir(celulas, 0)[:2]}. Esperado: (40, 88).")

    if args.comparar_altura:
        comparar_altura(args, exemplos, atributos, dispositivo, celulas)
        return

    intermediarias = [c for c in celulas if c[0] == "C" and c[3]]
    abaixo = sum(c[5] < c[2][0] for c in intermediarias)
    print(f"\nFotos: {len(exemplos)} | Células com piso ou cana anotados: {len(celulas)}")
    print(f"Altura bruta intermediária abaixo da faixa: {abaixo}/{len(intermediarias)}")
    print("Limite | Piso→cana | Cana→piso | Sem leitura | Interm. abaixo | Erro interm. (pp)")
    for limite in LIMITES:
        fp, fn, ausentes, abaixo, total, erro = medir(celulas, limite)
        print(f"{limite:6.2f} | {fp:9} | {fn:9} | {ausentes:11} | {abaixo:6}/{total:<6} | {erro}")


if __name__ == "__main__":
    main()
