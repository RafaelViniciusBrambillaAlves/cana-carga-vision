"""Estima a carga usando o encoder visual congelado do Qwen3-VL-4B."""

import argparse
import base64
import hashlib
import json
import os
from datetime import datetime
from io import BytesIO
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from anotacoes import LETRAS, carregar_fotos
from treinar_4b_qlora import exemplo_treino_galeria
from caminhos import PASTA
from modelos.classificador_espacial import ClassificadorEspacial

QLORA = PASTA / "execucoes_4b/20261218-210306-064808/avaliacao.json"
UNIDADE = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=np.float32)
LARGURA, ALTURA = 1152, 288


def checkpoint_visual(pasta):
    config = Qwen3VLConfig.from_pretrained(pasta, local_files_only=True)
    if (config.text_config.hidden_size, config.text_config.num_hidden_layers) != (2560, 36):
        raise ValueError("É necessário o checkpoint do Qwen3-VL-4B.")
    indice = json.loads((pasta / "model.safetensors.index.json").read_bytes())
    arquivos = {}
    for chave, arquivo in indice["weight_map"].items():
        if chave.startswith("model.visual."):
            arquivos.setdefault(arquivo, []).append(chave)
    if not arquivos:
        raise ValueError("Nenhum peso do encoder visual encontrado.")
    return config.vision_config, arquivos


def carregar_visao(pasta, config, arquivos, dispositivo):
    print("Carregando somente o encoder visual...", flush=True)
    encoder = Qwen3VLVisionModel._from_config(
        config, dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    pesos = {}
    for arquivo, chaves in arquivos.items():
        with safe_open(pasta / arquivo, framework="pt", device="cpu", backend="pread") as f:
            for chave in chaves:
                pesos[chave.removeprefix("model.visual.")] = f.get_tensor(chave)
    encoder.load_state_dict(pesos, strict=True, assign=True)
    del pesos
    encoder.requires_grad_(False)
    encoder = encoder.to(dispositivo).eval()
    processador = AutoProcessor.from_pretrained(pasta, local_files_only=True).image_processor
    return encoder, processador


def abrir_vistas(foto, cantos):
    with Image.open(foto) as arquivo:
        original = arquivo.convert("RGB")
    pixels = np.asarray(original)
    origem = cantos * np.array([original.width - 1, original.height - 1], dtype=np.float32)
    destino = UNIDADE * np.array([LARGURA - 1, ALTURA - 1], dtype=np.float32)
    matriz = cv2.getPerspectiveTransform(origem, destino)
    retificada = cv2.warpPerspective(pixels, matriz, (LARGURA, ALTURA))
    return original, Image.fromarray(retificada)


@torch.no_grad()
def extrair_mapa(encoder, processador, imagem, dispositivo, tempos=None):
    if tempos is not None:
        torch.cuda.synchronize(dispositivo)
        inicio = perf_counter()
    entrada = processador(images=[imagem], return_tensors="pt")
    if tempos is not None:
        fim_preprocessamento = perf_counter()
        tempos["preprocessamento_s"] = fim_preprocessamento - inicio
    grade = entrada["image_grid_thw"].to(dispositivo)
    pixels = entrada["pixel_values"].to(dispositivo, dtype=encoder.dtype)
    if tempos is not None:
        torch.cuda.synchronize(dispositivo)
        fim_transferencia = perf_counter()
        tempos["transferencia_s"] = fim_transferencia - fim_preprocessamento
    tokens, _ = encoder(pixels, grid_thw=grade)
    if tempos is not None:
        torch.cuda.synchronize(dispositivo)
        tempos["encoder_s"] = perf_counter() - fim_transferencia
    tempo, h, w = grade[0].tolist()
    if tempo != 1:
        raise ValueError("O encoder deve receber uma única foto.")
    m = encoder.spatial_merge_size
    return tokens.reshape(h // m, w // m, -1).permute(2, 0, 1)[None].float()


def pontos_da_grade(cantos):
    u, v = np.meshgrid((np.arange(48) + 0.5) / 48, (np.arange(12) + 0.5) / 12)
    pontos = np.stack((u, v), axis=-1).astype(np.float32)
    matriz = cv2.getPerspectiveTransform(UNIDADE, cantos)
    return cv2.perspectiveTransform(pontos.reshape(-1, 1, 2), matriz).reshape(12, 48, 2)


def normalizar(x):
    return F.normalize(x, dim=0) * x.shape[0] ** 0.5


def amostrar_celulas(mapa, pontos):
    grade = torch.from_numpy(pontos)[None].to(mapa.device)
    valores = F.grid_sample(
        mapa, grade * 2 - 1, mode="bilinear",
        padding_mode="border", align_corners=False,
    )
    return normalizar(F.avg_pool2d(valores, 2)[0])


@torch.no_grad()
def extrair_foto(encoder, processador, foto, cantos, dispositivo,
                 mapa_original=None, tempos_retificada=None):
    original, retificada = abrir_vistas(foto, cantos)
    if mapa_original is None:
        mapa_original = extrair_mapa(encoder, processador, original, dispositivo)
    mapa_retificado = extrair_mapa(
        encoder, processador, retificada, dispositivo, tempos_retificada,
    )
    local = torch.cat([
        amostrar_celulas(mapa_original, pontos_da_grade(cantos)),
        amostrar_celulas(mapa_retificado, pontos_da_grade(UNIDADE)),
    ])
    contexto = torch.cat([
        normalizar(mapa_original[0].mean(dim=(1, 2))),
        normalizar(mapa_retificado[0].mean(dim=(1, 2))),
    ])
    return local.cpu().half(), contexto.cpu().half()


def extrair_conjunto(args, exemplos, dispositivo):
    config, arquivos = checkpoint_visual(args.modelo)
    assinatura = hashlib.sha256(b"encoder-espacial-v1")
    for nome in ("config.json", "preprocessor_config.json", "model.safetensors.index.json"):
        assinatura.update((args.modelo / nome).read_bytes())
    for nome in sorted(arquivos):
        registro = (args.modelo / nome).stat()
        assinatura.update(f"{nome}:{registro.st_size}:{registro.st_mtime_ns}".encode())
    assinatura.update(str(args.max_pixels).encode())
    cache = PASTA / "cache_visao_4b"
    cache.mkdir(exist_ok=True)
    encoder = processador = None
    caracteristicas = []
    for indice, (foto, cantos, _, _, _) in enumerate(exemplos, 1):
        chave = assinatura.copy()
        chave.update(foto.read_bytes())
        chave.update(cantos.tobytes())
        arquivo = cache / f"{chave.hexdigest()}.pt"
        if arquivo.is_file():
            valores = torch.load(arquivo, map_location="cpu", weights_only=True)
            origem = "cache"
        else:
            if encoder is None:
                encoder, processador = carregar_visao(args.modelo, config, arquivos, dispositivo)
                processador.size = {**processador.size, "longest_edge": args.max_pixels}
            valores = extrair_foto(encoder, processador, foto, cantos, dispositivo)
            temporario = arquivo.with_suffix(f".{os.getpid()}.tmp")
            torch.save(valores, temporario)
            temporario.replace(arquivo)
            origem = "extração"
        caracteristicas.append(valores)
        print(f"{indice}/{len(exemplos)} | {foto.name} | {origem}", flush=True)
    del encoder, processador
    torch.cuda.empty_cache()
    return caracteristicas


def alvos(exemplo):
    _, _, classes, _, faixas = exemplo
    classe = torch.tensor([LETRAS.index(c) if c else -100 for c in classes]).reshape(6, 24)
    limites = torch.tensor([f if f is not None else (0, 0) for f in faixas])
    return classe, limites.reshape(6, 24, 2).float() / 100


def visibilidade(classe):
    alvo = torch.zeros_like(classe)
    alvo[classe == 4] = 1
    alvo[classe == 5] = 2
    alvo[classe == -100] = -100
    return alvo


def calcular_perda(saida, classe, limites, pesos, focar_piso_e_altura=False):
    vis, presenca, altura = saida
    legivel = (classe >= 0) & (classe < 4)
    cana = (classe > 0) & (classe < 4)
    perda_vis = F.cross_entropy(vis, visibilidade(classe), weight=pesos, ignore_index=-100)
    bce = F.binary_cross_entropy_with_logits(presenca, cana.float(), reduction="none")
    if focar_piso_e_altura:
        falso_positivo = (classe == 0) & (presenca > 0)
        bce = torch.where(falso_positivo, 2 * bce, bce)
    perda_presenca = (bce * legivel).sum() / legivel.sum().clamp_min(1)
    minimo, maximo = limites.unbind(-1)
    distancia = (minimo - altura).relu() + (altura - maximo).relu()
    ponto_medio = (minimo + maximo) / 2
    erro_altura = distancia + 0.1 * (altura - ponto_medio).abs()
    if focar_piso_e_altura:
        erro_altura = torch.where(classe == 2, 3 * erro_altura, erro_altura)
    perda_altura = (erro_altura * cana).sum() / cana.sum().clamp_min(1)
    return perda_vis + perda_presenca + 3 * perda_altura


def lote(caracteristicas, indices, dispositivo):
    local = torch.stack([caracteristicas[i][0] for i in indices]).to(dispositivo, dtype=torch.float32)
    contexto = torch.stack([caracteristicas[i][1] for i in indices]).to(dispositivo, dtype=torch.float32)
    return local, contexto


def ajustar_altura(modelo, caracteristicas, exemplos, args, dispositivo):
    # Mantém o dropout desligado e congela as camadas compartilhadas.
    modelo.eval()
    modelo.requires_grad_(False)
    saida = modelo.rede[-1]
    saida.requires_grad_(True)
    pesos_originais = saida.weight[:4].detach().clone()
    vieses_originais = saida.bias[:4].detach().clone()
    # Adam sem decaimento de pesos preserva os canais com gradiente zero.
    otimizador = torch.optim.Adam(saida.parameters(), lr=0.005)
    classes, limites = zip(*(alvos(e) for e in exemplos))
    classes, limites = torch.stack(classes), torch.stack(limites)
    perdas = []
    for epoca in range(args.epocas):
        soma = 0.0
        for indices in torch.randperm(len(exemplos)).split(4):
            classe = classes[indices].to(dispositivo)
            minimo, maximo = limites[indices].to(dispositivo).unbind(-1)
            cana = (classe >= 1) & (classe <= 3)
            _, _, altura = modelo(*lote(caracteristicas, indices.tolist(), dispositivo))
            distancia = (minimo - altura).relu() + (altura - maximo).relu()
            erro = distancia + 0.1 * (altura - (minimo + maximo) / 2).abs()
            pesos = cana.float() * torch.where(classe == 2, 3.0, 1.0)
            perda = (erro * pesos).sum() / pesos.sum().clamp_min(1)
            otimizador.zero_grad(set_to_none=True)
            perda.backward()
            nn.utils.clip_grad_norm_(saida.parameters(), 1.0, error_if_nonfinite=True)
            otimizador.step()
            soma += perda.item() * len(indices)
        perdas.append(soma / len(exemplos))
        print(f"Época {epoca + 1}/{args.epocas} | perda de altura {perdas[-1]:.4f}", flush=True)
    if not torch.equal(saida.weight[:4], pesos_originais) or not torch.equal(
        saida.bias[:4], vieses_originais
    ):
        raise RuntimeError("Os parâmetros de presença ou visibilidade mudaram.")
    return perdas


def comparar_altura(revisao, originais):
    resultados = {}
    for nome, previsoes in (
        ("antes", originais),
        ("depois", [(item["classes_previstas"], item["previsto"]) for item in revisao]),
    ):
        grupos = {classe: [] for classe in "BCD"}
        for item, (classes, alturas) in zip(revisao, previsoes, strict=True):
            for i, classe in enumerate(item["classes_anotadas"]):
                if classe in grupos and alturas[i] is not None:
                    minimo, maximo = item["faixas"][i]
                    altura = alturas[i]
                    grupos[classe].append((
                        abs(altura - item["anotacao"][i]),
                        max(minimo - altura, altura - maximo, 0),
                        altura < minimo,
                    ))
        resultados[nome] = {}
        for classe, valores in grupos.items():
            resultados[nome][classe] = {
                "com_altura": len(valores),
                "abaixo_da_faixa": sum(v[2] for v in valores),
                "erro_medio_pp": round(float(np.mean([v[0] for v in valores])), 2) if valores else None,
                "erro_fora_da_faixa_pp": round(float(np.mean([v[1] for v in valores])), 2) if valores else None,
            }
    return resultados


def treinar(modelo, caracteristicas, exemplos, args, dispositivo):
    classes, limites = zip(*(alvos(e) for e in exemplos))
    classes, limites = torch.stack(classes), torch.stack(limites)
    vis = visibilidade(classes)
    frequencias = torch.bincount(vis[vis >= 0], minlength=3).float()
    pesos = (frequencias.max() / frequencias.clamp_min(1)).sqrt().clamp(max=3).to(dispositivo)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=5e-4, weight_decay=1e-3)
    perdas = []
    for epoca in range(args.epocas):
        modelo.train()
        ordem = torch.randperm(len(exemplos))
        soma = 0.0
        for indices in ordem.split(4):
            entradas = lote(caracteristicas, indices.tolist(), dispositivo)
            saida = modelo(*entradas)
            perda = calcular_perda(
                saida, classes[indices].to(dispositivo), limites[indices].to(dispositivo), pesos,
                focar_piso_e_altura=args.focar_piso_e_altura,
            )
            otimizador.zero_grad(set_to_none=True)
            perda.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0, error_if_nonfinite=True)
            otimizador.step()
            soma += perda.item() * len(indices)
        perdas.append(soma / len(exemplos))
        print(f"Época {epoca + 1}/{args.epocas} | perda {perdas[-1]:.4f}", flush=True)
    return perdas


@torch.no_grad()
def prever(modelo, caracteristicas, dispositivo):
    vis, presenca, altura = modelo(*lote([caracteristicas], [0], dispositivo))
    classes, alturas = [], []
    for v, p, h in zip(
        vis.argmax(1).flatten().tolist(),
        presenca.flatten().tolist(),
        altura.flatten().tolist(),
    ):
        if v != 0:
            classe, valor = ("E" if v == 1 else "F"), None
        elif p <= 0:
            classe, valor = "A", 0
        else:
            valor = round(h * 100, 2)
            classe = "B" if valor <= 30 else "C" if valor < 75 else "D"
        classes.append(classe)
        alturas.append(valor)
    return classes, alturas


def metricas(revisao, chave_classes, chave_alturas):
    contagens = {c: {"acertos": 0, "total": 0} for c in LETRAS}
    erros, erros_faixa = [], []
    alturas_anotadas = 0
    for item in revisao:
        for a, p in zip(item["classes_anotadas"], item[chave_classes], strict=True):
            if a is not None:
                contagens[a]["total"] += 1
                contagens[a]["acertos"] += int(a == p)
        for faixa, esperado, previsto in zip(
            item["faixas"], item["anotacao"], item[chave_alturas], strict=True,
        ):
            if esperado is not None:
                alturas_anotadas += 1
                if previsto is not None:
                    erros.append(abs(esperado - previsto))
                    erros_faixa.append(max(faixa[0] - previsto, previsto - faixa[1], 0))
    total = sum(c["total"] for c in contagens.values())
    acertos = sum(c["acertos"] for c in contagens.values())
    return {
        "acertos": acertos, "total": total, "acuracia": acertos / total,
        "por_classe": contagens,
        "erro_altura_pp": float(np.mean(erros)) if erros else None,
        "erro_fora_da_faixa_pp": float(np.mean(erros_faixa)) if erros_faixa else None,
        "cobertura_altura": len(erros) / alturas_anotadas if alturas_anotadas else None,
    }


def imagem_embutida(imagem):
    buffer = BytesIO()
    imagem.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", type=Path, required=True)
    parser.add_argument("--imagens", type=Path, default=PASTA.parent / "imgs_parciais")
    parser.add_argument("--passagens-teste", nargs="+", help="IDs das passagens reservadas para as 14 fotos de teste.")
    parser.add_argument("--divisao", type=Path, help="JSON com a divisão de treino e teste.")
    parser.add_argument("--qlora", type=Path, default=QLORA)
    parser.add_argument("--avaliar-checkpoint", type=Path, help="Avalia um classificador.pt sem treinar novamente.")
    parser.add_argument("--ajustar-altura", type=Path, help="Ajusta somente a altura de um classificador.pt existente.")
    parser.add_argument("--epocas", type=int, default=40)
    parser.add_argument(
        "--focar-piso-e-altura", action="store_true",
        help="Dobra a penalidade de cana no piso e triplica o erro de altura na carga intermediária.",
    )
    parser.add_argument("--max-pixels", type=int, default=786432)
    args = parser.parse_args()
    if args.ajustar_altura and (args.avaliar_checkpoint or args.focar_piso_e_altura):
        parser.error("Use --ajustar-altura sem --avaliar-checkpoint ou --focar-piso-e-altura.")
    if args.epocas < 1 or args.max_pixels < LARGURA * ALTURA:
        parser.error("Use pelo menos uma época e 331.776 pixels.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("O encoder requer CUDA com bfloat16.")
    dispositivo = torch.device("cuda")
    torch.manual_seed(42)

    treino, teste = carregar_fotos(
        args.imagens, com_faixas=True, passagens_teste=args.passagens_teste, divisao=args.divisao,
    )
    itens = json.loads(args.qlora.read_bytes())
    anterior = {item["nome"]: item for item in itens}
    if len(itens) != len(teste) or anterior.keys() != {foto.name for foto, *_ in teste}:
        parser.error(f"As fotos de teste de --qlora não correspondem à divisão: {args.qlora}")
    for foto, _, classes, alturas, _ in teste:
        item = anterior[foto.name]
        if not {"previsto", "classes_previstas", "acertos"} <= item.keys() or "qlora" in item:
            parser.error(f"Use o avaliacao.json de execucoes_4b em --qlora: {args.qlora}")
        if len(item["previsto"]) != len(classes) or len(item["classes_previstas"]) != len(classes):
            parser.error(f"Quantidade de previsões QLoRA inválida para {foto.name}")
        if item["classes_anotadas"] != list(classes) or item["anotacao"] != list(alturas):
            raise ValueError(f"A avaliação QLoRA é incompatível com {foto.name}")

    originais = []
    if args.ajustar_altura:
        base = torch.load(args.ajustar_altura, map_location="cpu", weights_only=True)
        if Path(base["modelo_base"]).resolve() != args.modelo.resolve():
            parser.error("O modelo base difere do usado no treinamento do classificador.")
        args.max_pixels = base["max_pixels"]
    if args.avaliar_checkpoint:
        saida = args.avaliar_checkpoint.parent
        if any((saida / nome).exists() for nome in ("avaliacao.json", "resumo.json", "comparacao_3d.html")):
            parser.error(f"Já há resultados em {saida}.")
        salvo = torch.load(args.avaliar_checkpoint, map_location="cpu", weights_only=True)
        if Path(salvo["modelo_base"]).resolve() != args.modelo.resolve():
            parser.error("O modelo base difere do usado no treinamento do classificador.")
        args.max_pixels = salvo["max_pixels"]
        modelo = ClassificadorEspacial(salvo["dimensao"])
        modelo.load_state_dict(salvo["estado"])
        modelo.to(dispositivo)
        perdas = None
        print(f"Avaliando o classificador salvo após {salvo['epocas']} épocas.", flush=True)
        caracteristicas_teste = extrair_conjunto(args, teste, dispositivo)
    else:
        caracteristicas = extrair_conjunto(args, treino + teste, dispositivo)
        caracteristicas_treino = caracteristicas[:len(treino)]
        caracteristicas_teste = caracteristicas[len(treino):]
        dimensao = caracteristicas_treino[0][0].shape[0]
        modelo = ClassificadorEspacial(dimensao).to(dispositivo)
        if args.ajustar_altura:
            modelo.load_state_dict(base["estado"])
            modelo.eval()
            originais = [prever(modelo, a, dispositivo) for a in caracteristicas_teste]
            perdas = ajustar_altura(modelo, caracteristicas_treino, treino, args, dispositivo)
        else:
            perdas = treinar(modelo, caracteristicas_treino, treino, args, dispositivo)

        saida = PASTA / "execucoes_espaciais_4b" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        saida.mkdir(parents=True, exist_ok=False)
        torch.save({
            "estado": modelo.state_dict(), "dimensao": dimensao,
            "modelo_base": str(args.modelo.resolve()), "max_pixels": args.max_pixels,
            "epocas": args.epocas,
            "ajuste_altura": str(args.ajustar_altura.resolve()) if args.ajustar_altura else None,
            "focar_piso_e_altura": args.focar_piso_e_altura,
        }, saida / "classificador.pt")

    modelo.eval()
    revisao = []
    for exemplo, atributos in zip(teste, caracteristicas_teste, strict=True):
        foto, _, classes, alturas, faixas = exemplo
        previstas, valores = prever(modelo, atributos, dispositivo)
        if originais:
            anteriores = originais[len(revisao)][0]
            for antes, depois in zip(anteriores, previstas, strict=True):
                if antes != depois and not (antes in "BCD" and depois in "BCD"):
                    raise RuntimeError(f"Presença ou visibilidade mudou em {foto.name}.")
        qlora = anterior[foto.name]
        revisao.append({
            "nome": foto.name, "anotacao": alturas, "faixas": faixas,
            "cantos": exemplo[1].tolist(),
            "previsto": valores, "qlora": qlora["previsto"],
            "classes_anotadas": classes, "classes_previstas": previstas,
            "classes_qlora": qlora["classes_previstas"],
            "acertos": sum(a == p for a, p in zip(classes, previstas) if a is not None),
            "total": sum(a is not None for a in classes),
            "qlora_acertos": qlora["acertos"],
        })
    resumo = {
        "fotos_treino": sorted(foto.name for foto, *_ in treino),
        "fotos_teste": [foto.name for foto, *_ in teste],
        "espacial": metricas(revisao, "classes_previstas", "previsto"),
        "qlora": metricas(revisao, "classes_qlora", "qlora"),
        "perdas_treino": perdas,
        "focar_piso_e_altura": (
            salvo.get("focar_piso_e_altura") if args.avaliar_checkpoint
            else args.focar_piso_e_altura
        ),
    }
    if originais:
        resumo["ajuste_altura"] = str(args.ajustar_altura.resolve())
        resumo["comparacao_altura"] = comparar_altura(revisao, originais)
        print(json.dumps(resumo["comparacao_altura"], indent=2))
    (saida / "avaliacao.json").write_text(json.dumps(revisao, indent=2), encoding="utf-8")
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")
    for item, (foto, cantos, _, _, _) in zip(revisao, teste, strict=True):
        original, retificada = abrir_vistas(foto, cantos)
        item["imagem"] = imagem_embutida(original)
        item["retificada"] = imagem_embutida(retificada)
    template = (PASTA / "galeria_4b.html").read_text(encoding="utf-8")
    revisao[0]["exemplo_treino"] = exemplo_treino_galeria(treino)
    html = template.replace("__DADOS__", json.dumps(revisao).replace("<", "\\u003c"))
    galeria = saida / "comparacao_3d.html"
    galeria.write_text(html, encoding="utf-8")
    print(json.dumps({"espacial": resumo["espacial"], "qlora": resumo["qlora"]}, indent=2))
    print(f"Galeria: {galeria}", flush=True)


if __name__ == "__main__":
    main()
