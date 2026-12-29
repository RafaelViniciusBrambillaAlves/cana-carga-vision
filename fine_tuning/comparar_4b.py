"""Avalia o Qwen original e compara os resultados dos três modelos."""

import argparse
import hashlib
import json
import sys
from contextlib import nullcontext
from datetime import datetime
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from transformers import (
    AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration, modeling_utils,
)

from anotacoes import LETRAS, ALTURAS, carregar_fotos
from caminhos import PASTA
from treinar_4b_qlora import PROMPT, exemplo_treino_galeria, foto_com_grade
from treinar_espacial_4b import abrir_vistas, imagem_embutida, metricas

ESPACIAL = PASTA / "execucoes_espaciais_4b" / "20261218-225707-889033" / "avaliacao.json"
MODELO = PASTA.parent / "pesos_4b"


def prever_puro(revisao, teste):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A inferência requer CUDA com suporte a bfloat16.")

    # Mesmo protocolo de classificação do QLoRA, usando o checkpoint original.
    origem = str(MODELO.resolve())
    processador = AutoProcessor.from_pretrained(origem, local_files_only=True)
    processador.image_processor.size = {
        **processador.image_processor.size, "longest_edge": 262144,
    }
    ids = [
        processador.tokenizer.encode(f" {letra}", add_special_tokens=False)
        for letra in LETRAS + "?"
    ]
    if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != len(ids):
        raise ValueError("Cada classe precisa de um token distinto.")
    tokens = torch.tensor([i[0] for i in ids[:-1]], device="cuda")

    mensagem = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": PROMPT},
    ]}]
    prefixo = processador.apply_chat_template(
        mensagem, tokenize=False, add_generation_prompt=True,
    )
    consultas, posicoes = [], []
    for fileira in range(1, 7):
        consultas.extend(processador.tokenizer.encode(
            f"\nFileira {fileira}:", add_special_tokens=False,
        ))
        posicoes.extend(range(len(consultas), len(consultas) + 24))
        consultas.extend([ids[-1][0]] * 24)
    consultas = torch.tensor([consultas], device="cuda")
    posicoes = torch.tensor(posicoes, device="cuda")

    leitura_checkpoint = (
        patch.object(modeling_utils, "safe_open", partial(safe_open, backend="pread"))
        if sys.platform == "win32" else nullcontext()
    )
    print("Carregando o Qwen3-VL-4B original...", flush=True)
    with leitura_checkpoint:
        modelo = Qwen3VLForConditionalGeneration.from_pretrained(
            origem, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": 0}, attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )
    modelo.eval()

    with torch.inference_mode():
        for item, (foto, cantos, classes, _, _) in zip(revisao, teste, strict=True):
            print(f"Prevendo {foto.name}", flush=True)
            entrada = processador(
                text=[prefixo], images=[foto_com_grade(foto, cantos)],
                return_tensors="pt",
            ).to("cuda")
            inicio = entrada.input_ids.shape[1]
            entrada["input_ids"] = torch.cat((entrada.input_ids, consultas), dim=1)
            entrada["attention_mask"] = torch.ones_like(entrada.input_ids)
            logits = modelo(
                **entrada, use_cache=False,
                logits_to_keep=inicio + posicoes,
            ).logits[0]
            previstas = [
                LETRAS[i] for i in logits.index_select(1, tokens).float().argmax(-1).tolist()
            ]
            item["classes_puro"] = previstas
            item["puro"] = [ALTURAS[c] for c in previstas]
            item["puro_acertos"] = sum(
                a == p for a, p in zip(classes, previstas, strict=True) if a is not None
            )


def ler_avaliacao(caminho, teste):
    itens = json.loads(caminho.read_bytes())
    por_foto = {item["nome"]: item for item in itens}
    if len(itens) != len(teste) or por_foto.keys() != {foto.name for foto, *_ in teste}:
        raise ValueError(f"Fotos de teste incompatíveis em {caminho}")
    return por_foto


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagens", type=Path, default=PASTA.parent / "imgs_parciais")
    parser.add_argument("--passagens-teste", nargs="+")
    parser.add_argument("--divisao", type=Path, help="JSON com a divisão de treino e teste.")
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument("--somente-puro", action="store_true")
    modo.add_argument("--puro", type=Path, help="avaliacao.json do Qwen original")
    parser.add_argument("--espacial", type=Path, default=ESPACIAL)
    args = parser.parse_args()
    treino, teste = carregar_fotos(
        args.imagens, com_faixas=True, passagens_teste=args.passagens_teste, divisao=args.divisao,
    )
    espacial = {} if args.somente_puro else ler_avaliacao(args.espacial, teste)
    puro = ler_avaliacao(args.puro, teste) if args.puro else {}
    revisao = []
    for foto, cantos, classes, alturas, faixas in teste:
        referencia = {
            "nome": foto.name, "classes_anotadas": list(classes),
            "anotacao": list(alturas), "faixas": [list(f) if f else None for f in faixas],
        }
        item = espacial.get(foto.name, referencia.copy())
        if any(item[chave] != valor for chave, valor in referencia.items()):
            raise ValueError(f"A anotação mudou desde a avaliação de {foto.name}.")
        if args.somente_puro or args.puro:
            referencia["sha256"] = hashlib.sha256(foto.read_bytes()).hexdigest()
            referencia["cantos"] = cantos.tolist()
            item.update(referencia)
        if args.puro:
            anterior = puro[foto.name]
            if any(anterior.get(chave) != valor for chave, valor in referencia.items()):
                raise ValueError(f"Baseline incompatível com {foto.name}.")
            for chave in ("classes_puro", "puro", "puro_acertos"):
                item[chave] = anterior[chave]
        revisao.append(item)

    if not args.puro:
        prever_puro(revisao, teste)
    resumo = {"puro": metricas(revisao, "classes_puro", "puro")}
    if not args.somente_puro:
        resumo["qlora"] = metricas(revisao, "classes_qlora", "qlora")
        resumo["espacial"] = metricas(revisao, "classes_previstas", "previsto")
    saida = PASTA / "execucoes_comparativas_4b" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    saida.mkdir(parents=True, exist_ok=False)
    (saida / "avaliacao.json").write_text(json.dumps(revisao, indent=2), encoding="utf-8")
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")
    if args.somente_puro:
        print(json.dumps(resumo, indent=2))
        print(f"Baseline: {saida / 'avaliacao.json'}", flush=True)
        return

    for item, (foto, cantos, _, _, _) in zip(revisao, teste, strict=True):
        original, retificada = abrir_vistas(foto, cantos)
        item["imagem"] = imagem_embutida(original)
        item["retificada"] = imagem_embutida(retificada)
        item["entrada_qwen"] = imagem_embutida(foto_com_grade(foto, cantos))
    revisao[0]["prompt_qwen"] = PROMPT
    template = (PASTA / "galeria_4b.html").read_text(encoding="utf-8")
    if not args.somente_puro:
        revisao[0]["exemplo_treino"] = exemplo_treino_galeria(treino)
    html = template.replace("__DADOS__", json.dumps(revisao).replace("<", "\\u003c"))
    galeria = saida / "comparacao_3d.html"
    galeria.write_text(html, encoding="utf-8")
    print(json.dumps(resumo, indent=2))
    print(f"Galeria: {galeria}", flush=True)


if __name__ == "__main__":
    main()
