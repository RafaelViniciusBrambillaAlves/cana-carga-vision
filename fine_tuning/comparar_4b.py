"""Compara as anotações, o Qwen puro, o QLoRA e o melhor modelo espacial."""

import json
import sys
from contextlib import nullcontext
from datetime import datetime
from functools import partial
from unittest.mock import patch

import torch
from safetensors import safe_open
from transformers import (
    AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration, modeling_utils,
)

from treinar_4b_qlora import (
    PASTA, LETRAS, ALTURAS, PROMPT, carregar_fotos, foto_com_grade,
)
from treinar_espacial_4b import abrir_vistas, imagem_embutida, metricas

ESPACIAL = PASTA / "execucoes_espaciais_4b" / "20261218-225707-889033" / "avaliacao.json"
MODELO = PASTA.parent / "pesos_4b"


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A inferência requer CUDA com suporte a bfloat16.")

    _, teste = carregar_fotos(PASTA.parent / "imgs_parciais", com_faixas=True)
    por_foto = {item["nome"]: item for item in json.loads(ESPACIAL.read_bytes())}
    revisao = []
    for foto, _, classes, alturas, faixas in teste:
        item = por_foto[foto.name]
        if (
            item["classes_anotadas"] != list(classes)
            or item["anotacao"] != list(alturas)
            or item["faixas"] != [list(f) if f else None for f in faixas]
        ):
            raise ValueError(f"A anotação mudou desde a avaliação de {foto.name}.")
        revisao.append(item)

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

    resumo = {
        "puro": metricas(revisao, "classes_puro", "puro"),
        "qlora": metricas(revisao, "classes_qlora", "qlora"),
        "espacial": metricas(revisao, "classes_previstas", "previsto"),
    }
    saida = PASTA / "execucoes_comparativas_4b" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    saida.mkdir(parents=True, exist_ok=False)
    (saida / "avaliacao.json").write_text(json.dumps(revisao, indent=2), encoding="utf-8")
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")

    for item, (foto, cantos, _, _, _) in zip(revisao, teste, strict=True):
        original, retificada = abrir_vistas(foto, cantos)
        item["imagem"] = imagem_embutida(original)
        item["retificada"] = imagem_embutida(retificada)
    template = (PASTA / "galeria_4b.html").read_text(encoding="utf-8")
    html = template.replace("__DADOS__", json.dumps(revisao).replace("<", "\\u003c"))
    galeria = saida / "comparacao_3d.html"
    galeria.write_text(html, encoding="utf-8")
    print(json.dumps(resumo, indent=2))
    print(f"Galeria: {galeria}", flush=True)


if __name__ == "__main__":
    main()
