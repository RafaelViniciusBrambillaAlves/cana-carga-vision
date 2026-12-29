"""Gera a comparação 3D dos três modelos em fotos inéditas sem rótulos."""

import argparse
import json
import sys
from contextlib import nullcontext
from datetime import datetime
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch
from peft import PeftModel
from PIL import Image
from safetensors import safe_open
from transformers import (
    AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration, modeling_utils,
)

from anotacoes import LETRAS, ALTURAS
from caminhos import PASTA
from treinar_4b_qlora import PROMPT, foto_com_grade
from localizar_carroceria import marcar_grade
from treinar_espacial_4b import imagem_embutida
from treinar_localizador_4b import carregar_modelo_final, prever_foto

MODELO = PASTA.parent / "pesos_4b"
IMAGENS = PASTA.parent / "novas_imagens"
ADAPTADOR = PASTA / "execucoes_4b/20261218-210306-064808/adaptador"
MODELO_FINAL = PASTA / "execucoes_localizador_4b/20261219-174804-768085/modelo_final.pt"


def carregar_qwen():
    origem = str(MODELO.resolve())
    processador = AutoProcessor.from_pretrained(origem, local_files_only=True)
    processador.image_processor.size = {
        **processador.image_processor.size, "longest_edge": 262144,
    }
    leitura = (
        patch.object(modeling_utils, "safe_open", partial(safe_open, backend="pread"))
        if sys.platform == "win32" else nullcontext()
    )
    with leitura:
        modelo = Qwen3VLForConditionalGeneration.from_pretrained(
            origem, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": 0}, attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )
    return modelo.eval(), processador


def prefixo_imagem(processador, texto):
    mensagem = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": texto},
    ]}]
    return processador.apply_chat_template(
        mensagem, tokenize=False, add_generation_prompt=True,
    )


def preparar_consultas(processador):
    ids = [
        processador.tokenizer.encode(f" {letra}", add_special_tokens=False)
        for letra in LETRAS + "?"
    ]
    if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != len(ids):
        raise ValueError("Cada classe precisa de um token distinto.")
    tokens = torch.tensor([i[0] for i in ids[:-1]], device="cuda")
    consultas, posicoes = [], []
    for fileira in range(1, 7):
        consultas.extend(processador.tokenizer.encode(
            f"\nFileira {fileira}:", add_special_tokens=False,
        ))
        posicoes.extend(range(len(consultas), len(consultas) + 24))
        consultas.extend([ids[-1][0]] * 24)
    return (
        prefixo_imagem(processador, PROMPT),
        torch.tensor([consultas], device="cuda"),
        torch.tensor(posicoes, device="cuda"),
        tokens,
    )


@torch.inference_mode()
def prever_classes(modelo, processador, consulta, foto, cantos):
    torch.cuda.synchronize()
    inicio = perf_counter()
    prefixo, consultas, posicoes, tokens = consulta
    entrada = processador(
        text=[prefixo], images=[foto_com_grade(foto, cantos)],
        return_tensors="pt",
    ).to("cuda")
    inicio_tokens = entrada.input_ids.shape[1]
    entrada["input_ids"] = torch.cat((entrada.input_ids, consultas), dim=1)
    entrada["attention_mask"] = torch.ones_like(entrada.input_ids)
    logits = modelo(
        **entrada, use_cache=False, logits_to_keep=inicio_tokens + posicoes,
    ).logits[0]
    classes = [LETRAS[i] for i in logits.index_select(1, tokens).float().argmax(-1).tolist()]
    torch.cuda.synchronize()
    return classes, perf_counter() - inicio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo-final", type=Path, default=MODELO_FINAL)
    args = parser.parse_args()
    if not args.modelo_final.is_file():
        parser.error(f"Checkpoint do modelo final não encontrado: {args.modelo_final}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A inferência requer CUDA com suporte a bfloat16.")
    fotos = sorted(p for p in IMAGENS.iterdir()
                   if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if not fotos:
        raise RuntimeError("Nenhuma foto inédita encontrada.")
    revisao = []
    dispositivo = torch.device("cuda")
    print(f"{len(fotos)} fotos | carregando o modelo espacial com localizador", flush=True)
    encoder, processador, localizador, espacial = carregar_modelo_final(
        args.modelo_final, dispositivo,
    )

    for foto in fotos:
        print(f"Localização e espacial: {foto.name}", flush=True)
        tempos = {}
        cantos, classes, alturas = prever_foto(
            encoder, processador, localizador, espacial, foto, dispositivo, tempos,
        )
        item = {"nome": foto.name, "cantos": cantos.tolist(), "tempos": tempos}
        revisao.append(item)
        if classes is None:
            item["erro"] = "Não foi possível identificar um contorno válido."
            print(item["erro"], flush=True)
            continue
        item["classes_previstas"] = classes
        item["previsto"] = alturas

    del encoder, processador, localizador, espacial
    torch.cuda.empty_cache()
    print("Carregando Qwen puro...", flush=True)
    modelo, processador = carregar_qwen()
    consulta = preparar_consultas(processador)
    for item in revisao:
        if "erro" in item:
            continue
        foto = IMAGENS / item["nome"]
        cantos = np.array(item["cantos"], dtype=np.float32)
        print(f"Qwen puro: {foto.name}", flush=True)
        classes, tempo = prever_classes(modelo, processador, consulta, foto, cantos)
        item["tempos"]["puro_s"] = tempo
        item["classes_puro"] = classes
        item["puro"] = [ALTURAS[c] for c in classes]

    print("Carregando o adaptador QLoRA treinado...", flush=True)
    modelo = PeftModel.from_pretrained(modelo, str(ADAPTADOR), is_trainable=False).eval()
    for item in revisao:
        if "erro" in item:
            continue
        foto = IMAGENS / item["nome"]
        cantos = np.array(item["cantos"], dtype=np.float32)
        print(f"QLoRA: {foto.name}", flush=True)
        classes, tempo = prever_classes(modelo, processador, consulta, foto, cantos)
        item["tempos"]["qlora_s"] = tempo
        item["classes_qlora"] = classes
        item["qlora"] = [ALTURAS[c] for c in classes]

    del modelo, processador, consulta
    torch.cuda.empty_cache()

    saida = PASTA / "execucoes_novas_4b" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    saida.mkdir(parents=True, exist_ok=False)
    completas = sum("erro" not in item for item in revisao)
    (saida / "previsoes.json").write_text(
        json.dumps(revisao, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    for item in revisao:
        foto = IMAGENS / item["nome"]
        with Image.open(foto) as arquivo:
            original = arquivo.convert("RGB")
        item["imagem"] = imagem_embutida(original)
        cantos = np.array(item["cantos"], dtype=np.float32)
        if cantos.shape == (4, 2) and np.isfinite(cantos).all():
            if not item.get("erro"):
                item["entrada_qwen"] = imagem_embutida(foto_com_grade(foto, cantos))
            pixels = cv2.cvtColor(np.asarray(original), cv2.COLOR_RGB2BGR)
            marcada = marcar_grade(pixels, cantos, mostrar_grade="erro" not in item)
            item["grade"] = imagem_embutida(
                Image.fromarray(cv2.cvtColor(marcada, cv2.COLOR_BGR2RGB)),
            )

    template = (PASTA / "galeria_4b.html").read_text(encoding="utf-8")
    revisao[0]["prompt_qwen"] = PROMPT
    html = template.replace("__DADOS__", json.dumps(revisao).replace("<", "\\u003c"))
    galeria = saida / "comparacao_3d.html"
    galeria.write_text(html, encoding="utf-8")
    print(f"Previsões completas: {completas}/{len(fotos)}", flush=True)
    print(f"Galeria: {galeria}", flush=True)


if __name__ == "__main__":
    main()
