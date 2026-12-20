"""Treina o Qwen3-VL-4B nas anotações locais e gera a comparação 3D."""

import argparse
import base64
import hashlib
import json
import random
import sys
from collections import Counter
from contextlib import nullcontext
from datetime import datetime
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image, ImageDraw
from safetensors import safe_open
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration, modeling_utils

PASTA = Path(__file__).resolve().parent
LETRAS = "ABCDEF"
ALTURAS = dict(zip(LETRAS, (0, 20, 50, 90, None, None)))
TESTE = (
    "madrugada_000120s.jpg", "madrugada_000380s.jpg", "madrugada_000540s.jpg",
    "madrugada_000560s.jpg", "madrugada_001340s.jpg", "madrugada_001480s.jpg",
    "manha_022180s.jpg", "manha_022580s.jpg", "manha_022720s.jpg",
)
PROMPT = """Estime a altura da cana em cada célula da grade azul na carroceria.
Comece no canto laranja e avance em direção ao canto verde. Após 24 células,
passe para a próxima fileira em direção à lateral oposta. São seis fileiras.
A: piso exposto. B: cana acima de 0% e até 30% da altura da lateral.
C: cana acima de 30% e abaixo de 75%. D: cana a partir de 75%.
E: célula ilegível. F: célula fora da carroceria.
Classifique cada consulta ? pela célula correspondente na sua fileira."""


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


def carregar_fotos(pasta, *, com_faixas=False):
    exemplos, vistos = {}, set()
    arquivos = sorted(pasta.glob("anotado_*.json"), key=lambda p: (" copy" in p.stem, p.name))
    for arquivo in arquivos:
        dados = json.loads(arquivo.read_bytes())
        foto = pasta / dados["imagem"]
        sha = hashlib.sha256(foto.read_bytes()).hexdigest()
        cantos = np.array(dados["cantos"], dtype=np.float32)
        if (dados["versao"] != 1 or sha != dados["sha256"]
                or (dados["fileiras"], dados["colunas"], len(dados["celulas"])) != (6, 24, 144)
                or cantos.shape != (4, 2) or not np.all((cantos >= 0) & (cantos <= 1))
                or not cv2.isContourConvex(cantos)):
            raise ValueError(f"Anotação incompatível com a foto: {arquivo.name}")
        if sha in vistos:
            continue
        vistos.add(sha)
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
    ausentes = set(TESTE) - exemplos.keys()
    if ausentes:
        raise ValueError(f"Fotos de teste sem anotação: {', '.join(sorted(ausentes))}")
    treino = [exemplo for nome, exemplo in exemplos.items() if nome not in TESTE]
    if not treino:
        raise ValueError("Nenhuma foto de treino disponível.")
    return treino, [exemplos[nome] for nome in TESTE]


def foto_com_grade(foto, cantos):
    with Image.open(foto) as original:
        imagem = original.convert("RGB")
    imagem.thumbnail((768, 768), Image.Resampling.LANCZOS)
    destino = cantos * np.array([imagem.width - 1, imagem.height - 1], dtype=np.float32)
    origem = np.array([(0, 0), (24, 0), (24, 6), (0, 6)], dtype=np.float32)
    matriz = cv2.getPerspectiveTransform(origem, destino)
    lapis = ImageDraw.Draw(imagem)
    linhas = ([(x, 0, x, 6) for x in range(25)] + [(0, y, 24, y) for y in range(7)])
    pontos = np.asarray(linhas, dtype=np.float32).reshape(-1, 1, 2)
    for linha in cv2.perspectiveTransform(pontos, matriz).reshape(-1, 4):
        lapis.line(tuple(map(round, linha)), fill="#279aff", width=1)
    for (x, y), cor in zip(destino[:2], ("#ff8a25", "#36e567")):
        lapis.ellipse((x - 4, y - 4, x + 4, y + 4), fill=cor)
    return imagem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", type=Path, required=True)
    parser.add_argument("--imagens", type=Path, default=PASTA.parent / "imgs_parciais")
    parser.add_argument("--epocas", type=int, default=1)
    parser.add_argument("--max-pixels", type=int, default=262144)
    args = parser.parse_args()
    if args.epocas < 1 or args.max_pixels < 65536:
        parser.error("Use pelo menos uma época e 65.536 pixels.")
    config = args.modelo / "config.json"
    if not config.is_file() or not any(args.modelo.glob("*.safetensors")):
        parser.error("--modelo requer a pasta local do checkpoint em Safetensors.")
    dados = json.loads(config.read_bytes())
    texto = dados.get("text_config", {})
    if (dados.get("model_type"), texto.get("hidden_size"), texto.get("num_hidden_layers")) != (
        "qwen3_vl", 2560, 36
    ):
        parser.error("O checkpoint deve corresponder ao Qwen3-VL-4B.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("O treino requer PyTorch com CUDA e uma GPU com bfloat16.")

    treino, teste = carregar_fotos(args.imagens)
    template = (PASTA / "galeria_4b.html").read_text(encoding="utf-8")
    saida = PASTA / "execucoes_4b" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    saida.mkdir(parents=True, exist_ok=False)
    print(f"Treino: {len(treino)} fotos | teste: {len(teste)} fotos | saída: {saida}", flush=True)
    torch.manual_seed(42)
    sorteio = random.Random(42)
    origem = str(args.modelo.resolve())
    processador = AutoProcessor.from_pretrained(origem, local_files_only=True)
    processador.image_processor.size = {
        **processador.image_processor.size, "longest_edge": args.max_pixels,
    }
    ids = [processador.tokenizer.encode(f" {letra}", add_special_tokens=False)
           for letra in LETRAS + "?"]
    if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != len(ids):
        raise ValueError("Cada classe precisa de um token distinto.")
    tokens = [i[0] for i in ids[:-1]]
    tokens_cuda = torch.tensor(tokens, device="cuda")
    leitura_checkpoint = (
        patch.object(modeling_utils, "safe_open", partial(safe_open, backend="pread"))
        if sys.platform == "win32" else nullcontext()
    )
    with leitura_checkpoint:
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            origem, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="sdpa", quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )
    modelo = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=r".*\.language_model\..*\.(q_proj|v_proj)",
    ))
    modelo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    treinaveis = [p for p in modelo.parameters() if p.requires_grad]
    otimizador = torch.optim.AdamW(treinaveis, lr=2e-4)
    mensagem = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prefixo = processador.apply_chat_template(mensagem, tokenize=False, add_generation_prompt=True)

    consultas, posicoes = [], []
    for fileira in range(1, 7):
        consultas.extend(processador.tokenizer.encode(f"\nFileira {fileira}:", add_special_tokens=False))
        posicoes.extend(range(len(consultas), len(consultas) + 24))
        consultas.extend([ids[-1][0]] * 24)
    consultas = torch.tensor([consultas], device="cuda")
    posicoes = torch.tensor(posicoes, device="cuda")

    contagens = Counter(c for _, _, classes, _ in treino for c in classes if c is not None)
    frequencias = torch.tensor([contagens[c] for c in LETRAS], device="cuda", dtype=torch.float32)
    pesos = (frequencias.max() / frequencias.clamp_min(1)).sqrt().clamp(max=2.5)

    def classificar_celulas(foto, cantos):
        entrada = processador(text=[prefixo], images=[foto_com_grade(foto, cantos)],
                              return_tensors="pt").to("cuda")
        inicio = entrada.input_ids.shape[1]
        entrada["input_ids"] = torch.cat((entrada.input_ids, consultas), dim=1)
        entrada["attention_mask"] = torch.ones_like(entrada.input_ids)
        logits = modelo(**entrada, use_cache=False, logits_to_keep=inicio + posicoes).logits[0]
        return logits.index_select(1, tokens_cuda).float()

    for epoca in range(args.epocas):
        modelo.train()
        sorteio.shuffle(treino)
        for indice, (foto, cantos, classes, _) in enumerate(treino, 1):
            alvos = torch.tensor([LETRAS.index(c) if c else -100 for c in classes], device="cuda")
            otimizador.zero_grad(set_to_none=True)
            logits = classificar_celulas(foto, cantos)
            perda = torch.nn.functional.cross_entropy(logits, alvos, weight=pesos, ignore_index=-100)
            perda.backward()
            torch.nn.utils.clip_grad_norm_(treinaveis, 1.0, error_if_nonfinite=True)
            otimizador.step()
            print(f"Época {epoca + 1} | {indice}/{len(treino)} | {foto.name} | perda {perda.item():.4f}")
    modelo.save_pretrained(saida / "adaptador")

    modelo.eval()
    revisao = []
    with torch.inference_mode():
        for foto, cantos, classes, alturas in teste:
            print(f"Prevendo {foto.name}", flush=True)
            previsao = [LETRAS[i] for i in classificar_celulas(foto, cantos).argmax(-1).tolist()]
            pares = [(a, p) for a, p in zip(classes, previsao, strict=True) if a is not None]
            revisao.append({"nome": foto.name, "anotacao": alturas, "previsto": [ALTURAS[c] for c in previsao],
                            "classes_anotadas": classes, "classes_previstas": previsao,
                            "acertos": sum(a == p for a, p in pares), "total": len(pares)})
    (saida / "avaliacao.json").write_text(json.dumps(revisao, indent=2, ensure_ascii=False), encoding="utf-8")
    grades_distintas = len({tuple(item["classes_previstas"]) for item in revisao})
    classe_majoritaria = max(LETRAS, key=contagens.__getitem__)
    resumo = {
        "grades_distintas": grades_distintas,
        "total_fotos": len(revisao),
        "classes_previstas": dict(Counter(c for item in revisao for c in item["classes_previstas"])),
        "acertos": sum(item["acertos"] for item in revisao),
        "total_celulas_anotadas": sum(item["total"] for item in revisao),
        "classe_majoritaria_no_treino": classe_majoritaria,
        "acertos_previsao_constante": sum(
            c == classe_majoritaria for item in revisao for c in item["classes_anotadas"]
        ),
    }
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")
    print(f"Grades distintas: {grades_distintas}/{len(revisao)} | "
          f"acertos: {resumo['acertos']}/{resumo['total_celulas_anotadas']} | "
          f"referência constante: {resumo['acertos_previsao_constante']}", flush=True)
    for item, (foto, _, _, _) in zip(revisao, teste, strict=True):
        item["imagem"] = "data:image/jpeg;base64," + base64.b64encode(foto.read_bytes()).decode("ascii")
    html = template.replace("__DADOS__", json.dumps(revisao, ensure_ascii=False).replace("<", "\\u003c"))
    galeria = saida / "comparacao_3d.html"
    galeria.write_text(html, encoding="utf-8")
    print(f"Galeria: {galeria}", flush=True)


if __name__ == "__main__":
    main()
