"""Empacota as fotos em um anotador local, sem dependências externas."""

import argparse
import base64
import hashlib
import json
from pathlib import Path


PASTA = Path(__file__).resolve().parent
FORMATOS = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp"}


def imagem(arquivo):
    conteudo = arquivo.read_bytes()
    formato = FORMATOS[arquivo.suffix.lower()]
    codificado = base64.b64encode(conteudo).decode("ascii")
    return {
        "nome": arquivo.name,
        "src": f"data:image/{formato};base64,{codificado}",
        "sha256": hashlib.sha256(conteudo).hexdigest(),
    }


def argumentos_imagens(parser):
    parser.add_argument("--imagens", type=Path, default=PASTA.parent / "imgs_parciais")
    parser.add_argument("--vazia", type=Path)
    parser.add_argument("--cheia", type=Path)


def listar_fotos(pasta):
    return [imagem(p) for p in sorted(pasta.iterdir())
            if p.is_file() and p.suffix.lower() in FORMATOS]


def montar_pacote(args, parser):
    if not args.imagens.is_dir():
        parser.error(f"Pasta de imagens ausente: {args.imagens}")
    fotos = listar_fotos(args.imagens)
    if not fotos:
        parser.error("Nenhuma foto PNG, JPEG ou WebP encontrada.")
    referencias = {}
    for tipo, arquivo in (("vazia", args.vazia), ("cheia", args.cheia)):
        if arquivo is None:
            continue
        if not arquivo.is_file() or arquivo.suffix.lower() not in FORMATOS:
            parser.error(f"Foto de referência inválida: {arquivo}")
        referencias[tipo] = imagem(arquivo)
    return {"fotos": fotos, "referencias": referencias, "pasta": args.imagens.resolve().name}


def montar_pagina(pacote):
    codigo = (PASTA / "anotador.template").read_text(encoding="utf-8")
    dados = json.dumps(pacote, ensure_ascii=True).replace("<", "\\u003c")
    return codigo.replace("/* __PACOTE__ */ null", dados, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    argumentos_imagens(parser)
    parser.add_argument("--saida", type=Path, default=PASTA / "classificar_carga.html")
    args = parser.parse_args()
    pacote = montar_pacote(args, parser)
    args.saida.write_text(montar_pagina(pacote), encoding="utf-8")
    print(f"{len(pacote['fotos'])} fotos em {args.saida.resolve()}")


if __name__ == "__main__":
    main()
