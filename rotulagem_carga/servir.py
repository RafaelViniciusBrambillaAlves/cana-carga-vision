"""Abre o anotador local e grava um JSON ao lado de cada foto."""

import argparse
import base64
import hashlib
import json
import os
import tempfile
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from gerar import argumentos_imagens, listar_fotos, montar_pacote, montar_pagina


FILEIRAS = 6
COLUNAS = 24


def numero(valor, minimo, maximo):
    return type(valor) in (int, float) and minimo <= valor <= maximo


def contorno_valido(cantos):
    if not isinstance(cantos, list) or len(cantos) != 4 or not all(
        isinstance(ponto, list) and len(ponto) == 2 and all(numero(x, 0, 1) for x in ponto)
        for ponto in cantos
    ):
        return False
    giros = []
    for i, (x, y) in enumerate(cantos):
        bx, by = cantos[(i + 1) % 4]
        cx, cy = cantos[(i + 2) % 4]
        giros.append((bx - x) * (cy - y) - (by - y) * (cx - x))
    return min(giros) > 1e-6 or max(giros) < -1e-6


def celula_valida(celula):
    if celula is None:
        return True
    if not isinstance(celula, dict):
        return False
    tipo = celula.get("tipo")
    if tipo in ("incerto", "ilegivel", "fora"):
        return set(celula) == {"tipo"}
    if tipo not in ("piso", "faixa") or set(celula) != {"tipo", "minimo", "maximo"}:
        return False
    a, b = celula["minimo"], celula["maximo"]
    if type(a) is not int or type(b) is not int:
        return False
    return a == b == 0 if tipo == "piso" else 1 <= a <= b <= 100


def validar(dados):
    celulas = dados.get("celulas")
    aprovado = dados.get("aprovado")
    passagem = dados.get("passagem")
    cantos = dados.get("cantos")
    if not (isinstance(passagem, str) and len(passagem) <= 200 and type(aprovado) is bool
            and isinstance(celulas, list) and len(celulas) == FILEIRAS * COLUNAS
            and all(celula_valida(c) for c in celulas)
            and (contorno_valido(cantos) or (cantos is None and not any(celulas)))):
        raise ValueError("Contorno, passagem ou rótulos inválidos.")
    if aprovado and not (all(celulas) and any(c["tipo"] == "faixa" for c in celulas)):
        raise ValueError("A anotação ainda não pode ser aprovada.")
    return {"passagem": passagem, "cantos": cantos, "celulas": celulas, "aprovado": aprovado}


def gravar_atomico(caminho, conteudo):
    temporario = None
    try:
        with tempfile.NamedTemporaryFile(dir=caminho.parent, delete=False) as arquivo:
            temporario = Path(arquivo.name)
            arquivo.write(conteudo)
            arquivo.flush()
            os.fsync(arquivo.fileno())
        temporario.replace(caminho)
    finally:
        if temporario is not None:
            temporario.unlink(missing_ok=True)


def arquivos_de_saida(pasta, fotos):
    nomes = Counter(Path(foto["nome"]).stem.casefold() for foto in fotos)
    arquivos = {}
    usados = set()
    for foto in fotos:
        nome = foto["nome"]
        stem = Path(nome).stem
        sufixo = stem if nomes[stem.casefold()] == 1 else nome
        candidato = f"anotado_{sufixo}.json"
        indice = 2
        while candidato.casefold() in usados:
            candidato = f"anotado_{sufixo}_{indice}.json"
            indice += 1
        usados.add(candidato.casefold())
        arquivos[nome] = pasta / candidato
    return arquivos


def ler_arquivo(caminho, foto):
    if not caminho.exists():
        return None, None
    conteudo = caminho.read_bytes()
    dados = json.loads(conteudo)
    if (not isinstance(dados, dict) or dados.get("imagem") != foto["nome"]
            or dados.get("sha256") != foto["sha256"] or dados.get("versao") != 1
            or dados.get("fileiras") != FILEIRAS or dados.get("colunas") != COLUNAS):
        raise ValueError(f"{caminho.name} não corresponde a esta foto.")
    return validar(dados), hashlib.sha256(conteudo).hexdigest()


def criar_handler(pacote, pasta):
    fotos = {foto["nome"]: foto for foto in pacote["fotos"]}
    fotos_por_hash = {foto["sha256"]: foto for foto in pacote["fotos"]}
    arquivos = arquivos_de_saida(pasta, pacote["fotos"])

    class Handler(BaseHTTPRequestHandler):
        def responder(self, status, conteudo, tipo):
            self.send_response(status)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(conteudo)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(conteudo)

        def responder_json(self, status, dados):
            self.responder(status, json.dumps(dados, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8")

        def do_GET(self):
            nonlocal fotos, fotos_por_hash, arquivos
            if self.path == "/":
                try:
                    atualizadas = listar_fotos(pasta)
                    arquivos = arquivos_de_saida(pasta, atualizadas)
                except OSError as erro:
                    self.responder_json(500, {"erro": f"Não foi possível ler a pasta de imagens: {erro}"})
                    return
                fotos = {foto["nome"]: foto for foto in atualizadas}
                fotos_por_hash = {foto["sha256"]: foto for foto in atualizadas}
                fotos_web = [{**foto, "src": f"/foto/{foto['sha256']}"} for foto in atualizadas]
                pagina = montar_pagina({**pacote, "fotos": fotos_web, "salvarNoDisco": True}).encode("utf-8")
                self.responder(200, pagina, "text/html; charset=utf-8")
                return
            if self.path.startswith("/foto/"):
                identificador = self.path.removeprefix("/foto/")
                foto = (next(iter(fotos.values()), None) if identificador == "0"
                        else fotos_por_hash.get(identificador))
                if foto:
                    cabecalho, dados = foto["src"].split(",", 1)
                    tipo = cabecalho.removeprefix("data:").removesuffix(";base64")
                    self.responder(200, base64.b64decode(dados), tipo)
                    return
                self.responder_json(404, {"erro": "Foto inexistente."})
                return
            if self.path != "/api/anotacoes":
                self.responder_json(404, {"erro": "Endereço inexistente."})
                return
            anotacoes, conflitos = {}, {}
            for nome, foto in fotos.items():
                try:
                    dados, versao = ler_arquivo(arquivos[nome], foto)
                    if dados is not None:
                        anotacoes[nome] = {"dados": dados, "versao": versao}
                except (ValueError, OSError) as erro:
                    conflitos[nome] = str(erro)
            self.responder_json(200, {"anotacoes": anotacoes, "conflitos": conflitos,
                                      "arquivos": {nome: p.name for nome, p in arquivos.items()}})

        def do_POST(self):
            if self.path != "/api/anotacoes":
                self.responder_json(404, {"erro": "Endereço inexistente."})
                return
            try:
                tamanho = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < tamanho <= 32000:
                    raise ValueError("Formato ou tamanho inválido.")
                entrada = json.loads(self.rfile.read(tamanho))
                if not isinstance(entrada, dict):
                    raise ValueError("Formato inválido.")
                nome = entrada.get("imagem")
                foto = fotos.get(nome) if isinstance(nome, str) else None
                if not foto or entrada.get("sha256") != foto["sha256"]:
                    raise ValueError("Foto inválida.")
                dados = validar(entrada)
            except (ValueError, RecursionError) as erro:
                self.responder_json(400, {"erro": str(erro)})
                return
            try:
                caminho = arquivos[nome]
                _, versao = ler_arquivo(caminho, foto)
                if versao != entrada.get("versao_disco"):
                    self.responder_json(409, {"erro": "O arquivo mudou no disco. Confira a outra aba antes de editar."})
                    return
                conteudo = (json.dumps({"versao": 1, "imagem": nome, "sha256": foto["sha256"],
                                        "fileiras": FILEIRAS, "colunas": COLUNAS, **dados},
                                       ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                gravar_atomico(caminho, conteudo)
                self.responder_json(200, {"arquivo": caminho.name, "versao": hashlib.sha256(conteudo).hexdigest()})
            except ValueError as erro:
                self.responder_json(409, {"erro": str(erro)})
            except OSError as erro:
                self.responder_json(500, {"erro": str(erro)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    argumentos_imagens(parser)
    parser.add_argument("--porta", type=int, default=8765)
    parser.add_argument("--abrir", action="store_true", help="Abre o anotador no navegador.")
    args = parser.parse_args()
    pacote = montar_pacote(args, parser)
    pasta = args.imagens.resolve()
    with HTTPServer(("127.0.0.1", args.porta), criar_handler(pacote, pasta)) as servidor:
        endereco = f"http://127.0.0.1:{servidor.server_port}/"
        print(f"Anotador em {endereco}", flush=True)
        print(f"Anotações salvas em {pasta}", flush=True)
        if args.abrir:
            webbrowser.open(endereco)
        try:
            servidor.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
