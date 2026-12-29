# Estimativa espacial de carga de cana

Projeto experimental de visão computacional para estimar a altura e a distribuição
da cana na carroceria de caminhões a partir de fotografias.

## Resultados de 29/12/2026

Nas 14 fotos avaliadas, o **Qwen3-VL-4B com classificador espacial**
acertou 1.597 das 2.016 células. O modelo acertou todas as 144 células
de carga alta e 11 das 55 células de carga intermediária.

| Modelo | Acurácia por célula | Erro médio de altura | Erro médio fora da faixa | Cobertura de altura |
|---|---:|---:|---:|---:|
| Qwen original | 1,34% | 23,89 pp | 19,99 pp | 5,12% |
| QLoRA 4B | 59,57% | 12,55 pp | 10,05 pp | 95,37% |
| Espacial 4B | 79,22% | 2,79 pp | 1,14 pp | 90,87% |

O erro médio considera apenas as células com altura anotada e prevista.
O QLoRA cobriu 4,50 pontos percentuais a mais dessas células que o
modelo espacial. O Qwen original forneceu altura para apenas 5,12% delas.

[Resumo das métricas](fine_tuning/execucoes_comparativas_4b/20261229-140702-292860/resumo.json) ·
[Avaliação por célula](fine_tuning/execucoes_comparativas_4b/20261229-140702-292860/avaliacao.json)

## Comparações salvas

As duas galerias abaixo usam os quatro cantos anotados da carroceria.
Cada linha apresenta os resultados do modelo espacial no respectivo conjunto.

| Galeria | Modelos comparados com a anotação | Acurácia por célula | Erro médio de altura | Cobertura de altura |
|---|---|---:|---:|---:|
| [18/12/2026 · 9 fotos](fine_tuning/execucoes_espaciais_4b/20261218-225707-889033/comparacao_3d.html) | QLoRA e espacial | 95,52% | 1,59 pp | 97,36% |
| [27/12/2026 · 14 fotos](fine_tuning/execucoes_comparativas_4b/20261227-234149-440820/comparacao_3d.html) | Qwen original, QLoRA e espacial | 79,12% | 2,90 pp | 90,87% |

### Onde revisar a altura

Na avaliação de 27/12, 55 células tinham anotação de carga intermediária.
O espacial forneceu altura para 52 delas. Em 44, a previsão ficou abaixo
do mínimo anotado. A previsão ficou, em média, 11,60 pontos percentuais
abaixo do ponto médio da anotação nessas 52 células.

Para conferir um caso na galeria, abra `a711094b-d995-541a-ae69-944fc4a8236c.png`.
Na coluna 22, as fileiras 2 e 3 têm ponto médio anotado de 45% da lateral.
O modelo estimou 15,06% e 15,70%, respectivamente. Já na carga alta,
as 144 previsões ficaram dentro da faixa anotada.

Os valores podem ser conferidos na [avaliação por célula](fine_tuning/execucoes_comparativas_4b/20261227-234149-440820/avaliacao.json).

## Sumário

- [Resultados do modelo](#melhor-modelo-atual)
- [Arquitetura](#arquitetura)
- [Organização do projeto](#organização-do-projeto)
- [Anotar novas fotos](#anotar-novas-fotos)
- [Treinar e avaliar o modelo](#reproduzir-o-treinamento)
- [Classificar uma foto com o modelo treinado](#inferir-com-o-classificador-já-treinado)

## Melhor modelo atual

O modelo de referência do projeto é o **Qwen3-VL-4B com classificador espacial**,
avaliado em 18/12/2026. Ele acertou 1.238 de 1.296 células nas nove fotos
reservadas para comparação.

| Métrica | QLoRA 4B | Modelo espacial 4B |
|---|---:|---:|
| Acurácia | 77,70% | 95,52% |
| Erro médio de altura | 13,30 pp | 1,59 pp |
| Erro médio fora da faixa anotada | 10,37 pp | 0,27 pp |
| Cobertura de altura | 95,64% | 97,36% |
| Acerto em piso exposto | 52,91% | 92,38% |
| Acerto em carga baixa | 53,85% | 73,08% |
| Acerto em carga alta | 94,97% | 100,00% |

O erro de altura é medido em pontos percentuais da altura da lateral da
carroceria, nas células em que existem tanto anotação quanto previsão de altura.
A cobertura é a porcentagem das células com altura anotada para as quais
o modelo forneceu uma altura. O erro fora da faixa vale zero quando a previsão
está dentro do intervalo anotado. Nos demais casos, mede a distância até
o limite mais próximo.

### Resultado salvo

- [Galeria comparativa 3D](fine_tuning/execucoes_espaciais_4b/20261218-225707-889033/comparacao_3d.html).
- [Resumo das métricas](fine_tuning/execucoes_espaciais_4b/20261218-225707-889033/resumo.json).
- [Previsões por célula](fine_tuning/execucoes_espaciais_4b/20261218-225707-889033/avaliacao.json).
- [Classificador treinado](fine_tuning/execucoes_espaciais_4b/20261218-225707-889033/classificador.pt).

## Origem do modelo

O projeto usa o checkpoint oficial [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
da Qwen, licenciado sob Apache 2.0, na revisão
`ebb281ec70b05090aa6165b016eac8ec08e71b17`.
Os pesos locais estão em `pesos_4b/`.

O Qwen possui um encoder visual e um modelo de linguagem. Neste experimento
usamos somente o encoder visual, com seus pesos congelados em bfloat16.
O classificador espacial é uma rede criada e treinada neste projeto,
com aproximadamente 585 mil parâmetros treináveis.

## Arquitetura

```mermaid
flowchart TD
    A[Foto original e quatro cantos] --> B[Foto original]
    A --> C[Vista retificada 1152 × 288]
    B --> D[Encoder visual congelado]
    C --> D
    D --> E[Características locais 5120 × 6 × 24]
    D --> F[Contexto global 5120]
    E --> G[Projeção local para 48 canais]
    F --> H[Projeção global para 48 canais]
    G --> I[Convoluções espaciais 3 × 3]
    H --> I
    I --> J[Visibilidade]
    I --> K[Piso ou cana]
    I --> L[Altura percentual]
    J --> M[Grade de 144 células]
    K --> M
    L --> M
```

### 1. Retificação da carroceria

Os quatro cantos anotados permitem calcular uma transformação de perspectiva
com OpenCV. A imagem retificada possui 1.152 × 288 pixels, organizados na
proporção da grade de seis fileiras e 24 colunas.

A foto original fornece o contexto da cena, incluindo laterais, iluminação
e regiões próximas da carroceria. A vista retificada facilita a associação
entre as características visuais e as células.

### 2. Extração das características visuais

O encoder visual do Qwen usa 24 blocos Transformer. A saída utilizada contém
2.560 características por posição do mapa visual.

Para cada célula da grade, o código amostra quatro pontos internos e calcula
a média das características por interpolação bilinear. A concatenação dos
vetores da foto original e da vista retificada produz 5.120 características
por célula. Também são calculadas 5.120 características de contexto global.

As características são normalizadas e armazenadas em cache em float16.
Os 39 arquivos do primeiro experimento ocupam aproximadamente 58 MB.
Isso permite repetir o treinamento do classificador sem executar novamente
o encoder para imagens e configurações já processadas.

### 3. Classificador espacial

A rede projeta as características locais e globais para 48 canais cada.
Esses 96 canais passam por duas convoluções espaciais de tamanho 3 × 3,
com 64 canais intermediários, normalização, GELU e dropout.

As convoluções permitem usar informações das células vizinhas. A rede
produz cinco valores por célula, organizados em três decisões:

1. Visibilidade — legível, ilegível ou fora da carroceria.
2. Presença de cana — piso exposto ou cana.
3. Altura — um valor contínuo entre 0% e 100% da altura da lateral.

Se a célula for legível e o modelo identificar piso, sua altura será zero.
Regiões ilegíveis ou fora da carroceria recebem `null`.

### 4. Treinamento supervisionado

O treinamento usa as classes e as faixas de altura anotadas manualmente.
A função de perda combina:

- Entropia cruzada para visibilidade, com ponderação das classes.
- Entropia cruzada binária para presença de cana nas células legíveis.
- Erro de altura nas células com cana, penalizando a distância até a faixa
  anotada e aplicando uma penalidade menor pela distância ao ponto médio.

A execução de referência usa 40 épocas, lotes de quatro fotos, AdamW,
taxa de aprendizado de 0,0005 e semente 42.

## Organização do projeto

| Caminho | Responsabilidade |
|---|---|
| `imgs_parciais/` | Fotos e anotações JSON. |
| `novas_imagens/` | Fotos disponíveis para novos testes. |
| `dataset/` e `exemplos/` | Imagens e anotações de referência. |
| `pesos_4b/` | Checkpoint oficial do Qwen3-VL-4B-Instruct. |
| `rotulagem_carga/` | Anotador de carrocerias e alturas. |
| `fine_tuning/treinar_espacial_4b.py` | Extração visual, classificador, treino e avaliação. |
| `fine_tuning/treinar_4b_qlora.py` | Treinamento QLoRA. |
| `fine_tuning/anotacoes.py` | Leitura, validação e divisão das fotos de treino e teste. |
| `fine_tuning/caminhos.py` | Caminhos compartilhados dos experimentos. |
| `fine_tuning/cache_visao_4b/` | Características visuais extraídas e reutilizáveis. |
| `fine_tuning/galeria_4b.html` | Template da comparação visual. |
| `fine_tuning/execucoes_espaciais_4b/` | Classificadores e resultados espaciais. |
| `fine_tuning/execucoes_4b/` | Adaptadores e resultados das rodadas QLoRA. |

## Como usar

Execute os comandos no PowerShell, na raiz do projeto, com a `.venv` ativa.
O treinamento requer CUDA com suporte a bfloat16 e os pesos locais do Qwen.

### Abrir o resultado de referência

```powershell
Invoke-Item .\fine_tuning\execucoes_espaciais_4b\20261218-225707-889033\comparacao_3d.html
```

### Reproduzir o treinamento

```powershell
python -X faulthandler -u .\fine_tuning\treinar_espacial_4b.py --modelo .\pesos_4b --epocas 40
```

O script lê diretamente as anotações de `imgs_parciais`, identifica as nove
fotos de teste definidas na constante `TESTE` e usa as demais para treinamento.
O relatório QLoRA anterior é carregado para produzir a comparação visual.
É possível indicar outro relatório compatível com `--qlora`.

Ao concluir, o terminal informa a pasta da nova execução, contendo:

- `classificador.pt` — pesos da rede espacial.
- `comparacao_3d.html` — anotação, QLoRA e modelo espacial lado a lado.
- `avaliacao.json` — estimativas e referências das 144 células de cada foto.
- `resumo.json` — métricas comparativas e histórico da perda.

### Anotar novas fotos

```powershell
python -u .\rotulagem_carga\servir.py --abrir
```

Marque os quatro cantos na ordem cabine, traseira na mesma lateral,
traseira na lateral oposta e cabine na lateral oposta.
Anote o piso, as faixas percentuais de altura e as regiões sem leitura.
Salve o JSON correspondente à foto.

### Inferir com o classificador já treinado

O script de treinamento oferece suas funções de inferência como API Python.
Este exemplo usa o checkpoint espacial de referência e uma foto com os
quatro cantos marcados, imprimindo a grade de alturas em JSON.

```powershell
@'
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "fine_tuning")
from treinar_espacial_4b import (
    checkpoint_visual, carregar_visao, extrair_foto,
    ClassificadorEspacial, prever,
)

pasta = Path("pesos_4b")
checkpoint = Path("fine_tuning/execucoes_espaciais_4b/20261218-225707-889033/classificador.pt")
anotacao = Path("imgs_parciais/anotado_manha_022180s.json")
dados = json.loads(anotacao.read_bytes())
foto = anotacao.parent / dados["imagem"]
if hashlib.sha256(foto.read_bytes()).hexdigest() != dados["sha256"]:
    raise ValueError("A foto e a anotacao nao correspondem.")

cantos = np.array(dados["cantos"], dtype=np.float32)
dispositivo = torch.device("cuda")
salvo = torch.load(checkpoint, map_location="cpu", weights_only=True)
config, arquivos = checkpoint_visual(pasta)
encoder, processador = carregar_visao(pasta, config, arquivos, dispositivo)
processador.size = {**processador.size, "longest_edge": salvo["max_pixels"]}
atributos = extrair_foto(encoder, processador, foto, cantos, dispositivo)

modelo = ClassificadorEspacial(salvo["dimensao"]).to(dispositivo)
modelo.load_state_dict(salvo["estado"])
modelo.eval()
classes, alturas = prever(modelo, atributos, dispositivo)
print(json.dumps({
    "imagem": foto.name,
    "categorias": [classes[i:i+24] for i in range(0, 144, 24)],
    "alturas_percentuais": [alturas[i:i+24] for i in range(0, 144, 24)],
}, indent=2))
'@ | python -
```

A inferência usa a fotografia e os quatro cantos. Os rótulos de altura
servem para treinamento supervisionado e avaliação.

## Ambiente utilizado

- Python 3.12.
- PyTorch 2.9.1 com CUDA 12.8 e torchvision 0.24.1.
- Transformers 4.57.6.
- PEFT 0.18.1 e Accelerate 1.12.0.
- bitsandbytes 0.49.2 e Safetensors 0.8.0.

Para preparar outra máquina, a instalação deve incluir PyTorch com CUDA,
as dependências acima e os pacotes de `requirements.txt`.
O checkpoint oficial completo ocupa cerca de 8,89 GB.

## Limitações e próximos testes

O conjunto de referência de 18/12 contém 39 fotos distintas, sendo 30 de
treino e nove de teste. As anotações utilizadas incluem rascunhos e ainda não possuem IDs
de passagem preenchidos. As nove fotos já orientaram escolhas de arquitetura.
O resultado deve ser confirmado em novas carretas e passagens independentes.

As nove fotos de referência não contêm células anotadas como carga média
ou ilegível. A avaliação de 29/12 inclui 55 células de carga intermediária.
Ainda é preciso confirmar o desempenho em passagens independentes.

O modelo estima a altura relativa da cana a partir de evidências visuais.
A validação física da altura, do volume e da massa requer medições de
referência adicionais. A localização automática dos quatro cantos também
é uma etapa futura.
