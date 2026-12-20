Sim, utilizamos o Qwen3-VL-4B no modelo campeão. Porém, **aproveitamos especificamente sua capacidade de visão e desenvolvemos uma rede neural própria para estimar a carga de cana.**

Essa técnica é chamada de **aprendizado por transferência com extração de características e encoder congelado**.

## 1. O que exatamente criamos?

O nosso modelo campeão é composto por duas redes neurais.

| Componente | Origem | Treinamos? |
|---|---|---|
| Encoder visual do Qwen3-VL-4B | Qwen | Não |
| Classificador espacial | Desenvolvido por nós em PyTorch | Sim |

A arquitetura funciona assim:

```mermaid
flowchart TD
    A[Fotografia da carroceria] --> B[Encoder visual do Qwen 4B]
    B --> C[Características visuais]
    C --> D[Nossa rede neural espacial]
    D --> E[Estimativa de carga em 144 células]
    style B fill:#dbeafe,stroke:#2563eb,color:#111
    style D fill:#dcfce7,stroke:#16a34a,color:#111
```

O componente azul aproveita o conhecimento visual do Qwen. O componente verde foi construído e treinado especificamente para nosso problema.

## 2. O que aproveitamos do Qwen?

O Qwen3-VL-4B possui dois grandes componentes.

| Componente | Função |
|---|---|
| Encoder visual | Interpretar imagens |
| Modelo de linguagem | Processar informações e produzir respostas textuais |

Imagine que apresentamos ao Qwen uma fotografia de uma carroceria. Seu encoder transforma as regiões da imagem em representações numéricas que carregam informações visuais.

Em um exemplo didático:

| Região da imagem | Textura fibrosa | Superfície metálica | Presença de bordas |
|---|---:|---:|---:|
| Cana | 0,95 | 0,10 | 0,60 |
| Piso exposto | 0,08 | 0,92 | 0,15 |

Na implementação real, temos **2.560 características por posição do mapa visual**. As características são aprendidas pelo Qwen e possuem representações muito mais complexas.

Aproveitamos essas informações como entrada para nossa própria rede.

## 3. Como construímos nossa rede neural?

Utilizamos a biblioteca **PyTorch**, que permite criar, combinar e treinar camadas de redes neurais.

Nossa rede é uma arquitetura convolucional com aproximadamente **585 mil parâmetros treináveis**.

Ela recebe características de duas imagens.

- Fotografia original.
- Fotografia da carroceria com a perspectiva corrigida.

```mermaid
flowchart TD
    A[Foto original] --> C[Encoder Qwen]
    B[Foto retificada] --> D[Encoder Qwen]
    C --> E[2560 características]
    D --> F[2560 características]
    E --> G[5120 características por célula]
    F --> G
    G --> H[Nossa rede convolucional]
    H --> I[Previsão da carga]
```

Nossa rede aprende a interpretar essas características, considerando também as células vizinhas.

Por exemplo, imagine a seguinte distribuição de evidências visuais de cana:

```text
0,90   0,85   0,92
0,88  [0,30]  0,93
0,91   0,87   0,95
```

A célula central pode estar escura devido a uma sombra. A rede consegue considerar as informações das regiões ao redor para melhorar sua interpretação.

Essa é uma das razões pelas quais utilizamos **convoluções espaciais**.

## 4. O que nossa rede aprende a prever?

Desenvolvemos a arquitetura para responder três perguntas sobre cada célula.

```mermaid
flowchart TD
    A[Célula da carroceria] --> B{É legível?}
    B -->|Sim| C{Possui cana?}
    B -->|Não| D[Altura indeterminada]
    C -->|Não| E[Altura 0%]
    C -->|Sim| F[Estimar altura percentual]
```

Por exemplo:

| Célula | Visibilidade | Presença de cana | Altura final |
|---|---|---|---:|
| 1 | Legível | Não | 0% |
| 2 | Legível | Sim | 23,54% |
| 3 | Legível | Sim | 86,72% |
| 4 | Ilegível | Indeterminada | — |

Isso combina dois tipos de aprendizado de máquina.

- **Classificação**, para identificar visibilidade e presença de cana.
- **Regressão**, para estimar o valor contínuo da altura.

## 5. Como treinamos essa rede?

Utilizamos 30 fotografias anotadas, cada uma com 144 células possíveis.

Durante o treinamento:

1. O Qwen extrai as características visuais da fotografia.
2. Nossa rede utiliza essas características para prever as alturas.
3. Comparamos as previsões com as anotações humanas.
4. Calculamos o erro.
5. Atualizamos os parâmetros da nossa rede utilizando o otimizador AdamW.

Repetimos o processo durante 40 épocas, mantendo os pesos originais do Qwen congelados.

**Todo o aprendizado específico sobre a altura da cana acontece nos parâmetros da rede que desenvolvemos.**

## 6. Quais bibliotecas utilizamos?

| Biblioteca | Utilização |
|---|---|
| PyTorch | Construção e treinamento da nossa rede neural |
| Transformers | Carregamento e utilização do encoder visual do Qwen |
| OpenCV | Correção de perspectiva da carroceria |
| NumPy | Manipulação de matrizes e coordenadas |
| Pillow | Processamento das imagens |
| Safetensors | Carregamento dos pesos originais |

Nossa arquitetura está implementada no arquivo [treinar_espacial_4b.py](fine_tuning/treinar_espacial_4b.py), na classe `ClassificadorEspacial`.

## 7. Qual é a diferença para o QLoRA?

| Característica | QLoRA | Nosso modelo campeão |
|---|---|---|
| Técnica | Adaptação do modelo de linguagem | Extração visual e rede própria |
| Saída | Categorias de carga | Categorias e alturas contínuas |
| Acurácia | 77,70% | **95,52%** |
| Erro médio de altura | 13,30 pp | **1,59 pp** |

O QLoRA foi um experimento independente. O modelo campeão foi treinado sem utilizar seus adaptadores.

## 8. Como podemos chamar nosso modelo?

Tecnicamente, podemos descrevê-lo como:

**Modelo híbrido de visão computacional, composto pelo encoder visual pré-treinado do Qwen3-VL-4B e uma rede neural convolucional espacial personalizada, treinada de forma supervisionada para estimar alturas de carga.**

Desenvolvemos uma arquitetura especializada que aproveita o conhecimento visual de um modelo de grande porte e aprende a resolver um problema muito específico utilizando nossas próprias anotações.
