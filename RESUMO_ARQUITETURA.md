Utilizamos o encoder visual do Qwen3-VL-4B como extrator de
características e desenvolvemos **duas redes neurais próprias**.
Uma localiza os quatro cantos da carroceria e a outra estima
a distribuição da carga de cana.

Essa técnica é chamada de **aprendizado por transferência com extração de características e encoder congelado**.

## 1. O que exatamente criamos?

O modelo integrado é composto por três redes neurais,
com duas delas treinadas neste projeto.

| Componente | Origem | Treinamos? |
|---|---|---|
| Encoder visual do Qwen3-VL-4B | Qwen | Congelamos os pesos originais |
| Localizador da carroceria | Desenvolvido por nós em PyTorch | Sim, 80 épocas |
| Classificador espacial de carga | Desenvolvido por nós em PyTorch | Sim, 40 épocas |

A arquitetura funciona assim:

```mermaid
flowchart TD
    A[Fotografia da carroceria] --> B[Encoder visual do Qwen 4B]
    B --> C[Mapa visual original]
    C --> D[Nossa rede localizadora]
    D --> E[Quatro cantos previstos]
    E --> F[Correção de perspectiva e grade]
    A --> F
    F --> G[Vista retificada]
    G --> H[Mesmo encoder visual Qwen 4B]
    H --> I[Mapa visual retificado]
    C --> J[Características por célula]
    E --> J
    I --> J
    J --> K[Nossa rede espacial de carga]
    K --> L[Estimativa de carga em 144 células]
    style B fill:#dbeafe,stroke:#2563eb,color:#111
    style H fill:#dbeafe,stroke:#2563eb,color:#111
    style D fill:#dcfce7,stroke:#16a34a,color:#111
    style K fill:#dcfce7,stroke:#16a34a,color:#111
```

Os componentes azuis representam duas chamadas ao mesmo encoder.
Os componentes verdes representam as duas redes próprias treinadas.

O localizador produz quatro coordenadas que a etapa de estimativa
de carga utiliza para determinar onde está a carroceria.
Com cantos fornecidos manualmente, podemos utilizar diretamente
o classificador espacial, como no experimento de referência.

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

Aproveitamos essas informações como entrada tanto para a rede
localizadora quanto para a rede de carga. O encoder é carregado
uma única vez e seus pesos permanecem congelados.

## 3. Como construímos nossa rede neural de carga?

Utilizamos a biblioteca **PyTorch**, que permite criar, combinar e treinar camadas de redes neurais.

O `ClassificadorEspacial` é uma arquitetura convolucional com
aproximadamente **585 mil parâmetros treináveis**.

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

### 3.1. Como nossa segunda rede encontra os cantos?

O `LocalizadorCarroceria` é uma rede convolucional com aproximadamente
189 mil parâmetros treináveis. Ele utiliza o mapa visual extraído
pelo Qwen da foto original.

```mermaid
flowchart LR
    A[Mapa Qwen: 2560 características] --> B[Interpolação para 28 × 48]
    B --> C[Projeção para 48 canais]
    C --> D[Adicionar coordenadas X e Y]
    D --> E[Convoluções espaciais]
    E --> F[Quatro mapas de probabilidade]
    F --> G[Quatro pares de coordenadas X e Y]
```

Cada mapa indica as posições mais prováveis de um dos quatro
cantos. A rede calcula a média ponderada das coordenadas de cada
mapa para produzir quatro pontos contínuos, normalizados entre zero e um.

### 3.2. Como a rede de carga utiliza os cantos?

A rede de carga depende diretamente da localização produzida
pela rede de cantos por meio da preparação de sua entrada.

1. O encoder processa a foto original.
2. A rede localizadora prevê os quatro cantos.
3. O OpenCV corrige a perspectiva, criando uma vista de 1.152 × 288
   pixels.
4. O mesmo encoder processa a vista retificada.
5. Os cantos permitem projetar a grade de 6 × 24 células sobre a foto
   original e amostrar características nos dois mapas visuais.
6. Para cada célula, o código concatena 2.560 características da
   foto original e 2.560 da vista retificada.
7. A rede de carga recebe essas 5.120 características por célula,
   além do contexto global das duas vistas, e prevê a carga.

O mapa visual original é reaproveitado na etapa de carga.
Assim, a localização e a estimativa utilizam o mesmo encoder.

Um erro nos cantos pode deslocar a grade ou prejudicar a retificação.
Isso afeta as características que chegam à rede de carga e pode
alterar suas previsões. Caso os quatro pontos formem um contorno
geometricamente inválido, o sistema interrompe a estimativa de carga.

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

## 5. Como treinamos as duas redes?

Utilizamos 30 fotografias anotadas, cada uma com 144 células possíveis.

Primeiro treinamos a rede de carga, utilizando cantos anotados
manualmente.

1. O Qwen extrai as características visuais da fotografia.
2. Nossa rede utiliza essas características para prever as alturas.
3. Comparamos as previsões com as anotações humanas.
4. Calculamos o erro.
5. Atualizamos os parâmetros da nossa rede utilizando o otimizador AdamW.

Repetimos o processo durante 40 épocas, mantendo os pesos originais do Qwen congelados.

**Todo o aprendizado específico sobre a altura da cana acontece nos parâmetros da rede que desenvolvemos.**

Depois treinamos a rede localizadora separadamente.

1. O encoder congelado extrai características da fotografia original.
2. O localizador prevê os quatro cantos.
3. Comparamos os cantos previstos com os anotados.
4. Atualizamos os parâmetros do localizador durante 80 épocas.

Durante essa segunda etapa, a rede de carga permanece com os
pesos obtidos nas 40 épocas anteriores. Ao final, reunimos as duas
redes treinadas no checkpoint `modelo_final.pt`.

| Arquivo | Pesos armazenados |
|---|---|
| `pesos_4b/` | Encoder visual pré-treinado do Qwen |
| `classificador.pt` | Rede espacial de carga |
| `modelo_final.pt` | Rede localizadora e rede espacial de carga |

## 6. Quais bibliotecas utilizamos?

| Biblioteca | Utilização |
|---|---|
| PyTorch | Construção e treinamento da nossa rede neural |
| Transformers | Carregamento e utilização do encoder visual do Qwen |
| OpenCV | Correção de perspectiva da carroceria |
| NumPy | Manipulação de matrizes e coordenadas |
| Pillow | Processamento das imagens |
| Safetensors | Carregamento dos pesos originais |

As duas redes estão implementadas nos seguintes arquivos.

- [treinar_espacial_4b.py](fine_tuning/treinar_espacial_4b.py),
  classe `ClassificadorEspacial`.
- [treinar_localizador_4b.py](fine_tuning/treinar_localizador_4b.py),
  classe `LocalizadorCarroceria` e função `prever_foto`, responsável
  pela integração.

## 7. Qual é a diferença para o QLoRA?

| Característica | QLoRA | Nosso modelo campeão |
|---|---|---|
| Técnica | Adaptação do modelo de linguagem | Extração visual e rede própria |
| Saída | Categorias de carga | Categorias e alturas contínuas |
| Acurácia | 77,70% | **95,52%** |
| Erro médio de altura | 13,30 pp | **1,59 pp** |

O QLoRA foi um experimento independente. O modelo campeão foi treinado sem utilizar seus adaptadores.

Nas mesmas nove fotos anotadas, comparamos a rede de carga
utilizando cantos manuais e cantos automáticos.

| Configuração | Acurácia | Erro médio de altura |
|---|---:|---:|
| Rede espacial com cantos anotados | 95,52% | 1,59 pp |
| Rede espacial com localizador automático | 95,83% | 1,88 pp |

O localizador apresentou erro médio de 9,77 pixels por canto
e IoU médio de 93,57% nos contornos da carroceria.

## 8. Como podemos chamar nosso modelo?

Tecnicamente, podemos descrevê-lo como:

**Modelo híbrido de visão computacional composto pelo encoder visual
congelado do Qwen3-VL-4B e duas redes neurais convolucionais próprias,
treinadas de forma supervisionada para localizar a carroceria e
estimar espacialmente a altura da carga de cana.**

Desenvolvemos uma arquitetura especializada que aproveita o conhecimento visual de um modelo de grande porte e aprende a resolver um problema muito específico utilizando nossas próprias anotações.
