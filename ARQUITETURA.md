# Guia de arquitetura e treinamento da IA de carga de cana

## 1. Qual problema queremos resolver?

Queremos usar inteligência artificial para analisar fotografias de
carrocerias de caminhões e estimar a distribuição da carga de cana.

Imagine uma carroceria parcialmente carregada. Algumas regiões estão
vazias, outras possuem pouca cana e outras estão completamente cheias.
Nosso objetivo é identificar essas diferenças automaticamente.

A saída do modelo é um mapa de alturas que permite visualizar como
a carga está distribuída ao longo da carroceria.

Toda a análise é realizada localmente, utilizando Python e uma GPU.

## 2. Visão geral da solução

```mermaid
flowchart TD
    A[Fotografia do caminhão] --> B[Encoder visual Qwen 4B]
    B --> C[Mapa visual original]
    C --> D[Nossa rede localizadora]
    D --> E[Quatro cantos previstos]
    A --> F[Correção de perspectiva]
    E --> F
    F --> G[Vista retificada]
    G --> H[Mesmo encoder visual Qwen 4B]
    H --> I[Mapa visual retificado]
    C --> J[Extração de características por célula]
    E --> J
    I --> J
    J --> K[Nossa rede de carga]
    K --> L[144 classes e alturas]
    L --> M[Visualização 3D]
```

O modelo integrado reúne três redes neurais: um encoder visual
pré-treinado e duas redes próprias, desenvolvidas e treinadas neste projeto.

| Rede neural | Origem | Responsabilidade | Peso treinável no projeto |
|---|---|---|---|
| Encoder visual Qwen3-VL-4B | Qwen | Extrair mapas de características visuais | Congelado |
| `LocalizadorCarroceria` | Nossa implementação | Prever quatro cantos na foto original | Sim |
| `ClassificadorEspacial` | Nossa implementação | Estimar visibilidade, presença de cana e altura em 144 células | Sim |

O encoder é carregado uma única vez. Ele processa a fotografia
original e, posteriormente, a vista retificada com os mesmos pesos.
As duas redes próprias aproveitam o mapa visual original.

O localizador entrega as quatro coordenadas que permitem construir
a grade e corrigir a perspectiva da carroceria. O classificador
espacial recebe características visuais extraídas com base nessas
coordenadas e produz as estimativas de carga.

Existem duas formas de utilizar o classificador espacial.

- Fornecer os quatro cantos manualmente, como na execução espacial
  de referência.
- Obter os quatro cantos automaticamente com a rede localizadora,
  como no modelo integrado utilizado em fotografias inéditas.

Durante o treinamento, utilizamos anotações humanas como referência
para ensinar e avaliar cada uma das redes próprias em etapas separadas.

### 2.1. Como chegamos ao modelo campeão?

Realizamos três experimentos utilizando o mesmo modelo base.

```mermaid
flowchart LR
    Q[Qwen3-VL-4B original]
    Q --> A[Qwen puro]
    Q --> B[Qwen com adaptadores QLoRA]
    Q --> C[Encoder visual congelado]
    C --> D[Nossa rede espacial treinável]
    A --> E[1,70% de acurácia]
    B --> F[77,70% de acurácia]
    D --> G[95,52% de acurácia]
```

O segundo e o terceiro experimentos são independentes.

No QLoRA, adaptamos o modelo de linguagem para produzir uma
classificação para cada célula.

No modelo campeão, aproveitamos a capacidade visual do Qwen
e construímos uma rede própria para interpretar suas características.

O adaptador QLoRA não participa da arquitetura do modelo campeão.
Seu resultado é carregado durante a avaliação para permitir a
comparação entre os experimentos.

Essa abordagem é uma forma de aprendizado por transferência,
utilizando um extrator de características congelado e uma nova
rede neural supervisionada.

## 3. Como representamos a carga?

Dividimos a carroceria em uma grade de seis fileiras e 24 colunas.
Isso resulta em 144 células por fotografia.

Para entender a ideia, considere uma grade reduzida de duas fileiras
e quatro colunas.

| Fileira | Coluna 1 | Coluna 2 | Coluna 3 | Coluna 4 |
|---|---:|---:|---:|---:|
| 1 | 0% | 20% | 80% | 90% |
| 2 | 0% | 25% | 85% | 95% |

Nesse exemplo, a carga está concentrada nas últimas colunas.

A altura é relativa à lateral da carroceria. Se a lateral possui
dois metros de altura, uma estimativa de 50% representa uma altura
estimada de um metro naquela região.

Dividimos as células em seis categorias.

| Classe | Significado | Altura relativa |
|---|---|---|
| A | Piso exposto | 0% |
| B | Carga baixa | Acima de 0% até 30% |
| C | Carga média | Acima de 30% e abaixo de 75% |
| D | Carga alta | De 75% a 100% |
| E | Região ilegível | Indeterminada |
| F | Fora da carroceria | Indeterminada |

O percentual de altura representa uma estimativa visual.
A medição física do volume e da massa depende de outras informações,
como dimensões reais, geometria da carroceria e densidade da cana.

### 3.1. Por que dividimos a carroceria em células?

Imagine duas carrocerias com a mesma altura média de carga.

Carroceria A:

```text
Cabine                         Traseira
  ↓                                ↓
+-------+-------+-------+-------+-------+
|  50%  |  50%  |  50%  |  50%  |  50%  |
+-------+-------+-------+-------+-------+
```

Carroceria B:

```text
Cabine                         Traseira
  ↓                                ↓
+-------+-------+-------+-------+-------+
|  0%   |  0%   |  50%  | 100%  | 100%  |
+-------+-------+-------+-------+-------+
```

Ambas possuem altura média de 50%.
Entretanto, a segunda apresenta uma concentração de carga na traseira.

A grade espacial permite identificar essa distribuição.
Quanto mais detalhada a grade, mais regiões podemos analisar.
Em nosso projeto, utilizamos 144 células.

## 4. Como criamos nosso conjunto de treinamento?

O aprendizado supervisionado utiliza exemplos de entrada acompanhados
das respostas esperadas.

No nosso caso, cada exemplo contém uma fotografia, quatro coordenadas
dos cantos da carroceria e as anotações das 144 células.

### 4.1. Anotação humana

Utilizamos o anotador desenvolvido especificamente para este projeto,
disponível na pasta `rotulagem_carga/`.

O processo consiste em:

1. Abrir a fotografia.
2. Marcar o canto da carroceria próximo à cabine.
3. Marcar o canto traseiro da mesma lateral.
4. Marcar o canto traseiro da lateral oposta.
5. Marcar o último canto, próximo à cabine.
6. Identificar o piso exposto e as faixas de altura da cana.
7. Identificar regiões ilegíveis, incertas ou fora da carroceria.
8. Salvar a anotação.

Os quatro cantos definem a orientação da grade.
A primeira fileira começa no primeiro canto e segue em direção
ao segundo canto, avançando depois para a lateral oposta.

### 4.2. Formato das anotações

Cada fotografia possui um arquivo JSON correspondente.

O exemplo abaixo mostra apenas três células para facilitar a leitura.

```json
[
  {"tipo": "piso", "minimo": 0, "maximo": 0},
  {"tipo": "faixa", "minimo": 15, "maximo": 25},
  {"tipo": "faixa", "minimo": 80, "maximo": 95}
]
```

Essas células representam, respectivamente, piso exposto, carga baixa
e carga alta. Uma anotação real contém 144 células, os quatro cantos,
o nome da fotografia, o identificador da passagem e outros metadados.

Utilizamos uma faixa de altura porque a anotação humana também possui
incerteza. Uma pessoa pode identificar que a altura está entre 80%
e 95%, mesmo sem conseguir determinar o valor exato.

Uma célula marcada como `incerto` ou sem anotação é ignorada no treino.

O script também verifica a assinatura SHA-256 da imagem, que funciona
como uma impressão digital do arquivo. Isso evita associar uma anotação
à fotografia errada e permite eliminar imagens duplicadas.

### 4.3. Separação das fotografias

O experimento de referência utiliza 39 fotografias distintas.

| Conjunto | Fotografias | Células possíveis |
|---|---:|---:|
| Treinamento | 30 | 4.320 |
| Teste | 9 | 1.296 |
| Total | 39 | 5.616 |

As 30 fotografias ensinam o modelo. As nove fotografias reservadas
permitem comparar suas previsões com as anotações humanas.

Os scripts compartilham a constante `TESTE`, definida em
`fine_tuning/treinar_4b_qlora.py`, para manter essa comparação.

### 4.4. O que o modelo realmente aprende com uma anotação?

Imagine uma fotografia com três regiões diferentes.

| Região | O que enxergamos | Anotação humana |
|---|---|---|
| Próxima à cabine | Piso de metal visível | 0% |
| Região central | Pequena quantidade de cana | 15% a 25% |
| Região traseira | Cana próxima à lateral superior | 85% a 95% |

Durante o treinamento, fornecemos a fotografia como entrada
e utilizamos as anotações para calcular os erros da rede.

```mermaid
flowchart LR
    A[Fotografia] --> B[Modelo]
    B --> C[Alturas previstas]
    D[Anotações humanas] --> E[Cálculo do erro]
    C --> E
    E --> F[Ajuste dos parâmetros]
    F --> B
```

Na inferência, fornecemos a fotografia e os quatro cantos,
ou utilizamos o localizador automático para encontrá-los.
O conhecimento adquirido durante o treinamento está armazenado
nos parâmetros da rede.

### 4.5. Por que precisamos de fotos diferentes para testar?

Imagine ensinar alguém a reconhecer cargas usando dez fotografias.
Depois, apresentamos exatamente as mesmas fotografias em uma prova.

Essa pessoa pode simplesmente recordar as respostas anteriores.

Ao apresentar fotografias de caminhões diferentes, conseguimos
verificar se ela aprendeu uma regra que funciona em outros cenários.

O mesmo princípio se aplica à inteligência artificial.

Uma passagem de caminhão pode originar várias fotos semelhantes.
Por isso, em futuras avaliações, devemos separar os dados por
passagem, evitando que imagens quase idênticas estejam no treino
e no teste.

## 5. Qual inteligência artificial utilizamos?

Utilizamos o Qwen3-VL-4B-Instruct, um modelo que já foi treinado para
compreender imagens e linguagem.

Ele possui dois componentes principais.

| Componente | Responsabilidade |
|---|---|
| Encoder visual | Transformar imagens em representações numéricas |
| Modelo de linguagem | Processar informações visuais e textuais |

Os pesos originais estão armazenados em `pesos_4b/`.
A revisão utilizada é `ebb281ec70b05090aa6165b016eac8ec08e71b17`.

O checkpoint completo ocupa aproximadamente 8,89 GB.

### 5.1. O que são os pesos?

Os pesos são valores numéricos aprendidos durante o treinamento
de uma rede neural. Eles determinam como a rede transforma as entradas
em previsões.

Podemos aproveitar conhecimentos já aprendidos pelo Qwen, como
representações de formas, texturas e relações visuais.

Essa estratégia é chamada de aprendizado por transferência,
ou transfer learning.

### 5.2. Como funcionam os parâmetros de uma rede neural?

Considere uma rede extremamente simples que recebe dois números:

- Intensidade de uma textura parecida com cana.
- Intensidade de uma textura parecida com piso.

Vamos imaginar que ela realiza este cálculo:

```text
Pontuação = peso1 × textura_cana + peso2 × textura_piso
```

Suponha que os pesos aprendidos sejam 2 e -1.

| Região | Textura cana | Textura piso | Pontuação |
|---|---:|---:|---:|
| Região cheia | 0,9 | 0,1 | 1,7 |
| Região vazia | 0,1 | 0,9 | -0,7 |

A primeira recebe uma pontuação positiva para a presença de cana.
A segunda recebe uma pontuação negativa.

Uma rede real utiliza muitas camadas, milhares ou milhões de
operações e características muito mais complexas.

O princípio permanece semelhante. Durante o treinamento, ajustamos
os pesos para melhorar as previsões.

### 5.3. O que é um encoder visual?

Encoder visual significa codificador de imagens.
Sua função é transformar uma fotografia em informações numéricas
que outras redes neurais possam interpretar.

Uma fotografia digital contém pixels. Cada pixel possui valores
numéricos que representam suas cores.

Por exemplo, uma pequena região de imagem poderia conter:

```text
Pixel 1 → RGB(140, 110, 70)
Pixel 2 → RGB(150, 120, 75)
Pixel 3 → RGB(130, 100, 65)
```

Esses números descrevem cores. Para estimar a carga, precisamos
aprender também informações sobre formas, superfícies, texturas,
posição e relações entre diferentes regiões.

O encoder visual realiza sucessivas transformações para produzir
representações mais úteis para esse tipo de análise.

```mermaid
flowchart TD
    A[Fotografia RGB] --> B[Pequenas regiões da imagem]
    B --> C[Representações numéricas iniciais]
    C --> D[Blocos Transformer]
    D --> E[Mapa de características visuais]
    E --> F[Informações disponíveis para outra rede]
```

Imagine um encoder simplificado que produz apenas quatro
características por região.

| Região | Textura fibrosa | Superfície lisa | Bordas | Sombra |
|---|---:|---:|---:|---:|
| Cana picada | 0,92 | 0,15 | 0,70 | 0,30 |
| Piso da carroceria | 0,08 | 0,90 | 0,15 | 0,20 |

Os valores e significados acima são exemplos didáticos.
As características reais do Qwen são aprendidas pela rede
e podem representar combinações complexas de informações.

No nosso projeto, cada posição do mapa visual possui
2.560 características.

### 5.4. O que é um Transformer visual?

Uma imagem possui relações entre regiões.

Imagine que uma célula da carroceria esteja muito escura.
Observando somente aquela região, pode ser difícil distinguir
uma sombra sobre o piso de uma camada de cana.

Outras regiões da fotografia podem fornecer informações
sobre o tipo de material, a iluminação e as laterais da carroceria.

```text
               Lateral da carroceria
                       ↓
   Cana próxima  →  Região escura  ←  Piso próximo
                       ↑
              Contexto da imagem
```

Os mecanismos de atenção presentes nos Transformers permitem
combinar informações de diferentes posições.

Em uma explicação simplificada, a rede aprende quanto deve considerar
cada informação ao construir a representação de uma região.

O encoder visual do Qwen utiliza 24 blocos Transformer.
Nós aproveitamos as representações produzidas por esse processamento.

### 5.5. O que significa congelar uma rede?

Congelar significa manter os parâmetros de uma rede fixos durante
o treinamento.

```mermaid
flowchart LR
    A[Fotografia] --> B[Encoder visual congelado]
    B --> C[Características]
    C --> D[Classificador treinável]
    D --> E[Erro da previsão]
    E --> F[Atualização do classificador]
    F --> D
```

O encoder continua processando as fotografias normalmente.
Os ajustes realizados durante o treinamento acontecem apenas
na rede que criamos.

É como aproveitar um componente que já sabe extrair informações
de imagens e ensinar um novo componente a utilizar essas informações
para resolver nosso problema específico.

## 6. Primeiro experimento: QLoRA

O primeiro experimento supervisionado utiliza o modelo completo do Qwen.

O QLoRA permite adaptar um modelo grande utilizando uma quantidade
menor de memória, combinando quantização e adaptadores treináveis.

### Entendendo o LoRA antes de entender o QLoRA

LoRA significa Low-Rank Adaptation, ou adaptação de baixo rank.

Uma rede neural possui matrizes de pesos utilizadas para transformar
informações. Treinar todos esses pesos pode consumir muita memória.

O LoRA introduz duas pequenas matrizes treináveis que, combinadas,
produzem uma correção para uma matriz de pesos original.

```mermaid
flowchart TD
    A[Entrada x] --> B[Matriz original W congelada]
    A --> C[Matriz A treinável]
    C --> D[Matriz B treinável]
    B --> E[Soma das duas contribuições]
    D --> E
    E --> F[Saída adaptada]
```

Matematicamente, podemos representar a operação como:

```text
Saída = W × x + escala × B × A × x
```

W é a matriz original.
A e B são os parâmetros adicionais treináveis.

#### Exemplo numérico simples

Imagine uma matriz original de 1.000 × 1.000.

Ela possui 1 milhão de parâmetros.

Com LoRA de rank 8, criamos duas matrizes:

```text
A: 8 × 1.000 = 8.000 parâmetros
B: 1.000 × 8 = 8.000 parâmetros

Total treinável = 16.000 parâmetros
```

Em um ajuste completo da matriz, teríamos 1 milhão de parâmetros
treináveis. Com esse adaptador, temos 16 mil.

Esse exemplo mostra como o LoRA pode adaptar uma rede grande
treinando uma quantidade muito menor de parâmetros.

No QLoRA do nosso projeto, utilizamos:

- Rank 8 para definir o tamanho interno do adaptador.
- Alpha 16 para controlar a escala da contribuição do adaptador.
- Dropout de 5% como técnica de regularização.
- Adaptadores nas projeções `q_proj` e `v_proj` da atenção
  do modelo de linguagem.

As projeções `q_proj` e `v_proj` participam do mecanismo de atenção,
que ajuda o modelo a relacionar informações durante seu processamento.

### O que muda quando utilizamos QLoRA?

QLoRA combina LoRA com um modelo base quantizado.

Quantizar significa representar valores numéricos utilizando
uma precisão menor.

Imagine que desejamos guardar os valores abaixo:

```text
Original:       0,123456  0,278912  0,876543
Aproximado:     0,12      0,28      0,88
```

O arredondamento acima é uma ilustração da perda de precisão.
O método NF4 utiliza sua própria representação numérica.

Uma representação de 4 bits pode selecionar entre 16 códigos.
Em comparação, um peso armazenado em bfloat16 utiliza 16 bits.

Para a matriz de um milhão de parâmetros do exemplo anterior,
o armazenamento bruto ideal seria:

| Representação | Espaço aproximado |
|---|---:|
| 16 bits por peso | 2 MB |
| 4 bits por peso | 0,5 MB |

O consumo real de memória também inclui escalas de quantização,
ativações e outras estruturas necessárias ao treinamento.

No nosso QLoRA, o modelo base é carregado usando NF4,
com os adaptadores treináveis e cálculos em bfloat16.

```mermaid
flowchart LR
    A[Qwen original] --> B[Pesos base em NF4]
    B --> C[Modelo com adaptadores LoRA]
    D[Imagens e anotações] --> C
    C --> E[Erro de classificação]
    E --> F[Atualização dos adaptadores]
    F --> C
```

### Como isso aparece no nosso código?

O arquivo `treinar_4b_qlora.py` utiliza `BitsAndBytesConfig`
para configurar a quantização e `LoraConfig` para criar
os adaptadores.

Ao final, salvamos os adaptadores treinados em `adaptador/`.

Para reaproveitar esse aprendizado, carregamos o Qwen original
e o adaptador correspondente.

### 6.1. Como fornecemos a fotografia?

Desenhamos uma grade azul sobre a fotografia original e fornecemos
ao modelo uma instrução textual explicando as categorias A até F.

O modelo recebe 144 posições de consulta, organizadas em seis fileiras.
Cada posição pode ser classificada em uma das seis categorias.

Uma resposta simplificada seria:

```text
Fileira 1: A A B D
Fileira 2: A B D D
```

Na implementação real, selecionamos diretamente as pontuações
dos seis tokens correspondentes às classes em cada posição.

### 6.2. Como o QLoRA aprende?

Carregamos os pesos originais com quantização de quatro bits NF4.
Adicionamos pequenos adaptadores LoRA às projeções de atenção
`q_proj` e `v_proj` do modelo de linguagem.

Esses adaptadores são os parâmetros atualizados durante o treinamento.

| Configuração | Valor |
|---|---|
| Rank LoRA | 8 |
| Alpha | 16 |
| Dropout | 0,05 |
| Otimizador | AdamW |
| Taxa de aprendizado | 0,0002 |
| Semente | 42 |
| Limite padrão de pixels | 262.144 |

Utilizamos entropia cruzada para penalizar previsões incorretas,
com ponderação das classes para lidar com frequências diferentes.

O resultado treinado é salvo na pasta `adaptador/`.

Na inferência, cada categoria legível possui uma altura fixa.

| Categoria | Altura atribuída |
|---|---:|
| A | 0% |
| B | 20% |
| C | 50% |
| D | 90% |

Uma célula classificada como D, por exemplo, sempre recebe 90%.
Essa representação possui resolução limitada para descrever
diferenças de altura dentro de uma mesma categoria.

### 6.3. Por que buscamos uma arquitetura especializada?

O QLoRA trabalha com uma instrução textual, uma fotografia com
a grade desenhada e 144 posições de consulta.

Considere duas células com as seguintes alturas anotadas:

| Célula | Faixa anotada | Classe esperada | Altura atribuída pelo QLoRA |
|---|---|---|---:|
| 1 | 75% a 80% | D | 90% |
| 2 | 95% a 100% | D | 90% |

As duas células podem ser classificadas corretamente,
embora suas alturas reais estimadas sejam diferentes.

Para melhorar essa resolução, nosso próximo experimento passou
a prever alturas contínuas utilizando uma rede especializada
na estrutura espacial da carroceria.

## 7. Evolução: classificador espacial

O modelo de referência aproveita diretamente o encoder visual do Qwen
e adiciona uma rede neural especializada na estimativa da carga.

Nesse experimento, os pesos do encoder são congelados.
Treinamos aproximadamente 585 mil parâmetros da nova rede espacial.

O arquivo principal é `fine_tuning/treinar_espacial_4b.py`.

### Como a arquitetura campeã foi construída?

No Qwen3-VL-4B, separamos a parte responsável pela visão.
Carregamos somente os pesos do encoder visual original.

Depois, criamos uma nova rede neural em PyTorch.
Essa rede possui aproximadamente 585 mil parâmetros, inicialmente
definidos pela inicialização das camadas.

Durante as 40 épocas, treinamos essa rede usando nossas fotografias
e anotações.

```mermaid
flowchart TD
    A[Pesos oficiais do Qwen] --> B[Encoder visual em bfloat16]
    C[Nossas fotografias] --> B
    B --> D[Características numéricas]
    D --> E[Novo classificador espacial]
    E --> F[Previsões de altura e classes]
    G[Nossas anotações] --> H[Função de perda]
    F --> H
    H --> I[Atualização dos pesos do classificador]
    I --> E
```

O arquivo `classificador.pt` armazena o aprendizado da nossa
rede espacial.

Os pesos visuais utilizados continuam sendo os do Qwen original.

### 7.1. Correção de perspectiva

Uma fotografia oblíqua faz a carroceria parecer um quadrilátero.
Isso dificulta a associação direta entre regiões da imagem e células.

Com os quatro cantos, utilizamos uma transformação de perspectiva
do OpenCV para gerar uma vista retangular de 1.152 × 288 pixels.

Essa retificação produz uma representação regular da região
delimitada pelos quatro cantos.

```text
Foto com perspectiva       Vista retificada

      __________            +----------------+
     /         /            |                |
    /_________/             +----------------+
```

O modelo utiliza duas vistas da mesma fotografia.

- Foto original, preservando o contexto da cena.
- Vista retificada, facilitando a localização das células.

#### Exemplo de correção de perspectiva

Imagine fotografar uma folha quadriculada em um ângulo inclinado.
Os quadrados próximos à câmera aparecem maiores na foto.
Os quadrados distantes aparecem menores.

Ao identificar os quatro cantos da folha, podemos transformar
esse quadrilátero em um retângulo regular.

Aplicamos a mesma ideia à carroceria.

```text
Perspectiva original

       1----------------2
      /  /  /  /  /   /
     /  /  /  /  /   /
    4----------------3

Vista retificada

    1---+---+---+---+---2
    |   |   |   |   |   |
    +---+---+---+---+---+
    |   |   |   |   |   |
    4---+---+---+---+---3
```

Chamamos essa transformação geométrica de homografia.

Ela cria uma correspondência entre posições da imagem original
e posições da nossa grade retangular.

Essa transformação facilita a organização espacial das regiões.
A estimativa de altura continua dependendo das evidências
visuais presentes na fotografia.

### 7.2. Extração das características visuais

O encoder visual possui 24 blocos Transformer.
Cada posição do mapa visual utilizado fornece 2.560 características.

Uma característica visual é um número produzido pela rede neural.
Em conjunto, esses números representam informações úteis sobre a imagem.

Para cada célula, amostramos quatro pontos internos utilizando
interpolação bilinear e calculamos a média das características.

Depois, combinamos as duas vistas.

```text
Foto original:    2.560 características por célula
Vista retificada: 2.560 características por célula
                  --------------------------------
Total:            5.120 características por célula
```

O resultado é uma representação numérica com 5.120 canais,
seis fileiras e 24 colunas.

Também calculamos um vetor de 5.120 características globais,
obtido pela média dos mapas visuais das duas vistas.

#### Como extraímos informações para uma célula?

Considere uma célula da grade sobre uma região parcialmente carregada.

Escolhemos quatro pontos internos distribuídos naquela célula.

```text
+--------------------+
|                    |
|     P1      P2     |
|                    |
|     P3      P4     |
|                    |
+--------------------+
```

Usamos a interpolação bilinear para obter características
nas posições correspondentes do mapa visual.

Imagine que uma característica simplificada possua estes valores:

| Ponto | Valor |
|---|---:|
| P1 | 0,80 |
| P2 | 0,60 |
| P3 | 0,90 |
| P4 | 0,70 |

A média é 0,75.

Repetimos essa operação para todas as características e células.
Fazemos isso na foto original e na vista retificada.

#### O que significa combinar as duas vistas?

Imagine que nosso encoder produza somente três características
em cada vista.

```text
Foto original:    [0,8 | 0,2 | 0,6]
Foto retificada:  [0,7 | 0,4 | 0,9]

Vetor combinado:  [0,8 | 0,2 | 0,6 | 0,7 | 0,4 | 0,9]
```

Essa combinação se chama concatenação.

Na arquitetura real, concatenamos dois vetores de 2.560 valores,
produzindo 5.120 valores por célula.

#### Características locais e globais

Uma característica local descreve a representação de uma
determinada região.

Uma característica global resume informações da fotografia inteira.

Imagine duas fotografias em que uma célula tenha aparência semelhante.
Uma foi registrada durante o dia e a outra durante a madrugada.

O contexto global pode ajudar a rede a aprender quando determinadas
características locais estão relacionadas à iluminação da cena.

#### O que é um tensor?

Um tensor é uma estrutura que organiza valores numéricos em dimensões.

Uma planilha pode ser representada por linhas e colunas.
Uma imagem RGB acrescenta a dimensão de canais de cor.

No nosso modelo, temos:

```text
5.120 características
    × 6 fileiras
    × 24 colunas

= 737.280 valores locais por fotografia
```

Podemos imaginar essa estrutura como uma pilha de 5.120 planilhas,
cada uma contendo seis linhas e 24 colunas.

Quando treinamos um lote de quatro fotografias, acrescentamos
a dimensão do lote.

```text
Tensor local:   [4, 5120, 6, 24]
Tensor global:  [4, 5120]
```

### 7.3. Cache das características

Como o encoder permanece congelado, suas características podem ser
extraídas uma vez e reutilizadas posteriormente.

Armazenamos as representações em `fine_tuning/cache_visao_4b/`,
utilizando arquivos `.pt` em float16.

O primeiro conjunto de 39 arquivos ocupa aproximadamente 58 MB.

Isso reduz o processamento necessário nas próximas rodadas de
treinamento. Alterações na fotografia, nos cantos ou nas configurações
de extração podem gerar novas entradas de cache.

### 7.4. Estrutura da rede espacial

```mermaid
flowchart TD
    A[5120 características locais por célula] --> C[48 canais locais]
    B[5120 características globais] --> D[48 canais globais]
    C --> E[96 canais combinados]
    D --> E
    E --> F[Convolução 3x3 com 64 canais]
    F --> G[Convolução 3x3 com 64 canais]
    G --> H[Cinco saídas por célula]
    H --> I[Visibilidade]
    H --> J[Presença de cana]
    H --> K[Altura percentual]
```

A primeira projeção reduz a quantidade de características.
As convoluções permitem analisar cada célula junto de suas vizinhas.

Imagine uma célula escura cercada por outras células cheias de cana.
O contexto das células vizinhas pode ajudar a rede a interpretar
aquela região.

A rede possui cinco saídas numéricas por célula.

- Três pontuações para decidir a visibilidade.
- Uma pontuação para decidir se existe cana.
- Um valor contínuo para estimar a altura entre 0% e 100%.

Se a célula for ilegível ou estiver fora da carroceria, a altura
recebe `null`. Se houver piso exposto, recebe zero.

Quando a presença de cana é identificada, a rede fornece uma altura
contínua. Por exemplo, 83,42%.

#### O que é a projeção de características?

Cada célula possui 5.120 características.
A primeira camada treinável aprende combinações desses valores
para produzir 48 características internas.

Imagine uma simplificação com apenas três valores:

```text
Entrada: [0,8; 0,2; 0,6]
Pesos:   [0,5; 0,1; 0,4]

Saída = 0,8 × 0,5 + 0,2 × 0,1 + 0,6 × 0,4
Saída = 0,66
```

A rede real aprende diferentes combinações para produzir
seus 48 canais locais.

O contexto global também é projetado para 48 canais.
Como esse contexto pertence à fotografia inteira, ele é
disponibilizado em todas as células.

```text
48 canais locais + 48 canais globais = 96 canais
```

#### O que é uma convolução?

Uma convolução espacial combina informações de uma região
e das regiões vizinhas.

Imagine um mapa simplificado que indica evidências de cana.

```text
  0,9     0,8     0,9
  0,7    [0,2]    0,8
  0,9     0,8     0,9
```

A região central apresenta pouca evidência de cana.
Todas as regiões próximas apresentam evidências maiores.

Uma operação simples de média produziria aproximadamente 0,77.

Essa média serve apenas para ilustrar como as informações vizinhas
podem influenciar a interpretação de uma célula.

Nas nossas convoluções, os pesos são aprendidos durante o
treinamento. Eles podem atribuir importâncias diferentes às
características e às posições vizinhas.

Utilizamos duas convoluções de tamanho 3 × 3, com 64 canais
intermediários.

#### Para que servem GELU, normalização e dropout?

São componentes utilizados dentro da nossa rede neural.

| Componente | Explicação |
|---|---|
| GELU | Introduz transformações não lineares, permitindo aprender relações mais complexas |
| Normalização | Ajuda a organizar a escala dos valores intermediários |
| Dropout | Desativa aleatoriamente parte das informações durante o treinamento |

Por exemplo, uma rede poderia aprender a depender excessivamente
de uma única textura visual que aparece nas fotos de treinamento.

O dropout incentiva a rede a aproveitar outras informações
disponíveis durante o treinamento.

#### Por que temos cinco saídas por célula?

Dividimos a decisão sobre a carga em três perguntas.

```mermaid
flowchart TD
    A[Características da célula] --> B{Visibilidade}
    B -->|Fora| C[Classe F e altura null]
    B -->|Ilegível| D[Classe E e altura null]
    B -->|Legível| E{Possui cana?}
    E -->|Piso| F[Classe A e altura 0%]
    E -->|Cana| G[Estimar altura contínua]
    G --> H[Classe B, C ou D]
```

Imagine quatro previsões produzidas pela rede.

| Visibilidade | Presença de cana | Altura estimada | Resultado final |
|---|---|---:|---|
| Legível | Não | 32% | A — 0% |
| Legível | Sim | 18% | B — 18% |
| Legível | Sim | 83,42% | D — 83,42% |
| Ilegível | Indeterminada | 60% | E — null |

A rede produz as três informações simultaneamente.
A função `prever()` utiliza uma ordem de decisão para formar
o resultado final.

## 8. Como treinamos o classificador espacial?

### 8.1. O ciclo de treinamento

```mermaid
flowchart TD
    A[Características da fotografia] --> B[Modelo]
    B --> C[Previsão de carga]
    C --> D[Comparação com anotação]
    D --> E[Cálculo da perda]
    E --> F[Cálculo dos gradientes]
    F --> G[Atualização dos parâmetros]
    G --> B
```

Inicialmente, os parâmetros do classificador são definidos com
valores de inicialização da rede neural.

O modelo recebe exemplos, produz previsões e compara suas respostas
com as anotações humanas.

A função de perda mede os erros. Os gradientes indicam como os
parâmetros devem ser atualizados para reduzir esses erros.
O otimizador AdamW realiza a atualização.

Repetimos o processo durante várias épocas.

Uma época corresponde a uma passagem por todas as fotos de treino.
Um lote corresponde ao conjunto de fotos processado em uma atualização.

#### Exemplo de aprendizado de um peso

Imagine um modelo simplificado que recebe uma característica
visual e multiplica seu valor por um peso treinável.

```text
Característica visual = 0,8
Peso inicial = 0,5

Previsão = 0,8 × 0,5 = 0,4
```

A previsão representa 40% de altura.
Suponha que a altura esperada seja 80%.

O treinamento calcula como o peso influencia o erro.
Após sucessivas atualizações, o peso poderia se aproximar de 1.

```text
Previsão = 0,8 × 1 = 0,8
```

Esse exemplo utiliza um único peso para facilitar a compreensão.
A nossa rede aprende aproximadamente 585 mil parâmetros
simultaneamente.

O processo de calcular os gradientes através das camadas
é chamado de retropropagação, ou backpropagation.

AdamW utiliza esses gradientes para atualizar os parâmetros
da rede.

### 8.2. Configuração do treinamento

| Parâmetro | Valor |
|---|---|
| Fotografias de treino | 30 |
| Épocas | 40 |
| Tamanho do lote | 4 fotos |
| Otimizador | AdamW |
| Taxa de aprendizado | 0,0005 |
| Weight decay | 0,001 |
| Dropout espacial | 10% |
| Semente | 42 |
| Limite de pixels | 786.432 |

O encoder utiliza bfloat16 e permanece congelado.
O classificador recebe as características convertidas para float32.

#### Quantas vezes a rede foi atualizada?

Temos 30 fotografias no conjunto de treinamento.
O tamanho do lote é de quatro fotografias.

```text
Uma época:

Lote 1 → Fotos 1 a 4
Lote 2 → Fotos 5 a 8
...
Lote 7 → Fotos 25 a 28
Lote 8 → Últimas duas fotos
```

As fotografias são embaralhadas em cada época.
Realizamos oito atualizações dos parâmetros por época.

Com 40 épocas, temos 320 atualizações do classificador espacial.

Cada fotografia possui até 144 células anotadas.
Desse modo, uma única atualização pode considerar informações
de centenas de células.

#### Por que utilizamos uma taxa de aprendizado?

A taxa de aprendizado influencia o tamanho dos ajustes realizados
nos parâmetros.

Imagine tentar encontrar o ponto mais baixo de uma região.

```text
Perda
  |
  | x                        x
  |    x                  x
  |       x            x
  |          x      x
  |             x
  +----------------------------> Valor do parâmetro
```

Passos muito grandes podem ultrapassar regiões de menor erro.
Passos muito pequenos podem tornar o aprendizado lento.

No nosso treinamento espacial, utilizamos a taxa de 0,0005.

### 8.3. Como calculamos o erro?

A função de perda é composta por três partes.

```text
Perda total =
    perda de visibilidade
  + perda de presença de cana
  + 3 × perda de altura
```

Uma região ilegível contribui para o aprendizado de visibilidade.
O piso exposto contribui para o aprendizado de presença de cana.
Uma região com cana contribui também para o aprendizado da altura.

Considere uma anotação de altura entre 80% e 90%.

| Previsão | Distância até a faixa |
|---|---:|
| 70% | 10 pontos percentuais |
| 85% | 0 pontos percentuais |
| 95% | 5 pontos percentuais |

Também aplicamos uma penalidade menor pela distância ao ponto
médio da faixa, que nesse exemplo é 85%.

#### Como as três funções de perda trabalham juntas?

| Anotação | Treinar visibilidade | Treinar presença | Treinar altura |
|---|---|---|---|
| Piso exposto | Sim | Sim | Não |
| Cana de 80% a 90% | Sim | Sim | Sim |
| Região ilegível | Sim | Não | Não |
| Fora da carroceria | Sim | Não | Não |
| Região incerta | Não | Não | Não |

Utilizamos entropia cruzada para estimular classificações corretas.
Ela atribui uma perda maior quando a rede fornece uma pontuação
baixa para a classe esperada.

Para a presença de cana, utilizamos entropia cruzada binária.
Essa parte diferencia piso e cana nas regiões legíveis.

Para a altura, utilizamos a distância até a faixa anotada,
acrescentando 10% da distância ao ponto médio da faixa.

Exemplo com uma faixa anotada de 80% a 90%:

```text
Previsão: 70%

Distância até a faixa: 10 pontos percentuais
Distância ao ponto médio: 15 pontos percentuais

Altura normalizada: 0,70

Perda de altura = 0,10 + 0,1 × 0,15
                = 0,115
```

Na função total, multiplicamos a perda média de altura por três.

Esse peso aumenta a contribuição do aprendizado de altura
durante a atualização dos parâmetros.

### 8.4. Evolução durante o treinamento

Na execução de referência, a perda média de treinamento diminuiu
de aproximadamente 2,487 na primeira época para 0,045 na última.

A redução indica que o modelo aprendeu a ajustar suas previsões
aos exemplos de treinamento. A capacidade de generalização exige
uma avaliação com fotografias diferentes.

## 9. Localização automática da carroceria

O classificador espacial necessita dos quatro cantos para construir
a grade de análise.

Inicialmente, esses pontos eram fornecidos pelas anotações humanas.
Posteriormente, desenvolvemos um localizador treinável para
identificá-los automaticamente.

O código está em `fine_tuning/treinar_localizador_4b.py`.

### 9.1. Como o localizador funciona?

O localizador é uma rede neural convolucional própria, implementada
na classe `LocalizadorCarroceria`. Ele recebe o mapa visual produzido
pelo Qwen para a fotografia original.

| Etapa | Dimensão ou operação |
|---|---|
| Mapa visual de entrada | 2.560 características por posição |
| Interpolação bilinear | Grade de 28 × 48 posições |
| Projeção convolucional 1 × 1 | 2.560 para 48 canais |
| Coordenadas espaciais | Dois canais adicionais para X e Y |
| Primeira convolução 3 × 3 | 50 para 64 canais |
| Segunda convolução 3 × 3 | 64 para 64 canais |
| Convolução de saída 1 × 1 | Quatro mapas de 28 × 48 posições |

A rede possui aproximadamente 189 mil parâmetros treináveis.
As camadas intermediárias utilizam normalização por grupos,
ativação GELU e dropout durante o treinamento.

1. Recebe a fotografia completa.
2. Extrai o mapa visual do encoder Qwen.
3. Redimensiona o mapa para 28 × 48 posições.
4. Combina características visuais e coordenadas espaciais.
5. Produz quatro mapas de probabilidade, um para cada canto.
6. Calcula as coordenadas de cada canto pela média ponderada
   das posições de seu mapa de probabilidade.
7. Verifica se os pontos formam um quadrilátero válido.

Durante o treinamento, utilizamos os mesmos cantos anotados
manualmente como respostas esperadas.

Também aplicamos pequenas translações e mudanças de escala nos
mapas visuais e nas coordenadas correspondentes.

Essa técnica, chamada de aumento de dados, ajuda o modelo a
aprender variações de posicionamento.

O localizador foi treinado durante 80 épocas. O encoder visual
e o classificador espacial de referência foram reutilizados.

Os quatro cantos são previstos na mesma ordem utilizada pelo anotador.

1. Canto da cabine na primeira lateral.
2. Canto traseiro na mesma lateral.
3. Canto traseiro na lateral oposta.
4. Canto da cabine na lateral oposta.

O resultado é uma matriz de dimensão 4 × 2, contendo os pares
(X, Y) normalizados entre zero e um em relação à fotografia.

Para uma imagem de largura W e altura H, as coordenadas em pixels
são calculadas multiplicando X por W − 1 e Y por H − 1.

#### Como funcionam os mapas de probabilidade dos cantos?

Imagine que queremos localizar o primeiro canto da carroceria
em um pequeno mapa simplificado de três fileiras e três colunas.

```text
      X →
+------+------+------+
| 0,03 | 0,65 | 0,05 |
+------+------+------+
| 0,02 | 0,15 | 0,04 |
+------+------+------+
| 0,02 | 0,02 | 0,02 |
+------+------+------+
```

As maiores probabilidades estão próximas à parte superior central.
A rede calcula uma média ponderada das coordenadas para estimar
a posição do canto.

Na implementação real, usamos uma grade de 28 × 48 posições
e quatro mapas, um para cada canto.

Durante o treinamento, penalizamos diferenças entre os mapas
previstos e os mapas-alvo construídos ao redor dos cantos anotados.
Também penalizamos diferenças entre as coordenadas previstas
e as coordenadas reais da anotação.

A função de perda combina entropia cruzada sobre os mapas-alvo
gaussianos e Smooth L1 sobre as coordenadas previstas. O treinamento
utiliza AdamW, taxa de aprendizado de 0,0005 e lotes de quatro fotos.

#### Como o localizador e o classificador trabalham juntos?

Imagine uma nova fotografia, sem qualquer anotação. O classificador
espacial depende dos cantos produzidos pelo localizador por meio
da preparação das suas características de entrada.

```mermaid
flowchart TD
    A[Foto original] --> B[Encoder Qwen: primeira chamada]
    B --> C[Mapa visual original]
    C --> D[LocalizadorCarroceria]
    D --> E[Quatro cantos]
    E --> F{Contorno válido?}
    F -->|Não| X[Retornar falha de localização]
    F -->|Sim| G[Transformação de perspectiva]
    A --> G
    G --> H[Vista retificada 1152 × 288]
    H --> I[Encoder Qwen: segunda chamada]
    I --> J[Mapa visual retificado]
    F -->|Sim| K[Projetar grade sobre a foto original]
    C --> L[Amostrar características da grade original]
    K --> L
    J --> M[Amostrar características da grade retificada]
    L --> N[5120 características por célula]
    M --> N
    C --> O[Contexto global das duas vistas]
    J --> O
    N --> P[ClassificadorEspacial]
    O --> P
    P --> Q[Grade de 6 × 24 células]
```

Na primeira chamada, o Qwen extrai o mapa visual da fotografia
original. Esse mapa é mantido em memória e utilizado pelo localizador.

Os quatro cantos previstos são utilizados pela função `extrair_foto`
de duas maneiras.

1. **Correção de perspectiva.** A função `abrir_vistas` calcula
   uma transformação de perspectiva com OpenCV e cria uma
   imagem retangular de 1.152 × 288 pixels.
2. **Correspondência espacial.** A função `pontos_da_grade`
   projeta quatro pontos de amostragem por célula sobre a foto
   original utilizando os mesmos cantos.

O encoder processa a imagem retificada e produz seu segundo
mapa visual. O mapa original já calculado é reutilizado.

Para cada célula, extraímos 2.560 características do mapa original
e 2.560 do mapa retificado. A concatenação resulta em 5.120
características por célula. Também concatenamos as médias globais
dos dois mapas, resultando em um vetor de contexto com 5.120 valores.

O classificador recebe esses dois tensores, com dimensões
5.120 × 6 × 24 e 5.120, respectivamente. Sua entrada direta
é composta por características visuais preparadas geometricamente.
Os quatro cantos determinam onde essas características são
extraídas e como as células correspondem à carroceria.

Essa sequência está implementada na função `prever_foto` de
`treinar_localizador_4b.py`, que chama `extrair_mapa`,
`extrair_foto` e `prever` de `treinar_espacial_4b.py`.

### 9.2. Como treinamos as duas redes?

As duas redes próprias possuem parâmetros e objetivos de treinamento
independentes, embora utilizem o mesmo encoder congelado.

```mermaid
flowchart LR
    A[Fotos e quatro cantos anotados] --> B[Encoder e extração espacial]
    B --> C[Treinar rede de carga por 40 épocas]
    D[Classes e faixas de altura anotadas] --> C
    C --> E[classificador.pt]
    F[Fotos originais] --> G[Encoder visual congelado]
    G --> H[Treinar localizador por 80 épocas]
    I[Quatro cantos anotados] --> H
    H --> J[Pesos do localizador]
    E --> K[modelo_final.pt]
    J --> K
```

| Etapa | Dados supervisionados | Parâmetros atualizados |
|---|---|---|
| Treinamento espacial | Classes e faixas de altura de 30 fotos com cantos anotados | Classificador espacial |
| Treinamento do localizador | Quatro cantos anotados das mesmas 30 fotos | Localizador |
| Integração | Checkpoints obtidos nas etapas anteriores | Nenhum |

O classificador espacial foi treinado primeiro, durante 40 épocas,
utilizando os quatro cantos fornecidos pelas anotações.
Depois, treinamos o localizador durante 80 épocas com os mapas
visuais originais e os cantos anotados.

Na função `main` do treinamento do localizador, o classificador
espacial de referência é carregado após o treinamento do localizador.
O treinamento de localização utiliza sua própria função de perda,
sem atualizar os pesos do classificador espacial.

### 9.3. Modelo integrado e arquivos de pesos

O checkpoint `modelo_final.pt` reúne os pesos do localizador
e do classificador espacial.

Para executar a inferência, ainda precisamos dos pesos originais
do encoder em `pesos_4b/`.

| Artefato | Conteúdo |
|---|---|
| `pesos_4b/` | Pesos pré-treinados do Qwen |
| `classificador.pt` | Pesos da nossa rede espacial |
| `modelo_final.pt` | Pesos da nossa rede localizadora e uma cópia do checkpoint espacial |

A função `carregar_modelo_final` instancia o encoder visual,
a rede localizadora e a rede espacial, carregando os pesos
de cada uma e colocando as três em modo de inferência.

O projeto também investigou a localização por bordas e um detector
ONNX. O modelo integrado atual utiliza exclusivamente o localizador
treinado sobre as características do encoder visual.

### 9.4. Como um erro de localização pode afetar a carga?

Os quatro cantos determinam a posição e a orientação das 144 células.
Um erro na localização pode deslocar a grade sobre a foto, incluir
regiões externas à carroceria ou excluir áreas de carga na retificação.

Por exemplo, se o localizador deslocar um canto para fora da lateral,
uma célula pode passar a receber características do chão ou da roda.
O classificador poderá então prever uma categoria ou altura incorreta,
mesmo que seus próprios pesos estejam adequadamente treinados.

Antes de estimar a carga, `contorno_valido` verifica se existem quatro
pontos finitos, dentro dos limites normalizados da imagem, formando
um quadrilátero convexo com área superior a 1% da imagem.
Quando essa validação falha, a inferência retorna os cantos e indica
que as classes e alturas estão indisponíveis.

A validação geométrica verifica a plausibilidade do quadrilátero.
Sua correspondência com a carroceria precisa ser avaliada comparando
os cantos previstos com as anotações humanas.

Para avaliar a influência do localizador, comparamos as duas formas
de fornecer os cantos nas mesmas nove fotografias.

| Entrada de localização | Acurácia de carga | Erro médio de altura |
|---|---:|---:|
| Cantos anotados | 95,52% | 1,59 pp |
| Cantos previstos pelo localizador | 95,83% | 1,88 pp |

O localizador obteve erro médio de 9,77 pixels nos cantos e IoU médio
de 93,57% nos contornos. A integração preservou uma alta acurácia
da carga nesse conjunto, com um pequeno aumento do erro médio
de altura. A validação em novas passagens independentes continua
necessária para medir a generalização da solução.

## 10. Como avaliamos os resultados?

Comparamos cada previsão com a anotação humana correspondente.

### 10.1. Acurácia

A acurácia representa a proporção de células classificadas
corretamente.

Se um modelo acerta oito de dez células, sua acurácia é de 80%.

Na execução espacial de referência, foram 1.238 acertos em
1.296 células anotadas, equivalentes a 95,52%.

### 10.2. Erro médio de altura

Mede a diferença absoluta média entre a altura prevista e o
ponto médio da faixa anotada.

Se a altura de referência é 80% e a previsão é 75%,
o erro corresponde a cinco pontos percentuais.

O cálculo inclui as células com altura anotada e prevista.

### 10.3. Erro fora da faixa

Mede a distância entre a previsão e o intervalo anotado.
Previsões dentro do intervalo possuem erro fora da faixa igual a zero.

### 10.4. Cobertura

Indica a proporção das células com altura anotada para as quais
o modelo também forneceu uma altura.

Analisamos a cobertura junto com o erro para compreender quantas
células participaram da comparação de alturas.

### 10.5. Comparação dos modelos nas mesmas nove fotos

| Métrica | Qwen puro | QLoRA | Espacial |
|---|---:|---:|---:|
| Acurácia | 1,70% | 77,70% | 95,52% |
| Erro médio de altura | 62,51 pp | 13,30 pp | 1,59 pp |
| Erro fora da faixa | 58,76 pp | 10,37 pp | 0,27 pp |
| Cobertura | 8,27% | 95,64% | 97,36% |

O Qwen puro foi avaliado com o mesmo protocolo de consultas
por categoria utilizado no QLoRA, sem o adaptador treinado.

Os resultados demonstram a evolução observada no protocolo
específico do projeto.

### 10.6. Resultado com localização automática

Nas mesmas nove fotografias, o modelo integrado apresentou:

| Métrica | Resultado |
|---|---:|
| Contornos válidos | 9 de 9 |
| Erro médio dos cantos | 9,77 pixels |
| IoU médio dos contornos | 93,57% |
| Acurácia da carga | 95,83% |
| Erro médio de altura | 1,88 pp |

IoU representa a proporção de sobreposição entre o contorno
previsto e o contorno anotado em relação à área total dos dois.

O classificador espacial com cantos anotados continua sendo
a referência para o menor erro médio de altura.

### 10.7. Entendendo o ganho do modelo campeão

Imagine três células cuja referência anotada seja:

| Célula | Referência | QLoRA hipotético | Espacial hipotético |
|---|---|---:|---:|
| 1 | Piso exposto | 20% | 0% |
| 2 | 15% a 25% | 20% | 19,2% |
| 3 | 80% a 85% | 90% | 83,4% |

O exemplo acima é ilustrativo.

O classificador espacial pode aprender a identificar corretamente
a presença de cana e estimar diferentes alturas dentro da mesma
categoria.

Nos resultados registrados do nosso projeto, o número de células
classificadas corretamente evoluiu da seguinte maneira:

```text
Qwen puro       22 / 1296  | ▏
QLoRA         1007 / 1296  | ████████████████
Espacial      1238 / 1296  | ███████████████████
```

Também observamos uma redução do erro médio de altura.

```text
Qwen puro      62,51 pp | ███████████████████████████████
QLoRA          13,30 pp | ███████
Espacial        1,59 pp | █
```

Cada erro precisa ser interpretado junto da cobertura.
O Qwen puro forneceu alturas para apenas 8,27% das células
com altura anotada.

Os resultados demonstram o desempenho observado nas nove
fotografias utilizadas para comparação.

## 11. Como replicar o experimento

### 11.1. Ambiente necessário

Utilize o ambiente `.venv` e os pesos locais `pesos_4b/`.

O ambiente de referência possui:

| Tecnologia | Versão |
|---|---|
| Python | 3.12 |
| PyTorch | 2.9.1 |
| CUDA | 12.8 |
| Transformers | 4.57.6 |
| PEFT | 0.18.1 |
| Accelerate | 1.12.0 |
| bitsandbytes | 0.49.2 |

A GPU precisa oferecer suporte a CUDA e bfloat16.
As demais dependências estão em `requirements.txt`.

Consulte também o [README](README.md) para detalhes do ambiente.

### 11.2. Ativar o ambiente existente

Abra o PowerShell na raiz do projeto.

```powershell
.\.venv\Scripts\Activate.ps1
```

### 11.3. Anotar as fotografias

```powershell
python -u .\rotulagem_carga\servir.py --abrir
```

Salve as anotações correspondentes às fotos em `imgs_parciais/`.

### 11.4. Treinar o QLoRA

```powershell
python -u .\fine_tuning\treinar_4b_qlora.py --modelo .\pesos_4b
```

O comando utiliza a configuração padrão do script, de uma época.
É possível definir outra quantidade com `--epocas`.
O resumo histórico do QLoRA não registra a quantidade de épocas.

Os resultados são armazenados em `fine_tuning/execucoes_4b/`.

### 11.5. Treinar o classificador espacial

```powershell
python -X faulthandler -u .\fine_tuning\treinar_espacial_4b.py --modelo .\pesos_4b --epocas 40
```

Por padrão, o comando utiliza a avaliação QLoRA de referência.
Para comparar com uma nova execução QLoRA, forneça o caminho de
seu `avaliacao.json` usando o argumento `--qlora`.

O script verifica a compatibilidade das anotações de teste.

A primeira execução extrai as características visuais.
As seguintes podem reutilizar o cache existente.

### 11.6. Treinar o localizador

```powershell
python -u .\fine_tuning\treinar_localizador_4b.py --epocas 80
```

O script utiliza o classificador espacial da execução de referência
`20261218-225707-889033`. Para integrar um classificador recém-treinado,
é necessário ajustar a referência `ESPACIAL` no script.

### 11.7. Comparar as fotografias anotadas

```powershell
python -u .\fine_tuning\comparar_4b.py
```

Esse script utiliza os resultados espaciais e QLoRA registrados
na execução de referência e acrescenta as previsões do Qwen puro.

### 11.8. Realizar previsões em novas fotografias

Coloque as fotografias em `novas_imagens/` e execute:

```powershell
python -u .\fine_tuning\comparar_novas_4b.py
```

O script utiliza o localizador integrado e compara os três modelos
usando os mesmos quatro cantos previstos.

Para utilizar outro localizador treinado, informe o caminho de
seu checkpoint `modelo_final.pt` no argumento `--modelo-final`.

O resultado contém as previsões e uma galeria comparativa 3D.

## 12. Principais arquivos do projeto

| Arquivo ou pasta | Função |
|---|---|
| `imgs_parciais/` | Fotos e anotações para treino e teste |
| `dataset/` | Imagens e dados de referência |
| `exemplos/` | Exemplos de referência |
| `novas_imagens/` | Fotografias para novas inferências |
| `pesos_4b/` | Pesos originais do Qwen |
| `rotulagem_carga/servir.py` | Interface de anotação |
| `fine_tuning/treinar_4b_qlora.py` | Treinamento QLoRA |
| `fine_tuning/treinar_espacial_4b.py` | Treinamento espacial |
| `fine_tuning/treinar_localizador_4b.py` | Treinamento dos quatro cantos |
| `fine_tuning/comparar_4b.py` | Comparação dos modelos nas fotos anotadas |
| `fine_tuning/comparar_novas_4b.py` | Inferência em novas fotos |
| `fine_tuning/cache_visao_4b/` | Características visuais reutilizáveis |
| `fine_tuning/galeria_4b.html` | Template da visualização dos resultados |

## 13. Como interpretar os arquivos gerados?

| Arquivo | Conteúdo |
|---|---|
| `classificador.pt` | Pesos da rede espacial |
| `modelo_final.pt` | Pesos do localizador e classificador integrados |
| `adaptador/` | Pesos aprendidos pelo QLoRA |
| `resumo.json` | Métricas e histórico do treinamento, quando disponível |
| `avaliacao.json` | Previsões comparadas com as anotações |
| `previsoes.json` | Previsões em fotografias sem anotação |
| `comparacao_3d.html` | Galeria visual interativa |
| `localizacao.html` | Comparação dos cantos anotados e previstos |

### Resultados registrados

- [Galeria do modelo espacial](fine_tuning/execucoes_espaciais_4b/20261218-225707-889033/comparacao_3d.html)
- [Métricas do modelo espacial](fine_tuning/execucoes_espaciais_4b/20261218-225707-889033/resumo.json)
- [Diagnóstico do localizador](fine_tuning/execucoes_localizador_4b/20261219-174804-768085/localizacao.html)
- [Comparação dos três modelos](fine_tuning/execucoes_comparativas_4b/20261219-155817-761314/comparacao_3d.html)
- [Galeria de novas fotografias](fine_tuning/execucoes_novas_4b/20261219-184914-520321/comparacao_3d.html)

## 14. Limitações e próximos experimentos

O conjunto atual possui poucas fotografias e as nove imagens
de teste já influenciaram decisões de arquitetura.

Além disso, as células anotadas do teste atual abrangem piso,
carga baixa, carga alta e regiões fora da carroceria.
Ainda precisamos avaliar carga média e regiões ilegíveis.

Os resultados em fotografias sem anotação permitem uma inspeção
visual. Para calcular a acurácia nessas imagens, precisamos das
respectivas anotações de referência.

Para avaliar a generalização:

1. Coletar fotografias de novas passagens de caminhões.
2. Registrar os identificadores das passagens.
3. Separar as passagens entre treino e teste.
4. Anotar diferentes tipos e distribuições de carga.
5. Avaliar o modelo integrado em imagens independentes.
6. Comparar as previsões com as novas anotações.

Para avançar para estimativas físicas de volume e massa,
precisaremos também de medições reais que relacionem as alturas
estimadas às características da carroceria e da carga.

## 15. Glossário

| Termo | Significado |
|---|---|
| Encoder | Rede que transforma imagens em representações numéricas |
| Tensor | Estrutura de dados numérica com várias dimensões |
| Peso | Parâmetro aprendido por uma rede neural |
| Fine-tuning | Adaptação de um modelo previamente treinado |
| LoRA | Técnica de treinamento de adaptadores de baixo rank |
| QLoRA | LoRA combinado com um modelo base quantizado |
| Convolução | Operação que combina informações de regiões vizinhas |
| Época | Uma passagem pelo conjunto de treinamento |
| Lote | Grupo de exemplos usado em uma atualização |
| Loss | Valor que representa o erro utilizado no treinamento |
| Inferência | Utilização de um modelo treinado para produzir previsões |
| Checkpoint | Arquivo que armazena os parâmetros de um modelo |
| Cache | Dados pré-processados armazenados para reutilização |
| Gradiente | Informação usada para ajustar os parâmetros da rede |
