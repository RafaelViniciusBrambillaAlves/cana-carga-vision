# Regras de trabalho com o Codex

## Objetivo do projeto

Usar um modelo de visão de código aberto que rode localmente para estimar a
carga de cana na carroceria a partir de fotos. Avaliar as estimativas comparando
as previsões com as anotações de referência das imagens de teste.

## Execução e aprovação

- Rafael executa os comandos. Entregue as instruções de execução separadamente
  da prévia do código.
- Peça autorização explícita antes de executar qualquer comando, inclusive
  comandos de leitura, testes e inferências. Um pedido de código ou uma
  autorização para salvar um arquivo não vale como autorização para executar.
- Antes de criar ou alterar um arquivo, mostre no chat uma prévia em formato
  de diff, com as linhas adicionadas e removidas e o caminho de cada arquivo.
  Para um arquivo novo, mostre o conteúdo completo como linhas adicionadas.
  Use a visualização de diff do chat. Aguarde Rafael revisar e autorizar a
  gravação da versão exibida. Se a proposta mudar, mostre o novo diff e peça
  autorização novamente.
- Antes de apresentar comandos que baixam pesos, instalam dependências ou
  trocam o ambiente de execução, indique o que vai mudar, o motivo e o
  tamanho estimado do download, quando conhecido.

## Comparação dos modelos de carga

- O modelo de referência atual é o Qwen3-VL-4B com classificador espacial,
  implementado em `fine_tuning/treinar_espacial_4b.py`.
- A melhor execução registrada é `20261218-225707-889033`, com acurácia
  de 95,52% e erro médio de altura de 1,59 ponto percentual.
- A arquitetura e as instruções de uso estão no `README.md`.
- Use a `.venv` e os pesos locais em `pesos_4b/`. Proponha outro ambiente
  ou outra cópia dos pesos somente com aprovação de Rafael.
- Preserve a comparação com as mesmas nove fotos e documente diferenças
  de processamento, treinamento e saída.
- A galeria mostra a anotação original, o QLoRA 4B e o modelo espacial 4B.
- Valide a generalização em novas fotos de passagens independentes.
