# Plano P04 — ciclo SENAI

Cada etapa exige inspeção Compose antes/depois, testes aplicáveis, evidências e aprovação humana.

| Etapa | Fase | Entregável |
|---|---|---|
| 01 | [Definição do problema](etapas/ETAPA_01_DEFINICAO_PROBLEMA.md) | Documento de problema, critérios de sucesso, ADR de escopo e estratégia de dados sintéticos/real. |
| 02 | [Coleta e entendimento dos dados](etapas/ETAPA_02_COLETA_DADOS.md) | Bronze JSON, manifests, dicionário, testes de contrato e qualidade inicial. |
| 03 | [Preparação dos dados](etapas/ETAPA_03_PREPARACAO_DADOS.md) | Silver Parquet, relatório de qualidade, registros rejeitados. |
| 04 | [Análise exploratória e engenharia de atributos](etapas/ETAPA_04_EDA_ATRIBUTOS.md) | Relatório EDA, features Silver, definição de conjuntos, notebooks didáticos sem persistência local de outputs de dados. |
| 05 | [Modelagem](etapas/ETAPA_05_MODELAGEM_ALGORITMOS.md) | Pipelines, runs MLflow, modelos e atribuições Gold. |
| 06 | [Avaliação](etapas/ETAPA_06_AVALIACAO_MODELOS.md) | Relatório de avaliação Gold e MLflow, gráficos e interpretação. |
| 07 | [Seleção do modelo](etapas/ETAPA_07_SELECAO_MODELO.md) | Model Card, ADR, Registry, tabela de comparação e seleção. |
| 08 | [Implantação](etapas/ETAPA_08_IMPLANTACAO_MODELO.md) | Aplicação em Compose, smoke test, guia de uso, execução fim a fim autorizada. |
| 09 | [Monitoramento](etapas/ETAPA_09_MONITORAMENTO_MODELO.md) | Bucket monitoring, relatórios e alertas, runbook. |
| 10 | [Manutenção e melhoria contínua](etapas/ETAPA_10_MANUTENCAO_CONTINUA.md) | Runbook, plano de evolução, histórico de versões e relatório final. |

V1.1: etapa 02 valida configuração dos motores; 03–04 aplicam motor tabular; 05–07 aplicam motor ML e comparação de configurações; 08–10 preservam versões, contratos e monitoramento. Testar matriz de quatro combinações quando ambientes compatíveis. K-Means manual restrito ao laboratório.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.

## Complemento V1.5 — Expressões encadeáveis em criação e transformação
Na etapa 04, selecionar a lista `expressoes.pandas` ou `expressoes.polars` de cada item habilitado nas duas seções de `atributos.yaml`, conforme `motores.yaml`. Permitir uma ou mais expressões por item; `valor` é o resultado da expressão imediatamente anterior. Aplicar o contrato V1.5 de AST restrita, APIs nativas, dependências e testes da regra `motores-processamento.md`. Não usar eval/exec. Preservar redução opcional, gates Compose e aprovação.
