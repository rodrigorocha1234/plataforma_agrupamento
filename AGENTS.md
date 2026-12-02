# P04 — YouTube Engagement Clustering
Regras obrigatórias em `.agents/rules/`; fonte Python integral em `.agents/references/regras-python-originais.md`. Ler antes de programar. Python mínimo 3.12. Metodologia SENAI 10 etapas, aprovação humana entre etapas. Verificar Docker Compose antes e depois de toda etapa, inclusive antes de avançar. Usar `/p04-desenvolver` ou solicitar a skill pelo nome. Fonte de estado: `docs/estado_projeto.yaml`. Não implementar etapas futuras nem inventar evidências. Dados sintéticos por padrão. Preservar infraestrutura e dados existentes.

V1.1: ler `.agents/rules/motores-processamento.md` e os quatro YAML em `config/`. Seleções independentes e APIs nativas verificadas; aplicar gate de compatibilidade dos motores junto ao Compose.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.

## Complemento V1.5 — Expressões encadeáveis em criação e transformação
Na etapa 04, selecionar a lista `expressoes.pandas` ou `expressoes.polars` de cada item habilitado nas duas seções de `atributos.yaml`, conforme `motores.yaml`. Permitir uma ou mais expressões por item; `valor` é o resultado da expressão imediatamente anterior. Aplicar o contrato V1.5 de AST restrita, APIs nativas, dependências e testes da regra `motores-processamento.md`. Não usar eval/exec. Preservar redução opcional, gates Compose e aprovação.
