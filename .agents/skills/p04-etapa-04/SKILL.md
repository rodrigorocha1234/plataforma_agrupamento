---
name: p04-etapa-04
description: 'Executa somente a etapa 04 do P04: Análise exploratória e engenharia de atributos, com aprovação e verificação Docker Compose.'
---
Ler `.agents/rules/` e `docs/estado_projeto.yaml`. Confirmar que a etapa 04 é a próxima autorizada. Seguir `docs/etapas/ETAPA_04_EDA_ATRIBUTOS.md`. Aplicar a skill `p04-verificar-compose` antes e depois. Se bloqueada, interromper. Atualizar estado e evidências. Não iniciar outra etapa; solicitar aprovação explícita.

Validar a seção `pre_processamento` conforme a regra V1.2, no escopo da etapa; não antecipar implementação nem omitir os gates Compose.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.

## Complemento V1.5 — Expressões encadeáveis em criação e transformação
Na etapa 04, selecionar a lista `expressoes.pandas` ou `expressoes.polars` de cada item habilitado nas duas seções de `atributos.yaml`, conforme `motores.yaml`. Permitir uma ou mais expressões por item; `valor` é o resultado da expressão imediatamente anterior. Aplicar o contrato V1.5 de AST restrita, APIs nativas, dependências e testes da regra `motores-processamento.md`. Não usar eval/exec. Preservar redução opcional, gates Compose e aprovação.
