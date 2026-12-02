---
name: p04-etapa-10
description: 'Executa somente a etapa 10 do P04: Manutenção e melhoria contínua, com aprovação e verificação Docker Compose.'
---
Ler `.agents/rules/` e `docs/estado_projeto.yaml`. Confirmar que a etapa 10 é a próxima autorizada. Seguir `docs/etapas/ETAPA_10_MANUTENCAO_CONTINUA.md`. Aplicar a skill `p04-verificar-compose` antes e depois. Se bloqueada, interromper. Atualizar estado e evidências. Não iniciar outra etapa; solicitar aprovação explícita.

Validar a seção `pre_processamento` conforme a regra V1.2, no escopo da etapa; não antecipar implementação nem omitir os gates Compose.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.
