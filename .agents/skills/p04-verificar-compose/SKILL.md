---
name: p04-verificar-compose
description: 'Inspeciona e valida o Docker Compose existente e os serviços necessários antes e depois de cada etapa.'
---
Aplicar integralmente `.agents/rules/docker-compose.md`. Identificar configuração efetiva, verificar sintaxe, daemon, serviços e saúde; registrar resultados sanitizados com PASS, FAIL ou NA justificado. Não iniciar etapa seguinte. Se necessário modificar Compose dentro do escopo autorizado, preservar volumes e revisar diff. Nunca imprimir .env ou configuração renderizada com segredos. Se comando indisponível, registrar bloqueio real.

Validar também motores e dependências selecionados conforme regra motores-processamento; registrar versão, importação e teste pertinente sem expor segredos.

Validar a seção `pre_processamento` conforme a regra V1.2, no escopo da etapa; não antecipar implementação nem omitir os gates Compose.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.
