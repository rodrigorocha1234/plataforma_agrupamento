---
name: p04-desenvolver
description: 'Inicia ou retoma o projeto P04, executando uma única etapa SENAI por autorização.'
---
Leia AGENTS.md, regras, docs/PLANO_ETAPAS.md, docs/estado_projeto.yaml e docs/ARQUITETURA_DATALAKE.md. Leia o arquivo integral de regras Python antes de programar. Se estado PENDENTE na etapa 01, iniciar quando usuário invocar esta skill. Se AGUARDANDO_APROVACAO, pedir autorização, não executar próxima. Se aprovação explícita para etapa seguinte, registrar aprovação anterior, validar Compose novamente e executar somente a próxima via skill correspondente. Se BLOQUEADA, corrigir apenas dentro da etapa autorizada; revalidar. Ao concluir gate final e testes, salvar evidências e marcar AGUARDANDO_APROVACAO. Encerrar a resposta com pergunta de avanço. Não usar execução autônoma multi-etapas.

Antes de qualquer etapa, ler regra motores-processamento e os YAML de config; aplicar gate de motores e Compose, sem fallback silencioso.

Validar a seção `pre_processamento` conforme a regra V1.2, no escopo da etapa; não antecipar implementação nem omitir os gates Compose.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.

## Complemento V1.5 — Expressões encadeáveis em criação e transformação
Na etapa 04, selecionar a lista `expressoes.pandas` ou `expressoes.polars` de cada item habilitado nas duas seções de `atributos.yaml`, conforme `motores.yaml`. Permitir uma ou mais expressões por item; `valor` é o resultado da expressão imediatamente anterior. Aplicar o contrato V1.5 de AST restrita, APIs nativas, dependências e testes da regra `motores-processamento.md`. Não usar eval/exec. Preservar redução opcional, gates Compose e aprovação.
