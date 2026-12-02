# Instalação
Extraia o ZIP na raiz do repositório, mantendo `.agents` (oculto no Linux), `AGENTS.md` e docs. Se existirem arquivos homônimos, faça merge manual, não sobrescreva estado ou regras existentes. Abra o workspace no Google Antigravity e uma nova conversa. Verifique Rules e Skills em Customizations. Digite `/p04-desenvolver` ou peça explicitamente a skill p04-desenvolver. Para inspeção isolada: `/p04-verificar-compose`. Para etapa específica: `/p04-etapa-01` até `/p04-etapa-10`, sempre respeitando aprovação e estado. Não use /goal para percorrer etapas automaticamente. Nenhum Compose foi fornecido ou alterado neste pacote; o agente deve inspecionar o Compose real do workspace. Nenhum código de aplicação foi implementado.

Documentação consultada: https://antigravity.google/docs/rules/ ; https://antigravity.google/docs/skills/ ; https://antigravity.google/docs/migration/workflows-to-skills/ .

V1.1: configure `config/motores.yaml` para pandas/polars e sklearn/pycaret. Leia a nova regra de motores. Os YAML são modelos de configuração, ainda não implementados em Python. Preserve estado existente ao atualizar. Valide versões e parâmetros PyCaret na instalação real.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.

## Complemento V1.5 — Expressões encadeáveis em criação e transformação
Na etapa 04, selecionar a lista `expressoes.pandas` ou `expressoes.polars` de cada item habilitado nas duas seções de `atributos.yaml`, conforme `motores.yaml`. Permitir uma ou mais expressões por item; `valor` é o resultado da expressão imediatamente anterior. Aplicar o contrato V1.5 de AST restrita, APIs nativas, dependências e testes da regra `motores-processamento.md`. Não usar eval/exec. Preservar redução opcional, gates Compose e aprovação.
