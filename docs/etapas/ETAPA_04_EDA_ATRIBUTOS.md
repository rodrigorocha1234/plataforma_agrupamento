# Etapa 04 — Análise exploratória e engenharia de atributos

## Objetivos e implementação
Estudar distribuição, mediana, percentis, correlação, escala, log1p, distância euclidiana; features taxas (fração ou % documentado), idade, views/dia; tratar zero; evitar redundância; FS01 views/likes, FS02 views/likes/comments, FS03 log views/engajamento, FS04 views/dia/like/comment rate, FS05 selecionadas, FS06 PCA.

## Entregáveis
Relatório EDA, features Silver, definição de conjuntos, notebooks didáticos sem persistência local de outputs de dados.

## Critérios de aceitação
Fórmulas testadas, sem infinitos, origem e versão rastreáveis.

## Checklist obrigatório
- [ ] Ler regras Python e estado do projeto.
- [ ] Gate Compose inicial e dependências necessárias.
- [ ] Explicar conceitos e decisões antes de implementar.
- [ ] Implementar somente escopo da etapa.
- [ ] Executar testes e type checking aplicáveis; registrar comandos e resultados.
- [ ] Gate Compose final, evidências sanitizadas e diff.
- [ ] Registrar riscos, pendências e entregáveis reais.
- [ ] Solicitar aprovação explícita.

## Evidências de execução (preencher)
Não executada.

## Complemento V1.1 — motores
Ler e validar YAML de motores e regra motores-processamento. Aplicar testes nativos pertinentes à etapa, registrar versões, compatibilidade e conversões; manter gate Compose e aprovação. Etapas documentais não exigem instalação prematura.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.

## Complemento V1.5 — Expressões encadeáveis em criação e transformação
Na etapa 04, selecionar a lista `expressoes.pandas` ou `expressoes.polars` de cada item habilitado nas duas seções de `atributos.yaml`, conforme `motores.yaml`. Permitir uma ou mais expressões por item; `valor` é o resultado da expressão imediatamente anterior. Aplicar o contrato V1.5 de AST restrita, APIs nativas, dependências e testes da regra `motores-processamento.md`. Não usar eval/exec. Preservar redução opcional, gates Compose e aprovação.
