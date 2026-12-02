# Etapa 10 — Manutenção e melhoria contínua

## Objetivos e implementação
Definir gatilhos e processo de retreinamento, comparar challenger/champion, rollback, retenção/deleção conforme origem, atualização de dependências, revisão das hipóteses.

## Entregáveis
Runbook, plano de evolução, histórico de versões e relatório final.

## Critérios de aceitação
Teste de rollback não destrutivo, critérios para novo ciclo e autorização humana.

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
