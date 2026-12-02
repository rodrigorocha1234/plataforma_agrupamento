# Etapa 10 — Manutenção e melhoria contínua

## Objetivos e implementação
Definir gatilhos e processo de retreinamento, comparar challenger/champion, rollback, retenção/deleção conforme origem, atualização de dependências, revisão das hipóteses.

## Entregáveis
Runbook, plano de evolução, histórico de versões e relatório final.

## Critérios de aceitação
Teste de rollback não destrutivo, critérios para novo ciclo e autorização humana.

## Checklist obrigatório
- [x] Ler regras Python e estado do projeto.
- [x] Gate Compose inicial e dependências necessárias.
- [x] Explicar conceitos e decisões antes de implementar.
- [x] Implementar somente escopo da etapa.
- [x] Executar testes e type checking aplicáveis; registrar comandos e resultados.
- [x] Gate Compose final, evidências sanitizadas e diff.
- [x] Registrar riscos, pendências e entregáveis reais.
- [x] Solicitar aprovação explícita.

## Evidências de execução (preencher)

- **Data/hora (local):** 2026-12-01 22:12–22:16 (-03:00)
- **Estado ao término:** `AGUARDANDO_APROVACAO` (conclusão do Ciclo 1 — 10 etapas SENAI)
- **Rollback não destrutivo comprovado:** `tests/test_integracao_rollback.py` validou alternância do alias `@champion` no MLflow Model Registry (`v2 → v1 → v2`) preservando integralmente todas as versões e gravando auditoria em `governance/youtube/lineage/`.
- **Entregáveis documentais concluídos:**
  - `docs/RUNBOOK_MANUTENCAO.md`
  - `docs/PLANO_EVOLUCAO.md`
  - `docs/HISTORICO_VERSOES.md`
  - `docs/RELATORIO_FINAL_CICLO_01.md`

### Testes, Type Checking e Gate Compose Final
- `.venv/bin/python -m pip check`: `No broken requirements found.` (exit 0 — **PASS**)
- `.venv/bin/mypy src tests`: `Success: no issues found in 75 source files` (exit 0 — **PASS**, modo `strict`, zero `Any`).
- `.venv/bin/pytest -k "not integracao"`: `57 passed` (exit 0 — **PASS**).
- `.venv/bin/pytest tests/test_integracao_rollback.py`: `1 passed` (exit 0 — **PASS** — total de 66 testes no projeto).
- Gate Compose final: **`postgres`**, **`storage`**, **`mlflow-server`**, **`p04-app-streamlit`**, **`grafana`**, **`prometheus`** em **`Up (healthy)`**; `http://localhost:5000/health` → `OK`; `http://localhost:8501/_stcore/health` → `ok`.

### Pendências e Limitações (Candidatas ao Ciclo 2)
1. `pycaret` permanece pendente de validação futura quando houver release compatível com Python 3.12+.
2. Expansão para `FS04`/`FS06`, HDBSCAN/GMM e exportação de métricas para Prometheus/Grafana documentadas em `docs/PLANO_EVOLUCAO.md`.

## Complemento V1.1 — motores
Ler e validar YAML de motores e regra motores-processamento. Aplicar testes nativos pertinentes à etapa, registrar versões, compatibilidade e conversões; manter gate Compose e aprovação. Etapas documentais não exigem instalação prematura.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.
