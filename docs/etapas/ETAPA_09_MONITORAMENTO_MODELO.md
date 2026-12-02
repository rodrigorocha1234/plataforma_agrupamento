# Etapa 09 — Monitoramento

## Objetivos e implementação
Definir baseline, distribuição e drift, proporção de ruído, estabilidade com alinhamento de rótulos, latência, falhas e qualidade. Thresholds YAML, sem prometer métricas não calculáveis.

## Entregáveis
Bucket monitoring, relatórios e alertas, runbook.

## Critérios de aceitação
Simular drift e falha, testar alertas e ausência de dados.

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

- **Data/hora (local):** 2026-12-01 22:06–22:11 (-03:00)
- **Estado ao término:** `AGUARDANDO_APROVACAO`
- **Execução real (`source=youtube_api`, `run_id=youtube_api_v1`, baseline `training` vs. lote `validation`):**
  - Severidade geral: **`OK`** (0 alertas)
  - Feature drift: `log_views` (`PSI=0,0312`, `KS p=0,7824`), `engagement_rate` (`PSI=0,0985`, `KS p=0,3266`)
  - Cluster drift: `psi_clusters=0,0446`, `proporcao_ruido=0,0`
  - Artefatos gravados nos 7 prefixos oficiais do bucket `monitoring` (`data_quality`, `data_drift`, `feature_drift`, `cluster_drift`, `model_stability`, `pipeline_metrics`, `alerts`).
- **Runbook operacional:** `docs/RUNBOOK_MONITORAMENTO.md` e thresholds em `config/monitoramento.yaml`.

### Testes, Type Checking e Gate Compose Final
- `.venv/bin/python -m pip check`: `No broken requirements found.` (exit 0 — **PASS**)
- `.venv/bin/mypy src tests`: `Success: no issues found in 71 source files` (exit 0 — **PASS**, modo `strict`, zero `Any`).
- `.venv/bin/pytest -k "not integracao"`: `55 passed` (exit 0 — **PASS** — inclui simulação de drift forte disparando alerta `CRITICO`, simulação de ausência de dados/lote vazio e invariância a permutação via algoritmo húngaro).
- `.venv/bin/pytest tests/test_integracao_monitoramento.py`: `1 passed` (exit 0 — **PASS**).
- Gate Compose final: **`postgres`**, **`storage`**, **`mlflow-server`**, **`p04-app-streamlit`**, **`grafana`**, **`prometheus`** em **`Up (healthy)`**; `loki`, `alloy` em `Up`; `create-bucket` em `Exited (0)`.

### Pendências e Limitações
1. Política formal de retreinamento, versionamento, rollback, histórico de versões, plano de evolução e relatório final do ciclo serão entregues na Etapa 10.

## Complemento V1.1 — motores
Ler e validar YAML de motores e regra motores-processamento. Aplicar testes nativos pertinentes à etapa, registrar versões, compatibilidade e conversões; manter gate Compose e aprovação. Etapas documentais não exigem instalação prematura.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.
