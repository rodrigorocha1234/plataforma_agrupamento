# Etapa 06 — Avaliação

## Objetivos e implementação
Inércia para K-Means, cotovelo, silhouette, DB, CH, estabilidade por ARI em amostras comparáveis, ruído e custo. Comparar mesmo espaço; declarar tratamento de ruído; métricas indefinidas como nulas, não zero.

## Entregáveis
Relatório de avaliação Gold e MLflow, gráficos e interpretação.

## Critérios de aceitação
Métricas reproduzíveis, casos degenerados testados, interpretação qualitativa.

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

- **Data/hora (local):** 2026-12-01 21:34–21:46 (-03:00)
- **Estado ao término:** `AGUARDANDO_APROVACAO`
- **Run ID Avaliação:** `youtube_api_v1` (`source=youtube_api`, 9 experimentos avaliados no mesmo espaço comum `StandardScaler(SimpleImputer(median)(log_views, engagement_rate))`)

### Artefatos persistidos no RustFS Gold e MLflow
- `gold/youtube/engagement/model_evaluation/source=youtube_api/run_id=youtube_api_v1/part-00001.parquet`
- `gold/youtube/engagement/model_comparison/source=youtube_api/run_id=youtube_api_v1/part-00001.parquet`
- `gold/youtube/engagement/cluster_profiles/source=youtube_api/run_id=youtube_api_v1/part-00001.parquet`
- `gold/youtube/engagement/dimensionality_reduction/source=youtube_api/run_id=youtube_api_v1/part-00001.parquet` (`finalidade=visualizacao`)
- `governance/youtube/manifests/source=youtube_api/run_id=youtube_api_v1/manifest_avaliacao_gold.json`
- Run consolidada de avaliação registrada no MLflow Server (`http://localhost:5000`, `etapa=06_avaliacao`).
- Relatório documental completo: `docs/RELATORIO_AVALIACAO_MODELOS.md`.

### Testes, Type Checking e Gate Compose Final
- `.venv/bin/python -m pip check`: `No broken requirements found.` (exit 0 — **PASS**)
- `.venv/bin/mypy src tests`: `Success: no issues found in 52 source files` (exit 0 — **PASS**, modo `strict`, zero `Any`).
- `.venv/bin/pytest -k "not integracao"`: `47 passed` (exit 0 — **PASS** — inclui casos degenerados retornando `None`, estabilidade ARI reproduzível para K-Means/DBSCAN/Hierárquico, cotovelo, perfis com ruído e projeção 2D isolada).
- `.venv/bin/pytest tests/test_integracao_avaliacao.py`: `1 passed` (exit 0 — **PASS**).
- Gate Compose final: `postgres`, `storage`, `mlflow-server`, `grafana`, `prometheus` em **`Up (healthy)`**; `loki`, `alloy` em `Up`; `create-bucket` em `Exited (0)`.

### Pendências e Limitações
1. A seleção formal do modelo campeão, Model Card, ADR de seleção e registro no MLflow Model Registry pertencem à Etapa 07.
2. Gráficos interativos Plotly/Streamlit serão expostos na aplicação da Etapa 08 consumindo diretamente os Parquets Gold gravados no RustFS.

## Complemento V1.1 — motores
Ler e validar YAML de motores e regra motores-processamento. Aplicar testes nativos pertinentes à etapa, registrar versões, compatibilidade e conversões; manter gate Compose e aprovação. Etapas documentais não exigem instalação prematura.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.
