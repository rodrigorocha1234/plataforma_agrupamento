# Etapa 08 — Implantação

## Objetivos e implementação
Construir Streamlit/Plotly para clusters, filtros, perfis e comparação; FastAPI opcional só se necessário; K-Means predict e DBSCAN batch/reagrupamento; Main com Facade e pontos de execução.

## Entregáveis
Aplicação em Compose, smoke test, guia de uso, execução fim a fim autorizada.

## Critérios de aceitação
Leitura Gold, conexão MLflow, healthcheck e testes de integração comprovados.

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

- **Data/hora (local):** 2026-12-01 21:55–22:05 (-03:00)
- **Estado ao término:** `AGUARDANDO_APROVACAO`
- **Aplicação em Compose:** container `p04-app-streamlit` (`Dockerfile` Python `3.12-slim` + Streamlit + Plotly), porta `8501:8501`, **`Up (healthy)`**, `curl -fsS http://localhost:8501/_stcore/health` → `ok`.
- **Execução fim a fim autorizada:** `Main().executar(run_id="youtube_api_v1", coletar_novos_dados=False, registrar_mlflow=True)` compondo `FachadaPipeline`, gravando `gold/youtube/engagement/predictions/source=youtube_api/run_id=youtube_api_v1/part-00001.parquet` (130 previsões de validação) e validando inferência individual sobre `@champion`.
- **Guia de uso:** `docs/GUIA_USO.md`.

### Testes, Type Checking e Gate Compose Final
- `.venv/bin/python -m pip check`: `No broken requirements found.` (exit 0 — **PASS**)
- `.venv/bin/mypy src tests`: `Success: no issues found in 65 source files` (exit 0 — **PASS**, modo `strict`, zero `Any`).
- `.venv/bin/pytest -k "not integracao"`: `52 passed` (exit 0 — **PASS** — inclui inferência K-Means, bloqueio de predict para DBSCAN/transdutivo e composição `Main` → `FachadaPipeline` sem efeitos em import).
- `.venv/bin/pytest tests/test_integracao_implantacao.py`: `1 passed` (exit 0 — **PASS** — pipeline completo fim a fim + Gold `predictions` + healthcheck `http://localhost:8501/_stcore/health`).
- Gate Compose final: **`postgres`**, **`storage`**, **`mlflow-server`**, **`p04-app-streamlit`**, **`grafana`**, **`prometheus`** em **`Up (healthy)`**; `loki`, `alloy` em `Up`; `create-bucket` em `Exited (0)`.

### Pendências e Limitações
1. Monitoramento de qualidade, drift de features/clusters, estabilidade temporal e alertas no bucket `monitoring` serão implementados na Etapa 09.

## Complemento V1.1 — motores
Ler e validar YAML de motores e regra motores-processamento. Aplicar testes nativos pertinentes à etapa, registrar versões, compatibilidade e conversões; manter gate Compose e aprovação. Etapas documentais não exigem instalação prematura.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.
