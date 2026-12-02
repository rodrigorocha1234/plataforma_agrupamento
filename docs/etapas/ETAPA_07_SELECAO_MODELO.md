# Etapa 07 — Seleção do modelo

## Objetivos e implementação
Comparar qualidade 35%, interpretabilidade 25%, estabilidade 20%, custo 10%, utilidade 10% (proposta configurável); normalizar critérios e documentar desempate; registrar limitações.

## Entregáveis
Model Card, ADR, Registry, tabela de comparação e seleção.

## Critérios de aceitação
Modelo justificado, preprocessor e versões vinculados; sem promoção sem evidências.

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

- **Data/hora (local):** 2026-12-01 21:48–21:53 (-03:00)
- **Estado ao término:** `AGUARDANDO_APROVACAO`
- **Modelo campeão selecionado:** `kmeans_padrao` (`KMeans(k=4)` + `SimpleImputer(median)` + `StandardScaler`), pontuação multicritério **`0,8658`** (1º de 9 candidatos, 3 inelegíveis bloqueados).
- **MLflow Model Registry:** `p04_youtube_engagement_clustering` — versão **`1`**, alias **`@champion`**, `run_id=57d5d75719c94a3d89465d88c846618a`, artefato `s3://mlflow-artifacts/modelos/youtube_api/youtube_api_v1/kmeans_padrao/pipeline_modelo.pkl`.

### Artefatos entregues
- `gold/youtube/engagement/model_selection/source=youtube_api/run_id=youtube_api_v1/part-00001.parquet`
- `governance/youtube/manifests/source=youtube_api/run_id=youtube_api_v1/manifest_selecao_modelo.json`
- `docs/MODEL_CARD.md`, `docs/ADR_002_SELECAO_MODELO.md`, `config/selecao.yaml`.

### Testes, Type Checking e Gate Compose Final
- `.venv/bin/python -m pip check`: `No broken requirements found.` (exit 0 — **PASS**)
- `.venv/bin/mypy src tests`: `Success: no issues found in 57 source files` (exit 0 — **PASS**, modo `strict`, zero `Any`).
- `.venv/bin/pytest -k "not integracao"`: `50 passed` (exit 0 — **PASS** — inclui validação de pesos YAML, bloqueio sem evidências e normalização multicritério).
- `.venv/bin/pytest tests/test_integracao_selecao.py`: `1 passed` (exit 0 — **PASS** — verificação real do alias `champion` no MLflow Model Registry).
- Gate Compose final: `postgres`, `storage`, `mlflow-server`, `grafana`, `prometheus` em **`Up (healthy)`**; `loki`, `alloy` em `Up`; `create-bucket` em `Exited (0)`.

### Pendências e Limitações
1. A aplicação Streamlit/Plotly e o serviço em Docker Compose, bem como a classe `Main` (`aplicacao_principal.py`) com `FachadaPipeline` (`fachada_pipeline.py`), serão implementados na Etapa 08.

## Complemento V1.1 — motores
Ler e validar YAML de motores e regra motores-processamento. Aplicar testes nativos pertinentes à etapa, registrar versões, compatibilidade e conversões; manter gate Compose e aprovação. Etapas documentais não exigem instalação prematura.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.
