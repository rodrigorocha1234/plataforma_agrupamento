# Etapa 02 — Coleta e entendimento dos dados

## Objetivos e implementação
Gerar dataset sintético reproduzível com seed; schema semelhante à API; implementar adaptador real condicionado a autorização; paginação, retry/backoff, quota, erros e origem. Descobrir uploads via channels.list e playlistItems.list; videos.list para estatísticas.

## Entregáveis
Bronze JSON, manifests, dicionário, testes de contrato e qualidade inicial.

## Critérios de aceitação
Teste de integração RustFS e leitura dos dados; sem API real não autorizada.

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

- **Data/hora (local):** 2026-12-01 20:52–21:01 (-03:00)
- **Estado ao término:** `AGUARDANDO_APROVACAO`
- **Run ID oficial da Etapa 02:** `etapa02_sintetico_v1` (`source=synthetic`, `semente=42`, `timestamp_utc=2026-12-01T21:00:00.000000Z`)

### Artefatos persistidos no RustFS (zero persistência local de dados)
- **Bucket `bronze`:**
  - `youtube/channels/source=synthetic/year=2026/month=12/day=01/run_id=etapa02_sintetico_v1/part-00001.json` (20 registros)
  - `youtube/playlists/source=synthetic/year=2026/month=12/day=01/run_id=etapa02_sintetico_v1/part-00001.json` (20 registros)
  - `youtube/playlist_items/source=synthetic/year=2026/month=12/day=01/run_id=etapa02_sintetico_v1/part-00001.json` (1000 registros)
  - `youtube/videos/source=synthetic/year=2026/month=12/day=01/run_id=etapa02_sintetico_v1/part-00001.json` (1010 registros brutos)
  - `youtube/video_categories/source=synthetic/year=2026/month=12/day=01/run_id=etapa02_sintetico_v1/part-00001.json` (2 registros)
- **Bucket `governance`:**
  - `youtube/manifests/source=synthetic/run_id=etapa02_sintetico_v1/manifest_coleta_bronze.json`
  - `youtube/data_dictionary/source=synthetic/run_id=etapa02_sintetico_v1/dicionario_dados_bronze.json`
  - `youtube/quality_reports/source=synthetic/run_id=etapa02_sintetico_v1/qualidade_inicial_bronze.json`

### Indicadores de Qualidade Inicial (`etapa02_sintetico_v1`)
- `total_canais`: 20 | `total_playlists`: 20 | `total_itens_playlist`: 1000 | `total_categorias`: 2
- `total_videos_brutos`: 1010 | `total_videos_unicos_chave`: 1000 | `duplicatas_chave_video_snapshot`: 10
- `videos_live_confirmada`: 33 | `videos_short_confirmado`: 68 | `videos_regulares_curtos_ate_60s`: 24
- `videos_view_count_negativo`: 9 | `videos_view_count_zero`: 6 | `videos_view_count_nulo`: 0

### Gate Docker Compose (Inicial e Final — sanitizado)
- `docker version`: `29.9.3 / 29.9.3` (exit 0 — **PASS**)
- `docker compose version`: `v5.7.0` (exit 0 — **PASS**)
- `docker compose config --quiet`: exit 0 (**PASS**)
- `docker compose --profile servico_ml up --no-deps create-bucket`: exit 0 (**PASS**) — preservou `mlflow-bucket` e `youtube-comentarios` e criou `bronze`, `silver`, `gold`, `mlflow-artifacts`, `monitoring`, `governance`.
- `docker compose --profile servico_ml --profile dashboard ps -a`: `postgres`, `storage`, `grafana`, `prometheus` em `Up (healthy)`; `loki`, `alloy` em `Up`; `create-bucket` em `Exited (0)`; `mlflow-server` permanece em `Restarting (2)` (pendência já registrada para etapa MLflow).

### Testes, Type Checking e Motores
- `.venv/bin/python --version`: `Python 3.12.3` (**PASS**)
- `.venv/bin/python -m pip check`: `No broken requirements found.` (**PASS**)
- Versões instaladas: `pandas 2.3.3`, `polars 1.44.2`, `pyarrow 20.0.0`, `numpy 2.5.5`, `scikit-learn 1.9.1`, `boto3 1.44.17`, `PyYAML 6.0.4`, `pytest 8.4.2`, `mypy 1.20.2`. (`pycaret` inativo no YAML e não instalado ainda — validação planejada para Etapa 05).
- `.venv/bin/mypy src tests`: `Success: no issues found in 18 source files` (exit 0 — **PASS**, modo `strict`, zero `Any`).
- `.venv/bin/pytest -k "not integracao_rustfs"`: `14 passed` (exit 0 — **PASS**).
- `.venv/bin/pytest tests/test_integracao_rustfs.py`: `1 passed` (exit 0 — **PASS** — smoke test RustFS + coleta Bronze + leitura em Pandas e Polars + governança).

### Pendências e Limitações
1. `mlflow-server` continua reiniciando por `--allowed-hosts` incompatível com `ghcr.io/mlflow/mlflow:v2.16.0` (a corrigir antes da Etapa 05).
2. `pycaret` não está instalado ainda (motor ML ativo é `sklearn`); sua compatibilidade com Python 3.12.3 será validada quando o motor ML for exercitado na Etapa 05.
3. A coleta via YouTube Data API v3 permanece bloqueada (`api_real.habilitado: false`) até validação formal de compliance.

## Complemento V1.1 — motores
Ler e validar YAML de motores e regra motores-processamento. Aplicar testes nativos pertinentes à etapa, registrar versões, compatibilidade e conversões; manter gate Compose e aprovação. Etapas documentais não exigem instalação prematura.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.
