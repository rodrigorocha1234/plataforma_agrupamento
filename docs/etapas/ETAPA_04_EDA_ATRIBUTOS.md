# Etapa 04 — Análise exploratória e engenharia de atributos

## Objetivos e implementação
Estudar distribuição, mediana, percentis, correlação, escala, log1p, distância euclidiana; features taxas (fração ou % documentado), idade, views/dia; tratar zero; evitar redundância; FS01 views/likes, FS02 views/likes/comments, FS03 log views/engajamento, FS04 views/dia/like/comment rate, FS05 selecionadas, FS06 PCA.

## Entregáveis
Relatório EDA, features Silver, definição de conjuntos, notebooks didáticos sem persistência local de outputs de dados.

## Critérios de aceitação
Fórmulas testadas, sem infinitos, origem e versão rastreáveis.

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

- **Data/hora (local):** 2026-12-01 21:10–21:17 (-03:00)
- **Estado ao término:** `AGUARDANDO_APROVACAO`
- **Run ID Features Silver:** `etapa04_sintetico_v1` (a partir de `etapa03_sintetico_v1`, `source=synthetic`, motor ativo `pandas`)

### Artefatos persistidos no RustFS (zero persistência local de dados)
- **Bucket `silver`:** `youtube/features/engagement/source=synthetic/run_id=etapa04_sintetico_v1/part-00001.parquet` (893 registros, 24 colunas, 0 infinitos)
- **Bucket `governance`:**
  - `youtube/manifests/source=synthetic/run_id=etapa04_sintetico_v1/manifest_atributos_silver.json` (hashes SHA-256 das expressões, ordem, motor, versões e conjuntos `FS01`–`FS06`)
  - `youtube/quality_reports/source=synthetic/run_id=etapa04_sintetico_v1/relatorio_eda_atributos.json`

### Gate Docker Compose (Inicial e Final — sanitizado)
- `docker version`: `29.9.3 / 29.9.3` (exit 0 — **PASS**)
- `docker compose version`: `v5.7.0` (exit 0 — **PASS**)
- `docker compose config --quiet`: exit 0 (**PASS**)
- `docker compose --profile servico_ml --profile dashboard ps -a`: `postgres`, `storage`, `grafana`, `prometheus` em `Up (healthy)`; `loki`, `alloy` em `Up`; `create-bucket` em `Exited (0)`; `mlflow-server` permanece em `Restarting (2)` (a corrigir na Etapa 05).

### Testes V1.5, Segurança AST, Paridade e Type Checking
- `.venv/bin/python -m pip check`: `No broken requirements found.` (exit 0 — **PASS**)
- `.venv/bin/mypy src tests`: `Success: no issues found in 35 source files` (exit 0 — **PASS**, modo `strict`, zero `Any`).
- `.venv/bin/pytest -k "not integracao"`: `37 passed` (exit 0 — **PASS** — 6 criação + 6 transformação em Pandas e Polars, 1/2/3+ expressões com `valor`, segurança AST sem `eval`/`exec`, dependências desabilitadas, domínio idade negativa e `log1p <= -1`, `FS06` não aplicável).
- `.venv/bin/pytest tests/test_integracao_rustfs.py tests/test_integracao_silver.py tests/test_integracao_atributos.py`: `3 passed` (exit 0 — **PASS**).

### Pendências e Limitações
1. `mlflow-server` segue reiniciando por `--allowed-hosts` incompatível com `ghcr.io/mlflow/mlflow:v2.16.0` — correção obrigatória na Etapa 05 antes do rastreamento MLflow.
2. `pycaret` será avaliado e testado quanto à compatibilidade com Python 3.12.3 na Etapa 05.
3. `FS06` (PCA) permanece marcado como `nao_aplicavel_flag_desligada` pois `reducao_dimensional.habilitado` é `false` em `config/atributos.yaml`.

## Complemento V1.1 — motores
Ler e validar YAML de motores e regra motores-processamento. Aplicar testes nativos pertinentes à etapa, registrar versões, compatibilidade e conversões; manter gate Compose e aprovação. Etapas documentais não exigem instalação prematura.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.

## Complemento V1.5 — Expressões encadeáveis em criação e transformação
Na etapa 04, selecionar a lista `expressoes.pandas` ou `expressoes.polars` de cada item habilitado nas duas seções de `atributos.yaml`, conforme `motores.yaml`. Permitir uma ou mais expressões por item; `valor` é o resultado da expressão imediatamente anterior. Aplicar o contrato V1.5 de AST restrita, APIs nativas, dependências e testes da regra `motores-processamento.md`. Não usar eval/exec. Preservar redução opcional, gates Compose e aprovação.
