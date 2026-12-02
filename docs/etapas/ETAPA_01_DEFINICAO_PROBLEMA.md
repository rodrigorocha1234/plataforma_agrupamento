# Etapa 01 — Definição do problema

## Objetivos e implementação
Definir pergunta, unidade, população, escopo, hipóteses, critérios e limites; estudar distância, densidade e ausência de rótulos.

## Entregáveis
Documento de problema, critérios de sucesso, ADR de escopo e estratégia de dados sintéticos/real.

## Critérios de aceitação
Problema e critérios claros; nenhuma implementação antecipada.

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

- **Data/hora (local):** 2026-12-01 20:47–20:50 (-03:00)
- **Estado ao término:** `AGUARDANDO_APROVACAO`
- **Entregáveis produzidos:**
  - `docs/DEFINICAO_PROBLEMA.md` (definição do problema, fundamentação teórica, hipóteses, critérios de sucesso e limites)
  - `docs/ADR_001_ESCOPO_E_ESTRATEGIA_DADOS.md` (ADR de escopo, estratégia sintético vs. real, Medallion RustFS e motores V1.5)
  - `docs/etapas/ETAPA_01_DEFINICAO_PROBLEMA.md` (atualizado com checklist e evidências sanitizadas)
  - `docs/estado_projeto.yaml` (atualizado para `AGUARDANDO_APROVACAO`)
- **Inexistência de código antecipado:** confirmado (`src/`, `app_build/`, `configuracoes/` vazios; `docker-compose.yaml` e volumes preservados sem alterações).

### Gate Docker Compose (Inicial e Final — sanitizado)

| Verificação | Comando | Código de saída | Resultado | Observação |
|---|---|---:|---|---|
| Versão Docker | `docker version` | 0 | **PASS** | Client/Server `29.9.3`, API `1.56` |
| Versão Compose | `docker compose version` | 0 | **PASS** | `v5.7.0` |
| Projeto Compose ativo | `docker compose ls` | 0 | **PASS** | Projeto `agrupamento` em `/home/rodrigo/PycharmProjects/agrupamento/docker-compose.yaml` |
| Validação de sintaxe | `docker compose config --quiet` | 0 | **PASS** | Sintaxe válida (sem imprimir segredos) |
| Serviços configurados | `docker compose --profile servico_ml --profile dashboard config --services` | 0 | **PASS** | `postgres`, `storage`, `create-bucket`, `mlflow`, `grafana`, `loki`, `alloy`, `prometheus` |
| Estado dos containers | `docker compose --profile servico_ml --profile dashboard ps -a` | 0 | **WARN / REGISTRO** | `postgres` (5432), `storage` (9000-9001), `grafana` (3000), `prometheus` (9090): `Up (healthy)`; `loki` (3100), `alloy` (12345): `Up`; `create-bucket`: `Exited (0)`; **`mlflow-server` (`ghcr.io/mlflow/mlflow:v2.16.0`): `Restarting (2)`** |
| Diagnóstico `mlflow-server` | `docker logs --tail 25 mlflow-server` | 0 | **PENDÊNCIA REGISTRADA** | Falha na inicialização: `Error: No such option: --allowed-hosts` (flag incompatível com MLflow `v2.16.0`). Não bloqueia Etapa 01 documental; corrigir antes da Etapa 05. |
| Presença de `.env` / `.env.example` | `ls -la .env*` | 0 | **NA (Etapa 01)** | Nenhum `.env` ou `.env.example` na raiz; `docker-compose.yaml` usa defaults embutidos. Criar `.env.example` em etapa autorizada. |
| Rede e volumes | Inspeção de `docker-compose.yaml` | — | **PASS** | Rede `mlflow-network` (`172.20.0.0/16`); volumes locais de infraestrutura preservados (`./pgdata`, `./storage-data`, `./grafana_data`, `./prometheus_data`). |

### Validação de Ambiente Python, Motores e YAML (V1.1–V1.5)

| Verificação | Comando / Origem | Código de saída | Resultado | Observação |
|---|---|---:|---|---|
| Python do ambiente | `.venv/bin/python --version` | 0 | **PASS** | `Python 3.12.3` (>= 3.12 exigido) |
| Integridade de pacotes | `.venv/bin/python -m pip check` | 0 | **PASS** | `No broken requirements found.` |
| Pacotes instalados | `.venv/bin/python -m pip list` | 0 | **NA (Etapa 01)** | Apenas `pip 26.3`; instalação de `pandas`, `polars`, `scikit-learn`, `pycaret`, `pytest`, `mypy`/`pyright` adiada para etapas de implementação (Etapa 02+). |
| `config/motores.yaml` | Leitura integral | — | **PASS** | `processamento.motor: pandas`, `machine_learning.motor: sklearn` |
| `config/processamento.yaml` | Leitura integral | — | **PASS** | V1.2/V1.3 validado: limpeza separada de `transformacoes_ml`, `incluir: [log_views, engagement_rate]`, sem redução dimensional em `transformacoes_ml`. |
| `config/atributos.yaml` | Leitura integral | — | **PASS** | V1.5 validado: listas de expressões `pandas`/`polars` em criação e transformação (`video_age_days`, `engagement_rate` com `valor`, `log_views` habilitados); `reducao_dimensional.habilitado: false`. |
| `config/modelos.yaml` | Leitura integral | — | **PASS** | `algoritmos_ativos: [kmeans, dbscan, hierarchical]`, `semente: 42`. |
| Pytest / Type checking | N/A na Etapa 01 | — | **NA (Etapa 01)** | Sem código Python implementado nesta etapa documental. |

### Pendências e Riscos para Etapas Futuras
1. **MLflow (`mlflow-server`):** Corrigir incompatibilidade `--allowed-hosts` em `ghcr.io/mlflow/mlflow:v2.16.0` (remover opção ou atualizar versão da imagem) em etapa autorizada antes do rastreamento MLflow.
2. **Buckets P04 no RustFS:** Criar os 6 buckets (`bronze`, `silver`, `gold`, `mlflow-artifacts`, `monitoring`, `governance`) na Etapa 02 preservando os buckets existentes (`mlflow-bucket`, `youtube-comentarios`).
3. **Dependências Python e matriz de motores:** Instalar e validar em Etapa 02+ as dependências de `pandas`, `polars`, `scikit-learn`, `boto3`/`pyarrow`, `pytest` e type checker `strict`, e testar compatibilidade real do `pycaret` com Python 3.12.3 antes de habilitá-lo.
4. **`.env.example` e serviço da aplicação:** Criar `.env.example` sem segredos e estruturar Dockerfile/serviço da aplicação nas etapas pertinentes (Etapas 02 e 08).

## Complemento V1.1 — motores
Ler e validar YAML de motores e regra motores-processamento. Aplicar testes nativos pertinentes à etapa, registrar versões, compatibilidade e conversões; manter gate Compose e aprovação. Etapas documentais não exigem instalação prematura.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.
