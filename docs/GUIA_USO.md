# Guia de Uso e Operação — P04: YouTube Engagement Clustering (V1.5)

## 1. Serviços Docker Compose

Subir os serviços principais (PostgreSQL, RustFS, MLflow Server e Painel Streamlit/Plotly):

```bash
docker compose --profile servico_ml up -d
```

Subir também a stack de observabilidade (Grafana, Loki, Alloy, Prometheus):

```bash
docker compose --profile servico_ml --profile dashboard up -d
```

### Endpoints Locais
- **Painel Interativo (Streamlit + Plotly):** `http://localhost:8501` (health: `http://localhost:8501/_stcore/health`)
- **MLflow Tracking & Model Registry:** `http://localhost:5000` (health: `http://localhost:5000/health`)
- **RustFS (S3 API / Console):** `http://localhost:9000` / `http://localhost:9001`
- **PostgreSQL (MLflow backend):** `localhost:5432`
- **Grafana / Prometheus:** `http://localhost:3000` / `http://localhost:9090`

---

## 2. Execução do Pipeline Completo via `Main` + `FachadaPipeline`

Reprocessar o pipeline completo (Etapas 03 → 08) sobre a coleta real já armazenada (`youtube_api_v1`):

```bash
.venv/bin/python -m projeto_agrupamento --run-id youtube_api_v1
```

Para executar uma nova coleta da YouTube Data API v3 (requer `YOUTUBE_API_KEY` em `.env`):

```bash
.venv/bin/python -m projeto_agrupamento --run-id youtube_api_v2 --coletar
```

---

## 3. Configuração Exclusiva via YAML (`config/`)
- `config/motores.yaml`: alterna motores `pandas | polars` e `sklearn | pycaret` sem editar código Python.
- `config/coleta.yaml`: origem (`youtube_api | synthetic`), canais e limites de quota.
- `config/processamento.yaml`: limpeza determinística, seleção de features e `transformacoes_ml`.
- `config/atributos.yaml`: expressões encadeáveis V1.5 (AST restrita com variável `valor`) e redução dimensional opcional.
- `config/modelos.yaml`: algoritmos ativos e hiperparâmetros.
- `config/selecao.yaml`: pesos multicritério, restrições de evidência e alias `@champion` no Registry.

---

## 4. Testes Automatizados e Qualidade Estática

```bash
.venv/bin/mypy src tests
.venv/bin/pytest
```

