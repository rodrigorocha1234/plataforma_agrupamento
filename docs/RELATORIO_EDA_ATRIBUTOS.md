# Relatório de Análise Exploratória e Engenharia de Atributos (Etapa 04 — P04 V1.5)

- **Run ID de entrada (Silver integrado):** `etapa03_sintetico_v1`
- **Run ID de saída (Features Silver):** `etapa04_sintetico_v1`
- **Origem:** `synthetic` (893 vídeos regulares válidos após limpeza da Etapa 03)
- **Motor tabular ativo:** `pandas` (com paridade validada frente a `polars` em testes automatizados)
- **Artefato Parquet no RustFS:** `silver/youtube/features/engagement/source=synthetic/run_id=etapa04_sintetico_v1/part-00001.parquet`
- **Artefatos de governança no RustFS:**
  - `governance/youtube/manifests/source=synthetic/run_id=etapa04_sintetico_v1/manifest_atributos_silver.json`
  - `governance/youtube/quality_reports/source=synthetic/run_id=etapa04_sintetico_v1/relatorio_eda_atributos.json`

---

## 1. Resumo Estatístico (EDA — 893 registros)

| Atributo | Contagem | Nulos | Média | Desvio Padrão | Mediana (p50) | p95 | p99 | Máximo | Assimetria |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `view_count` | 893 | 0 | 35.073,33 | 46.457,91 | 13.413,00 | 129.613,20 | 201.692,56 | 396.646 | +2,4115 |
| `log_views` (`log1p`) | 893 | 0 | 9,5984 | 1,5215 | 9,5041 | 11,7723 | 12,2145 | 12,8908 | -1,2560 |
| `engagement_rate` (fração) | 888 | 5 | 0,0431 | 0,0293 | 0,0309 | 0,0836 | 0,0893 | 0,0927 | +0,0829 |

### Achados Principais
1. **Assimetria e cauda longa:** `view_count` apresenta forte assimetria positiva (`+2,41`), com média (`35.073`) quase 3× superior à mediana (`13.413`). A transformação determinística `log1p` (`log_views`) comprime a cauda longa e aproxima média (`9,60`) e mediana (`9,50`).
2. **Divisão por zero preservada como nulo:** os 5 vídeos válidos com `view_count == 0` resultaram em `engagement_rate = null` (nenhum infinito, nenhuma substituição artificial por zero).
3. **Impacto de escala na distância euclidiana:**
   - Sem compressão logarítmica e sem escala (`view_count` vs. `engagement_rate`): **`100,0%`** (`1.000000`) da distância euclidiana quadrática entre pares é dominada por `view_count`.
   - Com `log_views` + `StandardScaler` (`log_views` vs. `engagement_rate`): a contribuição equilibra-se em **`51,54%`** (`0.51542`) para alcance e **`48,46%`** para engajamento.

---

## 2. Atributos Executados via Contrato V1.5 (AST Restrita)

Ordem determinística executada (conforme `config/atributos.yaml`):
1. `criacao_atributos` → `video_age_days` (1 expressão; datas UTC em microssegundos; idade em dias fracionários; rejeição de idade negativa).
2. `criacao_atributos` → `engagement_rate` (2 expressões encadeadas com variável intermediária `valor`; fração `(like_count + comment_count) / view_count`; `divisao_por_zero: nulo`).
3. `transformacao_atributos` → `log_views` (1 expressão; `np.log1p` / `Expr.log1p()`; validação estrita de domínio `x > -1`).

Os demais atributos configurados em `config/atributos.yaml` (`like_rate`, `comment_rate`, `views_per_day`, `views_subscribers_ratio`, `log_likes`, `log_comments`, `duration_minutes`, `engagement_percent`, `log_views_arredondado`) tiveram suas expressões validadas estruturalmente em ambos os motores (e testadas com paridade numérica na suíte `pytest`), permanecendo desabilitados na execução padrão conforme flags do YAML.

---

## 3. Catálogo de Conjuntos de Features (`FS01`–`FS06`)

| Conjunto | Colunas / Definição | Status na Configuração Atual | Observação |
|---|---|---|---|
| **FS01** | `[view_count, like_count]` | Disponível | Baseline bruto de alcance e curtidas |
| **FS02** | `[view_count, like_count, comment_count]` | Disponível | Baseline bruto com comentários |
| **FS03** | `[log_views, engagement_rate]` | **Disponível (Ativo)** | Alcance comprimido + taxa de engajamento em fração |
| **FS04** | `[views_per_day, like_rate, comment_rate]` | Indisponível (flags desligadas) | Habilitável exclusivamente via `config/atributos.yaml` |
| **FS05** | Seleção em `processamento.yaml` (`[log_views, engagement_rate]`) | **Disponível (Ativo)** | Espelha `pre_processamento.atributos.incluir` |
| **FS06** | `PCA(n_components=2, random_state=42)` | **Não aplicável (`nao_aplicavel_flag_desligada`)** | `reducao_dimensional.habilitado: false` em `atributos.yaml` (conforme regra V1.3) |

---

## 4. Notebook Didático
Disponível em [eda_atributos.ipynb](file:///home/rodrigo/PycharmProjects/agrupamento/notebooks/eda_atributos.ipynb) sem outputs de dados persistidos localmente, demonstrando leitura direta do RustFS em memória.

