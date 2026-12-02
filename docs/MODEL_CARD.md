# Model Card — `p04_youtube_engagement_clustering` (Versão 1 / `@champion`)

## 1. Identificação e Rastreabilidade
- **Nome no MLflow Model Registry:** `p04_youtube_engagement_clustering`
- **Versão / Alias:** Versão `1` — alias `@champion`
- **Experimento vencedor:** `kmeans_padrao` (`run_id=youtube_api_v1`)
- **Run ID MLflow:** `57d5d75719c94a3d89465d88c846618a`
- **Artefato vinculado (Preprocessor + Estimador):** `s3://mlflow-artifacts/modelos/youtube_api/youtube_api_v1/kmeans_padrao/pipeline_modelo.pkl`
- **Origem dos dados:** YouTube Data API v3 (`source=youtube_api`, 16 canais brasileiros de tecnologia, 650 vídeos regulares válidos: 520 treino / 130 validação)
- **Versões das bibliotecas:** Python `3.12.3`, `scikit-learn 1.9.1`, `pandas 2.3.3`, `polars 1.44.2`, `numpy 2.5.5`, `pyarrow 20.0.0`

---

## 2. Arquitetura do Pipeline Vinculado
1. **Features de entrada (`FS03`/`FS05`):**
   - `log_views = np.log1p(view_count)`
   - `engagement_rate = (like_count + comment_count) / view_count` (fração; `view_count == 0` → nulo)
2. **Pré-processador ajustado exclusivamente no treino (`Pipeline` sklearn):**
   - `SimpleImputer(strategy="median")`
   - `StandardScaler()`
   - *(Redução dimensional `PCA` desabilitada no treino conforme `config/atributos.yaml`)*
3. **Estimador:** `KMeans(n_clusters=4, random_state=42, n_init=10)` com suporte nativo a `.predict()`.

---

## 3. Métricas de Avaliação e Seleção (Espaço Comum)
- **Pontuação multicritério final:** **`0,8658`** (1º de 9 candidatos)
- **Silhouette Score:** `0,4182`
- **Davies-Bouldin Index:** `0,7845`
- **Calinski-Harabasz Index:** `434,62`
- **Estabilidade (ARI 5×85%):** **`0,9883 ± 0,0123`**
- **Proporção de ruído:** `0,00%`

---

## 4. Perfis de Clusters (Semântica Nominal — Não é Ranking)
| Cluster ID | Participação | Mediana Views | Mediana Engajamento | Perfil Qualitativo |
|---:|---:|---:|---:|---|
| `0` | 46,35% | `4.335` | `3,55%` | Baixo Alcance e Baixo Engajamento |
| `1` | 12,50% | `219.281` | `8,41%` | Alto Alcance e Alto Engajamento |
| `2` | 14,42% | `4.368` | `10,63%` | Nicho (Menor Alcance e Alto Engajamento) |
| `3` | 26,73% | `116.723` | `3,01%` | Alto Alcance e Engajamento Moderado/Baixo |

---

## 5. Uso Pretendido, Limites e Riscos
- **Uso pretendido:** segmentação exploratória e educacional de vídeos regulares de tecnologia em PT-BR por padrão de alcance e engajamento.
- **Fora de escopo:** não deve ser utilizado para decisões automatizadas punitivas, monetização, recomendação de conteúdo sensível ou classificação de qualidade editorial.
- **Limitações:**
  - *Lives* são excluídas na Etapa 03; *Shorts* não são inferidos apenas pela duração (eventuais Shorts sem metadado confiável na API permanecem na amostra).
  - IDs de cluster são nominais e podem permutar em futuros retreinamentos (exigindo reinterpretação dos perfis após cada retreinamento).
  - Mudanças sazonais ou alteração de algoritmo de recomendação do YouTube podem causar *feature drift* e *cluster drift* (monitorados na Etapa 09).

