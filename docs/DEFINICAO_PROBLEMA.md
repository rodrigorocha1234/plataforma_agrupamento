# Definição do Problema — P04: YouTube Engagement Clustering (V1.5)

## 1. Contexto e Objetivo Educacional

O projeto **P04 — YouTube Engagement Clustering** tem objetivo educacional voltado à consolidação prática dos fundamentos de **aprendizado não supervisionado (clustering)** aplicados a métricas de alcance e engajamento de vídeos de tecnologia em língua portuguesa (PT-BR).

Diferentemente de tarefas supervisionadas (classificação ou regressão), não existe variável-alvo (`target`) observada ou rótulo verdadeiro pré-definido. O propósito central é descobrir agrupamentos coerentes de vídeos com padrões semelhantes de alcance e interação, avaliando qualidade geométrica, estabilidade e interpretabilidade dos perfis descobertos.

---

## 2. Pergunta de Negócio e Pesquisa

> **Pergunta central:** Quais perfis distintos de alcance e engajamento emergem naturalmente entre vídeos regulares (não-lives e não-Shorts) de canais de tecnologia em PT-BR, considerando o volume de visualizações e a intensidade relativa de interação (curtidas e comentários) em um determinado snapshot de coleta?

Perguntas secundárias de investigação (etapas 04 a 07):
1. Como diferentes estratégias de escalonamento (`sem_escalonamento`, `StandardScaler`, `MinMaxScaler`, `RobustScaler`) alteram a geometria das distâncias e a formação de agrupamentos?
2. Como algoritmos baseados em centroides (**K-Means**), densidade (**DBSCAN**) e hierarquia (**AgglomerativeClustering**) se comportam diante da assimetria típica de métricas de mídia social (cauda longa)?
3. Qual o impacto da redução dimensional opcional (PCA) aplicada ao treinamento versus exclusivamente para visualização 2D?
4. Os agrupamentos encontrados são estáveis sob perturbações/reamostragem dos dados?

---

## 3. Unidade de Análise, População e Escopo

| Dimensão | Definição Oficial (P04 V1.5) |
|---|---|
| **Unidade de análise** | Vídeo por snapshot de coleta — chave composta `(video_id, collected_at)`. |
| **Nicho / População-alvo** | Vídeos de tecnologia em Português do Brasil (PT-BR). |
| **Escala proposta** | Aproximadamente 1.000 vídeos distribuídos em ~20 canais. |
| **Critérios de exclusão** | Excluir transmissões ao vivo (*lives*) e vídeos curtos (*Shorts*) **somente quando houver classificação confiável**. **É proibido inferir Shorts apenas pela duração do vídeo.** |
| **Origem padrão dos dados** | **Dados sintéticos** (`source=synthetic`) por padrão, com distribuição realista e controlada para fins didáticos e reprodutibilidade. |
| **Origem real (YouTube API)** | Condicionada à validação prévia de termos de serviço, permissões, limites de retenção e usos derivados. **Nunca misturar dados sintéticos e reais** no mesmo dataset/execução. |
| **Armazenamento** | Arquitetura Medallion no **RustFS** (buckets `bronze`, `silver`, `gold`, `mlflow-artifacts`, `monitoring`, `governance`), com metadados no **PostgreSQL** via **MLflow**. Sem persistência local de datasets, modelos ou relatórios de dados. |

---

## 4. Fundamentação Teórica (Aprendizado Não Supervisionado)

### 4.1 Ausência de Rótulos e Natureza do Clustering
Em clustering, não há verdade de referência (*ground truth*). Consequentemente:
- **Não criar target artificial** para simular métricas supervisionadas.
- **Não confundir ID de cluster com classe ou ranking**: o rótulo `0`, `1`, `2` é meramente nominal e arbitrário entre execuções; sua semântica emerge apenas da interpretação posterior dos perfis (*cluster profiles*).
- **Tratamento de ruído**: algoritmos baseados em densidade (como DBSCAN) atribuem o rótulo `-1` a pontos de ruído/outliers. Pontos de ruído não constituem um cluster homogêneo e devem ser reportados e tratados explicitamente nas métricas.

### 4.2 Distância, Escala e Assimetria
- Métricas como `view_count`, `like_count` e `comment_count` apresentam forte assimetria à direita (cauda longa) e ordens de grandeza muito distintas em relação a taxas como `engagement_rate` (fração entre 0 e 1).
- Em algoritmos baseados em distância euclidiana (K-Means, Ward hierárquico, DBSCAN com métrica euclidiana), atributos em escalas maiores dominam o cálculo da distância se não houver transformação/escalonamento adequado.
- Transformações determinísticas (como `log1p(view_count)`) reduzem assimetria sem aprender parâmetros do conjunto; transformações aprendidas (imputação, escalonamento, PCA) devem ser ajustadas **exclusivamente no conjunto de treino** para evitar *data leakage*.

### 4.3 Famílias de Algoritmos Previstas
1. **K-Means (particional por centroides):** minimiza a soma das distâncias quadráticas intra-cluster (inércia/WCSS); assume clusters convexos/esféricos e requer definição prévia de $k$; possui método `predict` nativo para novas amostras.
2. **DBSCAN (baseado em densidade):** agrupa regiões densas definidas por `eps` e `min_samples`, descobre o número de clusters automaticamente e identifica ruído (`-1`); é **transdutivo** no scikit-learn (não possui `predict` nativo para novas amostras).
3. **Agrupamento Hierárquico Aglomerativo (`AgglomerativeClustering`):** constrói hierarquia de fusões (ex.: ligação `ward`) até `n_clusters`; também é **transdutivo** no scikit-learn (não possui `predict` nativo).

> **Exceção didática:** uma implementação manual de K-Means em NumPy poderá ser construída em laboratório didático isolado para fins pedagógicos e comparação com o `KMeans` nativo do scikit-learn, jamais substituindo os motores produtivos no pipeline principal.

### 4.4 Avaliação e Estabilidade
- **Métricas internas:** Método do Cotovelo (inércia), **Silhouette Score** ($[-1, 1]$, maior é melhor), **Davies-Bouldin Index** ($\ge 0$, menor é melhor) e **Calinski-Harabasz Index** (maior é melhor).
- **Comparação justa:** métricas entre modelos devem ser comparadas no **mesmo espaço de atributos**, declarando explicitamente o espaço utilizado e o tratamento dado a pontos de ruído. Projeções 2D (PCA/UMAP) com finalidade de visualização **não** devem substituir a avaliação no espaço de treinamento sem declaração explícita.
- **Estabilidade:** para métodos transdutivos (DBSCAN e hierárquico) e também para K-Means, avaliar estabilidade por reamostragem (ex.: Adjusted Rand Index / NMI entre subamostras) em vez de inventar um `predict` fictício.

---

## 5. Hipóteses de Trabalho

- **H1 (Efeito de escala):** A padronização (`StandardScaler` / `RobustScaler`) combinada com compressão logarítmica (`log_views`) produzirá agrupamentos com melhor separação geométrica (maior Silhouette e menor Davies-Bouldin) do que o baseline `sem_escalonamento`.
- **H2 (Perfis interpretáveis):** Os vídeos de tecnologia se organizarão em perfis interpretáveis de negócio (ex.: alto alcance e alto engajamento, nicho de alto engajamento e menor alcance, alto alcance passivo, baixo alcance/baixo engajamento).
- **H3 (Comportamento de algoritmos):** K-Means e Hierárquico (Ward) produzirão partições completas e mais facilmente interpretáveis em clusters compactos, enquanto DBSCAN isolará vídeos atípicos/virais como ruído (`-1`), exigindo ajuste sensível de `eps` e `min_samples`.
- **H4 (Equivalência entre motores):** A execução equivalente entre motores tabulares (`pandas` vs. `polars`) preservará paridade numérica, semântica de nulos, ordenação e contratos Parquet, e os motores de ML (`sklearn` vs. `pycaret`, quando compatíveis) seguirão contratos equivalentes sem duplicação de pré-processamento.

---

## 6. Critérios de Sucesso

### 6.1 Critérios Técnicos e de Qualidade
1. **Reprodutibilidade e Governança:** 100% dos parâmetros, motores, features, expressões e hiperparâmetros controlados pelos arquivos YAML em `config/` (`motores.yaml`, `processamento.yaml`, `atributos.yaml`, `modelos.yaml`), com registro de `run_id`, timestamp UTC, versões de bibliotecas, hashes de expressões e configuração efetiva nos manifests (RustFS) e no MLflow.
2. **Qualidade de Código (Python 3.12+):** Tipagem estrita (`strict`) sem uso de `Any`, nomenclatura em português, módulos/pacotes próprios com exatamente duas palavras separadas por `_`, APIs nativas reais (sem invenções), AST restrita na Etapa 04 (sem `eval`/`exec`) e cobertura de testes automatizados com `pytest`.
3. **Integridade de Dados e Sem Leakage:** Separação estrita entre limpeza determinística (Etapa 03), engenharia de atributos determinística (Etapa 04) e transformações aprendidas ajustadas apenas no treino (Etapa 05); zero persistência local de datasets/modelos.
4. **Configurabilidade de Motores:** Suporte validado aos motores declarados em `config/motores.yaml` (`pandas`/`polars` e `sklearn`/`pycaret`, sem fallback silencioso).

### 6.2 Critérios Analíticos e de Negócio (Clustering)
1. **Estrutura não trivial:** Obtenção de agrupamentos com separação mensurável (ex.: Silhouette Score > 0,25 no espaço de treino, sem colapso em 1 único cluster dominante > 90% dos dados).
2. **Interpretabilidade:** Cada cluster selecionado deve apresentar perfil estatístico claramente distinguível nas métricas de alcance e engajamento, documentado em `cluster_profiles` (camada Gold).
3. **Estabilidade:** Consistência comprovada dos agrupamentos sob variação de semente e/ou reamostragem.
4. **Rastreabilidade de Ruído:** No caso do DBSCAN, proporção de ruído monitorada e documentada em `cluster_noise`, sem distorcer artificialmente as métricas internas.

---

## 7. Limites, Premissas e Restrições

- **Sem inferência indevida de Shorts:** Vídeos curtos não serão classificados como Shorts apenas por `duration_seconds <= 60`.
- **Sem mistura de origens:** `source=synthetic` e `source=youtube_api` são particionados e tratados de forma totalmente isolada.
- **Escopo tecnológico da fase inicial:** Sem Celery, Apache Spark ou Apache Iceberg na fase inicial (V1.x).
- **Orquestração controlada:** A classe `Main` (`aplicacao_principal.py`) com `FachadaPipeline` (`fachada_pipeline.py`) executará o pipeline completo somente após todas as etapas de implementação necessárias estarem aprovadas.
- **Validação de configurações YAML atuais (Etapa 01):**
  - `config/motores.yaml`: `processamento.motor = pandas`, `machine_learning.motor = sklearn`.
  - `config/processamento.yaml`: `pre_processamento` habilitado, limpeza determinística separada de `transformacoes_ml` (`SimpleImputer(median)` + `StandardScaler`), `incluir: [log_views, engagement_rate]`, sem redução dimensional em `transformacoes_ml` (conforme V1.3).
  - `config/atributos.yaml`: formato V1.5 com listas de expressões `pandas`/`polars`; habilitados `video_age_days`, `engagement_rate` (2 expressões encadeadas com `valor`) e `log_views`; `reducao_dimensional.habilitado = false` (`PCA`, `n_components=2`, `finalidade=treinamento`).
  - `config/modelos.yaml`: `algoritmos_ativos: [kmeans, dbscan, hierarchical]`, `semente: 42`.

