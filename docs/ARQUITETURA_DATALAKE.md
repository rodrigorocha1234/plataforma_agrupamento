# Data Lake RustFS — P04
Seis buckets: bronze, silver, gold, mlflow-artifacts, monitoring, governance. Prefixos abaixo. Os dados reais só podem ser coletados/transformados após validação de permissões, termos e retenção; não misturar origens.
```
bronze/youtube/{videos,channels,playlists,playlist_items,video_categories}/source=synthetic/year=YYYY/month=MM/day=DD/run_id=ID/part-00001.json
silver/youtube/normalized/{videos,channels,playlists}/
silver/youtube/integrated/video_channel/
silver/youtube/features/engagement/
silver/youtube/datasets/{training,validation,reference}/
silver/youtube/rejected/
gold/youtube/engagement/clustering/{kmeans,dbscan,hierarchical,hdbscan,gmm}/
gold/youtube/engagement/{cluster_profiles,cluster_centroids,cluster_noise,dimensionality_reduction,model_evaluation,model_comparison,model_selection,predictions}/
mlflow-artifacts/ (estrutura gerenciada pelo MLflow)
monitoring/youtube/{data_quality,data_drift,feature_drift,cluster_drift,model_stability,pipeline_metrics,alerts}/
governance/youtube/{schemas,data_contracts,data_dictionary,lineage,manifests,quality_reports}/
```
Silver/Gold Parquet, compressão configurável; prefixos com source, versão do dataset/feature/modelo conforme aplicável e run_id. Evitar microarquivos; manifests com schema, contagem, checksum, origem e dependências. Bronze JSON preservado dentro dos prazos permitidos. PostgreSQL para metadados MLflow. YAML para storage e features; segredos via env. Nomes externos da API e contratos físicos anteriores são preservados; nomes próprios Python em português. Não persistir dados localmente; volumes de serviços são persistência de infraestrutura. Não criar buckets/serviços antes da etapa autorizada. Sem Iceberg na V1.0.

V1.1: manifests e runs registram motor tabular e ML, versões e configuração efetiva. Contratos Parquet independentes do motor; conversões somente em fronteiras necessárias.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.

## Complemento V1.5 — Expressões encadeáveis em criação e transformação
Na etapa 04, selecionar a lista `expressoes.pandas` ou `expressoes.polars` de cada item habilitado nas duas seções de `atributos.yaml`, conforme `motores.yaml`. Permitir uma ou mais expressões por item; `valor` é o resultado da expressão imediatamente anterior. Aplicar o contrato V1.5 de AST restrita, APIs nativas, dependências e testes da regra `motores-processamento.md`. Não usar eval/exec. Preservar redução opcional, gates Compose e aprovação.
