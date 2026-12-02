# Plano de Evolução — Ciclo 2 e Próximos Passos (P04 V1.5)

## Critérios para Iniciar o Ciclo 2
Um novo ciclo SENAI somente será iniciado mediante **autorização humana explícita** e atendimento a pelo menos um dos critérios:
1. Disparo de alerta `CRITICO` de drift ou queda de estabilidade (`ARI < 0,70`) em novos snapshots reais da YouTube Data API v3;
2. Ampliação de escopo de canais/features (ex.: habilitar `FS04` ou `FS06` via `config/atributos.yaml`);
3. Disponibilização de release compatível do `pycaret` para Python 3.12+ permitindo completar a matriz de 4 combinações (`pandas/polars × sklearn/pycaret`).

## Roadmap Priorizado (Ciclo 2)
1. **Expansão de Features via YAML V1.5 (`FS04`):** habilitar `views_per_day`, `like_rate`, `comment_rate` e `views_subscribers_ratio` em `config/atributos.yaml` sem alterar código Python e comparar contra `FS03`.
2. **Novos Algoritmos de Agrupamento:** adicionar `HDBSCAN` e `GaussianMixture` (`GMM`) como candidatos adicionais na Etapa 05/06.
3. **Matriz Completa de Motores (`pycaret`):** validar compatibilidade futura de `pycaret` com Python 3.12+ e executar testes comparativos sem pré-processamento duplicado.
4. **Observabilidade Unificada (Prometheus/Grafana):** exportar métricas do bucket `monitoring` (`PSI`, `ARI`, `latencia_ms`, `qtd_alertas`) para Prometheus e exibir nos dashboards já provisionados em `config_ob/dashboards/`.
5. **Coleta Longitudinal:** acumular múltiplos snapshots temporais (`year/month/day`) dos mesmos vídeos para estudar evolução da curva de engajamento ao longo da idade do vídeo.

