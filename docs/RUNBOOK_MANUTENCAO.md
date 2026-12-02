# Runbook de Manutenção, Retreinamento e Rollback — P04 (V1.5)

## 1. Gatilhos de Retreinamento
O retreinamento é avaliado por `avaliar_gatilho_retreinamento()` a partir de `monitoring/youtube/alerts/` no RustFS:
- **Gatilho Crítico (imediato):** `severidade_geral == "CRITICO"` (PSI >= `0,25` em features ou clusters, ruído > `15%`, ARI < `0,70`, ou falha de qualidade).
- **Gatilho Preventivo (agendado/mensal):** renovação periódica de snapshot da YouTube Data API v3 ou alerta `ATENCAO` recorrente em 2 ciclos consecutivos.

## 2. Fluxo Challenger vs. Champion
1. Executar `python -m projeto_agrupamento --run-id <novo_run_id> --coletar`.
2. Comparar o candidato vencedor (`challenger`) contra o `@champion` atual via `comparar_challenger_champion()`.
3. Promover o `challenger` somente quando cumprir todas as restrições de elegibilidade (`config/selecao.yaml`) e superar o `@champion` acima da margem mínima (`+0,02`).
4. Reinterpretar os perfis qualitativos (`cluster_profiles`) após cada promoção (IDs nominais podem permutar).

## 3. Procedimento de Rollback Não Destrutivo
Implementado em [gerenciador_versoes.py](file:///home/rodrigo/PycharmProjects/agrupamento/src/projeto_agrupamento/manutencao_continua/gerenciador_versoes.py):
- Executa `executar_rollback_nao_destrutivo(nome_modelo="p04_youtube_engagement_clustering", versao_destino="<versao_anterior>", alias="champion")`.
- Altera exclusivamente o ponteiro `@champion` no MLflow Model Registry **sem deletar** versões ou artefatos no RustFS.
- Grava evento de auditoria em `governance/youtube/lineage/source=youtube_api/run_id=.../rollback_*.json`.

## 4. Política de Retenção e Deleção por Origem
- **`source=youtube_api` (dados reais):** respeitar rigorosamente os prazos de retenção dos Termos de Serviço da YouTube API; limpar partições Bronze expiradas preservando apenas métricas agregadas/derivadas autorizadas e manifests de auditoria.
- **`source=synthetic`:** partição isolada de desenvolvimento/testes, mantida separada de `youtube_api` e expurgável sob demanda sem afetar produção.

## 5. Atualização Controlada de Dependências
1. Atualizar versões em [pyproject.toml](file:///home/rodrigo/PycharmProjects/agrupamento/pyproject.toml) mantendo `requires-python >= 3.12`.
2. Executar `.venv/bin/python -m pip check`, `.venv/bin/mypy src tests` e `.venv/bin/pytest`.
3. Reconstruir `app-streamlit` (`docker compose --profile servico_ml up -d --build --no-deps app-streamlit`) e validar `/_stcore/health`.

