"""Testes de integração real com o RustFS para a Etapa 02 (Bronze JSON real e Governance)."""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import polars as pl

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.armazenamento_datalake.construtor_caminhos import ConstrutorCaminhos
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao

DIRETORIO_CONFIG = Path(__file__).resolve().parents[1] / "config"


def test_integracao_rustfs_smoke_e_leitura_bronze_real() -> None:
    """Executa smoke test e valida leitura do Bronze JSON real (youtube_api_v1) no RustFS."""
    config_projeto = LeitorConfiguracao(DIRETORIO_CONFIG).carregar_configuracao_completa()
    cliente = ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente())
    caminhos = ConstrutorCaminhos(config_projeto.coleta.datalake.prefixo_projeto)

    # 1. Smoke test isolado com limpeza automática
    assert cliente.executar_smoke_test(
        bucket=config_projeto.coleta.datalake.bucket_governance,
        chave_teste="youtube/smoke_tests/etapa_02_verificacao.json",
    )

    # 2. Leitura do Bronze JSON real persistido pela coleta YouTube Data API v3
    instante = datetime(2026, 12, 1, 21, 30, 0, tzinfo=timezone.utc)
    run_id = "youtube_api_v1"
    chave_videos = caminhos.chave_bronze_json("videos", "youtube_api", instante, run_id)
    conteudo_videos = cliente.ler_json(config_projeto.coleta.datalake.bucket_bronze, chave_videos)
    assert isinstance(conteudo_videos, dict)
    assert conteudo_videos["source"] == "youtube_api"
    itens = conteudo_videos["items"]
    assert isinstance(itens, list)
    assert len(itens) >= 500

    # 3. Leitura em memória em ambos os motores tabulares (sem persistência local)
    df_pd = pd.DataFrame(itens)
    df_pl = pl.DataFrame(itens)
    assert df_pd.shape == df_pl.shape
    assert {"video_id", "channel_id", "view_count", "published_at", "collected_at"}.issubset(
        set(df_pd.columns)
    )

    # 4. Validação do manifesto em governance
    chave_manifesto = caminhos.chave_governanca_json(
        "manifests",
        "youtube_api",
        run_id,
        "manifest_coleta_bronze.json",
    )
    manifesto = cliente.ler_json(config_projeto.coleta.datalake.bucket_governance, chave_manifesto)
    assert isinstance(manifesto, dict)
    assert manifesto["run_id"] == run_id
    assert manifesto["source"] == "youtube_api"
