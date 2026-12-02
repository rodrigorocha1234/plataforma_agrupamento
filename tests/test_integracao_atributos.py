"""Testes de integração real da Etapa 04 no RustFS (Silver real -> Features + EDA)."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.engenharia_atributos.servico_atributos import ServicoAtributos
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao

DIRETORIO_CONFIG = Path(__file__).resolve().parents[1] / "config"


def test_integracao_rustfs_engenharia_atributos_e_eda() -> None:
    """Executa Etapa 04 sobre Silver real (youtube_api_v1) e valida Parquet, EDA e Manifesto."""
    cfg = LeitorConfiguracao(DIRETORIO_CONFIG).carregar_configuracao_completa()
    cliente = ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente())
    servico = ServicoAtributos(configuracao=cfg, cliente_rustfs=cliente)

    resultado = servico.executar_engenharia(
        run_id_silver_entrada="youtube_api_v1",
        run_id_features="youtube_api_v1",
    )

    assert resultado.origem == "youtube_api"
    assert resultado.motor_processamento == "pandas"
    assert resultado.quantidade_registros >= 500
    assert {"video_age_days", "engagement_rate", "log_views", "views_per_day", "like_rate", "comment_rate"}.issubset(
        {i.coluna_saida for i in resultado.itens_executados}
    )
    assert resultado.conjuntos_features["FS03"]["disponivel"] is True
    assert resultado.conjuntos_features["FS04"]["disponivel"] is True
    assert resultado.conjuntos_features["FS06"]["aplicavel"] is False

    bytes_parquet = cliente.ler_bytes(
        cfg.coleta.datalake.bucket_silver,
        resultado.chave_features_parquet,
    )
    df_pd = pd.read_parquet(io.BytesIO(bytes_parquet))
    df_pl = pl.read_parquet(io.BytesIO(bytes_parquet))
    assert df_pd.shape == df_pl.shape
    assert not bool(
        np.isinf(df_pd["log_views"].to_numpy(dtype=np.float64, na_value=np.nan)).any()
    )
    assert not bool(
        np.isinf(df_pd["engagement_rate"].to_numpy(dtype=np.float64, na_value=np.nan)).any()
    )

    manifesto = cliente.ler_json(cfg.coleta.datalake.bucket_governance, resultado.chave_manifesto)
    assert isinstance(manifesto, dict)
    assert manifesto["source"] == "youtube_api"
