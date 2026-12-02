"""Testes de integração real da Etapa 03 no RustFS (Bronze JSON -> Silver Parquet)."""

import io
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import polars as pl

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao
from projeto_agrupamento.preparacao_dados.servico_preparacao import ServicoPreparacao

DIRETORIO_CONFIG = Path(__file__).resolve().parents[1] / "config"


def test_integracao_rustfs_preparacao_silver() -> None:
    """Lê Bronze oficial da Etapa 02, grava Silver Parquet e valida leitura em Pandas/Polars."""
    cfg = LeitorConfiguracao(DIRETORIO_CONFIG).carregar_configuracao_completa()
    cliente = ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente())
    servico = ServicoPreparacao(configuracao=cfg, cliente_rustfs=cliente)

    instante_bronze = datetime(2026, 12, 1, 21, 0, 0, tzinfo=timezone.utc)
    resultado = servico.executar_preparacao(
        run_id_bronze="etapa02_sintetico_v1",
        instante_bronze_utc=instante_bronze,
        run_id_silver="etapa03_sintetico_v1",
    )

    assert len(resultado.artefatos_silver) == 5
    assert resultado.motor_processamento == "pandas"
    assert resultado.contagens["videos_brutos"] == 1010
    assert resultado.contagens["duplicatas_removidas"] == 10
    assert (
        resultado.contagens["videos_validos"] + resultado.contagens["videos_rejeitados"] == 1000
    )
    assert resultado.contagens["integrado_video_channel"] == resultado.contagens["videos_validos"]

    # Lê de volta o Parquet integrado diretamente do RustFS em memória
    artefato_integrado = next(
        a for a in resultado.artefatos_silver if a.nome_tabela == "integrated_video_channel"
    )
    bytes_parquet = cliente.ler_bytes(artefato_integrado.bucket, artefato_integrado.chave)
    df_pd = pd.read_parquet(io.BytesIO(bytes_parquet))
    df_pl = pl.read_parquet(io.BytesIO(bytes_parquet))

    assert df_pd.shape == df_pl.shape
    assert len(df_pd) == resultado.contagens["integrado_video_channel"]
    assert {"video_id", "channel_id", "subscriber_count", "published_at", "collected_at"}.issubset(
        set(df_pd.columns)
    )
    assert not bool(df_pd["is_live"].any())
    assert not bool(df_pd["is_short_confirmed"].any())

    # Valida relatório de qualidade e manifesto em governance
    relatorio = cliente.ler_json(cfg.coleta.datalake.bucket_governance, resultado.chave_qualidade)
    assert isinstance(relatorio, dict)
    assert relatorio["etapa"] == "03_preparacao_dados"
    assert relatorio["run_id_silver"] == "etapa03_sintetico_v1"

