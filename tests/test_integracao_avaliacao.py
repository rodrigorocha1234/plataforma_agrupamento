"""Testes de integração real da Etapa 06 no RustFS Gold e MLflow Server (dados reais)."""

import io
from pathlib import Path

import pandas as pd

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.avaliacao_modelos.servico_avaliacao import ServicoAvaliacao
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao

DIRETORIO_CONFIG = Path(__file__).resolve().parents[1] / "config"


def test_integracao_avaliacao_gold_e_mlflow() -> None:
    """Avalia todos os 9 experimentos reais (youtube_api_v1) no mesmo espaço e grava Gold."""
    cfg = LeitorConfiguracao(DIRETORIO_CONFIG).carregar_configuracao_completa()
    cliente = ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente())
    servico = ServicoAvaliacao(
        configuracao=cfg,
        cliente_rustfs=cliente,
        mlflow_tracking_uri="http://localhost:5000",
    )

    resultado = servico.executar_avaliacao(
        run_id_modelagem="youtube_api_v1",
        run_id_avaliacao="youtube_api_v1",
        registrar_mlflow=True,
    )

    assert resultado.origem == "youtube_api"
    assert resultado.qtd_experimentos_avaliados == 9
    assert len(resultado.curva_cotovelo) == 7
    assert resultado.run_id_mlflow_avaliacao is not None

    df_comp = pd.read_parquet(
        io.BytesIO(
            cliente.ler_bytes(cfg.coleta.datalake.bucket_gold, resultado.chave_comparacao_gold)
        )
    )
    assert len(df_comp) == 9
    assert {"silhouette_espaco_comum", "ari_medio_estabilidade", "tratamento_ruido"}.issubset(
        set(df_comp.columns)
    )

    df_perfis = pd.read_parquet(
        io.BytesIO(
            cliente.ler_bytes(cfg.coleta.datalake.bucket_gold, resultado.chave_perfis_gold)
        )
    )
    assert len(df_perfis) > 0
    assert "perfil_qualitativo" in df_perfis.columns

    df_proj = pd.read_parquet(
        io.BytesIO(
            cliente.ler_bytes(cfg.coleta.datalake.bucket_gold, resultado.chave_projecao_gold)
        )
    )
    assert list(df_proj["finalidade"].unique()) == ["visualizacao"]

