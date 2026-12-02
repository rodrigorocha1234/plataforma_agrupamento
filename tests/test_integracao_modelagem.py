"""Testes de integração real da Etapa 05 com dados reais (youtube_api_v1), RustFS e MLflow."""

import io
from pathlib import Path

import pandas as pd

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao
from projeto_agrupamento.modelagem_agrupamento.rastreador_mlflow import RastreadorMlflow
from projeto_agrupamento.modelagem_agrupamento.servico_modelagem import ServicoModelagem

DIRETORIO_RAIZ = Path(__file__).resolve().parents[1]
DIRETORIO_CONFIG = DIRETORIO_RAIZ / "config"


def test_integracao_modelagem_mlflow_e_gold_rustfs() -> None:
    """Executa Etapa 05 sobre dados reais (youtube_api_v1), loga no MLflow e grava Gold."""
    cfg = LeitorConfiguracao(DIRETORIO_CONFIG).carregar_configuracao_completa()
    cliente_rustfs = ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente())
    rastreador = RastreadorMlflow(tracking_uri="http://localhost:5000")
    servico = ServicoModelagem(
        configuracao=cfg,
        cliente_rustfs=cliente_rustfs,
        rastreador_mlflow=rastreador,
    )

    resultado = servico.executar_modelagem(
        run_id_features_entrada="youtube_api_v1",
        run_id_modelagem="youtube_api_v1",
    )

    assert resultado.qtd_treino + resultado.qtd_validacao >= 500
    assert len(resultado.experimentos) == 9
    assert all(e.run_id_mlflow is not None for e in resultado.experimentos)

    exp_km = next(e for e in resultado.experimentos if e.identificador == "kmeans_padrao")
    df_km = pd.read_parquet(
        io.BytesIO(
            cliente_rustfs.ler_bytes(
                cfg.coleta.datalake.bucket_gold,
                exp_km.chave_gold_clustering,
            )
        )
    )
    assert len(df_km) == resultado.qtd_treino + resultado.qtd_validacao
    assert set(df_km["particao"].unique()) == {"training", "validation"}

    manifesto = cliente_rustfs.ler_json(
        cfg.coleta.datalake.bucket_governance,
        resultado.chave_manifesto,
    )
    assert isinstance(manifesto, dict)
    assert manifesto["source"] == "youtube_api"
    assert manifesto["modelo_vencedor_selecionado"] is False
    assert not (DIRETORIO_RAIZ / "mlruns").exists()
