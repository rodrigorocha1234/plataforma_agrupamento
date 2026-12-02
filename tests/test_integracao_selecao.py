"""Testes de integração real da Etapa 07 com Gold RustFS e MLflow Model Registry."""

import io
from pathlib import Path

import pandas as pd
from mlflow.tracking import MlflowClient

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao
from projeto_agrupamento.selecao_modelo.servico_selecao import ServicoSelecao

DIRETORIO_CONFIG = Path(__file__).resolve().parents[1] / "config"


def test_integracao_selecao_e_mlflow_model_registry() -> None:
    """Executa seleção multicritério sobre youtube_api_v1 e valida alias champion no Registry."""
    cfg = LeitorConfiguracao(DIRETORIO_CONFIG).carregar_configuracao_completa()
    cliente_rustfs = ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente())
    servico = ServicoSelecao(
        configuracao=cfg,
        cliente_rustfs=cliente_rustfs,
        caminho_selecao_yaml=DIRETORIO_CONFIG / "selecao.yaml",
        mlflow_tracking_uri="http://localhost:5000",
    )

    resultado = servico.executar_selecao(
        run_id_avaliacao="youtube_api_v1",
        registrar_registry=True,
    )

    assert resultado.origem == "youtube_api"
    assert resultado.versao_modelo_registry is not None
    assert resultado.alias_campeao == "champion"

    df_sel = pd.read_parquet(
        io.BytesIO(
            cliente_rustfs.ler_bytes(cfg.coleta.datalake.bucket_gold, resultado.chave_selecao_gold)
        )
    )
    assert len(df_sel) == 9
    assert int(df_sel["selecionado"].sum()) == 1
    assert str(df_sel.iloc[0]["experimento"]) == resultado.experimento_campeao

    # Verifica alias 'champion' diretamente no MLflow Model Registry
    mlflow_client = MlflowClient(tracking_uri="http://localhost:5000")
    mv = mlflow_client.get_model_version_by_alias(
        name=resultado.nome_modelo_registry,
        alias=resultado.alias_campeao,
    )
    assert str(mv.version) == resultado.versao_modelo_registry
    assert mv.run_id == resultado.run_id_mlflow_campeao

