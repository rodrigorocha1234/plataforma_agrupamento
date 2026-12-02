"""Teste de integração real da Etapa 10: rollback não destrutivo no MLflow Model Registry."""

from mlflow.tracking import MlflowClient

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.manutencao_continua.gerenciador_versoes import GerenciadorVersoes


def test_integracao_rollback_nao_destrutivo_registry() -> None:
    """Testa rollback do alias @champion para v1 sem apagar versões e restaura estado."""
    tracking_uri = "http://localhost:5000"
    nome_modelo = "p04_youtube_engagement_clustering"
    mlflow_client = MlflowClient(tracking_uri=tracking_uri)
    cliente_rustfs = ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente())

    versoes = mlflow_client.search_model_versions(f"name='{nome_modelo}'")
    assert len(versoes) >= 2

    atual_antes = mlflow_client.get_model_version_by_alias(name=nome_modelo, alias="champion")
    versao_original = str(atual_antes.version)
    versao_alvo = "1" if versao_original != "1" else "2"

    gerenciador = GerenciadorVersoes(
        mlflow_tracking_uri=tracking_uri,
        cliente_rustfs=cliente_rustfs,
    )
    reg_rb = gerenciador.executar_rollback_nao_destrutivo(
        nome_modelo=nome_modelo,
        versao_destino=versao_alvo,
        alias="champion",
        run_id_auditoria="etapa10_teste_rollback",
        motivo="Validação de rollback não destrutivo na Etapa 10",
    )

    assert reg_rb.versao_anterior == versao_original
    assert reg_rb.versao_restaurada == versao_alvo
    assert reg_rb.chave_auditoria_governance is not None

    # Confirma que @champion agora aponta para versao_alvo e TODAS as versões seguem intactas
    pos_rb = mlflow_client.get_model_version_by_alias(name=nome_modelo, alias="champion")
    assert str(pos_rb.version) == versao_alvo
    assert len(mlflow_client.search_model_versions(f"name='{nome_modelo}'")) == len(versoes)

    # Restaura @champion para a versão original (operação 100% reversível e não destrutiva)
    gerenciador.executar_rollback_nao_destrutivo(
        nome_modelo=nome_modelo,
        versao_destino=versao_original,
        alias="champion",
        run_id_auditoria="etapa10_teste_rollback",
        motivo="Restauração pós-teste de rollback na Etapa 10",
    )
    restaurado = mlflow_client.get_model_version_by_alias(name=nome_modelo, alias="champion")
    assert str(restaurado.version) == versao_original

