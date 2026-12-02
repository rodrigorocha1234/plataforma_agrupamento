"""Testes de integração real da Etapa 09 no bucket monitoring do RustFS."""

from pathlib import Path

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao
from projeto_agrupamento.monitoramento_modelo.servico_monitoramento import ServicoMonitoramento

DIRETORIO_CONFIG = Path(__file__).resolve().parents[1] / "config"


def test_integracao_monitoramento_bucket_rustfs() -> None:
    """Executa monitoramento real (youtube_api_v1) e valida os 7 prefixos em monitoring."""
    cfg = LeitorConfiguracao(DIRETORIO_CONFIG).carregar_configuracao_completa()
    cliente = ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente())
    servico = ServicoMonitoramento(
        configuracao=cfg,
        cliente_rustfs=cliente,
        caminho_monitoramento_yaml=DIRETORIO_CONFIG / "monitoramento.yaml",
    )

    resultado = servico.executar_monitoramento(run_id="youtube_api_v1")
    assert resultado.origem == "youtube_api"
    assert len(resultado.chaves_monitoring) == 7
    assert set(resultado.chaves_monitoring.keys()) == {
        "data_quality",
        "data_drift",
        "feature_drift",
        "cluster_drift",
        "model_stability",
        "pipeline_metrics",
        "alerts",
    }

    for chave in resultado.chaves_monitoring.values():
        conteudo = cliente.ler_json(cfg.coleta.datalake.bucket_monitoring, chave)
        assert isinstance(conteudo, dict)
        assert "timestamp_utc" in conteudo

