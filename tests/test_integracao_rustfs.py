"""Testes de integração real com o RustFS para a Etapa 02 (Bronze JSON e Governance)."""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import polars as pl

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.coleta_dados.servico_coleta import ServicoColeta
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao

DIRETORIO_CONFIG = Path(__file__).resolve().parents[1] / "config"


def test_integracao_rustfs_smoke_e_coleta_bronze() -> None:
    """Executa smoke test e persiste/lê Bronze JSON + Governance no RustFS real."""
    config_projeto = LeitorConfiguracao(DIRETORIO_CONFIG).carregar_configuracao_completa()
    cliente = ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente())

    # 1. Smoke test isolado com limpeza automática
    assert cliente.executar_smoke_test(
        bucket=config_projeto.coleta.datalake.bucket_governance,
        chave_teste="youtube/smoke_tests/etapa_02_verificacao.json",
    )

    # 2. Execução oficial reproduzível da Etapa 02
    instante = datetime(2026, 12, 1, 21, 0, 0, tzinfo=timezone.utc)
    run_id = "etapa02_sintetico_v1"
    servico = ServicoColeta(configuracao=config_projeto, cliente_rustfs=cliente)
    resultado = servico.executar_coleta(run_id=run_id, instante_utc=instante)

    assert len(resultado.artefatos_bronze) == 5
    assert resultado.origem == "synthetic"
    assert resultado.resumo_qualidade["total_canais"] == 20
    assert resultado.resumo_qualidade["total_videos_unicos_chave"] == 1000

    # 3. Leitura de volta do Bronze JSON (videos) diretamente do RustFS
    artefato_videos = next(a for a in resultado.artefatos_bronze if a.recurso == "videos")
    conteudo_videos = cliente.ler_json(artefato_videos.bucket, artefato_videos.chave)
    assert isinstance(conteudo_videos, dict)
    assert conteudo_videos["record_count"] == 1010
    itens = conteudo_videos["items"]
    assert isinstance(itens, list)
    assert len(itens) == 1010

    # 4. Leitura em memória em ambos os motores tabulares (sem persistência local)
    df_pd = pd.DataFrame(itens)
    df_pl = pl.DataFrame(itens)
    assert df_pd.shape == df_pl.shape
    assert {"video_id", "channel_id", "view_count", "published_at", "collected_at"}.issubset(
        set(df_pd.columns)
    )

    # 5. Leitura de volta dos artefatos de governança
    manifesto = cliente.ler_json(
        config_projeto.coleta.datalake.bucket_governance,
        resultado.chave_manifesto,
    )
    assert isinstance(manifesto, dict)
    assert manifesto["run_id"] == run_id
    assert manifesto["motores"] == {"processamento": "pandas", "machine_learning": "sklearn"}

