"""Testes unitários e de contrato para o gerador sintético e qualidade inicial."""

from datetime import datetime, timezone

from projeto_agrupamento.coleta_dados.gerador_sintetico import GeradorSintetico
from projeto_agrupamento.coleta_dados.servico_coleta import avaliar_qualidade_inicial
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    ConfiguracaoSintetico,
)


def _config_padrao() -> ConfiguracaoSintetico:
    return ConfiguracaoSintetico(
        quantidade_canais=20,
        quantidade_videos=1000,
        proporcao_lives=0.03,
        proporcao_shorts_marcados=0.05,
        proporcao_duplicatas=0.01,
        proporcao_invalidos=0.01,
        proporcao_view_zero=0.01,
    )


def test_reprodutibilidade_gerador_sintetico() -> None:
    """Mesma semente e mesmo instante devem produzir lotes exatamente idênticos."""
    instante = datetime(2026, 12, 1, 20, 0, 0, tzinfo=timezone.utc)
    gerador_a = GeradorSintetico(_config_padrao(), semente=42)
    gerador_b = GeradorSintetico(_config_padrao(), semente=42)

    lote_a = gerador_a.gerar_lote(run_id="run_repro", instante_utc=instante)
    lote_b = gerador_b.gerar_lote(run_id="run_repro", instante_utc=instante)

    assert lote_a == lote_b
    assert len(lote_a.canais) == 20
    assert len(lote_a.playlists) == 20
    assert len(lote_a.itens_playlist) == 1000
    assert len(lote_a.videos) == 1010  # 1000 vídeos + 10 duplicatas controladas (1%)


def test_contrato_qualidade_e_nao_inferencia_shorts_por_duracao() -> None:
    """Valida indicadores de qualidade e presença de vídeos curtos não-Shorts."""
    instante = datetime(2026, 12, 1, 20, 0, 0, tzinfo=timezone.utc)
    lote = GeradorSintetico(_config_padrao(), semente=42).gerar_lote(
        run_id="run_qualidade",
        instante_utc=instante,
    )
    indicadores = avaliar_qualidade_inicial(lote)

    assert indicadores["total_canais"] == 20
    assert indicadores["total_videos_unicos_chave"] == 1000
    assert indicadores["duplicatas_chave_video_snapshot"] == 10
    assert indicadores["videos_live_confirmada"] > 0
    assert indicadores["videos_short_confirmado"] > 0
    assert indicadores["videos_regulares_curtos_ate_60s"] > 0
    assert all(v.source == "synthetic" for v in lote.videos)

