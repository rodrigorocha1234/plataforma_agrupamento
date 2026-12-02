"""Testes unitários e de contrato da Etapa 03: paridade Pandas/Polars, nulos, joins e idempotência."""

import io
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from projeto_agrupamento.coleta_dados.gerador_sintetico import GeradorSintetico
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    ConfiguracaoAusentesLimpeza,
    ConfiguracaoDuplicidades,
    ConfiguracaoLimpeza,
    ConfiguracaoPreProcessamento,
    ConfiguracaoProcessamento,
    MotorProcessamento,
)
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao
from projeto_agrupamento.preparacao_dados.fabrica_motores import criar_motor_preparacao
from projeto_agrupamento.preparacao_dados.motor_pandas import MotorPandas
from projeto_agrupamento.preparacao_dados.motor_polars import MotorPolars

DIRETORIO_CONFIG = Path(__file__).resolve().parents[1] / "config"


def _carregar_processamento_padrao() -> ConfiguracaoProcessamento:
    return LeitorConfiguracao(DIRETORIO_CONFIG).carregar_processamento()


def _dados_cenario_borda() -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    snapshot = "2026-12-01T21:00:00.000000Z"
    outro_snapshot = "2026-12-02T21:00:00.000000Z"
    canais: list[dict[str, object]] = [
        {
            "channel_id": "UC_1",
            "title": "Canal Tech 1",
            "country": "BR",
            "default_language": "pt-BR",
            "published_at": "2020-01-01T00:00:00.000000Z",
            "uploads_playlist_id": "UU_1",
            "subscriber_count": 50000,
            "video_count": 10,
            "view_count": 1000000,
            "source": "synthetic",
            "collected_at": snapshot,
        }
    ]
    playlists: list[dict[str, object]] = [
        {
            "playlist_id": "UU_1",
            "channel_id": "UC_1",
            "title": "Uploads",
            "item_count": 10,
            "source": "synthetic",
            "collected_at": snapshot,
        }
    ]
    videos: list[dict[str, object]] = [
        # 1. Vídeo válido com outlier extremo (deve ser preservado!) e like_count ausente (nulo != 0)
        {
            "video_id": "VID_OUTLIER",
            "channel_id": "UC_1",
            "title": "Viral Tech",
            "category_id": "28",
            "published_at": "2026-11-01T00:00:00.000000Z",
            "collected_at": snapshot,
            "duration_seconds": 900,
            "view_count": 50_000_000,
            "like_count": None,
            "comment_count": 12000,
            "is_live": False,
            "is_short_confirmed": False,
            "content_type_confidence": "confirmed",
            "source": "synthetic",
        },
        # Duplicata exata do VID_OUTLIER
        {
            "video_id": "VID_OUTLIER",
            "channel_id": "UC_1",
            "title": "Viral Tech",
            "category_id": "28",
            "published_at": "2026-11-01T00:00:00.000000Z",
            "collected_at": snapshot,
            "duration_seconds": 900,
            "view_count": 50_000_000,
            "like_count": None,
            "comment_count": 12000,
            "is_live": False,
            "is_short_confirmed": False,
            "content_type_confidence": "confirmed",
            "source": "synthetic",
        },
        # 2. Vídeo regular curto (45s) NÃO marcado como Short + view_count == 0 (preservado)
        {
            "video_id": "VID_CURTO_VALIDO",
            "channel_id": "UC_1",
            "title": "Dica Rapida",
            "category_id": "28",
            "published_at": "2026-11-15T00:00:00.000000Z",
            "collected_at": snapshot,
            "duration_seconds": 45,
            "view_count": 0,
            "like_count": 0,
            "comment_count": 0,
            "is_live": False,
            "is_short_confirmed": False,
            "content_type_confidence": "confirmed",
            "source": "synthetic",
        },
        # 3. Live confirmada -> rejeitada
        {
            "video_id": "VID_LIVE",
            "channel_id": "UC_1",
            "title": "Live",
            "category_id": "28",
            "published_at": "2026-11-10T00:00:00.000000Z",
            "collected_at": snapshot,
            "duration_seconds": 3600,
            "view_count": 5000,
            "like_count": 400,
            "comment_count": 50,
            "is_live": True,
            "is_short_confirmed": False,
            "content_type_confidence": "confirmed",
            "source": "synthetic",
        },
        # 4. Short confirmado -> rejeitado
        {
            "video_id": "VID_SHORT",
            "channel_id": "UC_1",
            "title": "Short",
            "category_id": "28",
            "published_at": "2026-11-10T00:00:00.000000Z",
            "collected_at": snapshot,
            "duration_seconds": 30,
            "view_count": 15000,
            "like_count": 900,
            "comment_count": 20,
            "is_live": False,
            "is_short_confirmed": True,
            "content_type_confidence": "confirmed",
            "source": "synthetic",
        },
        # 5. Contagem negativa -> rejeitado
        {
            "video_id": "VID_NEG",
            "channel_id": "UC_1",
            "title": "Negativo",
            "category_id": "28",
            "published_at": "2026-11-10T00:00:00.000000Z",
            "collected_at": snapshot,
            "duration_seconds": 600,
            "view_count": -5,
            "like_count": 10,
            "comment_count": 1,
            "is_live": False,
            "is_short_confirmed": False,
            "content_type_confidence": "confirmed",
            "source": "synthetic",
        },
        # 6. Idade negativa (publicado depois do snapshot) -> rejeitado
        {
            "video_id": "VID_FUTURO",
            "channel_id": "UC_1",
            "title": "Futuro",
            "category_id": "28",
            "published_at": "2026-12-05T00:00:00.000000Z",
            "collected_at": snapshot,
            "duration_seconds": 600,
            "view_count": 100,
            "like_count": 10,
            "comment_count": 1,
            "is_live": False,
            "is_short_confirmed": False,
            "content_type_confidence": "confirmed",
            "source": "synthetic",
        },
        # 7. Snapshot diferente do canal (previne vazamento temporal no join) -> rejeitado
        {
            "video_id": "VID_OUTRO_SNAPSHOT",
            "channel_id": "UC_1",
            "title": "Outro Snapshot",
            "category_id": "28",
            "published_at": "2026-11-10T00:00:00.000000Z",
            "collected_at": outro_snapshot,
            "duration_seconds": 600,
            "view_count": 100,
            "like_count": 10,
            "comment_count": 1,
            "is_live": False,
            "is_short_confirmed": False,
            "content_type_confidence": "confirmed",
            "source": "synthetic",
        },
    ]
    return videos, canais, playlists


def test_paridade_pandas_polars_cenario_borda() -> None:
    """Valida equivalência exata entre MotorPandas e MotorPolars em casos de borda."""
    cfg = _carregar_processamento_padrao()
    videos, canais, playlists = _dados_cenario_borda()

    res_pd = MotorPandas().preparar_dados(videos, canais, playlists, cfg)
    res_pl = MotorPolars().preparar_dados(videos, canais, playlists, cfg)

    assert res_pd.contagens == res_pl.contagens
    assert res_pd.motivos_rejeicao == res_pl.motivos_rejeicao
    assert res_pd.nulos_por_coluna_integrado == res_pl.nulos_por_coluna_integrado

    assert res_pd.contagens["videos_brutos"] == 8
    assert res_pd.contagens["duplicatas_removidas"] == 1
    assert res_pd.contagens["videos_validos"] == 2
    assert res_pd.contagens["videos_rejeitados"] == 5
    assert res_pd.contagens["integrado_video_channel"] == 2

    assert res_pd.motivos_rejeicao == {
        "canal_inexistente": 1,
        "contagem_negativa": 1,
        "idade_negativa": 1,
        "live_confirmada": 1,
        "short_confirmado": 1,
    }

    # Confirma distinção nulo vs zero e preservação de outlier e vídeo curto regular
    df_pd = pd.read_parquet(io.BytesIO(res_pd.integrado_parquet))
    df_pl_as_pd = pl.read_parquet(io.BytesIO(res_pl.integrado_parquet)).to_pandas()
    assert list(df_pd.columns) == list(df_pl_as_pd.columns)
    assert list(df_pd["video_id"]) == ["VID_CURTO_VALIDO", "VID_OUTLIER"]
    assert list(df_pl_as_pd["video_id"]) == ["VID_CURTO_VALIDO", "VID_OUTLIER"]
    assert int(df_pd.loc[0, "view_count"]) == 0
    assert int(df_pd.loc[1, "view_count"]) == 50_000_000
    assert pd.isna(df_pd.loc[1, "like_count"])
    assert pd.isna(df_pl_as_pd.loc[1, "like_count"])


def test_paridade_e_idempotencia_dataset_sintetico_completo() -> None:
    """Valida paridade Pandas vs Polars e idempotência sobre o lote sintético completo."""
    cfg_projeto = LeitorConfiguracao(DIRETORIO_CONFIG).carregar_configuracao_completa()
    instante = datetime(2026, 12, 1, 21, 0, 0, tzinfo=timezone.utc)
    lote = GeradorSintetico(
        cfg_projeto.coleta.sintetico,
        semente=cfg_projeto.coleta.semente,
    ).gerar_lote(run_id="run_paridade", instante_utc=instante)

    videos = [v.para_dicionario() for v in lote.videos]
    canais = [c.para_dicionario() for c in lote.canais]
    playlists = [p.para_dicionario() for p in lote.playlists]

    res_pd_1 = MotorPandas().preparar_dados(videos, canais, playlists, cfg_projeto.processamento)
    res_pd_2 = MotorPandas().preparar_dados(videos, canais, playlists, cfg_projeto.processamento)
    res_pl = MotorPolars().preparar_dados(videos, canais, playlists, cfg_projeto.processamento)

    assert res_pd_1.contagens == res_pd_2.contagens == res_pl.contagens
    assert res_pd_1.motivos_rejeicao == res_pd_2.motivos_rejeicao == res_pl.motivos_rejeicao
    assert res_pd_1.integrado_parquet == res_pd_2.integrado_parquet


@pytest.mark.parametrize("nome_motor", ["pandas", "polars"])
def test_flags_limpeza_desligadas_e_ausentes_habilitado(
    nome_motor: MotorProcessamento,
) -> None:
    """Valida que flags em processamento.yaml controlam efetivamente o comportamento."""
    cfg_base = _carregar_processamento_padrao()
    limpeza_base = cfg_base.pre_processamento.limpeza
    nova_limpeza = ConfiguracaoLimpeza(
        duplicidades=ConfiguracaoDuplicidades(
            habilitado=False,
            chaves=limpeza_base.duplicidades.chaves,
            manter=limpeza_base.duplicidades.manter,
        ),
        conversao_tipos=limpeza_base.conversao_tipos,
        invalidos=limpeza_base.invalidos,
        ausentes=ConfiguracaoAusentesLimpeza(
            habilitado=True,
            metodo="remover",
            colunas=("like_count",),
        ),
    )
    cfg_mod = replace(
        cfg_base,
        pre_processamento=ConfiguracaoPreProcessamento(
            habilitado=True,
            limpeza=nova_limpeza,
            atributos=cfg_base.pre_processamento.atributos,
            transformacoes_ml=cfg_base.pre_processamento.transformacoes_ml,
            comparacao=cfg_base.pre_processamento.comparacao,
        ),
    )
    videos, canais, playlists = _dados_cenario_borda()
    motor = criar_motor_preparacao(nome_motor)
    res = motor.preparar_dados(videos, canais, playlists, cfg_mod)

    # Sem deduplicação (0 removidas) e com remoção de like_count nulo (remove os 2 VID_OUTLIER)
    assert res.contagens["duplicatas_removidas"] == 0
    assert res.contagens["videos_validos"] == 1
    assert res.contagens["integrado_video_channel"] == 1

