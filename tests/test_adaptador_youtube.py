"""Testes unitários do adaptador da YouTube Data API v3 (bloqueio, paginação, retry e quota)."""

from datetime import datetime, timezone
from urllib.error import URLError

import pytest

from projeto_agrupamento.coleta_dados.adaptador_youtube import (
    AdaptadorYoutube,
    converter_duracao_iso8601_segundos,
)
from projeto_agrupamento.coleta_dados.excecoes_coleta import (
    ErroAutorizacaoApi,
    ErroQuotaApi,
)
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    ConfiguracaoApiReal,
)


def _config_api(autorizada: bool, quota_maxima: int = 100) -> ConfiguracaoApiReal:
    return ConfiguracaoApiReal(
        habilitado=autorizada,
        termos_validados=autorizada,
        permissoes_validadas=autorizada,
        retencao_validada=autorizada,
        usos_derivados_validados=autorizada,
        url_base="https://www.googleapis.com/youtube/v3",
        quota_diaria_maxima=quota_maxima,
        max_resultados_por_pagina=50,
        max_tentativas=3,
        backoff_inicial_segundos=0.1,
        timeout_segundos=5.0,
        ids_canais=("UC_TEST_1",),
    )


class TransporteMock:
    """Transporte HTTP em memória para simular paginação e falhas transitórias."""

    def __init__(self, falhar_primeira: bool = False) -> None:
        self._falhar_primeira = falhar_primeira
        self._chamadas = 0

    def buscar_json(self, url: str, timeout_segundos: float) -> dict[str, object]:
        assert timeout_segundos > 0
        self._chamadas += 1
        if self._falhar_primeira and self._chamadas == 1:
            raise URLError("falha temporaria simulada")

        if "/channels?" in url:
            return {
                "items": [
                    {
                        "id": "UC_TEST_1",
                        "snippet": {
                            "title": "Canal Teste",
                            "country": "BR",
                            "defaultLanguage": "pt-BR",
                            "publishedAt": "2020-01-01T00:00:00Z",
                        },
                        "contentDetails": {"relatedPlaylists": {"uploads": "UU_TEST_1"}},
                        "statistics": {
                            "subscriberCount": "15000",
                            "videoCount": "2",
                            "viewCount": "500000",
                        },
                    }
                ]
            }
        if "/playlistItems?" in url and "pageToken=PAG2" not in url:
            return {
                "nextPageToken": "PAG2",
                "items": [
                    {
                        "id": "PLI_1",
                        "snippet": {"position": 0},
                        "contentDetails": {
                            "videoId": "VID_1",
                            "videoPublishedAt": "2026-01-01T00:00:00Z",
                        },
                    }
                ],
            }
        if "/playlistItems?" in url and "pageToken=PAG2" in url:
            return {
                "items": [
                    {
                        "id": "PLI_2",
                        "snippet": {"position": 1},
                        "contentDetails": {
                            "videoId": "VID_2",
                            "videoPublishedAt": "2026-01-02T00:00:00Z",
                        },
                    }
                ]
            }
        if "/videos?" in url:
            return {
                "items": [
                    {
                        "id": "VID_1",
                        "snippet": {
                            "channelId": "UC_TEST_1",
                            "title": "Video Regular",
                            "categoryId": "28",
                            "publishedAt": "2026-01-01T00:00:00Z",
                        },
                        "contentDetails": {"duration": "PT10M15S"},
                        "statistics": {
                            "viewCount": "1000",
                            "likeCount": "120",
                            "commentCount": "15",
                        },
                    },
                    {
                        "id": "VID_2",
                        "snippet": {
                            "channelId": "UC_TEST_1",
                            "title": "Transmissao Ao Vivo",
                            "categoryId": "28",
                            "publishedAt": "2026-01-02T00:00:00Z",
                        },
                        "contentDetails": {"duration": "PT1H2M3S"},
                        "statistics": {
                            "viewCount": "2500",
                            "likeCount": "300",
                            "commentCount": "40",
                        },
                        "liveStreamingDetails": {"actualStartTime": "2026-01-02T00:00:00Z"},
                    },
                ]
            }
        return {"items": []}


def test_bloqueia_api_real_sem_autorizacao() -> None:
    """Sem validação de compliance, qualquer tentativa de coleta deve falhar."""
    adaptador = AdaptadorYoutube(
        configuracao=_config_api(autorizada=False),
        chave_api="chave_ficticia",
        transporte=TransporteMock(),
    )
    with pytest.raises(ErroAutorizacaoApi):
        adaptador.coletar_lote(run_id="run_bloqueado")


def test_fluxo_paginacao_e_retry_com_mock() -> None:
    """Valida channels.list -> playlistItems.list (2 páginas) -> videos.list e backoff."""
    atrasos: list[float] = []
    adaptador = AdaptadorYoutube(
        configuracao=_config_api(autorizada=True, quota_maxima=10),
        chave_api="chave_ficticia",
        transporte=TransporteMock(falhar_primeira=True),
        aguardar_funcao=atrasos.append,
    )
    lote = adaptador.coletar_lote(
        run_id="run_api_mock",
        instante_utc=datetime(2026, 12, 1, 21, 0, 0, tzinfo=timezone.utc),
    )

    assert len(lote.canais) == 1
    assert len(lote.playlists) == 1
    assert len(lote.itens_playlist) == 2
    assert len(lote.videos) == 2
    assert lote.videos[0].duration_seconds == 615
    assert lote.videos[0].is_live is False
    assert lote.videos[1].is_live is True
    assert atrasos == [0.1]
    assert adaptador.quota_consumida == 4


def test_bloqueia_quando_quota_excedida() -> None:
    """Respeita orçamento máximo de quota configurado."""
    adaptador = AdaptadorYoutube(
        configuracao=_config_api(autorizada=True, quota_maxima=2),
        chave_api="chave_ficticia",
        transporte=TransporteMock(),
    )
    with pytest.raises(ErroQuotaApi):
        adaptador.coletar_lote(run_id="run_quota")


def test_conversao_duracao_iso8601() -> None:
    """Valida conversão de durações ISO-8601 para segundos."""
    assert converter_duracao_iso8601_segundos("PT1H2M3S") == 3723
    assert converter_duracao_iso8601_segundos("PT45S") == 45
    assert converter_duracao_iso8601_segundos("INVALIDO") is None

