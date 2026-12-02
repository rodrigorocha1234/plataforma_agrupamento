"""Adaptador da YouTube Data API v3 condicionado a autorização formal de compliance."""

import json
import os
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Protocol, final
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from projeto_agrupamento.coleta_dados.contratos_bronze import (
    CanalYoutube,
    CategoriaVideo,
    ItemPlaylist,
    LoteColetaBronze,
    PlaylistYoutube,
    VideoYoutube,
)
from projeto_agrupamento.coleta_dados.excecoes_coleta import (
    ErroAutorizacaoApi,
    ErroColetaDados,
    ErroQuotaApi,
)
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    ConfiguracaoApiReal,
)
from projeto_agrupamento.gestao_configuracao.leitor_ambiente import carregar_arquivo_env

_PADRAO_DURACAO_ISO = re.compile(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$")


class TransporteHttpProtocolo(Protocol):
    """Protocolo de transporte HTTP para permitir injeção de dependência e testes."""

    def buscar_json(self, url: str, timeout_segundos: float) -> dict[str, object]:
        """Executa requisição GET e retorna o JSON desserializado."""
        ...


@final
class TransporteUrllib:
    """Implementação padrão usando urllib.request da biblioteca padrão."""

    def buscar_json(self, url: str, timeout_segundos: float) -> dict[str, object]:
        """Executa GET HTTP e valida que o retorno é um objeto JSON."""
        with urlopen(url, timeout=timeout_segundos) as resposta:
            conteudo = resposta.read().decode("utf-8")
        dados: object = json.loads(conteudo)
        if not isinstance(dados, dict):
            raise ErroColetaDados("Resposta JSON inesperada da YouTube Data API.")
        return {str(k): v for k, v in dados.items()}


def converter_duracao_iso8601_segundos(duracao_iso: str) -> int | None:
    """Converte duração ISO-8601 (ex.: PT12M34S) para segundos."""
    correspondencia = _PADRAO_DURACAO_ISO.match(duracao_iso.strip())
    if correspondencia is None:
        return None
    horas = int(correspondencia.group(1) or 0)
    minutos = int(correspondencia.group(2) or 0)
    segundos = int(correspondencia.group(3) or 0)
    return horas * 3600 + minutos * 60 + segundos


@final
class AdaptadorYoutube:
    """Coletor real via channels.list -> playlistItems.list -> videos.list com trava legal."""

    def __init__(
        self,
        configuracao: ConfiguracaoApiReal,
        chave_api: str | None = None,
        transporte: TransporteHttpProtocolo | None = None,
        aguardar_funcao: Callable[[float], None] | None = None,
    ) -> None:
        self._configuracao = configuracao
        if chave_api is None:
            carregar_arquivo_env()
            self._chave_api = os.environ.get("YOUTUBE_API_KEY", "")
        else:
            self._chave_api = chave_api
        self._transporte: TransporteHttpProtocolo = (
            transporte if transporte is not None else TransporteUrllib()
        )
        self._aguardar: Callable[[float], None] = (
            aguardar_funcao if aguardar_funcao is not None else time.sleep
        )
        self._quota_consumida = 0

    @property
    def quota_consumida(self) -> int:
        """Unidades de quota estimadas consumidas nesta instância."""
        return self._quota_consumida

    def validar_autorizacao(self) -> None:
        """Bloqueia qualquer chamada à API real sem validação completa de compliance."""
        cfg = self._configuracao
        if not (
            cfg.habilitado
            and cfg.termos_validados
            and cfg.permissoes_validadas
            and cfg.retencao_validada
            and cfg.usos_derivados_validados
        ):
            raise ErroAutorizacaoApi(
                "Coleta real via YouTube Data API bloqueada: valide formalmente termos, "
                "permissões, retenção e usos derivados antes de habilitar."
            )
        if not self._chave_api.strip():
            raise ErroAutorizacaoApi(
                "Variável de ambiente YOUTUBE_API_KEY ausente para coleta autorizada."
            )

    def coletar_lote(
        self,
        run_id: str,
        instante_utc: datetime | None = None,
    ) -> LoteColetaBronze:
        """Executa channels.list, playlistItems.list e videos.list com paginação e quota."""
        self.validar_autorizacao()
        agora_utc = (
            instante_utc.astimezone(timezone.utc)
            if instante_utc is not None
            else datetime.now(timezone.utc)
        )
        coletado_iso = agora_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        canais, playlists = self._buscar_canais(
            self._configuracao.ids_canais,
            self._configuracao.handles_canais,
            coletado_iso,
        )
        itens_playlist: list[ItemPlaylist] = []
        for playlist in playlists:
            itens_playlist.extend(self._buscar_itens_playlist(playlist, coletado_iso))

        ids_videos = tuple(item.video_id for item in itens_playlist)
        videos = self._buscar_videos(ids_videos, coletado_iso)
        categorias = (
            CategoriaVideo(
                category_id="28",
                title="Science & Technology",
                assignable=True,
                source="youtube_api",
                collected_at=coletado_iso,
            ),
        )
        return LoteColetaBronze(
            run_id=run_id,
            origem="youtube_api",
            instante_utc_iso=coletado_iso,
            canais=tuple(canais),
            playlists=tuple(playlists),
            itens_playlist=tuple(itens_playlist),
            videos=tuple(videos),
            categorias=categorias,
        )

    def _consumir_quota(self, custo: int) -> None:
        if self._quota_consumida + custo > self._configuracao.quota_diaria_maxima:
            raise ErroQuotaApi(
                f"Limite de quota diária atingido ({self._configuracao.quota_diaria_maxima})."
            )
        self._quota_consumida += custo

    def _requisitar_com_retry(
        self,
        endpoint: str,
        parametros: dict[str, str],
        custo_quota: int = 1,
    ) -> dict[str, object]:
        self._consumir_quota(custo_quota)
        params_completos = dict(parametros)
        params_completos["key"] = self._chave_api
        url = f"{self._configuracao.url_base.rstrip('/')}/{endpoint}?{urlencode(params_completos)}"

        tentativa = 0
        while True:
            tentativa += 1
            try:
                return self._transporte.buscar_json(url, self._configuracao.timeout_segundos)
            except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as erro:
                if isinstance(erro, HTTPError) and erro.code == 403:
                    raise ErroQuotaApi("API retornou HTTP 403 (quota ou permissão).") from erro
                if tentativa >= self._configuracao.max_tentativas:
                    raise ErroColetaDados(
                        f"Falha após {tentativa} tentativa(s) no endpoint '{endpoint}'."
                    ) from erro
                atraso = self._configuracao.backoff_inicial_segundos * (2 ** (tentativa - 1))
                self._aguardar(atraso)

    def _buscar_canais(
        self,
        ids_canais: tuple[str, ...],
        handles_canais: tuple[str, ...],
        coletado_iso: str,
    ) -> tuple[list[CanalYoutube], list[PlaylistYoutube]]:
        canais: list[CanalYoutube] = []
        playlists: list[PlaylistYoutube] = []
        canais_vistos: set[str] = set()
        tamanho_lote = self._configuracao.max_resultados_por_pagina

        def _processar_itens(itens_brutos: object) -> None:
            if not isinstance(itens_brutos, list):
                return
            for item in itens_brutos:
                if not isinstance(item, dict):
                    continue
                channel_id = str(item.get("id", ""))
                if not channel_id or channel_id in canais_vistos:
                    continue
                canais_vistos.add(channel_id)
                snippet = _submapa(item.get("snippet"))
                detalhes = _submapa(item.get("contentDetails"))
                relacionadas = _submapa(detalhes.get("relatedPlaylists"))
                estatisticas = _submapa(item.get("statistics"))
                uploads_id = str(relacionadas.get("uploads", ""))
                video_count = _inteiro_seguro(estatisticas.get("videoCount")) or 0
                canais.append(
                    CanalYoutube(
                        channel_id=channel_id,
                        title=str(snippet.get("title", "")),
                        country=str(snippet.get("country", "")),
                        default_language=str(snippet.get("defaultLanguage", "pt-BR")),
                        published_at=str(snippet.get("publishedAt", coletado_iso)),
                        uploads_playlist_id=uploads_id,
                        subscriber_count=_inteiro_seguro(estatisticas.get("subscriberCount")) or 0,
                        video_count=video_count,
                        view_count=_inteiro_seguro(estatisticas.get("viewCount")) or 0,
                        source="youtube_api",
                        collected_at=coletado_iso,
                    )
                )
                if uploads_id:
                    playlists.append(
                        PlaylistYoutube(
                            playlist_id=uploads_id,
                            channel_id=channel_id,
                            title=f"Uploads — {snippet.get('title', channel_id)}",
                            item_count=video_count,
                            source="youtube_api",
                            collected_at=coletado_iso,
                        )
                    )

        for inicio in range(0, len(ids_canais), tamanho_lote):
            lote_ids = ids_canais[inicio : inicio + tamanho_lote]
            resposta = self._requisitar_com_retry(
                "channels",
                {
                    "part": "snippet,contentDetails,statistics",
                    "id": ",".join(lote_ids),
                    "maxResults": str(tamanho_lote),
                },
            )
            _processar_itens(resposta.get("items"))

        for handle in handles_canais:
            handle_limpo = handle if handle.startswith("@") else f"@{handle}"
            resposta = self._requisitar_com_retry(
                "channels",
                {
                    "part": "snippet,contentDetails,statistics",
                    "forHandle": handle_limpo,
                },
            )
            _processar_itens(resposta.get("items"))

        return canais, playlists

    def _buscar_itens_playlist(
        self,
        playlist: PlaylistYoutube,
        coletado_iso: str,
    ) -> list[ItemPlaylist]:
        itens_coletados: list[ItemPlaylist] = []
        token_pagina: str | None = None
        limite_canal = self._configuracao.max_videos_por_canal
        while len(itens_coletados) < limite_canal:
            restante = limite_canal - len(itens_coletados)
            tamanho_pagina = min(self._configuracao.max_resultados_por_pagina, restante)
            params: dict[str, str] = {
                "part": "snippet,contentDetails",
                "playlistId": playlist.playlist_id,
                "maxResults": str(tamanho_pagina),
            }
            if token_pagina is not None:
                params["pageToken"] = token_pagina
            resposta = self._requisitar_com_retry("playlistItems", params)
            itens = resposta.get("items")
            if isinstance(itens, list):
                for item in itens:
                    if not isinstance(item, dict):
                        continue
                    snippet = _submapa(item.get("snippet"))
                    detalhes = _submapa(item.get("contentDetails"))
                    video_id = str(detalhes.get("videoId", ""))
                    if not video_id:
                        continue
                    itens_coletados.append(
                        ItemPlaylist(
                            playlist_item_id=str(item.get("id", "")),
                            playlist_id=playlist.playlist_id,
                            channel_id=playlist.channel_id,
                            video_id=video_id,
                            position=_inteiro_seguro(snippet.get("position")) or 0,
                            video_published_at=str(
                                detalhes.get("videoPublishedAt", coletado_iso)
                            ),
                            source="youtube_api",
                            collected_at=coletado_iso,
                        )
                    )
            proximo = resposta.get("nextPageToken")
            if isinstance(proximo, str) and proximo:
                token_pagina = proximo
            else:
                break
        return itens_coletados

    def _buscar_videos(
        self,
        ids_videos: tuple[str, ...],
        coletado_iso: str,
    ) -> list[VideoYoutube]:
        if not ids_videos:
            return []
        videos: list[VideoYoutube] = []
        tamanho_lote = self._configuracao.max_resultados_por_pagina
        for inicio in range(0, len(ids_videos), tamanho_lote):
            lote_ids = ids_videos[inicio : inicio + tamanho_lote]
            resposta = self._requisitar_com_retry(
                "videos",
                {
                    "part": "snippet,contentDetails,statistics,liveStreamingDetails",
                    "id": ",".join(lote_ids),
                    "maxResults": str(tamanho_lote),
                },
            )
            itens = resposta.get("items")
            if not isinstance(itens, list):
                continue
            for item in itens:
                if not isinstance(item, dict):
                    continue
                snippet = _submapa(item.get("snippet"))
                detalhes = _submapa(item.get("contentDetails"))
                estatisticas = _submapa(item.get("statistics"))
                is_live = item.get("liveStreamingDetails") is not None
                duracao_iso = str(detalhes.get("duration", ""))
                videos.append(
                    VideoYoutube(
                        video_id=str(item.get("id", "")),
                        channel_id=str(snippet.get("channelId", "")),
                        title=str(snippet.get("title", "")),
                        category_id=str(snippet.get("categoryId", "")),
                        published_at=str(snippet.get("publishedAt", coletado_iso)),
                        collected_at=coletado_iso,
                        duration_seconds=converter_duracao_iso8601_segundos(duracao_iso),
                        view_count=_inteiro_seguro(estatisticas.get("viewCount")),
                        like_count=_inteiro_seguro(estatisticas.get("likeCount")),
                        comment_count=_inteiro_seguro(estatisticas.get("commentCount")),
                        is_live=is_live,
                        is_short_confirmed=False,
                        content_type_confidence="confirmed" if is_live else "unknown",
                        source="youtube_api",
                    )
                )
        return videos


def _submapa(valor: object) -> dict[str, object]:
    if not isinstance(valor, dict):
        return {}
    return {str(k): v for k, v in valor.items()}


def _inteiro_seguro(valor: object) -> int | None:
    if isinstance(valor, bool) or valor is None:
        return None
    if isinstance(valor, int):
        return valor
    if isinstance(valor, str) and valor.strip().lstrip("-").isdigit():
        return int(valor.strip())
    return None

