"""Gerador sintético reproduzível com seed de dados de tecnologia PT-BR do YouTube."""

from datetime import datetime, timedelta, timezone
from typing import final

import numpy as np

from projeto_agrupamento.coleta_dados.contratos_bronze import (
    CanalYoutube,
    CategoriaVideo,
    ItemPlaylist,
    LoteColetaBronze,
    PlaylistYoutube,
    VideoYoutube,
)
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    ConfiguracaoSintetico,
)

_TEMAS_TECNOLOGIA: tuple[str, ...] = (
    "Python 3.12 na Prática",
    "Arquitetura de Dados Medallion",
    "Docker Compose para ML",
    "Introdução a Clustering",
    "Polars vs Pandas em Produção",
    "Scikit-learn Pipelines Sem Leakage",
    "MLflow e Governança de Modelos",
    "Estruturas de Dados e Algoritmos",
    "Engenharia de Atributos Avançada",
    "SQL e PostgreSQL para Analistas",
)


@final
class GeradorSintetico:
    """Produz um lote Bronze realista e reproduzível sob controle de semente."""

    def __init__(
        self,
        configuracao: ConfiguracaoSintetico,
        semente: int,
    ) -> None:
        self._configuracao = configuracao
        self._semente = semente

    def gerar_lote(
        self,
        run_id: str,
        instante_utc: datetime | None = None,
    ) -> LoteColetaBronze:
        """Gera canais, playlists, itens, vídeos e categorias com semente determinística."""
        agora_utc = (
            instante_utc.astimezone(timezone.utc)
            if instante_utc is not None
            else datetime.now(timezone.utc)
        )
        coletado_iso = agora_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        rng = np.random.default_rng(self._semente)

        categorias = (
            CategoriaVideo(
                category_id="28",
                title="Science & Technology",
                assignable=True,
                source="synthetic",
                collected_at=coletado_iso,
            ),
            CategoriaVideo(
                category_id="27",
                title="Education",
                assignable=True,
                source="synthetic",
                collected_at=coletado_iso,
            ),
        )

        qtd_canais = self._configuracao.quantidade_canais
        qtd_videos = self._configuracao.quantidade_videos

        # Distribui vídeos entre canais de forma equilibrada, preservando total exato
        base_por_canal = qtd_videos // qtd_canais
        sobra = qtd_videos % qtd_canais

        canais: list[CanalYoutube] = []
        playlists: list[PlaylistYoutube] = []
        itens_playlist: list[ItemPlaylist] = []
        videos: list[VideoYoutube] = []

        # Quatro arquétipos latentes realistas (sem criar target nem expor rótulo no Bronze)
        perfis_log_views = (8.2, 10.6, 11.4, 9.2)
        perfis_taxa_eng = (0.018, 0.014, 0.068, 0.075)
        pesos_perfis = (0.30, 0.25, 0.20, 0.25)

        indice_global_video = 0
        for idx_canal in range(qtd_canais):
            channel_id = f"UC_SYNTH_{idx_canal + 1:04d}"
            playlist_id = f"UU_SYNTH_{idx_canal + 1:04d}"
            inscritos = int(np.exp(float(rng.normal(10.5, 1.3))))
            inscritos = max(500, inscritos)
            idade_canal_dias = int(rng.integers(365, 2500))
            publicado_canal = (agora_utc - timedelta(days=idade_canal_dias)).strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ"
            )

            videos_deste_canal = base_por_canal + (1 if idx_canal < sobra else 0)
            views_acumuladas_canal = 0

            for posicao in range(videos_deste_canal):
                indice_global_video += 1
                video_id = f"VID_SYNTH_{indice_global_video:06d}"

                perfil_idx = int(rng.choice(len(perfis_log_views), p=pesos_perfis))
                idade_horas = float(rng.uniform(6.0, 365.0 * 24.0))
                publicado_video_dt = agora_utc - timedelta(hours=idade_horas)
                publicado_video = publicado_video_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

                sorteio_tipo = float(rng.random())
                is_live = sorteio_tipo < self._configuracao.proporcao_lives
                is_short_confirmed = (
                    not is_live
                    and sorteio_tipo
                    < (
                        self._configuracao.proporcao_lives
                        + self._configuracao.proporcao_shorts_marcados
                    )
                )

                if is_live:
                    duracao: int | None = int(rng.integers(2400, 10800))
                elif is_short_confirmed:
                    duracao = int(rng.integers(15, 59))
                else:
                    # Inclui alguns vídeos regulares curtos (<=60s) para validar regra
                    # de não inferir Shorts apenas pela duração.
                    if float(rng.random()) < 0.03:
                        duracao = int(rng.integers(35, 58))
                    else:
                        duracao = int(rng.integers(180, 2700))

                views_brutas = int(
                    np.exp(float(rng.normal(perfis_log_views[perfil_idx], 0.55)))
                )
                views_brutas = max(1, views_brutas)
                taxa_eng = max(
                    0.001,
                    float(rng.normal(perfis_taxa_eng[perfil_idx], 0.008)),
                )
                total_interacoes = int(round(views_brutas * taxa_eng))
                proporcao_comentarios = float(rng.uniform(0.06, 0.18))
                comentarios_int = int(round(total_interacoes * proporcao_comentarios))
                comentarios: int | None = comentarios_int
                curtidas: int | None = max(0, total_interacoes - comentarios_int)
                views: int | None = views_brutas

                # Casos controlados de qualidade para exercitar etapas 02 e 03
                sorteio_qualidade = float(rng.random())
                if sorteio_qualidade < self._configuracao.proporcao_invalidos:
                    views = -10
                elif sorteio_qualidade < (
                    self._configuracao.proporcao_invalidos
                    + self._configuracao.proporcao_view_zero
                ):
                    views = 0
                    curtidas = 0
                    comentarios = 0

                if views is not None and views > 0:
                    views_acumuladas_canal += views

                tema = _TEMAS_TECNOLOGIA[indice_global_video % len(_TEMAS_TECNOLOGIA)]
                categoria_id = "28" if indice_global_video % 5 != 0 else "27"

                videos.append(
                    VideoYoutube(
                        video_id=video_id,
                        channel_id=channel_id,
                        title=f"{tema} — Episódio {posicao + 1} (Canal {idx_canal + 1})",
                        category_id=categoria_id,
                        published_at=publicado_video,
                        collected_at=coletado_iso,
                        duration_seconds=duracao,
                        view_count=views,
                        like_count=curtidas,
                        comment_count=comentarios,
                        is_live=is_live,
                        is_short_confirmed=is_short_confirmed,
                        content_type_confidence="confirmed",
                        source="synthetic",
                    )
                )
                itens_playlist.append(
                    ItemPlaylist(
                        playlist_item_id=f"PLI_SYNTH_{indice_global_video:06d}",
                        playlist_id=playlist_id,
                        channel_id=channel_id,
                        video_id=video_id,
                        position=posicao,
                        video_published_at=publicado_video,
                        source="synthetic",
                        collected_at=coletado_iso,
                    )
                )

            canais.append(
                CanalYoutube(
                    channel_id=channel_id,
                    title=f"Tech Brasil Lab {idx_canal + 1:02d}",
                    country="BR",
                    default_language="pt-BR",
                    published_at=publicado_canal,
                    uploads_playlist_id=playlist_id,
                    subscriber_count=inscritos,
                    video_count=videos_deste_canal,
                    view_count=views_acumuladas_canal,
                    source="synthetic",
                    collected_at=coletado_iso,
                )
            )
            playlists.append(
                PlaylistYoutube(
                    playlist_id=playlist_id,
                    channel_id=channel_id,
                    title=f"Uploads — Tech Brasil Lab {idx_canal + 1:02d}",
                    item_count=videos_deste_canal,
                    source="synthetic",
                    collected_at=coletado_iso,
                )
            )

        # Injeta fração controlada de duplicatas exatas na chave (video_id, collected_at)
        qtd_duplicatas = int(round(qtd_videos * self._configuracao.proporcao_duplicatas))
        for idx_dup in range(min(qtd_duplicatas, len(videos))):
            videos.append(videos[idx_dup])

        return LoteColetaBronze(
            run_id=run_id,
            origem="synthetic",
            instante_utc_iso=coletado_iso,
            canais=tuple(canais),
            playlists=tuple(playlists),
            itens_playlist=tuple(itens_playlist),
            videos=tuple(videos),
            categorias=categorias,
        )
