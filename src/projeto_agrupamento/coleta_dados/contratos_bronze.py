"""Contratos tipados dos recursos Bronze semelhantes à YouTube Data API v3."""

from dataclasses import dataclass
from typing import Literal, final

from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    MotorMachineLearning,
    MotorProcessamento,
    OrigemDados,
)

TipoConteudoVideo = Literal["regular", "live", "short"]


@final
@dataclass(frozen=True)
class CategoriaVideo:
    """Representa uma categoria de vídeo semelhante a videoCategories.list."""

    category_id: str
    title: str
    assignable: bool
    source: OrigemDados
    collected_at: str

    def para_dicionario(self) -> dict[str, object]:
        """Serializa o registro para dicionário compatível com JSON."""
        return {
            "category_id": self.category_id,
            "title": self.title,
            "assignable": self.assignable,
            "source": self.source,
            "collected_at": self.collected_at,
        }


@final
@dataclass(frozen=True)
class CanalYoutube:
    """Representa um canal semelhante ao retorno de channels.list."""

    channel_id: str
    title: str
    country: str
    default_language: str
    published_at: str
    uploads_playlist_id: str
    subscriber_count: int
    video_count: int
    view_count: int
    source: OrigemDados
    collected_at: str

    def para_dicionario(self) -> dict[str, object]:
        """Serializa o registro para dicionário compatível com JSON."""
        return {
            "channel_id": self.channel_id,
            "title": self.title,
            "country": self.country,
            "default_language": self.default_language,
            "published_at": self.published_at,
            "uploads_playlist_id": self.uploads_playlist_id,
            "subscriber_count": self.subscriber_count,
            "video_count": self.video_count,
            "view_count": self.view_count,
            "source": self.source,
            "collected_at": self.collected_at,
        }


@final
@dataclass(frozen=True)
class PlaylistYoutube:
    """Representa a playlist de uploads de um canal."""

    playlist_id: str
    channel_id: str
    title: str
    item_count: int
    source: OrigemDados
    collected_at: str

    def para_dicionario(self) -> dict[str, object]:
        """Serializa o registro para dicionário compatível com JSON."""
        return {
            "playlist_id": self.playlist_id,
            "channel_id": self.channel_id,
            "title": self.title,
            "item_count": self.item_count,
            "source": self.source,
            "collected_at": self.collected_at,
        }


@final
@dataclass(frozen=True)
class ItemPlaylist:
    """Representa um item descoberto via playlistItems.list."""

    playlist_item_id: str
    playlist_id: str
    channel_id: str
    video_id: str
    position: int
    video_published_at: str
    source: OrigemDados
    collected_at: str

    def para_dicionario(self) -> dict[str, object]:
        """Serializa o registro para dicionário compatível com JSON."""
        return {
            "playlist_item_id": self.playlist_item_id,
            "playlist_id": self.playlist_id,
            "channel_id": self.channel_id,
            "video_id": self.video_id,
            "position": self.position,
            "video_published_at": self.video_published_at,
            "source": self.source,
            "collected_at": self.collected_at,
        }


@final
@dataclass(frozen=True)
class VideoYoutube:
    """Representa um vídeo com estatísticas semelhante ao retorno de videos.list."""

    video_id: str
    channel_id: str
    title: str
    category_id: str
    published_at: str
    collected_at: str
    duration_seconds: int | None
    view_count: int | None
    like_count: int | None
    comment_count: int | None
    is_live: bool
    is_short_confirmed: bool
    content_type_confidence: Literal["confirmed", "unknown"]
    source: OrigemDados

    def para_dicionario(self) -> dict[str, object]:
        """Serializa o registro para dicionário compatível com JSON."""
        return {
            "video_id": self.video_id,
            "channel_id": self.channel_id,
            "title": self.title,
            "category_id": self.category_id,
            "published_at": self.published_at,
            "collected_at": self.collected_at,
            "duration_seconds": self.duration_seconds,
            "view_count": self.view_count,
            "like_count": self.like_count,
            "comment_count": self.comment_count,
            "is_live": self.is_live,
            "is_short_confirmed": self.is_short_confirmed,
            "content_type_confidence": self.content_type_confidence,
            "source": self.source,
        }


@final
@dataclass(frozen=True)
class LoteColetaBronze:
    """Conjunto completo dos cinco recursos coletados em uma execução."""

    run_id: str
    origem: OrigemDados
    instante_utc_iso: str
    canais: tuple[CanalYoutube, ...]
    playlists: tuple[PlaylistYoutube, ...]
    itens_playlist: tuple[ItemPlaylist, ...]
    videos: tuple[VideoYoutube, ...]
    categorias: tuple[CategoriaVideo, ...]


@final
@dataclass(frozen=True)
class ArtefatoBronzeGravado:
    """Metadados de integridade de um arquivo JSON persistido na camada Bronze."""

    recurso: str
    bucket: str
    chave: str
    quantidade_registros: int
    tamanho_bytes: int
    sha256: str

    def para_dicionario(self) -> dict[str, object]:
        """Serializa os metadados do artefato para JSON."""
        return {
            "recurso": self.recurso,
            "bucket": self.bucket,
            "chave": self.chave,
            "quantidade_registros": self.quantidade_registros,
            "tamanho_bytes": self.tamanho_bytes,
            "sha256": self.sha256,
        }


@final
@dataclass(frozen=True)
class ResultadoColetaBronze:
    """Resumo imutável da execução da Etapa 02 no RustFS."""

    run_id: str
    origem: OrigemDados
    instante_utc_iso: str
    motor_processamento: MotorProcessamento
    motor_machine_learning: MotorMachineLearning
    artefatos_bronze: tuple[ArtefatoBronzeGravado, ...]
    chave_manifesto: str
    chave_dicionario: str
    chave_qualidade: str
    resumo_qualidade: dict[str, int]

