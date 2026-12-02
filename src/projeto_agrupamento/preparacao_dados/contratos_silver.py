"""Contratos tipados da Etapa 03 (preparação determinística Silver em Pandas e Polars)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import final

from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    ConfiguracaoProcessamento,
    MotorProcessamento,
    OrigemDados,
)

COLUNAS_VIDEOS_SILVER: tuple[str, ...] = (
    "video_id",
    "channel_id",
    "title",
    "category_id",
    "published_at",
    "collected_at",
    "duration_seconds",
    "view_count",
    "like_count",
    "comment_count",
    "is_live",
    "is_short_confirmed",
    "content_type_confidence",
    "source",
)

COLUNAS_CANAIS_SILVER: tuple[str, ...] = (
    "channel_id",
    "title",
    "country",
    "default_language",
    "published_at",
    "uploads_playlist_id",
    "subscriber_count",
    "video_count",
    "view_count",
    "source",
    "collected_at",
)

COLUNAS_PLAYLISTS_SILVER: tuple[str, ...] = (
    "playlist_id",
    "channel_id",
    "title",
    "item_count",
    "source",
    "collected_at",
)


@final
@dataclass(frozen=True)
class DadosPreparadosBytes:
    """Buffers Parquet em memória e métricas produzidos por um motor tabular."""

    motor: MotorProcessamento
    videos_parquet: bytes
    canais_parquet: bytes
    playlists_parquet: bytes
    integrado_parquet: bytes
    rejeitados_parquet: bytes
    contagens: dict[str, int]
    motivos_rejeicao: dict[str, int]
    nulos_por_coluna_integrado: dict[str, int]


@final
@dataclass(frozen=True)
class ArtefatoSilverGravado:
    """Metadados de integridade de um artefato Parquet persistido na camada Silver."""

    nome_tabela: str
    bucket: str
    chave: str
    quantidade_registros: int
    tamanho_bytes: int
    sha256: str

    def para_dicionario(self) -> dict[str, object]:
        """Serializa os metadados do artefato para JSON."""
        return {
            "nome_tabela": self.nome_tabela,
            "bucket": self.bucket,
            "chave": self.chave,
            "quantidade_registros": self.quantidade_registros,
            "tamanho_bytes": self.tamanho_bytes,
            "sha256": self.sha256,
        }


@final
@dataclass(frozen=True)
class ResultadoPreparacaoSilver:
    """Resumo imutável da execução da Etapa 03 no RustFS."""

    run_id: str
    origem: OrigemDados
    motor_processamento: MotorProcessamento
    instante_utc_iso: str
    artefatos_silver: tuple[ArtefatoSilverGravado, ...]
    chave_manifesto: str
    chave_qualidade: str
    contagens: dict[str, int]
    motivos_rejeicao: dict[str, int]


class MotorPreparacao(ABC):
    """Interface abstrata para preparação determinística Silver (Pandas ou Polars)."""

    @property
    @abstractmethod
    def nome_motor(self) -> MotorProcessamento:
        """Identificador oficial do motor tabular."""
        ...

    @abstractmethod
    def preparar_dados(
        self,
        registros_videos: list[dict[str, object]],
        registros_canais: list[dict[str, object]],
        registros_playlists: list[dict[str, object]],
        configuracao: ConfiguracaoProcessamento,
    ) -> DadosPreparadosBytes:
        """Executa limpeza determinística, integração sem vazamento e serialização Parquet."""
        ...

