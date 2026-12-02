"""Implementação nativa/lazy em Polars para preparação determinística (Etapa 03)."""

import io
from typing import Literal, final, override

import polars as pl

from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    CompressaoParquet,
    ConfiguracaoProcessamento,
    MotorProcessamento,
)
from projeto_agrupamento.preparacao_dados.contratos_silver import (
    DadosPreparadosBytes,
    MotorPreparacao,
)

_SCHEMA_VIDEOS_POLARS: dict[str, pl.DataType] = {
    "video_id": pl.String(),
    "channel_id": pl.String(),
    "title": pl.String(),
    "category_id": pl.String(),
    "published_at": pl.String(),
    "collected_at": pl.String(),
    "duration_seconds": pl.Int64(),
    "view_count": pl.Int64(),
    "like_count": pl.Int64(),
    "comment_count": pl.Int64(),
    "is_live": pl.Boolean(),
    "is_short_confirmed": pl.Boolean(),
    "content_type_confidence": pl.String(),
    "source": pl.String(),
}

_SCHEMA_CANAIS_POLARS: dict[str, pl.DataType] = {
    "channel_id": pl.String(),
    "title": pl.String(),
    "country": pl.String(),
    "default_language": pl.String(),
    "published_at": pl.String(),
    "uploads_playlist_id": pl.String(),
    "subscriber_count": pl.Int64(),
    "video_count": pl.Int64(),
    "view_count": pl.Int64(),
    "source": pl.String(),
    "collected_at": pl.String(),
}

_SCHEMA_PLAYLISTS_POLARS: dict[str, pl.DataType] = {
    "playlist_id": pl.String(),
    "channel_id": pl.String(),
    "title": pl.String(),
    "item_count": pl.Int64(),
    "source": pl.String(),
    "collected_at": pl.String(),
}

_MAPA_TIPOS_POLARS: dict[str, pl.DataType] = {
    "int64": pl.Int64(),
    "float64": pl.Float64(),
    "string": pl.String(),
    "bool": pl.Boolean(),
}


def _serializar_parquet_polars(df: pl.DataFrame, compressao: CompressaoParquet) -> bytes:
    buffer = io.BytesIO()
    comp_polars: Literal["uncompressed", "snappy", "gzip", "zstd"] = (
        "uncompressed" if compressao == "none" else compressao
    )
    df.write_parquet(buffer, compression=comp_polars)
    return buffer.getvalue()


@final
class MotorPolars(MotorPreparacao):
    """Executa limpeza determinística e join sem vazamento temporal com Polars LazyFrame."""

    @property
    @override
    def nome_motor(self) -> MotorProcessamento:
        return "polars"

    @override
    def preparar_dados(
        self,
        registros_videos: list[dict[str, object]],
        registros_canais: list[dict[str, object]],
        registros_playlists: list[dict[str, object]],
        configuracao: ConfiguracaoProcessamento,
    ) -> DadosPreparadosBytes:
        limpeza = configuracao.pre_processamento.limpeza
        total_videos_brutos = len(registros_videos)

        lf_videos = pl.DataFrame(registros_videos, schema=_SCHEMA_VIDEOS_POLARS).lazy()
        lf_canais = pl.DataFrame(registros_canais, schema=_SCHEMA_CANAIS_POLARS).lazy()
        lf_playlists = pl.DataFrame(registros_playlists, schema=_SCHEMA_PLAYLISTS_POLARS).lazy()

        # 1. Normalização de timestamps UTC com precisão comum de microssegundos (us)
        lf_videos = lf_videos.with_columns(
            pl.col("published_at").str.to_datetime(time_zone="UTC", time_unit="us"),
            pl.col("collected_at").str.to_datetime(time_zone="UTC", time_unit="us"),
        )
        lf_canais = lf_canais.with_columns(
            pl.col("published_at").str.to_datetime(time_zone="UTC", time_unit="us"),
            pl.col("collected_at").str.to_datetime(time_zone="UTC", time_unit="us"),
        )
        lf_playlists = lf_playlists.with_columns(
            pl.col("collected_at").str.to_datetime(time_zone="UTC", time_unit="us"),
        )

        # 2. Deduplicação determinística por chave configurada
        if limpeza.duplicidades.habilitado:
            chaves_dup = list(limpeza.duplicidades.chaves)
            keep_estrategia = limpeza.duplicidades.manter
            lf_videos = lf_videos.unique(
                subset=chaves_dup,
                keep=keep_estrategia,
                maintain_order=True,
            )
            lf_canais = lf_canais.unique(
                subset=["channel_id", "collected_at"],
                keep=keep_estrategia,
                maintain_order=True,
            )
            lf_playlists = lf_playlists.unique(
                subset=["playlist_id", "collected_at"],
                keep=keep_estrategia,
                maintain_order=True,
            )

        # 3. Conversão explícita de tipos (preservando nulos nativamente)
        if limpeza.conversao_tipos.habilitado:
            expressoes_cast = [
                pl.col(coluna).cast(_MAPA_TIPOS_POLARS[tipo_str])
                for coluna, tipo_str in limpeza.conversao_tipos.colunas.items()
                if tipo_str in _MAPA_TIPOS_POLARS
            ]
            if expressoes_cast:
                lf_videos = lf_videos.with_columns(expressoes_cast)

        df_videos_pos_dup = lf_videos.collect()
        duplicatas_removidas = total_videos_brutos - df_videos_pos_dup.height

        # 4. Remoção de ausentes (somente quando habilitado no YAML)
        if limpeza.ausentes.habilitado and limpeza.ausentes.colunas:
            df_videos_pos_dup = df_videos_pos_dup.drop_nulls(subset=list(limpeza.ausentes.colunas))

        # Materializa tabelas normalizadas base para contagem exata e separação de rejeitados
        df_canais = lf_canais.sort(["channel_id", "collected_at"]).collect()
        df_playlists = lf_playlists.sort(["playlist_id", "collected_at"]).collect()

        # 5. Rejeição determinística de inválidos e exclusões de escopo (preservando outliers)
        if limpeza.invalidos.habilitado:
            chaves_canais = df_canais.select(["channel_id", "collected_at"]).unique().with_columns(
                pl.lit(True).alias("_canal_existe")
            )
            lf_marcado = (
                df_videos_pos_dup.lazy()
                .join(chaves_canais.lazy(), on=["channel_id", "collected_at"], how="left")
                .with_columns(
                    pl.when(pl.col("is_live").fill_null(False))
                    .then(pl.lit("live_confirmada"))
                    .when(pl.col("is_short_confirmed").fill_null(False))
                    .then(pl.lit("short_confirmado"))
                    .when(
                        (pl.col("view_count") < 0).fill_null(False)
                        | (pl.col("like_count") < 0).fill_null(False)
                        | (pl.col("comment_count") < 0).fill_null(False)
                    )
                    .then(pl.lit("contagem_negativa"))
                    .when((pl.col("duration_seconds") < 0).fill_null(False))
                    .then(pl.lit("duracao_invalida"))
                    .when((pl.col("collected_at") < pl.col("published_at")).fill_null(False))
                    .then(pl.lit("idade_negativa"))
                    .when(pl.col("_canal_existe").is_null())
                    .then(pl.lit("canal_inexistente"))
                    .otherwise(pl.lit(""))
                    .alias("motivo_rejeicao")
                )
                .drop("_canal_existe")
            )
            df_marcado = lf_marcado.collect()
            df_rejeitados = df_marcado.filter(pl.col("motivo_rejeicao") != "").sort(
                ["video_id", "collected_at"]
            )
            df_videos_validos = (
                df_marcado.filter(pl.col("motivo_rejeicao") == "")
                .drop("motivo_rejeicao")
                .sort(["video_id", "collected_at"])
            )
        else:
            df_videos_validos = df_videos_pos_dup.sort(["video_id", "collected_at"])
            df_rejeitados = df_videos_validos.head(0).with_columns(
                pl.lit("", dtype=pl.String()).alias("motivo_rejeicao")
            )

        # 6. Integração video_channel sem vazamento temporal (join por channel_id + collected_at)
        df_canais_join = df_canais.select(
            [
                pl.col("channel_id"),
                pl.col("collected_at"),
                pl.col("title").alias("channel_title"),
                pl.col("country").alias("channel_country"),
                pl.col("default_language").alias("channel_default_language"),
                pl.col("published_at").alias("channel_published_at"),
                pl.col("subscriber_count"),
                pl.col("video_count").alias("channel_video_count"),
                pl.col("view_count").alias("channel_view_count"),
            ]
        )
        df_integrado = (
            df_videos_validos.lazy()
            .join(df_canais_join.lazy(), on=["channel_id", "collected_at"], how="inner")
            .sort(["video_id", "collected_at"])
            .collect()
        )

        motivos_rejeicao: dict[str, int] = {}
        if df_rejeitados.height > 0:
            contagem_df = (
                df_rejeitados.group_by("motivo_rejeicao")
                .len()
                .sort("motivo_rejeicao")
            )
            for linha in contagem_df.iter_rows(named=True):
                motivos_rejeicao[str(linha["motivo_rejeicao"])] = int(linha["len"])

        nulos_integrado: dict[str, int] = {
            coluna: int(df_integrado[coluna].null_count()) for coluna in df_integrado.columns
        }

        compressao = configuracao.compressao_polars
        return DadosPreparadosBytes(
            motor="polars",
            videos_parquet=_serializar_parquet_polars(df_videos_validos, compressao),
            canais_parquet=_serializar_parquet_polars(df_canais, compressao),
            playlists_parquet=_serializar_parquet_polars(df_playlists, compressao),
            integrado_parquet=_serializar_parquet_polars(df_integrado, compressao),
            rejeitados_parquet=_serializar_parquet_polars(df_rejeitados, compressao),
            contagens={
                "videos_brutos": total_videos_brutos,
                "duplicatas_removidas": duplicatas_removidas,
                "videos_validos": df_videos_validos.height,
                "videos_rejeitados": df_rejeitados.height,
                "canais_normalizados": df_canais.height,
                "playlists_normalizadas": df_playlists.height,
                "integrado_video_channel": df_integrado.height,
            },
            motivos_rejeicao=motivos_rejeicao,
            nulos_por_coluna_integrado=nulos_integrado,
        )
