"""Implementação nativa vetorizada em Pandas para preparação determinística (Etapa 03)."""

import io
from typing import final, override

import numpy as np
import pandas as pd

from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    CompressaoParquet,
    ConfiguracaoProcessamento,
    MotorProcessamento,
)
from projeto_agrupamento.preparacao_dados.contratos_silver import (
    COLUNAS_CANAIS_SILVER,
    COLUNAS_PLAYLISTS_SILVER,
    COLUNAS_VIDEOS_SILVER,
    DadosPreparadosBytes,
    MotorPreparacao,
)

_MAPA_TIPOS_PANDAS: dict[str, str] = {
    "int64": "int64",
    "float64": "float64",
    "string": "string",
    "bool": "bool",
}


def _serializar_parquet_pandas(df: pd.DataFrame, compressao: CompressaoParquet) -> bytes:
    buffer = io.BytesIO()
    comp_param: str | None = None if compressao == "none" else compressao
    df.to_parquet(buffer, index=False, compression=comp_param)
    return buffer.getvalue()


@final
class MotorPandas(MotorPreparacao):
    """Executa limpeza determinística e join sem vazamento temporal usando Pandas vetorizado."""

    @property
    @override
    def nome_motor(self) -> MotorProcessamento:
        return "pandas"

    @override
    def preparar_dados(
        self,
        registros_videos: list[dict[str, object]],
        registros_canais: list[dict[str, object]],
        registros_playlists: list[dict[str, object]],
        configuracao: ConfiguracaoProcessamento,
    ) -> DadosPreparadosBytes:
        limpeza = configuracao.pre_processamento.limpeza
        df_videos = pd.DataFrame(registros_videos, columns=list(COLUNAS_VIDEOS_SILVER))
        df_canais = pd.DataFrame(registros_canais, columns=list(COLUNAS_CANAIS_SILVER))
        df_playlists = pd.DataFrame(registros_playlists, columns=list(COLUNAS_PLAYLISTS_SILVER))

        total_videos_brutos = int(len(df_videos))

        # 1. Normalização de timestamps UTC (precisão comum de microssegundos)
        df_videos = df_videos.assign(
            published_at=pd.to_datetime(
                df_videos["published_at"], utc=True, format="ISO8601"
            ).astype("datetime64[us, UTC]"),
            collected_at=pd.to_datetime(
                df_videos["collected_at"], utc=True, format="ISO8601"
            ).astype("datetime64[us, UTC]"),
        )
        df_canais = df_canais.assign(
            published_at=pd.to_datetime(
                df_canais["published_at"], utc=True, format="ISO8601"
            ).astype("datetime64[us, UTC]"),
            collected_at=pd.to_datetime(
                df_canais["collected_at"], utc=True, format="ISO8601"
            ).astype("datetime64[us, UTC]"),
        )
        df_playlists = df_playlists.assign(
            collected_at=pd.to_datetime(
                df_playlists["collected_at"], utc=True, format="ISO8601"
            ).astype("datetime64[us, UTC]"),
        )

        # 2. Deduplicação determinística por chave configurada
        if limpeza.duplicidades.habilitado:
            chaves_dup = list(limpeza.duplicidades.chaves)
            df_videos = df_videos.drop_duplicates(
                subset=chaves_dup,
                keep=limpeza.duplicidades.manter,
            )
            df_canais = df_canais.drop_duplicates(
                subset=["channel_id", "collected_at"],
                keep=limpeza.duplicidades.manter,
            )
            df_playlists = df_playlists.drop_duplicates(
                subset=["playlist_id", "collected_at"],
                keep=limpeza.duplicidades.manter,
            )

        duplicatas_removidas = total_videos_brutos - int(len(df_videos))

        # 3. Conversão explícita de tipos preservando nulos (nunca preencher nulo com zero)
        if limpeza.conversao_tipos.habilitado:
            df_videos = self._aplicar_conversao_tipos(df_videos, limpeza.conversao_tipos.colunas)
        df_videos = df_videos.assign(
            duration_seconds=df_videos["duration_seconds"].astype("Int64"),
            is_live=df_videos["is_live"].astype("bool"),
            is_short_confirmed=df_videos["is_short_confirmed"].astype("bool"),
        )
        df_canais = df_canais.assign(
            subscriber_count=df_canais["subscriber_count"].astype("Int64"),
            video_count=df_canais["video_count"].astype("Int64"),
            view_count=df_canais["view_count"].astype("Int64"),
        )
        df_playlists = df_playlists.assign(
            item_count=df_playlists["item_count"].astype("Int64"),
        )

        # 4. Remoção de ausentes (somente quando habilitado no YAML)
        if limpeza.ausentes.habilitado and limpeza.ausentes.colunas:
            df_videos = df_videos.dropna(subset=list(limpeza.ausentes.colunas))

        # 5. Rejeição determinística de inválidos e exclusões de escopo (preservando outliers)
        if limpeza.invalidos.habilitado:
            df_videos_validos, df_rejeitados = self._separar_validos_e_rejeitados(
                df_videos=df_videos,
                df_canais=df_canais,
            )
        else:
            df_videos_validos = df_videos.copy()
            df_rejeitados = pd.DataFrame(
                columns=[*COLUNAS_VIDEOS_SILVER, "motivo_rejeicao"]
            )

        # 6. Conversão final de tipos sem nulos quando possível (mantendo Int64 se houver nulos)
        if limpeza.conversao_tipos.habilitado:
            df_videos_validos = self._aplicar_conversao_tipos(
                df_videos_validos,
                limpeza.conversao_tipos.colunas,
            )

        # 7. Integração video_channel sem vazamento temporal (join por channel_id + collected_at)
        df_canais_join = df_canais.rename(
            columns={
                "title": "channel_title",
                "country": "channel_country",
                "default_language": "channel_default_language",
                "published_at": "channel_published_at",
                "video_count": "channel_video_count",
                "view_count": "channel_view_count",
            }
        )[
            [
                "channel_id",
                "collected_at",
                "channel_title",
                "channel_country",
                "channel_default_language",
                "channel_published_at",
                "subscriber_count",
                "channel_video_count",
                "channel_view_count",
            ]
        ]

        df_integrado = df_videos_validos.merge(
            df_canais_join,
            on=["channel_id", "collected_at"],
            how="inner",
            validate="many_to_one",
        )

        # Ordenação determinística para idempotência e paridade com Polars
        df_videos_validos = df_videos_validos.sort_values(
            by=["video_id", "collected_at"], kind="mergesort"
        ).reset_index(drop=True)
        df_canais = df_canais.sort_values(
            by=["channel_id", "collected_at"], kind="mergesort"
        ).reset_index(drop=True)
        df_playlists = df_playlists.sort_values(
            by=["playlist_id", "collected_at"], kind="mergesort"
        ).reset_index(drop=True)
        df_integrado = df_integrado.sort_values(
            by=["video_id", "collected_at"], kind="mergesort"
        ).reset_index(drop=True)
        df_rejeitados = df_rejeitados.sort_values(
            by=["video_id", "collected_at"], kind="mergesort"
        ).reset_index(drop=True)

        contagens_motivos_raw = df_rejeitados["motivo_rejeicao"].value_counts().to_dict()
        motivos_rejeicao: dict[str, int] = {
            str(chave): int(valor) for chave, valor in sorted(contagens_motivos_raw.items())
        }
        nulos_integrado: dict[str, int] = {
            str(coluna): int(df_integrado[coluna].isna().sum())
            for coluna in df_integrado.columns
        }

        compressao = configuracao.compressao_pandas
        return DadosPreparadosBytes(
            motor="pandas",
            videos_parquet=_serializar_parquet_pandas(df_videos_validos, compressao),
            canais_parquet=_serializar_parquet_pandas(df_canais, compressao),
            playlists_parquet=_serializar_parquet_pandas(df_playlists, compressao),
            integrado_parquet=_serializar_parquet_pandas(df_integrado, compressao),
            rejeitados_parquet=_serializar_parquet_pandas(df_rejeitados, compressao),
            contagens={
                "videos_brutos": total_videos_brutos,
                "duplicatas_removidas": duplicatas_removidas,
                "videos_validos": int(len(df_videos_validos)),
                "videos_rejeitados": int(len(df_rejeitados)),
                "canais_normalizados": int(len(df_canais)),
                "playlists_normalizadas": int(len(df_playlists)),
                "integrado_video_channel": int(len(df_integrado)),
            },
            motivos_rejeicao=motivos_rejeicao,
            nulos_por_coluna_integrado=nulos_integrado,
        )

    @staticmethod
    def _aplicar_conversao_tipos(
        df: pd.DataFrame,
        colunas_tipos: dict[str, str],
    ) -> pd.DataFrame:
        atribuicoes: dict[str, pd.Series] = {}
        for coluna, tipo_destino in colunas_tipos.items():
            if coluna not in df.columns:
                continue
            tipo_oficial = _MAPA_TIPOS_PANDAS.get(tipo_destino, tipo_destino)
            if tipo_oficial == "int64":
                if bool(df[coluna].isna().any()):
                    atribuicoes[coluna] = df[coluna].astype("Int64")
                else:
                    atribuicoes[coluna] = df[coluna].astype("int64")
            else:
                atribuicoes[coluna] = df[coluna].astype(tipo_oficial)
        return df.assign(**atribuicoes) if atribuicoes else df

    @staticmethod
    def _separar_validos_e_rejeitados(
        df_videos: pd.DataFrame,
        df_canais: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        chaves_canais = df_canais[["channel_id", "collected_at"]].drop_duplicates()
        verificacao_canal = df_videos[["channel_id", "collected_at"]].merge(
            chaves_canais.assign(_canal_existe=True),
            on=["channel_id", "collected_at"],
            how="left",
        )
        canal_inexistente = verificacao_canal["_canal_existe"].isna().to_numpy()

        cond_live = df_videos["is_live"].fillna(False).to_numpy(dtype=bool)
        cond_short = df_videos["is_short_confirmed"].fillna(False).to_numpy(dtype=bool)
        cond_negativo = (
            (df_videos["view_count"] < 0).fillna(False).to_numpy(dtype=bool)
            | (df_videos["like_count"] < 0).fillna(False).to_numpy(dtype=bool)
            | (df_videos["comment_count"] < 0).fillna(False).to_numpy(dtype=bool)
        )
        cond_duracao = (df_videos["duration_seconds"] < 0).fillna(False).to_numpy(dtype=bool)
        cond_idade_negativa = (
            (df_videos["collected_at"] < df_videos["published_at"]).fillna(False).to_numpy(dtype=bool)
        )

        motivos = np.select(
            condlist=[
                cond_live,
                cond_short,
                cond_negativo,
                cond_duracao,
                cond_idade_negativa,
                canal_inexistente,
            ],
            choicelist=[
                "live_confirmada",
                "short_confirmado",
                "contagem_negativa",
                "duracao_invalida",
                "idade_negativa",
                "canal_inexistente",
            ],
            default="",
        )
        mascara_rejeitado = motivos != ""
        df_rejeitados = df_videos.loc[mascara_rejeitado].assign(
            motivo_rejeicao=motivos[mascara_rejeitado]
        )
        df_validos = df_videos.loc[~mascara_rejeitado].copy()
        return df_validos, df_rejeitados

