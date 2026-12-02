"""Análise qualitativa de perfis de clusters e projeção 2D isolada para visualização."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.decomposition import PCA

MatrizFloat = NDArray[np.float64]


def classificar_perfil_qualitativo(
    cluster_id: int,
    mediana_log_views: float,
    mediana_engagement: float,
    mediana_global_log_views: float,
    mediana_global_engagement: float,
) -> str:
    """Atribui descrição interpretativa sem confundir ID nominal com ranking."""
    if cluster_id == -1:
        return "Ruído / Atípicos (DBSCAN)"
    alto_alcance = mediana_log_views >= mediana_global_log_views
    alto_eng = mediana_engagement >= mediana_global_engagement
    if alto_alcance and alto_eng:
        return "Alto Alcance e Alto Engajamento"
    if alto_alcance and not alto_eng:
        return "Alto Alcance e Engajamento Moderado/Baixo"
    if not alto_alcance and alto_eng:
        return "Nicho (Menor Alcance e Alto Engajamento)"
    return "Baixo Alcance e Baixo Engajamento"


def construir_perfis_clusters(
    df_base: pd.DataFrame,
    rotulos: NDArray[np.int64],
    experimento: str,
    algoritmo: str,
    escalonador: str,
) -> pd.DataFrame:
    """Agrega estatísticas interpretáveis por cluster usando groupby().agg() vetorizado."""
    total_registros = len(df_base)
    mediana_global_lv = float(df_base["log_views"].astype("float64").median())
    mediana_global_eng = float(df_base["engagement_rate"].astype("float64").median())

    df_com_cluster = df_base.assign(cluster_id=rotulos)
    agrupado = (
        df_com_cluster.groupby("cluster_id", as_index=False)
        .agg(
            qtd_videos=("video_id", "count"),
            mediana_views=("view_count", "median"),
            media_views=("view_count", "mean"),
            mediana_likes=("like_count", "median"),
            mediana_comments=("comment_count", "median"),
            mediana_log_views=("log_views", "median"),
            mediana_engagement_rate=("engagement_rate", "median"),
            media_engagement_rate=("engagement_rate", "mean"),
            mediana_idade_dias=("video_age_days", "median"),
        )
        .sort_values(by="cluster_id", kind="mergesort")
        .reset_index(drop=True)
    )

    descricoes = [
        classificar_perfil_qualitativo(
            cluster_id=int(cid),
            mediana_log_views=float(mlv),
            mediana_engagement=float(meng) if pd.notna(meng) else 0.0,
            mediana_global_log_views=mediana_global_lv,
            mediana_global_engagement=mediana_global_eng,
        )
        for cid, mlv, meng in zip(
            agrupado["cluster_id"],
            agrupado["mediana_log_views"],
            agrupado["mediana_engagement_rate"],
            strict=True,
        )
    ]

    return agrupado.assign(
        experimento=experimento,
        algoritmo=algoritmo,
        escalonador=escalonador,
        percentual_videos=(agrupado["qtd_videos"] / max(total_registros, 1) * 100.0).round(2),
        perfil_qualitativo=descricoes,
    )


def gerar_projecao_visualizacao_2d(
    df_ids: pd.DataFrame,
    matriz_espaco_comum: MatrizFloat,
    semente: int = 42,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Gera projeção PCA 2D isolada (finalidade=visualizacao) sem alterar matriz de treino."""
    n_comp = min(2, matriz_espaco_comum.shape[1])
    pca = PCA(n_components=n_comp, random_state=semente)
    coords = np.asarray(pca.fit_transform(matriz_espaco_comum), dtype=np.float64)
    variancias = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)

    pc1 = coords[:, 0]
    pc2 = coords[:, 1] if n_comp >= 2 else np.zeros(coords.shape[0], dtype=np.float64)
    df_proj = df_ids[["video_id", "channel_id", "collected_at"]].assign(
        pc1=pc1,
        pc2=pc2,
        finalidade="visualizacao",
    )
    resumo_var = {
        "variancia_explicada_pc1": round(float(variancias[0]), 6),
        "variancia_explicada_pc2": round(float(variancias[1]), 6) if len(variancias) >= 2 else 0.0,
        "variancia_explicada_total": round(float(np.sum(variancias)), 6),
    }
    return df_proj, resumo_var

