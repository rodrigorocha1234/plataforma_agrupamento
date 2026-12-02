"""Testes unitários da Etapa 06: casos degenerados nulos, cotovelo, estabilidade ARI e perfis."""

import numpy as np
import pandas as pd
import pytest

from projeto_agrupamento.avaliacao_modelos.analisador_perfis import (
    construir_perfis_clusters,
    gerar_projecao_visualizacao_2d,
)
from projeto_agrupamento.avaliacao_modelos.metricas_agrupamento import (
    TRATAMENTO_RUIDO_OFICIAL,
    avaliar_estabilidade_ari,
    calcular_curva_cotovelo,
    calcular_metricas_com_degenerados,
)
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import AlgoritmoAgrupamento


def test_casos_degenerados_retornam_none_nunca_zero() -> None:
    """Partição com 1 cluster ou tudo ruído (-1) deve retornar None nas métricas internas."""
    matriz = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float64)

    res_unico = calcular_metricas_com_degenerados(
        matriz, np.array([0, 0, 0, 0], dtype=np.int64)
    )
    assert res_unico.n_clusters_validos == 1
    assert res_unico.silhouette_score is None
    assert res_unico.davies_bouldin_index is None
    assert res_unico.calinski_harabasz_index is None
    assert res_unico.inercia is None
    assert res_unico.tratamento_ruido == TRATAMENTO_RUIDO_OFICIAL

    res_ruido = calcular_metricas_com_degenerados(
        matriz, np.array([-1, -1, -1, -1], dtype=np.int64)
    )
    assert res_ruido.n_clusters_validos == 0
    assert res_ruido.qtd_ruido == 4
    assert res_ruido.proporcao_ruido == 1.0
    assert res_ruido.silhouette_score is None
    assert res_ruido.davies_bouldin_index is None
    assert res_ruido.calinski_harabasz_index is None


@pytest.mark.parametrize(
    ("algoritmo", "params"),
    [
        ("kmeans", {"n_clusters": 3, "random_state": 42, "n_init": 10}),
        ("dbscan", {"eps": 0.8, "min_samples": 3}),
        ("hierarchical", {"n_clusters": 3, "linkage": "ward"}),
    ],
)
def test_estabilidade_ari_reproduzivel_todos_algoritmos(
    algoritmo: AlgoritmoAgrupamento,
    params: dict[str, int | float | str | bool],
) -> None:
    """Estabilidade ARI por reamostragem é reproduzível para KMeans, DBSCAN e Hierárquico."""
    rng = np.random.default_rng(42)
    x = np.vstack(
        [
            rng.normal((0.0, 0.0), 0.2, (30, 2)),
            rng.normal((4.0, 0.0), 0.2, (30, 2)),
            rng.normal((2.0, 4.0), 0.2, (30, 2)),
        ]
    ).astype(np.float64)
    rotulos_ref = np.repeat(np.array([0, 1, 2], dtype=np.int64), 30)

    res_a = avaliar_estabilidade_ari(algoritmo, params, x, rotulos_ref, n_reamostragens=4, semente=42)
    res_b = avaliar_estabilidade_ari(algoritmo, params, x, rotulos_ref, n_reamostragens=4, semente=42)

    assert res_a == res_b
    assert res_a.ari_medio is not None
    assert res_a.ari_medio > 0.8


def test_curva_cotovelo_perfis_e_projecao_visualizacao() -> None:
    """Valida curva do cotovelo, perfis com ruído separado e projeção 2D de visualização."""
    rng = np.random.default_rng(42)
    x = np.vstack(
        [rng.normal((0.0, 0.0), 0.3, (25, 2)), rng.normal((5.0, 5.0), 0.3, (25, 2))]
    ).astype(np.float64)
    curva = calcular_curva_cotovelo(x, valores_k=(2, 3, 4), semente=42)
    assert len(curva) == 3
    assert curva[0].inercia >= curva[1].inercia >= curva[2].inercia

    df_base = pd.DataFrame(
        {
            "video_id": [f"V{i}" for i in range(6)],
            "channel_id": ["C1"] * 6,
            "collected_at": ["2026-12-01T21:30:00Z"] * 6,
            "view_count": [100, 200, 50000, 60000, 100000, 50],
            "like_count": [10, 20, 4000, 5000, 100, 1],
            "comment_count": [1, 2, 300, 400, 10, 0],
            "log_views": np.log1p([100, 200, 50000, 60000, 100000, 50]),
            "engagement_rate": [0.11, 0.11, 0.086, 0.09, 0.001, 0.02],
            "video_age_days": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )
    rotulos = np.array([0, 0, 1, 1, 2, -1], dtype=np.int64)
    perfis = construir_perfis_clusters(df_base, rotulos, "exp_teste", "dbscan", "StandardScaler")
    assert set(perfis["cluster_id"]) == {-1, 0, 1, 2}
    linha_ruido = perfis.loc[perfis["cluster_id"] == -1].iloc[0]
    assert "Ruído" in str(linha_ruido["perfil_qualitativo"])

    df_proj, var_pca = gerar_projecao_visualizacao_2d(
        df_base,
        df_base[["log_views", "engagement_rate"]].to_numpy(dtype=np.float64),
        semente=42,
    )
    assert list(df_proj["finalidade"].unique()) == ["visualizacao"]
    assert np.isclose(var_pca["variancia_explicada_total"], 1.0, atol=1e-4)

