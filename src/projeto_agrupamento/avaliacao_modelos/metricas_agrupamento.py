"""Métricas internas (com casos degenerados nulos), cotovelo e estabilidade ARI."""

import time
from dataclasses import dataclass
from typing import final

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from projeto_agrupamento.gestao_configuracao.contratos_configuracao import AlgoritmoAgrupamento

MatrizFloat = NDArray[np.float64]
VetorInt = NDArray[np.int64]

TRATAMENTO_RUIDO_OFICIAL = "excluidos_das_metricas_internas_e_reportados_separadamente"


@final
@dataclass(frozen=True)
class MetricasAvaliacao:
    """Métricas internas tipadas; métricas indefinidas permanecem None (nunca 0.0)."""

    n_clusters_validos: int
    qtd_amostras_validas: int
    qtd_ruido: int
    proporcao_ruido: float
    silhouette_score: float | None
    davies_bouldin_index: float | None
    calinski_harabasz_index: float | None
    inercia: float | None
    tratamento_ruido: str


@final
@dataclass(frozen=True)
class PontoCotovelo:
    """Um ponto da curva do método do cotovelo para K-Means."""

    k: int
    inercia: float
    silhouette_score: float | None
    davies_bouldin_index: float | None
    tempo_ms: float


@final
@dataclass(frozen=True)
class ResultadoEstabilidadeAri:
    """Resumo da estabilidade por reamostragem (ARI em amostras comparáveis)."""

    ari_medio: float | None
    ari_desvio_padrao: float | None
    ari_minimo: float | None
    n_reamostragens: int
    fracao_amostra: float


def calcular_metricas_com_degenerados(
    matriz_espaco_comum: MatrizFloat,
    rotulos: VetorInt,
    inercia: float | None = None,
) -> MetricasAvaliacao:
    """Calcula métricas no espaço comum declarado; retorna None se partição degenerada."""
    total = int(len(rotulos))
    mascara_validos = rotulos != -1
    qtd_validas = int(np.sum(mascara_validos))
    qtd_ruido = total - qtd_validas
    prop_ruido = float(qtd_ruido / total) if total > 0 else 0.0

    rotulos_val = rotulos[mascara_validos]
    n_clusters = int(len(np.unique(rotulos_val)))

    if n_clusters < 2 or qtd_validas <= n_clusters:
        return MetricasAvaliacao(
            n_clusters_validos=n_clusters,
            qtd_amostras_validas=qtd_validas,
            qtd_ruido=qtd_ruido,
            proporcao_ruido=round(prop_ruido, 6),
            silhouette_score=None,
            davies_bouldin_index=None,
            calinski_harabasz_index=None,
            inercia=round(inercia, 6) if inercia is not None else None,
            tratamento_ruido=TRATAMENTO_RUIDO_OFICIAL,
        )

    x_val = matriz_espaco_comum[mascara_validos]
    return MetricasAvaliacao(
        n_clusters_validos=n_clusters,
        qtd_amostras_validas=qtd_validas,
        qtd_ruido=qtd_ruido,
        proporcao_ruido=round(prop_ruido, 6),
        silhouette_score=round(float(silhouette_score(x_val, rotulos_val)), 6),
        davies_bouldin_index=round(float(davies_bouldin_score(x_val, rotulos_val)), 6),
        calinski_harabasz_index=round(float(calinski_harabasz_score(x_val, rotulos_val)), 6),
        inercia=round(inercia, 6) if inercia is not None else None,
        tratamento_ruido=TRATAMENTO_RUIDO_OFICIAL,
    )


def calcular_curva_cotovelo(
    matriz_espaco: MatrizFloat,
    valores_k: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8),
    semente: int = 42,
) -> tuple[PontoCotovelo, ...]:
    """Avalia inércia, Silhouette e Davies-Bouldin para múltiplos valores de k no K-Means."""
    pontos: list[PontoCotovelo] = []
    for k in valores_k:
        if k >= matriz_espaco.shape[0]:
            continue
        inicio = time.perf_counter()
        modelo = KMeans(n_clusters=k, random_state=semente, n_init=10)
        rotulos = np.asarray(modelo.fit_predict(matriz_espaco), dtype=np.int64)
        tempo_ms = (time.perf_counter() - inicio) * 1000.0
        metricas = calcular_metricas_com_degenerados(
            matriz_espaco,
            rotulos,
            inercia=float(modelo.inertia_),
        )
        pontos.append(
            PontoCotovelo(
                k=k,
                inercia=round(float(modelo.inertia_), 6),
                silhouette_score=metricas.silhouette_score,
                davies_bouldin_index=metricas.davies_bouldin_index,
                tempo_ms=round(tempo_ms, 3),
            )
        )
    return tuple(pontos)


def avaliar_estabilidade_ari(
    algoritmo: AlgoritmoAgrupamento,
    parametros: dict[str, int | float | str | bool],
    matriz_espaco: MatrizFloat,
    rotulos_referencia: VetorInt,
    n_reamostragens: int = 5,
    fracao_amostra: float = 0.85,
    semente: int = 42,
) -> ResultadoEstabilidadeAri:
    """Calcula estabilidade por ARI em subamostras comparáveis (inclusive transdutivos)."""
    n_total = matriz_espaco.shape[0]
    tamanho_sub = max(2, int(round(n_total * fracao_amostra)))
    rng = np.random.default_rng(semente)
    valores_ari: list[float] = []

    for idx in range(n_reamostragens):
        indices = np.sort(rng.choice(n_total, size=tamanho_sub, replace=False))
        x_sub = matriz_espaco[indices]
        rotulos_ref_sub = rotulos_referencia[indices]

        if algoritmo == "kmeans":
            params_km = dict(parametros)
            params_km["random_state"] = semente + idx + 1
            rotulos_sub = np.asarray(KMeans(**params_km).fit_predict(x_sub), dtype=np.int64)
        elif algoritmo == "dbscan":
            rotulos_sub = np.asarray(DBSCAN(**parametros).fit_predict(x_sub), dtype=np.int64)
        else:
            rotulos_sub = np.asarray(
                AgglomerativeClustering(**parametros).fit_predict(x_sub),
                dtype=np.int64,
            )

        valores_ari.append(float(adjusted_rand_score(rotulos_ref_sub, rotulos_sub)))

    if not valores_ari:
        return ResultadoEstabilidadeAri(
            ari_medio=None,
            ari_desvio_padrao=None,
            ari_minimo=None,
            n_reamostragens=0,
            fracao_amostra=fracao_amostra,
        )

    arr = np.asarray(valores_ari, dtype=np.float64)
    return ResultadoEstabilidadeAri(
        ari_medio=round(float(np.mean(arr)), 6),
        ari_desvio_padrao=round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 6),
        ari_minimo=round(float(np.min(arr)), 6),
        n_reamostragens=n_reamostragens,
        fracao_amostra=fracao_amostra,
    )

