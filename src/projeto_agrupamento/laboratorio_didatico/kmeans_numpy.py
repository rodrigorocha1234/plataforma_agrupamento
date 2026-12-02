"""Implementação didática de K-Means em NumPy puro (isolada do pipeline produtivo)."""

from dataclasses import dataclass
from typing import final

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans

MatrizFloat = NDArray[np.float64]
VetorInt = NDArray[np.int64]


@final
@dataclass(frozen=True)
class ResultadoKmeansNumpy:
    """Resultado do ajuste pedagógico de K-Means em NumPy."""

    rotulos: VetorInt
    centroides: MatrizFloat
    inercia: float
    iteracoes_executadas: int
    convergiu: bool
    clusters_vazios_realocados: int


@final
@dataclass(frozen=True)
class ComparacaoKmeansDidatica:
    """Resumo comparativo entre K-Means manual em NumPy e sklearn.cluster.KMeans."""

    inercia_numpy: float
    inercia_sklearn: float
    diferenca_relativa_inercia: float
    iteracoes_numpy: int
    convergiu_numpy: bool


@final
class KmeansDidatico:
    """K-Means manual em NumPy com seed, convergência e tratamento de cluster vazio."""

    def __init__(
        self,
        n_clusters: int,
        max_iteracoes: int = 300,
        tolerancia: float = 1e-4,
        semente: int = 42,
    ) -> None:
        if n_clusters <= 0:
            raise ValueError("n_clusters deve ser positivo.")
        if max_iteracoes <= 0:
            raise ValueError("max_iteracoes deve ser positivo.")
        if tolerancia < 0.0:
            raise ValueError("tolerancia não pode ser negativa.")
        self._n_clusters = n_clusters
        self._max_iteracoes = max_iteracoes
        self._tolerancia = tolerancia
        self._semente = semente
        self._centroides: MatrizFloat | None = None

    @property
    def centroides(self) -> MatrizFloat:
        """Retorna os centroides ajustados após chamada a ajustar_e_rotular."""
        if self._centroides is None:
            raise RuntimeError("O modelo didático ainda não foi ajustado.")
        return self._centroides

    def ajustar_e_rotular(self, matriz_x: MatrizFloat) -> ResultadoKmeansNumpy:
        """Executa inicialização, atribuição, atualização, cluster vazio e convergência."""
        if matriz_x.ndim != 2 or matriz_x.shape[0] < self._n_clusters:
            raise ValueError(
                "A matriz deve ser 2D com quantidade de amostras >= n_clusters."
            )
        rng = np.random.default_rng(self._semente)
        indices_iniciais = rng.choice(matriz_x.shape[0], size=self._n_clusters, replace=False)
        centroides: MatrizFloat = matriz_x[indices_iniciais].astype(np.float64, copy=True)

        convergiu = False
        realocacoes_vazios = 0
        rotulos: VetorInt = np.zeros(matriz_x.shape[0], dtype=np.int64)
        iteracao_atual = 0

        for iteracao in range(1, self._max_iteracoes + 1):
            iteracao_atual = iteracao
            distancias_quad = self._calcular_distancias_quadradas(matriz_x, centroides)
            rotulos = np.argmin(distancias_quad, axis=1).astype(np.int64)

            novos_centroides: MatrizFloat = np.empty_like(centroides)
            for idx_cluster in range(self._n_clusters):
                mascara = rotulos == idx_cluster
                if bool(np.any(mascara)):
                    novos_centroides[idx_cluster] = np.mean(matriz_x[mascara], axis=0)
                else:
                    # Tratamento explícito de cluster vazio: escolhe ponto mais distante do seu centroide
                    dist_min_atual = distancias_quad[np.arange(matriz_x.shape[0]), rotulos]
                    ponto_mais_distante = int(np.argmax(dist_min_atual))
                    novos_centroides[idx_cluster] = matriz_x[ponto_mais_distante]
                    realocacoes_vazios += 1

            deslocamento = float(np.max(np.linalg.norm(novos_centroides - centroides, axis=1)))
            centroides = novos_centroides
            if deslocamento <= self._tolerancia:
                convergiu = True
                break

        dist_finais = self._calcular_distancias_quadradas(matriz_x, centroides)
        rotulos = np.argmin(dist_finais, axis=1).astype(np.int64)
        inercia = float(np.sum(dist_finais[np.arange(matriz_x.shape[0]), rotulos]))
        self._centroides = centroides

        return ResultadoKmeansNumpy(
            rotulos=rotulos,
            centroides=centroides,
            inercia=inercia,
            iteracoes_executadas=iteracao_atual,
            convergiu=convergiu,
            clusters_vazios_realocados=realocacoes_vazios,
        )

    def prever_rotulos(self, matriz_x: MatrizFloat) -> VetorInt:
        """Atribui novas amostras ao centroide mais próximo."""
        dist_quad = self._calcular_distancias_quadradas(matriz_x, self.centroides)
        return np.argmin(dist_quad, axis=1).astype(np.int64)

    @staticmethod
    def _calcular_distancias_quadradas(
        matriz_x: MatrizFloat,
        centroides: MatrizFloat,
    ) -> MatrizFloat:
        diferencas = matriz_x[:, np.newaxis, :] - centroides[np.newaxis, :, :]
        return np.sum(diferencas * diferencas, axis=2, dtype=np.float64)


def comparar_com_sklearn(
    matriz_x: MatrizFloat,
    n_clusters: int = 4,
    semente: int = 42,
) -> ComparacaoKmeansDidatica:
    """Compara o K-Means didático em NumPy com o KMeans nativo do scikit-learn."""
    res_np = KmeansDidatico(n_clusters=n_clusters, semente=semente).ajustar_e_rotular(matriz_x)
    modelo_sk = KMeans(n_clusters=n_clusters, random_state=semente, n_init=10)
    modelo_sk.fit(matriz_x)
    inercia_sk = float(modelo_sk.inertia_)
    diff_rel = abs(res_np.inercia - inercia_sk) / max(inercia_sk, 1e-12)
    return ComparacaoKmeansDidatica(
        inercia_numpy=res_np.inercia,
        inercia_sklearn=inercia_sk,
        diferenca_relativa_inercia=diff_rel,
        iteracoes_numpy=res_np.iteracoes_executadas,
        convergiu_numpy=res_np.convergiu,
    )

