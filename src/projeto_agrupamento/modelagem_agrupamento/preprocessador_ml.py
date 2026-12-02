"""Pré-processador ML configurável (sklearn Pipeline) sem data leakage e com PCA opcional."""

from typing import Literal, Self, final

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroConfiguracao
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    ConfiguracaoPreProcessamento,
    ConfiguracaoReducaoDimensional,
    TipoEscalonadorComparacao,
)

MatrizFloat = NDArray[np.float64]


@final
class RecortadorExtremos:
    """Aprende limites de clipping apenas no treino (fit) e reutiliza em transform."""

    def __init__(
        self,
        metodo: Literal["quantis", "iqr", "limites_fixos"] = "quantis",
        inferior: float = 0.01,
        superior: float = 0.99,
        fator_iqr: float = 1.5,
    ) -> None:
        self.metodo = metodo
        self.inferior = inferior
        self.superior = superior
        self.fator_iqr = fator_iqr
        self.limites_inferiores_: MatrizFloat | None = None
        self.limites_superiores_: MatrizFloat | None = None

    def fit(self, X: MatrizFloat, y: object = None) -> Self:
        """Aprende limites exclusivamente sobre a matriz de treino X."""
        _ = y
        matriz = np.asarray(X, dtype=np.float64)
        if self.metodo == "quantis":
            self.limites_inferiores_ = np.nanquantile(matriz, self.inferior, axis=0)
            self.limites_superiores_ = np.nanquantile(matriz, self.superior, axis=0)
        elif self.metodo == "iqr":
            q1 = np.nanquantile(matriz, 0.25, axis=0)
            q3 = np.nanquantile(matriz, 0.75, axis=0)
            iqr = q3 - q1
            self.limites_inferiores_ = q1 - self.fator_iqr * iqr
            self.limites_superiores_ = q3 + self.fator_iqr * iqr
        elif self.metodo == "limites_fixos":
            n_cols = matriz.shape[1]
            self.limites_inferiores_ = np.full(n_cols, self.inferior, dtype=np.float64)
            self.limites_superiores_ = np.full(n_cols, self.superior, dtype=np.float64)
        else:
            raise ErroConfiguracao(f"Método de extremos não suportado: '{self.metodo}'.")
        return self

    def transform(self, X: MatrizFloat) -> MatrizFloat:
        """Aplica clipping usando os limites aprendidos no treino."""
        if self.limites_inferiores_ is None or self.limites_superiores_ is None:
            raise RuntimeError("RecortadorExtremos precisa ser ajustado (fit) antes de transform.")
        matriz = np.asarray(X, dtype=np.float64)
        return np.clip(matriz, self.limites_inferiores_, self.limites_superiores_)

    def fit_transform(self, X: MatrizFloat, y: object = None) -> MatrizFloat:
        """Ajusta limites no treino e aplica clipping."""
        return self.fit(X, y).transform(X)


def _instanciar_escalonador(
    nome_classe: str,
    parametros: dict[str, str | int | float | bool],
) -> object:
    if nome_classe == "StandardScaler":
        return StandardScaler(**parametros)
    if nome_classe == "MinMaxScaler":
        return MinMaxScaler(**parametros)
    if nome_classe == "RobustScaler":
        return RobustScaler(**parametros)
    if nome_classe == "MaxAbsScaler":
        return MaxAbsScaler(**parametros)
    if nome_classe == "Normalizer":
        return Normalizer(**parametros)
    raise ErroConfiguracao(f"Escalonador sklearn não suportado: '{nome_classe}'.")


def _instanciar_redutor(config_reducao: ConfiguracaoReducaoDimensional) -> object:
    params = dict(config_reducao.parametros)
    if config_reducao.classe == "PCA":
        return PCA(**params)
    if config_reducao.classe == "TruncatedSVD":
        return TruncatedSVD(**params)
    raise ErroConfiguracao(
        f"Classe de redução dimensional não suportada: '{config_reducao.classe}'."
    )


def construir_pipeline_preprocessamento(
    config_pre: ConfiguracaoPreProcessamento,
    config_reducao: ConfiguracaoReducaoDimensional,
    escalonador_override: TipoEscalonadorComparacao | None = None,
) -> Pipeline:
    """Constrói Pipeline sklearn seguindo ordem do YAML e redução opcional V1.3."""
    tml = config_pre.transformacoes_ml
    passos: list[tuple[str, object]] = []

    if config_pre.habilitado:
        for etapa in tml.ordem:
            if etapa == "imputacao" and tml.imputacao.habilitado:
                params_imp = dict(tml.imputacao.numerica.parametros)
                passos.append(("imputacao", SimpleImputer(**params_imp)))
            elif etapa == "extremos" and tml.extremos.habilitado:
                passos.append(
                    (
                        "extremos",
                        RecortadorExtremos(
                            metodo=tml.extremos.metodo,
                            inferior=float(tml.extremos.parametros.get("inferior", 0.01)),
                            superior=float(tml.extremos.parametros.get("superior", 0.99)),
                        ),
                    )
                )
            elif etapa == "distribuicao" and tml.distribuicao.habilitado:
                params_dist = dict(tml.distribuicao.parametros)
                passos.append(("distribuicao", PowerTransformer(**params_dist)))
            elif etapa == "selecao" and tml.selecao.habilitado:
                params_sel = dict(tml.selecao.parametros)
                passos.append(("selecao", VarianceThreshold(**params_sel)))
            elif etapa == "escalonamento":
                if escalonador_override == "sem_escalonamento":
                    continue
                if escalonador_override is not None:
                    passos.append(("escalonamento", _instanciar_escalonador(escalonador_override, {})))
                elif tml.escalonamento.habilitado:
                    passos.append(
                        (
                            "escalonamento",
                            _instanciar_escalonador(
                                tml.escalonamento.classe,
                                tml.escalonamento.parametros,
                            ),
                        )
                    )

    # Redução dimensional independente (V1.3): somente se habilitada E finalidade == treinamento
    if config_reducao.habilitado and config_reducao.finalidade == "treinamento":
        passos.append(("reducao_dimensional", _instanciar_redutor(config_reducao)))

    if not passos:
        passos.append(("identidade", "passthrough"))
    return Pipeline(steps=passos)
