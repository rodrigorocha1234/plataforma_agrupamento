"""Motor de agrupamento nativo em scikit-learn (KMeans, DBSCAN e AgglomerativeClustering)."""

from dataclasses import dataclass
from typing import final

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline

from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroConfiguracao
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    AlgoritmoAgrupamento,
    ConfiguracaoPreProcessamento,
    ConfiguracaoReducaoDimensional,
    TipoEscalonadorComparacao,
)
from projeto_agrupamento.modelagem_agrupamento.preprocessador_ml import (
    construir_pipeline_preprocessamento,
)

MatrizFloat = NDArray[np.float64]
VetorInt = NDArray[np.int64]


@final
@dataclass(frozen=True)
class ResultadoTreinoExperimento:
    """Resultado completo de um experimento de agrupamento (sem eleger vencedor)."""

    identificador_experimento: str
    algoritmo: AlgoritmoAgrupamento
    escalonador: str
    parametros_algoritmo: dict[str, int | float | str | bool]
    reducao_aplicada: bool
    suporta_predict: bool
    rotulos_treino: VetorInt
    rotulos_validacao: VetorInt | None
    matriz_treino_processada: MatrizFloat
    centroides_espaco_processado: MatrizFloat | None
    metricas_treino: dict[str, float]
    pipeline_preprocessamento: Pipeline
    estimador_ajustado: object


def calcular_metricas_internas_espaco(
    matriz_processada: MatrizFloat,
    rotulos: VetorInt,
) -> dict[str, float]:
    """Calcula métricas internas no espaço de treino, tratando ruído (-1) explicitamente."""
    total = int(len(rotulos))
    mascara_validos = rotulos != -1
    qtd_ruido = int(np.sum(~mascara_validos))
    proporcao_ruido = float(qtd_ruido / total) if total > 0 else 0.0

    rotulos_validos = rotulos[mascara_validos]
    clusters_unicos = np.unique(rotulos_validos)
    n_clusters_validos = int(len(clusters_unicos))

    metricas: dict[str, float] = {
        "n_clusters_validos": float(n_clusters_validos),
        "qtd_ruido": float(qtd_ruido),
        "proporcao_ruido": round(proporcao_ruido, 6),
    }

    if n_clusters_validos >= 2 and int(len(rotulos_validos)) > n_clusters_validos:
        x_val = matriz_processada[mascara_validos]
        metricas["silhouette_score"] = round(float(silhouette_score(x_val, rotulos_validos)), 6)
        metricas["davies_bouldin_index"] = round(
            float(davies_bouldin_score(x_val, rotulos_validos)), 6
        )
        metricas["calinski_harabasz_index"] = round(
            float(calinski_harabasz_score(x_val, rotulos_validos)), 6
        )
    return metricas


@final
class MotorSklearn:
    """Treina KMeans, DBSCAN e AgglomerativeClustering com pré-processamento sem leakage."""

    def treinar_experimento(
        self,
        identificador_experimento: str,
        algoritmo: AlgoritmoAgrupamento,
        parametros: dict[str, int | float | str | bool],
        x_treino: MatrizFloat,
        x_validacao: MatrizFloat | None,
        config_pre: ConfiguracaoPreProcessamento,
        config_reducao: ConfiguracaoReducaoDimensional,
        escalonador_override: TipoEscalonadorComparacao | None = None,
    ) -> ResultadoTreinoExperimento:
        """Ajusta pré-processamento apenas em x_treino e executa o algoritmo nativo."""
        pipeline_pre = construir_pipeline_preprocessamento(
            config_pre=config_pre,
            config_reducao=config_reducao,
            escalonador_override=escalonador_override,
        )
        x_treino_proc = np.asarray(pipeline_pre.fit_transform(x_treino), dtype=np.float64)
        x_val_proc = (
            np.asarray(pipeline_pre.transform(x_validacao), dtype=np.float64)
            if x_validacao is not None
            else None
        )

        nome_escalonador = (
            escalonador_override
            if escalonador_override is not None
            else (
                config_pre.transformacoes_ml.escalonamento.classe
                if config_pre.transformacoes_ml.escalonamento.habilitado
                else "sem_escalonamento"
            )
        )
        reducao_aplicada = bool(
            config_reducao.habilitado and config_reducao.finalidade == "treinamento"
        )

        if algoritmo == "kmeans":
            modelo_km = KMeans(**parametros)
            rotulos_treino = np.asarray(modelo_km.fit_predict(x_treino_proc), dtype=np.int64)
            rotulos_val = (
                np.asarray(modelo_km.predict(x_val_proc), dtype=np.int64)
                if x_val_proc is not None
                else None
            )
            metricas = calcular_metricas_internas_espaco(x_treino_proc, rotulos_treino)
            metricas["inercia"] = round(float(modelo_km.inertia_), 6)
            return ResultadoTreinoExperimento(
                identificador_experimento=identificador_experimento,
                algoritmo=algoritmo,
                escalonador=nome_escalonador,
                parametros_algoritmo=dict(parametros),
                reducao_aplicada=reducao_aplicada,
                suporta_predict=True,
                rotulos_treino=rotulos_treino,
                rotulos_validacao=rotulos_val,
                matriz_treino_processada=x_treino_proc,
                centroides_espaco_processado=np.asarray(
                    modelo_km.cluster_centers_, dtype=np.float64
                ),
                metricas_treino=metricas,
                pipeline_preprocessamento=pipeline_pre,
                estimador_ajustado=modelo_km,
            )

        if algoritmo == "dbscan":
            modelo_db = DBSCAN(**parametros)
            rotulos_treino = np.asarray(modelo_db.fit_predict(x_treino_proc), dtype=np.int64)
            metricas = calcular_metricas_internas_espaco(x_treino_proc, rotulos_treino)
            return ResultadoTreinoExperimento(
                identificador_experimento=identificador_experimento,
                algoritmo=algoritmo,
                escalonador=nome_escalonador,
                parametros_algoritmo=dict(parametros),
                reducao_aplicada=reducao_aplicada,
                suporta_predict=False,
                rotulos_treino=rotulos_treino,
                rotulos_validacao=None,  # DBSCAN é transdutivo; não inventar predict fictício
                matriz_treino_processada=x_treino_proc,
                centroides_espaco_processado=None,
                metricas_treino=metricas,
                pipeline_preprocessamento=pipeline_pre,
                estimador_ajustado=modelo_db,
            )

        if algoritmo == "hierarchical":
            modelo_agg = AgglomerativeClustering(**parametros)
            rotulos_treino = np.asarray(modelo_agg.fit_predict(x_treino_proc), dtype=np.int64)
            metricas = calcular_metricas_internas_espaco(x_treino_proc, rotulos_treino)
            return ResultadoTreinoExperimento(
                identificador_experimento=identificador_experimento,
                algoritmo=algoritmo,
                escalonador=nome_escalonador,
                parametros_algoritmo=dict(parametros),
                reducao_aplicada=reducao_aplicada,
                suporta_predict=False,
                rotulos_treino=rotulos_treino,
                rotulos_validacao=None,  # AgglomerativeClustering é transdutivo
                matriz_treino_processada=x_treino_proc,
                centroides_espaco_processado=None,
                metricas_treino=metricas,
                pipeline_preprocessamento=pipeline_pre,
                estimador_ajustado=modelo_agg,
            )

        raise ErroConfiguracao(f"Algoritmo não suportado no motor sklearn: '{algoritmo}'.")

