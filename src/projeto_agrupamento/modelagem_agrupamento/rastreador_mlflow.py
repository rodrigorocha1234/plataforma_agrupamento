"""Rastreador MLflow via HTTP (sem persistência local em ./mlruns)."""

import os
from dataclasses import dataclass
from typing import final

from mlflow.tracking import MlflowClient

from projeto_agrupamento.coleta_dados.servico_coleta import obter_versoes_bibliotecas
from projeto_agrupamento.modelagem_agrupamento.motor_sklearn import ResultadoTreinoExperimento


@final
@dataclass(frozen=True)
class RegistroRunMlflow:
    """Identificadores da run registrada no MLflow Server."""

    experimento_id: str
    run_id_mlflow: str
    identificador_experimento: str


@final
class RastreadorMlflow:
    """Registra parâmetros, métricas e metadados de experimentos no MLflow Server."""

    def __init__(
        self,
        tracking_uri: str | None = None,
        nome_experimento: str = "P04_YouTube_Engagement_Clustering",
    ) -> None:
        self._tracking_uri = (
            tracking_uri
            if tracking_uri is not None
            else os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
        )
        self._nome_experimento = nome_experimento
        self._cliente = MlflowClient(tracking_uri=self._tracking_uri)

    @property
    def tracking_uri(self) -> str:
        """URI do servidor MLflow."""
        return self._tracking_uri

    def obter_ou_criar_experimento(self) -> str:
        """Obtém ID do experimento existente ou cria novo no MLflow Server."""
        exp = self._cliente.get_experiment_by_name(self._nome_experimento)
        if exp is not None:
            return str(exp.experiment_id)
        return str(self._cliente.create_experiment(self._nome_experimento))

    def registrar_experimento(
        self,
        resultado: ResultadoTreinoExperimento,
        motor_processamento: str,
        motor_ml: str,
        run_id_pipeline: str,
        origem: str,
        semente: int,
        features_utilizadas: tuple[str, ...],
        chave_gold_parquet: str,
    ) -> RegistroRunMlflow:
        """Registra uma run completa no MLflow Server com parâmetros sanitizados e métricas."""
        exp_id = self.obter_ou_criar_experimento()
        run = self._cliente.create_run(
            experiment_id=exp_id,
            run_name=f"{run_id_pipeline}__{resultado.identificador_experimento}",
            tags={
                "projeto": "P04",
                "etapa": "05_modelagem",
                "origem": origem,
                "run_id_pipeline": run_id_pipeline,
                "algoritmo": resultado.algoritmo,
                "motor_processamento": motor_processamento,
                "motor_ml": motor_ml,
                "gold_parquet_key": chave_gold_parquet,
            },
        )
        mlflow_run_id = str(run.info.run_id)

        try:
            versoes = obter_versoes_bibliotecas()
            parametros: dict[str, str] = {
                "algoritmo": resultado.algoritmo,
                "escalonador": resultado.escalonador,
                "motor_processamento": motor_processamento,
                "motor_ml": motor_ml,
                "origem": origem,
                "semente": str(semente),
                "features": ",".join(features_utilizadas),
                "reducao_aplicada": str(resultado.reducao_aplicada),
                "suporta_predict": str(resultado.suporta_predict),
                "versao_sklearn": versoes.get("scikit-learn", "desconhecida"),
                "versao_pandas": versoes.get("pandas", "desconhecida"),
                "versao_polars": versoes.get("polars", "desconhecida"),
            }
            for chave, valor in resultado.parametros_algoritmo.items():
                parametros[f"hp_{chave}"] = str(valor)

            for chave_p, valor_p in parametros.items():
                self._cliente.log_param(mlflow_run_id, chave_p, valor_p)

            for chave_m, valor_m in resultado.metricas_treino.items():
                self._cliente.log_metric(mlflow_run_id, chave_m, float(valor_m))

            self._cliente.set_terminated(mlflow_run_id, status="FINISHED")
        except Exception:
            self._cliente.set_terminated(mlflow_run_id, status="FAILED")
            raise

        return RegistroRunMlflow(
            experimento_id=exp_id,
            run_id_mlflow=mlflow_run_id,
            identificador_experimento=resultado.identificador_experimento,
        )

