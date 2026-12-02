"""Classe principal Main compondo FachadaPipeline (P04 V1.5 — sem efeitos em import)."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import final

from projeto_agrupamento.fachada_pipeline import FachadaPipeline, ResumoExecucaoPipeline


@final
class Main:
    """Ponto de orquestração principal do projeto P04 — YouTube Engagement Clustering."""

    def __init__(
        self,
        diretorio_config: Path | None = None,
        mlflow_tracking_uri: str | None = None,
    ) -> None:
        raiz = Path(__file__).resolve().parents[2]
        self._diretorio_config = (
            diretorio_config if diretorio_config is not None else raiz / "config"
        )
        self._fachada = FachadaPipeline(
            diretorio_config=self._diretorio_config,
            mlflow_tracking_uri=mlflow_tracking_uri,
        )

    @property
    def fachada(self) -> FachadaPipeline:
        """Retorna a instância composta de FachadaPipeline."""
        return self._fachada

    def executar(
        self,
        run_id: str = "youtube_api_v1",
        coletar_novos_dados: bool = False,
        registrar_mlflow: bool = True,
        instante_bronze_utc: datetime | None = None,
    ) -> ResumoExecucaoPipeline:
        """Executa o pipeline completo ponta a ponta respeitando todos os arquivos YAML."""
        instante = (
            instante_bronze_utc
            if instante_bronze_utc is not None
            else (
                datetime.now(timezone.utc)
                if coletar_novos_dados
                else FachadaPipeline.instante_padrao_coleta_real()
            )
        )
        return self._fachada.executar_pipeline_completo(
            run_id=run_id,
            instante_bronze_utc=instante,
            coletar_novos_dados=coletar_novos_dados,
            registrar_mlflow=registrar_mlflow,
        )

    @classmethod
    def executar_cli(cls, argumentos: list[str] | None = None) -> int:
        """Interface de linha de comando para execução controlada do pipeline."""
        parser = argparse.ArgumentParser(
            prog="projeto_agrupamento",
            description="P04 — YouTube Engagement Clustering V1.5",
        )
        parser.add_argument("--run-id", default="youtube_api_v1")
        parser.add_argument("--coletar", action="store_true")
        parser.add_argument("--sem-mlflow", action="store_true")
        args = parser.parse_args(argumentos)

        app = cls()
        resumo = app.executar(
            run_id=str(args.run_id),
            coletar_novos_dados=bool(args.coletar),
            registrar_mlflow=not bool(args.sem_mlflow),
        )
        print(
            f"Pipeline concluído | run_id={resumo.run_id} | origem={resumo.origem} | "
            f"campeao={resumo.selecao.experimento_campeao} "
            f"(score={resumo.selecao.pontuacao_final:.4f}, "
            f"registry=v{resumo.selecao.versao_modelo_registry}@{resumo.selecao.alias_campeao}) | "
            f"predictions={resumo.chave_predictions_gold}"
        )
        return 0

