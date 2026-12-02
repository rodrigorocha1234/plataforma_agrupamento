"""Fábrica de seleção do motor tabular conforme config/motores.yaml, sem fallback silencioso."""

from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroConfiguracao
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import MotorProcessamento
from projeto_agrupamento.preparacao_dados.contratos_silver import MotorPreparacao
from projeto_agrupamento.preparacao_dados.motor_pandas import MotorPandas
from projeto_agrupamento.preparacao_dados.motor_polars import MotorPolars


def criar_motor_preparacao(motor: MotorProcessamento) -> MotorPreparacao:
    """Instancia exclusivamente o motor tabular configurado no YAML."""
    if motor == "pandas":
        return MotorPandas()
    if motor == "polars":
        return MotorPolars()
    raise ErroConfiguracao(f"Motor tabular não suportado: '{motor}'.")

