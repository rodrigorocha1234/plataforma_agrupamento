"""Fronteira de verificação do motor PyCaret sem fallback silencioso (P04 V1.1–V1.5)."""

from importlib import metadata
from typing import final

from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroConfiguracao


@final
class MotorPycaret:
    """Valida disponibilidade e compatibilidade do PyCaret antes de qualquer execução."""

    def verificar_disponibilidade(self) -> str:
        """Retorna versão instalada do PyCaret ou bloqueia explicitamente sem fallback."""
        try:
            versao = metadata.version("pycaret")
        except metadata.PackageNotFoundError as erro:
            raise ErroConfiguracao(
                "Motor ML 'pycaret' selecionado em config/motores.yaml, mas o pacote "
                "'pycaret' não está instalado ou não é compatível com Python 3.12 neste ambiente. "
                "Nenhum fallback silencioso para 'sklearn' será aplicado."
            ) from erro
        return versao

