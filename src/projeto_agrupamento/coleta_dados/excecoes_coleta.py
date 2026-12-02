"""Exceções de domínio para configuração, armazenamento e coleta de dados."""

from typing import final


class ErroProjetoAgrupamento(Exception):
    """Exceção base para erros de domínio do projeto P04."""


@final
class ErroConfiguracao(ErroProjetoAgrupamento):
    """Erro lançado quando arquivos YAML contêm chaves, tipos ou valores inválidos."""


@final
class ErroArmazenamento(ErroProjetoAgrupamento):
    """Erro lançado em falhas de leitura, escrita ou conectividade com o RustFS."""


class ErroColetaDados(ErroProjetoAgrupamento):
    """Erro base para falhas durante a coleta sintética ou via API."""


@final
class ErroAutorizacaoApi(ErroColetaDados):
    """Erro lançado ao tentar acionar a API real do YouTube sem validação formal."""


@final
class ErroQuotaApi(ErroColetaDados):
    """Erro lançado quando o orçamento de quota diária da API é excedido."""


@final
class ErroValidacaoContrato(ErroProjetoAgrupamento):
    """Erro lançado quando um registro viola o contrato de dados esperado."""

