"""Exceções específicas da engenharia de atributos e interpretador AST V1.5."""

from typing import final

from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroProjetoAgrupamento


@final
class ErroExpressaoInvalida(ErroProjetoAgrupamento):
    """Lançada quando uma expressão YAML viola sintaxe, segurança ou allowlist AST V1.5."""


@final
class ErroDependenciaAtributo(ErroProjetoAgrupamento):
    """Lançada em dependências ausentes, desabilitadas, ciclos ou colisões de nomes."""


@final
class ErroDominioAtributo(ErroProjetoAgrupamento):
    """Lançada quando os valores violam domínio matemático (ex.: idade negativa, log1p <= -1, inf)."""

