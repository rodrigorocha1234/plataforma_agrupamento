"""Validador estrutural AST V1.5 para expressões restritas Pandas e Polars (sem eval/exec)."""

import ast
import hashlib
import math
from dataclasses import dataclass
from typing import Final, final

from projeto_agrupamento.engenharia_atributos.excecoes_atributos import (
    ErroExpressaoInvalida,
)
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import MotorProcessamento

TAMANHO_MAXIMO_EXPRESSAO: Final[int] = 400
PROFUNDIDADE_MAXIMA_AST: Final[int] = 16
NOS_MAXIMOS_EXPRESSAO: Final[int] = 80
ORCAMENTO_MAXIMO_EXPRESSOES_EXECUCAO: Final[int] = 100

_METODOS_PANDAS_PERMITIDOS: Final[frozenset[str]] = frozenset(
    {"div", "where", "clip", "round", "total_seconds"}
)
_METODOS_POLARS_PERMITIDOS: Final[frozenset[str]] = frozenset(
    {
        "col",
        "when",
        "then",
        "otherwise",
        "clip",
        "log1p",
        "round",
        "total_microseconds",
        "total_seconds",
    }
)
_ATRIBUTOS_NAMESPACE_PERMITIDOS: Final[frozenset[str]] = frozenset({"dt"})
_OPERADORES_BINARIOS_PERMITIDOS: Final[tuple[type[ast.operator], ...]] = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
)
_OPERADORES_UNARIOS_PERMITIDOS: Final[tuple[type[ast.unaryop], ...]] = (
    ast.UAdd,
    ast.USub,
)
_COMPARADORES_PERMITIDOS: Final[tuple[type[ast.cmpop], ...]] = (
    ast.Gt,
    ast.GtE,
    ast.Lt,
    ast.LtE,
    ast.Eq,
    ast.NotEq,
)


@final
@dataclass(frozen=True)
class ExpressaoValidada:
    """Representa uma expressão AST já validada estruturalmente."""

    texto: str
    arvore: ast.Expression
    colunas_referenciadas: frozenset[str]
    usa_valor: bool
    sha256: str


def calcular_hash_expressoes(expressoes: tuple[str, ...]) -> str:
    """Calcula SHA-256 determinístico de uma lista ordenada de expressões."""
    junto = "\n".join(expr.strip() for expr in expressoes)
    return hashlib.sha256(junto.encode("utf-8")).hexdigest()


def validar_expressao_restrita(
    texto: str,
    motor: MotorProcessamento,
    permitir_valor: bool,
) -> ExpressaoValidada:
    """Analisa e valida uma expressão Python restrita sem executá-la."""
    limpo = texto.strip()
    if not limpo:
        raise ErroExpressaoInvalida("Expressão vazia não é permitida.")
    if len(limpo) > TAMANHO_MAXIMO_EXPRESSAO:
        raise ErroExpressaoInvalida(
            f"Expressão excede o tamanho máximo permitido ({TAMANHO_MAXIMO_EXPRESSAO} chars)."
        )
    try:
        arvore = ast.parse(limpo, mode="eval")
    except SyntaxError as erro:
        raise ErroExpressaoInvalida(f"Sintaxe inválida na expressão '{limpo}': {erro}") from erro

    colunas: set[str] = set()
    estado = _EstadoValidacao(
        motor=motor,
        permitir_valor=permitir_valor,
        colunas=colunas,
    )
    _visitar_no(arvore.body, profundidade=1, estado=estado)
    return ExpressaoValidada(
        texto=limpo,
        arvore=arvore,
        colunas_referenciadas=frozenset(colunas),
        usa_valor=estado.usa_valor,
        sha256=hashlib.sha256(limpo.encode("utf-8")).hexdigest(),
    )


def validar_lista_expressoes(
    expressoes: tuple[str, ...],
    motor: MotorProcessamento,
) -> tuple[ExpressaoValidada, ...]:
    """Valida toda uma sequência de expressões V1.5, proibindo valor na primeira."""
    if not expressoes:
        raise ErroExpressaoInvalida("Lista de expressões não pode ser vazia.")
    validadas: list[ExpressaoValidada] = []
    for indice, texto in enumerate(expressoes):
        validadas.append(
            validar_expressao_restrita(
                texto=texto,
                motor=motor,
                permitir_valor=(indice > 0),
            )
        )
    return tuple(validadas)


@final
class _EstadoValidacao:
    """Estado mutável interno durante a travessia AST de uma única expressão."""

    def __init__(
        self,
        motor: MotorProcessamento,
        permitir_valor: bool,
        colunas: set[str],
    ) -> None:
        self.motor = motor
        self.permitir_valor = permitir_valor
        self.colunas = colunas
        self.usa_valor = False
        self.total_nos = 0


def _visitar_no(no: ast.AST, profundidade: int, estado: _EstadoValidacao) -> None:
    estado.total_nos += 1
    if estado.total_nos > NOS_MAXIMOS_EXPRESSAO:
        raise ErroExpressaoInvalida(
            f"Expressão excede o orçamento máximo de nós AST ({NOS_MAXIMOS_EXPRESSAO})."
        )
    if profundidade > PROFUNDIDADE_MAXIMA_AST:
        raise ErroExpressaoInvalida(
            f"Expressão excede a profundidade máxima AST ({PROFUNDIDADE_MAXIMA_AST})."
        )

    if isinstance(no, ast.Constant):
        _validar_constante(no.value)
        return

    if isinstance(no, ast.Name):
        _validar_nome(no.id, estado)
        return

    if isinstance(no, ast.UnaryOp):
        if not isinstance(no.op, _OPERADORES_UNARIOS_PERMITIDOS):
            raise ErroExpressaoInvalida(f"Operador unário não permitido: {type(no.op).__name__}.")
        _visitar_no(no.operand, profundidade + 1, estado)
        return

    if isinstance(no, ast.BinOp):
        if not isinstance(no.op, _OPERADORES_BINARIOS_PERMITIDOS):
            raise ErroExpressaoInvalida(f"Operador binário não permitido: {type(no.op).__name__}.")
        _visitar_no(no.left, profundidade + 1, estado)
        _visitar_no(no.right, profundidade + 1, estado)
        return

    if isinstance(no, ast.Compare):
        if len(no.ops) != 1 or len(no.comparators) != 1:
            raise ErroExpressaoInvalida("Comparações encadeadas não são permitidas.")
        if not isinstance(no.ops[0], _COMPARADORES_PERMITIDOS):
            raise ErroExpressaoInvalida(
                f"Operador de comparação não permitido: {type(no.ops[0]).__name__}."
            )
        _visitar_no(no.left, profundidade + 1, estado)
        _visitar_no(no.comparators[0], profundidade + 1, estado)
        return

    if isinstance(no, ast.Subscript):
        if estado.motor != "pandas":
            raise ErroExpressaoInvalida("Subscrito de coluna é permitido apenas no motor pandas.")
        if not isinstance(no.value, ast.Name) or no.value.id != "dados":
            raise ErroExpressaoInvalida("Subscrito permitido somente diretamente em dados['coluna'].")
        if not isinstance(no.slice, ast.Constant) or not isinstance(no.slice.value, str):
            raise ErroExpressaoInvalida("Nome da coluna em dados[...] deve ser string literal.")
        nome_col = no.slice.value
        if not nome_col.strip():
            raise ErroExpressaoInvalida("Nome de coluna literal não pode ser vazio.")
        estado.colunas.add(nome_col)
        return

    if isinstance(no, ast.Attribute):
        if no.attr.startswith("_"):
            raise ErroExpressaoInvalida(f"Acesso a atributo privado/dunder proibido: '{no.attr}'.")
        if no.attr not in _ATRIBUTOS_NAMESPACE_PERMITIDOS:
            raise ErroExpressaoInvalida(
                f"Acesso direto a atributo não autorizado: '.{no.attr}'."
            )
        _visitar_no(no.value, profundidade + 1, estado)
        return

    if isinstance(no, ast.Call):
        _validar_chamada(no, profundidade, estado)
        return

    raise ErroExpressaoInvalida(f"Construção AST não permitida: {type(no).__name__}.")


def _validar_constante(valor: object) -> None:
    if valor is None or isinstance(valor, (bool, int, str)):
        return
    if isinstance(valor, float):
        if not math.isfinite(valor):
            raise ErroExpressaoInvalida("Constantes não finitas (NaN/inf) não são permitidas.")
        return
    raise ErroExpressaoInvalida(f"Tipo de constante não permitido: {type(valor).__name__}.")


def _validar_nome(nome: str, estado: _EstadoValidacao) -> None:
    if nome.startswith("_"):
        raise ErroExpressaoInvalida(f"Identificador privado/dunder proibido: '{nome}'.")
    if nome == "valor":
        if not estado.permitir_valor:
            raise ErroExpressaoInvalida(
                "Variável intermediária 'valor' não existe na primeira expressão do atributo."
            )
        estado.usa_valor = True
        return
    if estado.motor == "pandas" and nome in {"dados", "np"}:
        return
    if estado.motor == "polars" and nome == "pl":
        return
    raise ErroExpressaoInvalida(
        f"Identificador não autorizado '{nome}' para o motor '{estado.motor}'."
    )


def _validar_chamada(no: ast.Call, profundidade: int, estado: _EstadoValidacao) -> None:
    if not isinstance(no.func, ast.Attribute):
        raise ErroExpressaoInvalida("Somente chamadas de métodos/funções qualificadas são permitidas.")
    metodo = no.func.attr
    if metodo.startswith("_"):
        raise ErroExpressaoInvalida(f"Chamada a método privado/dunder proibida: '{metodo}'.")

    receptor = no.func.value
    if estado.motor == "pandas":
        _validar_chamada_pandas(no, receptor, metodo, profundidade, estado)
    else:
        _validar_chamada_polars(no, receptor, metodo, profundidade, estado)


def _validar_chamada_pandas(
    no: ast.Call,
    receptor: ast.AST,
    metodo: str,
    profundidade: int,
    estado: _EstadoValidacao,
) -> None:
    if isinstance(receptor, ast.Name) and receptor.id == "np":
        if metodo != "log1p":
            raise ErroExpressaoInvalida(f"Função NumPy não autorizada: 'np.{metodo}'.")
        if len(no.args) != 1 or no.keywords:
            raise ErroExpressaoInvalida("np.log1p exige exatamente 1 argumento posicional.")
        _visitar_no(no.args[0], profundidade + 1, estado)
        return

    if metodo not in _METODOS_PANDAS_PERMITIDOS:
        raise ErroExpressaoInvalida(f"Método Pandas não autorizado: '.{metodo}()'.")

    _visitar_no(receptor, profundidade + 1, estado)
    if metodo == "total_seconds":
        if not (isinstance(receptor, ast.Attribute) and receptor.attr == "dt"):
            raise ErroExpressaoInvalida("total_seconds() só é permitido no namespace .dt.")
        if no.args or no.keywords:
            raise ErroExpressaoInvalida("dt.total_seconds() não aceita argumentos.")
        return

    if metodo == "div":
        if len(no.args) != 1 or no.keywords:
            raise ErroExpressaoInvalida("Series.div exige exatamente 1 argumento posicional.")
        _visitar_no(no.args[0], profundidade + 1, estado)
        return

    if metodo == "where":
        if len(no.args) not in {1, 2} or no.keywords:
            raise ErroExpressaoInvalida("Series.where exige 1 ou 2 argumentos posicionais.")
        for arg in no.args:
            _visitar_no(arg, profundidade + 1, estado)
        return

    if metodo == "clip":
        if no.args or len(no.keywords) != 1 or no.keywords[0].arg != "lower":
            raise ErroExpressaoInvalida("Series.clip permite somente o kwarg 'lower'.")
        _visitar_no(no.keywords[0].value, profundidade + 1, estado)
        return

    if metodo == "round":
        if len(no.args) != 1 or no.keywords:
            raise ErroExpressaoInvalida("Series.round exige exatamente 1 inteiro posicional.")
        _validar_constante_inteira_nao_negativa(no.args[0], "round")


def _validar_chamada_polars(
    no: ast.Call,
    receptor: ast.AST,
    metodo: str,
    profundidade: int,
    estado: _EstadoValidacao,
) -> None:
    if metodo not in _METODOS_POLARS_PERMITIDOS:
        raise ErroExpressaoInvalida(f"Método Polars não autorizado: '.{metodo}()'.")

    if isinstance(receptor, ast.Name) and receptor.id == "pl":
        if metodo == "col":
            if len(no.args) != 1 or no.keywords:
                raise ErroExpressaoInvalida("pl.col exige exatamente 1 string literal.")
            arg = no.args[0]
            if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str) or not arg.value.strip():
                raise ErroExpressaoInvalida("Argumento de pl.col deve ser nome literal de coluna.")
            estado.colunas.add(arg.value)
            return
        if metodo == "when":
            if len(no.args) != 1 or no.keywords:
                raise ErroExpressaoInvalida("pl.when exige exatamente 1 condição posicional.")
            _visitar_no(no.args[0], profundidade + 1, estado)
            return
        raise ErroExpressaoInvalida(f"Função pl.{metodo} não autorizada.")

    _visitar_no(receptor, profundidade + 1, estado)
    if metodo in {"total_microseconds", "total_seconds"}:
        if not (isinstance(receptor, ast.Attribute) and receptor.attr == "dt"):
            raise ErroExpressaoInvalida(f"{metodo}() só é permitido no namespace .dt.")
        if no.args or no.keywords:
            raise ErroExpressaoInvalida(f"dt.{metodo}() não aceita argumentos.")
        return

    if metodo == "log1p":
        if no.args or no.keywords:
            raise ErroExpressaoInvalida("Expr.log1p() não aceita argumentos.")
        return

    if metodo in {"then", "otherwise"}:
        if len(no.args) != 1 or no.keywords:
            raise ErroExpressaoInvalida(f".{metodo}() exige exatamente 1 argumento posicional.")
        _visitar_no(no.args[0], profundidade + 1, estado)
        return

    if metodo == "clip":
        if no.args or len(no.keywords) != 1 or no.keywords[0].arg != "lower_bound":
            raise ErroExpressaoInvalida("Expr.clip permite somente o kwarg 'lower_bound'.")
        _visitar_no(no.keywords[0].value, profundidade + 1, estado)
        return

    if metodo == "round":
        if len(no.args) != 1 or no.keywords:
            raise ErroExpressaoInvalida("Expr.round exige exatamente 1 inteiro posicional.")
        _validar_constante_inteira_nao_negativa(no.args[0], "round")


def _validar_constante_inteira_nao_negativa(no: ast.AST, contexto: str) -> None:
    if (
        not isinstance(no, ast.Constant)
        or isinstance(no.value, bool)
        or not isinstance(no.value, int)
        or no.value < 0
    ):
        raise ErroExpressaoInvalida(f"Parâmetro de '{contexto}' deve ser inteiro >= 0.")

