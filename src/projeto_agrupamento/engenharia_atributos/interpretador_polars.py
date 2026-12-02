"""Interpretador AST restrito V1.5 para o motor Polars preservando LazyFrame (sem eval/exec)."""

import ast
from typing import final

import polars as pl

from projeto_agrupamento.engenharia_atributos.excecoes_atributos import (
    ErroExpressaoInvalida,
)
from projeto_agrupamento.engenharia_atributos.validador_ast import ExpressaoValidada

ValorPolars = pl.Expr | int | float | bool | None | object


@final
class InterpretadorPolars:
    """Avalia expressões AST validadas produzindo pl.Expr vetorizada para LazyFrame."""

    def avaliar_sequencia(
        self,
        expressoes: tuple[ExpressaoValidada, ...],
    ) -> tuple[pl.Expr, bool]:
        """Encadeia uma ou mais expressões via `valor` e informa se houve uso de log1p."""
        valor_anterior: pl.Expr | None = None
        usa_log1p = False
        for expr in expressoes:
            resultado, tem_log1p = self._avaliar_no(expr.arvore.body, valor_anterior)
            usa_log1p = usa_log1p or tem_log1p
            if not isinstance(resultado, pl.Expr):
                raise ErroExpressaoInvalida(
                    f"Expressão Polars '{expr.texto}' deve resultar em polars.Expr."
                )
            valor_anterior = resultado
        if valor_anterior is None:
            raise ErroExpressaoInvalida("Sequência de expressões Polars não produziu resultado.")
        return valor_anterior, usa_log1p

    def _avaliar_no(
        self,
        no: ast.AST,
        valor_anterior: pl.Expr | None,
    ) -> tuple[ValorPolars, bool]:
        if isinstance(no, ast.Constant):
            if no.value is None or isinstance(no.value, (bool, int, float)):
                return no.value, False
            raise ErroExpressaoInvalida(f"Constante inesperada em Polars: {type(no.value).__name__}.")

        if isinstance(no, ast.Name):
            if no.id == "valor":
                if valor_anterior is None:
                    raise ErroExpressaoInvalida("Variável 'valor' indisponível na primeira expressão.")
                return valor_anterior, False
            raise ErroExpressaoInvalida(f"Identificador '{no.id}' não pode ser avaliado diretamente.")

        if isinstance(no, ast.UnaryOp):
            operando, tem_log = self._avaliar_no(no.operand, valor_anterior)
            if isinstance(operando, (pl.Expr, int, float)) and not isinstance(operando, bool):
                if isinstance(no.op, ast.UAdd):
                    return (+operando if isinstance(operando, (int, float)) else operando), tem_log
                if isinstance(no.op, ast.USub):
                    return -operando, tem_log
            raise ErroExpressaoInvalida("Operador unário exige pl.Expr ou escalar numérico.")

        if isinstance(no, ast.BinOp):
            esq, log_e = self._avaliar_no(no.left, valor_anterior)
            dir_, log_d = self._avaliar_no(no.right, valor_anterior)
            return self._aplicar_binop(no.op, esq, dir_), (log_e or log_d)

        if isinstance(no, ast.Compare):
            esq, log_e = self._avaliar_no(no.left, valor_anterior)
            dir_, log_d = self._avaliar_no(no.comparators[0], valor_anterior)
            return self._aplicar_comparacao(no.ops[0], esq, dir_), (log_e or log_d)

        if isinstance(no, ast.Call):
            return self._avaliar_chamada(no, valor_anterior)

        raise ErroExpressaoInvalida(f"Nó AST não suportado em Polars: {type(no).__name__}.")

    def _avaliar_chamada(
        self,
        no: ast.Call,
        valor_anterior: pl.Expr | None,
    ) -> tuple[ValorPolars, bool]:
        assert isinstance(no.func, ast.Attribute)
        metodo = no.func.attr
        receptor = no.func.value

        if isinstance(receptor, ast.Name) and receptor.id == "pl":
            if metodo == "col":
                assert isinstance(no.args[0], ast.Constant) and isinstance(no.args[0].value, str)
                return pl.col(no.args[0].value), False
            if metodo == "when":
                cond, tem_log = self._avaliar_no(no.args[0], valor_anterior)
                if not isinstance(cond, pl.Expr):
                    raise ErroExpressaoInvalida("pl.when exige polars.Expr booleana.")
                return pl.when(cond), tem_log
            raise ErroExpressaoInvalida(f"Função pl.{metodo} não suportada.")

        if (
            metodo in {"total_microseconds", "total_seconds"}
            and isinstance(receptor, ast.Attribute)
            and receptor.attr == "dt"
        ):
            base_dt, tem_log = self._avaliar_no(receptor.value, valor_anterior)
            if not isinstance(base_dt, pl.Expr):
                raise ErroExpressaoInvalida(f"dt.{metodo}() exige polars.Expr.")
            if metodo == "total_microseconds":
                return base_dt.dt.total_microseconds(), tem_log
            return base_dt.dt.total_seconds(), tem_log

        rec_val, log_rec = self._avaliar_no(receptor, valor_anterior)

        if metodo == "then":
            arg_then, log_arg = self._avaliar_no(no.args[0], valor_anterior)
            if not isinstance(rec_val, pl.expr.whenthen.When):
                raise ErroExpressaoInvalida(".then() exige retorno de pl.when(...).")
            if arg_then is None or isinstance(arg_then, (pl.Expr, int, float, bool)):
                return rec_val.then(arg_then), (log_rec or log_arg)
            raise ErroExpressaoInvalida("Argumento de .then() deve ser pl.Expr ou escalar.")

        if metodo == "otherwise":
            arg_oth, log_arg = self._avaliar_no(no.args[0], valor_anterior)
            if not isinstance(rec_val, pl.expr.whenthen.Then):
                raise ErroExpressaoInvalida(".otherwise() exige retorno de .then(...).")
            if arg_oth is None:
                return rec_val.otherwise(pl.lit(None)), (log_rec or log_arg)
            if isinstance(arg_oth, (pl.Expr, int, float, bool)):
                return rec_val.otherwise(arg_oth), (log_rec or log_arg)
            raise ErroExpressaoInvalida("Argumento de .otherwise() deve ser pl.Expr ou escalar.")

        if not isinstance(rec_val, pl.Expr):
            raise ErroExpressaoInvalida(f"Receptor de '.{metodo}()' deve ser polars.Expr.")

        if metodo == "log1p":
            return rec_val.cast(pl.Float64()).log1p(), True

        if metodo == "clip":
            limite, log_arg = self._avaliar_no(no.keywords[0].value, valor_anterior)
            if not isinstance(limite, (int, float)) or isinstance(limite, bool):
                raise ErroExpressaoInvalida("Parâmetro 'lower_bound' de .clip() deve ser numérico.")
            return rec_val.clip(lower_bound=limite), (log_rec or log_arg)

        if metodo == "round":
            assert isinstance(no.args[0], ast.Constant) and isinstance(no.args[0].value, int)
            return rec_val.cast(pl.Float64()).round(no.args[0].value), log_rec

        raise ErroExpressaoInvalida(f"Método Polars não suportado: '.{metodo}()'.")

    @staticmethod
    def _aplicar_binop(
        op: ast.operator,
        esq: ValorPolars,
        dir_: ValorPolars,
    ) -> pl.Expr:
        esq_expr = esq if isinstance(esq, pl.Expr) else pl.lit(esq)
        dir_expr = dir_ if isinstance(dir_, pl.Expr) else pl.lit(dir_)
        if isinstance(op, ast.Add):
            return esq_expr + dir_expr
        if isinstance(op, ast.Sub):
            return esq_expr - dir_expr
        if isinstance(op, ast.Mult):
            return esq_expr * dir_expr
        if isinstance(op, ast.Div):
            dir_f = dir_expr.cast(pl.Float64())
            return (
                pl.when(dir_f != 0.0)
                .then(esq_expr.cast(pl.Float64()) / dir_f)
                .otherwise(pl.lit(None, dtype=pl.Float64()))
            )
        raise ErroExpressaoInvalida(f"Operador binário não suportado em Polars: {type(op).__name__}.")

    @staticmethod
    def _aplicar_comparacao(
        op: ast.cmpop,
        esq: ValorPolars,
        dir_: ValorPolars,
    ) -> pl.Expr:
        esq_expr = esq if isinstance(esq, pl.Expr) else pl.lit(esq)
        dir_expr = dir_ if isinstance(dir_, pl.Expr) else pl.lit(dir_)
        if isinstance(op, ast.Gt):
            return esq_expr > dir_expr
        if isinstance(op, ast.GtE):
            return esq_expr >= dir_expr
        if isinstance(op, ast.Lt):
            return esq_expr < dir_expr
        if isinstance(op, ast.LtE):
            return esq_expr <= dir_expr
        if isinstance(op, ast.Eq):
            return esq_expr == dir_expr
        if isinstance(op, ast.NotEq):
            return esq_expr != dir_expr
        raise ErroExpressaoInvalida(f"Comparador não suportado em Polars: {type(op).__name__}.")
