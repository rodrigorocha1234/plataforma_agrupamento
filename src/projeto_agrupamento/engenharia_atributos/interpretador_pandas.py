"""Interpretador AST restrito V1.5 para o motor Pandas/NumPy (sem eval/exec)."""

import ast
from typing import final

import numpy as np
import pandas as pd

from projeto_agrupamento.engenharia_atributos.excecoes_atributos import (
    ErroDominioAtributo,
    ErroExpressaoInvalida,
)
from projeto_agrupamento.engenharia_atributos.validador_ast import ExpressaoValidada


@final
class InterpretadorPandas:
    """Avalia expressões AST validadas produzindo Series alinhadas ao índice do DataFrame."""

    def avaliar_sequencia(
        self,
        expressoes: tuple[ExpressaoValidada, ...],
        dados: pd.DataFrame,
    ) -> pd.Series:
        """Executa uma ou mais expressões em sequência, encadeando o resultado via `valor`."""
        valor_anterior: pd.Series | None = None
        for expr in expressoes:
            resultado = self._avaliar_no(expr.arvore.body, dados, valor_anterior)
            if not isinstance(resultado, pd.Series):
                raise ErroExpressaoInvalida(
                    f"Expressão '{expr.texto}' deve resultar em pandas.Series."
                )
            if not resultado.index.equals(dados.index):
                raise ErroExpressaoInvalida(
                    f"Expressão '{expr.texto}' retornou Series desalinhada ao índice."
                )
            valor_anterior = resultado
        if valor_anterior is None:
            raise ErroExpressaoInvalida("Sequência de expressões não produziu resultado.")
        return valor_anterior

    def _avaliar_no(
        self,
        no: ast.AST,
        dados: pd.DataFrame,
        valor_anterior: pd.Series | None,
    ) -> object:
        if isinstance(no, ast.Constant):
            if no.value is None or isinstance(no.value, (bool, int, float)):
                return no.value
            raise ErroExpressaoInvalida(
                f"Constante inesperada em avaliação: {type(no.value).__name__}."
            )

        if isinstance(no, ast.Name):
            if no.id == "valor":
                if valor_anterior is None:
                    raise ErroExpressaoInvalida(
                        "Variável 'valor' indisponível na primeira expressão."
                    )
                return valor_anterior
            raise ErroExpressaoInvalida(
                f"Identificador '{no.id}' não pode ser avaliado diretamente."
            )

        if isinstance(no, ast.Subscript):
            assert isinstance(no.slice, ast.Constant) and isinstance(no.slice.value, str)
            coluna = no.slice.value
            if coluna not in dados.columns:
                raise ErroExpressaoInvalida(f"Coluna '{coluna}' não encontrada no DataFrame.")
            serie_col: object = dados[coluna]
            return serie_col

        if isinstance(no, ast.UnaryOp):
            operando = self._avaliar_no(no.operand, dados, valor_anterior)
            if isinstance(operando, (int, float)) and not isinstance(operando, bool):
                if isinstance(no.op, ast.UAdd):
                    return +operando
                if isinstance(no.op, ast.USub):
                    return -operando
            if isinstance(operando, pd.Series):
                if isinstance(no.op, ast.UAdd):
                    res_pos: object = +operando
                    return res_pos
                if isinstance(no.op, ast.USub):
                    res_neg: object = -operando
                    return res_neg
            raise ErroExpressaoInvalida("Operador unário exige operando numérico ou Series.")

        if isinstance(no, ast.BinOp):
            esq = self._avaliar_no(no.left, dados, valor_anterior)
            dir_ = self._avaliar_no(no.right, dados, valor_anterior)
            return self._aplicar_binop(no.op, esq, dir_)

        if isinstance(no, ast.Compare):
            esq = self._avaliar_no(no.left, dados, valor_anterior)
            dir_ = self._avaliar_no(no.comparators[0], dados, valor_anterior)
            return self._aplicar_comparacao(no.ops[0], esq, dir_)

        if isinstance(no, ast.Call):
            return self._avaliar_chamada(no, dados, valor_anterior)

        raise ErroExpressaoInvalida(f"Nó AST não suportado em Pandas: {type(no).__name__}.")

    def _avaliar_chamada(
        self,
        no: ast.Call,
        dados: pd.DataFrame,
        valor_anterior: pd.Series | None,
    ) -> pd.Series:
        assert isinstance(no.func, ast.Attribute)
        metodo = no.func.attr
        receptor = no.func.value

        if isinstance(receptor, ast.Name) and receptor.id == "np" and metodo == "log1p":
            arg_val = self._avaliar_no(no.args[0], dados, valor_anterior)
            if not isinstance(arg_val, pd.Series):
                raise ErroExpressaoInvalida("np.log1p exige uma pandas.Series.")
            serie_float = arg_val.astype("float64")
            nao_nulos = serie_float.dropna()
            if not nao_nulos.empty and bool((nao_nulos <= -1.0).any()):
                raise ErroDominioAtributo(
                    "Domínio inválido para np.log1p: existem valores <= -1."
                )
            resultado_np = np.log1p(serie_float)
            return pd.Series(resultado_np, index=dados.index, dtype="float64")

        if (
            metodo == "total_seconds"
            and isinstance(receptor, ast.Attribute)
            and receptor.attr == "dt"
        ):
            serie_dt = self._avaliar_no(receptor.value, dados, valor_anterior)
            if not isinstance(serie_dt, pd.Series):
                raise ErroExpressaoInvalida("dt.total_seconds() exige pandas.Series timedelta.")
            return serie_dt.dt.total_seconds().astype("float64")

        serie_base = self._avaliar_no(receptor, dados, valor_anterior)
        if not isinstance(serie_base, pd.Series):
            raise ErroExpressaoInvalida(f"Receptor de '.{metodo}()' deve ser pandas.Series.")

        if metodo == "div":
            divisor = self._avaliar_no(no.args[0], dados, valor_anterior)
            serie_num = serie_base.astype("float64")
            if isinstance(divisor, pd.Series):
                divisor_float = divisor.astype("float64").where(divisor.astype("float64") != 0.0)
                return serie_num.div(divisor_float)
            if isinstance(divisor, (int, float)) and not isinstance(divisor, bool):
                if float(divisor) == 0.0:
                    return pd.Series(np.nan, index=dados.index, dtype="float64")
                return serie_num.div(float(divisor))
            raise ErroExpressaoInvalida("Divisor de .div() deve ser numérico ou Series.")

        if metodo == "where":
            cond = self._avaliar_no(no.args[0], dados, valor_anterior)
            if not isinstance(cond, pd.Series):
                raise ErroExpressaoInvalida("Condição de .where() deve ser pandas.Series booleana.")
            if len(no.args) == 1:
                return serie_base.where(cond.fillna(False))
            outro = self._avaliar_no(no.args[1], dados, valor_anterior)
            return serie_base.where(cond.fillna(False), outro)

        if metodo == "clip":
            limite_inf = self._avaliar_no(no.keywords[0].value, dados, valor_anterior)
            if not isinstance(limite_inf, (int, float)) or isinstance(limite_inf, bool):
                raise ErroExpressaoInvalida("Parâmetro 'lower' de .clip() deve ser numérico.")
            return serie_base.clip(lower=limite_inf)

        if metodo == "round":
            assert isinstance(no.args[0], ast.Constant) and isinstance(no.args[0].value, int)
            return serie_base.astype("float64").round(no.args[0].value)

        raise ErroExpressaoInvalida(f"Método Pandas não suportado: '.{metodo}()'.")

    @staticmethod
    def _aplicar_binop(op: ast.operator, esq: object, dir_: object) -> object:
        if esq is None or dir_ is None or isinstance(esq, bool) or isinstance(dir_, bool):
            raise ErroExpressaoInvalida("Operação aritmética exige operandos numéricos ou Series.")
        if not isinstance(esq, (pd.Series, int, float)) or not isinstance(
            dir_, (pd.Series, int, float)
        ):
            raise ErroExpressaoInvalida("Operandos incompatíveis para operação aritmética.")

        if isinstance(op, ast.Add):
            soma: object = esq + dir_
            return soma
        if isinstance(op, ast.Sub):
            sub: object = esq - dir_
            return sub
        if isinstance(op, ast.Mult):
            mult: object = esq * dir_
            return mult
        if isinstance(op, ast.Div):
            if isinstance(dir_, (int, float)) and float(dir_) == 0.0:
                if isinstance(esq, pd.Series):
                    return pd.Series(np.nan, index=esq.index, dtype="float64")
                return None
            if isinstance(esq, pd.Series) and isinstance(dir_, pd.Series):
                div_f = dir_.astype("float64").where(dir_.astype("float64") != 0.0)
                div_res: object = esq.astype("float64").div(div_f)
                return div_res
            quoc: object = esq / dir_
            return quoc
        raise ErroExpressaoInvalida(f"Operador binário não suportado: {type(op).__name__}.")

    @staticmethod
    def _aplicar_comparacao(op: ast.cmpop, esq: object, dir_: object) -> object:
        if not isinstance(esq, (pd.Series, int, float)) or not isinstance(
            dir_, (pd.Series, int, float)
        ):
            raise ErroExpressaoInvalida("Operandos incompatíveis para comparação.")
        if isinstance(op, ast.Gt):
            res_gt: object = esq > dir_
            return res_gt
        if isinstance(op, ast.GtE):
            res_ge: object = esq >= dir_
            return res_ge
        if isinstance(op, ast.Lt):
            res_lt: object = esq < dir_
            return res_lt
        if isinstance(op, ast.LtE):
            res_le: object = esq <= dir_
            return res_le
        if isinstance(op, ast.Eq):
            res_eq: object = esq == dir_
            return res_eq
        if isinstance(op, ast.NotEq):
            res_ne: object = esq != dir_
            return res_ne
        raise ErroExpressaoInvalida(f"Comparador não suportado: {type(op).__name__}.")
