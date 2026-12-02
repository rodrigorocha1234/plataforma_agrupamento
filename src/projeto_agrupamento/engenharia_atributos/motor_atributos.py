"""Motor de engenharia de atributos V1.5 e análise exploratória (EDA) em Pandas e Polars."""

import io
import math
from dataclasses import dataclass
from typing import Literal, final

import numpy as np
import pandas as pd
import polars as pl
from sklearn.preprocessing import StandardScaler

from projeto_agrupamento.engenharia_atributos.excecoes_atributos import (
    ErroDependenciaAtributo,
    ErroDominioAtributo,
    ErroExpressaoInvalida,
)
from projeto_agrupamento.engenharia_atributos.interpretador_pandas import InterpretadorPandas
from projeto_agrupamento.engenharia_atributos.interpretador_polars import InterpretadorPolars
from projeto_agrupamento.engenharia_atributos.validador_ast import (
    ORCAMENTO_MAXIMO_EXPRESSOES_EXECUCAO,
    ExpressaoValidada,
    calcular_hash_expressoes,
    validar_lista_expressoes,
)
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    ConfiguracaoAtributos,
    ConfiguracaoProcessamento,
    MotorProcessamento,
)


@final
@dataclass(frozen=True)
class ItemExecutadoAtributo:
    """Rastreabilidade de cada atributo criado ou transformado na execução."""

    secao: Literal["criacao_atributos", "transformacao_atributos"]
    coluna_saida: str
    dependencias: tuple[str, ...]
    quantidade_expressoes: int
    hash_expressoes_ativo: str
    hash_expressoes_pandas: str
    hash_expressoes_polars: str

    def para_dicionario(self) -> dict[str, object]:
        """Serializa metadados de rastreabilidade para manifesto JSON."""
        return {
            "secao": self.secao,
            "coluna_saida": self.coluna_saida,
            "dependencias": list(self.dependencias),
            "quantidade_expressoes": self.quantidade_expressoes,
            "hash_expressoes_ativo": self.hash_expressoes_ativo,
            "hash_expressoes_pandas": self.hash_expressoes_pandas,
            "hash_expressoes_polars": self.hash_expressoes_polars,
        }


@final
@dataclass(frozen=True)
class ResultadoEngenhariaAtributos:
    """Resultado imutável da Etapa 04 em memória (Parquet, rastreabilidade e EDA)."""

    motor: MotorProcessamento
    features_parquet: bytes
    quantidade_registros: int
    colunas_finais: tuple[str, ...]
    itens_executados: tuple[ItemExecutadoAtributo, ...]
    conjuntos_features: dict[str, dict[str, object]]
    relatorio_eda: dict[str, object]


@final
@dataclass(frozen=True)
class _PlanoItem:
    secao: Literal["criacao_atributos", "transformacao_atributos"]
    coluna_saida: str
    dependencias: tuple[str, ...]
    expressoes_pandas: tuple[ExpressaoValidada, ...]
    expressoes_polars: tuple[ExpressaoValidada, ...]
    hash_pandas: str
    hash_polars: str


@final
class MotorAtributos:
    """Executa criação e transformação V1.5 no motor configurado e calcula relatório EDA."""

    def __init__(self) -> None:
        self._interp_pandas = InterpretadorPandas()
        self._interp_polars = InterpretadorPolars()

    def executar_em_bytes(
        self,
        integrado_parquet: bytes,
        motor: MotorProcessamento,
        config_atributos: ConfiguracaoAtributos,
        config_processamento: ConfiguracaoProcessamento,
    ) -> ResultadoEngenhariaAtributos:
        """Lê Parquet Silver integrado em memória, aplica V1.5 no motor ativo e gera EDA."""
        if motor == "pandas":
            df_pd = pd.read_parquet(io.BytesIO(integrado_parquet))
            colunas_iniciais = tuple(str(c) for c in df_pd.columns)
            plano = self._planejar_e_validar(colunas_iniciais, config_atributos)
            df_saida, rastreio = self._executar_pandas(df_pd, plano)
            self._validar_saidas_pandas(df_saida, plano)
            features_bytes = self._serializar_pandas(df_saida, config_processamento)
            colunas_finais = tuple(str(c) for c in df_saida.columns)
            eda = self._calcular_eda(df_saida)
            qtd = int(len(df_saida))
        else:
            lf_pl = pl.read_parquet(io.BytesIO(integrado_parquet)).lazy()
            colunas_iniciais = tuple(lf_pl.collect_schema().names())
            plano = self._planejar_e_validar(colunas_iniciais, config_atributos)
            lf_saida, rastreio = self._executar_polars(lf_pl, plano)
            df_pl = lf_saida.collect()
            self._validar_saidas_polars(df_pl, plano)
            features_bytes = self._serializar_polars(df_pl, config_processamento)
            colunas_finais = tuple(df_pl.columns)
            eda = self._calcular_eda(df_pl.to_pandas())
            qtd = df_pl.height

        conjuntos = self._definir_conjuntos_features(
            colunas_disponiveis=frozenset(colunas_finais),
            config_atributos=config_atributos,
            config_processamento=config_processamento,
        )
        return ResultadoEngenhariaAtributos(
            motor=motor,
            features_parquet=features_bytes,
            quantidade_registros=qtd,
            colunas_finais=colunas_finais,
            itens_executados=rastreio,
            conjuntos_features=conjuntos,
            relatorio_eda=eda,
        )

    def _planejar_e_validar(
        self,
        colunas_iniciais: tuple[str, ...],
        config: ConfiguracaoAtributos,
    ) -> tuple[_PlanoItem, ...]:
        """Valida AST de ambos os motores, dependências, colisões e orçamento sem executar."""
        disponiveis: set[str] = set(colunas_iniciais)
        desabilitados: set[str] = set()
        plano: list[_PlanoItem] = []
        total_expressoes = 0

        if config.criacao_habilitada:
            for item in config.atributos_criacao:
                expr_pd = validar_lista_expressoes(item.expressoes.pandas, "pandas")
                expr_pl = validar_lista_expressoes(item.expressoes.polars, "polars")
                if not item.habilitado:
                    desabilitados.add(item.nome)
                    continue
                self._validar_item_no_plano(
                    coluna_saida=item.nome,
                    dependencias=item.dependencias,
                    expr_pd=expr_pd,
                    expr_pl=expr_pl,
                    disponiveis=disponiveis,
                    desabilitados=desabilitados,
                )
                total_expressoes += len(expr_pd) + len(expr_pl)
                plano.append(
                    _PlanoItem(
                        secao="criacao_atributos",
                        coluna_saida=item.nome,
                        dependencias=item.dependencias,
                        expressoes_pandas=expr_pd,
                        expressoes_polars=expr_pl,
                        hash_pandas=calcular_hash_expressoes(item.expressoes.pandas),
                        hash_polars=calcular_hash_expressoes(item.expressoes.polars),
                    )
                )
                disponiveis.add(item.nome)
        else:
            desabilitados.update(item.nome for item in config.atributos_criacao)

        if config.transformacao_habilitada:
            for item_t in config.transformacoes:
                expr_pd = validar_lista_expressoes(item_t.expressoes.pandas, "pandas")
                expr_pl = validar_lista_expressoes(item_t.expressoes.polars, "polars")
                if not item_t.habilitado:
                    desabilitados.add(item_t.saida)
                    continue
                if item_t.entrada not in item_t.dependencias:
                    raise ErroDependenciaAtributo(
                        f"Transformação '{item_t.saida}' deve listar entrada '{item_t.entrada}' "
                        "em dependencias."
                    )
                self._validar_item_no_plano(
                    coluna_saida=item_t.saida,
                    dependencias=item_t.dependencias,
                    expr_pd=expr_pd,
                    expr_pl=expr_pl,
                    disponiveis=disponiveis,
                    desabilitados=desabilitados,
                )
                total_expressoes += len(expr_pd) + len(expr_pl)
                plano.append(
                    _PlanoItem(
                        secao="transformacao_atributos",
                        coluna_saida=item_t.saida,
                        dependencias=item_t.dependencias,
                        expressoes_pandas=expr_pd,
                        expressoes_polars=expr_pl,
                        hash_pandas=calcular_hash_expressoes(item_t.expressoes.pandas),
                        hash_polars=calcular_hash_expressoes(item_t.expressoes.polars),
                    )
                )
                disponiveis.add(item_t.saida)

        if total_expressoes > ORCAMENTO_MAXIMO_EXPRESSOES_EXECUCAO:
            raise ErroExpressaoInvalida(
                f"Orçamento máximo de expressões excedido ({ORCAMENTO_MAXIMO_EXPRESSOES_EXECUCAO})."
            )
        return tuple(plano)

    @staticmethod
    def _validar_item_no_plano(
        coluna_saida: str,
        dependencias: tuple[str, ...],
        expr_pd: tuple[ExpressaoValidada, ...],
        expr_pl: tuple[ExpressaoValidada, ...],
        disponiveis: set[str],
        desabilitados: set[str],
    ) -> None:
        if coluna_saida in disponiveis:
            raise ErroDependenciaAtributo(
                f"Colisão de coluna: '{coluna_saida}' já existe e não pode ser sobrescrita."
            )
        if coluna_saida in dependencias:
            raise ErroDependenciaAtributo(
                f"Ciclo detectado: '{coluna_saida}' referencia a si mesmo."
            )
        refs_pd: set[str] = set().union(*(e.colunas_referenciadas for e in expr_pd))
        refs_pl: set[str] = set().union(*(e.colunas_referenciadas for e in expr_pl))
        deps_set = set(dependencias)

        for nome_motor, refs in (("pandas", refs_pd), ("polars", refs_pl)):
            nao_declaradas = refs - deps_set
            if nao_declaradas:
                lista = ", ".join(sorted(nao_declaradas))
                raise ErroDependenciaAtributo(
                    f"Item '{coluna_saida}' ({nome_motor}) referencia coluna(s) fora de "
                    f"dependencias: {lista}."
                )

        for dep in dependencias:
            if dep in desabilitados:
                raise ErroDependenciaAtributo(
                    f"Item '{coluna_saida}' depende de '{dep}', que está desabilitado."
                )
            if dep not in disponiveis:
                raise ErroDependenciaAtributo(
                    f"Dependência ausente ou futura '{dep}' exigida por '{coluna_saida}'."
                )

    def _executar_pandas(
        self,
        df: pd.DataFrame,
        plano: tuple[_PlanoItem, ...],
    ) -> tuple[pd.DataFrame, tuple[ItemExecutadoAtributo, ...]]:
        atual = df.copy()
        rastreio: list[ItemExecutadoAtributo] = []
        for item in plano:
            serie = self._interp_pandas.avaliar_sequencia(item.expressoes_pandas, atual)
            atual = atual.assign(**{item.coluna_saida: serie})
            rastreio.append(
                ItemExecutadoAtributo(
                    secao=item.secao,
                    coluna_saida=item.coluna_saida,
                    dependencias=item.dependencias,
                    quantidade_expressoes=len(item.expressoes_pandas),
                    hash_expressoes_ativo=item.hash_pandas,
                    hash_expressoes_pandas=item.hash_pandas,
                    hash_expressoes_polars=item.hash_polars,
                )
            )
        return atual, tuple(rastreio)

    def _executar_polars(
        self,
        lf: pl.LazyFrame,
        plano: tuple[_PlanoItem, ...],
    ) -> tuple[pl.LazyFrame, tuple[ItemExecutadoAtributo, ...]]:
        atual = lf
        rastreio: list[ItemExecutadoAtributo] = []
        for item in plano:
            expr_final, usa_log1p = self._interp_polars.avaliar_sequencia(item.expressoes_polars)
            if usa_log1p:
                # Valida domínio estrito x > -1 para colunas referenciadas antes de log1p
                for dep in item.dependencias:
                    min_val = atual.select(pl.col(dep).min()).collect().item()
                    if isinstance(min_val, (int, float)) and float(min_val) <= -1.0:
                        raise ErroDominioAtributo(
                            f"Domínio inválido para log1p em '{item.coluna_saida}': "
                            f"coluna '{dep}' possui valor <= -1 ({min_val})."
                        )
            atual = atual.with_columns(expr_final.alias(item.coluna_saida))
            rastreio.append(
                ItemExecutadoAtributo(
                    secao=item.secao,
                    coluna_saida=item.coluna_saida,
                    dependencias=item.dependencias,
                    quantidade_expressoes=len(item.expressoes_polars),
                    hash_expressoes_ativo=item.hash_polars,
                    hash_expressoes_pandas=item.hash_pandas,
                    hash_expressoes_polars=item.hash_polars,
                )
            )
        return atual, tuple(rastreio)

    @staticmethod
    def _validar_saidas_pandas(df: pd.DataFrame, plano: tuple[_PlanoItem, ...]) -> None:
        for item in plano:
            serie = df[item.coluna_saida].astype("float64")
            valores = serie.to_numpy(dtype=np.float64, na_value=np.nan)
            if bool(np.isinf(valores).any()):
                raise ErroDominioAtributo(
                    f"Coluna '{item.coluna_saida}' contém valores infinitos."
                )
            if item.coluna_saida == "video_age_days":
                nao_nulos = serie.dropna()
                if not nao_nulos.empty and bool((nao_nulos < 0.0).any()):
                    raise ErroDominioAtributo("Idade de vídeo negativa detectada em video_age_days.")

    @staticmethod
    def _validar_saidas_polars(df: pl.DataFrame, plano: tuple[_PlanoItem, ...]) -> None:
        for item in plano:
            col = df[item.coluna_saida].cast(pl.Float64())
            if int(col.is_infinite().sum()) > 0:
                raise ErroDominioAtributo(
                    f"Coluna '{item.coluna_saida}' contém valores infinitos."
                )
            if item.coluna_saida == "video_age_days":
                min_idade = col.min()
                if isinstance(min_idade, (int, float)) and float(min_idade) < 0.0:
                    raise ErroDominioAtributo("Idade de vídeo negativa detectada em video_age_days.")

    @staticmethod
    def _serializar_pandas(df: pd.DataFrame, config: ConfiguracaoProcessamento) -> bytes:
        buffer = io.BytesIO()
        comp: str | None = None if config.compressao_pandas == "none" else config.compressao_pandas
        df.to_parquet(buffer, index=False, compression=comp)
        return buffer.getvalue()

    @staticmethod
    def _serializar_polars(df: pl.DataFrame, config: ConfiguracaoProcessamento) -> bytes:
        buffer = io.BytesIO()
        comp: Literal["uncompressed", "snappy", "gzip", "zstd"] = (
            "uncompressed" if config.compressao_polars == "none" else config.compressao_polars
        )
        df.write_parquet(buffer, compression=comp)
        return buffer.getvalue()

    @staticmethod
    def _definir_conjuntos_features(
        colunas_disponiveis: frozenset[str],
        config_atributos: ConfiguracaoAtributos,
        config_processamento: ConfiguracaoProcessamento,
    ) -> dict[str, dict[str, object]]:
        selecionadas_yaml = list(config_processamento.pre_processamento.atributos.incluir)
        definicoes_base: dict[str, list[str]] = {
            "FS01": ["view_count", "like_count"],
            "FS02": ["view_count", "like_count", "comment_count"],
            "FS03": ["log_views", "engagement_rate"],
            "FS04": ["views_per_day", "like_rate", "comment_rate"],
            "FS05": selecionadas_yaml,
        }
        catalogo: dict[str, dict[str, object]] = {}
        for codigo, cols in definicoes_base.items():
            faltantes = [c for c in cols if c not in colunas_disponiveis]
            catalogo[codigo] = {
                "colunas": cols,
                "disponivel": len(faltantes) == 0,
                "colunas_faltantes": faltantes,
            }

        reducao = config_atributos.reducao_dimensional
        catalogo["FS06"] = {
            "colunas_base": selecionadas_yaml,
            "aplicavel": bool(reducao.habilitado and reducao.finalidade == "treinamento"),
            "status": (
                "aplicavel"
                if reducao.habilitado and reducao.finalidade == "treinamento"
                else "nao_aplicavel_flag_desligada"
            ),
            "classe": reducao.classe,
            "finalidade": reducao.finalidade,
            "parametros": dict(reducao.parametros),
        }
        return catalogo

    @staticmethod
    def _calcular_eda(df: pd.DataFrame) -> dict[str, object]:
        colunas_candidatas = [
            "view_count",
            "like_count",
            "comment_count",
            "duration_seconds",
            "subscriber_count",
            "video_age_days",
            "engagement_rate",
            "log_views",
            "like_rate",
            "comment_rate",
            "views_per_day",
            "views_subscribers_ratio",
        ]
        colunas_presentes = [c for c in colunas_candidatas if c in df.columns]
        estatisticas: dict[str, dict[str, float | int | None]] = {}
        for col in colunas_presentes:
            serie = df[col].astype("float64")
            valida = serie.dropna()
            if valida.empty:
                estatisticas[col] = {"contagem": 0, "nulos": int(serie.isna().sum())}
                continue
            skew_val = float(valida.skew())
            estatisticas[col] = {
                "contagem": int(valida.count()),
                "nulos": int(serie.isna().sum()),
                "media": round(float(valida.mean()), 6),
                "desvio_padrao": round(float(valida.std(ddof=1)), 6) if len(valida) > 1 else 0.0,
                "minimo": round(float(valida.min()), 6),
                "p25": round(float(valida.quantile(0.25)), 6),
                "mediana": round(float(valida.quantile(0.50)), 6),
                "p75": round(float(valida.quantile(0.75)), 6),
                "p95": round(float(valida.quantile(0.95)), 6),
                "p99": round(float(valida.quantile(0.99)), 6),
                "maximo": round(float(valida.max()), 6),
                "assimetria": round(skew_val, 6) if math.isfinite(skew_val) else None,
            }

        correlacao_pearson: dict[str, dict[str, float | None]] = {}
        correlacao_spearman: dict[str, dict[str, float | None]] = {}
        if len(colunas_presentes) >= 2:
            df_num = df[colunas_presentes].astype("float64")
            mat_p = df_num.corr(method="pearson")
            mat_s = df_num.corr(method="spearman")
            for c1 in colunas_presentes:
                correlacao_pearson[c1] = {
                    c2: (
                        round(float(mat_p.loc[c1, c2]), 4)
                        if pd.notna(mat_p.loc[c1, c2])
                        else None
                    )
                    for c2 in colunas_presentes
                }
                correlacao_spearman[c1] = {
                    c2: (
                        round(float(mat_s.loc[c1, c2]), 4)
                        if pd.notna(mat_s.loc[c1, c2])
                        else None
                    )
                    for c2 in colunas_presentes
                }

        estudo_distancia: dict[str, float] = {}
        if {"view_count", "engagement_rate", "log_views"}.issubset(df.columns):
            amostra = (
                df[["view_count", "engagement_rate", "log_views"]]
                .astype("float64")
                .dropna()
            )
            if len(amostra) >= 2:
                bruto = amostra[["view_count", "engagement_rate"]].to_numpy(dtype=np.float64)
                diff_bruto = bruto[1:] - bruto[:-1]
                peso_views_bruto = float(
                    np.mean((diff_bruto[:, 0] ** 2) / np.maximum(np.sum(diff_bruto**2, axis=1), 1e-12))
                )
                escalado = StandardScaler().fit_transform(
                    amostra[["log_views", "engagement_rate"]].to_numpy(dtype=np.float64)
                )
                diff_esc = escalado[1:] - escalado[:-1]
                peso_log_views_escalado = float(
                    np.mean((diff_esc[:, 0] ** 2) / np.maximum(np.sum(diff_esc**2, axis=1), 1e-12))
                )
                estudo_distancia = {
                    "contribuicao_view_count_distancia_bruta": round(peso_views_bruto, 6),
                    "contribuicao_log_views_distancia_padronizada": round(
                        peso_log_views_escalado, 6
                    ),
                }

        return {
            "total_registros": int(len(df)),
            "estatisticas_descritivas": estatisticas,
            "correlacao_pearson": correlacao_pearson,
            "correlacao_spearman": correlacao_spearman,
            "estudo_distancia_euclidiana": estudo_distancia,
        }

