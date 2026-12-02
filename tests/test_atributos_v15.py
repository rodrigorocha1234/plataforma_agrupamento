"""Testes unitários e de contrato V1.5: AST restrita, 1/2/3+ expressões, paridade e segurança."""

import io
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from projeto_agrupamento.engenharia_atributos.excecoes_atributos import (
    ErroDependenciaAtributo,
    ErroDominioAtributo,
    ErroExpressaoInvalida,
)
from projeto_agrupamento.engenharia_atributos.motor_atributos import MotorAtributos
from projeto_agrupamento.engenharia_atributos.validador_ast import validar_expressao_restrita
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    ConfiguracaoAtributos,
    ExpressoesPorMotor,
    ItemCriacaoAtributo,
    ItemTransformacaoAtributo,
    MotorProcessamento,
)
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao

DIRETORIO_RAIZ = Path(__file__).resolve().parents[1]
DIRETORIO_CONFIG = DIRETORIO_RAIZ / "config"


def _parquet_teste_bytes(
    incluir_idade_negativa: bool = False,
    incluir_log_invalido: bool = False,
) -> bytes:
    coleta = datetime(2026, 12, 1, 21, 0, 0, tzinfo=timezone.utc)
    pub_1 = datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc)  # 0.5 dia (testa clip lower=1)
    pub_2 = datetime(2026, 11, 21, 21, 0, 0, tzinfo=timezone.utc)  # 10 dias exatos
    pub_3 = (
        datetime(2026, 12, 2, 21, 0, 0, tzinfo=timezone.utc)
        if incluir_idade_negativa
        else datetime(2026, 11, 1, 21, 0, 0, tzinfo=timezone.utc)
    )
    df = pd.DataFrame(
        {
            "video_id": ["V1", "V2", "V3", "V4"],
            "channel_id": ["C1", "C1", "C2", "C2"],
            "published_at": pd.Series([pub_1, pub_2, pub_3, pub_2], dtype="datetime64[us, UTC]"),
            "collected_at": pd.Series([coleta, coleta, coleta, coleta], dtype="datetime64[us, UTC]"),
            "duration_seconds": pd.Series([120, 600, 900, None], dtype="Int64"),
            "view_count": pd.Series(
                [1000, 0, -2 if incluir_log_invalido else 5000, None], dtype="Int64"
            ),
            "like_count": pd.Series([50, 0, 250, 10], dtype="Int64"),
            "comment_count": pd.Series([10, 0, 50, 2], dtype="Int64"),
            "subscriber_count": pd.Series([10000, 0, 20000, None], dtype="Int64"),
        }
    )
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def test_paridade_todos_seis_atributos_e_seis_transformacoes_yaml() -> None:
    """Habilita todos os itens de atributos.yaml e valida paridade exata Pandas vs Polars."""
    leitor = LeitorConfiguracao(DIRETORIO_CONFIG)
    cfg_proc = leitor.carregar_processamento()
    cfg_atr_base = leitor.carregar_atributos()

    cfg_todos = replace(
        cfg_atr_base,
        atributos_criacao=tuple(replace(i, habilitado=True) for i in cfg_atr_base.atributos_criacao),
        transformacoes=tuple(replace(t, habilitado=True) for t in cfg_atr_base.transformacoes),
    )
    entrada = _parquet_teste_bytes()
    motor = MotorAtributos()
    res_pd = motor.executar_em_bytes(entrada, "pandas", cfg_todos, cfg_proc)
    res_pl = motor.executar_em_bytes(entrada, "polars", cfg_todos, cfg_proc)

    assert res_pd.colunas_finais == res_pl.colunas_finais
    assert len(res_pd.itens_executados) == 12
    assert len(res_pl.itens_executados) == 12

    df_pd = pd.read_parquet(io.BytesIO(res_pd.features_parquet))
    df_pl = pl.read_parquet(io.BytesIO(res_pl.features_parquet)).to_pandas()

    colunas_novas = [
        "video_age_days",
        "engagement_rate",
        "like_rate",
        "comment_rate",
        "views_per_day",
        "views_subscribers_ratio",
        "log_views",
        "log_likes",
        "log_comments",
        "duration_minutes",
        "engagement_percent",
        "log_views_arredondado",
    ]
    for col in colunas_novas:
        arr_pd = df_pd[col].astype("float64").to_numpy()
        arr_pl = df_pl[col].astype("float64").to_numpy()
        assert np.array_equal(np.isnan(arr_pd), np.isnan(arr_pl)), f"Nulos divergem em {col}"
        validos = ~np.isnan(arr_pd)
        assert np.allclose(arr_pd[validos], arr_pl[validos], rtol=1e-9, atol=1e-9), col

    # Confirma regras de domínio: idade fracionária 0.5 dia, clip lower=1 em views_per_day e div/0 -> nulo
    assert np.isclose(float(df_pd.loc[0, "video_age_days"]), 0.5)
    assert np.isclose(float(df_pd.loc[0, "views_per_day"]), 1000.0)
    assert np.isclose(float(df_pd.loc[0, "engagement_rate"]), 0.06)
    assert pd.isna(df_pd.loc[1, "engagement_rate"])  # view_count == 0 -> nulo
    assert pd.isna(df_pd.loc[3, "engagement_rate"])  # view_count == None -> nulo
    assert res_pd.conjuntos_features["FS06"]["aplicavel"] is False
    assert res_pd.conjuntos_features["FS06"]["status"] == "nao_aplicavel_flag_desligada"


@pytest.mark.parametrize("motor_nome", ["pandas", "polars"])
def test_encadeamento_tres_expressoes_criacao_e_transformacao(
    motor_nome: MotorProcessamento,
) -> None:
    """Valida encadeamento de 3 expressões via `valor` sem criar colunas intermediárias."""
    leitor = LeitorConfiguracao(DIRETORIO_CONFIG)
    cfg_proc = leitor.carregar_processamento()
    cfg_base = leitor.carregar_atributos()

    cfg_3expr = ConfiguracaoAtributos(
        criacao_habilitada=True,
        divisao_por_zero="nulo",
        atributos_criacao=(
            ItemCriacaoAtributo(
                nome="indice_interacao_3passos",
                habilitado=True,
                dependencias=("like_count", "comment_count", "view_count"),
                expressoes=ExpressoesPorMotor(
                    pandas=(
                        'dados["like_count"] + dados["comment_count"] * 2',
                        'valor.div(dados["view_count"].where(dados["view_count"] > 0))',
                        "valor.round(4)",
                    ),
                    polars=(
                        'pl.col("like_count") + pl.col("comment_count") * 2',
                        'pl.when(pl.col("view_count") > 0).then(valor / pl.col("view_count")).otherwise(None)',
                        "valor.round(4)",
                    ),
                ),
            ),
        ),
        transformacao_habilitada=True,
        transformacoes=(
            ItemTransformacaoAtributo(
                entrada="view_count",
                saida="log_views_3passos",
                habilitado=True,
                dependencias=("view_count",),
                expressoes=ExpressoesPorMotor(
                    pandas=(
                        'np.log1p(dados["view_count"])',
                        "valor * 10",
                        "valor.round(2)",
                    ),
                    polars=(
                        'pl.col("view_count").log1p()',
                        "valor * 10",
                        "valor.round(2)",
                    ),
                ),
            ),
        ),
        reducao_dimensional=cfg_base.reducao_dimensional,
    )

    res = MotorAtributos().executar_em_bytes(_parquet_teste_bytes(), motor_nome, cfg_3expr, cfg_proc)
    assert "valor" not in res.colunas_finais
    assert "indice_interacao_3passos" in res.colunas_finais
    assert "log_views_3passos" in res.colunas_finais
    df = pd.read_parquet(io.BytesIO(res.features_parquet))
    assert np.isclose(float(df.loc[0, "indice_interacao_3passos"]), 0.07)
    assert np.isclose(float(df.loc[0, "log_views_3passos"]), round(float(np.log1p(1000)) * 10, 2))


@pytest.mark.parametrize("motor_nome", ["pandas", "polars"])
def test_secoes_desabilitadas_ou_listas_vazias(motor_nome: MotorProcessamento) -> None:
    """Seções desabilitadas ou vazias não executam nem criam colunas."""
    leitor = LeitorConfiguracao(DIRETORIO_CONFIG)
    cfg_proc = leitor.carregar_processamento()
    cfg_base = leitor.carregar_atributos()
    cfg_vazia = replace(
        cfg_base,
        criacao_habilitada=False,
        transformacao_habilitada=True,
        transformacoes=(),
    )
    res = MotorAtributos().executar_em_bytes(_parquet_teste_bytes(), motor_nome, cfg_vazia, cfg_proc)
    assert len(res.itens_executados) == 0


@pytest.mark.parametrize(
    ("motor_nome", "expressao"),
    [
        ("pandas", '__import__("os").system("echo hi")'),
        ("pandas", 'eval("1 + 1")'),
        ("pandas", 'open("/etc/passwd")'),
        ("pandas", 'dados["view_count"].__class__'),
        ("pandas", 'dados["view_count"].mean()'),
        ("pandas", "(lambda x: x)(1)"),
        ("pandas", '[x for x in dados["view_count"]]'),
        ("polars", 'pl.col("view_count").__dict__'),
        ("polars", 'pl.read_parquet("/tmp/x.parquet")'),
    ],
)
def test_seguranca_ast_bloqueia_expressoes_indevidas(
    motor_nome: MotorProcessamento,
    expressao: str,
) -> None:
    """Validador AST deve bloquear qualquer tentativa de código arbitrário ou método fora da allowlist."""
    with pytest.raises(ErroExpressaoInvalida):
        validar_expressao_restrita(expressao, motor=motor_nome, permitir_valor=True)


def test_valor_proibido_na_primeira_expressao() -> None:
    """`valor` não existe na primeira expressão do atributo."""
    with pytest.raises(ErroExpressaoInvalida, match="primeira expressão"):
        validar_expressao_restrita("valor * 2", motor="pandas", permitir_valor=False)


def test_dependencia_desabilitada_bloqueada() -> None:
    """Referenciar atributo desabilitado deve falhar antes da execução."""
    leitor = LeitorConfiguracao(DIRETORIO_CONFIG)
    cfg_proc = leitor.carregar_processamento()
    cfg_base = leitor.carregar_atributos()
    # Habilita views_per_day mas desabilita video_age_days (sua dependência)
    novos_atr = tuple(
        replace(i, habilitado=(i.nome == "views_per_day"))
        for i in cfg_base.atributos_criacao
    )
    cfg_inv = replace(cfg_base, atributos_criacao=novos_atr, transformacao_habilitada=False)
    with pytest.raises(ErroDependenciaAtributo, match="desabilitado"):
        MotorAtributos().executar_em_bytes(_parquet_teste_bytes(), "pandas", cfg_inv, cfg_proc)


@pytest.mark.parametrize("motor_nome", ["pandas", "polars"])
def test_dominio_idade_negativa_e_log1p_invalido(motor_nome: MotorProcessamento) -> None:
    """Rejeita idade negativa em video_age_days e valores <= -1 em log1p."""
    leitor = LeitorConfiguracao(DIRETORIO_CONFIG)
    cfg_proc = leitor.carregar_processamento()
    cfg_atr = leitor.carregar_atributos()

    with pytest.raises(ErroDominioAtributo, match="Idade de vídeo negativa"):
        MotorAtributos().executar_em_bytes(
            _parquet_teste_bytes(incluir_idade_negativa=True),
            motor_nome,
            cfg_atr,
            cfg_proc,
        )

    with pytest.raises(ErroDominioAtributo, match="log1p"):
        MotorAtributos().executar_em_bytes(
            _parquet_teste_bytes(incluir_log_invalido=True),
            motor_nome,
            cfg_atr,
            cfg_proc,
        )


def test_sem_eval_ou_exec_no_modulo_atributos() -> None:
    """Confirma proibição absoluta de eval() e exec() no interpretador AST."""
    pasta = DIRETORIO_RAIZ / "src" / "projeto_agrupamento" / "engenharia_atributos"
    for arquivo in pasta.rglob("*.py"):
        texto = arquivo.read_text(encoding="utf-8")
        assert "eval(" not in texto, f"Uso proibido de eval() em {arquivo}"
        assert "exec(" not in texto, f"Uso proibido de exec() em {arquivo}"

