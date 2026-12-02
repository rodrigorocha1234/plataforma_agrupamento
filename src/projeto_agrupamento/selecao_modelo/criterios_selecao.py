"""Critérios configuráveis de seleção multicritério, normalização e desempate (Etapa 07)."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import final

import numpy as np
import pandas as pd
import yaml

from projeto_agrupamento.coleta_dados.excecoes_coleta import (
    ErroConfiguracao,
    ErroValidacaoContrato,
)


@final
@dataclass(frozen=True)
class ConfiguracaoSelecao:
    """Parâmetros validados de config/selecao.yaml."""

    peso_qualidade: float
    peso_interpretabilidade: float
    peso_estabilidade: float
    peso_custo: float
    peso_utilidade: float
    min_clusters_validos: int
    max_proporcao_ruido: float
    min_silhouette: float
    min_ari_estabilidade: float
    ordem_desempate: tuple[str, ...]
    nome_modelo_registry: str
    alias_campeao: str


def carregar_configuracao_selecao(caminho_yaml: Path) -> ConfiguracaoSelecao:
    """Lê e valida estritamente config/selecao.yaml (pesos devem somar 1.0)."""
    if not caminho_yaml.is_file():
        raise ErroConfiguracao(f"Arquivo de seleção ausente: {caminho_yaml}")
    bruto: object = yaml.safe_load(caminho_yaml.read_text(encoding="utf-8"))
    if not isinstance(bruto, dict) or "selecao" not in bruto or not isinstance(bruto["selecao"], dict):
        raise ErroConfiguracao("selecao.yaml deve conter a seção raiz 'selecao'.")
    sec = bruto["selecao"]
    pesos = sec.get("pesos")
    restr = sec.get("restricoes")
    desempate = sec.get("desempate")
    reg = sec.get("registro_mlflow")
    if not (
        isinstance(pesos, dict)
        and isinstance(restr, dict)
        and isinstance(desempate, list)
        and isinstance(reg, dict)
    ):
        raise ErroConfiguracao("Estrutura inválida em config/selecao.yaml.")

    p_qual = float(pesos["qualidade"])
    p_interp = float(pesos["interpretabilidade"])
    p_est = float(pesos["estabilidade"])
    p_custo = float(pesos["custo"])
    p_util = float(pesos["utilidade"])
    soma = p_qual + p_interp + p_est + p_custo + p_util
    if not math.isclose(soma, 1.0, abs_tol=1e-6):
        raise ErroConfiguracao(f"Pesos de seleção devem somar 1.0 (encontrado: {soma:.6f}).")

    return ConfiguracaoSelecao(
        peso_qualidade=p_qual,
        peso_interpretabilidade=p_interp,
        peso_estabilidade=p_est,
        peso_custo=p_custo,
        peso_utilidade=p_util,
        min_clusters_validos=int(restr["min_clusters_validos"]),
        max_proporcao_ruido=float(restr["max_proporcao_ruido"]),
        min_silhouette=float(restr["min_silhouette"]),
        min_ari_estabilidade=float(restr["min_ari_estabilidade"]),
        ordem_desempate=tuple(str(item) for item in desempate),
        nome_modelo_registry=str(reg["nome_modelo"]),
        alias_campeao=str(reg["alias_campeao"]),
    )


def _normalizar_minmax(valores: pd.Series, maior_melhor: bool = True) -> pd.Series:
    arr = valores.astype("float64")
    valido = arr.dropna()
    if valido.empty:
        return pd.Series(0.0, index=arr.index, dtype="float64")
    vmin = float(valido.min())
    vmax = float(valido.max())
    if math.isclose(vmax, vmin, abs_tol=1e-12):
        return pd.Series(1.0, index=arr.index, dtype="float64")
    norm = (arr - vmin) / (vmax - vmin)
    if not maior_melhor:
        norm = 1.0 - norm
    return norm.fillna(0.0).clip(lower=0.0, upper=1.0)


def pontuar_e_selecionar_modelos(
    df_comparacao: pd.DataFrame,
    config: ConfiguracaoSelecao,
) -> pd.DataFrame:
    """Normaliza critérios, aplica restrições de evidência e ordena candidatos com desempate."""
    if df_comparacao.empty:
        raise ErroValidacaoContrato("Tabela de comparação vazia; impossível promover modelo.")

    df = df_comparacao.copy().reset_index(drop=True)

    # 1. Qualidade (35%): média normalizada de Silhouette, 1/(1+DB) e Calinski-Harabasz
    norm_sil = _normalizar_minmax(df["silhouette_espaco_comum"], maior_melhor=True)
    db_inv = 1.0 / (1.0 + df["davies_bouldin_espaco_comum"].astype("float64"))
    norm_db = _normalizar_minmax(db_inv, maior_melhor=True)
    norm_ch = _normalizar_minmax(df["calinski_harabasz_espaco_comum"], maior_melhor=True)
    nota_qualidade = ((norm_sil + norm_db + norm_ch) / 3.0).round(6)

    # 2. Interpretabilidade (25%): favorece 3-4 perfis claros e penaliza ruído excessivo
    notas_interp: list[float] = []
    for n_cl, prop_ruido in zip(
        df["n_clusters_validos"], df["proporcao_ruido"], strict=True
    ):
        k = int(n_cl)
        ruido = float(prop_ruido)
        if k == 4:
            base = 1.0
        elif k == 3:
            base = 0.90
        elif k == 5:
            base = 0.75
        elif k == 2:
            base = 0.50
        else:
            base = 0.30
        penalidade = min(0.5, ruido * 2.0)
        notas_interp.append(round(max(0.0, base - penalidade), 6))
    nota_interpretabilidade = pd.Series(notas_interp, index=df.index, dtype="float64")

    # 3. Estabilidade (20%): ARI médio penalizado levemente pelo desvio padrão
    ari_med = df["ari_medio_estabilidade"].astype("float64").fillna(0.0).clip(lower=0.0, upper=1.0)
    ari_std = df["ari_desvio_padrao"].astype("float64").fillna(0.0).clip(lower=0.0, upper=1.0)
    nota_estabilidade = (ari_med - 0.5 * ari_std).clip(lower=0.0, upper=1.0).round(6)

    # 4. Custo (10%): menor tempo -> maior nota
    nota_custo = _normalizar_minmax(df["tempo_estabilidade_ms"], maior_melhor=False).round(6)

    # 5. Utilidade operacional (10%): inferência nativa (predict) vs transdutivo
    nota_utilidade = pd.Series(
        np.where(df["suporta_predict"].astype("bool"), 1.0, 0.4),
        index=df.index,
        dtype="float64",
    )

    pontuacao_final = (
        config.peso_qualidade * nota_qualidade
        + config.peso_interpretabilidade * nota_interpretabilidade
        + config.peso_estabilidade * nota_estabilidade
        + config.peso_custo * nota_custo
        + config.peso_utilidade * nota_utilidade
    ).round(6)

    # Restrições obrigatórias (sem promoção sem evidências válidas)
    elegivel = (
        df["silhouette_espaco_comum"].notna()
        & df["ari_medio_estabilidade"].notna()
        & (df["n_clusters_validos"].astype("int64") >= config.min_clusters_validos)
        & (df["proporcao_ruido"].astype("float64") <= config.max_proporcao_ruido)
        & (df["silhouette_espaco_comum"].astype("float64") >= config.min_silhouette)
        & (df["ari_medio_estabilidade"].astype("float64") >= config.min_ari_estabilidade)
    )

    df_pontuado = df.assign(
        nota_qualidade=nota_qualidade,
        nota_interpretabilidade=nota_interpretabilidade,
        nota_estabilidade=nota_estabilidade,
        nota_custo=nota_custo,
        nota_utilidade=nota_utilidade,
        pontuacao_final=pontuacao_final,
        elegivel=elegivel,
    )

    if not bool(df_pontuado["elegivel"].any()):
        raise ErroValidacaoContrato(
            "Nenhum modelo atingiu as restrições mínimas de evidência para promoção."
        )

    mapa_desempate: dict[str, str] = {
        "estabilidade": "nota_estabilidade",
        "qualidade": "nota_qualidade",
        "interpretabilidade": "nota_interpretabilidade",
        "custo": "nota_custo",
        "utilidade": "nota_utilidade",
    }
    colunas_ordenacao = ["elegivel", "pontuacao_final"] + [
        mapa_desempate[c] for c in config.ordem_desempate if c in mapa_desempate
    ]
    df_ordenado = df_pontuado.sort_values(
        by=colunas_ordenacao,
        ascending=[False] * len(colunas_ordenacao),
        kind="mergesort",
    ).reset_index(drop=True)

    ranking = list(range(1, len(df_ordenado) + 1))
    selecionado = [idx == 0 for idx in range(len(df_ordenado))]
    return df_ordenado.assign(ranking=ranking, selecionado=selecionado)

