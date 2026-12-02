"""Cálculo de PSI, KS, cluster drift, alinhamento de rótulos (húngaro) e geração de alertas."""

from dataclasses import dataclass
from typing import Literal, final

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.stats import ks_2samp
from sklearn.metrics import adjusted_rand_score

from projeto_agrupamento.monitoramento_modelo.configuracao_monitoramento import (
    ConfiguracaoMonitoramento,
)

SeveridadeAlerta = Literal["OK", "ATENCAO", "CRITICO"]


@final
@dataclass(frozen=True)
class AlertaMonitoramento:
    """Representa um alerta estruturado gerado a partir dos thresholds YAML."""

    categoria: str
    severidade: SeveridadeAlerta
    metrica: str
    valor_observado: float | None
    threshold: float
    mensagem: str

    def para_dicionario(self) -> dict[str, object]:
        """Serializa alerta para JSON."""
        return {
            "categoria": self.categoria,
            "severidade": self.severidade,
            "metrica": self.metrica,
            "valor_observado": self.valor_observado,
            "threshold": self.threshold,
            "mensagem": self.mensagem,
        }


def calcular_psi_numerico(
    referencia: NDArray[np.float64],
    atual: NDArray[np.float64],
    bins: int = 10,
) -> float | None:
    """Calcula Population Stability Index (PSI) usando quantis da baseline como cortes."""
    ref = referencia[np.isfinite(referencia)]
    atu = atual[np.isfinite(atual)]
    if len(ref) < 2 or len(atu) < 2:
        return None

    cortes = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
    if len(cortes) < 2:
        return 0.0
    cortes[0] = -np.inf
    cortes[-1] = np.inf

    hist_ref, _ = np.histogram(ref, bins=cortes)
    hist_atu, _ = np.histogram(atu, bins=cortes)

    eps = 1e-6
    p_ref = np.maximum(hist_ref / float(len(ref)), eps)
    p_atu = np.maximum(hist_atu / float(len(atu)), eps)
    psi = float(np.sum((p_atu - p_ref) * np.log(p_atu / p_ref)))
    return round(max(0.0, psi), 6)


def calcular_psi_categorico(
    rotulos_ref: NDArray[np.int64],
    rotulos_atu: NDArray[np.int64],
) -> float | None:
    """Calcula PSI discreto entre distribuições de clusters (baseline vs lote atual)."""
    if len(rotulos_ref) == 0 or len(rotulos_atu) == 0:
        return None
    categorias = np.union1d(np.unique(rotulos_ref), np.unique(rotulos_atu))
    eps = 1e-6
    psi = 0.0
    for cat in categorias:
        p_ref = max(float(np.mean(rotulos_ref == cat)), eps)
        p_atu = max(float(np.mean(rotulos_atu == cat)), eps)
        psi += (p_atu - p_ref) * float(np.log(p_atu / p_ref))
    return round(max(0.0, psi), 6)


def alinhar_rotulos_e_calcular_estabilidade(
    rotulos_ref: NDArray[np.int64],
    rotulos_atu: NDArray[np.int64],
) -> dict[str, object]:
    """Alinha IDs nominais via algoritmo húngaro (linear_sum_assignment) e calcula ARI."""
    if len(rotulos_ref) == 0 or len(rotulos_ref) != len(rotulos_atu):
        return {
            "ari": None,
            "acuracia_alinhada": None,
            "mapa_alinhamento": {},
        }

    unicos_ref = np.unique(rotulos_ref)
    unicos_atu = np.unique(rotulos_atu)
    matriz_cont = np.zeros((len(unicos_ref), len(unicos_atu)), dtype=np.int64)
    for i, r in enumerate(unicos_ref):
        for j, a in enumerate(unicos_atu):
            matriz_cont[i, j] = int(np.sum((rotulos_ref == r) & (rotulos_atu == a)))

    linhas, colunas = linear_sum_assignment(-matriz_cont)
    mapa: dict[int, int] = {
        int(unicos_atu[c]): int(unicos_ref[r]) for r, c in zip(linhas, colunas, strict=True)
    }
    rotulos_alinhados = np.array([mapa.get(int(a), int(a)) for a in rotulos_atu], dtype=np.int64)
    acuracia_alinhada = round(float(np.mean(rotulos_ref == rotulos_alinhados)), 6)
    ari = round(float(adjusted_rand_score(rotulos_ref, rotulos_atu)), 6)
    return {
        "ari": ari,
        "acuracia_alinhada": acuracia_alinhada,
        "mapa_alinhamento": {str(k): v for k, v in sorted(mapa.items())},
    }


def avaliar_lote_monitoramento(
    df_baseline: pd.DataFrame,
    df_atual: pd.DataFrame,
    colunas_features: tuple[str, ...],
    rotulos_baseline: NDArray[np.int64],
    rotulos_atual: NDArray[np.int64],
    latencia_ms: float,
    config: ConfiguracaoMonitoramento,
    rotulos_estabilidade_ref: NDArray[np.int64] | None = None,
    rotulos_estabilidade_atu: NDArray[np.int64] | None = None,
) -> dict[str, object]:
    """Executa todas as verificações de qualidade, drift, ruído, estabilidade e gera alertas."""
    alertas: list[AlertaMonitoramento] = []
    qtd_atual = int(len(df_atual))

    # 1. Qualidade e detecção de ausência/escassez de dados
    nulos_por_col: dict[str, float] = {}
    infinitos_por_col: dict[str, int] = {}
    if qtd_atual < config.min_registros_lote:
        alertas.append(
            AlertaMonitoramento(
                categoria="data_quality",
                severidade="CRITICO",
                metrica="qtd_registros_lote",
                valor_observado=float(qtd_atual),
                threshold=float(config.min_registros_lote),
                mensagem=(
                    f"Lote monitorado insuficiente ou vazio ({qtd_atual} < {config.min_registros_lote})."
                ),
            )
        )

    for col in colunas_features:
        if col not in df_atual.columns or qtd_atual == 0:
            nulos_por_col[col] = 1.0
            infinitos_por_col[col] = 0
            continue
        arr = df_atual[col].astype("float64").to_numpy(dtype=np.float64, na_value=np.nan)
        prop_nulo = round(float(np.mean(np.isnan(arr))), 6)
        qtd_inf = int(np.sum(np.isinf(arr)))
        nulos_por_col[col] = prop_nulo
        infinitos_por_col[col] = qtd_inf
        if prop_nulo > config.max_proporcao_nulos:
            alertas.append(
                AlertaMonitoramento(
                    categoria="data_quality",
                    severidade="CRITICO",
                    metrica=f"proporcao_nulos_{col}",
                    valor_observado=prop_nulo,
                    threshold=config.max_proporcao_nulos,
                    mensagem=f"Excesso de nulos em '{col}': {prop_nulo:.2%}.",
                )
            )
        if qtd_inf > 0:
            alertas.append(
                AlertaMonitoramento(
                    categoria="data_quality",
                    severidade="CRITICO",
                    metrica=f"infinitos_{col}",
                    valor_observado=float(qtd_inf),
                    threshold=0.0,
                    mensagem=f"Valores infinitos detectados em '{col}': {qtd_inf}.",
                )
            )

    # 2. Data / Feature Drift (PSI + KS)
    feature_drift: dict[str, dict[str, float | str | None]] = {}
    for col in colunas_features:
        if col not in df_baseline.columns or col not in df_atual.columns or qtd_atual == 0:
            feature_drift[col] = {"psi": None, "ks_estatistica": None, "ks_pvalor": None, "status": "INDISPONIVEL"}
            continue
        arr_ref = df_baseline[col].astype("float64").to_numpy(dtype=np.float64, na_value=np.nan)
        arr_atu = df_atual[col].astype("float64").to_numpy(dtype=np.float64, na_value=np.nan)
        psi_val = calcular_psi_numerico(arr_ref, arr_atu, bins=config.bins_psi)
        ref_limpo = arr_ref[np.isfinite(arr_ref)]
        atu_limpo = arr_atu[np.isfinite(arr_atu)]
        ks_est: float | None = None
        ks_p: float | None = None
        if len(ref_limpo) >= 2 and len(atu_limpo) >= 2:
            ks_res = ks_2samp(ref_limpo, atu_limpo)
            ks_est = round(float(ks_res.statistic), 6)
            ks_p = round(float(ks_res.pvalue), 6)

        status_col: SeveridadeAlerta = "OK"
        if psi_val is not None and psi_val >= config.psi_critico:
            status_col = "CRITICO"
            alertas.append(
                AlertaMonitoramento(
                    categoria="feature_drift",
                    severidade="CRITICO",
                    metrica=f"psi_{col}",
                    valor_observado=psi_val,
                    threshold=config.psi_critico,
                    mensagem=f"Drift crítico (PSI={psi_val:.4f}) detectado em '{col}'.",
                )
            )
        elif psi_val is not None and psi_val >= config.psi_atencao:
            status_col = "ATENCAO"
            alertas.append(
                AlertaMonitoramento(
                    categoria="feature_drift",
                    severidade="ATENCAO",
                    metrica=f"psi_{col}",
                    valor_observado=psi_val,
                    threshold=config.psi_atencao,
                    mensagem=f"Drift moderado (PSI={psi_val:.4f}) detectado em '{col}'.",
                )
            )
        if ks_p is not None and ks_p < config.ks_pvalor_minimo:
            alertas.append(
                AlertaMonitoramento(
                    categoria="data_drift",
                    severidade="ATENCAO",
                    metrica=f"ks_pvalor_{col}",
                    valor_observado=ks_p,
                    threshold=config.ks_pvalor_minimo,
                    mensagem=f"Teste KS indicou mudança de distribuição em '{col}' (p={ks_p:.4f}).",
                )
            )
        feature_drift[col] = {
            "psi": psi_val,
            "ks_estatistica": ks_est,
            "ks_pvalor": ks_p,
            "status": status_col,
        }

    # 3. Cluster Drift e proporção de ruído
    psi_clusters = calcular_psi_categorico(rotulos_baseline, rotulos_atual)
    prop_ruido = (
        round(float(np.mean(rotulos_atual == -1)), 6) if len(rotulos_atual) > 0 else 0.0
    )
    if psi_clusters is not None and psi_clusters >= config.psi_critico:
        alertas.append(
            AlertaMonitoramento(
                categoria="cluster_drift",
                severidade="CRITICO",
                metrica="psi_clusters",
                valor_observado=psi_clusters,
                threshold=config.psi_critico,
                mensagem=f"Drift crítico na distribuição de clusters (PSI={psi_clusters:.4f}).",
            )
        )
    elif psi_clusters is not None and psi_clusters >= config.psi_atencao:
        alertas.append(
            AlertaMonitoramento(
                categoria="cluster_drift",
                severidade="ATENCAO",
                metrica="psi_clusters",
                valor_observado=psi_clusters,
                threshold=config.psi_atencao,
                mensagem=f"Drift moderado na distribuição de clusters (PSI={psi_clusters:.4f}).",
            )
        )
    if prop_ruido > config.max_proporcao_ruido:
        alertas.append(
            AlertaMonitoramento(
                categoria="cluster_drift",
                severidade="CRITICO",
                metrica="proporcao_ruido",
                valor_observado=prop_ruido,
                threshold=config.max_proporcao_ruido,
                mensagem=f"Proporção de ruído acima do limite ({prop_ruido:.2%}).",
            )
        )

    # 4. Estabilidade com alinhamento de rótulos (quando amostras comparáveis fornecidas)
    if rotulos_estabilidade_ref is not None and rotulos_estabilidade_atu is not None:
        estabilidade = alinhar_rotulos_e_calcular_estabilidade(
            rotulos_estabilidade_ref, rotulos_estabilidade_atu
        )
        ari_val = estabilidade.get("ari")
        if isinstance(ari_val, float) and ari_val < config.min_ari_estabilidade:
            alertas.append(
                AlertaMonitoramento(
                    categoria="model_stability",
                    severidade="CRITICO",
                    metrica="ari_estabilidade",
                    valor_observado=ari_val,
                    threshold=config.min_ari_estabilidade,
                    mensagem=f"Estabilidade abaixo do mínimo (ARI={ari_val:.4f}).",
                )
            )
    else:
        estabilidade = {
            "ari": None,
            "acuracia_alinhada": None,
            "mapa_alinhamento": {},
            "observacao": "sem_amostras_comparaveis_em_pareamento",
        }

    # 5. Métricas de pipeline (latência)
    if latencia_ms > config.latencia_maxima_ms:
        alertas.append(
            AlertaMonitoramento(
                categoria="pipeline_metrics",
                severidade="ATENCAO",
                metrica="latencia_inferencia_ms",
                valor_observado=round(latencia_ms, 3),
                threshold=config.latencia_maxima_ms,
                mensagem=f"Latência acima do threshold ({latencia_ms:.2f} ms).",
            )
        )

    severidade_geral: SeveridadeAlerta = "OK"
    if any(a.severidade == "CRITICO" for a in alertas):
        severidade_geral = "CRITICO"
    elif any(a.severidade == "ATENCAO" for a in alertas):
        severidade_geral = "ATENCAO"

    return {
        "severidade_geral": severidade_geral,
        "data_quality": {
            "qtd_registros_baseline": int(len(df_baseline)),
            "qtd_registros_atual": qtd_atual,
            "proporcao_nulos": nulos_por_col,
            "infinitos": infinitos_por_col,
        },
        "feature_drift": feature_drift,
        "cluster_drift": {
            "psi_clusters": psi_clusters,
            "proporcao_ruido": prop_ruido,
            "distribuicao_baseline": {
                str(int(k)): round(float(np.mean(rotulos_baseline == k)), 6)
                for k in np.unique(rotulos_baseline)
            },
            "distribuicao_atual": {
                str(int(k)): round(float(np.mean(rotulos_atual == k)), 6)
                for k in np.unique(rotulos_atual)
            },
        },
        "model_stability": estabilidade,
        "pipeline_metrics": {
            "latencia_inferencia_ms": round(latencia_ms, 3),
            "metricas_supervisionadas": "nao_aplicavel_clustering_sem_rotulos",
        },
        "alerts": [a.para_dicionario() for a in alertas],
    }

