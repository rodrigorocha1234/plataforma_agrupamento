"""Testes unitários da Etapa 09: simulação de drift, ausência de dados, alinhamento e alertas."""

from pathlib import Path

import numpy as np
import pandas as pd

from projeto_agrupamento.monitoramento_modelo.configuracao_monitoramento import (
    carregar_configuracao_monitoramento,
)
from projeto_agrupamento.monitoramento_modelo.detector_drift import (
    alinhar_rotulos_e_calcular_estabilidade,
    avaliar_lote_monitoramento,
)

CAMINHO_MON = Path(__file__).resolve().parents[1] / "config" / "monitoramento.yaml"


def _df_baseline() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "log_views": rng.normal(9.5, 1.2, 200),
            "engagement_rate": rng.uniform(0.01, 0.09, 200),
        }
    )


def test_simular_drift_forte_dispara_alerta_critico() -> None:
    """Deslocamento abrupto das features e dos clusters dispara alerta CRITICO."""
    cfg = carregar_configuracao_monitoramento(CAMINHO_MON)
    df_base = _df_baseline()
    df_drift = pd.DataFrame(
        {
            "log_views": df_base["log_views"] + 4.5,
            "engagement_rate": df_base["engagement_rate"] * 3.0,
        }
    )
    rot_base = np.tile(np.array([0, 1, 2, 3], dtype=np.int64), 50)
    rot_drift = np.full(200, 3, dtype=np.int64)

    rel = avaliar_lote_monitoramento(
        df_baseline=df_base,
        df_atual=df_drift,
        colunas_features=("log_views", "engagement_rate"),
        rotulos_baseline=rot_base,
        rotulos_atual=rot_drift,
        latencia_ms=12.0,
        config=cfg,
    )
    assert rel["severidade_geral"] == "CRITICO"
    alertas = rel["alerts"]
    assert isinstance(alertas, list)
    categorias = {str(a["categoria"]) for a in alertas if isinstance(a, dict)}
    assert "feature_drift" in categorias
    assert "cluster_drift" in categorias


def test_simular_ausencia_de_dados_e_falha_qualidade() -> None:
    """Lote vazio ou com nulos/infinitos excessivos dispara alerta CRITICO sem erro."""
    cfg = carregar_configuracao_monitoramento(CAMINHO_MON)
    df_base = _df_baseline()
    df_vazio = pd.DataFrame(columns=["log_views", "engagement_rate"])
    rot_base = np.zeros(len(df_base), dtype=np.int64)
    rot_vazio = np.array([], dtype=np.int64)

    rel_vazio = avaliar_lote_monitoramento(
        df_baseline=df_base,
        df_atual=df_vazio,
        colunas_features=("log_views", "engagement_rate"),
        rotulos_baseline=rot_base,
        rotulos_atual=rot_vazio,
        latencia_ms=5.0,
        config=cfg,
    )
    assert rel_vazio["severidade_geral"] == "CRITICO"
    alertas = rel_vazio["alerts"]
    assert isinstance(alertas, list)
    assert any(
        isinstance(a, dict) and a.get("metrica") == "qtd_registros_lote" for a in alertas
    )


def test_alinhamento_hungaro_invariante_a_permutacao_de_ids() -> None:
    """Permutação nominal de IDs de cluster (0->2, 1->0, 2->1) preserva estabilidade 1.0."""
    ref = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    permutado = np.array([2, 2, 0, 0, 1, 1], dtype=np.int64)
    res = alinhar_rotulos_e_calcular_estabilidade(ref, permutado)
    assert res["ari"] == 1.0
    assert res["acuracia_alinhada"] == 1.0

