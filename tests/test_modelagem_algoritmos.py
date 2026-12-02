"""Testes determinísticos da Etapa 05: K-Means NumPy, anti-leakage, PCA opcional e motores ML."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import pytest

from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroConfiguracao
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao
from projeto_agrupamento.laboratorio_didatico.kmeans_numpy import (
    KmeansDidatico,
    comparar_com_sklearn,
)
from projeto_agrupamento.modelagem_agrupamento.motor_pycaret import MotorPycaret
from projeto_agrupamento.modelagem_agrupamento.motor_sklearn import MotorSklearn
from projeto_agrupamento.modelagem_agrupamento.preprocessador_ml import (
    RecortadorExtremos,
    construir_pipeline_preprocessamento,
)

DIRETORIO_CONFIG = Path(__file__).resolve().parents[1] / "config"


def _gerar_matriz_sintetica_clusters() -> NDArray[np.float64]:
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=(0.0, 0.0), scale=0.3, size=(40, 2))
    c2 = rng.normal(loc=(5.0, 0.0), scale=0.3, size=(40, 2))
    c3 = rng.normal(loc=(0.0, 5.0), scale=0.3, size=(40, 2))
    c4 = rng.normal(loc=(5.0, 5.0), scale=0.3, size=(40, 2))
    return np.vstack([c1, c2, c3, c4]).astype(np.float64)


def test_kmeans_numpy_determinismo_convergencia_e_comparacao_sklearn() -> None:
    """K-Means didático em NumPy converge deterministicamente e acompanha sklearn."""
    matriz = _gerar_matriz_sintetica_clusters()
    res_a = KmeansDidatico(n_clusters=4, semente=42).ajustar_e_rotular(matriz)
    res_b = KmeansDidatico(n_clusters=4, semente=42).ajustar_e_rotular(matriz)

    assert res_a.convergiu is True
    assert np.array_equal(res_a.rotulos, res_b.rotulos)
    assert np.allclose(res_a.centroides, res_b.centroides)

    comp = comparar_com_sklearn(matriz, n_clusters=4, semente=42)
    assert comp.convergiu_numpy is True
    assert comp.inercia_numpy > 0.0
    assert comp.inercia_sklearn > 0.0


def test_kmeans_numpy_trata_cluster_vazio() -> None:
    """Quando pontos são idênticos, cluster vazio é realocado sem NaN ou exceção."""
    matriz = np.array(
        [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [10.0, 10.0], [10.0, 10.0]],
        dtype=np.float64,
    )
    res = KmeansDidatico(n_clusters=4, semente=42).ajustar_e_rotular(matriz)
    assert not bool(np.isnan(res.centroides).any())
    assert len(res.rotulos) == 5


def test_preprocessador_sem_leakage_e_pca_opcional() -> None:
    """Valida que PCA desligado não é instanciado e que extremos aprende limites só no treino."""
    leitor = LeitorConfiguracao(DIRETORIO_CONFIG)
    cfg_proc = leitor.carregar_processamento()
    cfg_atr = leitor.carregar_atributos()

    # 1. PCA desligado em atributos.yaml
    pipe_sem_pca = construir_pipeline_preprocessamento(
        cfg_proc.pre_processamento,
        cfg_atr.reducao_dimensional,
    )
    assert "reducao_dimensional" not in pipe_sem_pca.named_steps
    assert "escalonamento" in pipe_sem_pca.named_steps

    # 2. Baseline sem_escalonamento
    pipe_sem_esc = construir_pipeline_preprocessamento(
        cfg_proc.pre_processamento,
        cfg_atr.reducao_dimensional,
        escalonador_override="sem_escalonamento",
    )
    assert "escalonamento" not in pipe_sem_esc.named_steps

    # 3. PCA habilitado com finalidade treinamento vs visualizacao
    red_treino = replace(cfg_atr.reducao_dimensional, habilitado=True, finalidade="treinamento")
    red_vis = replace(cfg_atr.reducao_dimensional, habilitado=True, finalidade="visualizacao")
    assert "reducao_dimensional" in construir_pipeline_preprocessamento(
        cfg_proc.pre_processamento, red_treino
    ).named_steps
    assert "reducao_dimensional" not in construir_pipeline_preprocessamento(
        cfg_proc.pre_processamento, red_vis
    ).named_steps

    # 4. RecortadorExtremos aprende limites apenas no treino (anti-leakage)
    treino = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]], dtype=np.float64)
    validacao = np.array([[100.0], [-50.0]], dtype=np.float64)
    rec = RecortadorExtremos(metodo="quantis", inferior=0.0, superior=1.0).fit(treino)
    val_clip = rec.transform(validacao)
    assert float(val_clip[0, 0]) == 5.0
    assert float(val_clip[1, 0]) == 1.0


def test_motor_sklearn_respeita_transdutividade_dbscan_e_hierarquico() -> None:
    """KMeans suporta predict; DBSCAN e AgglomerativeClustering não inventam predict."""
    leitor = LeitorConfiguracao(DIRETORIO_CONFIG)
    cfg_proc = leitor.carregar_processamento()
    cfg_atr = leitor.carregar_atributos()
    cfg_mod = leitor.carregar_modelos()

    matriz = _gerar_matriz_sintetica_clusters()
    x_treino = matriz[:120]
    x_val = matriz[120:]
    motor = MotorSklearn()

    res_km = motor.treinar_experimento(
        "km",
        "kmeans",
        cfg_mod.parametros_sklearn["kmeans"],
        x_treino,
        x_val,
        cfg_proc.pre_processamento,
        cfg_atr.reducao_dimensional,
    )
    assert res_km.suporta_predict is True
    assert res_km.rotulos_validacao is not None
    assert len(res_km.rotulos_validacao) == len(x_val)

    for alg in ("dbscan", "hierarchical"):
        res_tr = motor.treinar_experimento(
            alg,
            alg,
            cfg_mod.parametros_sklearn[alg],
            x_treino,
            x_val,
            cfg_proc.pre_processamento,
            cfg_atr.reducao_dimensional,
        )
        assert res_tr.suporta_predict is False
        assert res_tr.rotulos_validacao is None


def test_motor_pycaret_bloqueia_sem_fallback_quando_ausente() -> None:
    """Sem PyCaret instalado, deve falhar explicitamente sem trocar para sklearn."""
    with pytest.raises(ErroConfiguracao, match="Nenhum fallback silencioso"):
        MotorPycaret().verificar_disponibilidade()
