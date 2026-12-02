"""Testes unitários da Etapa 07: pesos YAML, normalização multicritério e bloqueio sem evidência."""

from pathlib import Path

import pandas as pd
import pytest

from projeto_agrupamento.coleta_dados.excecoes_coleta import (
    ErroConfiguracao,
    ErroValidacaoContrato,
)
from projeto_agrupamento.selecao_modelo.criterios_selecao import (
    carregar_configuracao_selecao,
    pontuar_e_selecionar_modelos,
)

CAMINHO_SELECAO = Path(__file__).resolve().parents[1] / "config" / "selecao.yaml"


def test_rejeitar_pesos_que_nao_somam_um(tmp_path: Path) -> None:
    """Pesos multicritério inválidos devem ser bloqueados."""
    arq = tmp_path / "selecao.yaml"
    arq.write_text(
        "selecao:\n"
        "  pesos:\n"
        "    qualidade: 0.5\n"
        "    interpretabilidade: 0.5\n"
        "    estabilidade: 0.2\n"
        "    custo: 0.1\n"
        "    utilidade: 0.1\n"
        "  restricoes:\n"
        "    min_clusters_validos: 3\n"
        "    max_proporcao_ruido: 0.15\n"
        "    min_silhouette: 0.25\n"
        "    min_ari_estabilidade: 0.70\n"
        "  desempate: [estabilidade]\n"
        "  registro_mlflow:\n"
        "    nome_modelo: teste\n"
        "    alias_campeao: champion\n",
        encoding="utf-8",
    )
    with pytest.raises(ErroConfiguracao, match="somar 1.0"):
        carregar_configuracao_selecao(arq)


def test_bloqueio_promocao_sem_evidencias() -> None:
    """Candidatos sem métricas válidas ou fora das restrições não podem ser promovidos."""
    cfg = carregar_configuracao_selecao(CAMINHO_SELECAO)
    df_sem_evidencia = pd.DataFrame(
        [
            {
                "experimento": "degenerado",
                "algoritmo": "dbscan",
                "escalonador": "StandardScaler",
                "suporta_predict": False,
                "n_clusters_validos": 1,
                "proporcao_ruido": 0.5,
                "silhouette_espaco_comum": None,
                "davies_bouldin_espaco_comum": None,
                "calinski_harabasz_espaco_comum": None,
                "ari_medio_estabilidade": None,
                "ari_desvio_padrao": None,
                "tempo_estabilidade_ms": 10.0,
            }
        ]
    )
    with pytest.raises(ErroValidacaoContrato, match="Nenhum modelo atingiu"):
        pontuar_e_selecionar_modelos(df_sem_evidencia, cfg)


def test_selecao_multicriterio_escolhe_modelo_equilibrado() -> None:
    """Valida normalização e eleição determinística do candidato mais equilibrado."""
    cfg = carregar_configuracao_selecao(CAMINHO_SELECAO)
    df = pd.DataFrame(
        [
            {
                "experimento": "kmeans_padrao",
                "algoritmo": "kmeans",
                "escalonador": "StandardScaler",
                "suporta_predict": True,
                "n_clusters_validos": 4,
                "proporcao_ruido": 0.0,
                "silhouette_espaco_comum": 0.42,
                "davies_bouldin_espaco_comum": 0.78,
                "calinski_harabasz_espaco_comum": 435.0,
                "ari_medio_estabilidade": 0.988,
                "ari_desvio_padrao": 0.012,
                "tempo_estabilidade_ms": 150.0,
            },
            {
                "experimento": "dbscan_2clusters",
                "algoritmo": "dbscan",
                "escalonador": "StandardScaler",
                "suporta_predict": False,
                "n_clusters_validos": 2,
                "proporcao_ruido": 0.01,
                "silhouette_espaco_comum": 0.45,
                "davies_bouldin_espaco_comum": 0.45,
                "calinski_harabasz_espaco_comum": 34.0,
                "ari_medio_estabilidade": 0.94,
                "ari_desvio_padrao": 0.07,
                "tempo_estabilidade_ms": 30.0,
            },
        ]
    )
    res = pontuar_e_selecionar_modelos(df, cfg)
    assert str(res.iloc[0]["experimento"]) == "kmeans_padrao"
    assert bool(res.iloc[0]["selecionado"]) is True
    assert bool(res.iloc[1]["elegivel"]) is False

