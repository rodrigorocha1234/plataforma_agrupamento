"""Testes unitários da Etapa 08: inferência K-Means, bloqueio transdutivo e composição Main."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.cluster import DBSCAN, KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from projeto_agrupamento.aplicacao_principal import Main
from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroValidacaoContrato
from projeto_agrupamento.fachada_pipeline import FachadaPipeline
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao
from projeto_agrupamento.implantacao_servico.servico_inferencia import (
    PacoteModeloCarregado,
    ServicoInferencia,
)

DIRETORIO_CONFIG = Path(__file__).resolve().parents[1] / "config"


def test_inferencia_individual_kmeans_e_bloqueio_transdutivo() -> None:
    """KMeans executa predict com preprocessor vinculado; DBSCAN bloqueia predict individual."""
    rng = np.random.default_rng(42)
    x = np.vstack(
        [rng.normal((8.0, 0.02), 0.3, (20, 2)), rng.normal((12.0, 0.08), 0.3, (20, 2))]
    ).astype(np.float64)
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())])
    x_proc = pipe.fit_transform(x)
    km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(x_proc)
    db = DBSCAN(eps=0.5, min_samples=3).fit(x_proc)

    cfg = LeitorConfiguracao(DIRETORIO_CONFIG).carregar_configuracao_completa()
    # ServicoInferencia não toca o cliente S3 em prever_video_individual
    from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
    from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs

    serv = ServicoInferencia(cfg, ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente()))

    pacote_km = PacoteModeloCarregado(
        experimento="kmeans_padrao",
        algoritmo="kmeans",
        suporta_predict=True,
        features=("log_views", "engagement_rate"),
        preprocessador=pipe,
        estimador=km,
        perfis_por_cluster={0: "Perfil A", 1: "Perfil B"},
    )
    prev = serv.prever_video_individual(pacote_km, view_count=50000, like_count=3000, comment_count=200)
    assert prev.cluster_id in {0, 1}
    assert prev.perfil_qualitativo in {"Perfil A", "Perfil B"}

    pacote_db = PacoteModeloCarregado(
        experimento="dbscan_padrao",
        algoritmo="dbscan",
        suporta_predict=False,
        features=("log_views", "engagement_rate"),
        preprocessador=pipe,
        estimador=db,
        perfis_por_cluster={},
    )
    with pytest.raises(ErroValidacaoContrato, match="transdutivo"):
        serv.prever_video_individual(pacote_db, view_count=50000, like_count=3000, comment_count=200)


def test_main_compoe_fachada_sem_efeitos_colaterais() -> None:
    """Instanciar Main compõe FachadaPipeline sem disparar execução automática."""
    app = Main(diretorio_config=DIRETORIO_CONFIG)
    assert isinstance(app.fachada, FachadaPipeline)
    assert app.fachada.configuracao.motores.motor_processamento == "pandas"

