"""Testes de contrato e validação estrita dos arquivos YAML e motores (P04 V1.5)."""

from pathlib import Path

import pandas as pd
import polars as pl
import pytest
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans

from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroConfiguracao
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao

DIRETORIO_RAIZ = Path(__file__).resolve().parents[1]
DIRETORIO_CONFIG = DIRETORIO_RAIZ / "config"


def test_carregar_configuracao_completa_valida() -> None:
    """Valida que os 5 arquivos YAML oficiais do projeto passam no contrato estrito."""
    leitor = LeitorConfiguracao(DIRETORIO_CONFIG)
    cfg = leitor.carregar_configuracao_completa()

    assert cfg.motores.motor_processamento == "pandas"
    assert cfg.motores.motor_machine_learning == "sklearn"
    assert cfg.processamento.pre_processamento.habilitado is True
    assert cfg.processamento.pre_processamento.atributos.incluir == (
        "log_views",
        "engagement_rate",
    )
    assert cfg.atributos.reducao_dimensional.habilitado is False
    assert cfg.modelos.algoritmos_ativos == ("kmeans", "dbscan", "hierarchical")
    assert cfg.coleta.origem in {"synthetic", "youtube_api"}
    assert len(cfg.coleta.api_real.handles_canais) >= 1


@pytest.mark.parametrize(
    ("motor_proc", "motor_ml"),
    [
        ("polar", "sklearn"),
        ("pandas", "pycarret"),
        ("spark", "sklearn"),
    ],
)
def test_rejeitar_motores_invalidos(
    tmp_path: Path,
    motor_proc: str,
    motor_ml: str,
) -> None:
    """Nomes fora do contrato oficial devem falhar sem fallback silencioso."""
    (tmp_path / "motores.yaml").write_text(
        f"processamento:\n  motor: {motor_proc}\nmachine_learning:\n  motor: {motor_ml}\n",
        encoding="utf-8",
    )
    leitor = LeitorConfiguracao(tmp_path)
    with pytest.raises(ErroConfiguracao):
        leitor.carregar_motores()


def test_rejeitar_chave_desconhecida_em_motores(tmp_path: Path) -> None:
    """Chaves desconhecidas no YAML devem ser rejeitadas."""
    (tmp_path / "motores.yaml").write_text(
        "processamento:\n  motor: pandas\n  extra: true\nmachine_learning:\n  motor: sklearn\n",
        encoding="utf-8",
    )
    leitor = LeitorConfiguracao(tmp_path)
    with pytest.raises(ErroConfiguracao, match="chaves desconhecidas"):
        leitor.carregar_motores()


def test_rejeitar_lista_vazia_expressoes_v15(tmp_path: Path) -> None:
    """Contrato V1.5 exige listas não vazias de expressões para ambos os motores."""
    conteudo = (DIRETORIO_CONFIG / "atributos.yaml").read_text(encoding="utf-8")
    invalido = conteudo.replace(
        '          - (dados["collected_at"] - dados["published_at"]).dt.total_seconds().div(86400)',
        "          []",
    ).replace("pandas:\n          []", "pandas: []")
    (tmp_path / "atributos.yaml").write_text(invalido, encoding="utf-8")
    leitor = LeitorConfiguracao(tmp_path)
    with pytest.raises(ErroConfiguracao):
        leitor.carregar_atributos()


def test_smoke_motores_instalados() -> None:
    """Valida APIs nativas reais de pandas, polars e scikit-learn no ambiente."""
    df_pd = pd.DataFrame({"x": [1.0, 2.0, 10.0, 11.0], "y": [1.0, 1.5, 10.0, 10.5]})
    df_pl = pl.DataFrame({"x": [1.0, 2.0, 10.0, 11.0], "y": [1.0, 1.5, 10.0, 10.5]})
    assert df_pd.shape == (4, 2)
    assert df_pl.lazy().collect().shape == (4, 2)

    km = KMeans(n_clusters=2, random_state=42, n_init=10)
    assert len(km.fit_predict(df_pd)) == 4
    assert len(DBSCAN(eps=2.0, min_samples=2).fit_predict(df_pd)) == 4
    assert len(AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(df_pd)) == 4


def test_codigo_fonte_sem_any_explicito() -> None:
    """Garante aderência à regra de proibição de Any no código próprio em src/."""
    pasta_src = DIRETORIO_RAIZ / "src"
    for arquivo in pasta_src.rglob("*.py"):
        texto = arquivo.read_text(encoding="utf-8")
        assert "typing.Any" not in texto, f"Uso proibido de typing.Any em {arquivo}"
        assert "import Any" not in texto, f"Uso proibido de Any em {arquivo}"

