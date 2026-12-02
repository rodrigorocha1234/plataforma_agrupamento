"""Testes de integração real da Etapa 08: Main fim a fim, Gold predictions e Streamlit health."""

import io
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from projeto_agrupamento.aplicacao_principal import Main
from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.implantacao_servico.servico_inferencia import ServicoInferencia

DIRETORIO_CONFIG = Path(__file__).resolve().parents[1] / "config"


def test_integracao_main_fim_a_fim_e_health_streamlit() -> None:
    """Executa pipeline fim a fim via Main + Facade, valida predictions Gold e health Streamlit."""
    app = Main(diretorio_config=DIRETORIO_CONFIG, mlflow_tracking_uri="http://localhost:5000")
    resumo = app.executar(
        run_id="youtube_api_v1",
        coletar_novos_dados=False,
        registrar_mlflow=True,
    )

    assert resumo.origem == "youtube_api"
    assert resumo.selecao.experimento_campeao == "kmeans_padrao"
    assert resumo.selecao.alias_campeao == "champion"

    cliente = ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente())
    df_pred = pd.read_parquet(
        io.BytesIO(
            cliente.ler_bytes(
                app.fachada.configuracao.coleta.datalake.bucket_gold,
                resumo.chave_predictions_gold,
            )
        )
    )
    assert len(df_pred) == resumo.modelagem.qtd_validacao
    assert {"cluster_id_previsto", "perfil_qualitativo", "experimento_campeao"}.issubset(
        set(df_pred.columns)
    )

    # Inferência individual usando o pacote @champion carregado do RustFS
    serv_inf = ServicoInferencia(app.fachada.configuracao, cliente)
    pacote = serv_inf.carregar_modelo_campeao("youtube_api_v1")
    prev = serv_inf.prever_video_individual(pacote, view_count=200000, like_count=16000, comment_count=1200)
    assert prev.cluster_id in pacote.perfis_por_cluster

    # Healthcheck oficial do container app-streamlit no Docker Compose
    with urlopen("http://localhost:8501/_stcore/health", timeout=10.0) as resp:
        assert resp.status == 200
        assert resp.read().decode("utf-8").strip().lower() == "ok"

