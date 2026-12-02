"""Painel interativo Streamlit + Plotly para exploração de clusters e inferência (Etapa 08)."""

import io
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from mlflow.tracking import MlflowClient

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.armazenamento_datalake.construtor_caminhos import ConstrutorCaminhos
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao
from projeto_agrupamento.implantacao_servico.servico_inferencia import ServicoInferencia


def renderizar_painel() -> None:
    """Renderiza o dashboard P04 lendo exclusivamente Gold RustFS e MLflow Registry."""
    st.set_page_config(
        page_title="P04 — YouTube Engagement Clustering",
        layout="wide",
    )
    st.title("P04 — YouTube Engagement Clustering (V1.5)")
    st.caption("Leitura direta da camada Gold (RustFS) e MLflow Model Registry — sem dados locais.")

    raiz = Path(__file__).resolve().parents[3]
    cfg = LeitorConfiguracao(raiz / "config").carregar_configuracao_completa()
    cliente = ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente())
    caminhos = ConstrutorCaminhos(cfg.coleta.datalake.prefixo_projeto)
    mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")

    run_id = st.sidebar.text_input("Run ID Gold", value="youtube_api_v1")
    origem = cfg.coleta.origem
    st.sidebar.markdown(f"**Origem ativa:** `{origem}`")
    st.sidebar.markdown(
        f"**Motores:** `{cfg.motores.motor_processamento}` + `{cfg.motores.motor_machine_learning}`"
    )

    chave_sel = caminhos.chave_gold_artefato_parquet("model_selection", origem, run_id)
    chave_perf = caminhos.chave_gold_artefato_parquet("cluster_profiles", origem, run_id)
    chave_proj = caminhos.chave_gold_artefato_parquet("dimensionality_reduction", origem, run_id)

    df_sel = pd.read_parquet(io.BytesIO(cliente.ler_bytes(cfg.coleta.datalake.bucket_gold, chave_sel)))
    df_perf = pd.read_parquet(io.BytesIO(cliente.ler_bytes(cfg.coleta.datalake.bucket_gold, chave_perf)))
    df_proj = pd.read_parquet(io.BytesIO(cliente.ler_bytes(cfg.coleta.datalake.bucket_gold, chave_proj)))

    campeao_row = df_sel.iloc[0]
    exp_campeao = str(campeao_row["experimento"])

    aba_visao, aba_clusters, aba_comparacao, aba_inferencia = st.tabs(
        [
            "Modelo Campeão (@champion)",
            "Exploração de Clusters (Plotly)",
            "Comparação Multicritério",
            "Simulador de Inferência (K-Means)",
        ]
    )

    with aba_visao:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Campeão", exp_campeao)
        col2.metric("Pontuação Final", f"{float(campeao_row['pontuacao_final']):.4f}")
        col3.metric("Silhouette (Espaço Comum)", f"{float(campeao_row['silhouette_espaco_comum']):.4f}")
        col4.metric("Estabilidade ARI", f"{float(campeao_row['ari_medio_estabilidade']):.4f}")

        try:
            mv = MlflowClient(tracking_uri=mlflow_uri).get_model_version_by_alias(
                name="p04_youtube_engagement_clustering",
                alias="champion",
            )
            st.success(
                f"MLflow Model Registry conectado: `p04_youtube_engagement_clustering` "
                f"v{mv.version} (`@champion`, run `{mv.run_id[:8]}`)"
            )
        except Exception as erro:
            st.warning(f"Não foi possível consultar o MLflow Registry: {erro}")

        st.subheader("Perfis Qualitativos do Modelo Campeão")
        perf_camp = df_perf.loc[df_perf["experimento"] == exp_campeao]
        st.dataframe(perf_camp, use_container_width=True)

    with aba_clusters:
        chave_km = caminhos.chave_gold_clustering_parquet("kmeans", origem, run_id, exp_campeao)
        df_atrib = pd.read_parquet(
            io.BytesIO(cliente.ler_bytes(cfg.coleta.datalake.bucket_gold, chave_km))
        )
        df_treino_atrib = df_atrib.loc[df_atrib["particao"] == "training"].reset_index(drop=True)
        df_vis = df_proj.merge(
            df_treino_atrib[["video_id", "cluster_id"]],
            on="video_id",
            how="inner",
        )
        clusters_disp = sorted(df_vis["cluster_id"].unique().tolist())
        selecionados = st.multiselect("Filtrar Clusters", clusters_disp, default=clusters_disp)
        df_filtrado = df_vis.loc[df_vis["cluster_id"].isin(selecionados)].assign(
            cluster_str=lambda d: "Cluster " + d["cluster_id"].astype(str)
        )
        fig = px.scatter(
            df_filtrado,
            x="pc1",
            y="pc2",
            color="cluster_str",
            hover_data=["video_id", "channel_id"],
            title="Projeção 2D (PCA finalidade=visualizacao) — Clusters Reais YouTube PT-BR",
        )
        st.plotly_chart(fig, use_container_width=True)

    with aba_comparacao:
        st.subheader("Ranking Multicritério (35% Qualidade | 25% Interp. | 20% ARI | 10% Custo | 10% Utilidade)")
        st.dataframe(df_sel, use_container_width=True)
        fig_bar = px.bar(
            df_sel,
            x="experimento",
            y="pontuacao_final",
            color="elegivel",
            title="Pontuação Multicritério por Experimento",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with aba_inferencia:
        st.subheader("Previsão de Cluster para Novo Vídeo (K-Means + Preprocessor Vinculado)")
        views = st.number_input("Visualizações (view_count)", min_value=0, value=25000, step=500)
        likes = st.number_input("Curtidas (like_count)", min_value=0, value=1800, step=50)
        comments = st.number_input("Comentários (comment_count)", min_value=0, value=140, step=10)
        if st.button("Classificar Vídeo no Cluster"):
            serv_inf = ServicoInferencia(cfg, cliente)
            pacote = serv_inf.carregar_modelo_campeao(run_id)
            prev = serv_inf.prever_video_individual(pacote, int(views), int(likes), int(comments))
            st.info(
                f"**Cluster previsto:** `{prev.cluster_id}` — **{prev.perfil_qualitativo}** "
                f"(`log_views={prev.log_views:.4f}`, `engagement_rate={prev.engagement_rate}`)"
            )


if __name__ == "__main__":
    renderizar_painel()

