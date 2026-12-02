"""Serviço de orquestração da Etapa 06: avaliação no mesmo espaço, ARI, cotovelo e Gold."""

import io
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import cast, final

import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.construtor_caminhos import ConstrutorCaminhos
from projeto_agrupamento.avaliacao_modelos.analisador_perfis import (
    construir_perfis_clusters,
    gerar_projecao_visualizacao_2d,
)
from projeto_agrupamento.avaliacao_modelos.metricas_agrupamento import (
    PontoCotovelo,
    avaliar_estabilidade_ari,
    calcular_curva_cotovelo,
    calcular_metricas_com_degenerados,
)
from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroValidacaoContrato
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    AlgoritmoAgrupamento,
    ConfiguracaoProjeto,
)


@final
@dataclass(frozen=True)
class ResultadoAvaliacaoGold:
    """Resumo imutável da avaliação comparativa persistida no RustFS e MLflow."""

    run_id_avaliacao: str
    origem: str
    espaco_comparacao: str
    qtd_experimentos_avaliados: int
    curva_cotovelo: tuple[PontoCotovelo, ...]
    variancia_pca_visualizacao: dict[str, float]
    chave_avaliacao_gold: str
    chave_comparacao_gold: str
    chave_perfis_gold: str
    chave_projecao_gold: str
    chave_manifesto: str
    run_id_mlflow_avaliacao: str | None


def _df_para_parquet_bytes(df: pd.DataFrame, compressao: str) -> bytes:
    buf = io.BytesIO()
    comp: str | None = None if compressao == "none" else compressao
    df.to_parquet(buf, index=False, compression=comp)
    return buf.getvalue()


@final
class ServicoAvaliacao:
    """Avalia todos os experimentos da Etapa 05 no mesmo espaço de atributos declarado."""

    def __init__(
        self,
        configuracao: ConfiguracaoProjeto,
        cliente_rustfs: ClienteRustfs,
        mlflow_tracking_uri: str | None = None,
    ) -> None:
        self._configuracao = configuracao
        self._cliente_rustfs = cliente_rustfs
        self._caminhos = ConstrutorCaminhos(configuracao.coleta.datalake.prefixo_projeto)
        self._mlflow_uri = (
            mlflow_tracking_uri
            if mlflow_tracking_uri is not None
            else os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
        )

    def executar_avaliacao(
        self,
        run_id_modelagem: str,
        run_id_avaliacao: str | None = None,
        registrar_mlflow: bool = True,
    ) -> ResultadoAvaliacaoGold:
        """Executa avaliação comparativa, estabilidade ARI, cotovelo, perfis e projeção 2D."""
        origem = self._configuracao.coleta.origem
        datalake = self._configuracao.coleta.datalake
        semente = self._configuracao.modelos.semente
        compressao = self._configuracao.processamento.compressao_pandas
        features = self._configuracao.processamento.pre_processamento.atributos.incluir
        run_aval = run_id_avaliacao if run_id_avaliacao is not None else run_id_modelagem

        # 1. Carrega dataset de treino da Etapa 05 e manifesto de experimentos
        chave_treino = self._caminhos.chave_silver_dataset_parquet(
            "training", origem, run_id_modelagem
        )
        df_treino = pd.read_parquet(
            io.BytesIO(self._cliente_rustfs.ler_bytes(datalake.bucket_silver, chave_treino))
        )
        chave_man_mod = self._caminhos.chave_governanca_json(
            "manifests", origem, run_id_modelagem, "manifest_modelagem_gold.json"
        )
        manifesto_mod = self._cliente_rustfs.ler_json(datalake.bucket_governance, chave_man_mod)
        if not isinstance(manifesto_mod, dict) or not isinstance(
            manifesto_mod.get("experimentos"), list
        ):
            raise ErroValidacaoContrato("Manifesto da Etapa 05 inválido ou incompleto.")

        # 2. Espaço de comparação comum declarado explicitamente
        espaco_comum_nome = f"StandardScaler(SimpleImputer(median)({','.join(features)}))"
        x_bruto = df_treino[list(features)].astype("float64").to_numpy(dtype=np.float64)
        pipe_comum = Pipeline(
            steps=[("imputacao", SimpleImputer(strategy="median")), ("escala", StandardScaler())]
        )
        x_espaco_comum = np.asarray(pipe_comum.fit_transform(x_bruto), dtype=np.float64)

        # 3. Curva do cotovelo (k=2..8) no espaço comum
        curva_cotovelo = calcular_curva_cotovelo(
            matriz_espaco=x_espaco_comum,
            valores_k=(2, 3, 4, 5, 6, 7, 8),
            semente=semente,
        )

        # 4. Projeção 2D isolada exclusivamente para visualização
        df_projecao, var_pca_vis = gerar_projecao_visualizacao_2d(
            df_ids=df_treino,
            matriz_espaco_comum=x_espaco_comum,
            semente=semente,
        )

        # 5. Avaliação comparativa de todos os experimentos no espaço comum + ARI + perfis
        linhas_avaliacao: list[dict[str, object]] = []
        dfs_perfis: list[pd.DataFrame] = []

        for item_exp in manifesto_mod["experimentos"]:
            if not isinstance(item_exp, dict):
                continue
            exp_id = str(item_exp["identificador"])
            alg = cast(AlgoritmoAgrupamento, str(item_exp["algoritmo"]))
            escalonador = str(item_exp["escalonador"])
            chave_gold_exp = str(item_exp["chave_gold_clustering"])
            suporta_predict = bool(item_exp.get("suporta_predict", False))
            metricas_orig = item_exp.get("metricas_treino", {})
            inercia_orig: float | None = None
            if isinstance(metricas_orig, dict) and isinstance(
                metricas_orig.get("inercia"), (int, float)
            ):
                inercia_orig = float(metricas_orig["inercia"])

            df_atrib = pd.read_parquet(
                io.BytesIO(self._cliente_rustfs.ler_bytes(datalake.bucket_gold, chave_gold_exp))
            )
            df_atrib_treino = df_atrib.loc[df_atrib["particao"] == "training"].reset_index(drop=True)
            rotulos_treino = df_atrib_treino["cluster_id"].to_numpy(dtype=np.int64)

            metricas_comum = calcular_metricas_com_degenerados(
                matriz_espaco_comum=x_espaco_comum,
                rotulos=rotulos_treino,
                inercia=inercia_orig if alg == "kmeans" else None,
            )

            params_est = self._recuperar_parametros_experimento(alg, exp_id)
            inicio_custo = time.perf_counter()
            estabilidade = avaliar_estabilidade_ari(
                algoritmo=alg,
                parametros=params_est,
                matriz_espaco=x_espaco_comum,
                rotulos_referencia=rotulos_treino,
                n_reamostragens=5,
                fracao_amostra=0.85,
                semente=semente,
            )
            tempo_avaliacao_ms = round((time.perf_counter() - inicio_custo) * 1000.0, 3)

            linhas_avaliacao.append(
                {
                    "experimento": exp_id,
                    "algoritmo": alg,
                    "escalonador": escalonador,
                    "espaco_comparacao": espaco_comum_nome,
                    "suporta_predict": suporta_predict,
                    "n_clusters_validos": metricas_comum.n_clusters_validos,
                    "qtd_amostras_validas": metricas_comum.qtd_amostras_validas,
                    "qtd_ruido": metricas_comum.qtd_ruido,
                    "proporcao_ruido": metricas_comum.proporcao_ruido,
                    "tratamento_ruido": metricas_comum.tratamento_ruido,
                    "silhouette_espaco_comum": metricas_comum.silhouette_score,
                    "davies_bouldin_espaco_comum": metricas_comum.davies_bouldin_index,
                    "calinski_harabasz_espaco_comum": metricas_comum.calinski_harabasz_index,
                    "inercia_kmeans": metricas_comum.inercia,
                    "ari_medio_estabilidade": estabilidade.ari_medio,
                    "ari_desvio_padrao": estabilidade.ari_desvio_padrao,
                    "ari_minimo": estabilidade.ari_minimo,
                    "tempo_estabilidade_ms": tempo_avaliacao_ms,
                }
            )

            dfs_perfis.append(
                construir_perfis_clusters(
                    df_base=df_treino,
                    rotulos=rotulos_treino,
                    experimento=exp_id,
                    algoritmo=alg,
                    escalonador=escalonador,
                )
            )

        df_avaliacao = pd.DataFrame(linhas_avaliacao)
        df_comparacao = df_avaliacao.sort_values(
            by=["silhouette_espaco_comum", "ari_medio_estabilidade"],
            ascending=[False, False],
            na_position="last",
            kind="mergesort",
        ).reset_index(drop=True)
        df_perfis = pd.concat(dfs_perfis, ignore_index=True)

        # 6. Persistência na camada Gold do RustFS
        chave_aval = self._caminhos.chave_gold_artefato_parquet("model_evaluation", origem, run_aval)
        chave_comp = self._caminhos.chave_gold_artefato_parquet("model_comparison", origem, run_aval)
        chave_perf = self._caminhos.chave_gold_artefato_parquet("cluster_profiles", origem, run_aval)
        chave_proj = self._caminhos.chave_gold_artefato_parquet(
            "dimensionality_reduction", origem, run_aval
        )

        self._cliente_rustfs.gravar_bytes(
            datalake.bucket_gold, chave_aval, _df_para_parquet_bytes(df_avaliacao, compressao)
        )
        self._cliente_rustfs.gravar_bytes(
            datalake.bucket_gold, chave_comp, _df_para_parquet_bytes(df_comparacao, compressao)
        )
        self._cliente_rustfs.gravar_bytes(
            datalake.bucket_gold, chave_perf, _df_para_parquet_bytes(df_perfis, compressao)
        )
        self._cliente_rustfs.gravar_bytes(
            datalake.bucket_gold, chave_proj, _df_para_parquet_bytes(df_projecao, compressao)
        )

        # 7. Registro consolidado da avaliação no MLflow Server
        run_mlflow_id: str | None = None
        if registrar_mlflow:
            run_mlflow_id = self._registrar_avaliacao_mlflow(
                run_aval=run_aval,
                origem=origem,
                espaco_comum_nome=espaco_comum_nome,
                df_comparacao=df_comparacao,
                curva_cotovelo=curva_cotovelo,
                var_pca_vis=var_pca_vis,
            )

        chave_manifesto = self._caminhos.chave_governanca_json(
            "manifests", origem, run_aval, "manifest_avaliacao_gold.json"
        )
        self._cliente_rustfs.gravar_json(
            bucket=datalake.bucket_governance,
            chave=chave_manifesto,
            payload={
                "etapa": "06_avaliacao",
                "run_id_modelagem": run_id_modelagem,
                "run_id_avaliacao": run_aval,
                "source": origem,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "espaco_comparacao": espaco_comum_nome,
                "variancia_pca_visualizacao": var_pca_vis,
                "curva_cotovelo": [
                    {
                        "k": p.k,
                        "inercia": p.inercia,
                        "silhouette_score": p.silhouette_score,
                        "davies_bouldin_index": p.davies_bouldin_index,
                        "tempo_ms": p.tempo_ms,
                    }
                    for p in curva_cotovelo
                ],
                "artefatos_gold": {
                    "model_evaluation": chave_aval,
                    "model_comparison": chave_comp,
                    "cluster_profiles": chave_perf,
                    "dimensionality_reduction": chave_proj,
                },
                "run_id_mlflow_avaliacao": run_mlflow_id,
            },
        )

        return ResultadoAvaliacaoGold(
            run_id_avaliacao=run_aval,
            origem=origem,
            espaco_comparacao=espaco_comum_nome,
            qtd_experimentos_avaliados=int(len(df_avaliacao)),
            curva_cotovelo=curva_cotovelo,
            variancia_pca_visualizacao=var_pca_vis,
            chave_avaliacao_gold=chave_aval,
            chave_comparacao_gold=chave_comp,
            chave_perfis_gold=chave_perf,
            chave_projecao_gold=chave_proj,
            chave_manifesto=chave_manifesto,
            run_id_mlflow_avaliacao=run_mlflow_id,
        )

    def _recuperar_parametros_experimento(
        self,
        algoritmo: AlgoritmoAgrupamento,
        exp_id: str,
    ) -> dict[str, int | float | str | bool]:
        params = dict(self._configuracao.modelos.parametros_sklearn[algoritmo])
        if exp_id == "kmeans_k3":
            params["n_clusters"] = 3
        elif exp_id == "kmeans_k5":
            params["n_clusters"] = 5
        elif exp_id == "dbscan_eps035":
            params["eps"] = 0.35
        return params

    def _registrar_avaliacao_mlflow(
        self,
        run_aval: str,
        origem: str,
        espaco_comum_nome: str,
        df_comparacao: pd.DataFrame,
        curva_cotovelo: tuple[PontoCotovelo, ...],
        var_pca_vis: dict[str, float],
    ) -> str:
        cliente = MlflowClient(tracking_uri=self._mlflow_uri)
        exp = cliente.get_experiment_by_name("P04_YouTube_Engagement_Clustering")
        exp_id = (
            str(exp.experiment_id)
            if exp is not None
            else str(cliente.create_experiment("P04_YouTube_Engagement_Clustering"))
        )
        run = cliente.create_run(
            experiment_id=exp_id,
            run_name=f"{run_aval}__avaliacao_comparativa",
            tags={
                "projeto": "P04",
                "etapa": "06_avaliacao",
                "origem": origem,
                "run_id_avaliacao": run_aval,
            },
        )
        run_id = str(run.info.run_id)
        try:
            cliente.log_param(run_id, "espaco_comparacao", espaco_comum_nome)
            cliente.log_param(run_id, "qtd_experimentos", str(len(df_comparacao)))
            for chave_v, val_v in var_pca_vis.items():
                cliente.log_metric(run_id, f"pca_vis_{chave_v}", float(val_v))
            for ponto in curva_cotovelo:
                cliente.log_metric(run_id, "cotovelo_inercia", float(ponto.inercia), step=ponto.k)
                if ponto.silhouette_score is not None:
                    cliente.log_metric(
                        run_id,
                        "cotovelo_silhouette",
                        float(ponto.silhouette_score),
                        step=ponto.k,
                    )
            for _, row in df_comparacao.iterrows():
                prefixo = str(row["experimento"])
                if pd.notna(row["silhouette_espaco_comum"]):
                    cliente.log_metric(
                        run_id, f"{prefixo}__silhouette_comum", float(row["silhouette_espaco_comum"])
                    )
                if pd.notna(row["ari_medio_estabilidade"]):
                    cliente.log_metric(
                        run_id, f"{prefixo}__ari_medio", float(row["ari_medio_estabilidade"])
                    )
            cliente.set_terminated(run_id, status="FINISHED")
        except Exception:
            cliente.set_terminated(run_id, status="FAILED")
            raise
        return run_id

