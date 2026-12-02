"""Serviço de orquestração da Etapa 05: datasets Silver, treino, MLflow e atribuições Gold."""

import hashlib
import io
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import final

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.construtor_caminhos import (
    ConstrutorCaminhos,
    ParticaoDatasetSilver,
)
from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroConfiguracao
from projeto_agrupamento.coleta_dados.servico_coleta import obter_versoes_bibliotecas
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    AlgoritmoAgrupamento,
    ConfiguracaoProjeto,
    TipoEscalonadorComparacao,
)
from projeto_agrupamento.modelagem_agrupamento.motor_pycaret import MotorPycaret
from projeto_agrupamento.modelagem_agrupamento.motor_sklearn import (
    MotorSklearn,
    ResultadoTreinoExperimento,
)
from projeto_agrupamento.modelagem_agrupamento.rastreador_mlflow import (
    RastreadorMlflow,
    RegistroRunMlflow,
)


@final
@dataclass(frozen=True)
class ExperimentoRegistrado:
    """Metadados de um experimento executado na Etapa 05 (sem escolha de vencedor)."""

    identificador: str
    algoritmo: AlgoritmoAgrupamento
    escalonador: str
    chave_gold_clustering: str
    chave_modelo_serializado: str
    run_id_mlflow: str | None
    metricas_treino: dict[str, float]
    suporta_predict: bool


@final
@dataclass(frozen=True)
class ResultadoModelagemGold:
    """Resumo imutável da execução da Etapa 05 no RustFS e MLflow."""

    run_id_modelagem: str
    run_id_features_entrada: str
    qtd_treino: int
    qtd_validacao: int
    experimentos: tuple[ExperimentoRegistrado, ...]
    chave_centroides_gold: str
    chave_ruido_gold: str
    chave_manifesto: str


def _df_para_parquet_bytes(df: pd.DataFrame, compressao: str) -> bytes:
    buf = io.BytesIO()
    comp: str | None = None if compressao == "none" else compressao
    df.to_parquet(buf, index=False, compression=comp)
    return buf.getvalue()


@final
class ServicoModelagem:
    """Executa experimentos de clustering configurados via YAML sem escolher vencedor."""

    def __init__(
        self,
        configuracao: ConfiguracaoProjeto,
        cliente_rustfs: ClienteRustfs,
        rastreador_mlflow: RastreadorMlflow | None = None,
    ) -> None:
        self._configuracao = configuracao
        self._cliente_rustfs = cliente_rustfs
        self._rastreador_mlflow = rastreador_mlflow
        self._caminhos = ConstrutorCaminhos(configuracao.coleta.datalake.prefixo_projeto)
        self._motor_sklearn = MotorSklearn()

    def executar_modelagem(
        self,
        run_id_features_entrada: str,
        run_id_modelagem: str,
        proporcao_validacao: float = 0.2,
    ) -> ResultadoModelagemGold:
        """Separa datasets Silver, treina modelos configurados, loga no MLflow e grava Gold."""
        if self._configuracao.motores.motor_machine_learning == "pycaret":
            MotorPycaret().verificar_disponibilidade()
            raise ErroConfiguracao(
                "Integração de treino ativo com PyCaret requer validação do catálogo real "
                "da versão instalada."
            )

        origem = self._configuracao.coleta.origem
        datalake = self._configuracao.coleta.datalake
        semente = self._configuracao.modelos.semente
        compressao = self._configuracao.processamento.compressao_pandas
        features = self._configuracao.processamento.pre_processamento.atributos.incluir

        chave_feat = self._caminhos.chave_silver_features_parquet(origem, run_id_features_entrada)
        df_completo = pd.read_parquet(
            io.BytesIO(self._cliente_rustfs.ler_bytes(datalake.bucket_silver, chave_feat))
        )

        # Separação determinística treino/validação antes de qualquer transformação aprendida
        df_treino, df_validacao = train_test_split(
            df_completo,
            test_size=proporcao_validacao,
            random_state=semente,
            shuffle=True,
        )
        df_treino = df_treino.reset_index(drop=True)
        df_validacao = df_validacao.reset_index(drop=True)

        # Persiste datasets Silver (training, validation, reference) no RustFS
        particoes: tuple[tuple[ParticaoDatasetSilver, pd.DataFrame], ...] = (
            ("training", df_treino),
            ("validation", df_validacao),
            ("reference", df_completo),
        )
        for particao, df_part in particoes:
            self._cliente_rustfs.gravar_bytes(
                bucket=datalake.bucket_silver,
                chave=self._caminhos.chave_silver_dataset_parquet(
                    particao, origem, run_id_modelagem
                ),
                conteudo=_df_para_parquet_bytes(df_part, compressao),
            )

        x_treino = df_treino[list(features)].astype("float64").to_numpy(dtype=np.float64)
        x_validacao = df_validacao[list(features)].astype("float64").to_numpy(dtype=np.float64)

        plano_execucao = self._montar_plano_experimentos()
        experimentos_reg: list[ExperimentoRegistrado] = []
        linhas_centroides: list[dict[str, object]] = []
        linhas_ruido: list[dict[str, object]] = []

        for exp_id, algoritmo, params, esc_override in plano_execucao:
            res = self._motor_sklearn.treinar_experimento(
                identificador_experimento=exp_id,
                algoritmo=algoritmo,
                parametros=params,
                x_treino=x_treino,
                x_validacao=x_validacao,
                config_pre=self._configuracao.processamento.pre_processamento,
                config_reducao=self._configuracao.atributos.reducao_dimensional,
                escalonador_override=esc_override,
            )

            chave_gold = self._caminhos.chave_gold_clustering_parquet(
                algoritmo=algoritmo,
                origem=origem,
                run_id=run_id_modelagem,
                identificador_experimento=exp_id,
            )
            df_atrib = self._construir_df_atribuicoes(df_treino, df_validacao, res)
            self._cliente_rustfs.gravar_bytes(
                bucket=datalake.bucket_gold,
                chave=chave_gold,
                conteudo=_df_para_parquet_bytes(df_atrib, compressao),
            )

            # Persiste pipeline + estimador ajustado no bucket mlflow-artifacts (sem disco local)
            chave_modelo = (
                f"modelos/{origem}/{run_id_modelagem}/{exp_id}/pipeline_modelo.pkl"
            )
            bytes_modelo = pickle.dumps(
                {
                    "preprocessador": res.pipeline_preprocessamento,
                    "estimador": res.estimador_ajustado,
                    "features": features,
                    "algoritmo": algoritmo,
                    "suporta_predict": res.suporta_predict,
                }
            )
            self._cliente_rustfs.gravar_bytes(
                bucket=datalake.bucket_mlflow_artifacts,
                chave=chave_modelo,
                conteudo=bytes_modelo,
            )

            # Coleta centroides (K-Means) e ruído (DBSCAN)
            if res.centroides_espaco_processado is not None:
                for idx_c, vetor in enumerate(res.centroides_espaco_processado):
                    linha_c: dict[str, object] = {
                        "experimento": exp_id,
                        "algoritmo": algoritmo,
                        "escalonador": res.escalonador,
                        "cluster_id": idx_c,
                    }
                    for idx_f, nome_f in enumerate(features):
                        if idx_f < len(vetor):
                            linha_c[f"centroide_{nome_f}"] = float(vetor[idx_f])
                    linhas_centroides.append(linha_c)

            if algoritmo == "dbscan":
                mascara_ruido = res.rotulos_treino == -1
                if bool(np.any(mascara_ruido)):
                    df_r = df_treino.loc[mascara_ruido, ["video_id", "channel_id", *features]]
                    for _, row in df_r.iterrows():
                        linhas_ruido.append(
                            {
                                "experimento": exp_id,
                                "escalonador": res.escalonador,
                                "video_id": str(row["video_id"]),
                                "channel_id": str(row["channel_id"]),
                                "cluster_id": -1,
                            }
                        )

            registro_mlflow: RegistroRunMlflow | None = None
            if self._rastreador_mlflow is not None:
                registro_mlflow = self._rastreador_mlflow.registrar_experimento(
                    resultado=res,
                    motor_processamento=self._configuracao.motores.motor_processamento,
                    motor_ml=self._configuracao.motores.motor_machine_learning,
                    run_id_pipeline=run_id_modelagem,
                    origem=origem,
                    semente=semente,
                    features_utilizadas=features,
                    chave_gold_parquet=chave_gold,
                )

            experimentos_reg.append(
                ExperimentoRegistrado(
                    identificador=exp_id,
                    algoritmo=algoritmo,
                    escalonador=res.escalonador,
                    chave_gold_clustering=chave_gold,
                    chave_modelo_serializado=chave_modelo,
                    run_id_mlflow=(
                        registro_mlflow.run_id_mlflow if registro_mlflow is not None else None
                    ),
                    metricas_treino=res.metricas_treino,
                    suporta_predict=res.suporta_predict,
                )
            )

        chave_centroides = self._caminhos.chave_gold_artefato_parquet(
            "cluster_centroids", origem, run_id_modelagem
        )
        df_centroides = pd.DataFrame(linhas_centroides)
        self._cliente_rustfs.gravar_bytes(
            bucket=datalake.bucket_gold,
            chave=chave_centroides,
            conteudo=_df_para_parquet_bytes(df_centroides, compressao),
        )

        chave_ruido = self._caminhos.chave_gold_artefato_parquet(
            "cluster_noise", origem, run_id_modelagem
        )
        df_ruido = (
            pd.DataFrame(linhas_ruido)
            if linhas_ruido
            else pd.DataFrame(
                columns=["experimento", "escalonador", "video_id", "channel_id", "cluster_id"]
            )
        )
        self._cliente_rustfs.gravar_bytes(
            bucket=datalake.bucket_gold,
            chave=chave_ruido,
            conteudo=_df_para_parquet_bytes(df_ruido, compressao),
        )

        chave_manifesto = self._caminhos.chave_governanca_json(
            categoria="manifests",
            origem=origem,
            run_id=run_id_modelagem,
            nome_arquivo="manifest_modelagem_gold.json",
        )
        payload_manifesto: dict[str, object] = {
            "etapa": "05_modelagem",
            "run_id_features_entrada": run_id_features_entrada,
            "run_id_modelagem": run_id_modelagem,
            "source": origem,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "modelo_vencedor_selecionado": False,
            "motores": {
                "processamento": self._configuracao.motores.motor_processamento,
                "machine_learning": self._configuracao.motores.motor_machine_learning,
            },
            "versoes_bibliotecas": obter_versoes_bibliotecas(),
            "features_utilizadas": list(features),
            "qtd_treino": int(len(df_treino)),
            "qtd_validacao": int(len(df_validacao)),
            "chave_centroides_gold": chave_centroides,
            "chave_ruido_gold": chave_ruido,
            "experimentos": [
                {
                    "identificador": e.identificador,
                    "algoritmo": e.algoritmo,
                    "escalonador": e.escalonador,
                    "chave_gold_clustering": e.chave_gold_clustering,
                    "chave_modelo_serializado": e.chave_modelo_serializado,
                    "run_id_mlflow": e.run_id_mlflow,
                    "suporta_predict": e.suporta_predict,
                    "metricas_treino": e.metricas_treino,
                }
                for e in experimentos_reg
            ],
        }
        bytes_manifesto = self._cliente_rustfs.gravar_json(
            bucket=datalake.bucket_governance,
            chave=chave_manifesto,
            payload=payload_manifesto,
        )
        _ = hashlib.sha256(bytes_manifesto).hexdigest()

        return ResultadoModelagemGold(
            run_id_modelagem=run_id_modelagem,
            run_id_features_entrada=run_id_features_entrada,
            qtd_treino=int(len(df_treino)),
            qtd_validacao=int(len(df_validacao)),
            experimentos=tuple(experimentos_reg),
            chave_centroides_gold=chave_centroides,
            chave_ruido_gold=chave_ruido,
            chave_manifesto=chave_manifesto,
        )

    def _montar_plano_experimentos(
        self,
    ) -> list[
        tuple[
            str,
            AlgoritmoAgrupamento,
            dict[str, int | float | str | bool],
            TipoEscalonadorComparacao | None,
        ]
    ]:
        plano: list[
            tuple[
                str,
                AlgoritmoAgrupamento,
                dict[str, int | float | str | bool],
                TipoEscalonadorComparacao | None,
            ]
        ] = []
        modelos_cfg = self._configuracao.modelos
        comp_cfg = self._configuracao.processamento.pre_processamento.comparacao

        # 1. Algoritmos ativos com configuração padrão do YAML
        for alg in modelos_cfg.algoritmos_ativos:
            params_base = dict(modelos_cfg.parametros_sklearn[alg])
            plano.append((f"{alg}_padrao", alg, params_base, None))

        # 2. Comparação de escalonadores (inclui baseline sem_escalonamento) com K-Means
        if comp_cfg.habilitado and "kmeans" in modelos_cfg.algoritmos_ativos:
            params_km = dict(modelos_cfg.parametros_sklearn["kmeans"])
            for esc in comp_cfg.escalonadores:
                if esc == "StandardScaler":
                    continue  # já coberto em kmeans_padrao
                plano.append((f"kmeans_{esc}", "kmeans", params_km, esc))

        # 3. Variações didáticas de hiperparâmetros (k para K-Means, eps para DBSCAN)
        if "kmeans" in modelos_cfg.algoritmos_ativos:
            params_km_base = dict(modelos_cfg.parametros_sklearn["kmeans"])
            for k_alt in (3, 5):
                if params_km_base.get("n_clusters") != k_alt:
                    p_alt = dict(params_km_base)
                    p_alt["n_clusters"] = k_alt
                    plano.append((f"kmeans_k{k_alt}", "kmeans", p_alt, None))

        if "dbscan" in modelos_cfg.algoritmos_ativos:
            params_db_alt = dict(modelos_cfg.parametros_sklearn["dbscan"])
            params_db_alt["eps"] = 0.35
            plano.append(("dbscan_eps035", "dbscan", params_db_alt, None))

        return plano

    @staticmethod
    def _construir_df_atribuicoes(
        df_treino: pd.DataFrame,
        df_validacao: pd.DataFrame,
        res: ResultadoTreinoExperimento,
    ) -> pd.DataFrame:
        parte_treino = df_treino[["video_id", "channel_id", "collected_at"]].assign(
            particao="training",
            cluster_id=res.rotulos_treino,
            algoritmo=res.algoritmo,
            escalonador=res.escalonador,
            experimento=res.identificador_experimento,
        )
        if res.rotulos_validacao is not None:
            parte_val = df_validacao[["video_id", "channel_id", "collected_at"]].assign(
                particao="validation",
                cluster_id=res.rotulos_validacao,
                algoritmo=res.algoritmo,
                escalonador=res.escalonador,
                experimento=res.identificador_experimento,
            )
            return pd.concat([parte_treino, parte_val], ignore_index=True)
        return parte_treino
