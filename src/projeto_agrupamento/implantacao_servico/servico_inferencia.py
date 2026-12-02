"""Serviço de inferência em produção (K-Means predict + batch transdutivo para DBSCAN)."""

import io
import math
import pickle
from dataclasses import dataclass
from typing import Protocol, final, runtime_checkable

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.construtor_caminhos import ConstrutorCaminhos
from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroValidacaoContrato
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import ConfiguracaoProjeto


@runtime_checkable
class EstimadorComPredict(Protocol):
    """Protocolo para estimadores que suportam inferência nativa via predict()."""

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        """Atribui clusters para novas amostras já pré-processadas."""
        ...


@final
@dataclass(frozen=True)
class PacoteModeloCarregado:
    """Artefato completo carregado do RustFS (preprocessor + estimador + metadados)."""

    experimento: str
    algoritmo: str
    suporta_predict: bool
    features: tuple[str, ...]
    preprocessador: Pipeline
    estimador: object
    perfis_por_cluster: dict[int, str]


@final
@dataclass(frozen=True)
class ResultadoPrevisaoVideo:
    """Resultado tipado da inferência de um único vídeo via modelo campeão."""

    cluster_id: int
    perfil_qualitativo: str
    log_views: float
    engagement_rate: float | None
    experimento: str


@final
class ServicoInferencia:
    """Executa inferência K-Means (predict) com preprocessor vinculado e grava Gold predictions."""

    def __init__(
        self,
        configuracao: ConfiguracaoProjeto,
        cliente_rustfs: ClienteRustfs,
    ) -> None:
        self._configuracao = configuracao
        self._cliente_rustfs = cliente_rustfs
        self._caminhos = ConstrutorCaminhos(configuracao.coleta.datalake.prefixo_projeto)

    def carregar_modelo_campeao(self, run_id_selecao: str) -> PacoteModeloCarregado:
        """Carrega o pacote serializado do modelo @champion e seus perfis qualitativos."""
        origem = self._configuracao.coleta.origem
        datalake = self._configuracao.coleta.datalake

        chave_man = self._caminhos.chave_governanca_json(
            "manifests", origem, run_id_selecao, "manifest_selecao_modelo.json"
        )
        manifesto = self._cliente_rustfs.ler_json(datalake.bucket_governance, chave_man)
        if not isinstance(manifesto, dict) or not isinstance(manifesto.get("campeao"), dict):
            raise ErroValidacaoContrato("Manifesto de seleção inválido ou ausente.")

        campeao = manifesto["campeao"]
        experimento = str(campeao["experimento"])
        chave_modelo = str(campeao["chave_modelo_serializado"])
        bucket_modelo = str(campeao.get("bucket_modelo", datalake.bucket_mlflow_artifacts))

        bytes_modelo = self._cliente_rustfs.ler_bytes(bucket_modelo, chave_modelo)
        pacote_bruto: object = pickle.loads(bytes_modelo)
        if not isinstance(pacote_bruto, dict):
            raise ErroValidacaoContrato("Pacote serializado do modelo inválido.")

        preprocessador = pacote_bruto.get("preprocessador")
        if not isinstance(preprocessador, Pipeline):
            raise ErroValidacaoContrato("Preprocessor sklearn ausente no pacote do modelo.")

        # Carrega perfis qualitativos da camada Gold
        chave_perfis = self._caminhos.chave_gold_artefato_parquet(
            "cluster_profiles", origem, run_id_selecao
        )
        df_perfis = pd.read_parquet(
            io.BytesIO(self._cliente_rustfs.ler_bytes(datalake.bucket_gold, chave_perfis))
        )
        df_perfis_camp = df_perfis.loc[df_perfis["experimento"] == experimento]
        perfis_mapa: dict[int, str] = {
            int(cid): str(desc)
            for cid, desc in zip(
                df_perfis_camp["cluster_id"],
                df_perfis_camp["perfil_qualitativo"],
                strict=True,
            )
        }

        features_raw = pacote_bruto.get("features")
        features = (
            tuple(str(f) for f in features_raw)
            if isinstance(features_raw, (list, tuple))
            else self._configuracao.processamento.pre_processamento.atributos.incluir
        )

        return PacoteModeloCarregado(
            experimento=experimento,
            algoritmo=str(pacote_bruto.get("algoritmo", "kmeans")),
            suporta_predict=bool(pacote_bruto.get("suporta_predict", False)),
            features=features,
            preprocessador=preprocessador,
            estimador=pacote_bruto.get("estimador"),
            perfis_por_cluster=perfis_mapa,
        )

    def prever_video_individual(
        self,
        pacote: PacoteModeloCarregado,
        view_count: int,
        like_count: int,
        comment_count: int,
    ) -> ResultadoPrevisaoVideo:
        """Executa inferência para um novo vídeo usando apenas o preprocessor ajustado no treino."""
        if not pacote.suporta_predict or not isinstance(pacote.estimador, EstimadorComPredict):
            raise ErroValidacaoContrato(
                f"O algoritmo '{pacote.algoritmo}' é transdutivo e não suporta predict() "
                "individual; execute reagrupamento em lote (batch)."
            )
        if view_count < 0 or like_count < 0 or comment_count < 0:
            raise ErroValidacaoContrato("Contagens de vídeo não podem ser negativas.")

        log_views = math.log1p(float(view_count))
        eng_rate: float | None = (
            float(like_count + comment_count) / float(view_count) if view_count > 0 else None
        )
        entrada = np.array(
            [[log_views, np.nan if eng_rate is None else eng_rate]],
            dtype=np.float64,
        )
        entrada_proc = np.asarray(pacote.preprocessador.transform(entrada), dtype=np.float64)
        rotulo = int(pacote.estimador.predict(entrada_proc)[0])
        perfil = pacote.perfis_por_cluster.get(rotulo, f"Cluster {rotulo}")
        return ResultadoPrevisaoVideo(
            cluster_id=rotulo,
            perfil_qualitativo=perfil,
            log_views=round(log_views, 6),
            engagement_rate=round(eng_rate, 6) if eng_rate is not None else None,
            experimento=pacote.experimento,
        )

    def gerar_e_persistir_previsoes_validacao(self, run_id_selecao: str) -> str:
        """Aplica o modelo campeão no lote de validação Silver e persiste em Gold predictions."""
        origem = self._configuracao.coleta.origem
        datalake = self._configuracao.coleta.datalake
        compressao = self._configuracao.processamento.compressao_pandas

        pacote = self.carregar_modelo_campeao(run_id_selecao)
        if not pacote.suporta_predict or not isinstance(pacote.estimador, EstimadorComPredict):
            raise ErroValidacaoContrato(
                f"Modelo '{pacote.experimento}' é transdutivo; inferência batch requer reagrupamento."
            )

        chave_val = self._caminhos.chave_silver_dataset_parquet("validation", origem, run_id_selecao)
        df_val = pd.read_parquet(
            io.BytesIO(self._cliente_rustfs.ler_bytes(datalake.bucket_silver, chave_val))
        )
        x_val = df_val[list(pacote.features)].astype("float64").to_numpy(dtype=np.float64)
        x_val_proc = np.asarray(pacote.preprocessador.transform(x_val), dtype=np.float64)
        rotulos = np.asarray(pacote.estimador.predict(x_val_proc), dtype=np.int64)
        perfis = [pacote.perfis_por_cluster.get(int(r), f"Cluster {int(r)}") for r in rotulos]

        df_pred = df_val[["video_id", "channel_id", "collected_at", *pacote.features]].assign(
            cluster_id_previsto=rotulos,
            perfil_qualitativo=perfis,
            experimento_campeao=pacote.experimento,
        )

        chave_pred = self._caminhos.chave_gold_artefato_parquet(
            "predictions", origem, run_id_selecao
        )
        buf = io.BytesIO()
        comp: str | None = None if compressao == "none" else compressao
        df_pred.to_parquet(buf, index=False, compression=comp)
        self._cliente_rustfs.gravar_bytes(datalake.bucket_gold, chave_pred, buf.getvalue())
        return chave_pred

