"""Serviço de orquestração da Etapa 07: seleção multicritério, Gold e MLflow Registry."""

import io
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import final

import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.construtor_caminhos import ConstrutorCaminhos
from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroValidacaoContrato
from projeto_agrupamento.coleta_dados.servico_coleta import obter_versoes_bibliotecas
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import ConfiguracaoProjeto
from projeto_agrupamento.selecao_modelo.criterios_selecao import (
    carregar_configuracao_selecao,
    pontuar_e_selecionar_modelos,
)


@final
@dataclass(frozen=True)
class ResultadoSelecaoModelo:
    """Resumo imutável da seleção do modelo campeão e registro no MLflow Registry."""

    run_id_selecao: str
    origem: str
    experimento_campeao: str
    algoritmo_campeao: str
    escalonador_campeao: str
    pontuacao_final: float
    chave_modelo_serializado: str
    run_id_mlflow_campeao: str
    nome_modelo_registry: str
    versao_modelo_registry: str | None
    alias_campeao: str
    chave_selecao_gold: str
    chave_manifesto: str


def _df_para_parquet_bytes(df: pd.DataFrame, compressao: str) -> bytes:
    buf = io.BytesIO()
    comp: str | None = None if compressao == "none" else compressao
    df.to_parquet(buf, index=False, compression=comp)
    return buf.getvalue()


@final
class ServicoSelecao:
    """Aplica seleção multicritério, grava model_selection Gold e promove no MLflow Registry."""

    def __init__(
        self,
        configuracao: ConfiguracaoProjeto,
        cliente_rustfs: ClienteRustfs,
        caminho_selecao_yaml: Path,
        mlflow_tracking_uri: str | None = None,
    ) -> None:
        self._configuracao = configuracao
        self._cliente_rustfs = cliente_rustfs
        self._config_selecao = carregar_configuracao_selecao(caminho_selecao_yaml)
        self._caminhos = ConstrutorCaminhos(configuracao.coleta.datalake.prefixo_projeto)
        self._mlflow_uri = (
            mlflow_tracking_uri
            if mlflow_tracking_uri is not None
            else os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
        )

    def executar_selecao(
        self,
        run_id_avaliacao: str,
        registrar_registry: bool = True,
    ) -> ResultadoSelecaoModelo:
        """Seleciona modelo campeão com evidências e vincula preprocessor/versões no Registry."""
        origem = self._configuracao.coleta.origem
        datalake = self._configuracao.coleta.datalake
        compressao = self._configuracao.processamento.compressao_pandas
        features = self._configuracao.processamento.pre_processamento.atributos.incluir

        chave_comp = self._caminhos.chave_gold_artefato_parquet(
            "model_comparison", origem, run_id_avaliacao
        )
        df_comp = pd.read_parquet(
            io.BytesIO(self._cliente_rustfs.ler_bytes(datalake.bucket_gold, chave_comp))
        )
        df_selecao = pontuar_e_selecionar_modelos(df_comp, self._config_selecao)
        campeao = df_selecao.iloc[0]

        exp_campeao = str(campeao["experimento"])
        alg_campeao = str(campeao["algoritmo"])
        esc_campeao = str(campeao["escalonador"])
        pontuacao = float(campeao["pontuacao_final"])

        # Vincula ao manifesto da Etapa 05 para recuperar chave do preprocessor + estimador e run MLflow
        chave_man_mod = self._caminhos.chave_governanca_json(
            "manifests", origem, run_id_avaliacao, "manifest_modelagem_gold.json"
        )
        manifesto_mod = self._cliente_rustfs.ler_json(datalake.bucket_governance, chave_man_mod)
        if not isinstance(manifesto_mod, dict) or not isinstance(
            manifesto_mod.get("experimentos"), list
        ):
            raise ErroValidacaoContrato("Manifesto da Etapa 05 ausente ou inválido.")

        registro_mod = next(
            (
                item
                for item in manifesto_mod["experimentos"]
                if isinstance(item, dict) and item.get("identificador") == exp_campeao
            ),
            None,
        )
        if registro_mod is None:
            raise ErroValidacaoContrato(
                f"Experimento campeão '{exp_campeao}' não encontrado no manifesto de modelagem."
            )

        chave_modelo = str(registro_mod["chave_modelo_serializado"])
        run_mlflow_campeao = str(registro_mod["run_id_mlflow"])

        # Persiste tabela de seleção na camada Gold
        chave_selecao_gold = self._caminhos.chave_gold_artefato_parquet(
            "model_selection", origem, run_id_avaliacao
        )
        self._cliente_rustfs.gravar_bytes(
            datalake.bucket_gold,
            chave_selecao_gold,
            _df_para_parquet_bytes(df_selecao, compressao),
        )

        # Registra versão no MLflow Model Registry com alias 'champion' e metadados vinculados
        versao_registry: str | None = None
        if registrar_registry:
            versao_registry = self._registrar_no_model_registry(
                run_id_mlflow=run_mlflow_campeao,
                exp_campeao=exp_campeao,
                alg_campeao=alg_campeao,
                esc_campeao=esc_campeao,
                chave_modelo=chave_modelo,
                origem=origem,
                features=features,
                pontuacao=pontuacao,
            )

        chave_manifesto = self._caminhos.chave_governanca_json(
            "manifests", origem, run_id_avaliacao, "manifest_selecao_modelo.json"
        )
        self._cliente_rustfs.gravar_json(
            bucket=datalake.bucket_governance,
            chave=chave_manifesto,
            payload={
                "etapa": "07_selecao_modelo",
                "run_id_selecao": run_id_avaliacao,
                "source": origem,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "campeao": {
                    "experimento": exp_campeao,
                    "algoritmo": alg_campeao,
                    "escalonador": esc_campeao,
                    "pontuacao_final": pontuacao,
                    "chave_modelo_serializado": chave_modelo,
                    "bucket_modelo": datalake.bucket_mlflow_artifacts,
                    "run_id_mlflow": run_mlflow_campeao,
                    "features": list(features),
                },
                "registry": {
                    "nome_modelo": self._config_selecao.nome_modelo_registry,
                    "versao": versao_registry,
                    "alias": self._config_selecao.alias_campeao,
                },
                "versoes_bibliotecas": obter_versoes_bibliotecas(),
                "chave_selecao_gold": chave_selecao_gold,
            },
        )

        return ResultadoSelecaoModelo(
            run_id_selecao=run_id_avaliacao,
            origem=origem,
            experimento_campeao=exp_campeao,
            algoritmo_campeao=alg_campeao,
            escalonador_campeao=esc_campeao,
            pontuacao_final=pontuacao,
            chave_modelo_serializado=chave_modelo,
            run_id_mlflow_campeao=run_mlflow_campeao,
            nome_modelo_registry=self._config_selecao.nome_modelo_registry,
            versao_modelo_registry=versao_registry,
            alias_campeao=self._config_selecao.alias_campeao,
            chave_selecao_gold=chave_selecao_gold,
            chave_manifesto=chave_manifesto,
        )

    def _registrar_no_model_registry(
        self,
        run_id_mlflow: str,
        exp_campeao: str,
        alg_campeao: str,
        esc_campeao: str,
        chave_modelo: str,
        origem: str,
        features: tuple[str, ...],
        pontuacao: float,
    ) -> str:
        cliente = MlflowClient(tracking_uri=self._mlflow_uri)
        nome_modelo = self._config_selecao.nome_modelo_registry
        try:
            cliente.get_registered_model(nome_modelo)
        except MlflowException:
            cliente.create_registered_model(
                name=nome_modelo,
                description="P04 — Agrupamento não supervisionado de alcance e engajamento YouTube PT-BR.",
            )

        versoes_bib = obter_versoes_bibliotecas()
        mv = cliente.create_model_version(
            name=nome_modelo,
            source=f"s3://{self._configuracao.coleta.datalake.bucket_mlflow_artifacts}/{chave_modelo}",
            run_id=run_id_mlflow,
            tags={
                "experimento": exp_campeao,
                "algoritmo": alg_campeao,
                "escalonador": esc_campeao,
                "origem": origem,
                "features": ",".join(features),
                "pontuacao_multicriterio": f"{pontuacao:.6f}",
                "versao_sklearn": versoes_bib.get("scikit-learn", "desconhecida"),
            },
            description=(
                f"Modelo campeão ({exp_campeao}) com preprocessor ajustado no treino e "
                f"pontuação multicritério {pontuacao:.4f}."
            ),
        )
        versao = str(mv.version)
        cliente.set_registered_model_alias(
            name=nome_modelo,
            alias=self._config_selecao.alias_campeao,
            version=versao,
        )
        return versao

