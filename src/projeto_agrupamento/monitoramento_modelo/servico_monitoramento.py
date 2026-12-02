"""Serviço de orquestração da Etapa 09: persiste 7 categorias no bucket monitoring RustFS."""

import io
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import final

import numpy as np
import pandas as pd

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.construtor_caminhos import (
    CategoriaMonitoramento,
    ConstrutorCaminhos,
)
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import ConfiguracaoProjeto
from projeto_agrupamento.implantacao_servico.servico_inferencia import (
    EstimadorComPredict,
    ServicoInferencia,
)
from projeto_agrupamento.monitoramento_modelo.configuracao_monitoramento import (
    carregar_configuracao_monitoramento,
)
from projeto_agrupamento.monitoramento_modelo.detector_drift import avaliar_lote_monitoramento


@final
@dataclass(frozen=True)
class ResultadoMonitoramento:
    """Resumo imutável dos artefatos gravados no bucket monitoring do RustFS."""

    run_id: str
    origem: str
    severidade_geral: str
    qtd_alertas: int
    chaves_monitoring: dict[str, str]
    latencia_inferencia_ms: float


@final
class ServicoMonitoramento:
    """Compara baseline (training) vs lote atual (validation) e grava relatórios no RustFS."""

    def __init__(
        self,
        configuracao: ConfiguracaoProjeto,
        cliente_rustfs: ClienteRustfs,
        caminho_monitoramento_yaml: Path,
    ) -> None:
        self._configuracao = configuracao
        self._cliente_rustfs = cliente_rustfs
        self._config_mon = carregar_configuracao_monitoramento(caminho_monitoramento_yaml)
        self._caminhos = ConstrutorCaminhos(configuracao.coleta.datalake.prefixo_projeto)

    def executar_monitoramento(self, run_id: str) -> ResultadoMonitoramento:
        """Executa verificações sobre youtube_api_v1 e grava nas 7 pastas de monitoring/."""
        origem = self._configuracao.coleta.origem
        datalake = self._configuracao.coleta.datalake
        features = self._configuracao.processamento.pre_processamento.atributos.incluir
        instante_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        # 1. Carrega baseline (training) e lote atual (validation)
        df_base = pd.read_parquet(
            io.BytesIO(
                self._cliente_rustfs.ler_bytes(
                    datalake.bucket_silver,
                    self._caminhos.chave_silver_dataset_parquet("training", origem, run_id),
                )
            )
        )
        df_atual = pd.read_parquet(
            io.BytesIO(
                self._cliente_rustfs.ler_bytes(
                    datalake.bucket_silver,
                    self._caminhos.chave_silver_dataset_parquet("validation", origem, run_id),
                )
            )
        )

        # 2. Carrega modelo campeão e mede latência real de inferência em lote
        pacote = ServicoInferencia(self._configuracao, self._cliente_rustfs).carregar_modelo_campeao(
            run_id
        )
        assert isinstance(pacote.estimador, EstimadorComPredict)

        x_base = df_base[list(features)].astype("float64").to_numpy(dtype=np.float64)
        x_atual = df_atual[list(features)].astype("float64").to_numpy(dtype=np.float64)

        rotulos_base = np.asarray(
            pacote.estimador.predict(
                np.asarray(pacote.preprocessador.transform(x_base), dtype=np.float64)
            ),
            dtype=np.int64,
        )

        inicio_inf = time.perf_counter()
        rotulos_atual = np.asarray(
            pacote.estimador.predict(
                np.asarray(pacote.preprocessador.transform(x_atual), dtype=np.float64)
            ),
            dtype=np.int64,
        )
        latencia_ms = (time.perf_counter() - inicio_inf) * 1000.0

        # Estabilidade pareada determinística na baseline (verifica consistência de re-inferência)
        rotulos_base_re = np.asarray(
            pacote.estimador.predict(
                np.asarray(pacote.preprocessador.transform(x_base), dtype=np.float64)
            ),
            dtype=np.int64,
        )

        relatorio = avaliar_lote_monitoramento(
            df_baseline=df_base,
            df_atual=df_atual,
            colunas_features=features,
            rotulos_baseline=rotulos_base,
            rotulos_atual=rotulos_atual,
            latencia_ms=latencia_ms,
            config=self._config_mon,
            rotulos_estabilidade_ref=rotulos_base,
            rotulos_estabilidade_atu=rotulos_base_re,
        )

        # 3. Persiste os 7 artefatos no bucket monitoring
        categorias_payloads: tuple[tuple[CategoriaMonitoramento, str, dict[str, object]], ...] = (
            ("data_quality", "data_quality.json", {"timestamp_utc": instante_iso, "dados": relatorio["data_quality"]}),
            ("data_drift", "data_drift.json", {"timestamp_utc": instante_iso, "dados": relatorio["feature_drift"]}),
            ("feature_drift", "feature_drift.json", {"timestamp_utc": instante_iso, "dados": relatorio["feature_drift"]}),
            ("cluster_drift", "cluster_drift.json", {"timestamp_utc": instante_iso, "dados": relatorio["cluster_drift"]}),
            ("model_stability", "model_stability.json", {"timestamp_utc": instante_iso, "dados": relatorio["model_stability"]}),
            ("pipeline_metrics", "pipeline_metrics.json", {"timestamp_utc": instante_iso, "dados": relatorio["pipeline_metrics"]}),
            ("alerts", "alerts.json", {"timestamp_utc": instante_iso, "severidade_geral": relatorio["severidade_geral"], "alerts": relatorio["alerts"]}),
        )

        chaves_gravadas: dict[str, str] = {}
        for categoria, arquivo, payload in categorias_payloads:
            chave = self._caminhos.chave_monitoramento_json(categoria, origem, run_id, arquivo)
            self._cliente_rustfs.gravar_json(
                bucket=datalake.bucket_monitoring,
                chave=chave,
                payload=payload,
            )
            chaves_gravadas[categoria] = chave

        alertas_lista = relatorio["alerts"]
        qtd_alertas = len(alertas_lista) if isinstance(alertas_lista, list) else 0
        return ResultadoMonitoramento(
            run_id=run_id,
            origem=origem,
            severidade_geral=str(relatorio["severidade_geral"]),
            qtd_alertas=qtd_alertas,
            chaves_monitoring=chaves_gravadas,
            latencia_inferencia_ms=round(latencia_ms, 3),
        )

