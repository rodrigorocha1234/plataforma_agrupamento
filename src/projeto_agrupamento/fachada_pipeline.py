"""Fachada do pipeline completo do projeto P04 — YouTube Engagement Clustering V1.5."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import final

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.avaliacao_modelos.servico_avaliacao import (
    ResultadoAvaliacaoGold,
    ServicoAvaliacao,
)
from projeto_agrupamento.coleta_dados.contratos_bronze import ResultadoColetaBronze
from projeto_agrupamento.coleta_dados.servico_coleta import ServicoColeta
from projeto_agrupamento.engenharia_atributos.servico_atributos import (
    ResultadoServicoAtributos,
    ServicoAtributos,
)
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import ConfiguracaoProjeto
from projeto_agrupamento.gestao_configuracao.leitor_configuracao import LeitorConfiguracao
from projeto_agrupamento.implantacao_servico.servico_inferencia import ServicoInferencia
from projeto_agrupamento.modelagem_agrupamento.rastreador_mlflow import RastreadorMlflow
from projeto_agrupamento.modelagem_agrupamento.servico_modelagem import (
    ResultadoModelagemGold,
    ServicoModelagem,
)
from projeto_agrupamento.preparacao_dados.contratos_silver import ResultadoPreparacaoSilver
from projeto_agrupamento.preparacao_dados.servico_preparacao import ServicoPreparacao
from projeto_agrupamento.selecao_modelo.servico_selecao import (
    ResultadoSelecaoModelo,
    ServicoSelecao,
)


@final
@dataclass(frozen=True)
class ResumoExecucaoPipeline:
    """Resumo imutável da execução ponta a ponta orquestrada pela FachadaPipeline."""

    run_id: str
    origem: str
    coleta: ResultadoColetaBronze | None
    preparacao: ResultadoPreparacaoSilver
    atributos: ResultadoServicoAtributos
    modelagem: ResultadoModelagemGold
    avaliacao: ResultadoAvaliacaoGold
    selecao: ResultadoSelecaoModelo
    chave_predictions_gold: str


@final
class FachadaPipeline:
    """Padrão Facade para orquestrar todas as etapas configuradas em YAML (sem efeitos em import)."""

    def __init__(
        self,
        diretorio_config: Path,
        cliente_rustfs: ClienteRustfs | None = None,
        mlflow_tracking_uri: str | None = None,
    ) -> None:
        self._diretorio_config = diretorio_config
        self._configuracao: ConfiguracaoProjeto = LeitorConfiguracao(
            diretorio_config
        ).carregar_configuracao_completa()
        self._cliente_rustfs = (
            cliente_rustfs
            if cliente_rustfs is not None
            else ClienteRustfs(ConfiguracaoRustfs.a_partir_do_ambiente())
        )
        self._mlflow_uri = mlflow_tracking_uri

    @property
    def configuracao(self) -> ConfiguracaoProjeto:
        """Retorna a configuração validada carregada dos arquivos YAML."""
        return self._configuracao

    def executar_pipeline_completo(
        self,
        run_id: str,
        instante_bronze_utc: datetime,
        coletar_novos_dados: bool = False,
        registrar_mlflow: bool = True,
    ) -> ResumoExecucaoPipeline:
        """Executa o fluxo completo (Etapas 02 a 08) respeitando YAML, RustFS e MLflow."""
        res_coleta: ResultadoColetaBronze | None = None
        if coletar_novos_dados:
            res_coleta = ServicoColeta(
                self._configuracao, self._cliente_rustfs
            ).executar_coleta(run_id=run_id, instante_utc=instante_bronze_utc)

        res_prep = ServicoPreparacao(
            self._configuracao, self._cliente_rustfs
        ).executar_preparacao(
            run_id_bronze=run_id,
            instante_bronze_utc=instante_bronze_utc,
            run_id_silver=run_id,
        )

        res_atr = ServicoAtributos(
            self._configuracao, self._cliente_rustfs
        ).executar_engenharia(
            run_id_silver_entrada=run_id,
            run_id_features=run_id,
        )

        rastreador = (
            RastreadorMlflow(tracking_uri=self._mlflow_uri) if registrar_mlflow else None
        )
        res_mod = ServicoModelagem(
            self._configuracao, self._cliente_rustfs, rastreador_mlflow=rastreador
        ).executar_modelagem(
            run_id_features_entrada=run_id,
            run_id_modelagem=run_id,
        )

        res_aval = ServicoAvaliacao(
            self._configuracao,
            self._cliente_rustfs,
            mlflow_tracking_uri=self._mlflow_uri,
        ).executar_avaliacao(
            run_id_modelagem=run_id,
            run_id_avaliacao=run_id,
            registrar_mlflow=registrar_mlflow,
        )

        res_sel = ServicoSelecao(
            self._configuracao,
            self._cliente_rustfs,
            caminho_selecao_yaml=self._diretorio_config / "selecao.yaml",
            mlflow_tracking_uri=self._mlflow_uri,
        ).executar_selecao(
            run_id_avaliacao=run_id,
            registrar_registry=registrar_mlflow,
        )

        chave_pred = ServicoInferencia(
            self._configuracao, self._cliente_rustfs
        ).gerar_e_persistir_previsoes_validacao(run_id_selecao=run_id)

        return ResumoExecucaoPipeline(
            run_id=run_id,
            origem=self._configuracao.coleta.origem,
            coleta=res_coleta,
            preparacao=res_prep,
            atributos=res_atr,
            modelagem=res_mod,
            avaliacao=res_aval,
            selecao=res_sel,
            chave_predictions_gold=chave_pred,
        )

    @staticmethod
    def instante_padrao_coleta_real() -> datetime:
        """Instante UTC da coleta oficial da Etapa 02 (youtube_api_v1)."""
        return datetime(2026, 12, 1, 21, 30, 0, tzinfo=timezone.utc)

