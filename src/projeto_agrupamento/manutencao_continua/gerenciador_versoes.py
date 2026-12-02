"""Gerenciador de gatilhos de retreinamento, challenger/champion e rollback não destrutivo."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import final

from mlflow.tracking import MlflowClient

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.construtor_caminhos import ConstrutorCaminhos
from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroValidacaoContrato
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import OrigemDados


@final
@dataclass(frozen=True)
class DecisaoRetreinamento:
    """Decisão auditável sobre acionamento de novo ciclo de retreinamento."""

    deve_retreinar: bool
    severidade_observada: str
    motivo: str


@final
@dataclass(frozen=True)
class DecisaoPromocaoChallenger:
    """Resultado da comparação formal entre challenger e champion."""

    promover_challenger: bool
    diferenca_pontuacao: float
    motivo: str


@final
@dataclass(frozen=True)
class RegistroRollback:
    """Registro imutável de um rollback não destrutivo no MLflow Model Registry."""

    nome_modelo: str
    alias: str
    versao_anterior: str
    versao_restaurada: str
    timestamp_utc: str
    chave_auditoria_governance: str | None


def avaliar_gatilho_retreinamento(
    relatorio_alertas: dict[str, object],
    acionar_em_atencao: bool = False,
) -> DecisaoRetreinamento:
    """Decide se há gatilho de retreinamento a partir do relatório de alertas do monitoring."""
    severidade = str(relatorio_alertas.get("severidade_geral", "OK"))
    if severidade == "CRITICO":
        return DecisaoRetreinamento(
            deve_retreinar=True,
            severidade_observada=severidade,
            motivo="Alerta CRITICO detectado no monitoramento (drift, ruído ou estabilidade).",
        )
    if severidade == "ATENCAO" and acionar_em_atencao:
        return DecisaoRetreinamento(
            deve_retreinar=True,
            severidade_observada=severidade,
            motivo="Alerta ATENCAO configurado para acionar ciclo preventivo de retreinamento.",
        )
    return DecisaoRetreinamento(
        deve_retreinar=False,
        severidade_observada=severidade,
        motivo="Modelo em operação dentro dos thresholds configurados.",
    )


def comparar_challenger_champion(
    pontuacao_champion: float,
    pontuacao_challenger: float,
    challenger_elegivel: bool,
    margem_minima_promocao: float = 0.02,
) -> DecisaoPromocaoChallenger:
    """Promove challenger somente se elegível e superior ao champion acima da margem mínima."""
    diff = round(pontuacao_challenger - pontuacao_champion, 6)
    if not challenger_elegivel:
        return DecisaoPromocaoChallenger(
            promover_challenger=False,
            diferenca_pontuacao=diff,
            motivo="Challenger não cumpriu as restrições mínimas de elegibilidade.",
        )
    if diff >= margem_minima_promocao:
        return DecisaoPromocaoChallenger(
            promover_challenger=True,
            diferenca_pontuacao=diff,
            motivo=(
                f"Challenger superou champion em +{diff:.4f} "
                f"(>= margem mínima {margem_minima_promocao:.4f})."
            ),
        )
    return DecisaoPromocaoChallenger(
        promover_challenger=False,
        diferenca_pontuacao=diff,
        motivo=(
            f"Ganho insuficiente ({diff:+.4f} < margem mínima {margem_minima_promocao:.4f}); "
            "mantendo champion atual."
        ),
    )


@final
class GerenciadorVersoes:
    """Executa rollback não destrutivo de alias no MLflow Model Registry com auditoria."""

    def __init__(
        self,
        mlflow_tracking_uri: str,
        cliente_rustfs: ClienteRustfs | None = None,
        bucket_governance: str = "governance",
    ) -> None:
        self._cliente_mlflow = MlflowClient(tracking_uri=mlflow_tracking_uri)
        self._cliente_rustfs = cliente_rustfs
        self._bucket_governance = bucket_governance
        self._caminhos = ConstrutorCaminhos("youtube")

    def executar_rollback_nao_destrutivo(
        self,
        nome_modelo: str,
        versao_destino: str,
        alias: str = "champion",
        origem: OrigemDados = "youtube_api",
        run_id_auditoria: str = "etapa10_rollback",
        motivo: str = "Rollback não destrutivo controlado",
    ) -> RegistroRollback:
        """Aponta o alias para versão anterior preservando integralmente todas as versões."""
        atual = self._cliente_mlflow.get_model_version_by_alias(name=nome_modelo, alias=alias)
        versao_atual = str(atual.version)

        # Valida existência da versão de destino antes de alterar o alias
        destino = self._cliente_mlflow.get_model_version(name=nome_modelo, version=versao_destino)
        if str(destino.version) != str(versao_destino):
            raise ErroValidacaoContrato(f"Versão de destino '{versao_destino}' indisponível.")

        self._cliente_mlflow.set_registered_model_alias(
            name=nome_modelo,
            alias=alias,
            version=str(versao_destino),
        )
        instante_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        chave_auditoria: str | None = None
        if self._cliente_rustfs is not None:
            chave_auditoria = self._caminhos.chave_governanca_json(
                categoria="lineage",
                origem=origem,
                run_id=run_id_auditoria,
                nome_arquivo=f"rollback_{nome_modelo}_v{versao_atual}_para_v{versao_destino}.json",
            )
            self._cliente_rustfs.gravar_json(
                bucket=self._bucket_governance,
                chave=chave_auditoria,
                payload={
                    "evento": "rollback_nao_destrutivo",
                    "nome_modelo": nome_modelo,
                    "alias": alias,
                    "versao_anterior": versao_atual,
                    "versao_restaurada": str(versao_destino),
                    "motivo": motivo,
                    "timestamp_utc": instante_iso,
                },
            )

        return RegistroRollback(
            nome_modelo=nome_modelo,
            alias=alias,
            versao_anterior=versao_atual,
            versao_restaurada=str(versao_destino),
            timestamp_utc=instante_iso,
            chave_auditoria_governance=chave_auditoria,
        )

