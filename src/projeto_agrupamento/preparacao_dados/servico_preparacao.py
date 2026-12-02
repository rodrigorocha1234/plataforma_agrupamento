"""Serviço de orquestração da Etapa 03: Bronze JSON -> Silver Parquet e Governance no RustFS."""

import hashlib
from datetime import datetime, timezone
from typing import final

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.construtor_caminhos import (
    ConstrutorCaminhos,
    RecursoBronze,
)
from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroValidacaoContrato
from projeto_agrupamento.coleta_dados.servico_coleta import obter_versoes_bibliotecas
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    ConfiguracaoProjeto,
)
from projeto_agrupamento.preparacao_dados.contratos_silver import (
    ArtefatoSilverGravado,
    ResultadoPreparacaoSilver,
)
from projeto_agrupamento.preparacao_dados.fabrica_motores import criar_motor_preparacao


def _extrair_itens_bronze(payload: object, recurso: str) -> list[dict[str, object]]:
    if not isinstance(payload, dict):
        raise ErroValidacaoContrato(f"Payload Bronze inválido para '{recurso}': esperado objeto JSON.")
    itens = payload.get("items")
    if not isinstance(itens, list):
        raise ErroValidacaoContrato(f"Campo 'items' ausente ou inválido no Bronze '{recurso}'.")
    registros: list[dict[str, object]] = []
    for indice, item in enumerate(itens):
        if not isinstance(item, dict):
            raise ErroValidacaoContrato(
                f"Registro inválido em '{recurso}[{indice}]': esperado objeto JSON."
            )
        registros.append({str(k): v for k, v in item.items()})
    return registros


@final
class ServicoPreparacao:
    """Coordena leitura Bronze, preparação no motor configurado e escrita Silver no RustFS."""

    def __init__(
        self,
        configuracao: ConfiguracaoProjeto,
        cliente_rustfs: ClienteRustfs,
    ) -> None:
        self._configuracao = configuracao
        self._cliente_rustfs = cliente_rustfs
        self._caminhos = ConstrutorCaminhos(configuracao.coleta.datalake.prefixo_projeto)

    def executar_preparacao(
        self,
        run_id_bronze: str,
        instante_bronze_utc: datetime,
        run_id_silver: str | None = None,
    ) -> ResultadoPreparacaoSilver:
        """Lê Bronze JSON do RustFS, prepara no motor ativo e grava Silver Parquet + Governance."""
        origem = self._configuracao.coleta.origem
        datalake = self._configuracao.coleta.datalake
        run_silver = run_id_silver if run_id_silver is not None else run_id_bronze
        instante_execucao_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        self._cliente_rustfs.garantir_buckets(datalake.todos_buckets)

        registros_videos = self._carregar_recurso_bronze("videos", origem, instante_bronze_utc, run_id_bronze)
        registros_canais = self._carregar_recurso_bronze("channels", origem, instante_bronze_utc, run_id_bronze)
        registros_playlists = self._carregar_recurso_bronze("playlists", origem, instante_bronze_utc, run_id_bronze)

        motor = criar_motor_preparacao(self._configuracao.motores.motor_processamento)
        preparados = motor.preparar_dados(
            registros_videos=registros_videos,
            registros_canais=registros_canais,
            registros_playlists=registros_playlists,
            configuracao=self._configuracao.processamento,
        )

        arquivos_silver: tuple[tuple[str, str, bytes, int], ...] = (
            (
                "normalized_videos",
                self._caminhos.chave_silver_normalizado_parquet("videos", origem, run_silver),
                preparados.videos_parquet,
                preparados.contagens["videos_validos"],
            ),
            (
                "normalized_channels",
                self._caminhos.chave_silver_normalizado_parquet("channels", origem, run_silver),
                preparados.canais_parquet,
                preparados.contagens["canais_normalizados"],
            ),
            (
                "normalized_playlists",
                self._caminhos.chave_silver_normalizado_parquet("playlists", origem, run_silver),
                preparados.playlists_parquet,
                preparados.contagens["playlists_normalizadas"],
            ),
            (
                "integrated_video_channel",
                self._caminhos.chave_silver_integrado_parquet(origem, run_silver),
                preparados.integrado_parquet,
                preparados.contagens["integrado_video_channel"],
            ),
            (
                "rejected_videos",
                self._caminhos.chave_silver_rejeitados_parquet(origem, run_silver),
                preparados.rejeitados_parquet,
                preparados.contagens["videos_rejeitados"],
            ),
        )

        artefatos: list[ArtefatoSilverGravado] = []
        for nome_tabela, chave, payload_bytes, qtd in arquivos_silver:
            self._cliente_rustfs.gravar_bytes(
                bucket=datalake.bucket_silver,
                chave=chave,
                conteudo=payload_bytes,
                content_type="application/octet-stream",
            )
            artefatos.append(
                ArtefatoSilverGravado(
                    nome_tabela=nome_tabela,
                    bucket=datalake.bucket_silver,
                    chave=chave,
                    quantidade_registros=qtd,
                    tamanho_bytes=len(payload_bytes),
                    sha256=hashlib.sha256(payload_bytes).hexdigest(),
                )
            )

        chave_qualidade = self._caminhos.chave_governanca_json(
            categoria="quality_reports",
            origem=origem,
            run_id=run_silver,
            nome_arquivo="qualidade_preparacao_silver.json",
        )
        self._cliente_rustfs.gravar_json(
            bucket=datalake.bucket_governance,
            chave=chave_qualidade,
            payload={
                "etapa": "03_preparacao_dados",
                "run_id_bronze": run_id_bronze,
                "run_id_silver": run_silver,
                "source": origem,
                "motor_processamento": motor.nome_motor,
                "timestamp_utc": instante_execucao_iso,
                "contagens": preparados.contagens,
                "motivos_rejeicao": preparados.motivos_rejeicao,
                "nulos_por_coluna_integrado": preparados.nulos_por_coluna_integrado,
            },
        )

        chave_manifesto = self._caminhos.chave_governanca_json(
            categoria="manifests",
            origem=origem,
            run_id=run_silver,
            nome_arquivo="manifest_preparacao_silver.json",
        )
        self._cliente_rustfs.gravar_json(
            bucket=datalake.bucket_governance,
            chave=chave_manifesto,
            payload={
                "etapa": "03_preparacao_dados",
                "run_id_bronze": run_id_bronze,
                "run_id_silver": run_silver,
                "source": origem,
                "timestamp_utc": instante_execucao_iso,
                "motores": {
                    "processamento": motor.nome_motor,
                    "machine_learning": self._configuracao.motores.motor_machine_learning,
                },
                "versoes_bibliotecas": obter_versoes_bibliotecas(),
                "artefatos_silver": [a.para_dicionario() for a in artefatos],
            },
        )

        return ResultadoPreparacaoSilver(
            run_id=run_silver,
            origem=origem,
            motor_processamento=motor.nome_motor,
            instante_utc_iso=instante_execucao_iso,
            artefatos_silver=tuple(artefatos),
            chave_manifesto=chave_manifesto,
            chave_qualidade=chave_qualidade,
            contagens=preparados.contagens,
            motivos_rejeicao=preparados.motivos_rejeicao,
        )

    def _carregar_recurso_bronze(
        self,
        recurso: RecursoBronze,
        origem: str,
        instante_bronze_utc: datetime,
        run_id_bronze: str,
    ) -> list[dict[str, object]]:
        chave = self._caminhos.chave_bronze_json(
            recurso=recurso,
            origem=self._configuracao.coleta.origem,
            instante_utc=instante_bronze_utc,
            run_id=run_id_bronze,
            parte=1,
        )
        payload = self._cliente_rustfs.ler_json(
            bucket=self._configuracao.coleta.datalake.bucket_bronze,
            chave=chave,
        )
        return _extrair_itens_bronze(payload, f"{origem}/{recurso}")

