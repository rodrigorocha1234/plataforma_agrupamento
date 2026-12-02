"""Serviço de orquestração da Etapa 04: Silver integrado -> Features Silver + EDA no RustFS."""

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import final

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.construtor_caminhos import ConstrutorCaminhos
from projeto_agrupamento.coleta_dados.servico_coleta import obter_versoes_bibliotecas
from projeto_agrupamento.engenharia_atributos.motor_atributos import (
    ItemExecutadoAtributo,
    MotorAtributos,
)
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    ConfiguracaoProjeto,
    MotorProcessamento,
    OrigemDados,
)


@final
@dataclass(frozen=True)
class ResultadoServicoAtributos:
    """Resumo imutável da execução da Etapa 04 persistida no RustFS."""

    run_id_silver_entrada: str
    run_id_features: str
    origem: OrigemDados
    motor_processamento: MotorProcessamento
    chave_features_parquet: str
    sha256_features: str
    tamanho_bytes: int
    quantidade_registros: int
    colunas_finais: tuple[str, ...]
    itens_executados: tuple[ItemExecutadoAtributo, ...]
    conjuntos_features: dict[str, dict[str, object]]
    chave_manifesto: str
    chave_relatorio_eda: str


@final
class ServicoAtributos:
    """Orquestra leitura Silver integrada, engenharia V1.5 e gravação no RustFS."""

    def __init__(
        self,
        configuracao: ConfiguracaoProjeto,
        cliente_rustfs: ClienteRustfs,
    ) -> None:
        self._configuracao = configuracao
        self._cliente_rustfs = cliente_rustfs
        self._caminhos = ConstrutorCaminhos(configuracao.coleta.datalake.prefixo_projeto)
        self._motor_atributos = MotorAtributos()

    def executar_engenharia(
        self,
        run_id_silver_entrada: str,
        run_id_features: str | None = None,
    ) -> ResultadoServicoAtributos:
        """Executa Etapa 04 completa sem persistir resultados parciais em caso de falha."""
        origem = self._configuracao.coleta.origem
        datalake = self._configuracao.coleta.datalake
        run_saida = run_id_features if run_id_features is not None else run_id_silver_entrada
        instante_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        chave_entrada = self._caminhos.chave_silver_integrado_parquet(origem, run_id_silver_entrada)
        bytes_entrada = self._cliente_rustfs.ler_bytes(datalake.bucket_silver, chave_entrada)

        # Toda a validação AST, dependências, execução e domínio ocorre em memória antes de gravar
        resultado = self._motor_atributos.executar_em_bytes(
            integrado_parquet=bytes_entrada,
            motor=self._configuracao.motores.motor_processamento,
            config_atributos=self._configuracao.atributos,
            config_processamento=self._configuracao.processamento,
        )

        chave_features = self._caminhos.chave_silver_features_parquet(origem, run_saida)
        self._cliente_rustfs.gravar_bytes(
            bucket=datalake.bucket_silver,
            chave=chave_features,
            conteudo=resultado.features_parquet,
            content_type="application/octet-stream",
        )
        sha_features = hashlib.sha256(resultado.features_parquet).hexdigest()

        chave_eda = self._caminhos.chave_governanca_json(
            categoria="quality_reports",
            origem=origem,
            run_id=run_saida,
            nome_arquivo="relatorio_eda_atributos.json",
        )
        self._cliente_rustfs.gravar_json(
            bucket=datalake.bucket_governance,
            chave=chave_eda,
            payload={
                "etapa": "04_eda_atributos",
                "run_id_silver_entrada": run_id_silver_entrada,
                "run_id_features": run_saida,
                "source": origem,
                "motor_processamento": resultado.motor,
                "timestamp_utc": instante_iso,
                "conjuntos_features": resultado.conjuntos_features,
                "eda": resultado.relatorio_eda,
            },
        )

        chave_manifesto = self._caminhos.chave_governanca_json(
            categoria="manifests",
            origem=origem,
            run_id=run_saida,
            nome_arquivo="manifest_atributos_silver.json",
        )
        self._cliente_rustfs.gravar_json(
            bucket=datalake.bucket_governance,
            chave=chave_manifesto,
            payload={
                "etapa": "04_eda_atributos",
                "run_id_silver_entrada": run_id_silver_entrada,
                "run_id_features": run_saida,
                "source": origem,
                "timestamp_utc": instante_iso,
                "motores": {
                    "processamento": resultado.motor,
                    "machine_learning": self._configuracao.motores.motor_machine_learning,
                },
                "versoes_bibliotecas": obter_versoes_bibliotecas(),
                "artefato_features": {
                    "bucket": datalake.bucket_silver,
                    "chave": chave_features,
                    "quantidade_registros": resultado.quantidade_registros,
                    "tamanho_bytes": len(resultado.features_parquet),
                    "sha256": sha_features,
                },
                "ordem_itens_executados": [i.para_dicionario() for i in resultado.itens_executados],
                "conjuntos_features": resultado.conjuntos_features,
            },
        )

        return ResultadoServicoAtributos(
            run_id_silver_entrada=run_id_silver_entrada,
            run_id_features=run_saida,
            origem=origem,
            motor_processamento=resultado.motor,
            chave_features_parquet=chave_features,
            sha256_features=sha_features,
            tamanho_bytes=len(resultado.features_parquet),
            quantidade_registros=resultado.quantidade_registros,
            colunas_finais=resultado.colunas_finais,
            itens_executados=resultado.itens_executados,
            conjuntos_features=resultado.conjuntos_features,
            chave_manifesto=chave_manifesto,
            chave_relatorio_eda=chave_eda,
        )

