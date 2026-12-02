"""Cliente tipado (sem Any) para operações S3-compatíveis no RustFS via boto3."""

import json
from typing import Protocol, final, runtime_checkable

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from projeto_agrupamento.armazenamento_datalake.configuracao_rustfs import ConfiguracaoRustfs
from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroArmazenamento


@runtime_checkable
class CorpoRespostaS3(Protocol):
    """Protocolo mínimo do corpo retornado por get_object no boto3."""

    def read(self) -> bytes:
        """Lê os bytes completos do objeto."""
        ...


class ClienteS3Protocolo(Protocol):
    """Protocolo tipado para o cliente S3 do boto3, evitando uso de Any."""

    def head_bucket(self, *, Bucket: str) -> dict[str, object]:
        """Verifica existência e acessibilidade de um bucket."""
        ...

    def create_bucket(self, *, Bucket: str) -> dict[str, object]:
        """Cria um bucket no endpoint S3."""
        ...

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str,
    ) -> dict[str, object]:
        """Persiste bytes em um objeto no bucket."""
        ...

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        """Recupera um objeto do bucket."""
        ...

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        """Remove um objeto do bucket."""
        ...

    def list_objects_v2(self, *, Bucket: str, Prefix: str) -> dict[str, object]:
        """Lista objetos por prefixo."""
        ...


@final
class ClienteRustfs:
    """Encapsula leitura, escrita e verificação de buckets no RustFS."""

    def __init__(
        self,
        configuracao: ConfiguracaoRustfs,
        cliente_s3: ClienteS3Protocolo | None = None,
    ) -> None:
        self._configuracao = configuracao
        self._cliente: ClienteS3Protocolo = (
            cliente_s3 if cliente_s3 is not None else self._criar_cliente_boto3(configuracao)
        )

    @staticmethod
    def _criar_cliente_boto3(configuracao: ConfiguracaoRustfs) -> ClienteS3Protocolo:
        cliente: ClienteS3Protocolo = boto3.client(
            "s3",
            endpoint_url=configuracao.endpoint_url,
            aws_access_key_id=configuracao.access_key,
            aws_secret_access_key=configuracao.secret_key,
            region_name=configuracao.regiao,
            config=Config(s3={"addressing_style": "path"}),
        )
        return cliente

    def garantir_buckets(self, buckets: tuple[str, ...]) -> tuple[str, ...]:
        """Verifica cada bucket e cria apenas os ausentes, preservando os existentes."""
        criados: list[str] = []
        for bucket in buckets:
            try:
                self._cliente.head_bucket(Bucket=bucket)
            except ClientError:
                try:
                    self._cliente.create_bucket(Bucket=bucket)
                    criados.append(bucket)
                except (ClientError, BotoCoreError) as erro:
                    raise ErroArmazenamento(
                        f"Falha ao criar bucket '{bucket}' no RustFS."
                    ) from erro
            except BotoCoreError as erro:
                raise ErroArmazenamento(
                    f"Falha de conectividade ao verificar bucket '{bucket}'."
                ) from erro
        return tuple(criados)

    def gravar_bytes(
        self,
        bucket: str,
        chave: str,
        conteudo: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        """Grava payload binário em um bucket do RustFS."""
        try:
            self._cliente.put_object(
                Bucket=bucket,
                Key=chave,
                Body=conteudo,
                ContentType=content_type,
            )
        except (ClientError, BotoCoreError) as erro:
            raise ErroArmazenamento(
                f"Falha ao gravar objeto '{bucket}/{chave}' no RustFS."
            ) from erro

    def gravar_json(self, bucket: str, chave: str, payload: object) -> bytes:
        """Serializa objeto em JSON UTF-8, grava no RustFS e retorna os bytes gravados."""
        dados_bytes = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        self.gravar_bytes(
            bucket=bucket,
            chave=chave,
            conteudo=dados_bytes,
            content_type="application/json; charset=utf-8",
        )
        return dados_bytes

    def ler_bytes(self, bucket: str, chave: str) -> bytes:
        """Lê os bytes brutos de um objeto no RustFS."""
        try:
            resposta = self._cliente.get_object(Bucket=bucket, Key=chave)
        except (ClientError, BotoCoreError) as erro:
            raise ErroArmazenamento(
                f"Falha ao ler objeto '{bucket}/{chave}' no RustFS."
            ) from erro
        corpo = resposta.get("Body")
        if not isinstance(corpo, CorpoRespostaS3):
            raise ErroArmazenamento(f"Resposta inválida ao ler '{bucket}/{chave}'.")
        return corpo.read()

    def ler_json(self, bucket: str, chave: str) -> object:
        """Lê e desserializa um objeto JSON do RustFS."""
        dados_bytes = self.ler_bytes(bucket=bucket, chave=chave)
        try:
            return json.loads(dados_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as erro:
            raise ErroArmazenamento(
                f"Conteúdo JSON inválido em '{bucket}/{chave}'."
            ) from erro

    def remover_objeto(self, bucket: str, chave: str) -> None:
        """Remove um objeto específico do RustFS (usado em limpeza de smoke tests)."""
        try:
            self._cliente.delete_object(Bucket=bucket, Key=chave)
        except (ClientError, BotoCoreError) as erro:
            raise ErroArmazenamento(
                f"Falha ao remover objeto '{bucket}/{chave}' no RustFS."
            ) from erro

    def listar_chaves(self, bucket: str, prefixo: str) -> tuple[str, ...]:
        """Lista as chaves existentes sob determinado prefixo no bucket."""
        try:
            resposta = self._cliente.list_objects_v2(Bucket=bucket, Prefix=prefixo)
        except (ClientError, BotoCoreError) as erro:
            raise ErroArmazenamento(
                f"Falha ao listar prefixo '{prefixo}' no bucket '{bucket}'."
            ) from erro
        conteudo = resposta.get("Contents")
        if not isinstance(conteudo, list):
            return ()
        chaves: list[str] = []
        for item in conteudo:
            if isinstance(item, dict):
                chave_obj = item.get("Key")
                if isinstance(chave_obj, str):
                    chaves.append(chave_obj)
        return tuple(chaves)

    def executar_smoke_test(self, bucket: str, chave_teste: str) -> bool:
        """Valida escrita, leitura e remoção de objeto isolado no RustFS."""
        payload = {"status": "ok", "verificacao": "smoke_test_rustfs"}
        self.gravar_json(bucket=bucket, chave=chave_teste, payload=payload)
        try:
            lido = self.ler_json(bucket=bucket, chave=chave_teste)
            if not isinstance(lido, dict) or lido.get("status") != "ok":
                return False
            return True
        finally:
            self.remover_objeto(bucket=bucket, chave=chave_teste)
