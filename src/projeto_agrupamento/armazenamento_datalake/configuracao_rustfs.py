"""Configuração de conexão S3-compatível para o RustFS via variáveis de ambiente."""

import os
from dataclasses import dataclass
from typing import Self, final


@final
@dataclass(frozen=True)
class ConfiguracaoRustfs:
    """Parâmetros de conexão ao RustFS sem expor segredos em representações textuais."""

    endpoint_url: str
    regiao: str
    access_key: str
    secret_key: str

    def __repr__(self) -> str:
        return (
            "ConfiguracaoRustfs("
            f"endpoint_url={self.endpoint_url!r}, "
            f"regiao={self.regiao!r}, "
            "access_key='***', secret_key='***')"
        )

    @classmethod
    def a_partir_do_ambiente(cls) -> Self:
        """Lê configuração do ambiente com valores padrão compatíveis com o Compose local."""
        return cls(
            endpoint_url=os.environ.get("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000"),
            regiao=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
            access_key=os.environ.get("AWS_ACCESS_KEY_ID", "rustfs_admin"),
            secret_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "RustFS@2026Admin"),
        )

