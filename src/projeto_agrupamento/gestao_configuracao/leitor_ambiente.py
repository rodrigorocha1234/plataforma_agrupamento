"""Carregador seguro de variáveis de ambiente a partir de arquivo .env local."""

import os
from pathlib import Path


def carregar_arquivo_env(caminho_env: Path | None = None) -> int:
    """Carrega variáveis de .env para os.environ sem sobrescrever nem expor valores."""
    alvo = caminho_env if caminho_env is not None else Path.cwd() / ".env"
    if not alvo.is_file():
        return 0
    carregadas = 0
    for linha_bruta in alvo.read_text(encoding="utf-8").splitlines():
        linha = linha_bruta.strip()
        if not linha or linha.startswith("#") or "=" not in linha:
            continue
        chave, valor = linha.split("=", 1)
        chave_limpa = chave.strip()
        valor_limpo = valor.strip().strip('"').strip("'")
        if chave_limpa and chave_limpa not in os.environ:
            os.environ[chave_limpa] = valor_limpo
            carregadas += 1
    return carregadas

