"""Ponto de entrada executável via `python -m projeto_agrupamento`."""

import sys

from projeto_agrupamento.aplicacao_principal import Main

if __name__ == "__main__":
    raise SystemExit(Main.executar_cli())

