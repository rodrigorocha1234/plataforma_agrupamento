"""Leitor tipado dos thresholds de monitoramento em config/monitoramento.yaml."""

from dataclasses import dataclass
from pathlib import Path
from typing import final

import yaml

from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroConfiguracao


@final
@dataclass(frozen=True)
class ConfiguracaoMonitoramento:
    """Thresholds configuráveis para alertas de qualidade, drift, ruído e estabilidade."""

    psi_atencao: float
    psi_critico: float
    ks_pvalor_minimo: float
    max_proporcao_nulos: float
    max_proporcao_ruido: float
    min_ari_estabilidade: float
    latencia_maxima_ms: float
    min_registros_lote: int
    bins_psi: int


def carregar_configuracao_monitoramento(caminho_yaml: Path) -> ConfiguracaoMonitoramento:
    """Lê e valida config/monitoramento.yaml sem hardcoding."""
    if not caminho_yaml.is_file():
        raise ErroConfiguracao(f"Arquivo de monitoramento ausente: {caminho_yaml}")
    bruto: object = yaml.safe_load(caminho_yaml.read_text(encoding="utf-8"))
    if not isinstance(bruto, dict) or not isinstance(bruto.get("monitoramento"), dict):
        raise ErroConfiguracao("monitoramento.yaml deve conter a seção raiz 'monitoramento'.")
    sec = bruto["monitoramento"]
    th = sec.get("thresholds")
    if not isinstance(th, dict):
        raise ErroConfiguracao("Seção 'monitoramento.thresholds' ausente ou inválida.")

    psi_at = float(th["psi_atencao"])
    psi_cr = float(th["psi_critico"])
    if psi_at <= 0.0 or psi_cr <= psi_at:
        raise ErroConfiguracao("psi_critico deve ser maior que psi_atencao (> 0).")

    return ConfiguracaoMonitoramento(
        psi_atencao=psi_at,
        psi_critico=psi_cr,
        ks_pvalor_minimo=float(th["ks_pvalor_minimo"]),
        max_proporcao_nulos=float(th["max_proporcao_nulos"]),
        max_proporcao_ruido=float(th["max_proporcao_ruido"]),
        min_ari_estabilidade=float(th["min_ari_estabilidade"]),
        latencia_maxima_ms=float(th["latencia_maxima_ms"]),
        min_registros_lote=int(th["min_registros_lote"]),
        bins_psi=int(sec.get("bins_psi", 10)),
    )

