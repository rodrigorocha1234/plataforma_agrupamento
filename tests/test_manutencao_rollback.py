"""Testes unitários da Etapa 10: gatilhos de retreinamento e comparação challenger/champion."""

from projeto_agrupamento.manutencao_continua.gerenciador_versoes import (
    avaliar_gatilho_retreinamento,
    comparar_challenger_champion,
)


def test_gatilho_retreinamento_por_severidade() -> None:
    """Apenas CRITICO (ou ATENCAO quando configurado) aciona retreinamento."""
    assert avaliar_gatilho_retreinamento({"severidade_geral": "OK"}).deve_retreinar is False
    assert avaliar_gatilho_retreinamento({"severidade_geral": "ATENCAO"}).deve_retreinar is False
    assert (
        avaliar_gatilho_retreinamento(
            {"severidade_geral": "ATENCAO"}, acionar_em_atencao=True
        ).deve_retreinar
        is True
    )
    assert avaliar_gatilho_retreinamento({"severidade_geral": "CRITICO"}).deve_retreinar is True


def test_comparacao_challenger_vs_champion() -> None:
    """Challenger só é promovido se elegível e acima da margem mínima."""
    assert (
        comparar_challenger_champion(0.85, 0.90, challenger_elegivel=True, margem_minima_promocao=0.02)
        .promover_challenger
        is True
    )
    assert (
        comparar_challenger_champion(0.85, 0.86, challenger_elegivel=True, margem_minima_promocao=0.02)
        .promover_challenger
        is False
    )
    assert (
        comparar_challenger_champion(0.85, 0.95, challenger_elegivel=False, margem_minima_promocao=0.02)
        .promover_challenger
        is False
    )

