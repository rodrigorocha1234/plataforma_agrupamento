"""Serviço de orquestração da Etapa 02: coleta, persistência Bronze e governança no RustFS."""

import hashlib
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from typing import final

from projeto_agrupamento.armazenamento_datalake.cliente_rustfs import ClienteRustfs
from projeto_agrupamento.armazenamento_datalake.construtor_caminhos import (
    ConstrutorCaminhos,
    RecursoBronze,
)
from projeto_agrupamento.coleta_dados.adaptador_youtube import AdaptadorYoutube
from projeto_agrupamento.coleta_dados.contratos_bronze import (
    ArtefatoBronzeGravado,
    LoteColetaBronze,
    ResultadoColetaBronze,
)
from projeto_agrupamento.coleta_dados.gerador_sintetico import GeradorSintetico
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    ConfiguracaoProjeto,
)

_PACOTES_RASTREADOS: tuple[str, ...] = (
    "pandas",
    "polars",
    "pyarrow",
    "numpy",
    "scikit-learn",
    "boto3",
    "PyYAML",
)


def obter_versoes_bibliotecas() -> dict[str, str]:
    """Coleta versões reais instaladas via importlib.metadata."""
    versoes: dict[str, str] = {}
    for pacote in _PACOTES_RASTREADOS:
        try:
            versoes[pacote] = metadata.version(pacote)
        except metadata.PackageNotFoundError:
            versoes[pacote] = "nao_instalado"
    return versoes


def construir_dicionario_dados() -> dict[str, object]:
    """Retorna o dicionário estruturado de campos dos recursos Bronze."""
    return {
        "versao_contrato": "1.5",
        "unidade_analise": "video por snapshot de coleta (video_id, collected_at)",
        "recursos": {
            "videos": {
                "video_id": "Identificador único do vídeo (string).",
                "channel_id": "Identificador único do canal proprietário (string).",
                "title": "Título do vídeo (string; excluído de features ML).",
                "category_id": "Código de categoria do vídeo (ex.: 28 Science & Technology).",
                "published_at": "Data/hora UTC ISO-8601 com microssegundos da publicação.",
                "collected_at": "Data/hora UTC ISO-8601 com microssegundos do snapshot de coleta.",
                "duration_seconds": "Duração em segundos (inteiro; NÃO usada para inferir Shorts).",
                "view_count": "Contagem de visualizações no snapshot (int | null).",
                "like_count": "Contagem de curtidas no snapshot (int | null).",
                "comment_count": "Contagem de comentários no snapshot (int | null).",
                "is_live": "Indica transmissão ao vivo quando confirmado por metadado confiável.",
                "is_short_confirmed": "Indica Short somente quando há classificação confiável.",
                "content_type_confidence": "Nível de confiança da classificação (confirmed | unknown).",
                "source": "Origem isolada dos dados (synthetic | youtube_api).",
            },
            "channels": {
                "channel_id": "Identificador único do canal.",
                "title": "Nome do canal.",
                "country": "País do canal (BR).",
                "default_language": "Idioma padrão (pt-BR).",
                "uploads_playlist_id": "ID da playlist de uploads descoberta via channels.list.",
                "subscriber_count": "Número de inscritos no snapshot.",
                "video_count": "Total de vídeos publicados no canal.",
                "view_count": "Total acumulado de visualizações do canal.",
            },
            "playlists": {
                "playlist_id": "Identificador da playlist de uploads.",
                "channel_id": "Identificador do canal associado.",
                "item_count": "Quantidade de itens esperados na playlist.",
            },
            "playlist_items": {
                "playlist_item_id": "Identificador do item na playlist.",
                "playlist_id": "Identificador da playlist de uploads.",
                "video_id": "Identificador do vídeo listado.",
                "position": "Posição ordinal na playlist.",
            },
            "video_categories": {
                "category_id": "Código oficial da categoria.",
                "title": "Nome da categoria.",
                "assignable": "Indica se a categoria é atribuível a vídeos.",
            },
        },
    }


def avaliar_qualidade_inicial(lote: LoteColetaBronze) -> dict[str, int]:
    """Calcula indicadores de qualidade inicial sobre o lote Bronze coletado."""
    chaves_videos = [(v.video_id, v.collected_at) for v in lote.videos]
    contagem_chaves = Counter(chaves_videos)
    duplicatas = sum(qtd - 1 for qtd in contagem_chaves.values() if qtd > 1)
    views_negativas = sum(1 for v in lote.videos if v.view_count is not None and v.view_count < 0)
    views_zero = sum(1 for v in lote.videos if v.view_count == 0)
    views_nulas = sum(1 for v in lote.videos if v.view_count is None)
    total_lives = sum(1 for v in lote.videos if v.is_live)
    total_shorts_confirmados = sum(1 for v in lote.videos if v.is_short_confirmed)
    curtos_nao_shorts = sum(
        1
        for v in lote.videos
        if not v.is_live
        and not v.is_short_confirmed
        and v.duration_seconds is not None
        and v.duration_seconds <= 60
    )
    return {
        "total_canais": len(lote.canais),
        "total_playlists": len(lote.playlists),
        "total_itens_playlist": len(lote.itens_playlist),
        "total_videos_brutos": len(lote.videos),
        "total_videos_unicos_chave": len(contagem_chaves),
        "duplicatas_chave_video_snapshot": duplicatas,
        "videos_view_count_negativo": views_negativas,
        "videos_view_count_zero": views_zero,
        "videos_view_count_nulo": views_nulas,
        "videos_live_confirmada": total_lives,
        "videos_short_confirmado": total_shorts_confirmados,
        "videos_regulares_curtos_ate_60s": curtos_nao_shorts,
        "total_categorias": len(lote.categorias),
    }


@final
class ServicoColeta:
    """Coordena coleta Bronze e persistência de governança no RustFS (Etapa 02)."""

    def __init__(
        self,
        configuracao: ConfiguracaoProjeto,
        cliente_rustfs: ClienteRustfs,
        adaptador_youtube: AdaptadorYoutube | None = None,
    ) -> None:
        self._configuracao = configuracao
        self._cliente_rustfs = cliente_rustfs
        self._adaptador_youtube = adaptador_youtube
        self._caminhos = ConstrutorCaminhos(configuracao.coleta.datalake.prefixo_projeto)

    def executar_coleta(
        self,
        run_id: str,
        instante_utc: datetime | None = None,
    ) -> ResultadoColetaBronze:
        """Executa a coleta configurada e persiste Bronze + Governance no RustFS."""
        agora_utc = (
            instante_utc.astimezone(timezone.utc)
            if instante_utc is not None
            else datetime.now(timezone.utc)
        )
        datalake = self._configuracao.coleta.datalake
        self._cliente_rustfs.garantir_buckets(datalake.todos_buckets)

        if self._configuracao.coleta.origem == "synthetic":
            gerador = GeradorSintetico(
                configuracao=self._configuracao.coleta.sintetico,
                semente=self._configuracao.coleta.semente,
            )
            lote = gerador.gerar_lote(run_id=run_id, instante_utc=agora_utc)
        else:
            adaptador = (
                self._adaptador_youtube
                if self._adaptador_youtube is not None
                else AdaptadorYoutube(self._configuracao.coleta.api_real)
            )
            lote = adaptador.coletar_lote(run_id=run_id, instante_utc=agora_utc)

        recursos_payload: tuple[tuple[RecursoBronze, list[dict[str, object]]], ...] = (
            ("channels", [c.para_dicionario() for c in lote.canais]),
            ("playlists", [p.para_dicionario() for p in lote.playlists]),
            ("playlist_items", [i.para_dicionario() for i in lote.itens_playlist]),
            ("videos", [v.para_dicionario() for v in lote.videos]),
            ("video_categories", [cat.para_dicionario() for cat in lote.categorias]),
        )

        artefatos: list[ArtefatoBronzeGravado] = []
        for nome_recurso, registros in recursos_payload:
            chave = self._caminhos.chave_bronze_json(
                recurso=nome_recurso,
                origem=lote.origem,
                instante_utc=agora_utc,
                run_id=run_id,
                parte=1,
            )
            conteudo_bytes = self._cliente_rustfs.gravar_json(
                bucket=datalake.bucket_bronze,
                chave=chave,
                payload={
                    "run_id": run_id,
                    "source": lote.origem,
                    "collected_at": lote.instante_utc_iso,
                    "resource": nome_recurso,
                    "record_count": len(registros),
                    "items": registros,
                },
            )
            artefatos.append(
                ArtefatoBronzeGravado(
                    recurso=nome_recurso,
                    bucket=datalake.bucket_bronze,
                    chave=chave,
                    quantidade_registros=len(registros),
                    tamanho_bytes=len(conteudo_bytes),
                    sha256=hashlib.sha256(conteudo_bytes).hexdigest(),
                )
            )

        resumo_qualidade = avaliar_qualidade_inicial(lote)
        versoes = obter_versoes_bibliotecas()

        chave_manifesto = self._caminhos.chave_governanca_json(
            categoria="manifests",
            origem=lote.origem,
            run_id=run_id,
            nome_arquivo="manifest_coleta_bronze.json",
        )
        self._cliente_rustfs.gravar_json(
            bucket=datalake.bucket_governance,
            chave=chave_manifesto,
            payload={
                "etapa": "02_coleta_dados",
                "run_id": run_id,
                "source": lote.origem,
                "timestamp_utc": lote.instante_utc_iso,
                "semente": self._configuracao.coleta.semente,
                "motores": {
                    "processamento": self._configuracao.motores.motor_processamento,
                    "machine_learning": self._configuracao.motores.motor_machine_learning,
                },
                "versoes_bibliotecas": versoes,
                "artefatos_bronze": [a.para_dicionario() for a in artefatos],
            },
        )

        chave_dicionario = self._caminhos.chave_governanca_json(
            categoria="data_dictionary",
            origem=lote.origem,
            run_id=run_id,
            nome_arquivo="dicionario_dados_bronze.json",
        )
        self._cliente_rustfs.gravar_json(
            bucket=datalake.bucket_governance,
            chave=chave_dicionario,
            payload=construir_dicionario_dados(),
        )

        chave_qualidade = self._caminhos.chave_governanca_json(
            categoria="quality_reports",
            origem=lote.origem,
            run_id=run_id,
            nome_arquivo="qualidade_inicial_bronze.json",
        )
        self._cliente_rustfs.gravar_json(
            bucket=datalake.bucket_governance,
            chave=chave_qualidade,
            payload={
                "etapa": "02_coleta_dados",
                "run_id": run_id,
                "source": lote.origem,
                "timestamp_utc": lote.instante_utc_iso,
                "indicadores": resumo_qualidade,
            },
        )

        return ResultadoColetaBronze(
            run_id=run_id,
            origem=lote.origem,
            instante_utc_iso=lote.instante_utc_iso,
            motor_processamento=self._configuracao.motores.motor_processamento,
            motor_machine_learning=self._configuracao.motores.motor_machine_learning,
            artefatos_bronze=tuple(artefatos),
            chave_manifesto=chave_manifesto,
            chave_dicionario=chave_dicionario,
            chave_qualidade=chave_qualidade,
            resumo_qualidade=resumo_qualidade,
        )

