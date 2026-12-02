"""Construtor padronizado de chaves de objeto conforme docs/ARQUITETURA_DATALAKE.md."""

from datetime import datetime
from typing import Literal, final

from projeto_agrupamento.gestao_configuracao.contratos_configuracao import OrigemDados

RecursoBronze = Literal[
    "videos",
    "channels",
    "playlists",
    "playlist_items",
    "video_categories",
]
RecursoSilverNormalizado = Literal["videos", "channels", "playlists"]
ParticaoDatasetSilver = Literal["training", "validation", "reference"]
AlgoritmoGold = Literal["kmeans", "dbscan", "hierarchical"]
CategoriaGold = Literal[
    "cluster_profiles",
    "cluster_centroids",
    "cluster_noise",
    "dimensionality_reduction",
    "model_evaluation",
    "model_comparison",
    "model_selection",
    "predictions",
]
CategoriaMonitoramento = Literal[
    "data_quality",
    "data_drift",
    "feature_drift",
    "cluster_drift",
    "model_stability",
    "pipeline_metrics",
    "alerts",
]
CategoriaGovernanca = Literal[
    "schemas",
    "data_contracts",
    "data_dictionary",
    "lineage",
    "manifests",
    "quality_reports",
]


@final
class ConstrutorCaminhos:
    """Monta chaves S3 padronizadas para as camadas Bronze e Governance."""

    def __init__(self, prefixo_projeto: str = "youtube") -> None:
        self._prefixo_projeto = prefixo_projeto.strip("/")

    def chave_bronze_json(
        self,
        recurso: RecursoBronze,
        origem: OrigemDados,
        instante_utc: datetime,
        run_id: str,
        parte: int = 1,
    ) -> str:
        """Gera caminho bronze/youtube/<recurso>/source=<origem>/year=YYYY/month=MM/day=DD/run_id=ID/part-00001.json."""
        ano = f"{instante_utc.year:04d}"
        mes = f"{instante_utc.month:02d}"
        dia = f"{instante_utc.day:02d}"
        return (
            f"{self._prefixo_projeto}/{recurso}/source={origem}/"
            f"year={ano}/month={mes}/day={dia}/run_id={run_id}/part-{parte:05d}.json"
        )

    def chave_silver_normalizado_parquet(
        self,
        recurso: RecursoSilverNormalizado,
        origem: OrigemDados,
        run_id: str,
        parte: int = 1,
    ) -> str:
        """Gera caminho silver/youtube/normalized/<recurso>/source=<origem>/run_id=ID/part-00001.parquet."""
        return (
            f"{self._prefixo_projeto}/normalized/{recurso}/source={origem}/"
            f"run_id={run_id}/part-{parte:05d}.parquet"
        )

    def chave_silver_integrado_parquet(
        self,
        origem: OrigemDados,
        run_id: str,
        parte: int = 1,
    ) -> str:
        """Gera caminho silver/youtube/integrated/video_channel/source=<origem>/run_id=ID/part-00001.parquet."""
        return (
            f"{self._prefixo_projeto}/integrated/video_channel/source={origem}/"
            f"run_id={run_id}/part-{parte:05d}.parquet"
        )

    def chave_silver_rejeitados_parquet(
        self,
        origem: OrigemDados,
        run_id: str,
        parte: int = 1,
    ) -> str:
        """Gera caminho silver/youtube/rejected/source=<origem>/run_id=ID/part-00001.parquet."""
        return (
            f"{self._prefixo_projeto}/rejected/source={origem}/"
            f"run_id={run_id}/part-{parte:05d}.parquet"
        )

    def chave_silver_features_parquet(
        self,
        origem: OrigemDados,
        run_id: str,
        parte: int = 1,
    ) -> str:
        """Gera caminho silver/youtube/features/engagement/source=<origem>/run_id=ID/part-00001.parquet."""
        return (
            f"{self._prefixo_projeto}/features/engagement/source={origem}/"
            f"run_id={run_id}/part-{parte:05d}.parquet"
        )

    def chave_silver_dataset_parquet(
        self,
        particao: ParticaoDatasetSilver,
        origem: OrigemDados,
        run_id: str,
        parte: int = 1,
    ) -> str:
        """Gera caminho silver/youtube/datasets/<particao>/source=<origem>/run_id=ID/part-00001.parquet."""
        return (
            f"{self._prefixo_projeto}/datasets/{particao}/source={origem}/"
            f"run_id={run_id}/part-{parte:05d}.parquet"
        )

    def chave_gold_clustering_parquet(
        self,
        algoritmo: AlgoritmoGold,
        origem: OrigemDados,
        run_id: str,
        identificador_experimento: str = "padrao",
        parte: int = 1,
    ) -> str:
        """Gera caminho gold/youtube/engagement/clustering/<algoritmo>/..."""
        return (
            f"{self._prefixo_projeto}/engagement/clustering/{algoritmo}/"
            f"source={origem}/run_id={run_id}/exp={identificador_experimento}/part-{parte:05d}.parquet"
        )

    def chave_gold_artefato_parquet(
        self,
        categoria: CategoriaGold,
        origem: OrigemDados,
        run_id: str,
        parte: int = 1,
    ) -> str:
        """Gera caminho gold/youtube/engagement/<categoria>/source=<origem>/run_id=ID/part-00001.parquet."""
        return (
            f"{self._prefixo_projeto}/engagement/{categoria}/"
            f"source={origem}/run_id={run_id}/part-{parte:05d}.parquet"
        )

    def chave_monitoramento_json(
        self,
        categoria: CategoriaMonitoramento,
        origem: OrigemDados,
        run_id: str,
        nome_arquivo: str,
    ) -> str:
        """Gera caminho monitoring/youtube/<categoria>/source=<origem>/run_id=ID/<arquivo>."""
        nome_limpo = nome_arquivo.lstrip("/")
        return f"{self._prefixo_projeto}/{categoria}/source={origem}/run_id={run_id}/{nome_limpo}"

    def chave_governanca_json(
        self,
        categoria: CategoriaGovernanca,
        origem: OrigemDados,
        run_id: str,
        nome_arquivo: str,
    ) -> str:
        """Gera caminho padronizado no bucket governance."""
        nome_limpo = nome_arquivo.lstrip("/")
        return f"{self._prefixo_projeto}/{categoria}/source={origem}/run_id={run_id}/{nome_limpo}"

