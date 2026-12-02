"""Contratos tipados imutáveis para as configurações YAML do P04 V1.5."""

from dataclasses import dataclass
from typing import Literal, final

MotorProcessamento = Literal["pandas", "polars"]
MotorMachineLearning = Literal["sklearn", "pycaret"]
OrigemDados = Literal["synthetic", "youtube_api"]
AlgoritmoAgrupamento = Literal["kmeans", "dbscan", "hierarchical"]
CompressaoParquet = Literal["snappy", "gzip", "zstd", "none"]
PoliticaDivisaoZero = Literal["nulo"]
FinalidadeReducao = Literal["treinamento", "visualizacao"]
TipoEscalonadorComparacao = Literal[
    "sem_escalonamento",
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "MaxAbsScaler",
    "Normalizer",
]


@final
@dataclass(frozen=True)
class ConfiguracaoMotores:
    """Seleção independente de motores tabular e de Machine Learning."""

    motor_processamento: MotorProcessamento
    motor_machine_learning: MotorMachineLearning


@final
@dataclass(frozen=True)
class ConfiguracaoDuplicidades:
    """Política determinística de remoção de duplicidades."""

    habilitado: bool
    chaves: tuple[str, ...]
    manter: Literal["first", "last"]


@final
@dataclass(frozen=True)
class ConfiguracaoConversaoTipos:
    """Mapeamento explícito de conversão de tipos na limpeza."""

    habilitado: bool
    colunas: dict[str, str]


@final
@dataclass(frozen=True)
class ConfiguracaoInvalidos:
    """Política de tratamento de registros inválidos."""

    habilitado: bool
    acao: Literal["rejeitar"]


@final
@dataclass(frozen=True)
class ConfiguracaoAusentesLimpeza:
    """Política determinística de tratamento de nulos na limpeza."""

    habilitado: bool
    metodo: Literal["remover"]
    colunas: tuple[str, ...]


@final
@dataclass(frozen=True)
class ConfiguracaoLimpeza:
    """Agrupa regras de limpeza determinística da Etapa 03."""

    duplicidades: ConfiguracaoDuplicidades
    conversao_tipos: ConfiguracaoConversaoTipos
    invalidos: ConfiguracaoInvalidos
    ausentes: ConfiguracaoAusentesLimpeza


@final
@dataclass(frozen=True)
class ConfiguracaoSelecaoAtributos:
    """Definição de colunas incluídas e excluídas no pré-processamento."""

    incluir: tuple[str, ...]
    excluir: tuple[str, ...]
    divisao_por_zero: PoliticaDivisaoZero


@final
@dataclass(frozen=True)
class ConfiguracaoTransformacaoClasse:
    """Configuração tipada de uma etapa de transformação ML baseada em classe."""

    habilitado: bool
    classe: str
    parametros: dict[str, str | int | float | bool]


@final
@dataclass(frozen=True)
class ConfiguracaoImputacao:
    """Configuração de imputação numérica e categórica aprendida no treino."""

    habilitado: bool
    numerica: ConfiguracaoTransformacaoClasse
    categorica: ConfiguracaoTransformacaoClasse


@final
@dataclass(frozen=True)
class ConfiguracaoExtremos:
    """Configuração de tratamento de valores extremos no treino."""

    habilitado: bool
    metodo: Literal["quantis", "iqr", "limites_fixos"]
    acao: Literal["clipping"]
    parametros: dict[str, float]


@final
@dataclass(frozen=True)
class ConfiguracaoCodificacao:
    """Configuração de codificação categórica aprendida no treino."""

    habilitado: bool
    classe: str
    parametros: dict[str, str | int | float | bool]
    colunas: tuple[str, ...]


@final
@dataclass(frozen=True)
class ConfiguracaoTransformacoesMl:
    """Transformações aprendidas ajustadas exclusivamente no conjunto de treino."""

    imputacao: ConfiguracaoImputacao
    extremos: ConfiguracaoExtremos
    distribuicao: ConfiguracaoTransformacaoClasse
    codificacao: ConfiguracaoCodificacao
    selecao: ConfiguracaoTransformacaoClasse
    escalonamento: ConfiguracaoTransformacaoClasse
    ordem: tuple[str, ...]


@final
@dataclass(frozen=True)
class ConfiguracaoComparacaoEscalonadores:
    """Configuração de comparação de escalonadores em experimentos separados."""

    habilitado: bool
    escalonadores: tuple[TipoEscalonadorComparacao, ...]


@final
@dataclass(frozen=True)
class ConfiguracaoPreProcessamento:
    """Seção completa de pré-processamento configurável (V1.2/V1.3)."""

    habilitado: bool
    limpeza: ConfiguracaoLimpeza
    atributos: ConfiguracaoSelecaoAtributos
    transformacoes_ml: ConfiguracaoTransformacoesMl
    comparacao: ConfiguracaoComparacaoEscalonadores


@final
@dataclass(frozen=True)
class ConfiguracaoProcessamento:
    """Contrato completo de config/processamento.yaml."""

    compressao_pandas: CompressaoParquet
    polars_lazy: bool
    compressao_polars: CompressaoParquet
    pre_processamento: ConfiguracaoPreProcessamento


@final
@dataclass(frozen=True)
class ExpressoesPorMotor:
    """Listas ordenadas de expressões Python restritas por motor (V1.5)."""

    pandas: tuple[str, ...]
    polars: tuple[str, ...]


@final
@dataclass(frozen=True)
class ItemCriacaoAtributo:
    """Definição de atributo derivado na seção criacao_atributos (V1.5)."""

    nome: str
    habilitado: bool
    dependencias: tuple[str, ...]
    expressoes: ExpressoesPorMotor


@final
@dataclass(frozen=True)
class ItemTransformacaoAtributo:
    """Definição de transformação determinística na seção transformacao_atributos (V1.5)."""

    entrada: str
    saida: str
    habilitado: bool
    dependencias: tuple[str, ...]
    expressoes: ExpressoesPorMotor


@final
@dataclass(frozen=True)
class ConfiguracaoReducaoDimensional:
    """Configuração opcional e independente de redução dimensional (V1.3)."""

    habilitado: bool
    finalidade: FinalidadeReducao
    classe: str
    parametros: dict[str, int | float | str | bool]


@final
@dataclass(frozen=True)
class ConfiguracaoAtributos:
    """Contrato completo de config/atributos.yaml (V1.5)."""

    criacao_habilitada: bool
    divisao_por_zero: PoliticaDivisaoZero
    atributos_criacao: tuple[ItemCriacaoAtributo, ...]
    transformacao_habilitada: bool
    transformacoes: tuple[ItemTransformacaoAtributo, ...]
    reducao_dimensional: ConfiguracaoReducaoDimensional


@final
@dataclass(frozen=True)
class ConfiguracaoModelos:
    """Contrato completo de config/modelos.yaml."""

    algoritmos_ativos: tuple[AlgoritmoAgrupamento, ...]
    semente: int
    parametros_sklearn: dict[AlgoritmoAgrupamento, dict[str, int | float | str | bool]]
    parametros_pycaret: dict[AlgoritmoAgrupamento, dict[str, int | float | str | bool]]


@final
@dataclass(frozen=True)
class ConfiguracaoSintetico:
    """Parâmetros de geração reproduzível do dataset sintético."""

    quantidade_canais: int
    quantidade_videos: int
    proporcao_lives: float
    proporcao_shorts_marcados: float
    proporcao_duplicatas: float
    proporcao_invalidos: float
    proporcao_view_zero: float


@final
@dataclass(frozen=True)
class ConfiguracaoApiReal:
    """Parâmetros e travas de governança da YouTube Data API v3."""

    habilitado: bool
    termos_validados: bool
    permissoes_validadas: bool
    retencao_validada: bool
    usos_derivados_validados: bool
    url_base: str
    quota_diaria_maxima: int
    max_resultados_por_pagina: int
    max_tentativas: int
    backoff_inicial_segundos: float
    timeout_segundos: float
    ids_canais: tuple[str, ...]
    handles_canais: tuple[str, ...] = ()
    max_videos_por_canal: int = 50


@final
@dataclass(frozen=True)
class ConfiguracaoDatalake:
    """Nomes oficiais dos buckets e prefixo do Data Lake no RustFS."""

    bucket_bronze: str
    bucket_silver: str
    bucket_gold: str
    bucket_mlflow_artifacts: str
    bucket_monitoring: str
    bucket_governance: str
    prefixo_projeto: str

    @property
    def todos_buckets(self) -> tuple[str, ...]:
        """Retorna os seis buckets oficiais do Data Lake P04."""
        return (
            self.bucket_bronze,
            self.bucket_silver,
            self.bucket_gold,
            self.bucket_mlflow_artifacts,
            self.bucket_monitoring,
            self.bucket_governance,
        )


@final
@dataclass(frozen=True)
class ConfiguracaoColeta:
    """Contrato completo de config/coleta.yaml."""

    origem: OrigemDados
    semente: int
    nicho: str
    sintetico: ConfiguracaoSintetico
    api_real: ConfiguracaoApiReal
    datalake: ConfiguracaoDatalake


@final
@dataclass(frozen=True)
class ConfiguracaoProjeto:
    """Agregado imutável com todas as configurações validadas do projeto."""

    motores: ConfiguracaoMotores
    processamento: ConfiguracaoProcessamento
    atributos: ConfiguracaoAtributos
    modelos: ConfiguracaoModelos
    coleta: ConfiguracaoColeta

