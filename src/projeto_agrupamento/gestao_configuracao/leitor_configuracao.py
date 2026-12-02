"""Leitor e validador estrito dos arquivos YAML de configuração do P04 V1.5."""

from pathlib import Path
from typing import Literal, cast, final

import yaml

from projeto_agrupamento.coleta_dados.excecoes_coleta import ErroConfiguracao
from projeto_agrupamento.gestao_configuracao.contratos_configuracao import (
    AlgoritmoAgrupamento,
    CompressaoParquet,
    ConfiguracaoApiReal,
    ConfiguracaoAtributos,
    ConfiguracaoAusentesLimpeza,
    ConfiguracaoCodificacao,
    ConfiguracaoColeta,
    ConfiguracaoComparacaoEscalonadores,
    ConfiguracaoConversaoTipos,
    ConfiguracaoDatalake,
    ConfiguracaoDuplicidades,
    ConfiguracaoExtremos,
    ConfiguracaoImputacao,
    ConfiguracaoInvalidos,
    ConfiguracaoLimpeza,
    ConfiguracaoModelos,
    ConfiguracaoMotores,
    ConfiguracaoPreProcessamento,
    ConfiguracaoProcessamento,
    ConfiguracaoProjeto,
    ConfiguracaoReducaoDimensional,
    ConfiguracaoSelecaoAtributos,
    ConfiguracaoSintetico,
    ConfiguracaoTransformacaoClasse,
    ConfiguracaoTransformacoesMl,
    ExpressoesPorMotor,
    FinalidadeReducao,
    ItemCriacaoAtributo,
    ItemTransformacaoAtributo,
    MotorMachineLearning,
    MotorProcessamento,
    OrigemDados,
    PoliticaDivisaoZero,
    TipoEscalonadorComparacao,
)

_MOTORES_PROCESSAMENTO_VALIDOS: frozenset[str] = frozenset({"pandas", "polars"})
_MOTORES_ML_VALIDOS: frozenset[str] = frozenset({"sklearn", "pycaret"})
_ALGORITMOS_VALIDOS: frozenset[str] = frozenset({"kmeans", "dbscan", "hierarchical"})
_COMPRESSOES_VALIDAS: frozenset[str] = frozenset({"snappy", "gzip", "zstd", "none"})
_ORIGENS_VALIDAS: frozenset[str] = frozenset({"synthetic", "youtube_api"})
_ESCALONADORES_VALIDOS: frozenset[str] = frozenset(
    {
        "sem_escalonamento",
        "StandardScaler",
        "MinMaxScaler",
        "RobustScaler",
        "MaxAbsScaler",
        "Normalizer",
    }
)
_ETAPAS_TRANSFORMACAO_ML: frozenset[str] = frozenset(
    {"imputacao", "extremos", "distribuicao", "codificacao", "selecao", "escalonamento"}
)
_CLASSES_ESCALONAMENTO_VALIDAS: frozenset[str] = frozenset(
    {"StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "Normalizer"}
)
_CLASSES_REDUCAO_VALIDAS: frozenset[str] = frozenset({"PCA", "TruncatedSVD"})


def _exigir_mapa(valor: object, contexto: str) -> dict[str, object]:
    if not isinstance(valor, dict):
        raise ErroConfiguracao(f"{contexto}: esperado mapeamento YAML.")
    resultado: dict[str, object] = {}
    for chave, item in valor.items():
        if not isinstance(chave, str):
            raise ErroConfiguracao(f"{contexto}: todas as chaves devem ser texto.")
        resultado[chave] = item
    return resultado


def _validar_chaves(
    mapa: dict[str, object],
    obrigatorias: frozenset[str],
    opcionais: frozenset[str],
    contexto: str,
) -> None:
    presentes = frozenset(mapa.keys())
    desconhecidas = presentes - (obrigatorias | opcionais)
    if desconhecidas:
        lista = ", ".join(sorted(desconhecidas))
        raise ErroConfiguracao(f"{contexto}: chaves desconhecidas não permitidas: {lista}.")
    ausentes = obrigatorias - presentes
    if ausentes:
        lista = ", ".join(sorted(ausentes))
        raise ErroConfiguracao(f"{contexto}: chaves obrigatórias ausentes: {lista}.")


def _exigir_texto(valor: object, contexto: str) -> str:
    if not isinstance(valor, str) or not valor.strip():
        raise ErroConfiguracao(f"{contexto}: esperado texto não vazio.")
    return valor


def _exigir_booleano(valor: object, contexto: str) -> bool:
    if not isinstance(valor, bool):
        raise ErroConfiguracao(f"{contexto}: esperado valor booleano.")
    return valor


def _exigir_inteiro(valor: object, contexto: str) -> int:
    if isinstance(valor, bool) or not isinstance(valor, int):
        raise ErroConfiguracao(f"{contexto}: esperado número inteiro.")
    return valor


def _exigir_numero(valor: object, contexto: str) -> float:
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise ErroConfiguracao(f"{contexto}: esperado valor numérico.")
    return float(valor)


def _exigir_lista_textos(
    valor: object,
    contexto: str,
    permitir_vazia: bool = True,
) -> tuple[str, ...]:
    if not isinstance(valor, list):
        raise ErroConfiguracao(f"{contexto}: esperada lista de textos.")
    itens: list[str] = []
    for indice, elemento in enumerate(valor):
        itens.append(_exigir_texto(elemento, f"{contexto}[{indice}]"))
    if not permitir_vazia and not itens:
        raise ErroConfiguracao(f"{contexto}: a lista não pode ser vazia.")
    return tuple(itens)


def _exigir_mapa_escalares(
    valor: object,
    contexto: str,
) -> dict[str, str | int | float | bool]:
    mapa = _exigir_mapa(valor, contexto)
    resultado: dict[str, str | int | float | bool] = {}
    for chave, item in mapa.items():
        if isinstance(item, (str, int, float, bool)):
            resultado[chave] = item
        else:
            raise ErroConfiguracao(
                f"{contexto}.{chave}: parâmetro deve ser escalar (str, int, float ou bool)."
            )
    return resultado


def _exigir_mapa_floats(valor: object, contexto: str) -> dict[str, float]:
    mapa = _exigir_mapa(valor, contexto)
    return {
        chave: _exigir_numero(item, f"{contexto}.{chave}")
        for chave, item in mapa.items()
    }


def _exigir_mapa_textos(valor: object, contexto: str) -> dict[str, str]:
    mapa = _exigir_mapa(valor, contexto)
    return {
        chave: _exigir_texto(item, f"{contexto}.{chave}")
        for chave, item in mapa.items()
    }


@final
class LeitorConfiguracao:
    """Carrega e valida integralmente os arquivos YAML do projeto P04 V1.5."""

    def __init__(self, diretorio_config: Path) -> None:
        self._diretorio_config = diretorio_config

    @property
    def diretorio_config(self) -> Path:
        """Diretório base dos arquivos YAML de configuração."""
        return self._diretorio_config

    def carregar_configuracao_completa(self) -> ConfiguracaoProjeto:
        """Lê e valida os cinco arquivos YAML e sua consistência cruzada."""
        motores = self.carregar_motores()
        processamento = self.carregar_processamento()
        atributos = self.carregar_atributos()
        modelos = self.carregar_modelos()
        coleta = self.carregar_coleta()
        self._validar_consistencia_cruzada(processamento, atributos)
        return ConfiguracaoProjeto(
            motores=motores,
            processamento=processamento,
            atributos=atributos,
            modelos=modelos,
            coleta=coleta,
        )

    def carregar_motores(self) -> ConfiguracaoMotores:
        """Carrega e valida config/motores.yaml."""
        raiz = self._ler_yaml("motores.yaml")
        _validar_chaves(
            raiz,
            frozenset({"processamento", "machine_learning"}),
            frozenset(),
            "motores.yaml",
        )
        proc = _exigir_mapa(raiz["processamento"], "motores.yaml.processamento")
        _validar_chaves(proc, frozenset({"motor"}), frozenset(), "motores.yaml.processamento")
        motor_proc = _exigir_texto(proc["motor"], "motores.yaml.processamento.motor")
        if motor_proc not in _MOTORES_PROCESSAMENTO_VALIDOS:
            raise ErroConfiguracao(
                f"Motor de processamento inválido: '{motor_proc}'. Use 'pandas' ou 'polars'."
            )

        ml = _exigir_mapa(raiz["machine_learning"], "motores.yaml.machine_learning")
        _validar_chaves(ml, frozenset({"motor"}), frozenset(), "motores.yaml.machine_learning")
        motor_ml = _exigir_texto(ml["motor"], "motores.yaml.machine_learning.motor")
        if motor_ml not in _MOTORES_ML_VALIDOS:
            raise ErroConfiguracao(
                f"Motor de Machine Learning inválido: '{motor_ml}'. Use 'sklearn' ou 'pycaret'."
            )

        return ConfiguracaoMotores(
            motor_processamento=cast(MotorProcessamento, motor_proc),
            motor_machine_learning=cast(MotorMachineLearning, motor_ml),
        )

    def carregar_processamento(self) -> ConfiguracaoProcessamento:
        """Carrega e valida config/processamento.yaml (V1.2/V1.3)."""
        raiz = self._ler_yaml("processamento.yaml")
        _validar_chaves(
            raiz,
            frozenset({"pandas", "polars", "pre_processamento"}),
            frozenset(),
            "processamento.yaml",
        )

        sec_pandas = _exigir_mapa(raiz["pandas"], "processamento.yaml.pandas")
        _validar_chaves(sec_pandas, frozenset({"parquet"}), frozenset(), "processamento.yaml.pandas")
        parquet_pandas = _exigir_mapa(sec_pandas["parquet"], "processamento.yaml.pandas.parquet")
        _validar_chaves(
            parquet_pandas,
            frozenset({"compression"}),
            frozenset(),
            "processamento.yaml.pandas.parquet",
        )
        comp_pandas = _exigir_texto(
            parquet_pandas["compression"],
            "processamento.yaml.pandas.parquet.compression",
        )
        if comp_pandas not in _COMPRESSOES_VALIDAS:
            raise ErroConfiguracao(f"Compressão Parquet pandas inválida: '{comp_pandas}'.")

        sec_polars = _exigir_mapa(raiz["polars"], "processamento.yaml.polars")
        _validar_chaves(
            sec_polars,
            frozenset({"lazy", "parquet"}),
            frozenset(),
            "processamento.yaml.polars",
        )
        polars_lazy = _exigir_booleano(sec_polars["lazy"], "processamento.yaml.polars.lazy")
        parquet_polars = _exigir_mapa(sec_polars["parquet"], "processamento.yaml.polars.parquet")
        _validar_chaves(
            parquet_polars,
            frozenset({"compression"}),
            frozenset(),
            "processamento.yaml.polars.parquet",
        )
        comp_polars = _exigir_texto(
            parquet_polars["compression"],
            "processamento.yaml.polars.parquet.compression",
        )
        if comp_polars not in _COMPRESSOES_VALIDAS:
            raise ErroConfiguracao(f"Compressão Parquet polars inválida: '{comp_polars}'.")

        pre = self._analisar_pre_processamento(
            _exigir_mapa(raiz["pre_processamento"], "processamento.yaml.pre_processamento")
        )
        return ConfiguracaoProcessamento(
            compressao_pandas=cast(CompressaoParquet, comp_pandas),
            polars_lazy=polars_lazy,
            compressao_polars=cast(CompressaoParquet, comp_polars),
            pre_processamento=pre,
        )

    def carregar_atributos(self) -> ConfiguracaoAtributos:
        """Carrega e valida config/atributos.yaml (contrato V1.5)."""
        raiz = self._ler_yaml("atributos.yaml")
        _validar_chaves(
            raiz,
            frozenset({"criacao_atributos", "transformacao_atributos", "reducao_dimensional"}),
            frozenset(),
            "atributos.yaml",
        )

        sec_criacao = _exigir_mapa(raiz["criacao_atributos"], "atributos.yaml.criacao_atributos")
        _validar_chaves(
            sec_criacao,
            frozenset({"habilitado", "divisao_por_zero", "atributos"}),
            frozenset(),
            "atributos.yaml.criacao_atributos",
        )
        criacao_hab = _exigir_booleano(
            sec_criacao["habilitado"],
            "atributos.yaml.criacao_atributos.habilitado",
        )
        div_zero = _exigir_texto(
            sec_criacao["divisao_por_zero"],
            "atributos.yaml.criacao_atributos.divisao_por_zero",
        )
        if div_zero != "nulo":
            raise ErroConfiguracao(
                f"Política divisao_por_zero inválida em atributos.yaml: '{div_zero}'."
            )

        lista_criacao_bruta = sec_criacao["atributos"]
        if not isinstance(lista_criacao_bruta, list):
            raise ErroConfiguracao("atributos.yaml.criacao_atributos.atributos deve ser lista.")
        itens_criacao: list[ItemCriacaoAtributo] = []
        nomes_criacao: set[str] = set()
        for idx, bruto in enumerate(lista_criacao_bruta):
            ctx = f"atributos.yaml.criacao_atributos.atributos[{idx}]"
            item_mapa = _exigir_mapa(bruto, ctx)
            _validar_chaves(
                item_mapa,
                frozenset({"nome", "habilitado", "dependencias", "expressoes"}),
                frozenset(),
                ctx,
            )
            nome = _exigir_texto(item_mapa["nome"], f"{ctx}.nome")
            if nome in nomes_criacao:
                raise ErroConfiguracao(f"{ctx}: nome de atributo duplicado '{nome}'.")
            nomes_criacao.add(nome)
            itens_criacao.append(
                ItemCriacaoAtributo(
                    nome=nome,
                    habilitado=_exigir_booleano(item_mapa["habilitado"], f"{ctx}.habilitado"),
                    dependencias=_exigir_lista_textos(
                        item_mapa["dependencias"],
                        f"{ctx}.dependencias",
                        permitir_vazia=False,
                    ),
                    expressoes=self._analisar_expressoes_v15(
                        item_mapa["expressoes"],
                        f"{ctx}.expressoes",
                    ),
                )
            )

        sec_transf = _exigir_mapa(
            raiz["transformacao_atributos"],
            "atributos.yaml.transformacao_atributos",
        )
        _validar_chaves(
            sec_transf,
            frozenset({"habilitado", "transformacoes"}),
            frozenset(),
            "atributos.yaml.transformacao_atributos",
        )
        transf_hab = _exigir_booleano(
            sec_transf["habilitado"],
            "atributos.yaml.transformacao_atributos.habilitado",
        )
        lista_transf_bruta = sec_transf["transformacoes"]
        if not isinstance(lista_transf_bruta, list):
            raise ErroConfiguracao(
                "atributos.yaml.transformacao_atributos.transformacoes deve ser lista."
            )
        itens_transf: list[ItemTransformacaoAtributo] = []
        saidas_transf: set[str] = set()
        for idx, bruto in enumerate(lista_transf_bruta):
            ctx = f"atributos.yaml.transformacao_atributos.transformacoes[{idx}]"
            item_mapa = _exigir_mapa(bruto, ctx)
            _validar_chaves(
                item_mapa,
                frozenset({"entrada", "saida", "habilitado", "dependencias", "expressoes"}),
                frozenset(),
                ctx,
            )
            entrada = _exigir_texto(item_mapa["entrada"], f"{ctx}.entrada")
            saida = _exigir_texto(item_mapa["saida"], f"{ctx}.saida")
            if saida in saidas_transf or saida in nomes_criacao:
                raise ErroConfiguracao(f"{ctx}: colisão de nome de coluna '{saida}'.")
            saidas_transf.add(saida)
            itens_transf.append(
                ItemTransformacaoAtributo(
                    entrada=entrada,
                    saida=saida,
                    habilitado=_exigir_booleano(item_mapa["habilitado"], f"{ctx}.habilitado"),
                    dependencias=_exigir_lista_textos(
                        item_mapa["dependencias"],
                        f"{ctx}.dependencias",
                        permitir_vazia=False,
                    ),
                    expressoes=self._analisar_expressoes_v15(
                        item_mapa["expressoes"],
                        f"{ctx}.expressoes",
                    ),
                )
            )

        sec_red = _exigir_mapa(raiz["reducao_dimensional"], "atributos.yaml.reducao_dimensional")
        _validar_chaves(
            sec_red,
            frozenset({"habilitado", "finalidade", "classe", "parametros"}),
            frozenset(),
            "atributos.yaml.reducao_dimensional",
        )
        finalidade = _exigir_texto(
            sec_red["finalidade"],
            "atributos.yaml.reducao_dimensional.finalidade",
        )
        if finalidade not in {"treinamento", "visualizacao"}:
            raise ErroConfiguracao(f"Finalidade de redução dimensional inválida: '{finalidade}'.")
        classe_red = _exigir_texto(
            sec_red["classe"],
            "atributos.yaml.reducao_dimensional.classe",
        )
        if classe_red not in _CLASSES_REDUCAO_VALIDAS:
            raise ErroConfiguracao(f"Classe de redução dimensional inválida: '{classe_red}'.")

        return ConfiguracaoAtributos(
            criacao_habilitada=criacao_hab,
            divisao_por_zero=cast(PoliticaDivisaoZero, div_zero),
            atributos_criacao=tuple(itens_criacao),
            transformacao_habilitada=transf_hab,
            transformacoes=tuple(itens_transf),
            reducao_dimensional=ConfiguracaoReducaoDimensional(
                habilitado=_exigir_booleano(
                    sec_red["habilitado"],
                    "atributos.yaml.reducao_dimensional.habilitado",
                ),
                finalidade=cast(FinalidadeReducao, finalidade),
                classe=classe_red,
                parametros=_exigir_mapa_escalares(
                    sec_red["parametros"],
                    "atributos.yaml.reducao_dimensional.parametros",
                ),
            ),
        )

    def carregar_modelos(self) -> ConfiguracaoModelos:
        """Carrega e valida config/modelos.yaml."""
        raiz = self._ler_yaml("modelos.yaml")
        _validar_chaves(
            raiz,
            frozenset({"algoritmos_ativos", "semente", "sklearn", "pycaret"}),
            frozenset(),
            "modelos.yaml",
        )
        ativos_brutos = _exigir_lista_textos(
            raiz["algoritmos_ativos"],
            "modelos.yaml.algoritmos_ativos",
            permitir_vazia=False,
        )
        ativos: list[AlgoritmoAgrupamento] = []
        for algoritmo in ativos_brutos:
            if algoritmo not in _ALGORITMOS_VALIDOS:
                raise ErroConfiguracao(f"Algoritmo não suportado em modelos.yaml: '{algoritmo}'.")
            ativos.append(cast(AlgoritmoAgrupamento, algoritmo))

        semente = _exigir_inteiro(raiz["semente"], "modelos.yaml.semente")
        parametros_sklearn = self._analisar_parametros_modelos(
            raiz["sklearn"],
            "modelos.yaml.sklearn",
        )
        parametros_pycaret = self._analisar_parametros_modelos(
            raiz["pycaret"],
            "modelos.yaml.pycaret",
        )
        return ConfiguracaoModelos(
            algoritmos_ativos=tuple(ativos),
            semente=semente,
            parametros_sklearn=parametros_sklearn,
            parametros_pycaret=parametros_pycaret,
        )

    def carregar_coleta(self) -> ConfiguracaoColeta:
        """Carrega e valida config/coleta.yaml."""
        raiz = self._ler_yaml("coleta.yaml")
        _validar_chaves(raiz, frozenset({"coleta"}), frozenset(), "coleta.yaml")
        sec = _exigir_mapa(raiz["coleta"], "coleta.yaml.coleta")
        _validar_chaves(
            sec,
            frozenset({"origem", "semente", "nicho", "sintetico", "api_real", "datalake"}),
            frozenset(),
            "coleta.yaml.coleta",
        )
        origem = _exigir_texto(sec["origem"], "coleta.yaml.coleta.origem")
        if origem not in _ORIGENS_VALIDAS:
            raise ErroConfiguracao(f"Origem inválida em coleta.yaml: '{origem}'.")

        sint = _exigir_mapa(sec["sintetico"], "coleta.yaml.coleta.sintetico")
        _validar_chaves(
            sint,
            frozenset(
                {
                    "quantidade_canais",
                    "quantidade_videos",
                    "proporcao_lives",
                    "proporcao_shorts_marcados",
                    "proporcao_duplicatas",
                    "proporcao_invalidos",
                    "proporcao_view_zero",
                }
            ),
            frozenset(),
            "coleta.yaml.coleta.sintetico",
        )
        qtd_canais = _exigir_inteiro(sint["quantidade_canais"], "coleta.sintetico.quantidade_canais")
        qtd_videos = _exigir_inteiro(sint["quantidade_videos"], "coleta.sintetico.quantidade_videos")
        if qtd_canais <= 0 or qtd_videos <= 0:
            raise ErroConfiguracao("Quantidade de canais e vídeos deve ser positiva.")

        api = _exigir_mapa(sec["api_real"], "coleta.yaml.coleta.api_real")
        _validar_chaves(
            api,
            frozenset(
                {
                    "habilitado",
                    "termos_validados",
                    "permissoes_validadas",
                    "retencao_validada",
                    "usos_derivados_validados",
                    "url_base",
                    "quota_diaria_maxima",
                    "max_resultados_por_pagina",
                    "max_tentativas",
                    "backoff_inicial_segundos",
                    "timeout_segundos",
                    "ids_canais",
                }
            ),
            frozenset({"handles_canais", "max_videos_por_canal"}),
            "coleta.yaml.coleta.api_real",
        )

        dl = _exigir_mapa(sec["datalake"], "coleta.yaml.coleta.datalake")
        _validar_chaves(
            dl,
            frozenset({"buckets", "prefixo_projeto"}),
            frozenset(),
            "coleta.yaml.coleta.datalake",
        )
        buckets = _exigir_mapa(dl["buckets"], "coleta.yaml.coleta.datalake.buckets")
        _validar_chaves(
            buckets,
            frozenset({"bronze", "silver", "gold", "mlflow_artifacts", "monitoring", "governance"}),
            frozenset(),
            "coleta.yaml.coleta.datalake.buckets",
        )

        return ConfiguracaoColeta(
            origem=cast(OrigemDados, origem),
            semente=_exigir_inteiro(sec["semente"], "coleta.yaml.coleta.semente"),
            nicho=_exigir_texto(sec["nicho"], "coleta.yaml.coleta.nicho"),
            sintetico=ConfiguracaoSintetico(
                quantidade_canais=qtd_canais,
                quantidade_videos=qtd_videos,
                proporcao_lives=_exigir_numero(sint["proporcao_lives"], "proporcao_lives"),
                proporcao_shorts_marcados=_exigir_numero(
                    sint["proporcao_shorts_marcados"],
                    "proporcao_shorts_marcados",
                ),
                proporcao_duplicatas=_exigir_numero(
                    sint["proporcao_duplicatas"],
                    "proporcao_duplicatas",
                ),
                proporcao_invalidos=_exigir_numero(
                    sint["proporcao_invalidos"],
                    "proporcao_invalidos",
                ),
                proporcao_view_zero=_exigir_numero(
                    sint["proporcao_view_zero"],
                    "proporcao_view_zero",
                ),
            ),
            api_real=ConfiguracaoApiReal(
                habilitado=_exigir_booleano(api["habilitado"], "api_real.habilitado"),
                termos_validados=_exigir_booleano(
                    api["termos_validados"],
                    "api_real.termos_validados",
                ),
                permissoes_validadas=_exigir_booleano(
                    api["permissoes_validadas"],
                    "api_real.permissoes_validadas",
                ),
                retencao_validada=_exigir_booleano(
                    api["retencao_validada"],
                    "api_real.retencao_validada",
                ),
                usos_derivados_validados=_exigir_booleano(
                    api["usos_derivados_validados"],
                    "api_real.usos_derivados_validados",
                ),
                url_base=_exigir_texto(api["url_base"], "api_real.url_base"),
                quota_diaria_maxima=_exigir_inteiro(
                    api["quota_diaria_maxima"],
                    "api_real.quota_diaria_maxima",
                ),
                max_resultados_por_pagina=_exigir_inteiro(
                    api["max_resultados_por_pagina"],
                    "api_real.max_resultados_por_pagina",
                ),
                max_tentativas=_exigir_inteiro(api["max_tentativas"], "api_real.max_tentativas"),
                backoff_inicial_segundos=_exigir_numero(
                    api["backoff_inicial_segundos"],
                    "api_real.backoff_inicial_segundos",
                ),
                timeout_segundos=_exigir_numero(
                    api["timeout_segundos"],
                    "api_real.timeout_segundos",
                ),
                ids_canais=_exigir_lista_textos(
                    api["ids_canais"],
                    "api_real.ids_canais",
                    permitir_vazia=True,
                ),
                handles_canais=(
                    _exigir_lista_textos(
                        api["handles_canais"],
                        "api_real.handles_canais",
                        permitir_vazia=True,
                    )
                    if "handles_canais" in api
                    else ()
                ),
                max_videos_por_canal=(
                    _exigir_inteiro(api["max_videos_por_canal"], "api_real.max_videos_por_canal")
                    if "max_videos_por_canal" in api
                    else 50
                ),
            ),
            datalake=ConfiguracaoDatalake(
                bucket_bronze=_exigir_texto(buckets["bronze"], "buckets.bronze"),
                bucket_silver=_exigir_texto(buckets["silver"], "buckets.silver"),
                bucket_gold=_exigir_texto(buckets["gold"], "buckets.gold"),
                bucket_mlflow_artifacts=_exigir_texto(
                    buckets["mlflow_artifacts"],
                    "buckets.mlflow_artifacts",
                ),
                bucket_monitoring=_exigir_texto(buckets["monitoring"], "buckets.monitoring"),
                bucket_governance=_exigir_texto(buckets["governance"], "buckets.governance"),
                prefixo_projeto=_exigir_texto(dl["prefixo_projeto"], "datalake.prefixo_projeto"),
            ),
        )

    def _ler_yaml(self, nome_arquivo: str) -> dict[str, object]:
        caminho = self._diretorio_config / nome_arquivo
        if not caminho.is_file():
            raise ErroConfiguracao(f"Arquivo de configuração ausente: {caminho}")
        try:
            conteudo = caminho.read_text(encoding="utf-8")
            carregado: object = yaml.safe_load(conteudo)
        except (OSError, yaml.YAMLError) as erro:
            raise ErroConfiguracao(f"Falha ao ler YAML '{nome_arquivo}': {erro}") from erro
        return _exigir_mapa(carregado, nome_arquivo)

    def _analisar_pre_processamento(
        self,
        pre: dict[str, object],
    ) -> ConfiguracaoPreProcessamento:
        _validar_chaves(
            pre,
            frozenset({"habilitado", "limpeza", "atributos", "transformacoes_ml", "comparacao"}),
            frozenset(),
            "processamento.yaml.pre_processamento",
        )
        limp = _exigir_mapa(pre["limpeza"], "pre_processamento.limpeza")
        _validar_chaves(
            limp,
            frozenset({"duplicidades", "conversao_tipos", "invalidos", "ausentes"}),
            frozenset(),
            "pre_processamento.limpeza",
        )
        dup = _exigir_mapa(limp["duplicidades"], "limpeza.duplicidades")
        _validar_chaves(
            dup,
            frozenset({"habilitado", "chaves", "manter"}),
            frozenset(),
            "limpeza.duplicidades",
        )
        manter = _exigir_texto(dup["manter"], "limpeza.duplicidades.manter")
        if manter not in {"first", "last"}:
            raise ErroConfiguracao(f"limpeza.duplicidades.manter inválido: '{manter}'.")

        conv = _exigir_mapa(limp["conversao_tipos"], "limpeza.conversao_tipos")
        _validar_chaves(
            conv,
            frozenset({"habilitado", "colunas"}),
            frozenset(),
            "limpeza.conversao_tipos",
        )
        inv = _exigir_mapa(limp["invalidos"], "limpeza.invalidos")
        _validar_chaves(inv, frozenset({"habilitado", "acao"}), frozenset(), "limpeza.invalidos")
        acao_inv = _exigir_texto(inv["acao"], "limpeza.invalidos.acao")
        if acao_inv != "rejeitar":
            raise ErroConfiguracao(f"limpeza.invalidos.acao inválida: '{acao_inv}'.")

        aus = _exigir_mapa(limp["ausentes"], "limpeza.ausentes")
        _validar_chaves(
            aus,
            frozenset({"habilitado", "metodo", "colunas"}),
            frozenset(),
            "limpeza.ausentes",
        )
        metodo_aus = _exigir_texto(aus["metodo"], "limpeza.ausentes.metodo")
        if metodo_aus != "remover":
            raise ErroConfiguracao(f"limpeza.ausentes.metodo inválido: '{metodo_aus}'.")

        atr = _exigir_mapa(pre["atributos"], "pre_processamento.atributos")
        _validar_chaves(
            atr,
            frozenset({"incluir", "excluir", "divisao_por_zero"}),
            frozenset(),
            "pre_processamento.atributos",
        )
        div_zero = _exigir_texto(atr["divisao_por_zero"], "pre_processamento.atributos.divisao_por_zero")
        if div_zero != "nulo":
            raise ErroConfiguracao(f"divisao_por_zero inválida: '{div_zero}'.")

        tml = _exigir_mapa(pre["transformacoes_ml"], "pre_processamento.transformacoes_ml")
        _validar_chaves(
            tml,
            frozenset(
                {
                    "imputacao",
                    "extremos",
                    "distribuicao",
                    "codificacao",
                    "selecao",
                    "escalonamento",
                    "ordem",
                }
            ),
            frozenset(),
            "pre_processamento.transformacoes_ml",
        )
        ordem = _exigir_lista_textos(tml["ordem"], "transformacoes_ml.ordem", permitir_vazia=False)
        for etapa in ordem:
            if etapa not in _ETAPAS_TRANSFORMACAO_ML:
                raise ErroConfiguracao(
                    f"Etapa não permitida em transformacoes_ml.ordem: '{etapa}'."
                )

        imp = _exigir_mapa(tml["imputacao"], "transformacoes_ml.imputacao")
        _validar_chaves(
            imp,
            frozenset({"habilitado", "numerica", "categorica"}),
            frozenset(),
            "transformacoes_ml.imputacao",
        )
        imp_num = _exigir_mapa(imp["numerica"], "imputacao.numerica")
        _validar_chaves(
            imp_num,
            frozenset({"classe", "parametros"}),
            frozenset({"habilitado"}),
            "imputacao.numerica",
        )
        imp_cat = _exigir_mapa(imp["categorica"], "imputacao.categorica")
        _validar_chaves(
            imp_cat,
            frozenset({"habilitado", "classe", "parametros"}),
            frozenset(),
            "imputacao.categorica",
        )

        ext = _exigir_mapa(tml["extremos"], "transformacoes_ml.extremos")
        _validar_chaves(
            ext,
            frozenset({"habilitado", "metodo", "acao", "parametros"}),
            frozenset(),
            "transformacoes_ml.extremos",
        )
        metodo_ext = _exigir_texto(ext["metodo"], "extremos.metodo")
        if metodo_ext not in {"quantis", "iqr", "limites_fixos"}:
            raise ErroConfiguracao(f"extremos.metodo inválido: '{metodo_ext}'.")
        acao_ext = _exigir_texto(ext["acao"], "extremos.acao")
        if acao_ext != "clipping":
            raise ErroConfiguracao(f"extremos.acao inválida: '{acao_ext}'.")

        dist = self._analisar_classe_transformacao(
            tml["distribuicao"],
            "transformacoes_ml.distribuicao",
        )
        cod_mapa = _exigir_mapa(tml["codificacao"], "transformacoes_ml.codificacao")
        _validar_chaves(
            cod_mapa,
            frozenset({"habilitado", "classe", "parametros", "colunas"}),
            frozenset(),
            "transformacoes_ml.codificacao",
        )
        sel = self._analisar_classe_transformacao(tml["selecao"], "transformacoes_ml.selecao")
        esc = self._analisar_classe_transformacao(
            tml["escalonamento"],
            "transformacoes_ml.escalonamento",
        )
        if esc.classe not in _CLASSES_ESCALONAMENTO_VALIDAS:
            raise ErroConfiguracao(f"Classe de escalonamento inválida: '{esc.classe}'.")

        comp = _exigir_mapa(pre["comparacao"], "pre_processamento.comparacao")
        _validar_chaves(
            comp,
            frozenset({"habilitado", "escalonadores"}),
            frozenset(),
            "pre_processamento.comparacao",
        )
        escalonadores_brutos = _exigir_lista_textos(
            comp["escalonadores"],
            "pre_processamento.comparacao.escalonadores",
            permitir_vazia=False,
        )
        escalonadores_validados: list[TipoEscalonadorComparacao] = []
        for nome_esc in escalonadores_brutos:
            if nome_esc not in _ESCALONADORES_VALIDOS:
                raise ErroConfiguracao(f"Escalonador inválido em comparacao: '{nome_esc}'.")
            escalonadores_validados.append(cast(TipoEscalonadorComparacao, nome_esc))

        return ConfiguracaoPreProcessamento(
            habilitado=_exigir_booleano(pre["habilitado"], "pre_processamento.habilitado"),
            limpeza=ConfiguracaoLimpeza(
                duplicidades=ConfiguracaoDuplicidades(
                    habilitado=_exigir_booleano(dup["habilitado"], "duplicidades.habilitado"),
                    chaves=_exigir_lista_textos(dup["chaves"], "duplicidades.chaves", False),
                    manter=cast(Literal["first", "last"], manter),
                ),
                conversao_tipos=ConfiguracaoConversaoTipos(
                    habilitado=_exigir_booleano(conv["habilitado"], "conversao_tipos.habilitado"),
                    colunas=_exigir_mapa_textos(conv["colunas"], "conversao_tipos.colunas"),
                ),
                invalidos=ConfiguracaoInvalidos(
                    habilitado=_exigir_booleano(inv["habilitado"], "invalidos.habilitado"),
                    acao="rejeitar",
                ),
                ausentes=ConfiguracaoAusentesLimpeza(
                    habilitado=_exigir_booleano(aus["habilitado"], "ausentes.habilitado"),
                    metodo="remover",
                    colunas=_exigir_lista_textos(aus["colunas"], "ausentes.colunas"),
                ),
            ),
            atributos=ConfiguracaoSelecaoAtributos(
                incluir=_exigir_lista_textos(atr["incluir"], "atributos.incluir", False),
                excluir=_exigir_lista_textos(atr["excluir"], "atributos.excluir"),
                divisao_por_zero=cast(PoliticaDivisaoZero, div_zero),
            ),
            transformacoes_ml=ConfiguracaoTransformacoesMl(
                imputacao=ConfiguracaoImputacao(
                    habilitado=_exigir_booleano(imp["habilitado"], "imputacao.habilitado"),
                    numerica=ConfiguracaoTransformacaoClasse(
                        habilitado=True,
                        classe=_exigir_texto(imp_num["classe"], "imputacao.numerica.classe"),
                        parametros=_exigir_mapa_escalares(
                            imp_num["parametros"],
                            "imputacao.numerica.parametros",
                        ),
                    ),
                    categorica=ConfiguracaoTransformacaoClasse(
                        habilitado=_exigir_booleano(
                            imp_cat["habilitado"],
                            "imputacao.categorica.habilitado",
                        ),
                        classe=_exigir_texto(imp_cat["classe"], "imputacao.categorica.classe"),
                        parametros=_exigir_mapa_escalares(
                            imp_cat["parametros"],
                            "imputacao.categorica.parametros",
                        ),
                    ),
                ),
                extremos=ConfiguracaoExtremos(
                    habilitado=_exigir_booleano(ext["habilitado"], "extremos.habilitado"),
                    metodo=cast(Literal["quantis", "iqr", "limites_fixos"], metodo_ext),
                    acao="clipping",
                    parametros=_exigir_mapa_floats(ext["parametros"], "extremos.parametros"),
                ),
                distribuicao=dist,
                codificacao=ConfiguracaoCodificacao(
                    habilitado=_exigir_booleano(cod_mapa["habilitado"], "codificacao.habilitado"),
                    classe=_exigir_texto(cod_mapa["classe"], "codificacao.classe"),
                    parametros=_exigir_mapa_escalares(
                        cod_mapa["parametros"],
                        "codificacao.parametros",
                    ),
                    colunas=_exigir_lista_textos(cod_mapa["colunas"], "codificacao.colunas"),
                ),
                selecao=sel,
                escalonamento=esc,
                ordem=ordem,
            ),
            comparacao=ConfiguracaoComparacaoEscalonadores(
                habilitado=_exigir_booleano(comp["habilitado"], "comparacao.habilitado"),
                escalonadores=tuple(escalonadores_validados),
            ),
        )

    def _analisar_classe_transformacao(
        self,
        valor: object,
        contexto: str,
    ) -> ConfiguracaoTransformacaoClasse:
        mapa = _exigir_mapa(valor, contexto)
        _validar_chaves(
            mapa,
            frozenset({"habilitado", "classe", "parametros"}),
            frozenset(),
            contexto,
        )
        return ConfiguracaoTransformacaoClasse(
            habilitado=_exigir_booleano(mapa["habilitado"], f"{contexto}.habilitado"),
            classe=_exigir_texto(mapa["classe"], f"{contexto}.classe"),
            parametros=_exigir_mapa_escalares(mapa["parametros"], f"{contexto}.parametros"),
        )

    def _analisar_expressoes_v15(self, valor: object, contexto: str) -> ExpressoesPorMotor:
        mapa = _exigir_mapa(valor, contexto)
        _validar_chaves(mapa, frozenset({"pandas", "polars"}), frozenset(), contexto)
        return ExpressoesPorMotor(
            pandas=_exigir_lista_textos(mapa["pandas"], f"{contexto}.pandas", permitir_vazia=False),
            polars=_exigir_lista_textos(mapa["polars"], f"{contexto}.polars", permitir_vazia=False),
        )

    def _analisar_parametros_modelos(
        self,
        valor: object,
        contexto: str,
    ) -> dict[AlgoritmoAgrupamento, dict[str, int | float | str | bool]]:
        mapa = _exigir_mapa(valor, contexto)
        _validar_chaves(mapa, _ALGORITMOS_VALIDOS, frozenset(), contexto)
        resultado: dict[AlgoritmoAgrupamento, dict[str, int | float | str | bool]] = {}
        for chave, bruto in mapa.items():
            alg = cast(AlgoritmoAgrupamento, chave)
            resultado[alg] = _exigir_mapa_escalares(bruto, f"{contexto}.{chave}")
        return resultado

    def _validar_consistencia_cruzada(
        self,
        processamento: ConfiguracaoProcessamento,
        atributos: ConfiguracaoAtributos,
    ) -> None:
        derivados_habilitados: set[str] = set()
        if atributos.criacao_habilitada:
            derivados_habilitados.update(
                item.nome for item in atributos.atributos_criacao if item.habilitado
            )
        if atributos.transformacao_habilitada:
            derivados_habilitados.update(
                item.saida for item in atributos.transformacoes if item.habilitado
            )

        todos_derivados: set[str] = {item.nome for item in atributos.atributos_criacao} | {
            item.saida for item in atributos.transformacoes
        }
        for coluna in processamento.pre_processamento.atributos.incluir:
            if coluna in todos_derivados and coluna not in derivados_habilitados:
                raise ErroConfiguracao(
                    f"Atributo '{coluna}' selecionado em processamento.yaml está desabilitado "
                    "em atributos.yaml."
                )

