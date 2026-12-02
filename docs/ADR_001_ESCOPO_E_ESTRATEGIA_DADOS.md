# ADR-001: Escopo do Problema, Estratégia de Dados (Sintético vs. Real) e Arquitetura de Motores

- **Status:** Aceito (Etapa 01 — Definição do problema)
- **Data:** 2026-12-01
- **Projeto:** P04 — YouTube Engagement Clustering (V1.5)

---

## 1. Contexto

O projeto P04 visa construir uma arquitetura de engenharia e ciência de dados reprodutível e educacional para agrupamento não supervisionado de vídeos de tecnologia em PT-BR por alcance e engajamento. Para iniciar o ciclo SENAI de forma segura, governada e aderente às políticas de conformidade, é necessário formalizar decisões sobre:

1. Escopo da unidade de análise e critérios de inclusão/exclusão;
2. Estratégia de dados sintéticos versus dados reais da YouTube Data API;
3. Política de armazenamento (RustFS Medallion sem persistência local de dados);
4. Arquitetura configurável de motores (Pandas/Polars e Scikit-learn/PyCaret) e de atributos (V1.5).

---

## 2. Decisões Arquiteturais

### D1. Unidade de Análise e Exclusão Conservadora
- A unidade de análise é **vídeo por snapshot de coleta**, identificada por `(video_id, collected_at)`.
- *Lives* e *Shorts* serão excluídos **apenas** quando houver metadado/classificação confiável indicando esse tipo de conteúdo. **Não** será usada heurística baseada unicamente na duração do vídeo para inferir Shorts.

### D2. Dados Sintéticos por Padrão e Bloqueio Preventivo da API Real
- **Decisão:** Utilizar exclusivamente dados sintéticos (`source=synthetic`) como fonte padrão em todas as etapas iniciais de desenvolvimento, testes e experimentação.
- **Condição para dados reais (`source=youtube_api`):** A coleta, retenção e derivação de atributos a partir da API real do YouTube somente serão habilitadas após validação formal de:
  - Termos de Serviço e Políticas de Desenvolvedor do YouTube;
  - Permissões/escopos e quotas de API;
  - Prazos de retenção de dados brutos (camada Bronze) e regras para dados derivados (camadas Silver/Gold).
- **Isolamento obrigatório:** Dados sintéticos e dados reais nunca serão misturados em datasets, features, modelos ou relatórios; o particionamento no RustFS separa explicitamente `source=synthetic` de eventual `source=youtube_api`.

### D3. Arquitetura Medallion no RustFS e Zero Persistência Local de Dados
- Toda persistência de dados de aplicação ocorrerá nos seis buckets previstos no RustFS: `bronze` (JSON bruto), `silver` (Parquet normalizado, integrado, features, datasets e rejeitados), `gold` (Parquet de clusters, perfis, centroides, ruído, projeções, avaliação, comparação e seleção), `mlflow-artifacts` (modelos e artefatos geridos pelo MLflow), `monitoring` e `governance`.
- Nenhum dataset, modelo ou relatório de dados será persistido no sistema de arquivos local do repositório. Apenas código, documentação, configurações YAML e volumes autorizados de infraestrutura Docker permanecem no disco do host.
- Os novos buckets específicos do P04 (`bronze`, `silver`, `gold`, `mlflow-artifacts`, `monitoring`, `governance`) **não** serão criados na Etapa 01; sua criação e validação ocorrerão na etapa autorizada (Etapa 02), preservando os buckets já existentes no RustFS (`mlflow-bucket`, `youtube-comentarios`).

### D4. Motores Independentes, Pré-processamento Configurável e Expressões V1.5
- A seleção de motores é governada exclusivamente por `config/motores.yaml` (`pandas | polars` e `sklearn | pycaret`), sem substituição silenciosa (*fallback*).
- O pré-processamento (`config/processamento.yaml`) separa rigidamente limpeza determinística (Etapa 03) de transformações aprendidas (Etapa 05), prevenindo *data leakage* e evitando pré-processamento duplicado no PyCaret.
- A engenharia de atributos (`config/atributos.yaml`) adota o contrato **V1.5**: listas ordenadas de uma ou mais expressões Python restritas por motor (`expressoes.pandas` e `expressoes.polars`) com encadeamento via variável intermediária `valor`, interpretadas por AST restrita (`ast.parse(mode="eval")`) na Etapa 04 — com proibição absoluta de `eval()` e `exec()`.
- A redução dimensional permanece independente e opcional em `config/atributos.yaml` (`reducao_dimensional`), com distinção explícita entre `finalidade: treinamento` (Etapa 05, após pré-processamento e antes do agrupador) e `finalidade: visualizacao` (projeção isolada).

### D5. Sem Implementação Antecipada na Etapa 01
- Na Etapa 01 não é criado código de pipeline em `src/`, não são instaladas dependências prematuras no `.venv` e não são modificados containers/buckets do `docker-compose.yaml`.
- Pendências identificadas na inspeção inicial da infraestrutura (em especial o container `mlflow-server` reiniciando por incompatibilidade da flag `--allowed-hosts` com `ghcr.io/mlflow/mlflow:v2.16.0`, ausência de `.env.example` e criação futura dos buckets P04) ficam registradas para correção nas etapas autorizadas correspondentes.

---

## 3. Consequências

### Positivas
- Elimina risco jurídico/compliance durante o desenvolvimento educacional ao adotar dados sintéticos por padrão.
- Garante reprodutibilidade, rastreabilidade e separação clara de responsabilidades desde o início do projeto.
- Evita retrabalho e vazamento de escopo entre etapas SENAI.

### Riscos e Mitigações
- **Risco:** Dados sintéticos podem simplificar em excesso correlações e ruídos reais do YouTube.
  - **Mitigação:** Projetar na Etapa 02 um gerador sintético com distribuições assimétricas realistas (cauda longa), múltiplos perfis de canais/vídeos, nulos e registros inválidos controlados para exercitar toda a validação de qualidade.
- **Risco:** Incompatibilidade do container `mlflow-server` atual (`--allowed-hosts` em `v2.16.0`) e eventual incompatibilidade de `pycaret` com Python 3.12+.
  - **Mitigação:** Corrigir o comando/versão do `mlflow-server` na etapa de infraestrutura/MLflow autorizada e validar a matriz de dependências (`pandas`, `polars`, `scikit-learn`, `pycaret`) com `pip check` e smoke tests reais antes de declarar suporte ativo.

