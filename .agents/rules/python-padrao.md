---
trigger: always_on
description: python-padrao
---
# Python obrigatório
Antes de escrever ou revisar Python, leia integralmente `.agents/references/regras-python-originais.md` (fonte normativa, preservada). Python >=3.12, preferir 3.12 para compatibilidade; nomes próprios em português, módulos e pacotes exatamente duas palavras separadas por `_`, exceto nomes exigidos por ferramentas. Tipagem explícita, strict, sem Any direto ou indireto para contornar tipagem; validar fronteiras externas com tipos concretos, object e narrowing quando necessário. Sem wildcard imports ou sombreamento. Encapsulamento, properties quando justificadas, SOLID, composição, ABC, override e final conforme contrato; uma classe principal por arquivo como preferência. YAML para configuração variável; segredos por ambiente. Pandas vetorizado ou Polars nativo/lazy conforme benefício; loops legítimos em experimentos, não sobre linhas quando vetorizável. Priorizar biblioteca padrão, itertools, collections e iteradores conforme fonte. Pytest unitário, integração, contrato e parametrização; type checker strict e CI bloqueante. Usar padrões somente com justificativa. Não reduzir exigências para contornar dependências sem aprovação. Exceção pedagógica: implementação NumPy de K-Means explicitamente prevista, comparada com sklearn. Notebook também respeita regras aplicáveis.

Aplicar regra motores-processamento: APIs externas reais, sem renomear ou reinventar; seleção via YAML. K-Means NumPy manual somente laboratório didático separado.
