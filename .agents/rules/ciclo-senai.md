---
trigger: always_on
description: ciclo-senai
---
# Ciclo e controle humano
Executar exatamente uma etapa autorizada por vez. Ler docs/PLANO_ETAPAS.md, docs/estado_projeto.yaml e especificação da etapa. Não iniciar próxima etapa automaticamente, inclusive via agentes auxiliares ou comandos de execução contínua. Estados: PENDENTE, EM_EXECUCAO, BLOQUEADA, AGUARDANDO_APROVACAO, APROVADA. Somente autorização explícita na conversa permite marcar etapa anterior APROVADA e iniciar a seguinte (depois do gate Compose). Não inferir aprovação de silêncio. Registrar evidências, testes, riscos, decisões, entregáveis, critérios de aceitação, comandos e resultado real. Ao concluir, perguntar “Etapa NN concluída. Deseja avançar para a Etapa NN+1?”; etapa 10 pergunta se deseja iniciar novo ciclo. Se falhar, não avançar. Ao retomar, reconciliar estado com arquivos e evidências; nunca marcar conclusão só porque arquivo existe. Mudanças retroativas exigem revalidar etapas afetadas. Princípios: foco no problema, qualidade, experimentação, reprodutibilidade, colaboração, governança, automação e documentação.
