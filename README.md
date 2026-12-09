# Código dos experimentos GRPO

- `minimal_grpo/`: Experimento 1, com Qwen2.5-0.5B e métricas automáticas.
- `RLLLMF-GRPO/`: otimismo, concisão e fala infantil, incluindo aprendizado supervisionado.
- `RLLLMF-GRPO-QUALITY/`: qualidade explícita, registros científicos e avaliação cruzada.
- `avaliacao_cruzada/`: avaliação comum dos dois experimentos e reconstrução da tabela final.

As pastas originais foram preservadas. Incluímos código, rubricas, entradas preparadas,
configurações salvas e o CSV de respostas do Experimento 1. As versões dos projetos
são independentes e devem ser executadas a partir da respectiva pasta.

Credenciais, ambientes Python, caches e pesos dos modelos não acompanham o pacote.
A quarta pasta inclui as respostas e notas finais necessárias para reconstruir a
tabela sem novas chamadas ao Haiku. Para executar os treinos, configure `.config` a partir de
`.config.example`, disponibilize os checkpoints necessários e ajuste os caminhos
locais indicados nas configurações. Os registros históricos preservam seus caminhos
originais. As instruções detalhadas estão nos READMEs de cada projeto.
