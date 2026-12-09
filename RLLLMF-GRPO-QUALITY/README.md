# Experimentos GRPO

Código do artigo sobre direcionamento de estilo em LLMs pequenos com GRPO,
usando métricas automáticas e Claude Haiku como fontes de recompensa.

O pacote [`codigo_experimentos.zip`](codigo_experimentos.zip) reúne os projetos:

- `minimal_grpo`: Experimento 1, com Qwen2.5-0.5B e métricas automáticas.
- `RLLLMF-GRPO`: otimismo, concisão e fala infantil, incluindo aprendizado supervisionado.
- `RLLLMF-GRPO-QUALITY`: qualidade explícita, simplicidade, erudição e avaliação cruzada.
- `avaliacao_cruzada`: código e resultados finais que unem os dois experimentos e reconstroem a tabela do artigo.

As pastas originais estão reunidas em [`codigo_experimentos/`](codigo_experimentos/),
com código, rubricas, entradas e configurações dos experimentos. Credenciais,
ambientes Python, caches e pesos dos modelos não estão no pacote.

As instruções completas deste projeto foram preservadas em
[`README-detalhado.md`](README-detalhado.md). A avaliação cruzada está descrita em
[`evaluations/CROSS_EXPERIMENT.md`](evaluations/CROSS_EXPERIMENT.md).
