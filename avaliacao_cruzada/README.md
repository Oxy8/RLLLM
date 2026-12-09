# Avaliação cruzada dos dois experimentos

Compara os modelos originais, simples e eruditos nas mesmas 100 perguntas.
Inclui o código final, respostas, métricas automáticas e julgamentos concluídos.

Para reconstruir a tabela, nesta pasta, com Python 3.11 ou superior:

```bash
python3 evaluations/build_comparison_table.py
```

Esse comando usa os resultados salvos, sem GPU, dependências externas ou chamadas
pagas. Os arquivos ficam em `runs/cross-experiment-01/`: `comparison-paper.tex`
reproduz as células da tabela do artigo, incluindo a métrica de erudição;
`comparison.csv`, `comparison.md` e `comparison.summary.json` contêm os resultados;
`paired-results.csv` contém os resultados por pergunta.

A pipeline completa de geração, métricas e Haiku está em
`evaluations/run_cross_evaluation.py`; sua documentação está em
`evaluations/CROSS_EXPERIMENT.md`. Para refazer essas etapas, são necessários os
checkpoints, as dependências e uma chave do Haiku. Ajuste os caminhos locais da
configuração e prepare uma nova saída; o registro fornecido preserva a execução original.
