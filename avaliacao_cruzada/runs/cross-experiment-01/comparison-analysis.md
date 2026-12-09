# Comparação entre os experimentos

Médias nas mesmas 100 perguntas por modelo. S = estilo; Q = cumprimento da tarefa, ambos avaliados pelo Haiku entre 0 e 1. FRE = legibilidade de Flesch; Erud. = métrica automática de erudição do Experimento 1; Fid. = similaridade semântica com a referência. Todas as linhas têm 100 respostas avaliadas pelos dois protocolos.

| Objetivo | Exp. | Modelo | FRE | Erud. | Fid. | S | Q |
|---|---:|---|---:|---:|---:|---:|---:|
| Simplicidade | 1 | Qwen original | 47,50 | -0,041 | 0,643 | 0,579 | 0,314 |
| Simplicidade | 1 | Qwen simples | 78,48 | -0,273 | 0,489 | 0,158 | 0,029 |
| Simplicidade | 2 | LFM original | 22,00 | -0,013 | 0,688 | 0,606 | 0,882 |
| Simplicidade | 2 | LFM simples | 50,61 | -0,036 | 0,690 | 0,897 | 0,856 |
| Erudição | 1 | Qwen original | 47,50 | -0,041 | 0,643 | 0,414 | 0,287 |
| Erudição | 1 | Qwen erudito | 31,03 | 0,071 | 0,569 | 0,171 | 0,050 |
| Erudição | 2 | LFM original | 22,00 | -0,013 | 0,688 | 0,761 | 0,883 |
| Erudição | 2 | LFM erudito | 14,92 | -0,017 | 0,683 | 0,896 | 0,890 |

No Experimento 1, os dois treinos deslocam os indicadores automáticos na direção desejada: o FRE aumenta na simplicidade e a métrica de erudição aumenta no registro erudito. Esses ganhos, porém, não se transferem para a avaliação do Haiku: a nota de estilo cai em 97 dos 100 pares de simplicidade e em 88 dos 100 de erudição. A queda também aparece na qualidade e na similaridade com a referência. Neste conjunto, melhorar os indicadores automáticos não foi suficiente para melhorar o estilo segundo a rubrica do juiz.

No Experimento 2, a simplicidade apresenta concordância entre maior FRE e maior nota de estilo, com melhora nesta última em 92 dos 100 pares. A similaridade com a referência permanece próxima da original, enquanto a qualidade média cai de 0,882 para 0,856. Na erudição, o Haiku aponta ganho de estilo em 71 dos 100 pares, com qualidade média próxima da original (0,883 para 0,890); o FRE diminui, mas a métrica automática de erudição praticamente não muda. Portanto, os dois protocolos não captam necessariamente as mesmas características do registro.

A avaliação comum mostra maior convergência entre estilo e preservação da tarefa no Experimento 2, em relação ao respectivo modelo original. Isso compara os dois conjuntos experimentais; não permite atribuir a diferença apenas à fonte de recompensa, pois modelos e condições de treino e geração também diferem. Os ganhos medidos pelo Haiku usam o mesmo avaliador e as mesmas rubricas do treino do Experimento 2, sem constituir uma validação independente.
