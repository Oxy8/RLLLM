# Common-question cross-evaluation

Exp. | Objetivo | Modelo | n auto | FRE | Fidelidade | Haiku S | Haiku Q
--- | --- | --- | --- | --- | --- | --- | ---
1 | Simplicidade | Qwen original | 100 | 47.499 | 0.643 | 0.579 | 0.314
1 | Simplicidade | Qwen simples | 100 | 78.476 | 0.489 | 0.158 | 0.029
2 | Simplicidade | LFM original | 100 | 22.003 | 0.688 | 0.606 | 0.882
2 | Simplicidade | LFM simples | 100 | 50.606 | 0.690 | 0.897 | 0.856
1 | Erudição | Qwen original | 100 | 47.499 | 0.643 | 0.414 | 0.287
1 | Erudição | Qwen erudito | 100 | 31.026 | 0.569 | 0.171 | 0.050
2 | Erudição | LFM original | 100 | 22.003 | 0.688 | 0.761 | 0.883
2 | Erudição | LFM erudito | 100 | 14.921 | 0.683 | 0.896 | 0.890

Haiku: all 100 questions per row. Automatic metrics: nonempty answers only, with coverage in `n auto`. S = style; Q = task quality.

Use changes from each model's original baseline. Models, training, and historical generation settings differ between experiments.
