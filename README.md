# Prompt-Schwierigkeit beim Model Routing

## Datensatz

Der Trainingssplit enthält 99.757 ChatGPT-Prompts. Zehn Sprachmodelle bewerteten jeden Prompt auf einer ordinalen Skala von 1 (trivial) bis 7 (extrem anspruchsvoll). Zusätzlich enthält der Datensatz den kontinuierlichen Schwierigkeitswert `difficulty`.

Die Abbildungen zeigen die Verteilung dieses Schwierigkeitswerts und die Spearman-Rangkorrelationen zwischen den Modellbewertungen.

![Histogramm des kontinuierlichen Schwierigkeitswerts](src/difficulty_histogram.png)

![Spearman-Rangkorrelationen der zehn Modellbewertungen](src/model_rating_correlation.png)

agentlans (2025) · [Datensatz auf Hugging Face](https://huggingface.co/datasets/agentlans/prompt-difficulty-model-ratings) · [Bewertungsvorlage](https://huggingface.co/datasets/agentlans/prompt-difficulty-model-ratings/blob/ad95f7d66dd0dfa2d410615fe5a47454cd117bd3/README.md#L83) · CC BY 4.0

## Distribution Shift

Die Analyse ist in Arbeit. Verglichen werden die vorhandenen Qwen3-8B-Labels und die neuen Qwen3.8-27B-Labels für dieselben Prompts. So lässt sich prüfen, ob sich die Häufigkeit der Schwierigkeitsstufen bei der Neuannotation verschiebt.
