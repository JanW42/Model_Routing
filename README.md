# Prompt-Schwierigkeit beim Model Routing

## Datensatz

Der Trainingssplit enthält 99.757 ChatGPT-Prompts und Bewertungsspalten für zehn Sprachmodelle. Gültige Bewertungen reichen von 1 (trivial) bis 7 (extrem anspruchsvoll). Zusätzlich enthält der Datensatz den kontinuierlichen Schwierigkeitswert `difficulty`.

Die Abbildungen zeigen die Verteilung dieses Schwierigkeitswerts und die Spearman-Rangkorrelationen zwischen den Modellbewertungen.

![Histogramm des kontinuierlichen Schwierigkeitswerts](src/difficulty_histogram.png)

![Spearman-Rangkorrelationen der zehn Modellbewertungen](src/model_rating_correlation.png)

agentlans (2025) · [Datensatz auf Hugging Face](https://huggingface.co/datasets/agentlans/prompt-difficulty-model-ratings) · [Bewertungsvorlage](https://huggingface.co/datasets/agentlans/prompt-difficulty-model-ratings/blob/ad95f7d66dd0dfa2d410615fe5a47454cd117bd3/README.md#L83) · CC BY 4.0

## Distribution Shift

Die Analyse vergleicht die Qwen3-8B-Labels mit den neuen Qwen3.8-27B-Labels aus dem Data Annotation Server für alle **99.757 Prompts**. Tabellen, Berechnungen und Grafiken stehen im [Data-Analysis-Notebook](4.%20Data%20Analysis.ipynb).

**Stufe 1 steigt von 0,14 % auf 14,52 %.** Auch die Stufen 5–7 werden zusammen häufiger vergeben, ihr Anteil steigt von 2,45 % auf 12,09 %. Die Anteile der Stufen 2 und 4 sinken um jeweils rund 13 Prozentpunkte. Der Mittelwert verändert sich von 3,158 auf 3,109, während die totale Variationsdistanz zwischen den beiden Labelverteilungen 26,01 % beträgt. Pro Prompt fällt die neue Bewertung in 32,90 % der Fälle niedriger aus, bleibt in 34,49 % gleich und fällt in 32,61 % höher aus.

![Histogramm und Gauß-Kerndichten der alten und neuen Labels](src/label_distribution_shift.png)

Das Histogramm verwendet 49 Klassen. Die sieben ganzzahligen Labelstufen belegen jeweils eine Klasse. Die Gauß-Kerndichten glätten beide Verteilungen mit derselben Bandbreite von 0,45 Labelstufen. Sie veranschaulichen die Prompt-Schwierigkeit als kontinuierliche Größe. Werte bei 2,5 oder 3,5 ergeben sich aus der Glättung. Wie sich die Schwierigkeit innerhalb einer Labelstufe tatsächlich verteilt, lässt sich aus den ordinalen Bewertungen allein nicht ableiten.

## Rangkorrelation der neuen Labels

Die Spearman-Rangkorrelationen zwischen Qwen3.8-27B und den zehn bisherigen Modellen liegen zwischen **0,078 und 0,221**. Am höchsten liegt Gemma 3 12B IT (ρ = 0,221), gefolgt von Qwen3-8B (ρ = 0,214). Damit stimmen die Rangfolgen der Prompts nach Schwierigkeit nur schwach überein. Für jede Korrelation zählen die Prompts, für die beide Modelle eine gültige Bewertung von 1 bis 7 haben.

![Spearman-Rangkorrelationen der neuen Labels mit den zehn bisherigen Modellen](src/new_label_correlations.png)
