# Prompt-Schwierigkeit beim Model Routing

## Datensatz

Der Trainingssplit enthält 99.757 ChatGPT-Prompts und Bewertungsspalten für zehn Sprachmodelle. Gültige Bewertungen reichen von 1 (trivial) bis 7 (extrem anspruchsvoll). Zusätzlich enthält der Datensatz den kontinuierlichen Schwierigkeitswert `difficulty`.

Die Abbildungen zeigen die Verteilung dieses Schwierigkeitswerts und die Spearman-Rangkorrelationen zwischen den Modellbewertungen.

![Histogramm des kontinuierlichen Schwierigkeitswerts](src/difficulty_histogram.png)

![Spearman-Rangkorrelationen der zehn Modellbewertungen](src/model_rating_correlation.png)

agentlans (2025) · [Datensatz auf Hugging Face](https://huggingface.co/datasets/agentlans/prompt-difficulty-model-ratings) · [Bewertungsvorlage](https://huggingface.co/datasets/agentlans/prompt-difficulty-model-ratings/blob/ad95f7d66dd0dfa2d410615fe5a47454cd117bd3/README.md#L83) · CC BY 4.0

## Distribution Shift

Die Analyse vergleicht die ursprünglichen Qwen3-8B-Labels mit den neuen Labels von Qwen3.8-27B und Gemma 4 31B IT für dieselben **99.757 Prompts**. Beide Annotationsläufe verwendeten denselben Systemprompt. Tabellen und Berechnungen stehen im [Data-Analysis-Notebook](4.%20Data%20Analysis.ipynb).

**Gemma 4 31B IT vergibt für 77,40 % der Prompts Stufe 1 oder 2**, gegenüber 20,54 % bei Qwen3-8B und 21,73 % bei Qwen3.8-27B. Stufe 2 allein macht bei Gemma 55,32 % aus. Gemma bewertet 76,12 % der Prompts niedriger als Qwen3-8B. Der Mittelwert sinkt von 3,158 auf 2,111, die totale Variationsdistanz beträgt 57,97 %.

**Qwen3.8-27B vergibt Stufe 1 und die Stufen 5–7 häufiger als Qwen3-8B.** Stufe 1 steigt von 0,14 % auf 14,52 %. Die Anteile der Stufen 2 und 4 sinken jeweils um rund 13 Prozentpunkte. Der Mittelwert sinkt leicht auf 3,109, die totale Variationsdistanz beträgt 26,01 %. Pro Prompt fällt die Bewertung in 32,90 % der Fälle niedriger aus, bleibt in 34,49 % gleich und fällt in 32,61 % höher aus.

![Histogramm und Gauß-Kerndichten der alten und neuen Labels](src/label_distribution_shift.png)

Das Histogramm zeigt Qwen3-8B in Dunkelgrau, Qwen3.8-27B in Lila und Gemma 4 31B IT in Blau. Von 49 Klassen sind die sieben ganzzahligen Labelstufen belegt. Die Gauß-Kerndichten glätten alle drei Verteilungen mit derselben Bandbreite von 0,45 Labelstufen. Sie veranschaulichen die Prompt-Schwierigkeit als kontinuierliche Größe. Werte bei 2,5 oder 3,5 ergeben sich aus der Glättung. Wie sich die Schwierigkeit innerhalb einer Labelstufe tatsächlich verteilt, lässt sich aus den ordinalen Bewertungen allein nicht ableiten.

## Rangkorrelation der neuen Labels

Die Spearman-Rangkorrelationen zwischen Qwen3.8-27B und den zehn bisherigen Modellen liegen zwischen **0,078 und 0,221**. Am höchsten liegt Gemma 3 12B IT (ρ = 0,221), gefolgt von Qwen3-8B (ρ = 0,214). Damit stimmen die Rangfolgen der Prompts nach Schwierigkeit nur schwach überein. Für jede Korrelation zählen die Prompts, für die beide Modelle eine gültige Bewertung von 1 bis 7 haben.

![Spearman-Rangkorrelationen der neuen Labels mit den zehn bisherigen Modellen](src/new_label_correlations.png)

Die **beiden neuen Modelle** stimmen in der Rangfolge der Prompts nur schwach überein (ρ = **0,253**). Gemma 4 31B IT liegt am nächsten an Falcon H1 7B Instruct (ρ = 0,389) und an der Qwen3-8B-Baseline (ρ = 0,382). Qwen3.8-27B liegt bei ρ = 0,214 gegenüber derselben Baseline. Gemma verschiebt die Labelhäufigkeiten also stärker und erhält zugleich mehr von der ursprünglichen Rangfolge.

![Spearman-Korrelationsmatrix der zwölf Modelle](src/label_correlation_matrix.png)
