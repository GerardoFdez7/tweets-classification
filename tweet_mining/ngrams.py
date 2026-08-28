"""N-gramas por clase: frecuencias, probabilidades y términos discriminantes."""

from __future__ import annotations

import math
import numbers
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .data import CLASS_COLORS, CLASS_LABELS, CLASS_SLUGS, split_by_class

NGRAM_NAMES = {1: "unigramas", 2: "bigramas", 3: "trigramas"}
LAPLACE_ALPHA = 1.0
MIN_COUNT_DISCRIMINANT = 15


def count_ngrams(texts: pd.Series, size: int) -> Counter:
    counter: Counter = Counter()
    for text in texts:
        tokens = text.split()
        counter.update(tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1))
    return counter


def ngram_frequencies(texts: pd.Series, size: int) -> pd.DataFrame:
    """Frecuencia, probabilidad relativa y, para n > 1, probabilidad condicional del n-grama.

    La probabilidad condicional es la estimación de máxima verosimilitud
    P(w_n | w_1..w_n-1) = C(w_1..w_n) / C(w_1..w_n-1) descrita por Jurafsky y Martin.
    """
    counts = count_ngrams(texts, size)
    total = sum(counts.values())
    contexts = count_ngrams(texts, size - 1) if size > 1 else None

    rows = []
    for ngram, frequency in counts.items():
        row = {
            "termino": " ".join(ngram),
            "frecuencia": frequency,
            "probabilidad": frequency / total if total else 0.0,
        }
        if contexts is not None:
            context = ngram[:-1]
            row["contexto"] = " ".join(context)
            row["probabilidad_condicional"] = frequency / contexts[context]
        rows.append(row)

    table = pd.DataFrame(rows)
    return table.sort_values(["frecuencia", "termino"], ascending=[False, True]).reset_index(drop=True)


def discriminative_terms(
    data: pd.DataFrame, size: int = 1, min_count: int = MIN_COUNT_DISCRIMINANT
) -> pd.DataFrame:
    """Ordena los n-gramas por su log-odds suavizado entre las dos clases.

    Un valor positivo indica que el término es más propio de los tweets de desastre real.
    """
    by_class = {target: count_ngrams(texts, size) for target, texts in split_by_class(data).items()}
    totals = {target: sum(counts.values()) for target, counts in by_class.items()}
    vocabulary = set(by_class[0]) | set(by_class[1])
    denominator = {
        target: totals[target] + LAPLACE_ALPHA * len(vocabulary) for target in (0, 1)
    }

    rows = []
    for ngram in vocabulary:
        count_no, count_yes = by_class[0][ngram], by_class[1][ngram]
        if count_no + count_yes < min_count:
            continue
        probability_no = (count_no + LAPLACE_ALPHA) / denominator[0]
        probability_yes = (count_yes + LAPLACE_ALPHA) / denominator[1]
        rows.append(
            {
                "termino": " ".join(ngram),
                "frecuencia_no_desastre": count_no,
                "frecuencia_desastre_real": count_yes,
                "probabilidad_no_desastre": probability_no,
                "probabilidad_desastre_real": probability_yes,
                "log_odds": math.log(probability_yes / probability_no),
            }
        )
    return pd.DataFrame(rows).sort_values("log_odds", ascending=False).reset_index(drop=True)


def shared_terms(data: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Unigramas frecuentes en ambas clases, con su reparto entre ellas."""
    tables = {
        target: ngram_frequencies(texts, 1).head(top_n).set_index("termino")
        for target, texts in split_by_class(data).items()
    }
    common = tables[0].index.intersection(tables[1].index)

    rows = []
    for term in common:
        frequency_no = int(tables[0].loc[term, "frecuencia"])
        frequency_yes = int(tables[1].loc[term, "frecuencia"])
        rows.append(
            {
                "termino": term,
                "frecuencia_no_desastre": frequency_no,
                "frecuencia_desastre_real": frequency_yes,
                "frecuencia_total": frequency_no + frequency_yes,
                "proporcion_desastre_real": frequency_yes / (frequency_no + frequency_yes),
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values("frecuencia_total", ascending=False).reset_index(drop=True)


def plot_ngram_comparison(
    tables: dict[int, pd.DataFrame], size: int, top_n: int, output_path: Path
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)
    for axis, target in zip(axes, (0, 1)):
        table = tables[target].head(top_n).sort_values("frecuencia")
        axis.barh(table["termino"], table["frecuencia"], color=CLASS_COLORS[target])
        axis.set_title(CLASS_LABELS[target])
        axis.set_xlabel("Frecuencia")
    figure.suptitle(f"{NGRAM_NAMES[size].capitalize()} más frecuentes por clase")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_discriminative_terms(terms: pd.DataFrame, top_n: int, output_path: Path) -> None:
    selection = pd.concat([terms.head(top_n), terms.tail(top_n)]).sort_values("log_odds")
    colors = [CLASS_COLORS[1] if value > 0 else CLASS_COLORS[0] for value in selection["log_odds"]]

    figure, axis = plt.subplots(figsize=(9, 10), constrained_layout=True)
    axis.barh(selection["termino"], selection["log_odds"], color=colors)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("log-odds  (> 0: desastre real   < 0: no desastre)")
    axis.set_title("Unigramas más discriminantes entre las dos clases")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def build_ngram_artifacts(data: pd.DataFrame, output: Path, top_n: int) -> None:
    """Exporta tablas y gráficas de n-gramas y redacta las conclusiones del ejercicio 4."""
    frequency_tables: dict[int, dict[int, pd.DataFrame]] = {}
    for size, name in NGRAM_NAMES.items():
        frequency_tables[size] = {}
        for target, texts in split_by_class(data).items():
            table = ngram_frequencies(texts, size)
            table.head(top_n).to_csv(
                output / f"{name}_{CLASS_SLUGS[target]}.csv", index=False, encoding="utf-8"
            )
            frequency_tables[size][target] = table
        plot_ngram_comparison(frequency_tables[size], size, top_n, output / f"frecuencias_{name}.png")

    terms = discriminative_terms(data, size=1)
    terms.to_csv(output / "terminos_discriminantes.csv", index=False, encoding="utf-8")
    plot_discriminative_terms(terms, top_n, output / "terminos_discriminantes.png")

    shared = shared_terms(data, top_n)
    shared.to_csv(output / "terminos_compartidos.csv", index=False, encoding="utf-8")

    notes = _ngram_notes(data, frequency_tables, terms, shared, top_n)
    (output / "ngramas.md").write_text(notes, encoding="utf-8")


def _format_cell(value: object) -> str:
    if isinstance(value, numbers.Integral):
        return f"{value:,}"
    if isinstance(value, numbers.Real):
        return f"{value:.4f}"
    return str(value)


def markdown_table(frame: pd.DataFrame, columns: dict[str, str], rows: int) -> str:
    """Renderiza una tabla en Markdown alineando a la derecha las columnas numéricas."""
    header = "| " + " | ".join(columns.values()) + " |"
    separator = "| " + " | ".join(
        "---:" if pd.api.types.is_numeric_dtype(frame[key]) else "---" for key in columns
    ) + " |"
    lines = [header, separator]
    for _, row in frame.head(rows).iterrows():
        lines.append("| " + " | ".join(_format_cell(row[key]) for key in columns) + " |")
    return "\n".join(lines)


def _ngram_notes(
    data: pd.DataFrame,
    frequency_tables: dict[int, dict[int, pd.DataFrame]],
    terms: pd.DataFrame,
    shared: pd.DataFrame,
    top_n: int,
) -> str:
    top_word = {target: frequency_tables[1][target].iloc[0] for target in (0, 1)}
    unique_bigrams = {target: len(frequency_tables[2][target]) for target in (0, 1)}
    unique_trigrams = {target: len(frequency_tables[3][target]) for target in (0, 1)}
    hapax_trigrams = {
        target: (frequency_tables[3][target]["frecuencia"] == 1).mean() * 100 for target in (0, 1)
    }

    frequency_columns = {"termino": "Término", "frecuencia": "Frecuencia", "probabilidad": "Probabilidad"}
    discriminant_columns = {
        "termino": "Término",
        "frecuencia_desastre_real": "Frec. desastre",
        "frecuencia_no_desastre": "Frec. no desastre",
        "log_odds": "log-odds",
    }
    shared_columns = {
        "termino": "Término",
        "frecuencia_no_desastre": "Frec. no desastre",
        "frecuencia_desastre_real": "Frec. desastre",
        "proporcion_desastre_real": "Proporción de la clase 1",
    }

    return f"""# N-gramas, frecuencias y probabilidades

Los n-gramas se construyen sobre `clean_text`, es decir después de la normalización descrita en `preprocesamiento.md`. Para cada clase se cuentan las secuencias de 1, 2 y 3 tokens contiguos y se reportan:

- **Frecuencia**: apariciones del n-grama dentro de la clase.
- **Probabilidad**: frecuencia dividida entre el total de n-gramas de esa clase.
- **Probabilidad condicional** (solo para n > 1): P(w_n | w_1..w_n-1) = C(w_1..w_n) / C(w_1..w_n-1), la estimación de máxima verosimilitud de un modelo de n-gramas.

El conteo se implementa en `tweet_mining/ngrams.py` con `collections.Counter` sobre los mismos textos normalizados que alimentan al vectorizador del modelo. El vectorizador aplica después su propio recorte de vocabulario (`min_df`), así que estas tablas describen el corpus completo y no la matriz final de características.

## Palabra más repetida en cada categoría

| Clase | Palabra | Frecuencia | Probabilidad |
| --- | --- | ---: | ---: |
| {CLASS_LABELS[0]} | {top_word[0]['termino']} | {int(top_word[0]['frecuencia']):,} | {top_word[0]['probabilidad']:.4f} |
| {CLASS_LABELS[1]} | {top_word[1]['termino']} | {int(top_word[1]['frecuencia']):,} | {top_word[1]['probabilidad']:.4f} |

### Unigramas más frecuentes — {CLASS_LABELS[0]}

{markdown_table(frequency_tables[1][0], frequency_columns, 10)}

### Unigramas más frecuentes — {CLASS_LABELS[1]}

{markdown_table(frequency_tables[1][1], frequency_columns, 10)}

Las tablas completas están en `unigramas_*.csv`, `bigramas_*.csv` y `trigramas_*.csv`; la comparación visual, en `frecuencias_unigramas.png`, `frecuencias_bigramas.png` y `frecuencias_trigramas.png`.

## ¿Qué palabras sirven para clasificar?

La frecuencia por sí sola no basta, porque los términos más comunes aparecen en ambas clases. Para medir el poder discriminante se calcula el **log-odds** de cada unigrama con suavizado de Laplace (alfa = {LAPLACE_ALPHA:.0f}), restringido a términos con al menos {MIN_COUNT_DISCRIMINANT} apariciones totales:

log-odds(w) = log( P(w | desastre real) / P(w | no desastre) )

Un valor positivo señala vocabulario propio de desastres reales y uno negativo, del resto. El ranking completo está en `terminos_discriminantes.csv` y los extremos, en `terminos_discriminantes.png`.

### Términos más asociados a un desastre real

{markdown_table(terms, discriminant_columns, 15)}

### Términos más asociados a un tweet que no describe un desastre

{markdown_table(terms.tail(15).iloc[::-1], discriminant_columns, 15)}

El primer grupo nombra eventos concretos y el vocabulario de la cobertura informativa; el segundo corresponde al lenguaje coloquial de la plataforma y a usos figurados. Ese contraste es justamente el que explota el vectorizador TF-IDF del modelo.

## Palabras presentes en todas las categorías

De los {top_n} unigramas más frecuentes de cada clase, **{len(shared)}** aparecen en ambas listas. Su reparto se acerca a la proporción global de clases, por lo que aportan poco a la decisión:

{markdown_table(shared, shared_columns, 12)}

El componente IDF de TF-IDF reduce automáticamente el peso de estos términos, de modo que no hace falta ampliar la lista de stopwords a mano.

## ¿Vale la pena explorar bigramas o trigramas?

Sí para los bigramas, con reservas para los trigramas.

Los bigramas recuperan contexto que el unigrama pierde y permiten separar usos literales de figurados de una misma palabra. Se observaron {unique_bigrams[1]:,} bigramas distintos en la clase de desastre real y {unique_bigrams[0]:,} en la otra, con suficientes repeticiones para estimar probabilidades condicionales estables.

Los trigramas son mucho más dispersos: {hapax_trigrams[1]:.0f} % de los trigramas de la clase de desastre real y {hapax_trigrams[0]:.0f} % de los de la otra aparecen una sola vez ({unique_trigrams[1]:,} y {unique_trigrams[0]:,} trigramas distintos, sobre {len(data):,} tweets). Con esa dispersión sus probabilidades no se estiman de forma confiable y añadirlos al modelo multiplica las columnas sin aportar señal. Por eso el vectorizador usa `ngram_range=(1, 2)` y los trigramas quedan como material descriptivo.
"""
