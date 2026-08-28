"""Análisis exploratorio: descripción, cruces de variables, nubes de palabras e histogramas."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wordcloud import WordCloud

from .data import CLASS_COLORS, CLASS_LABELS, CLASS_SLUGS, REQUIRED_COLUMNS, split_by_class
from .ngrams import count_ngrams, markdown_table
from .preprocessing import surface_features

SURFACE_LABELS = {
    "tiene_url": "Contiene una URL",
    "tiene_emoji": "Contiene un emoji",
    "tiene_emoticon": "Contiene un emoticón",
    "tiene_mayusculas": "Contiene una palabra en mayúsculas sostenidas",
    "tiene_numero": "Contiene algún número",
    "menciona_911": "Menciona el 911",
}
LENGTH_LABELS = {
    "n_caracteres": "Caracteres",
    "n_palabras": "Palabras del texto original",
    "n_tokens_limpios": "Tokens tras la normalización",
    "n_hashtags": "Hashtags",
    "n_menciones": "Menciones",
}


def describe_dataset(data: pd.DataFrame) -> str:
    """Resume tamaño, estructura, calidad y balance de clases del CSV realmente cargado."""
    class_counts = data["target"].value_counts().reindex([0, 1], fill_value=0)
    missing = data.isna().sum()
    duplicate_texts = int(data.duplicated(subset="text").sum())
    conflicting = _conflicting_duplicates(data)

    return f"""# Descripción de los datos

El conjunto contiene **{len(data):,}** tweets y **{len(REQUIRED_COLUMNS)}** columnas de origen: un identificador técnico (`id`), una palabra clave opcional (`keyword`), la ubicación declarada (`location`), el texto del tweet (`text`) y la etiqueta binaria (`target`). A lo largo del análisis se agregan columnas derivadas —el texto normalizado y los puntajes de sentimiento—, que se exportan en `tweets_procesados.csv`.

| Clase | Significado | Tweets | Proporción |
| --- | --- | ---: | ---: |
| 0 | {CLASS_LABELS[0]} | {class_counts[0]:,} | {class_counts[0] / len(data):.1%} |
| 1 | {CLASS_LABELS[1]} | {class_counts[1]:,} | {class_counts[1] / len(data):.1%} |

El desbalance es moderado, así que no se aplica remuestreo. Se toman dos precauciones: las particiones son estratificadas y la métrica principal es el F1 de la clase positiva en lugar de la exactitud, que premiaría a un clasificador que respondiera siempre «no es un desastre».

## Calidad de los datos

| Campo | Valores faltantes | Porcentaje |
| --- | ---: | ---: |
| id | {missing['id']:,} | {missing['id'] / len(data):.1%} |
| keyword | {missing['keyword']:,} | {missing['keyword'] / len(data):.1%} |
| location | {missing['location']:,} | {missing['location'] / len(data):.1%} |
| text | {missing['text']:,} | {missing['text'] / len(data):.1%} |
| target | {missing['target']:,} | {missing['target'] / len(data):.1%} |

`text` y `target` están completos, que es lo que necesita el modelo. `location` es un campo libre escrito por cada usuario y falta en una fracción considerable de los registros, por lo que no se usa como predictor.

Hay **{duplicate_texts:,}** textos repetidos, de los cuales **{conflicting:,}** aparecen con etiquetas contradictorias. Los duplicados se conservan: un mensaje reenviado es una observación válida y eliminarlo alteraría la distribución de clases. Los casos contradictorios fijan un techo práctico de exactitud, porque ningún modelo puede acertar en ambas copias de un mismo texto.
"""


def _conflicting_duplicates(data: pd.DataFrame) -> int:
    labels_per_text = data.groupby("text")["target"].nunique()
    ambiguous = labels_per_text[labels_per_text > 1].index
    return int(data["text"].isin(ambiguous).sum())


def crossed_variables(data: pd.DataFrame, features: pd.DataFrame) -> str:
    """Cruza la etiqueta con longitud, marcas de formato, `keyword` y `location`."""
    joined = data.join(features)
    lengths = joined.groupby("target")[list(LENGTH_LABELS)].mean()
    flags = joined.groupby("target")[list(SURFACE_LABELS)].mean().mul(100)

    length_rows = "\n".join(
        f"| {label} | {lengths.loc[0, column]:.1f} | {lengths.loc[1, column]:.1f} |"
        for column, label in LENGTH_LABELS.items()
    )
    flag_rows = "\n".join(
        f"| {label} | {flags.loc[0, column]:.1f} % | {flags.loc[1, column]:.1f} % |"
        for column, label in SURFACE_LABELS.items()
    )

    keyword_rates = _keyword_rates(data)
    location_rows = _location_rows(data)
    keyword_columns = {
        "keyword": "Keyword",
        "tweets": "Tweets",
        "proporcion_desastre_real": "Proporción de desastre real",
    }

    return f"""# Análisis exploratorio

Todas las cifras de esta sección se recalculan a partir del CSV en cada ejecución. Las gráficas se guardan junto a este archivo.

## Longitud del mensaje frente a la etiqueta

| Medida (promedio) | {CLASS_LABELS[0]} | {CLASS_LABELS[1]} |
| --- | ---: | ---: |
{length_rows}

Los tweets de desastre real son algo más largos y conservan más tokens después de limpiar el texto. Es coherente con su contenido: nombran un lugar, un fenómeno y a menudo una cifra. La distribución completa está en `distribucion_longitudes.png`; el solapamiento es amplio, así que la longitud es una señal débil por sí sola y no se incluye como predictor.

## Marcas de formato frente a la etiqueta

| Marca | {CLASS_LABELS[0]} | {CLASS_LABELS[1]} |
| --- | ---: | ---: |
{flag_rows}

Este cruce guía el preprocesamiento. La presencia de una URL es la marca más desigual entre clases, porque los tweets de desastre real suelen enlazar una nota de prensa; aun así el enlace se elimina, ya que su valor informativo está en el dominio y no en el texto, y conservarlo llenaría el vocabulario de identificadores irrepetibles. Los emoticones aparecen en una fracción mínima de los tweets y los emojis no aparecen en absoluto, porque el archivo de origen se distribuye con sus caracteres no ASCII dañados (ver `preprocesamiento.md`). Ambas marcas se eliminan del texto que alimenta al clasificador; su aporte al análisis de sentimiento se discute en `sentimiento.md`. La mención del 911 es marginal, pero se conserva junto con el resto de números porque cuando aparece es muy informativa.

## `keyword` frente a la etiqueta

La columna `keyword` toma {data['keyword'].nunique():,} valores distintos y falta en {data['keyword'].isna().sum():,} registros. Es la variable categórica con mayor poder de separación: hay keywords que aparecen casi siempre en tweets de desastre real y otras que casi nunca lo hacen.

### Keywords con mayor proporción de desastres reales

{markdown_table(keyword_rates.head(10), keyword_columns, 10)}

### Keywords con menor proporción de desastres reales

{markdown_table(keyword_rates.tail(10).iloc[::-1], keyword_columns, 10)}

El contraste es informativo, pero no se usa `keyword` como predictor: es un término extraído del propio tweet, de modo que su contenido ya llega al modelo a través de `text`. Añadirla duplicaría la señal y dejaría sin cubrir los tweets donde falta. El detalle completo está en `keywords_por_clase.csv` y en `keywords_frecuentes.png`.

## `location` frente a la etiqueta

`location` es texto libre: {data['location'].nunique():,} valores distintos para {data['location'].notna().sum():,} registros con dato. Conviven países, ciudades, estados y cadenas que no son lugares. Sus valores más comunes son:

{location_rows}

Con esa dispersión, ausencia de normalización y {data['location'].isna().mean():.0%} de valores faltantes, la variable no se usa para modelar.
"""


def _keyword_rates(data: pd.DataFrame) -> pd.DataFrame:
    grouped = data.dropna(subset=["keyword"]).groupby("keyword")["target"]
    rates = pd.DataFrame({"tweets": grouped.size(), "proporcion_desastre_real": grouped.mean()})
    return (
        rates[rates["tweets"] >= 10]
        .sort_values(["proporcion_desastre_real", "tweets"], ascending=[False, False])
        .reset_index()
    )


def _location_rows(data: pd.DataFrame) -> str:
    counts = data["location"].value_counts().head(10)
    rows = "\n".join(f"| {location} | {count:,} |" for location, count in counts.items())
    return f"| Ubicación | Tweets |\n| --- | ---: |\n{rows}"


def plot_class_balance(data: pd.DataFrame, output: Path) -> None:
    counts = data["target"].value_counts().reindex([0, 1])
    figure, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    bars = axis.bar(
        [CLASS_LABELS[target] for target in counts.index],
        counts.to_numpy(),
        color=[CLASS_COLORS[target] for target in counts.index],
    )
    for bar, count in zip(bars, counts):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            count,
            f"{count:,}\n({count / len(data):.1%})",
            ha="center",
            va="bottom",
        )
    axis.set_ylabel("Tweets")
    axis.set_ylim(0, counts.max() * 1.18)
    axis.set_title("Distribución de las clases")
    figure.savefig(output / "distribucion_clases.png", dpi=160)
    plt.close(figure)


def plot_length_distribution(data: pd.DataFrame, features: pd.DataFrame, output: Path) -> None:
    joined = data.join(features)
    columns = ["n_caracteres", "n_palabras", "n_tokens_limpios"]

    figure, axes = plt.subplots(1, len(columns), figsize=(16, 5), constrained_layout=True)
    for axis, column in zip(axes, columns):
        for target in (0, 1):
            axis.hist(
                joined.loc[joined["target"] == target, column],
                bins=30,
                alpha=0.6,
                label=CLASS_LABELS[target],
                color=CLASS_COLORS[target],
            )
        axis.set_xlabel(LENGTH_LABELS[column])
        axis.set_ylabel("Tweets")
    axes[0].legend()
    figure.suptitle("Longitud de los tweets por clase")
    figure.savefig(output / "distribucion_longitudes.png", dpi=160)
    plt.close(figure)


def plot_top_keywords(data: pd.DataFrame, output: Path, top_n: int) -> None:
    counts = pd.crosstab(data["keyword"], data["target"])
    counts = counts.assign(total=counts.sum(axis=1)).nlargest(top_n, "total").sort_values("total")

    figure, axis = plt.subplots(figsize=(10, 9), constrained_layout=True)
    left = np.zeros(len(counts))
    for target in (0, 1):
        axis.barh(
            counts.index,
            counts[target],
            left=left,
            label=CLASS_LABELS[target],
            color=CLASS_COLORS[target],
        )
        left = left + counts[target].to_numpy()
    axis.set_xlabel("Tweets")
    axis.set_title(f"Las {top_n} keywords más frecuentes y su reparto por clase")
    axis.legend()
    figure.savefig(output / "keywords_frecuentes.png", dpi=160)
    plt.close(figure)


def plot_wordclouds(data: pd.DataFrame, output: Path) -> None:
    """Genera una nube de palabras por clase a partir de las frecuencias ya calculadas."""
    figure, axes = plt.subplots(1, 2, figsize=(16, 8), constrained_layout=True)
    for axis, (target, texts) in zip(axes, split_by_class(data).items()):
        frequencies = {" ".join(ngram): count for ngram, count in count_ngrams(texts, 1).items()}
        cloud = WordCloud(
            width=1200,
            height=800,
            background_color="white",
            colormap="Blues_r" if target == 0 else "Reds_r",
            max_words=150,
            random_state=42,
        ).generate_from_frequencies(frequencies)
        axis.imshow(cloud, interpolation="bilinear")
        axis.set_title(CLASS_LABELS[target])
        axis.axis("off")
        cloud.to_file(str(output / f"nube_palabras_{CLASS_SLUGS[target]}.png"))
    figure.suptitle("Nube de palabras por clase")
    figure.savefig(output / "nube_palabras.png", dpi=160)
    plt.close(figure)


def build_exploration_artifacts(data: pd.DataFrame, output: Path, top_n: int) -> None:
    """Exporta la descripción, los cruces de variables y las gráficas del ejercicio 5."""
    features = surface_features(data["text"])

    (output / "descripcion_datos.md").write_text(describe_dataset(data), encoding="utf-8")
    (output / "analisis_exploratorio.md").write_text(
        crossed_variables(data, features), encoding="utf-8"
    )
    _keyword_rates(data).to_csv(output / "keywords_por_clase.csv", index=False, encoding="utf-8")

    plot_class_balance(data, output)
    plot_length_distribution(data, features, output)
    plot_top_keywords(data, output, top_n)
    plot_wordclouds(data, output)
