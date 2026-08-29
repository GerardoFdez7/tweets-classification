"""Análisis de sentimiento con VADER y construcción de la variable de negatividad."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from scipy.stats import mannwhitneyu

from .data import CLASS_COLORS, CLASS_LABELS
from .ngrams import markdown_table
from .preprocessing import EMOJI_RE, EMOTICON_RE, clean_text, strip_noise

# Umbrales recomendados por los autores de VADER para etiquetar el puntaje compuesto.
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05
SENTIMENT_COLORS = {"positivo": "#54A24B", "neutral": "#9D9D9D", "negativo": "#E45756"}


@lru_cache(maxsize=1)
def get_analyzer() -> SentimentIntensityAnalyzer:
    """Carga el analizador una sola vez; requiere el corpus `vader_lexicon` de NLTK."""
    try:
        return SentimentIntensityAnalyzer()
    except LookupError as error:
        raise LookupError(
            "Falta el léxico de VADER. Ejecute: python -c \"import nltk; nltk.download('vader_lexicon')\""
        ) from error


def label_from_compound(compound: float) -> str:
    if compound >= POSITIVE_THRESHOLD:
        return "positivo"
    if compound <= NEGATIVE_THRESHOLD:
        return "negativo"
    return "neutral"


def classify_word(word: str) -> str:
    """Clasifica un token como positivo, negativo o neutro según el léxico de VADER."""
    valence = get_analyzer().lexicon.get(word)
    if valence is None:
        return "neutral"
    return "positivo" if valence > 0 else "negativo"


def count_lexicon_words(text: str) -> dict[str, int]:
    counts = Counter(classify_word(token) for token in text.split())
    return {
        "n_palabras_positivas": counts["positivo"],
        "n_palabras_negativas": counts["negativo"],
        "n_palabras_neutras": counts["neutral"],
    }


def score_texts(texts: pd.Series) -> pd.DataFrame:
    """Puntúa cada texto con VADER sobre la versión que conserva emoticones y puntuación."""
    analyzer = get_analyzer()
    prepared = pd.Series(texts, copy=False).astype(str).map(strip_noise)
    scores = pd.DataFrame(list(prepared.map(analyzer.polarity_scores)), index=prepared.index)
    return scores.rename(columns={"neg": "vader_negativo", "neu": "vader_neutro", "pos": "vader_positivo"})


def negativity(texts: pd.Series) -> pd.Series:
    """Variable de negatividad en [0, 1]: 0 es el tweet más positivo y 1 el más negativo."""
    return ((1 - score_texts(texts)["compound"]) / 2).rename("negatividad")


def negativity_matrix(texts: pd.Series) -> np.ndarray:
    """Adaptador de `negativity` para usarla como rama numérica del pipeline de sklearn."""
    return negativity(pd.Series(texts, copy=False)).to_numpy().reshape(-1, 1)


def add_sentiment_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Añade al conjunto los puntajes de VADER, el conteo léxico y la negatividad."""
    scores = score_texts(data["text"])
    lexicon = pd.DataFrame(list(data["clean_text"].map(count_lexicon_words)), index=data.index)

    balance = lexicon["n_palabras_positivas"] - lexicon["n_palabras_negativas"]
    charged = lexicon["n_palabras_positivas"] + lexicon["n_palabras_negativas"]

    return data.join(scores).join(lexicon).assign(
        polaridad_lexico=(balance / charged.replace(0, np.nan)).fillna(0.0),
        negatividad=(1 - scores["compound"]) / 2,
        sentimiento=scores["compound"].map(label_from_compound),
    )


def emoticon_impact(data: pd.DataFrame) -> dict[str, float]:
    """Compara el puntaje de VADER con y sin emoticones para justificar el preprocesamiento."""
    analyzer = get_analyzer()
    with_marks = data["text"].map(strip_noise)
    without_marks = data["text"].map(clean_text)

    compound_with = with_marks.map(lambda text: analyzer.polarity_scores(text)["compound"])
    compound_without = without_marks.map(lambda text: analyzer.polarity_scores(text)["compound"])
    changed = compound_with.map(label_from_compound) != compound_without.map(label_from_compound)

    has_emoticon = data["text"].str.contains(EMOTICON_RE)
    has_emoji = data["text"].str.contains(EMOJI_RE)
    scored_emoji = sum(1 for emoji in _unique_emojis(data["text"]) if emoji in analyzer.lexicon)

    return {
        "tweets_con_emoticon": int(has_emoticon.sum()),
        "tweets_con_emoji": int(has_emoji.sum()),
        "porcentaje_con_emoticon": float(has_emoticon.mean() * 100),
        "porcentaje_con_emoji": float(has_emoji.mean() * 100),
        "emojis_distintos": len(_unique_emojis(data["text"])),
        "emojis_en_lexico": scored_emoji,
        "tweets_que_cambian_de_etiqueta": int(changed.sum()),
        "porcentaje_que_cambia_de_etiqueta": float(changed.mean() * 100),
        "cambio_absoluto_promedio": float((compound_with - compound_without).abs().mean()),
    }


def _unique_emojis(texts: pd.Series) -> set[str]:
    return {match for text in texts for match in EMOJI_RE.findall(str(text))}


def compare_classes(data: pd.DataFrame) -> dict[str, float]:
    """Contrasta la negatividad de las dos clases con la prueba U de Mann-Whitney."""
    by_class = {target: data.loc[data["target"] == target, "negatividad"] for target in (0, 1)}
    statistic, p_value = mannwhitneyu(by_class[1], by_class[0], alternative="greater")
    sizes = len(by_class[0]) * len(by_class[1])

    return {
        "negatividad_media_no_desastre": float(by_class[0].mean()),
        "negatividad_media_desastre_real": float(by_class[1].mean()),
        "negatividad_mediana_no_desastre": float(by_class[0].median()),
        "negatividad_mediana_desastre_real": float(by_class[1].median()),
        "u_estadistico": float(statistic),
        "p_valor": float(p_value),
        "probabilidad_de_superioridad": float(statistic / sizes),
    }


def plot_sentiment(data: pd.DataFrame, output: Path) -> None:
    distribution = (
        pd.crosstab(data["target"], data["sentimiento"], normalize="index")
        .reindex(columns=["negativo", "neutral", "positivo"], fill_value=0.0)
        .mul(100)
    )

    figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    bottom = np.zeros(len(distribution))
    for column in distribution.columns:
        axes[0].bar(
            [CLASS_LABELS[target] for target in distribution.index],
            distribution[column],
            bottom=bottom,
            label=column,
            color=SENTIMENT_COLORS[column],
        )
        bottom += distribution[column].to_numpy()
    axes[0].set_ylabel("Porcentaje de tweets")
    axes[0].set_title("Sentimiento por clase")
    axes[0].legend(title="Sentimiento")

    for target in (0, 1):
        axes[1].hist(
            data.loc[data["target"] == target, "negatividad"],
            bins=40,
            alpha=0.6,
            label=CLASS_LABELS[target],
            color=CLASS_COLORS[target],
        )
    axes[1].set_xlabel("Negatividad  (0 = más positivo, 1 = más negativo)")
    axes[1].set_ylabel("Tweets")
    axes[1].set_title("Distribución de la negatividad")
    axes[1].legend()

    figure.suptitle("Análisis de sentimiento de los tweets")
    figure.savefig(output / "sentimiento.png", dpi=160)
    plt.close(figure)


def build_sentiment_artifacts(data: pd.DataFrame, output: Path) -> None:
    """Exporta los resultados del análisis de sentimiento y responde los ejercicios 8 y 9."""
    columns = [
        "id",
        "text",
        "target",
        "sentimiento",
        "compound",
        "negatividad",
        "n_palabras_positivas",
        "n_palabras_negativas",
        "n_palabras_neutras",
        "polaridad_lexico",
    ]
    ordered = data.sort_values("compound")
    most_negative = ordered.head(10)[columns]
    most_positive = ordered.tail(10).iloc[::-1][columns]

    most_negative.to_csv(output / "tweets_mas_negativos.csv", index=False, encoding="utf-8")
    most_positive.to_csv(output / "tweets_mas_positivos.csv", index=False, encoding="utf-8")
    data[columns].to_csv(output / "sentimiento_por_tweet.csv", index=False, encoding="utf-8")
    plot_sentiment(data, output)

    notes = _sentiment_notes(data, most_negative, most_positive, emoticon_impact(data), compare_classes(data))
    (output / "sentimiento.md").write_text(notes, encoding="utf-8")


def _extreme_table(frame: pd.DataFrame) -> str:
    rows = frame.assign(
        tweet=frame["text"].str.replace(r"\s+", " ", regex=True).str.replace("|", "/", regex=False).str.slice(0, 110),
        clase=frame["target"].map(CLASS_LABELS),
    )
    columns = {
        "tweet": "Tweet",
        "clase": "Clase",
        "compound": "Compound",
        "n_palabras_positivas": "Pos.",
        "n_palabras_negativas": "Neg.",
    }
    return markdown_table(rows, columns, len(rows))


def _sentiment_notes(
    data: pd.DataFrame,
    most_negative: pd.DataFrame,
    most_positive: pd.DataFrame,
    emoticons: dict[str, float],
    comparison: dict[str, float],
) -> str:
    distribution = data["sentimiento"].value_counts(normalize=True).mul(100)
    by_class = pd.crosstab(data["target"], data["sentimiento"], normalize="index").mul(100)
    negative_counts = {
        target: int((most_negative["target"] == target).sum()) for target in (0, 1)
    }
    positive_counts = {
        target: int((most_positive["target"] == target).sum()) for target in (0, 1)
    }
    significant = comparison["p_valor"] < 0.05
    emoji_note = (
        f"Los emojis Unicode son un caso distinto: el corpus contiene {emoticons['emojis_distintos']:,} "
        f"emojis distintos y la versión de `vader_lexicon` distribuida con NLTK reconoce "
        f"{emoticons['emojis_en_lexico']:,} de ellos, así que conservarlos aportaría poco al puntaje."
        if emoticons["emojis_distintos"]
        else "Los emojis Unicode no llegan a plantear la pregunta, porque el corpus no contiene ninguno. "
        "El archivo de Kaggle se distribuye con sus caracteres no ASCII mal codificados (*mojibake*), de "
        "modo que lo que en el tweet original pudo ser un emoji o una comilla tipográfica aparece como una "
        "secuencia ilegible del tipo `\\x89\\xDB\\x92`. No hay nada que analizar en ellas y la limpieza las elimina. "
        "Vale la pena señalar el límite que esto impone: si el corpus conservara sus emojis, habría que "
        "verificar si la versión del léxico incluye valencias para ellos antes de decidir."
    )

    return f"""# Análisis de sentimiento

## Algoritmo utilizado

La clasificación en positivo, negativo o neutro se basa en **VADER** (*Valence Aware Dictionary and sEntiment Reasoner*), incluido en NLTK como `nltk.sentiment.vader`. VADER es un modelo de léxico y reglas diseñado para texto de redes sociales: cada término de su diccionario ({len(get_analyzer().lexicon):,} entradas) tiene una valencia entre -4 y +4, y sobre esa base aplica reglas de negación, intensificadores, mayúsculas sostenidas y signos de exclamación.

Para cada tweet se obtienen cuatro puntajes: la proporción de texto negativo, neutro y positivo, y un **compound** normalizado en [-1, 1] que resume el conjunto. La etiqueta final usa los umbrales recomendados por sus autores:

- `compound >= {POSITIVE_THRESHOLD}` → positivo
- `compound <= {NEGATIVE_THRESHOLD}` → negativo
- en otro caso → neutral

De forma complementaria, y siguiendo el enunciado, se cuentan las palabras positivas y negativas de cada tweet consultando directamente el léxico de VADER (`classify_word`): un token es positivo si su valencia es mayor que cero, negativo si es menor, y neutro si no aparece en el diccionario. Con esos conteos se construye `polaridad_lexico = (positivas - negativas) / (positivas + negativas)`.

Se conservan ambas medidas porque no son equivalentes. El conteo léxico es transparente pero ignora el contexto: en «this is **not** good» cuenta una palabra positiva, mientras que el `compound` aplica la regla de negación y devuelve un valor negativo. Por eso las etiquetas y la variable de negatividad se derivan del `compound`.

## Distribución del sentimiento

| Sentimiento | Porcentaje de tweets |
| --- | ---: |
| Negativo | {distribution.get('negativo', 0):.1f} % |
| Neutral | {distribution.get('neutral', 0):.1f} % |
| Positivo | {distribution.get('positivo', 0):.1f} % |

Repartido por clase (porcentaje dentro de cada fila, ver `sentimiento.png`):

| Clase | Negativo | Neutral | Positivo |
| --- | ---: | ---: | ---: |
| {CLASS_LABELS[0]} | {by_class.loc[0].get('negativo', 0):.1f} % | {by_class.loc[0].get('neutral', 0):.1f} % | {by_class.loc[0].get('positivo', 0):.1f} % |
| {CLASS_LABELS[1]} | {by_class.loc[1].get('negativo', 0):.1f} % | {by_class.loc[1].get('neutral', 0):.1f} % | {by_class.loc[1].get('positivo', 0):.1f} % |

## ¿Vale la pena conservar los emoticones?

El preprocesamiento del modelo elimina emoticones y emojis, pero el análisis de sentimiento se ejecuta sobre `strip_noise`, que solo quita HTML, URL y menciones y **conserva** emoticones, puntuación y mayúsculas. Esa diferencia es deliberada: VADER necesita esas señales.

Los datos justifican la decisión y también su límite:

| Medición | Valor |
| --- | ---: |
| Tweets con emoticones ASCII (`:)`, `:-(`) | {emoticons['tweets_con_emoticon']:,} ({emoticons['porcentaje_con_emoticon']:.1f} %) |
| Tweets con emojis Unicode | {emoticons['tweets_con_emoji']:,} ({emoticons['porcentaje_con_emoji']:.1f} %) |
| Emojis Unicode distintos en el corpus | {emoticons['emojis_distintos']:,} |
| De ellos, presentes en el léxico de VADER | {emoticons['emojis_en_lexico']:,} |
| Tweets que cambian de etiqueta al eliminar emoticones y puntuación | {emoticons['tweets_que_cambian_de_etiqueta']:,} ({emoticons['porcentaje_que_cambia_de_etiqueta']:.1f} %) |
| Cambio absoluto promedio en el `compound` | {emoticons['cambio_absoluto_promedio']:.4f} |

Sí vale la pena conservarlos para el análisis de sentimiento: el léxico de VADER incluye los emoticones ASCII con valencia propia (`:)` vale +2.0 y `:-(` vale -1.5), y aplicar el preprocesamiento agresivo cambia la etiqueta de {emoticons['porcentaje_que_cambia_de_etiqueta']:.1f} % de los tweets. Conviene precisar que buena parte de ese cambio proviene de la puntuación y las mayúsculas, no solo de las caritas.

{emoji_note}

Para el **clasificador de desastres** la conclusión es la contraria: emoticones y emojis se eliminan de `clean_text` porque son marcas de tono y no de evento. Su información llega al modelo por la vía adecuada, la variable de negatividad.

## Los 10 tweets más negativos

{_extreme_table(most_negative)}

De los diez, **{negative_counts[1]}** pertenecen a la clase «{CLASS_LABELS[1]}» y **{negative_counts[0]}** a «{CLASS_LABELS[0]}». Los datos completos están en `tweets_mas_negativos.csv`.

## Los 10 tweets más positivos

{_extreme_table(most_positive)}

De los diez, **{positive_counts[1]}** pertenecen a la clase «{CLASS_LABELS[1]}» y **{positive_counts[0]}** a «{CLASS_LABELS[0]}». Los datos completos están en `tweets_mas_positivos.csv`.

## ¿Son más negativos los tweets de desastre real?

La variable **negatividad** se define como `(1 - compound) / 2`, de modo que queda acotada en [0, 1]: 0 corresponde al tweet más positivo posible y 1 al más negativo.

| Clase | Negatividad media | Negatividad mediana |
| --- | ---: | ---: |
| {CLASS_LABELS[0]} | {comparison['negatividad_media_no_desastre']:.4f} | {comparison['negatividad_mediana_no_desastre']:.4f} |
| {CLASS_LABELS[1]} | {comparison['negatividad_media_desastre_real']:.4f} | {comparison['negatividad_mediana_desastre_real']:.4f} |

La distribución de la negatividad no es normal —se concentra en el valor neutro 0.5 y tiene colas marcadas—, por lo que la comparación se hace con la prueba **U de Mann-Whitney** de una cola (`scipy.stats.mannwhitneyu`, hipótesis alterna: la clase de desastre real es más negativa):

- U = {comparison['u_estadistico']:,.0f}
- p = {comparison['p_valor']:.3e}
- Probabilidad de superioridad = {comparison['probabilidad_de_superioridad']:.3f}

{'La diferencia es estadísticamente significativa (p < 0.05): los tweets sobre desastres reales son más negativos que los demás.' if significant else 'La diferencia no alcanza significancia estadística (p >= 0.05).'} La probabilidad de superioridad de {comparison['probabilidad_de_superioridad']:.3f} indica que, al tomar un tweet de cada clase al azar, esa es la probabilidad de que el de desastre real sea el más negativo. Un valor de 0.5 significaría ausencia total de diferencia, así que el efecto existe pero es moderado: hay tweets de desastre redactados en tono informativo y neutro, y tweets negativos que no describen ningún desastre. Esa superposición anticipa que la negatividad, por sí sola, no separa las clases; el ejercicio 10 lo verifica.
"""
