"""Normalización del texto de los tweets."""

from __future__ import annotations

import html
import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
EMOJI_RE = re.compile(
    "[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f1e0-\U0001f1ff\U0000fe0f\U00002b00-\U00002bff]",
    flags=re.UNICODE,
)
EMOTICON_RE = re.compile(r"(?<!\w)[:;=8][\-o*']?[)(\[\]dDpP/\\|3<>]+(?!\w)")
NON_WORD_RE = re.compile(r"[^a-z0-9\s]")
# Caracteres de control C1: rastro de la mala codificación con que se distribuye el CSV.
MOJIBAKE_RE = re.compile("[\u0080-\u009f]")
SPACE_RE = re.compile(r"\s+")

# Las negaciones invierten el sentido de un mensaje, así que no se tratan como stopwords.
NEGATIONS = frozenset({"no", "nor", "not", "never"})
STOPWORDS = frozenset(ENGLISH_STOP_WORDS) - NEGATIONS


def strip_noise(text: str) -> str:
    """Quita ruido de plataforma (HTML, URL, menciones) conservando emoticones y puntuación."""
    text = html.unescape(str(text))
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r"\1", text)
    return SPACE_RE.sub(" ", text).strip()


def clean_text(text: str) -> str:
    """Devuelve la versión normalizada que alimenta las frecuencias y los modelos."""
    text = strip_noise(text).lower()
    text = EMOTICON_RE.sub(" ", text)
    text = EMOJI_RE.sub(" ", text)
    text = NON_WORD_RE.sub(" ", text)
    tokens = [token for token in text.split() if token not in STOPWORDS and len(token) > 1]
    return " ".join(tokens)


def clean_series(texts: pd.Series) -> pd.Series:
    """Aplica `clean_text` a una columna completa; es el paso de texto del pipeline."""
    return pd.Series(texts, copy=False).astype(str).map(clean_text)


def preprocessing_notes(data: pd.DataFrame) -> str:
    """Documenta el preprocesamiento aplicado, con las cifras de la ejecución actual."""
    empty_after_cleaning = int((data["clean_text"] == "").sum())
    mojibake = int(data["text"].str.contains(MOJIBAKE_RE).sum())
    tokens_before = data["text"].str.split().map(len).sum()
    tokens_after = data["clean_text"].str.split().map(len).sum()
    vocabulary = len({token for text in data["clean_text"] for token in text.split()})

    return f"""# Preprocesamiento del texto

La normalización vive en `tweet_mining/preprocessing.py` y se aplica en dos rutas distintas, porque el clasificador y el análisis de sentimiento necesitan cosas diferentes:

- **`clean_text`** produce la columna `clean_text` que alimenta las frecuencias de n-gramas y el vectorizador TF-IDF.
- **`strip_noise`** solo retira ruido de plataforma y conserva emoticones, puntuación y mayúsculas, porque VADER usa esas señales para calcular el sentimiento.

Al estar encapsuladas en funciones e incluidas dentro del `Pipeline` de scikit-learn, se aplican de forma idéntica al entrenar y al predecir.

## Módulos utilizados

| Módulo | Uso |
| --- | --- |
| `re` (biblioteca estándar) | Expresiones regulares para URL, menciones, hashtags, emojis y emoticones. |
| `html` (biblioteca estándar) | Decodificación de entidades HTML (`&amp;`, `&gt;`). |
| `scikit-learn` | Lista `ENGLISH_STOP_WORDS` y vectorización TF-IDF. |
| `NLTK` | Léxico de VADER para el análisis de sentimiento. |
| `wordcloud` | Nubes de palabras del análisis exploratorio. |

## Pasos aplicados en `clean_text`

1. **Decodificación de entidades HTML.** El volcado del dataset contiene secuencias como `&amp;`; sin este paso se convertirían en tokens falsos como `amp`.
2. **Eliminación de URL.** Un enlace acortado es un identificador irrepetible: llenaría el vocabulario sin permitir generalizar.
3. **Eliminación de menciones (`@usuario`).** Identifican una cuenta, no el evento. Se eliminan por la misma razón que las URL.
4. **Conservación de la palabra del hashtag.** Se quita el símbolo `#` y se mantiene el término: `#earthquake` aporta exactamente la misma información que `earthquake`.
5. **Conversión a minúsculas.** Así `Fire` y `fire` cuentan como el mismo término.
6. **Eliminación de emoticones y emojis.** Son marcas de tono, no de evento. Su información llega al modelo por la variable de negatividad, que sí los toma en cuenta.
7. **Eliminación de puntuación y de caracteres no alfanuméricos.** Este paso resuelve además un defecto del archivo de origen: el CSV de Kaggle se distribuye con sus caracteres no ASCII mal codificados (*mojibake*), de modo que las comillas tipográficas y los guiones largos del texto original aparecen como secuencias ilegibles del tipo `\\x89\\xDB\\x92`. Afectan a {mojibake:,} tweets ({mojibake / len(data):.1%}) y, de no eliminarse, generarían tokens sin significado.
8. **Tokenización por espacios y eliminación de stopwords.** Se usa la lista en inglés de scikit-learn, **conservando** `no`, `nor`, `not` y `never`: una negación puede invertir el sentido de un mensaje.
9. **Conservación de los números.** Se decidió no eliminarlos. Cifras como el 911, las magnitudes de un sismo o el número de víctimas son informativas, y no hay evidencia de que introduzcan ruido. Solo se descartan los tokens de un carácter, que rara vez tienen significado propio.

## Efecto sobre el corpus

| Medida | Valor |
| --- | ---: |
| Tokens antes de limpiar | {tokens_before:,} |
| Tokens después de limpiar | {tokens_after:,} |
| Reducción | {(1 - tokens_after / tokens_before):.1%} |
| Vocabulario resultante | {vocabulary:,} términos distintos |
| Tweets que quedaron sin tokens | {empty_after_cleaning:,} |

Los {empty_after_cleaning:,} tweets que quedan vacíos se conservan en el conjunto para que la descripción siga siendo fiel al origen; el vectorizador los representa como documentos sin términos y el modelo los resuelve con la clase mayoritaria.
"""


def surface_features(texts: pd.Series) -> pd.DataFrame:
    """Marcas de superficie del texto original, usadas en el análisis exploratorio."""
    raw = texts.astype(str)
    cleaned = raw.map(clean_text)
    return pd.DataFrame(
        {
            "n_caracteres": raw.str.len(),
            "n_palabras": raw.str.split().map(len),
            "n_tokens_limpios": cleaned.str.split().map(len),
            "n_hashtags": raw.str.count(HASHTAG_RE),
            "n_menciones": raw.str.count(MENTION_RE),
            "tiene_url": raw.str.contains(URL_RE),
            "tiene_emoji": raw.str.contains(EMOJI_RE),
            "tiene_emoticon": raw.str.contains(EMOTICON_RE),
            "tiene_mayusculas": raw.str.contains(r"\b[A-Z]{3,}\b", regex=True),
            "tiene_numero": raw.str.contains(r"\d", regex=True),
            "menciona_911": raw.str.contains(r"\b911\b", regex=True),
        },
        index=texts.index,
    )
