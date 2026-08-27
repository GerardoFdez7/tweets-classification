from __future__ import annotations

import argparse
import html
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split


REQUIRED_COLUMNS = {"id", "keyword", "location", "text", "target"}
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U0001F1E0-\U0001F1FF]",
    flags=re.UNICODE,
)
NON_WORD_RE = re.compile(r"[^a-z0-9\s]")
SPACE_RE = re.compile(r"\s+")

# Se mantienen negaciones y números: ambos suelen cambiar el sentido o la urgencia.
STOPWORDS = set(ENGLISH_STOP_WORDS) - {"no", "nor", "not", "never"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--top-n", type=int, default=20, help="Términos mostrados por clase.")
    return parser.parse_args()


def load_data(path: Path) -> pd.DataFrame:
    """Carga el CSV y verifica su esquema antes de analizarlo."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró {path}. Coloque el CSV de entrada en esa ruta o use --input."
        )
    data = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"El CSV no tiene las columnas requeridas: {', '.join(sorted(missing))}")

    data = data.copy()
    data["text"] = data["text"].fillna("").astype(str)
    data["target"] = pd.to_numeric(data["target"], errors="raise").astype(int)
    unexpected = set(data["target"].unique()).difference({0, 1})
    if unexpected:
        raise ValueError("La columna target solo puede contener 0 y 1.")
    return data


def clean_text(text: str) -> str:
    """Normaliza un mensaje sin eliminar negaciones ni números relevantes."""
    text = html.unescape(str(text)).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = text.replace("#", "")  # conserva la palabra de una etiqueta temática
    text = EMOJI_RE.sub(" ", text)
    text = NON_WORD_RE.sub(" ", text)
    tokens = [token for token in text.split() if token not in STOPWORDS and len(token) > 1]
    return " ".join(tokens)


def describe_data(data: pd.DataFrame) -> str:
    """Construye una descripción que siempre refleja el CSV realmente cargado."""
    class_counts = data["target"].value_counts().reindex([0, 1], fill_value=0)
    missing = data[["keyword", "location", "text"]].isna().sum()
    duplicate_texts = int(data.duplicated(subset="text").sum())
    return f"""# Descripción de los datos

El conjunto contiene **{len(data):,}** mensajes y **{data.shape[1]}** columnas. Cada registro incluye un identificador técnico, una palabra clave opcional, una ubicación opcional, el texto del mensaje y una etiqueta binaria. La variable objetivo indica si el contenido hace referencia a un incidente real (`1`) o no (`0`).

| Clase | Significado | Registros | Proporción |
| --- | --- | ---: | ---: |
| 0 | No describe un incidente real | {class_counts[0]:,} | {class_counts[0] / len(data):.1%} |
| 1 | Describe un incidente real | {class_counts[1]:,} | {class_counts[1] / len(data):.1%} |

## Calidad inicial

| Campo | Valores faltantes |
| --- | ---: |
| keyword | {missing['keyword']:,} |
| location | {missing['location']:,} |
| text | {missing['text']:,} |

Se identificaron **{duplicate_texts:,}** textos repetidos. En esta etapa se conservan: un mensaje duplicado puede representar una observación válida y eliminarlo sin revisar su etiqueta podría modificar la distribución de clases. Las variables `keyword` y `location` se describen como contexto, pero el modelo preliminar utiliza solo `text` para establecer una línea base clara y evitar introducir ruido por sus valores faltantes.
"""


def preprocessing_notes(data: pd.DataFrame) -> str:
    empty_after_cleaning = int((data["clean_text"] == "").sum())
    return f"""# Preprocesamiento del texto

Se creó `clean_text` a partir de `text`. La transformación está encapsulada en `clean_text`, por lo que se aplica de la misma forma al análisis de frecuencias y al modelo preliminar.

1. Se decodifican entidades HTML y se convierte el contenido a minúsculas. Así, variantes como `Fire` y `fire` cuentan como el mismo término.
2. Se eliminan URL y menciones de cuentas. Identifican la plataforma o una fuente, pero por sí solas rara vez describen el incidente.
3. Se retira el símbolo `#`, conservando su palabra. Una etiqueta temática puede aportar información útil, por ejemplo el nombre de un fenómeno o lugar.
4. Se eliminan emojis y puntuación para reducir ruido de formato. Esta decisión es específica para la clasificación de incidentes; un análisis de emoción requeriría conservarlos.
5. Se tokeniza por espacios y se eliminan stopwords inglesas con la lista de `scikit-learn`. Se preservan `no`, `nor`, `not` y `never`, porque una negación puede cambiar el significado del mensaje.
6. Se conservan números, incluidos avisos de emergencia y magnitudes potencialmente informativas. Se descartan únicamente tokens de un carácter.

Después de procesar, **{empty_after_cleaning:,}** mensajes quedaron sin tokens. Se mantienen en el conjunto para que la descripción sea fiel al origen; el vectorizador los representa como documentos vacíos.
"""


def ngram_table(texts: pd.Series, ngram_size: int, top_n: int) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    for text in texts:
        tokens = text.split()
        counter.update(" ".join(tokens[i : i + ngram_size]) for i in range(len(tokens) - ngram_size + 1))
    total = sum(counter.values())
    rows = [
        {"termino": term, "frecuencia": count, "probabilidad": count / total if total else 0.0}
        for term, count in counter.most_common(top_n)
    ]
    return pd.DataFrame(rows, columns=["termino", "frecuencia", "probabilidad"])


def create_ngram_outputs(data: pd.DataFrame, output: Path, top_n: int) -> None:
    """Calcula n-gramas por clase y guarda su frecuencia/probabilidad condicional."""
    tables: dict[tuple[int, int], pd.DataFrame] = {}
    for ngram_size, name in ((1, "unigramas"), (2, "bigramas")):
        for target, class_name in ((0, "no_incidente"), (1, "incidente_real")):
            table = ngram_table(data.loc[data["target"] == target, "clean_text"], ngram_size, top_n)
            table.to_csv(output / f"{name}_{class_name}.csv", index=False, encoding="utf-8")
            tables[(ngram_size, target)] = table
    plot_ngram_comparison(tables, 1, "Unigramas más frecuentes", output / "frecuencias_unigramas.png")
    plot_ngram_comparison(tables, 2, "Bigramas más frecuentes", output / "frecuencias_bigramas.png")


def plot_ngram_comparison(
    tables: dict[tuple[int, int], pd.DataFrame], ngram_size: int, title: str, output_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)
    for axis, target, label, color in (
        (axes[0], 0, "No incidente real", "#4C78A8"),
        (axes[1], 1, "Incidente real", "#E45756"),
    ):
        table = tables[(ngram_size, target)].sort_values("frecuencia")
        axis.barh(table["termino"], table["frecuencia"], color=color)
        axis.set_title(label)
        axis.set_xlabel("Frecuencia")
    fig.suptitle(title)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def train_preliminary_model(data: pd.DataFrame, output: Path) -> None:
    """Entrena una única línea base TF-IDF + regresión logística."""
    class_counts = data["target"].value_counts()
    if len(class_counts) != 2 or class_counts.min() < 2:
        raise ValueError("Se necesitan al menos dos mensajes por clase para el modelo preliminar.")

    x_train, x_test, y_train, y_test = train_test_split(
        data["clean_text"], data["target"], test_size=0.20, random_state=42, stratify=data["target"]
    )
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    train_matrix = vectorizer.fit_transform(x_train)
    predictions = classifier.fit(train_matrix, y_train).predict(vectorizer.transform(x_test))

    metrics = {
        "holdout_fraction": 0.20,
        "train_records": int(len(x_train)),
        "test_records": int(len(x_test)),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "f1_incidente_real": round(float(f1_score(y_test, predictions, pos_label=1)), 4),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
    }
    (output / "metricas_modelo_preliminar.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "modelo_preliminar.md").write_text(
        """# Modelo preliminar de clasificación

El modelo base transforma `clean_text` con **TF-IDF** de unigramas y bigramas (`ngram_range=(1, 2)`). TF-IDF reduce el peso de palabras comunes en todos los mensajes y conserva expresiones de dos términos que aportan contexto local.

Sobre esa representación se entrena una **regresión logística** binaria con `class_weight='balanced'`, `max_iter=1000` y `random_state=42`. El conjunto se divide de forma estratificada: 80 % para entrenamiento y 20 % para evaluación. La estratificación mantiene la proporción de las dos clases en ambos subconjuntos.

Esta es una referencia inicial, no una selección definitiva de modelo. Se reportan exactitud y F1 de la clase de incidente real; F1 es especialmente útil cuando las clases no están perfectamente balanceadas. La configuración y los resultados de esta corrida están en `metricas_modelo_preliminar.json`.
""",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.top_n < 1:
        raise ValueError("--top-n debe ser mayor que cero.")
    data = load_data(args.input)
    data["clean_text"] = data["text"].map(clean_text)
    args.output.mkdir(parents=True, exist_ok=True)

    (args.output / "descripcion_datos.md").write_text(describe_data(data), encoding="utf-8")
    (args.output / "preprocesamiento.md").write_text(preprocessing_notes(data), encoding="utf-8")
    create_ngram_outputs(data, args.output, args.top_n)
    train_preliminary_model(data, args.output)
    print(f"Análisis terminado. Resultados disponibles en: {args.output.resolve()}")


if __name__ == "__main__":
    main()
