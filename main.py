"""Ejecuta el análisis completo del laboratorio y genera todas las salidas.

Uso:
    python main.py --input data/train.csv --output artifacts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from classify_tweet import classify_tweet
from tweet_mining.data import load_dataset
from tweet_mining.exploration import build_exploration_artifacts
from tweet_mining.modeling import build_model_artifacts
from tweet_mining.ngrams import build_ngram_artifacts
from tweet_mining.preprocessing import clean_text, preprocessing_notes
from tweet_mining.sentiment import add_sentiment_columns, build_sentiment_artifacts

EXAMPLE_TWEETS = [
    "Forest fire near La Ronge Sask. Canada",
    "M1.94 [01:04 UTC]?5km S of Volcano, Hawaii. http://t.co/zDtoyd8EbJ",
    "This new album is absolutely fire, I can't stop listening to it",
    "My exams are a complete disaster, I'm going to fail everything",
    "13,000 people receive #wildfires evacuation orders in California",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("data/train.csv"), help="CSV de entrada.")
    parser.add_argument("--output", type=Path, default=Path("artifacts"), help="Carpeta de salidas.")
    parser.add_argument("--top-n", type=int, default=20, help="Términos mostrados por clase.")
    return parser.parse_args()


def write_examples(output: Path) -> None:
    """Deja una muestra de la función de clasificación ejecutada sobre tweets nuevos."""
    rows = [classify_tweet(tweet, output / "modelo_final.joblib") for tweet in EXAMPLE_TWEETS]
    lines = [
        "# Función de clasificación",
        "",
        "`classify_tweet.py` expone `classify_tweet(texto)`, que recibe el tweet **sin preprocesar** y "
        "devuelve la clase predicha. La limpieza, la vectorización y el cálculo de la negatividad ocurren "
        "dentro del pipeline guardado, de modo que quien la usa no necesita repetir ninguna transformación.",
        "",
        "```bash",
        'python classify_tweet.py "Forest fire near La Ronge Sask. Canada"',
        "python classify_tweet.py    # modo interactivo",
        "```",
        "",
        "## Ejemplos",
        "",
        "| Tweet | Clasificación | P(desastre real) | Sentimiento |",
        "| --- | --- | ---: | --- |",
    ]
    for row in rows:
        tweet = row["tweet"].replace("|", "/")
        lines.append(
            f"| {tweet} | {row['etiqueta']} | {row['probabilidad_desastre_real']:.1%} | {row['sentimiento']} |"
        )
    lines.append("")
    lines.append(
        "Los ejemplos incluyen deliberadamente dos tweets que usan vocabulario de desastre en sentido "
        "figurado («fire» para elogiar un disco y «disaster» para hablar de unos exámenes). Son el caso "
        "difícil del problema: la decisión depende de un contexto que la bolsa de palabras representa "
        "solo de forma parcial."
    )
    (output / "funcion_clasificacion.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    if args.top_n < 1:
        raise ValueError("--top-n debe ser mayor que cero.")

    args.output.mkdir(parents=True, exist_ok=True)

    print("Cargando los datos...")
    data = load_dataset(args.input)
    data["clean_text"] = data["text"].map(clean_text)

    print("Analizando el sentimiento...")
    data = add_sentiment_columns(data)
    data.to_csv(args.output / "tweets_procesados.csv", index=False, encoding="utf-8")

    print("Generando el análisis exploratorio...")
    (args.output / "preprocesamiento.md").write_text(preprocessing_notes(data), encoding="utf-8")
    build_exploration_artifacts(data, args.output, args.top_n)

    print("Calculando n-gramas...")
    build_ngram_artifacts(data, args.output, args.top_n)

    print("Escribiendo los resultados de sentimiento...")
    build_sentiment_artifacts(data, args.output)

    print("Comparando modelos de clasificación...")
    best = build_model_artifacts(data, args.output)

    print("Probando la función de clasificación...")
    write_examples(args.output)

    print(
        f"\nListo. Mejor modelo: {best.nombre.replace('_', ' ')}"
        f"{' con' if best.usa_negatividad else ' sin'} negatividad (F1 = {best.f1:.4f})."
    )
    print(f"Resultados en: {args.output.resolve()}")


if __name__ == "__main__":
    main()
