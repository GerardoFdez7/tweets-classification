"""Clasifica un tweet nuevo, sin preprocesar, como desastre real o no.

Uso:
    python classify_tweet.py "Forest fire near La Ronge Sask. Canada"
    python classify_tweet.py            # modo interactivo
"""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from tweet_mining.data import CLASS_LABELS
from tweet_mining.modeling import MODEL_FILENAME
from tweet_mining.preprocessing import clean_text
from tweet_mining.sentiment import label_from_compound, score_texts

DEFAULT_MODEL_PATH = Path("artifacts") / MODEL_FILENAME


@lru_cache(maxsize=4)
def load_model(path: Path = DEFAULT_MODEL_PATH) -> dict:
    """Carga el modelo entrenado que dejó `main.py`."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en {path}. Ejecute primero: python main.py"
        )
    return joblib.load(path)


def classify_tweet(text: str, model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    """Clasifica el texto de un tweet sin preprocesar.

    El pipeline guardado incluye la limpieza y la vectorización, así que recibe el texto
    original tal como lo escribió el usuario. Devuelve la clase predicha, su probabilidad
    y el sentimiento del mensaje.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("El tweet no puede estar vacío.")

    model = load_model(model_path)
    frame = pd.DataFrame({"text": [text]})

    prediction = int(model["pipeline"].predict(frame)[0])
    probability = float(model["pipeline"].predict_proba(frame)[0, 1])
    scores = score_texts(frame["text"]).iloc[0]

    return {
        "tweet": text,
        "texto_limpio": clean_text(text),
        "clase": prediction,
        "etiqueta": CLASS_LABELS[prediction],
        "probabilidad_desastre_real": probability,
        "confianza": probability if prediction == 1 else 1 - probability,
        "sentimiento": label_from_compound(scores["compound"]),
        "negatividad": float((1 - scores["compound"]) / 2),
        "modelo": model["nombre"],
    }


def format_result(result: dict) -> str:
    return "\n".join(
        [
            f"Tweet          : {result['tweet']}",
            f"Texto limpio   : {result['texto_limpio']}",
            f"Clasificación  : {result['etiqueta']} (clase {result['clase']})",
            f"P(desastre)    : {result['probabilidad_desastre_real']:.2%}",
            f"Confianza      : {result['confianza']:.2%}",
            f"Sentimiento    : {result['sentimiento']} (negatividad {result['negatividad']:.2f})",
        ]
    )


def run_interactive(model_path: Path) -> None:
    print("Escriba un tweet y presione Enter. Deje la línea vacía para salir.\n")
    while True:
        try:
            text = input("Tweet> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            return
        print(format_result(classify_tweet(text, model_path)), end="\n\n")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tweet", nargs="*", help="Texto del tweet; si se omite, inicia el modo interactivo.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Ruta del modelo entrenado.")
    args = parser.parse_args()

    if args.tweet:
        print(format_result(classify_tweet(" ".join(args.tweet), args.model)))
    else:
        run_interactive(args.model)


if __name__ == "__main__":
    main()
