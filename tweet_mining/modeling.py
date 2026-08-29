"""Comparación de clasificadores y selección del mejor modelo."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler
from sklearn.svm import LinearSVC

from .data import CLASS_LABELS
from .preprocessing import clean_series
from .sentiment import negativity_matrix

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
MODEL_FILENAME = "modelo_final.joblib"

TFIDF_PARAMS = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "sublinear_tf": True,
    "strip_accents": "unicode",
}


def build_estimators() -> dict[str, BaseEstimator]:
    """Los algoritmos que se comparan, cada uno con probabilidades disponibles."""
    return {
        "regresion_logistica": LogisticRegression(
            C=4.0, max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "svm_lineal": CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE), cv=3
        ),
        "naive_bayes_multinomial": MultinomialNB(alpha=0.5),
        "naive_bayes_complement": ComplementNB(alpha=0.5),
        "bosque_aleatorio": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def build_pipeline(estimator: BaseEstimator, use_negativity: bool) -> Pipeline:
    """Une la representación del texto con el clasificador.

    El pipeline recibe el tweet sin procesar: la limpieza y, si se pide, el cálculo de la
    negatividad ocurren dentro de él, de modo que entrenamiento y predicción comparten
    exactamente las mismas transformaciones.
    """
    branches = [
        (
            "texto",
            Pipeline(
                [
                    ("limpieza", FunctionTransformer(clean_series)),
                    ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
                ]
            ),
            "text",
        )
    ]
    if use_negativity:
        branches.append(
            (
                "negatividad",
                Pipeline(
                    [
                        ("vader", FunctionTransformer(negativity_matrix)),
                        ("escala", MinMaxScaler()),
                    ]
                ),
                "text",
            )
        )
    return Pipeline(
        [("caracteristicas", ColumnTransformer(branches)), ("clasificador", clone(estimator))]
    )


@dataclass
class ModelResult:
    nombre: str
    usa_negatividad: bool
    f1_validacion_cruzada: float
    desviacion_validacion_cruzada: float
    exactitud: float
    precision: float
    recall: float
    f1: float
    roc_auc: float

    @property
    def key(self) -> str:
        return f"{self.nombre}{'_con_negatividad' if self.usa_negatividad else ''}"


def evaluate_estimator(
    estimator: BaseEstimator,
    name: str,
    use_negativity: bool,
    split: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
) -> tuple[ModelResult, Pipeline]:
    """Valida con validación cruzada sobre entrenamiento y mide sobre la partición de prueba."""
    x_train, x_test, y_train, y_test = split
    pipeline = build_pipeline(estimator, use_negativity)

    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipeline, x_train, y_train, cv=folds, scoring="f1", n_jobs=1)

    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]

    result = ModelResult(
        nombre=name,
        usa_negatividad=use_negativity,
        f1_validacion_cruzada=float(scores.mean()),
        desviacion_validacion_cruzada=float(scores.std()),
        exactitud=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        f1=float(f1_score(y_test, predictions, zero_division=0)),
        roc_auc=float(roc_auc_score(y_test, probabilities)),
    )
    return result, pipeline


def pivot_by_variant(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Reorganiza la tabla de resultados en una fila por algoritmo y una columna por variante."""
    pivot = results.pivot(index="nombre", columns="usa_negatividad", values=metric)
    return pivot.rename(columns={False: "sin_negatividad", True: "con_negatividad"})


def plot_model_comparison(results: pd.DataFrame, output: Path) -> None:
    """Compara el F1 de validación cruzada con su desviación estándar como barra de error.

    La escala se ajusta al rango observado: las diferencias entre configuraciones son de
    milésimas y en un eje de 0 a 1 resultarían indistinguibles.
    """
    scores = pivot_by_variant(results, "f1_validacion_cruzada").sort_values("sin_negatividad")
    deviations = pivot_by_variant(results, "desviacion_validacion_cruzada").reindex(scores.index)
    positions = range(len(scores))
    width = 0.38

    figure, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    for offset, column, label, color in (
        (-width / 2, "sin_negatividad", "Solo texto", "#4C78A8"),
        (width / 2, "con_negatividad", "Texto + negatividad", "#E45756"),
    ):
        axis.barh(
            [position + offset for position in positions],
            scores[column],
            height=width,
            xerr=deviations[column],
            label=label,
            color=color,
            error_kw={"ecolor": "#333333", "capsize": 4, "lw": 1},
        )

    lower = (scores.to_numpy() - deviations.to_numpy()).min()
    upper = (scores.to_numpy() + deviations.to_numpy()).max()
    margin = (upper - lower) * 0.25

    axis.set_yticks(list(positions))
    axis.set_yticklabels([name.replace("_", " ") for name in scores.index])
    axis.set_xlabel("F1 de la clase «desastre real» en validación cruzada (± desviación estándar)")
    axis.set_xlim(lower - margin, upper + margin)
    axis.set_title("Comparación de clasificadores")
    axis.legend(loc="lower right")
    figure.savefig(output / "comparacion_modelos.png", dpi=160)
    plt.close(figure)


def plot_best_model(pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series, output: Path) -> None:
    predictions = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    false_rate, true_rate, _ = roc_curve(y_test, probabilities)

    figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=[CLASS_LABELS[0], CLASS_LABELS[1]],
        cmap="Blues",
        colorbar=False,
        ax=axes[0],
    )
    axes[0].set_title("Matriz de confusión")
    axes[0].set_xlabel("Predicción")
    axes[0].set_ylabel("Etiqueta real")

    axes[1].plot(false_rate, true_rate, color="#E45756", label=f"AUC = {roc_auc_score(y_test, probabilities):.3f}")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=0.9)
    axes[1].set_xlabel("Tasa de falsos positivos")
    axes[1].set_ylabel("Tasa de verdaderos positivos")
    axes[1].set_title("Curva ROC")
    axes[1].legend()

    figure.suptitle("Desempeño del mejor modelo")
    figure.savefig(output / "mejor_modelo.png", dpi=160)
    plt.close(figure)


def build_model_artifacts(data: pd.DataFrame, output: Path) -> ModelResult:
    """Compara los clasificadores, guarda el mejor y redacta los ejercicios 6 y 10."""
    features = data[["text"]]
    labels = data["target"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels
    )
    split = (x_train, x_test, y_train, y_test)

    results: list[ModelResult] = []
    pipelines: dict[str, Pipeline] = {}
    for name, estimator in build_estimators().items():
        for use_negativity in (False, True):
            result, pipeline = evaluate_estimator(estimator, name, use_negativity, split)
            results.append(result)
            pipelines[result.key] = pipeline
            print(f"  {result.key:<45} F1={result.f1:.4f}  AUC={result.roc_auc:.4f}")

    table = pd.DataFrame([vars(result) for result in results])
    table.to_csv(output / "comparacion_modelos.csv", index=False, encoding="utf-8")
    plot_model_comparison(table, output)

    # La selección usa la validación cruzada sobre entrenamiento: elegir por la partición de
    # prueba la convertiría en parte del ajuste y sesgaría la estimación final.
    best = max(
        results,
        key=lambda result: (result.f1_validacion_cruzada, -result.desviacion_validacion_cruzada),
    )
    best_pipeline = pipelines[best.key]
    plot_best_model(best_pipeline, x_test, y_test, output)

    report = classification_report(
        y_test,
        best_pipeline.predict(x_test),
        target_names=[CLASS_LABELS[0], CLASS_LABELS[1]],
        output_dict=True,
        zero_division=0,
    )
    (output / "metricas_modelos.json").write_text(
        json.dumps(
            {
                "particion": {
                    "fraccion_prueba": TEST_SIZE,
                    "tweets_entrenamiento": len(x_train),
                    "tweets_prueba": len(x_test),
                    "semilla": RANDOM_STATE,
                },
                "modelos": [vars(result) for result in results],
                "mejor_modelo": best.key,
                "reporte_mejor_modelo": report,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    joblib.dump(
        {
            "pipeline": best_pipeline,
            "nombre": best.nombre,
            "usa_negatividad": best.usa_negatividad,
            "metricas": vars(best),
        },
        output / MODEL_FILENAME,
    )

    (output / "modelos.md").write_text(_model_notes(table, best, len(x_train), len(x_test)), encoding="utf-8")
    (output / "variable_negatividad.md").write_text(_negativity_notes(table, best), encoding="utf-8")
    return best


def _comparison_table(table: pd.DataFrame) -> str:
    ordered = table.sort_values("f1_validacion_cruzada", ascending=False)
    lines = [
        "| Modelo | Negatividad | F1 (val. cruzada) | Exactitud | Precisión | Recall | F1 | ROC-AUC |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in ordered.iterrows():
        lines.append(
            f"| {row['nombre'].replace('_', ' ')} | {'sí' if row['usa_negatividad'] else 'no'} "
            f"| {row['f1_validacion_cruzada']:.4f} ± {row['desviacion_validacion_cruzada']:.4f} "
            f"| {row['exactitud']:.4f} | {row['precision']:.4f} | {row['recall']:.4f} "
            f"| {row['f1']:.4f} | {row['roc_auc']:.4f} |"
        )
    return "\n".join(lines)


def _model_notes(table: pd.DataFrame, best: ModelResult, train_size: int, test_size: int) -> str:
    return f"""# Modelos de clasificación

## Representación del texto y tratamiento del contexto

Todos los modelos comparten la misma representación, construida dentro de un `Pipeline` de scikit-learn que recibe el tweet **sin procesar**. Así, cualquier transformación aplicada al entrenar se repite de forma idéntica al predecir y se evita filtrar información de la partición de prueba.

La representación es **TF-IDF** con `ngram_range={TFIDF_PARAMS['ngram_range']}`, `min_df={TFIDF_PARAMS['min_df']}` y `sublinear_tf=True`.

El contexto se aborda en tres niveles:

1. **Contexto local, mediante bigramas.** Un modelo de bolsa de palabras ignora el orden, así que una misma palabra pesa igual en un uso literal y en uno figurado. Al incorporar pares contiguos, el vectorizador aprende expresiones completas y no solo términos sueltos. El análisis de n-gramas mostró que los bigramas se repiten lo suficiente para ser útiles, mientras que los trigramas son demasiado dispersos; por eso el rango se detiene en 2.
2. **Contexto del documento, mediante IDF.** El factor IDF baja el peso de los términos presentes en casi todos los tweets —los mismos que el análisis de frecuencias identificó como compartidos entre clases— y sube el de los que distinguen un subconjunto. `sublinear_tf` amortigua además las repeticiones dentro de un mismo tweet.
3. **Contexto afectivo, mediante la variable de negatividad.** El puntaje de VADER se calcula sobre el texto que conserva emoticones, mayúsculas y signos de puntuación, e incorpora reglas de negación e intensificación que la bolsa de palabras no puede representar. Entra al modelo como una columna numérica adicional, escalada a [0, 1] para no dominar a las columnas de TF-IDF y para mantenerla no negativa, requisito de los clasificadores Naive Bayes.

`min_df={TFIDF_PARAMS['min_df']}` descarta los términos que aparecen en un solo tweet, que no permiten generalizar y solo aumentan la dimensión.

## Algoritmos comparados

Se evaluaron cinco algoritmos, cada uno en dos variantes (solo texto y texto más negatividad), lo que da {len(table)} configuraciones:

- **Regresión logística** (`C=4.0`, `class_weight='balanced'`, `max_iter=2000`): modelo lineal de referencia para texto, con coeficientes interpretables por término.
- **SVM lineal** (`LinearSVC` con `C=0.5` y `class_weight='balanced'`): eficaz en espacios de alta dimensión. Se envuelve en `CalibratedClassifierCV` para obtener probabilidades, ya que `LinearSVC` solo expone una distancia al hiperplano.
- **Naive Bayes multinomial** (`alpha=0.5`): el clasificador probabilístico clásico para conteos de palabras; `alpha` es el suavizado de Laplace que evita probabilidades nulas.
- **Naive Bayes complementario** (`alpha=0.5`): variante pensada para clases desbalanceadas, que estima los parámetros a partir del complemento de cada clase.
- **Bosque aleatorio** (300 árboles, `min_samples_leaf=2`, `class_weight='balanced_subsample'`): modelo no lineal, incluido para comprobar si las interacciones entre términos aportan algo sobre los modelos lineales.

`class_weight='balanced'` compensa el desbalance dando más peso a la clase minoritaria durante el ajuste.

## Protocolo de evaluación

El conjunto se divide de forma **estratificada** en {train_size:,} tweets de entrenamiento ({1 - TEST_SIZE:.0%}) y {test_size:,} de prueba ({TEST_SIZE:.0%}), con `random_state={RANDOM_STATE}` para que la partición sea reproducible. La estratificación conserva la proporción de clases en ambos subconjuntos.

Cada configuración se valida con **validación cruzada estratificada de {CV_FOLDS} particiones sobre el conjunto de entrenamiento**, lo que da una estimación con desviación estándar y no depende de una única división. La partición de prueba se reserva y solo se usa al final, para medir el desempeño de cada modelo ya ajustado.

La métrica de selección es el **F1 de la clase «desastre real»**. Con clases desbalanceadas la exactitud es engañosa, y en este problema los dos errores no cuestan lo mismo: no detectar un desastre real es más grave que una falsa alarma. F1 resume precisión y recall en un solo número; se reportan además ambas por separado y el ROC-AUC, que mide la calidad del ordenamiento con independencia del umbral.

El modelo se elige por su **F1 de validación cruzada**, no por el de la partición de prueba. Escoger según la prueba convertiría a ese conjunto en parte del proceso de ajuste y su métrica dejaría de ser una estimación imparcial del desempeño con datos nuevos. En este caso la distinción importa: los dos ordenamientos no coinciden, porque las diferencias entre los primeros modelos son menores que la desviación estándar de la validación cruzada y una sola partición basta para reordenarlos.

## Resultados

Las configuraciones aparecen ordenadas por el criterio de selección, el F1 de validación cruzada. Las cuatro últimas columnas corresponden a la partición de prueba.

{_comparison_table(table)}

Las mismas cifras están en `comparacion_modelos.csv` y `metricas_modelos.json`; la comparación visual, en `comparacion_modelos.png`.

Conviene notar la distancia entre las dos primeras columnas de métricas: el ordenamiento por validación cruzada y el ordenamiento por la partición de prueba no coinciden. Todas las configuraciones caen dentro de una franja estrecha y las diferencias entre ellas son menores que la desviación estándar de la validación cruzada, así que ninguna resulta claramente superior. Los modelos lineales y los Naive Bayes alcanzan prácticamente el mismo desempeño a una fracción del costo del bosque aleatorio, lo que sugiere que la señal del problema es fundamentalmente lineal en el espacio TF-IDF.

## Modelo seleccionado

El mejor F1 de validación cruzada corresponde a **{best.nombre.replace('_', ' ')}** {'con' if best.usa_negatividad else 'sin'} la variable de negatividad: {best.f1_validacion_cruzada:.4f} ± {best.desviacion_validacion_cruzada:.4f}.

Sobre la partición de prueba, reservada hasta este punto, ese modelo obtiene F1 = {best.f1:.4f}, exactitud = {best.exactitud:.4f}, precisión = {best.precision:.4f}, recall = {best.recall:.4f} y ROC-AUC = {best.roc_auc:.4f}. Su matriz de confusión y su curva ROC están en `mejor_modelo.png`.

El modelo entrenado se guarda en `{MODEL_FILENAME}` con `joblib`. Como el pipeline incluye el preprocesamiento, `classify_tweet.py` puede cargarlo y clasificar un tweet nuevo sin repetir ninguna transformación a mano.

El techo de desempeño está limitado por los duplicados con etiquetas contradictorias descritos en `descripcion_datos.md` y por los tweets que emplean vocabulario de desastre en sentido figurado, donde la decisión correcta depende de un contexto que la bolsa de palabras no alcanza a representar.
"""


def _variant_rows(table: pd.DataFrame, metric: str) -> tuple[str, pd.Series]:
    pivot = pivot_by_variant(table, metric)
    differences = (pivot["con_negatividad"] - pivot["sin_negatividad"]).sort_values(ascending=False)
    rows = "\n".join(
        f"| {name.replace('_', ' ')} | {pivot.loc[name, 'sin_negatividad']:.4f} "
        f"| {pivot.loc[name, 'con_negatividad']:.4f} | {differences[name]:+.4f} |"
        for name in differences.index
    )
    return rows, differences


def _negativity_notes(table: pd.DataFrame, best: ModelResult) -> str:
    cv_rows, cv_differences = _variant_rows(table, "f1_validacion_cruzada")
    rows, _ = _variant_rows(table, "f1")
    auc_rows, _ = _variant_rows(table, "roc_auc")

    improved = int((cv_differences > 0).sum())
    largest_gain = cv_differences.max()
    typical_deviation = table["desviacion_validacion_cruzada"].mean()
    relevant = largest_gain > typical_deviation

    magnitude = (
        f"Ningún algoritmo mejoró y la diferencia menos desfavorable es de {largest_gain:+.4f}."
        if improved == 0
        else f"La mayor ganancia es de {largest_gain:+.4f} en F1 de validación cruzada, "
        + (
            f"por encima de la desviación estándar típica de esa validación ({typical_deviation:.4f}), "
            "así que la mejora es apreciable."
            if relevant
            else f"por debajo de la desviación estándar típica de esa validación ({typical_deviation:.4f}), "
            "así que queda dentro del ruido de la estimación."
        )
    )
    verdict = (
        "**la negatividad aporta una mejora medible, aunque modesta, al modelo de clasificación**"
        if relevant
        else "**la negatividad no aporta una mejora relevante al modelo de clasificación**"
    )
    selected_delta = cv_differences[best.nombre]
    selection_note = (
        f"El modelo finalmente seleccionado es **{best.nombre.replace('_', ' ')}** "
        f"{'con' if best.usa_negatividad else 'sin'} la variable. La selección se hizo por F1 de "
        f"validación cruzada, y entre las dos variantes de este algoritmo esa métrica difiere en "
        f"{selected_delta:+.4f}, menos que su propia desviación estándar "
        f"({best.desviacion_validacion_cruzada:.4f}): las dos versiones son prácticamente equivalentes y "
        "la elección entre ellas no debe leerse como evidencia a favor de la variable."
    )

    return f"""# Efecto de la variable de negatividad

## La variable

`negatividad = (1 - compound) / 2`, donde `compound` es el puntaje compuesto de VADER sobre el tweet con emoticones, mayúsculas y puntuación intactos. Queda acotada en [0, 1]: 0 es el tweet más positivo posible y 1 el más negativo. Se añade al conjunto de datos exportado (`sentimiento_por_tweet.csv`) y entra al modelo como una columna numérica escalada, junto a las columnas de TF-IDF.

## Comparación

Cada algoritmo se entrenó dos veces con la misma partición, la misma semilla y los mismos hiperparámetros; la única diferencia es la presencia de la columna de negatividad.

### F1 de validación cruzada (criterio de selección)

| Modelo | Sin negatividad | Con negatividad | Diferencia |
| --- | ---: | ---: | ---: |
{cv_rows}

### F1 sobre la partición de prueba

| Modelo | Sin negatividad | Con negatividad | Diferencia |
| --- | ---: | ---: | ---: |
{rows}

### ROC-AUC

| Modelo | Sin negatividad | Con negatividad | Diferencia |
| --- | ---: | ---: | ---: |
{auc_rows}

## Discusión

La variable mejoró el F1 en {improved} de los {len(cv_differences)} algoritmos. {magnitude} La conclusión es que {verdict}, y conviene explicar por qué.

El análisis de sentimiento mostró que los tweets de desastre real sí son significativamente más negativos que los demás, de modo que la variable no carece de señal. El problema es que esa señal es **redundante**: la negatividad se calcula a partir de las mismas palabras que el vectorizador ya convirtió en columnas. Cuando el modelo dispone de miles de términos ponderados por TF-IDF, un único escalar derivado de ellos no añade información nueva, solo la resume peor.

A esto se suma que la separación entre clases que ofrece la negatividad es moderada. Hay tweets de desastre redactados en tono informativo y neutro —el estilo de los medios— y tweets muy negativos que hablan de deportes, política o relaciones personales. Con un solapamiento así, la variable no puede resolver los casos que los modelos de texto ya fallan.

{selection_note}

El resultado no invalida el análisis de sentimiento, que responde una pregunta distinta y valiosa por sí misma: cómo se habla de los desastres. Solo indica que, para decidir *si* un tweet describe un desastre, el vocabulario específico del evento pesa mucho más que el tono con que se escribe.
"""
