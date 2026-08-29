# Clasificación de tweets sobre desastres

Laboratorio 5 de Data Science (CC3084, UVG). El proyecto aplica minería de texto y análisis de
sentimiento sobre el conjunto *Natural Language Processing with Disaster Tweets* para determinar si
un tweet se refiere a un desastre real.

El análisis cubre la descripción del conjunto, la limpieza del texto, las frecuencias y
probabilidades de n-gramas, el análisis exploratorio con nubes de palabras, el sentimiento de cada
tweet, la comparación de varios clasificadores y una función que clasifica tweets nuevos.

## Datos de entrada

Descargue `train.csv` de la
[competencia en Kaggle](https://www.kaggle.com/competitions/nlp-getting-started/data) y colóquelo en
`data/train.csv`. El archivo no se versiona. Debe tener estas columnas:

| Columna | Descripción |
| --- | --- |
| `id` | Identificador del tweet. |
| `keyword` | Palabra clave del tweet; puede estar vacía. |
| `location` | Ubicación declarada; puede estar vacía. |
| `text` | Texto del tweet. |
| `target` | Etiqueta: `1` para desastre real, `0` en caso contrario. |

El conjunto oficial tiene 7 613 filas, repartidas en 4 342 tweets que no describen un desastre y
3 271 que sí.

## Ejecución

Se requiere Python 3.10 o superior.

```bash
python -m pip install -r requirements.txt
python -c "import nltk; nltk.download('vader_lexicon')"
python main.py
```

El segundo comando descarga el léxico de VADER, que NLTK no incluye al instalarse. Sin él,
`main.py` se detiene con un mensaje que indica exactamente qué ejecutar.

La corrida completa entrena diez configuraciones de modelo y tarda algunos minutos. `main.py`
acepta `--input`, `--output` y `--top-n`; con los valores por defecto lee `data/train.csv` y escribe
en `artifacts/`, carpeta que tampoco se versiona porque se regenera por completo en cada ejecución.

Para clasificar un tweet nuevo, después de ejecutar `main.py`:

```bash
python classify_tweet.py "Forest fire near La Ronge Sask. Canada"
python classify_tweet.py    # modo interactivo
```

## Estructura

```
main.py                        Ejecuta el análisis completo
classify_tweet.py              Función y CLI para clasificar tweets nuevos
tweet_mining/
    data.py                    Carga y validación del CSV
    preprocessing.py           Limpieza del texto y su documentación
    exploration.py             Análisis exploratorio, cruces y nubes de palabras
    ngrams.py                  Frecuencias, probabilidades y términos discriminantes
    sentiment.py               Sentimiento con VADER y variable de negatividad
    modeling.py                Comparación de clasificadores y selección del mejor
```

## Resultados principales

Con el `train.csv` de la competencia, el mejor modelo por F1 de validación cruzada es **Naive Bayes
complementario** sobre TF-IDF de unigramas y bigramas, con la variable de negatividad:

| Métrica | Valor |
| --- | ---: |
| F1 en validación cruzada (5 particiones) | 0.7489 ± 0.0122 |
| F1 sobre la partición de prueba | 0.7677 |
| Exactitud | 0.8109 |
| Precisión | 0.8123 |
| Recall | 0.7278 |
| ROC-AUC | 0.8643 |

Tres conclusiones del análisis:

- **Los bigramas aportan contexto, los trigramas no.** Entre el 89 % y el 95 % de los trigramas,
  según la clase, aparecen una sola vez, así que sus probabilidades no se estiman de forma
  confiable. El vectorizador se limita a `ngram_range=(1, 2)`.
- **Los tweets de desastre real son significativamente más negativos** (U de Mann-Whitney,
  p ≈ 2e-83), pero con una probabilidad de superioridad de 0.63: el efecto existe y es moderado.
- **La variable de negatividad no mejora la clasificación de forma relevante.** Su señal es
  redundante con las columnas de TF-IDF, que ya provienen de las mismas palabras. El detalle está en
  `variable_negatividad.md`.

## Salidas

Los archivos `.md` contienen el análisis redactado y las tablas de cada sección; los `.csv`, los
datos completos, y los `.png`, las gráficas. Cada documento corresponde a un ejercicio del enunciado:

| Archivo | Ejercicio | Contenido |
| --- | :---: | --- |
| `descripcion_datos.md` | 2 | Tamaño, estructura, calidad y balance de clases. |
| `preprocesamiento.md` | 3 | Pasos de limpieza, módulos usados y su efecto sobre el corpus. |
| `ngramas.md` | 4 | Frecuencias y probabilidades de unigramas, bigramas y trigramas. |
| `analisis_exploratorio.md` | 5 | Cruces de la etiqueta con longitud, formato, `keyword` y `location`. |
| `modelos.md` | 6 | Algoritmos, parámetros, protocolo de evaluación y modelo seleccionado. |
| `funcion_clasificacion.md` | 7 | Uso y ejemplos de la función de clasificación. |
| `sentimiento.md` | 8 y 9 | Algoritmo de sentimiento, tweets extremos y comparación entre clases. |
| `variable_negatividad.md` | 10 | Efecto de la variable de negatividad en la clasificación. |

### Gráficas

| Archivo | Contenido |
| --- | --- |
| `distribucion_clases.png` | Balance de las dos clases. |
| `distribucion_longitudes.png` | Longitud de los tweets por clase. |
| `keywords_frecuentes.png` | Keywords más frecuentes y su reparto por clase. |
| `nube_palabras.png`, `nube_palabras_*.png` | Nubes de palabras por clase. |
| `frecuencias_unigramas.png`, `frecuencias_bigramas.png`, `frecuencias_trigramas.png` | N-gramas más frecuentes por clase. |
| `terminos_discriminantes.png` | Unigramas con mayor log-odds entre clases. |
| `sentimiento.png` | Distribución del sentimiento y de la negatividad. |
| `comparacion_modelos.png` | F1 de validación cruzada de las diez configuraciones. |
| `mejor_modelo.png` | Matriz de confusión y curva ROC del modelo seleccionado. |

### Tablas y modelo

| Archivo | Contenido |
| --- | --- |
| `unigramas_*.csv`, `bigramas_*.csv`, `trigramas_*.csv` | N-gramas por clase con frecuencia y probabilidad. |
| `terminos_discriminantes.csv` | Log-odds de cada unigrama entre las dos clases. |
| `terminos_compartidos.csv` | Términos frecuentes en ambas clases. |
| `keywords_por_clase.csv` | Proporción de desastres reales por keyword. |
| `tweets_procesados.csv`, `sentimiento_por_tweet.csv` | Conjunto con las columnas derivadas. |
| `tweets_mas_negativos.csv`, `tweets_mas_positivos.csv` | Los diez tweets extremos de cada signo. |
| `comparacion_modelos.csv`, `metricas_modelos.json` | Métricas de todas las configuraciones. |
| `modelo_final.joblib` | Pipeline entrenado que usa `classify_tweet.py`. |

## Referencias

- Hutto, C. J., y Gilbert, E. (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis
  of Social Media Text*. ICWSM-14. Se usa a través de `nltk.sentiment.vader`.
- Jurafsky, D., y Martin, J. H. *Speech and Language Processing*, capítulo de n-gramas.
  https://web.stanford.edu/~jurafsky/slp3/
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825-2830.
- Mueller, A. *WordCloud for Python*. https://github.com/amueller/word_cloud
