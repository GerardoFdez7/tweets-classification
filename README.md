# Clasificación de mensajes sobre incidentes

Este proyecto explora mensajes cortos etiquetados según si describen un incidente real. Su alcance cubre la caracterización del conjunto de datos, la normalización del texto, el análisis de unigramas y bigramas, y un clasificador preliminar reproducible.

## Datos de entrada

Coloque el archivo `train.csv` en `data/train.csv`. Debe contener estas columnas:

| Columna | Descripción |
| --- | --- |
| `id` | Identificador técnico del registro. |
| `keyword` | Término asociado al mensaje; puede estar vacío. |
| `location` | Ubicación declarada; puede estar vacía. |
| `text` | Contenido del mensaje. |
| `target` | Etiqueta: `1` para incidente real y `0` en caso contrario. |

## Ejecución

Use Python 3.10 o superior e instale las dependencias:

```bash
python -m pip install -r requirements.txt
python text_mining_progress.py --input data/train.csv --output artifacts
```

Al terminar, `artifacts/` contendrá:

- `descripcion_datos.md`: tamaño, estructura, valores faltantes, duplicados y balance de clases.
- `preprocesamiento.md`: decisiones y justificación del tratamiento de texto.
- `unigramas_*.csv` y `bigramas_*.csv`: frecuencia y probabilidad condicional por clase.
- `modelo_preliminar.md` y `metricas_modelo_preliminar.json`: configuración y evaluación del modelo base.
- `frecuencias_unigramas.png` y `frecuencias_bigramas.png`: comparación visual de los términos más frecuentes.

Los archivos se regeneran en cada ejecución a partir del CSV, por lo que los resultados son trazables al conjunto de datos utilizado.
