# Reconocimiento de imágenes con una CNN (PyTorch)

Red neuronal convolucional que reconoce **5 tipos de flores** a partir de fotografías reales, con gráficas que muestran época a época si la red **mejora o empeora**.

Sigue el enfoque de las sesiones de clase: preparación de imágenes y `ImageFolder` (sesión 1), CNN desde cero (sesión 2) y *data augmentation* + *transfer learning* con ResNet18 (sesión 3).

## Contenido

| Archivo / carpeta | Qué es |
|---|---|
| `mi_dataset/` | **Base de datos** lista para usar: 3.075 fotos revisadas, 5 clases, separadas en `train/` `val/` `test/` |
| `entrenar.py` | Script de entrenamiento. **Las variables de configuración están al principio** |
| `entrenamiento.ipynb` | Notebook guiado paso a paso, con las gráficas actualizándose en directo |
| `predecir.py` | Clasifica fotos nuevas con el modelo entrenado |
| `preparar_dataset.py` | Regenera `mi_dataset/` desde la fuente original aplicando las correcciones (no hace falta ejecutarlo) |
| `correcciones_dataset.csv` | Lista de imágenes eliminadas o cambiadas de clase, con el motivo |
| `revisar_dataset.py` | Genera hojas de miniaturas numeradas para buscar imágenes mal etiquetadas |
| `analizar_dataset.py` | Busca imágenes duplicadas (idénticas), dañadas o demasiado pequeñas |
| `informe_proyecto.pdf` | Informe: ruta seguida, comparación de experimentos y análisis del mejor entrenamiento (EfficientNet-B3, 96,7 %) |
| `resultados/` | Una subcarpeta por experimento + `experimentos.csv` y `comparativa.png` |

## La base de datos

Fotografías reales de Flickr del conjunto público *Flower Photos* de TensorFlow, licencia **CC-BY 2.0** (autores en `mi_dataset/LICENCIA_IMAGENES.txt`). Recortadas a 160×160 px y separadas por clase **antes** de cualquier transformación (70 / 15 / 15 %).

| Clase | train | val | test | total |
|---|---:|---:|---:|---:|
| diente_de_leon | 572 | 122 | 122 | 816 |
| girasol | 398 | 85 | 85 | 568 |
| margarita | 378 | 81 | 81 | 540 |
| rosa | 337 | 71 | 71 | 479 |
| tulipan | 472 | 100 | 100 | 672 |
| **Total** | **2.157** | **459** | **459** | **3.075** |

### Limpieza de la base de datos

El conjunto original (3.670 fotos) tiene bastantes imágenes mal etiquetadas. Se revisaron todas a mano y se **eliminaron 595** y se **cambiaron de clase 2**. Cada caso está en `correcciones_dataset.csv` con su motivo:

- otras especies de flor: gerberas, osteospermum, ásteres, rudbeckias, jacintos, lirios, claveles, peonías, crisantemos…
- ramos mezclados con varias flores
- fotos donde lo principal es una persona, un animal, un paisaje o un objeto
- dibujos, pinturas, montajes digitales y rosas artificiales (tela, azúcar, cerámica, tatuajes)
- imágenes muy borrosas
- duplicados: la misma foto (a veces recoloreada) repetida, incluso entre train y test, lo que inflaba la nota de test. Por ejemplo, `15922772266_1167a06620.jpg` estaba a la vez en `rosa` y en `tulipan`.

**Si encuentras otra imagen mal puesta:**

```bash
python revisar_dataset.py --clase tulipan   # hojas numeradas en revision/ + revision/indice.csv
```

Busca el número de la imagen en `revision/indice.csv`, añade una fila a `correcciones_dataset.csv` (`tulipan,ARCHIVO.jpg,mover,rosa,es una rosa` o `tulipan,ARCHIVO.jpg,eliminar,,motivo`) y regenera:

```bash
python preparar_dataset.py
```

Para comprobar que no hay archivos repetidos, dañados o demasiado pequeños:

```bash
python analizar_dataset.py
```


```text
mi_dataset/
├── train/
│   ├── diente_de_leon/  girasol/  margarita/  rosa/  tulipan/
├── val/
│   └── (mismas clases)
└── test/
    └── (mismas clases)
```

Para usar **otras imágenes**, basta con crear la misma estructura de carpetas con vuestras clases (4–10 clases, ≥100 imágenes por clase) y pasarla con `--carpeta-datos` (o cambiando `CARPETA_DATOS`).

## Instalación

```bash
pip install -r requirements.txt
```

Con GPU NVIDIA, instala la variante CUDA de PyTorch desde https://pytorch.org/get-started/locally/. En CPU funciona igual, solo más lento (~1 min por época con la CNN propia).

## Entrenar y probar configuraciones

Todas las variables del entrenamiento están **al principio de `entrenar.py`**, en el bloque `CONFIGURACIÓN`:

```python
NOMBRE_EXPERIMENTO = ""           # etiqueta para reconocerlo, p. ej. "dropout_02"
TAMANO_IMAGEN = 224               # lado en píxeles
AUMENTO_DATOS = True              # data augmentation en entrenamiento
MODELO = "cnn"                    # "cnn" (desde cero), "resnet18" o "efficientnet_b0".."efficientnet_b3"
FILTROS = [32, 64, 128, 256, 512] # solo cnn: filtros de cada bloque conv
NEURONAS_DENSA = 256
DROPOUT = 0.35
CAPAS_ENTRENABLES_RESNET = "layer4"  # solo resnet18: "fc", "layer4" o "todo"
BLOQUES_ENTRENABLES_EFFICIENTNET = 2  # solo efficientnet: bloques finales reentrenados (0-9)
EPOCAS = 15
BATCH = 32
LEARNING_RATE = 5e-4
OPTIMIZADOR = "adamw"             # "adam", "adamw" o "sgd"
WEIGHT_DECAY = 1e-4
PACIENCIA = 5                     # parada temprana (0 = desactivada)
REDUCIR_LR = True
...
```

Cambia los valores y ejecuta:

```bash
python entrenar.py
```

También puedes cambiar cualquier variable desde la terminal sin editar el archivo (nombre en minúsculas y con guiones):

```bash
python entrenar.py --learning-rate 3e-4 --dropout 0.2 --nombre-experimento lr_bajo
```

```bash
python entrenar.py --modelo resnet18 --tamano-imagen 160 --epocas 10 --nombre-experimento resnet
```

### Transfer learning con EfficientNet

EfficientNet es una familia de redes preentrenadas en ImageNet que consigue mucha precisión con pocos parámetros (escala a la vez profundidad, anchura y resolución). Hay cuatro tamaños: `efficientnet_b0` (5,3 M parámetros, la más rápida) hasta `efficientnet_b3` (12,2 M).

```bash
python entrenar.py --modelo efficientnet_b0 --tamano-imagen 224 --epocas 15 --nombre-experimento effnet_b0
```

- Su parte convolucional tiene **9 bloques**. Se congelan todos menos los `BLOQUES_ENTRENABLES_EFFICIENTNET` últimos y se añade un clasificador nuevo (dropout + capa de 5 salidas):

  | `BLOQUES_ENTRENABLES_EFFICIENTNET` | Qué se entrena (b0) | Parámetros entrenables |
  |---|---|---:|
  | `0` | Solo el clasificador nuevo (extractor de características) | 6 mil |
  | `2` (por defecto) | Clasificador + 2 últimos bloques (*fine-tuning* parcial) | 1,1 M |
  | `5` | Clasificador + 5 últimos bloques | 3,9 M |
  | `9` | Toda la red | 4,0 M |

- Usa la **normalización de ImageNet** (media `[0.485, 0.456, 0.406]`, desviación `[0.229, 0.224, 0.225]`), que es con la que se preentrenó la red; la `cnn` propia usa en cambio la media y desviación calculadas sobre las imágenes de `train`. Se elige sola y queda guardada en el `config.json` de cada experimento, de donde la lee `predecir.py`.
- La parte preentrenada aprende con un `LEARNING_RATE` 10 veces menor que el clasificador, y sus BatchNorm congeladas conservan las estadísticas de ImageNet.
- Funciona mejor con `TAMANO_IMAGEN` entre 192 y 224. En CPU es bastante más lenta que la CNN propia; con GPU (CUDA) se nota mucho.
- La primera vez descarga los pesos preentrenados (b0: ~21 MB) desde `download.pytorch.org`.

Para compararlas en una sola ejecución:

```python
PROBAR_VARIAS = [
    {"NOMBRE_EXPERIMENTO": "effnet_solo_cabeza", "MODELO": "efficientnet_b0", "TAMANO_IMAGEN": 224, "BLOQUES_ENTRENABLES_EFFICIENTNET": 0},
    {"NOMBRE_EXPERIMENTO": "effnet_2_bloques",   "MODELO": "efficientnet_b0", "TAMANO_IMAGEN": 224, "BLOQUES_ENTRENABLES_EFFICIENTNET": 2},
    {"NOMBRE_EXPERIMENTO": "resnet18",           "MODELO": "resnet18",        "TAMANO_IMAGEN": 224},
]
```

**Varios experimentos seguidos:** rellena la lista `PROBAR_VARIAS` (debajo de la configuración). Cada elemento indica solo lo que cambia; se entrenan uno detrás de otro:

```python
PROBAR_VARIAS = [
    {"NOMBRE_EXPERIMENTO": "lr_alto",     "LEARNING_RATE": 3e-3},
    {"NOMBRE_EXPERIMENTO": "sin_dropout", "DROPOUT": 0.0},
    {"NOMBRE_EXPERIMENTO": "sin_aumento", "AUMENTO_DATOS": False},
]
```

En el notebook `entrenamiento.ipynb` la configuración es la **primera celda**: cámbiala y ejecuta todo.

En la terminal, cada época indica si la validación **▲ MEJORA** o **▼ EMPEORA** y marca con ★ la mejor época, que es la que se guarda. Si paras con **Ctrl+C**, se evalúa y se guarda la mejor época conseguida hasta ese momento.

## Resultados: cada experimento se guarda aparte

Ninguna ejecución sobrescribe a otra:

```text
resultados/
├── experimentos.csv              una fila por experimento: configuración + resultados
├── comparativa.png               compara todos los experimentos
└── 2026-12-10_20-35-48_cnn/      una carpeta por experimento (fecha_modelo_nombre)
    ├── config.json               configuración usada y resultados
    ├── registro.txt              todo lo que salió por la terminal
    ├── curvas_entrenamiento.png  se actualiza al terminar cada época
    ├── historial.csv             métricas de cada época
    ├── matriz_confusion.png
    ├── predicciones.png
    └── mejor_modelo.pt           pesos de la mejor época
```

Al terminar cada entrenamiento se muestra el ranking de todos los experimentos y se actualiza `comparativa.png`.

### Gráficas de cada experimento

`curvas_entrenamiento.png` se reescribe **al terminar cada época**, así que se puede abrir mientras entrena para seguir el progreso.

![Curvas de entrenamiento](resultados/2026-12-10_20-35-48_cnn/curvas_entrenamiento.png)

1. **Loss** de entrenamiento y validación (más bajo = mejor).
2. **Accuracy** de entrenamiento y validación (más alto = mejor). La ★ marca la mejor época; la zona gris es la brecha train-val (si crece, hay **sobreajuste**).
3. **Cambio de accuracy en validación respecto a la época anterior**: barras **verdes ▲ = mejora**, barras **rojas ▼ = empeora**.

`matriz_confusion.png` muestra qué clases confunde la red en test, y `predicciones.png` ejemplos de test con su predicción (✔ acierto, ✘ fallo).

![Matriz de confusión](resultados/2026-12-10_20-35-48_cnn/matriz_confusion.png)

### Comparativa entre experimentos

`comparativa.png`: a la izquierda, la accuracy de validación por época de los últimos experimentos; a la derecha, el ranking por accuracy en test.

![Comparativa](resultados/comparativa.png)

### Cómo interpretar las curvas

| Lo que ves | Qué significa | Qué probar |
|---|---|---|
| Train y val suben juntas | La red aprende y generaliza | Más épocas |
| Train sube, val se estanca o baja, brecha creciente | Sobreajuste | `AUMENTO_DATOS = True`, más `DROPOUT` o `WEIGHT_DECAY` |
| Ambas bajas y planas | Subajuste | Más `EPOCAS`, más `FILTROS`, mayor `LEARNING_RATE` o un modelo preentrenado (`"resnet18"`, `"efficientnet_b0"`) |
| Muchas barras rojas alternando con verdes grandes | Entrenamiento inestable | Bajar `LEARNING_RATE`, subir `BATCH` |

## Predecir fotos nuevas

```bash
python predecir.py mi_foto.jpg
```

Por defecto usa el experimento con **mejor accuracy en test**. También: `--ultimo` (el último entrenado) o `--experimento 2026-12-10_20-35-48_cnn`.

Sin indicar fotos, elige al azar `--cantidad` imágenes (2 por defecto) de cada clase de `--dataset` (`mi_dataset/test` por defecto), para ver rápidamente cómo acierta el modelo:

```bash
python predecir.py
python predecir.py --cantidad 5 --dataset mi_dataset/val
```

```text
Modelo: 2026-12-10_20-35-48_cnn (accuracy en test: 82.57%)

mi_foto.jpg  ->  GIRASOL (97.7%)
   girasol          97.7%  █████████████████████████████
   tulipan           1.3%
   ...
```
