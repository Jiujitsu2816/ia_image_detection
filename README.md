# Reconocimiento de imágenes con una CNN (PyTorch)

Red neuronal convolucional que reconoce **5 tipos de flores** a partir de fotografías reales, con gráficas que muestran época a época si la red **mejora o empeora**.

Sigue el enfoque de las sesiones de clase: preparación de imágenes y `ImageFolder` (sesión 1), CNN desde cero (sesión 2) y *data augmentation* + *transfer learning* con ResNet18 (sesión 3).

## Contenido

| Archivo / carpeta | Qué es |
|---|---|
| `mi_dataset/` | **Base de datos** lista para usar: 3.670 fotos, 5 clases, separadas en `train/` `val/` `test/` |
| `entrenar.py` | Script de entrenamiento. **Las variables de configuración están al principio** |
| `entrenamiento.ipynb` | Notebook guiado paso a paso, con las gráficas actualizándose en directo |
| `predecir.py` | Clasifica fotos nuevas con el modelo entrenado |
| `preparar_dataset.py` | Regenera `mi_dataset/` desde la fuente original (no hace falta ejecutarlo) |
| `resultados/` | Una subcarpeta por experimento + `experimentos.csv` y `comparativa.png` |

## La base de datos

Fotografías reales de Flickr del conjunto público *Flower Photos* de TensorFlow, licencia **CC-BY 2.0** (autores en `mi_dataset/LICENCIA_IMAGENES.txt`). Recortadas a 160×160 px y separadas por clase **antes** de cualquier transformación (70 / 15 / 15 %).

| Clase | train | val | test |
|---|---:|---:|---:|
| diente_de_leon | 630 | 134 | 134 |
| girasol | 491 | 104 | 104 |
| margarita | 445 | 94 | 94 |
| rosa | 449 | 96 | 96 |
| tulipan | 561 | 119 | 119 |
| **Total** | **2.576** | **547** | **547** |

```text
mi_dataset/
├── train/
│   ├── diente_de_leon/  girasol/  margarita/  rosa/  tulipan/
├── val/
│   └── (mismas clases)
└── test/
    └── (mismas clases)
```

Para usar **otras imágenes**, basta con crear la misma estructura de carpetas con vuestras clases (4–10 clases, ≥100 imágenes por clase) y pasarla con `--datos`.

## Instalación

```bash
pip install -r requirements.txt
```

Con GPU NVIDIA, instala la variante CUDA de PyTorch desde https://pytorch.org/get-started/locally/. En CPU funciona igual, solo más lento (~1 min por época con la CNN propia).

## Entrenar y probar configuraciones

Todas las variables del entrenamiento están **al principio de `entrenar.py`**, en el bloque `CONFIGURACIÓN`:

```python
NOMBRE_EXPERIMENTO = ""           # etiqueta para reconocerlo, p. ej. "dropout_02"
TAMANO_IMAGEN = 128               # lado en píxeles
AUMENTO_DATOS = True              # data augmentation en entrenamiento
MODELO = "cnn"                    # "cnn" (desde cero) o "resnet18" (transfer learning)
FILTROS = [32, 64, 128, 256]      # solo cnn: filtros de cada bloque conv
NEURONAS_DENSA = 128
DROPOUT = 0.4
CAPAS_ENTRENABLES_RESNET = "layer4"  # solo resnet18: "fc", "layer4" o "todo"
EPOCAS = 30
BATCH = 32
LEARNING_RATE = 1e-3
OPTIMIZADOR = "adam"              # "adam", "adamw" o "sgd"
WEIGHT_DECAY = 1e-4
PACIENCIA = 8                     # parada temprana (0 = desactivada)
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
└── 2026-12-09_15-24-00_cnn/      una carpeta por experimento (fecha_modelo_nombre)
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

![Curvas de entrenamiento](resultados/2026-12-09_15-24-00_cnn/curvas_entrenamiento.png)

1. **Loss** de entrenamiento y validación (más bajo = mejor).
2. **Accuracy** de entrenamiento y validación (más alto = mejor). La ★ marca la mejor época; la zona gris es la brecha train-val (si crece, hay **sobreajuste**).
3. **Cambio de accuracy en validación respecto a la época anterior**: barras **verdes ▲ = mejora**, barras **rojas ▼ = empeora**.

`matriz_confusion.png` muestra qué clases confunde la red en test, y `predicciones.png` ejemplos de test con su predicción (✔ acierto, ✘ fallo).

![Matriz de confusión](resultados/2026-12-09_15-24-00_cnn/matriz_confusion.png)

### Comparativa entre experimentos

`comparativa.png`: a la izquierda, la accuracy de validación por época de los últimos experimentos; a la derecha, el ranking por accuracy en test.

![Comparativa](resultados/comparativa.png)

### Cómo interpretar las curvas

| Lo que ves | Qué significa | Qué probar |
|---|---|---|
| Train y val suben juntas | La red aprende y generaliza | Más épocas |
| Train sube, val se estanca o baja, brecha creciente | Sobreajuste | `AUMENTO_DATOS = True`, más `DROPOUT` o `WEIGHT_DECAY` |
| Ambas bajas y planas | Subajuste | Más `EPOCAS`, más `FILTROS`, mayor `LEARNING_RATE` o `MODELO = "resnet18"` |
| Muchas barras rojas alternando con verdes grandes | Entrenamiento inestable | Bajar `LEARNING_RATE`, subir `BATCH` |

## Predecir fotos nuevas

```bash
python predecir.py mi_foto.jpg
```

Por defecto usa el experimento con **mejor accuracy en test**. También: `--ultimo` (el último entrenado) o `--experimento 2026-12-09_15-24-00_cnn`.

```text
Modelo: 2026-12-09_15-24-00_cnn  (accuracy en test: 76.42%)

mi_foto.jpg  ->  GIRASOL (97.7%)
   girasol          97.7%  █████████████████████████████
   tulipan           1.3%
   ...
```
