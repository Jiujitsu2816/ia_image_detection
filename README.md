# Reconocimiento de imágenes con una CNN (PyTorch)

Red neuronal convolucional que reconoce **5 tipos de flores** a partir de fotografías reales, con gráficas que muestran época a época si la red **mejora o empeora**.

Sigue el enfoque de las sesiones de clase: preparación de imágenes y `ImageFolder` (sesión 1), CNN desde cero (sesión 2) y *data augmentation* + *transfer learning* con ResNet18 (sesión 3).

## Contenido

| Archivo / carpeta | Qué es |
|---|---|
| `mi_dataset/` | **Base de datos** lista para usar: 3.670 fotos, 5 clases, separadas en `train/` `val/` `test/` |
| `entrenar.py` | Script de entrenamiento: datos, modelos, bucle de entrenamiento y gráficas |
| `entrenamiento.ipynb` | Notebook guiado paso a paso, con las gráficas actualizándose en directo |
| `predecir.py` | Clasifica fotos nuevas con el modelo entrenado |
| `preparar_dataset.py` | Regenera `mi_dataset/` desde la fuente original (no hace falta ejecutarlo) |
| `resultados/` | Gráficas, historial y pesos del modelo tras entrenar |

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

## Entrenar

**Opción A – CNN propia desde cero** (4 bloques Conv-BatchNorm-ReLU-MaxPool + Dropout):

```bash
python entrenar.py
```

**Opción B – Transfer learning con ResNet18 preentrenada** (descarga ~45 MB de pesos la primera vez; suele dar mejor accuracy):

```bash
python entrenar.py --modelo resnet18 --epocas 10
```

Parámetros útiles: `--epocas 30`, `--lr 5e-4`, `--batch 16`, `--sin-aumento` (desactiva data augmentation, útil para comparar), `--paciencia 0` (desactiva la parada temprana), `--datos otra_carpeta`.

O abre el notebook:

```bash
jupyter notebook entrenamiento.ipynb
```

En la terminal, cada época indica si la validación **▲ MEJORA** o **▼ EMPEORA** y marca con ★ la mejor época, que es la que se guarda.

## Gráficas

Todas se guardan en `resultados/<modelo>/`. `curvas_entrenamiento.png` se reescribe **al terminar cada época**, así que se puede abrir mientras entrena para seguir el progreso.

![Curvas de entrenamiento](resultados/cnn/curvas_entrenamiento.png)

1. **Loss** de entrenamiento y validación (más bajo = mejor).
2. **Accuracy** de entrenamiento y validación (más alto = mejor). La ★ marca la mejor época; la zona gris es la brecha train-val (si crece, hay **sobreajuste**).
3. **Cambio de accuracy en validación respecto a la época anterior**: barras **verdes ▲ = mejora**, barras **rojas ▼ = empeora**.

Al terminar también se generan:

- `matriz_confusion.png`: qué clases confunde la red en test.
- `predicciones.png`: ejemplos de test con su predicción (✔ acierto, ✘ fallo).
- `historial.csv`: todas las métricas por época.

![Matriz de confusión](resultados/cnn/matriz_confusion.png)

### Cómo interpretar las curvas

| Lo que ves | Qué significa | Qué probar |
|---|---|---|
| Train y val suben juntas | La red aprende y generaliza | Más épocas |
| Train sube, val se estanca o baja, brecha creciente | Sobreajuste | Más augmentation, más dropout, menos épocas |
| Ambas bajas y planas | Subajuste | Más épocas, mayor `--lr`, o `--modelo resnet18` |
| Muchas barras rojas alternando con verdes grandes | Entrenamiento inestable | Bajar `--lr`, subir `--batch` |

## Predecir fotos nuevas

```bash
python predecir.py mi_foto.jpg
```

```text
mi_foto.jpg  ->  GIRASOL (93.4%)
   girasol          93.4%  ████████████████████████████
   margarita         3.1%
   ...
```
