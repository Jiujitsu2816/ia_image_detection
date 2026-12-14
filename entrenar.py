"""
Entrena una red neuronal convolucional que reconoce imágenes de flores.

CÓMO SE USA
    1. Cambia las variables de la sección CONFIGURACIÓN (justo debajo).
    2. Ejecuta:  python entrenar.py
    3. Mira los resultados en  resultados/<fecha>_<modelo>_<nombre>/

También se puede cambiar cualquier variable desde la terminal sin editar el
archivo (el nombre de la opción es el de la variable en minúsculas y con guiones):
    python entrenar.py --epocas 10 --learning-rate 5e-4 --dropout 0.2
    python entrenar.py --modelo resnet18 --tamano-imagen 160 --nombre-experimento resnet
    python entrenar.py --modelo efficientnet_b0 --tamano-imagen 224 --nombre-experimento effnet

CADA EJECUCIÓN SE GUARDA EN SU PROPIA CARPETA (nunca se sobrescribe otra):
    resultados/
    ├── experimentos.csv         una fila por experimento: configuración y resultados
    ├── comparativa.png          compara todos los experimentos entre sí
    └── 2026-12-10_20-35-48_cnn_<nombre>/
        ├── config.json              configuración usada y resultados
        ├── registro.txt             lo que se mostró en la terminal
        ├── curvas_entrenamiento.png se actualiza al terminar cada época
        ├── historial.csv            métricas de cada época (se actualiza cada época)
        ├── matriz_confusion.png     qué clases confunde la red (test)
        ├── predicciones.png         ejemplos de test con la predicción
        └── mejor_modelo.pt          pesos de la mejor época (para predecir.py)

Si paras el entrenamiento con Ctrl+C, se evalúa y se guarda la mejor época
conseguida hasta ese momento.
"""

# ==========================================================================
#  CONFIGURACIÓN DEL ENTRENAMIENTO  ·  cambia estos valores y ejecuta el script
# ==========================================================================

# --- Experimento
NOMBRE_EXPERIMENTO = "pruebaEFI3"           # etiqueta para reconocerlo, p. ej. "dropout_02" ("" = sin etiqueta)

# --- Datos
CARPETA_DATOS = "mi_dataset"      # carpeta con train/ val/ test/
TAMANO_IMAGEN = 224               # lado en píxeles (cnn: 64-224 · resnet18 y efficientnet: 160-224)
AUMENTO_DATOS = True              # data augmentation en entrenamiento (True / False)

# --- Modelo
MODELO = "efficientnet_b3"                    # "cnn" (desde cero) o, con transfer learning, "resnet18",
                                  # "efficientnet_b0", "efficientnet_b1", "efficientnet_b2" o "efficientnet_b3"
FILTROS = [32, 64, 128, 256, 512] # solo cnn: filtros de cada bloque conv (añade o quita bloques)
NEURONAS_DENSA = 256              # solo cnn: neuronas de la capa densa oculta
DROPOUT = 0.35                    # probabilidad de dropout (0 = sin dropout)
CAPAS_ENTRENABLES_RESNET = "layer4"  # solo resnet18: "fc" (solo la cabeza), "layer4" o "todo"
BLOQUES_ENTRENABLES_EFFICIENTNET = 2  # solo efficientnet: cuántos bloques finales se reentrenan
                                      # (0 = solo el clasificador nuevo · 9 = toda la red)

# --- Entrenamiento
EPOCAS = 25
BATCH = 75                       # imágenes por lote
LEARNING_RATE = 5e-4
OPTIMIZADOR = "adamw"              # "adam", "adamw" o "sgd"
WEIGHT_DECAY = 1e-4               # regularización L2 (0 = desactivada)
PACIENCIA = 5                     # parada temprana: épocas sin mejorar (0 = desactivada)
REDUCIR_LR = True                 # divide el LR entre 2 si la val loss no baja en 3 épocas
SEMILLA = 42                      # misma semilla = resultados repetibles
WORKERS = 4                       # procesos que cargan imágenes (0 si da problemas en Windows)

# --- Resultados
CARPETA_RESULTADOS = "resultados"

# --- Varios experimentos seguidos (opcional)
# Si esta lista no está vacía, se entrena un modelo por cada elemento. Cada
# elemento solo indica lo que cambia respecto a la configuración de arriba.
# Al terminar, mira resultados/comparativa.png y resultados/experimentos.csv.
PROBAR_VARIAS = [
    # {"NOMBRE_EXPERIMENTO": "lr_alto",    "LEARNING_RATE": 3e-3},
    # {"NOMBRE_EXPERIMENTO": "lr_bajo",    "LEARNING_RATE": 3e-4},
    # {"NOMBRE_EXPERIMENTO": "sin_dropout", "DROPOUT": 0.0},
    # {"NOMBRE_EXPERIMENTO": "sin_aumento", "AUMENTO_DATOS": False},
    # {"NOMBRE_EXPERIMENTO": "red_pequena", "FILTROS": [16, 32, 64]},
    # {"NOMBRE_EXPERIMENTO": "effnet_b0",  "MODELO": "efficientnet_b0", "TAMANO_IMAGEN": 224},
]

# ==========================================================================
#  A partir de aquí no hace falta tocar nada
# ==========================================================================

CLAVES_CONFIG = [
    "NOMBRE_EXPERIMENTO", "CARPETA_DATOS", "TAMANO_IMAGEN", "AUMENTO_DATOS",
    "MODELO", "FILTROS", "NEURONAS_DENSA", "DROPOUT", "CAPAS_ENTRENABLES_RESNET",
    "BLOQUES_ENTRENABLES_EFFICIENTNET",
    "EPOCAS", "BATCH", "LEARNING_RATE", "OPTIMIZADOR", "WEIGHT_DECAY", "PACIENCIA",
    "REDUCIR_LR", "SEMILLA", "WORKERS", "CARPETA_RESULTADOS",
]

import argparse
import csv
import json
import random
import re
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # guarda las figuras en archivo (funciona sin pantalla)
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# Normalización de las imágenes (media y desviación típica de cada canal RGB).
# - cnn: se calcula a partir de las imágenes de train (calcular_estadisticas).
# - resnet18 / efficientnet: la de ImageNet, que es con la que se preentrenaron.
# preparar_normalizacion(cfg) elige la adecuada antes de cargar los datos.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MEAN = IMAGENET_MEAN
STD = IMAGENET_STD

# Colores de las gráficas
C_TRAIN = "#257de0"   # azul
C_VAL = "#f47230"     # naranja
C_MEJORA = "#0aac23"  # verde
C_EMPEORA = "#dc3c3d" # rojo
C_TEXTO = "#191919"
C_SECUNDARIO = "#666666"
C_REJILLA = "#e6e6e6"
# Un color por experimento en la gráfica comparativa (orden fijo, máx. 8)
C_SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
            "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

# Variantes de EfficientNet disponibles: (constructor, pesos preentrenados en ImageNet)
EFFICIENTNETS = {
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights),  # 5,3 M parámetros
    "efficientnet_b1": (models.efficientnet_b1, models.EfficientNet_B1_Weights),  # 7,8 M
    "efficientnet_b2": (models.efficientnet_b2, models.EfficientNet_B2_Weights),  # 9,1 M
    "efficientnet_b3": (models.efficientnet_b3, models.EfficientNet_B3_Weights),  # 12,2 M
}
MODELOS_VALIDOS = ["cnn", "resnet18", *EFFICIENTNETS]

COLUMNAS_EXPERIMENTOS = [
    "fecha", "carpeta", "nombre", "modelo", "tamano_imagen", "aumento_datos", "filtros",
    "neuronas_densa", "dropout", "capas_entrenables", "epocas", "epocas_hechas", "batch",
    "learning_rate", "optimizador", "weight_decay", "paciencia", "reducir_lr", "semilla",
    "mejor_epoca", "mejor_val_acc", "test_acc", "test_loss", "minutos", "estado",
]

#Normalización de imágenes con pytorch
def calcular_estadisticas(carpeta_train, workers=2):
    """
    Calcula la media y desviación estándar RGB del conjunto de entrenamiento.
    """

    dataset = datasets.ImageFolder(
        root=carpeta_train,
        transform=transforms.ToTensor()
    )

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=workers
    )

    suma = torch.zeros(3, dtype=torch.float64)
    suma_cuadrados = torch.zeros(3, dtype=torch.float64)
    total_pixeles = 0

    for imagenes, _ in dataloader:
        imagenes = imagenes.to(torch.float64)

        suma += imagenes.sum(dim=(0, 2, 3))
        suma_cuadrados += (imagenes ** 2).sum(dim=(0, 2, 3))

        total_pixeles += (
            imagenes.shape[0] *
            imagenes.shape[2] *
            imagenes.shape[3]
        )

    media = suma / total_pixeles

    varianza = suma_cuadrados / total_pixeles - media ** 2
    desviacion = torch.sqrt(varianza.clamp(min=0))

    return [round(x, 6) for x in media.tolist()], [round(x, 6) for x in desviacion.tolist()]


def preparar_normalizacion(cfg):
    """Fija MEAN y STD según el modelo y devuelve de dónde salen."""
    global MEAN, STD
    if cfg["MODELO"] == "cnn":
        MEAN, STD = calcular_estadisticas(Path(cfg["CARPETA_DATOS"]) / "train", cfg["WORKERS"])
        return "calculada sobre train"
    # Las redes preentrenadas esperan las imágenes normalizadas como en ImageNet
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    return "ImageNet (modelo preentrenado)"


def config_por_defecto():
    """Diccionario con las variables de la sección CONFIGURACIÓN."""
    return {k: (list(globals()[k]) if isinstance(globals()[k], list) else globals()[k])
            for k in CLAVES_CONFIG}


def completar_config(config):
    """Rellena con los valores por defecto las claves que falten y valida."""
    cfg = config_por_defecto()
    desconocidas = set(config) - set(cfg)
    if desconocidas:
        raise ValueError(f"Variables de configuración desconocidas: {sorted(desconocidas)}")
    cfg.update(config)
    if cfg["MODELO"] not in MODELOS_VALIDOS:
        raise ValueError(f"MODELO debe ser uno de {MODELOS_VALIDOS}")
    if cfg["OPTIMIZADOR"] not in ("adam", "adamw", "sgd"):
        raise ValueError('OPTIMIZADOR debe ser "adam", "adamw" o "sgd"')
    if cfg["CAPAS_ENTRENABLES_RESNET"] not in ("fc", "layer4", "todo"):
        raise ValueError('CAPAS_ENTRENABLES_RESNET debe ser "fc", "layer4" o "todo"')
    bloques = cfg["BLOQUES_ENTRENABLES_EFFICIENTNET"]
    if not isinstance(bloques, int) or isinstance(bloques, bool) or not 0 <= bloques <= 9:
        raise ValueError("BLOQUES_ENTRENABLES_EFFICIENTNET debe ser un entero entre 0 y 9")
    return cfg


# --------------------------------------------------------------------------
# 1. Datos
# --------------------------------------------------------------------------
def crear_transformaciones(tam, aumento=True):
    """Data augmentation solo en entrenamiento; validación y test sin alterar."""
    if aumento:
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(tam, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.Resize((tam, tam)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    eval_tf = transforms.Compose([
        transforms.Resize((tam, tam)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf

def cargar_datos(carpeta, tam, batch, aumento=True, workers=2):
    """Usa la normalización actual (MEAN, STD): llama antes a preparar_normalizacion."""
    carpeta = Path(carpeta)
    train_tf, eval_tf = crear_transformaciones(tam, aumento)

    train_ds = datasets.ImageFolder(carpeta / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(carpeta / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(carpeta / "test", transform=eval_tf)

    assert train_ds.classes == val_ds.classes == test_ds.classes, \
        "Las carpetas train/val/test deben tener las mismas clases"

    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=workers)
    val_dl = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=workers)
    test_dl = DataLoader(test_ds, batch_size=batch, shuffle=False, num_workers=workers)

    return train_dl, val_dl, test_dl, train_ds.classes


# --------------------------------------------------------------------------
# 2. Modelos
# --------------------------------------------------------------------------
class CNNPropia(nn.Module):
    """CNN desde cero: un bloque Conv-BatchNorm-ReLU-MaxPool por cada valor de
    `filtros` (cada bloque divide el tamaño de la imagen entre 2) + clasificador."""

    def __init__(self, num_clases, filtros=(32, 64, 128, 256), neuronas_densa=128, dropout=0.4):
        super().__init__()

        def bloque(entrada, salida):
            return nn.Sequential(
                nn.Conv2d(entrada, salida, kernel_size=3, padding=1),
                nn.BatchNorm2d(salida),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        canales = [3] + list(filtros)
        self.features = nn.Sequential(
            *[bloque(canales[i], canales[i + 1]) for i in range(len(filtros))],
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(canales[-1], neuronas_densa),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(neuronas_densa, num_clases),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def crear_efficientnet(cfg, num_clases, preentrenado=True):
    """EfficientNet preentrenada en ImageNet (transfer learning).

    Su parte convolucional (modelo.features) tiene 9 bloques: la capa inicial,
    7 etapas MBConv y una conv 1x1 final. Se congelan todos salvo los
    BLOQUES_ENTRENABLES_EFFICIENTNET últimos y se pone un clasificador nuevo.
    """
    constructor, clase_pesos = EFFICIENTNETS[cfg["MODELO"]]
    modelo = constructor(weights=clase_pesos.DEFAULT if preentrenado else None)
    bloques = cfg["BLOQUES_ENTRENABLES_EFFICIENTNET"]
    primer_entrenable = len(modelo.features) - bloques
    for i, bloque in enumerate(modelo.features):
        for p in bloque.parameters():
            p.requires_grad = i >= primer_entrenable
    # Nuevo clasificador (siempre entrenable): dropout + capa final con una salida por clase
    entradas = modelo.classifier[-1].in_features
    modelo.classifier = nn.Sequential(nn.Dropout(cfg["DROPOUT"]), nn.Linear(entradas, num_clases))
    return modelo


def cabeza_del_modelo(modelo, cfg):
    """Capas nuevas añadidas sobre una red preentrenada (None si es la cnn propia)."""
    if cfg["MODELO"] == "resnet18":
        return modelo.fc
    if cfg["MODELO"] in EFFICIENTNETS:
        return modelo.classifier
    return None


def crear_modelo(cfg, num_clases, preentrenado=True):
    if cfg["MODELO"] == "cnn":
        return CNNPropia(num_clases, cfg["FILTROS"], cfg["NEURONAS_DENSA"], cfg["DROPOUT"])
    if cfg["MODELO"] in EFFICIENTNETS:
        return crear_efficientnet(cfg, num_clases, preentrenado)

    pesos = models.ResNet18_Weights.DEFAULT if preentrenado else None
    modelo = models.resnet18(weights=pesos)
    capas = cfg["CAPAS_ENTRENABLES_RESNET"]
    for nombre, p in modelo.named_parameters():
        p.requires_grad = capas == "todo" or (capas == "layer4" and nombre.startswith("layer4"))
    # Nueva cabeza (siempre entrenable). Con dropout opcional antes de la capa final.
    modelo.fc = nn.Sequential(nn.Dropout(cfg["DROPOUT"]),
                              nn.Linear(modelo.fc.in_features, num_clases))
    return modelo


def crear_optimizador(modelo, cfg):
    lr, wd = cfg["LEARNING_RATE"], cfg["WEIGHT_DECAY"]
    cabeza = cabeza_del_modelo(modelo, cfg)
    if cabeza is not None:
        # La parte preentrenada aprende 10 veces más despacio que la cabeza nueva.
        cabeza = list(cabeza.parameters())
        ids = {id(p) for p in cabeza}
        backbone = [p for p in modelo.parameters() if p.requires_grad and id(p) not in ids]
        grupos = [{"params": cabeza, "lr": lr}]
        if backbone:
            grupos.insert(0, {"params": backbone, "lr": lr / 10})
    else:
        grupos = [{"params": modelo.parameters(), "lr": lr}]

    if cfg["OPTIMIZADOR"] == "sgd":
        return torch.optim.SGD(grupos, lr=lr, momentum=0.9, weight_decay=wd)
    if cfg["OPTIMIZADOR"] == "adamw":
        return torch.optim.AdamW(grupos, lr=lr, weight_decay=wd)
    return torch.optim.Adam(grupos, lr=lr, weight_decay=wd)


# --------------------------------------------------------------------------
# 3. Entrenamiento
# --------------------------------------------------------------------------
class Registro:
    """Muestra los mensajes en pantalla y los guarda también en registro.txt."""

    def __init__(self, ruta):
        self.ruta = Path(ruta)

    def __call__(self, texto=""):
        print(texto, flush=True)
        with open(self.ruta, "a", encoding="utf-8") as f:
            f.write(texto + "\n")


def ejecutar_epoca(modelo, loader, criterio, device, optimizador=None):
    """Una pasada completa. Si hay optimizador entrena; si no, solo evalúa."""
    entrenando = optimizador is not None
    modelo.train(entrenando)
    if entrenando:
        # Transfer learning: las BatchNorm congeladas conservan las estadísticas de ImageNet
        for capa in modelo.modules():
            if isinstance(capa, nn.modules.batchnorm._BatchNorm) and not any(
                    p.requires_grad for p in capa.parameters()):
                capa.eval()
    perdida_total, aciertos, total = 0.0, 0, 0
    with torch.set_grad_enabled(entrenando):
        for imgs, etiquetas in loader:
            imgs, etiquetas = imgs.to(device), etiquetas.to(device)
            logits = modelo(imgs)
            perdida = criterio(logits, etiquetas)
            if entrenando:
                optimizador.zero_grad()
                perdida.backward()
                optimizador.step()
            perdida_total += perdida.item() * etiquetas.size(0)
            aciertos += (logits.argmax(1) == etiquetas).sum().item()
            total += etiquetas.size(0)
    return perdida_total / total, 100.0 * aciertos / total


def entrenar(modelo, train_dl, val_dl, device, cfg, carpeta, log=print, al_terminar_epoca=None):
    """Bucle de entrenamiento. Guarda los pesos de la mejor época en validación.

    Devuelve (historial, mejor_epoca, interrumpido)."""
    carpeta = Path(carpeta)
    criterio = nn.CrossEntropyLoss()
    optimizador = crear_optimizador(modelo, cfg)
    planificador = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizador, factor=0.5, patience=3)
                    if cfg["REDUCIR_LR"] else None)

    historial = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc", "lr", "segundos")}
    mejor_acc, mejor_epoca, sin_mejorar = -1.0, 0, 0
    ruta_modelo = carpeta / "mejor_modelo.pt"
    titulo = f"Entrenamiento · {carpeta.name}"
    interrumpido = False

    log(f"\n{'época':>5} | {'train loss':>10} {'train acc':>9} | {'val loss':>8} {'val acc':>8} | cambio")
    log("-" * 70)
    try:
        for epoca in range(1, cfg["EPOCAS"] + 1):
            t0 = time.time()
            tr_loss, tr_acc = ejecutar_epoca(modelo, train_dl, criterio, device, optimizador)
            va_loss, va_acc = ejecutar_epoca(modelo, val_dl, criterio, device)
            if planificador:
                planificador.step(va_loss)

            historial["train_loss"].append(tr_loss)
            historial["val_loss"].append(va_loss)
            historial["train_acc"].append(tr_acc)
            historial["val_acc"].append(va_acc)
            historial["lr"].append(optimizador.param_groups[-1]["lr"])
            historial["segundos"].append(time.time() - t0)

            if epoca == 1:
                cambio = "  (inicio)"
            else:
                delta = va_acc - historial["val_acc"][-2]
                cambio = (f"{'▲ MEJORA ' if delta > 0 else '▼ EMPEORA' if delta < 0 else '= IGUAL  '}"
                          f" {delta:+.2f} pts")

            if va_acc > mejor_acc:
                mejor_acc, mejor_epoca, sin_mejorar = va_acc, epoca, 0
                torch.save(modelo.state_dict(), ruta_modelo)
                cambio += "  ★ mejor hasta ahora (guardado)"
            else:
                sin_mejorar += 1

            log(f"{epoca:>5} | {tr_loss:>10.4f} {tr_acc:>8.2f}% | {va_loss:>8.4f} {va_acc:>7.2f}% | {cambio}")

            # Se guarda todo en cada época para poder seguirlo (y no perderlo si se corta)
            graficar_curvas(historial, carpeta / "curvas_entrenamiento.png", titulo=titulo)
            guardar_historial(historial, carpeta / "historial.csv")
            if al_terminar_epoca:
                al_terminar_epoca(historial)

            if cfg["PACIENCIA"] and sin_mejorar >= cfg["PACIENCIA"]:
                log(f"\nParada temprana: {cfg['PACIENCIA']} épocas seguidas sin mejorar en validación.")
                break
    except KeyboardInterrupt:
        interrumpido = True
        log("\nEntrenamiento interrumpido (Ctrl+C). Se guarda la mejor época conseguida.")

    if mejor_epoca == 0:
        raise RuntimeError("No se completó ninguna época: no hay resultados que guardar.")
    log(f"\nMejor época: {mejor_epoca} con {mejor_acc:.2f}% de accuracy en validación")
    modelo.load_state_dict(torch.load(ruta_modelo, map_location=device))
    return historial, mejor_epoca, interrumpido


# --------------------------------------------------------------------------
# 4. Gráficas
# --------------------------------------------------------------------------
def _estilo(ax, titulo, ylabel, xlabel="Época"):
    ax.set_title(titulo, loc="left", fontsize=12, color=C_TEXTO, fontweight="bold")
    ax.set_xlabel(xlabel, color=C_SECUNDARIO)
    ax.set_ylabel(ylabel, color=C_SECUNDARIO)
    ax.grid(True, color=C_REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#bbbbbb")
    ax.tick_params(colors=C_SECUNDARIO)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))


def graficar_curvas(historial, ruta=None, titulo="Entrenamiento"):
    """
    Tres paneles:
      1) Loss train vs validación
      2) Accuracy train vs validación (★ = mejor época, zona sombreada = brecha
         train-val, que si crece indica sobreajuste)
      3) Cambio de accuracy en validación respecto a la época anterior:
         barras verdes ▲ = mejora, barras rojas ▼ = empeora
    """
    ep = np.arange(1, len(historial["train_loss"]) + 1)
    va = np.array(historial["val_acc"])
    tr = np.array(historial["train_acc"])
    mejor = int(va.argmax())

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    # --- Loss
    ax = axes[0]
    ax.plot(ep, historial["train_loss"], "-o", color=C_TRAIN, lw=2, ms=5, label="Entrenamiento")
    ax.plot(ep, historial["val_loss"], "-o", color=C_VAL, lw=2, ms=5, label="Validación")
    _estilo(ax, "Loss (más bajo = mejor)", "Cross-entropy")
    ax.legend(frameon=False)

    # --- Accuracy
    ax = axes[1]
    ax.fill_between(ep, va, tr, where=tr >= va, color=C_SECUNDARIO, alpha=0.12,
                    label="Brecha train-val")
    ax.plot(ep, tr, "-o", color=C_TRAIN, lw=2, ms=5, label="Entrenamiento")
    ax.plot(ep, va, "-o", color=C_VAL, lw=2, ms=5, label="Validación")
    ax.plot(ep[mejor], va[mejor], marker="*", ms=18, color=C_VAL,
            markeredgecolor="white", markeredgewidth=1.5, zorder=5)
    ax.annotate(f"Mejor: {va[mejor]:.1f}%\n(época {ep[mejor]})", (ep[mejor], va[mejor]),
                textcoords="offset points", xytext=(0, -38), ha="center",
                fontsize=9, color=C_TEXTO,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    _estilo(ax, "Accuracy (más alto = mejor)", "Accuracy (%)")
    ax.legend(frameon=False, loc="lower right")

    # --- Mejora / empeoramiento
    ax = axes[2]
    if len(va) > 1:
        delta = np.diff(va)
        colores = [C_MEJORA if d > 0 else C_EMPEORA for d in delta]
        barras = ax.bar(ep[1:], delta, color=colores, width=0.7)
        for b, d in zip(barras, delta):
            simbolo = "▲" if d > 0 else "▼" if d < 0 else "="
            ax.annotate(f"{simbolo}{d:+.1f}", (b.get_x() + b.get_width() / 2, d),
                        textcoords="offset points", xytext=(0, 3 if d >= 0 else -11),
                        ha="center", fontsize=8 if len(delta) < 20 else 6, color=C_TEXTO)
        n_mej, n_emp = int((delta > 0).sum()), int((delta < 0).sum())
        lim = max(1.0, np.abs(delta).max() * 1.3)
        ax.set_ylim(-lim, lim)
        ax.text(0.01, 0.99, f"▲ mejora: {n_mej}", transform=ax.transAxes, ha="left", va="top",
                fontsize=10, color=C_MEJORA, fontweight="bold")
        ax.text(0.01, 0.01, f"▼ empeora: {n_emp}", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=10, color=C_EMPEORA, fontweight="bold")
    ax.axhline(0, color="#999999", lw=1)
    ax.set_xlim(0.5, max(len(va), 2) + 0.5)
    _estilo(ax, "Cambio en validación vs época anterior", "Puntos de accuracy")

    fig.suptitle(titulo, fontsize=14, color=C_TEXTO, x=0.01, ha="left")
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=120)
        plt.close(fig)
    return fig


@torch.no_grad()
def predecir_todo(modelo, loader, device):
    modelo.eval()
    preds, reales = [], []
    for imgs, etiquetas in loader:
        preds.append(modelo(imgs.to(device)).argmax(1).cpu())
        reales.append(etiquetas)
    return torch.cat(preds).numpy(), torch.cat(reales).numpy()


def graficar_matriz_confusion(preds, reales, clases, ruta=None):
    n = len(clases)
    matriz = np.zeros((n, n), dtype=int)
    for r, p in zip(reales, preds):
        matriz[r, p] += 1
    # Porcentaje por fila (qué % de cada clase real se predice como cada clase)
    pct = 100 * matriz / matriz.sum(1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    fig.colorbar(im, ax=ax, label="% de la clase real")
    ax.set(xticks=range(n), yticks=range(n), xticklabels=clases, yticklabels=clases,
           xlabel="Clase predicha", ylabel="Clase real")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{matriz[i, j]}\n{pct[i, j]:.0f}%", ha="center", va="center",
                    fontsize=9, color="white" if pct[i, j] > 55 else C_TEXTO)
    acc = 100 * np.trace(matriz) / matriz.sum()
    ax.set_title(f"Matriz de confusión (test) · accuracy {acc:.1f}%", loc="left",
                 fontweight="bold", color=C_TEXTO)
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=120)
        plt.close(fig)
    return fig, matriz


@torch.no_grad()
def graficar_predicciones(modelo, loader, clases, device, ruta=None, n=15):
    modelo.eval()
    ds = loader.dataset
    idx = np.random.RandomState(0).choice(len(ds), n, replace=False)
    imgs = torch.stack([ds[i][0] for i in idx])
    reales = [ds[i][1] for i in idx]
    probs = torch.softmax(modelo(imgs.to(device)), 1).cpu()
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)

    fig, axes = plt.subplots(3, 5, figsize=(14, 10.5))
    for ax, img, real, p in zip(axes.flat, imgs, reales, probs):
        pred = int(p.argmax())
        ok = pred == real
        ax.imshow((img * std + mean).clamp(0, 1).permute(1, 2, 0))
        ax.set_title(f"{'✔' if ok else '✘'} Pred: {clases[pred]} ({100 * p[pred]:.0f}%)\nReal: {clases[real]}",
                     fontsize=9, color=C_MEJORA if ok else C_EMPEORA)
        ax.axis("off")
    fig.suptitle("Predicciones sobre imágenes de test (✔ acierto · ✘ fallo)", fontsize=13)
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=110)
        plt.close(fig)
    return fig


def guardar_historial(historial, ruta):
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f)
        claves = list(historial)
        w.writerow(["epoca"] + claves)
        for i in range(len(historial["train_loss"])):
            w.writerow([i + 1] + [round(historial[k][i], 5) for k in claves])


def leer_historial(ruta):
    with open(ruta, newline="") as f:
        filas = list(csv.DictReader(f))
    return {k: [float(fila[k]) for fila in filas] for k in filas[0] if k != "epoca"} if filas else {}


# --------------------------------------------------------------------------
# 5. Registro y comparación de experimentos
# --------------------------------------------------------------------------
def leer_experimentos(carpeta_resultados):
    ruta = Path(carpeta_resultados) / "experimentos.csv"
    if not ruta.exists():
        return []
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def anadir_experimento(carpeta_resultados, fila):
    ruta = Path(carpeta_resultados) / "experimentos.csv"
    if ruta.exists():
        with open(ruta, newline="", encoding="utf-8") as f:
            cabecera = next(csv.reader(f), [])
        if cabecera != COLUMNAS_EXPERIMENTOS:
            # CSV de una versión anterior: se reescribe con las columnas actuales
            filas = leer_experimentos(carpeta_resultados)
            for antigua in filas:
                antigua.setdefault("capas_entrenables", antigua.pop("capas_resnet", ""))
            with open(ruta, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=COLUMNAS_EXPERIMENTOS)
                w.writeheader()
                w.writerows({k: antigua.get(k, "") for k in COLUMNAS_EXPERIMENTOS} for antigua in filas)
    nuevo = not ruta.exists()
    with open(ruta, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS_EXPERIMENTOS)
        if nuevo:
            w.writeheader()
        w.writerow({k: fila.get(k, "") for k in COLUMNAS_EXPERIMENTOS})


def _etiqueta(exp):
    """Nombre corto de un experimento para las gráficas."""
    hora = exp["fecha"][5:16].replace("T", " ")  # MM-DD HH:MM
    return f"{exp['nombre'] or exp['modelo']} ({hora})"


def graficar_comparativa(carpeta_resultados, ruta=None, max_lineas=8, max_barras=15):
    """Compara experimentos: curvas de val accuracy de los más recientes y
    accuracy en test de todos (ordenados de mejor a peor)."""
    carpeta_resultados = Path(carpeta_resultados)
    exps = [e for e in leer_experimentos(carpeta_resultados) if e.get("test_acc")]
    if not exps:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, max(5, 0.42 * min(len(exps), max_barras) + 2)),
                                   gridspec_kw={"width_ratios": [1.3, 1]})

    # Cada experimento conserva el mismo color en los dos paneles
    recientes = exps[-max_lineas:]
    color_de = {e["carpeta"]: c for c, e in zip(C_SERIES, recientes)}

    # --- Curvas de validación de los últimos experimentos
    for exp in recientes:
        ruta_h = carpeta_resultados / exp["carpeta"] / "historial.csv"
        if not ruta_h.exists():
            continue
        color = color_de[exp["carpeta"]]
        va = leer_historial(ruta_h).get("val_acc", [])
        ax1.plot(range(1, len(va) + 1), va, "-", color=color, lw=2, label=_etiqueta(exp))
        mejor = int(np.argmax(va))
        ax1.plot(mejor + 1, va[mejor], "o", color=color, ms=8,
                 markeredgecolor="white", markeredgewidth=2)
    titulo1 = "Accuracy en validación por época (● = mejor época)"
    if len(exps) > max_lineas:
        titulo1 += f" · últimos {max_lineas}"
    _estilo(ax1, titulo1, "Accuracy (%)")
    ax1.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
               fontsize=9, loc="best")

    # --- Ranking por accuracy en test
    orden = sorted(exps, key=lambda e: float(e["test_acc"]), reverse=True)[:max_barras]
    orden = orden[::-1]  # el mejor arriba
    valores = [float(e["test_acc"]) for e in orden]
    colores = [color_de.get(e["carpeta"], "#b5b5b5") for e in orden]
    barras = ax2.barh(range(len(valores)), valores, color=colores, height=0.65)
    for b, v, e in zip(barras, valores, orden):
        texto = f"{v:.1f}%" + ("   ★ mejor" if e is orden[-1] else "")
        ax2.annotate(texto, (v, b.get_y() + b.get_height() / 2), textcoords="offset points",
                     xytext=(5, 0), va="center", fontsize=9, color=C_TEXTO,
                     fontweight="bold" if e is orden[-1] else "normal")
    ax2.set_yticks(range(len(orden)), [_etiqueta(e) for e in orden], fontsize=9)
    titulo2 = "Accuracy en test (ranking)"
    if len(exps) > max_lineas:
        titulo2 += " · gris = fuera de la gráfica izquierda"
    _estilo(ax2, titulo2, "", xlabel="Accuracy (%)")
    ax2.set_xlim(0, 120)
    ax2.set_xticks(range(0, 101, 20))
    ax2.grid(False, axis="y")

    fig.suptitle(f"Comparativa de {len(exps)} experimento(s)", fontsize=14, color=C_TEXTO,
                 x=0.01, ha="left")
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=120)
        plt.close(fig)
    return fig


def tabla_experimentos(carpeta_resultados, n=15):
    """Texto con los experimentos ordenados por accuracy en test."""
    exps = [e for e in leer_experimentos(carpeta_resultados) if e.get("test_acc")]
    if not exps:
        return "Todavía no hay experimentos."
    exps.sort(key=lambda e: float(e["test_acc"]), reverse=True)
    lineas = [f"{'#':>2}  {'test acc':>8}  {'val acc':>7}  {'épocas':>6}  {'lr':>8}  "
              f"{'dropout':>7}  {'aum.':>4}  experimento"]
    for i, e in enumerate(exps[:n], 1):
        lineas.append(f"{i:>2}  {float(e['test_acc']):>7.2f}%  {float(e['mejor_val_acc']):>6.2f}%  "
                      f"{e['epocas_hechas']:>6}  {float(e['learning_rate']):>8.0e}  "
                      f"{float(e['dropout']):>7.2f}  {'sí' if e['aumento_datos'] == 'True' else 'no':>4}  "
                      f"{e['carpeta']}")
    return "\n".join(lineas)


# --------------------------------------------------------------------------
# 6. Un experimento completo
# --------------------------------------------------------------------------
def fijar_semilla(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def crear_carpeta_experimento(cfg):
    fecha = datetime.now()
    nombre = f"{fecha:%Y-%m-%d_%H-%M-%S}_{cfg['MODELO']}"
    if cfg["NOMBRE_EXPERIMENTO"]:
        nombre += "_" + re.sub(r"[^\w\-]+", "_", cfg["NOMBRE_EXPERIMENTO"]).strip("_")
    carpeta = Path(cfg["CARPETA_RESULTADOS"]) / nombre
    carpeta.mkdir(parents=True, exist_ok=False)
    return carpeta, fecha


def ejecutar_experimento(config=None, al_terminar_epoca=None):
    """Entrena, evalúa y guarda todo en una carpeta nueva. Devuelve un resumen."""
    cfg = completar_config(config or {})
    fijar_semilla(cfg["SEMILLA"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    carpeta, fecha = crear_carpeta_experimento(cfg)
    log = Registro(carpeta / "registro.txt")

    origen_normalizacion = preparar_normalizacion(cfg)
    train_dl, val_dl, test_dl, clases = cargar_datos(
        cfg["CARPETA_DATOS"], cfg["TAMANO_IMAGEN"], cfg["BATCH"],
        aumento=cfg["AUMENTO_DATOS"], workers=cfg["WORKERS"])
    modelo = crear_modelo(cfg, len(clases)).to(device)
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)

    log("=" * 70)
    log(f"EXPERIMENTO: {carpeta.name}")
    log("=" * 70)
    for k in CLAVES_CONFIG:
        log(f"  {k:<26}{cfg[k]}")
    log(f"\nDispositivo: {device}")
    log(f"Clases ({len(clases)}): {clases}")
    log(f"Imágenes -> train: {len(train_dl.dataset)}, val: {len(val_dl.dataset)}, "
        f"test: {len(test_dl.dataset)}")
    log(f"Parámetros entrenables: {entrenables:,}")
    log(f"Normalización ({origen_normalizacion}): MEAN = {MEAN} · STD = {STD}")

    resumen = {"carpeta": carpeta.name, "fecha": fecha.isoformat(timespec="seconds"),
               "dispositivo": str(device), "clases": clases, "estado": "en curso",
               "config": cfg,
               "normalizacion": {
                   "MEAN": MEAN,
                   "STD": STD
               }}

    ruta_config = carpeta / "config.json"
    ruta_config.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    t0 = time.time()
    historial, mejor_epoca, interrumpido = entrenar(
        modelo, train_dl, val_dl, device, cfg, carpeta, log=log, al_terminar_epoca=al_terminar_epoca)
    minutos = (time.time() - t0) / 60

    # Evaluación final en test con la mejor época
    test_loss, test_acc = ejecutar_epoca(modelo, test_dl, nn.CrossEntropyLoss(), device)
    log(f"\nTEST -> loss {test_loss:.4f} · accuracy {test_acc:.2f}%   ({minutos:.1f} min)")

    preds, reales = predecir_todo(modelo, test_dl, device)
    graficar_matriz_confusion(preds, reales, clases, carpeta / "matriz_confusion.png")
    graficar_predicciones(modelo, test_dl, clases, device, carpeta / "predicciones.png")

    resumen.update({
        "estado": "interrumpido" if interrumpido else "completado",
        "epocas_hechas": len(historial["val_acc"]),
        "mejor_epoca": mejor_epoca,
        "mejor_val_acc": round(max(historial["val_acc"]), 2),
        "test_acc": round(test_acc, 2),
        "test_loss": round(test_loss, 4),
        "minutos": round(minutos, 1),
        "parametros_entrenables": entrenables,
    })
    ruta_config.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    anadir_experimento(cfg["CARPETA_RESULTADOS"], {
        "fecha": resumen["fecha"], "carpeta": carpeta.name, "nombre": cfg["NOMBRE_EXPERIMENTO"],
        "modelo": cfg["MODELO"], "tamano_imagen": cfg["TAMANO_IMAGEN"],
        "aumento_datos": cfg["AUMENTO_DATOS"],
        "filtros": "-".join(map(str, cfg["FILTROS"])) if cfg["MODELO"] == "cnn" else "",
        "neuronas_densa": cfg["NEURONAS_DENSA"] if cfg["MODELO"] == "cnn" else "",
        "dropout": cfg["DROPOUT"],
        "capas_entrenables": (cfg["CAPAS_ENTRENABLES_RESNET"] if cfg["MODELO"] == "resnet18" else
                              f'{cfg["BLOQUES_ENTRENABLES_EFFICIENTNET"]} bloques'
                              if cfg["MODELO"] in EFFICIENTNETS else ""),
        "epocas": cfg["EPOCAS"], "epocas_hechas": resumen["epocas_hechas"], "batch": cfg["BATCH"],
        "learning_rate": cfg["LEARNING_RATE"], "optimizador": cfg["OPTIMIZADOR"],
        "weight_decay": cfg["WEIGHT_DECAY"], "paciencia": cfg["PACIENCIA"],
        "reducir_lr": cfg["REDUCIR_LR"], "semilla": cfg["SEMILLA"],
        "mejor_epoca": mejor_epoca, "mejor_val_acc": resumen["mejor_val_acc"],
        "test_acc": resumen["test_acc"], "test_loss": resumen["test_loss"],
        "minutos": resumen["minutos"], "estado": resumen["estado"],
    })
    graficar_comparativa(cfg["CARPETA_RESULTADOS"], Path(cfg["CARPETA_RESULTADOS"]) / "comparativa.png")

    log(f"\nResultados guardados en: {carpeta.resolve()}")
    resumen.update(modelo=modelo, historial=historial, interrumpido=interrumpido)
    return resumen


# --------------------------------------------------------------------------
# 7. Programa principal
# --------------------------------------------------------------------------
def _a_bool(texto):
    if texto.lower() in ("true", "1", "si", "sí", "yes"):
        return True
    if texto.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("usa true o false")


def leer_argumentos():
    """Crea una opción de terminal por cada variable de configuración."""
    base = config_por_defecto()
    p = argparse.ArgumentParser(
        description="Entrena una red. Sin opciones usa la CONFIGURACIÓN del principio del archivo.")
    for k, v in base.items():
        opcion = "--" + k.lower().replace("_", "-")
        if isinstance(v, bool):
            p.add_argument(opcion, dest=k, type=_a_bool, metavar="true/false")
        elif isinstance(v, list):
            p.add_argument(opcion, dest=k, type=int, nargs="+", metavar="N")
        elif k == "MODELO":
            p.add_argument(opcion, dest=k, choices=MODELOS_VALIDOS)
        else:
            p.add_argument(opcion, dest=k, type=type(v), metavar=k.split("_")[0])
    p.add_argument("--solo-una", action="store_true",
                   help="Ignora la lista PROBAR_VARIAS y entrena solo la configuración principal")
    args = vars(p.parse_args())
    solo_una = args.pop("solo_una")
    cambios = {k: v for k, v in args.items() if v is not None}
    return cambios, solo_una


def main():
    cambios, solo_una = leer_argumentos()
    base = completar_config(cambios)
    lista = [{}] if solo_una or not PROBAR_VARIAS else PROBAR_VARIAS

    for i, variante in enumerate(lista, 1):
        if len(lista) > 1:
            print(f"\n\n######## Experimento {i} de {len(lista)} ########")
        resumen = ejecutar_experimento({**base, **variante})
        if resumen["interrumpido"] and i < len(lista):
            print("\nSe cancelan los experimentos restantes.")
            break

    carpeta_res = Path(base["CARPETA_RESULTADOS"])
    print("\n" + "=" * 70)
    print("RANKING DE EXPERIMENTOS (por accuracy en test)")
    print("=" * 70)
    print(tabla_experimentos(carpeta_res))
    print(f"\nComparativa: {(carpeta_res / 'comparativa.png').resolve()}")


if __name__ == "__main__":
    main()
