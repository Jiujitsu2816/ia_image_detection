"""
Entrena una red neuronal convolucional que reconoce imágenes de flores.

Uso rápido:
    python entrenar.py                      # CNN propia desde cero
    python entrenar.py --modelo resnet18    # Transfer learning con ResNet18
    python entrenar.py --epocas 30 --lr 5e-4

Durante el entrenamiento se actualiza, en cada época, la imagen
    resultados/<modelo>/curvas_entrenamiento.png
con las curvas de loss y accuracy y un gráfico que marca en verde las épocas
en las que la red MEJORA en validación y en rojo las que EMPEORA.

Al terminar se generan además:
    matriz_confusion.png   - qué clases confunde la red (conjunto de test)
    predicciones.png       - ejemplos de test con la predicción
    historial.csv          - métricas de cada época
    mejor_modelo.pt        - pesos de la mejor época (para predecir.py)
"""

import argparse
import csv
import json
import random
import time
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

# Normalización de ImageNet (necesaria para ResNet18; también sirve para la CNN propia)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Colores de las gráficas
C_TRAIN = "#257de0"   # azul
C_VAL = "#f47230"     # naranja
C_MEJORA = "#0aac23"  # verde
C_EMPEORA = "#dc3c3d" # rojo
C_TEXTO = "#191919"
C_SECUNDARIO = "#666666"
C_REJILLA = "#e6e6e6"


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
    """CNN desde cero: 4 bloques Conv-BatchNorm-ReLU-MaxPool + clasificador."""

    def __init__(self, num_clases, dropout=0.4):
        super().__init__()

        def bloque(entrada, salida):
            return nn.Sequential(
                nn.Conv2d(entrada, salida, kernel_size=3, padding=1),
                nn.BatchNorm2d(salida),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            bloque(3, 32),     # 128 -> 64
            bloque(32, 64),    # 64 -> 32
            bloque(64, 128),   # 32 -> 16
            bloque(128, 256),  # 16 -> 8
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_clases),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def crear_modelo(nombre, num_clases, preentrenado=True):
    if nombre == "cnn":
        return CNNPropia(num_clases)
    if nombre == "resnet18":
        pesos = models.ResNet18_Weights.DEFAULT if preentrenado else None
        modelo = models.resnet18(weights=pesos)
        # Congelamos todo y solo entrenamos el último bloque (layer4) y la nueva cabeza.
        for p in modelo.parameters():
            p.requires_grad = False
        for p in modelo.layer4.parameters():
            p.requires_grad = True
        modelo.fc = nn.Linear(modelo.fc.in_features, num_clases)
        return modelo
    raise ValueError(f"Modelo desconocido: {nombre}")


def crear_optimizador(modelo, nombre, lr):
    if nombre == "resnet18":
        return torch.optim.Adam([
            {"params": modelo.layer4.parameters(), "lr": lr / 10},
            {"params": modelo.fc.parameters(), "lr": lr},
        ])
    return torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=1e-4)


# --------------------------------------------------------------------------
# 3. Entrenamiento
# --------------------------------------------------------------------------
def ejecutar_epoca(modelo, loader, criterio, device, optimizador=None):
    """Una pasada completa. Si hay optimizador entrena; si no, solo evalúa."""
    entrenando = optimizador is not None
    modelo.train(entrenando)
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


def entrenar(modelo, train_dl, val_dl, device, epocas, lr, nombre_modelo,
             carpeta_salida, paciencia=8, al_terminar_epoca=None):
    criterio = nn.CrossEntropyLoss()
    optimizador = crear_optimizador(modelo, nombre_modelo, lr)
    # Si la val loss deja de bajar, se reduce el learning rate a la mitad.
    planificador = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizador, factor=0.5, patience=3)

    historial = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc", "lr", "segundos")}
    mejor_acc, mejor_epoca, sin_mejorar = -1.0, 0, 0
    ruta_modelo = Path(carpeta_salida) / "mejor_modelo.pt"

    print(f"\n{'época':>5} | {'train loss':>10} {'train acc':>9} | {'val loss':>8} {'val acc':>8} | cambio")
    print("-" * 70)
    for epoca in range(1, epocas + 1):
        t0 = time.time()
        tr_loss, tr_acc = ejecutar_epoca(modelo, train_dl, criterio, device, optimizador)
        va_loss, va_acc = ejecutar_epoca(modelo, val_dl, criterio, device)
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
            cambio = f"{'▲ MEJORA ' if delta > 0 else '▼ EMPEORA' if delta < 0 else '= IGUAL  '} {delta:+.2f} pts"

        if va_acc > mejor_acc:
            mejor_acc, mejor_epoca, sin_mejorar = va_acc, epoca, 0
            torch.save(modelo.state_dict(), ruta_modelo)
            cambio += "  ★ mejor hasta ahora (guardado)"
        else:
            sin_mejorar += 1

        print(f"{epoca:>5} | {tr_loss:>10.4f} {tr_acc:>8.2f}% | {va_loss:>8.4f} {va_acc:>7.2f}% | {cambio}", flush=True)

        graficar_curvas(historial, Path(carpeta_salida) / "curvas_entrenamiento.png",
                        titulo=f"Entrenamiento ({nombre_modelo})")
        if al_terminar_epoca:
            al_terminar_epoca(historial)

        if paciencia and sin_mejorar >= paciencia:
            print(f"\nParada temprana: {paciencia} épocas seguidas sin mejorar en validación.")
            break

    print(f"\nMejor época: {mejor_epoca} con {mejor_acc:.2f}% de accuracy en validación")
    modelo.load_state_dict(torch.load(ruta_modelo, map_location=device))
    return historial, mejor_epoca


# --------------------------------------------------------------------------
# 4. Gráficas
# --------------------------------------------------------------------------
def _estilo(ax, titulo, ylabel):
    ax.set_title(titulo, loc="left", fontsize=12, color=C_TEXTO, fontweight="bold")
    ax.set_xlabel("Época", color=C_SECUNDARIO)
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


# --------------------------------------------------------------------------
# 5. Programa principal
# --------------------------------------------------------------------------
def fijar_semilla(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    p = argparse.ArgumentParser(description="Entrena una CNN para clasificar imágenes.")
    p.add_argument("--modelo", choices=["cnn", "resnet18"], default="cnn")
    p.add_argument("--datos", default="mi_dataset", help="Carpeta con train/ val/ test/")
    p.add_argument("--salida", default="resultados")
    p.add_argument("--epocas", type=int, default=25)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--tam", type=int, default=None,
                   help="Tamaño de entrada (por defecto 128 para cnn, 160 para resnet18)")
    p.add_argument("--paciencia", type=int, default=8,
                   help="Épocas sin mejorar antes de parar (0 = desactivado)")
    p.add_argument("--sin-aumento", action="store_true", help="Desactiva data augmentation")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    fijar_semilla(args.seed)
    tam = args.tam or (128 if args.modelo == "cnn" else 160)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    salida = Path(args.salida) / args.modelo
    salida.mkdir(parents=True, exist_ok=True)

    train_dl, val_dl, test_dl, clases = cargar_datos(
        args.datos, tam, args.batch, aumento=not args.sin_aumento, workers=args.workers)
    print(f"Dispositivo: {device}")
    print(f"Clases ({len(clases)}): {clases}")
    print(f"Imágenes -> train: {len(train_dl.dataset)}, val: {len(val_dl.dataset)}, "
          f"test: {len(test_dl.dataset)}")

    modelo = crear_modelo(args.modelo, len(clases)).to(device)
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    print(f"Modelo: {args.modelo} · parámetros entrenables: {entrenables:,}")

    t0 = time.time()
    historial, mejor_epoca = entrenar(modelo, train_dl, val_dl, device, args.epocas, args.lr,
                                      args.modelo, salida, paciencia=args.paciencia)
    minutos = (time.time() - t0) / 60

    # Evaluación final en test con la mejor época
    test_loss, test_acc = ejecutar_epoca(modelo, test_dl, nn.CrossEntropyLoss(), device)
    print(f"\nTEST -> loss {test_loss:.4f} · accuracy {test_acc:.2f}%   ({minutos:.1f} min)")

    preds, reales = predecir_todo(modelo, test_dl, device)
    graficar_matriz_confusion(preds, reales, clases, salida / "matriz_confusion.png")
    graficar_predicciones(modelo, test_dl, clases, device, salida / "predicciones.png")
    guardar_historial(historial, salida / "historial.csv")

    with open(salida / "config.json", "w") as f:
        json.dump({"modelo": args.modelo, "tam": tam, "clases": clases,
                   "mejor_epoca": mejor_epoca, "test_acc": round(test_acc, 2),
                   "test_loss": round(test_loss, 4), "minutos": round(minutos, 1),
                   "args": vars(args)}, f, indent=2, ensure_ascii=False)

    print(f"\nGráficas y modelo guardados en: {salida.resolve()}")


if __name__ == "__main__":
    main()
