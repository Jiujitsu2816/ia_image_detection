"""
Prepara la base de datos de imágenes del proyecto.

Descarga el conjunto público "Flower Photos" de TensorFlow (fotografías reales
de Flickr con licencia CC-BY 2.0), traduce las clases al español, APLICA LAS
CORRECCIONES de correcciones_dataset.csv, redimensiona las imágenes a 160x160 y
las reparte en train / val / test con la estructura que espera
torchvision.datasets.ImageFolder:

    mi_dataset/
    ├── train/  (70 %)
    │   ├── diente_de_leon/
    │   ├── girasol/
    │   ├── margarita/
    │   ├── rosa/
    │   └── tulipan/
    ├── val/    (15 %)
    └── test/   (15 %)

El conjunto original tiene bastantes imágenes mal etiquetadas o que no sirven
(otras flores, personas, paisajes, dibujos, duplicados...). Se revisaron todas a
mano y cada corrección está anotada, con su motivo, en correcciones_dataset.csv:

    clase,archivo,accion,clase_nueva,motivo
    tulipan,15922772266_1167a06620.jpg,eliminar,,duplicada ... y son rosas
    tulipan,5674695558_61397a1584.jpg,mover,rosa,es una rosa

Para corregir más imágenes, añade filas a ese archivo y vuelve a ejecutar:

    python preparar_dataset.py

(revisar_dataset.py genera hojas de miniaturas para encontrarlas.)
El repositorio ya incluye mi_dataset/ generado: solo hace falta ejecutar este
script si se cambian las correcciones o se quiere regenerar desde cero.
"""

import argparse
import csv
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path

from PIL import Image

URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"

# Nombre original (inglés) -> nombre de la clase en español
CLASES = {
    "daisy": "margarita",
    "dandelion": "diente_de_leon",
    "roses": "rosa",
    "sunflowers": "girasol",
    "tulips": "tulipan",
}

SEED = 42
TAMANO = 160  # píxeles (las imágenes se guardan cuadradas)


def descargar(destino: Path) -> Path:
    """Descarga y descomprime el archivo original si no existe ya."""
    destino.mkdir(parents=True, exist_ok=True)
    carpeta = destino / "flower_photos"
    if carpeta.exists():
        return carpeta
    archivo = destino / "flower_photos.tgz"
    if not archivo.exists():
        print("Descargando", URL)
        urllib.request.urlretrieve(URL, archivo)
    print("Descomprimiendo...")
    with tarfile.open(archivo) as tar:
        tar.extractall(destino, filter="data")
    return carpeta


def leer_correcciones(ruta: Path):
    """Devuelve {(clase, archivo): (accion, clase_nueva)} desde el CSV."""
    if not ruta.exists():
        print(f"Aviso: no existe {ruta}; no se aplica ninguna corrección.")
        return {}
    correcciones = {}
    with open(ruta, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            accion = fila["accion"].strip()
            if accion not in ("eliminar", "mover"):
                raise ValueError(f"Acción desconocida en {ruta}: {fila}")
            if accion == "mover" and fila["clase_nueva"] not in CLASES.values():
                raise ValueError(f"clase_nueva no válida en {ruta}: {fila}")
            correcciones[(fila["clase"].strip(), fila["archivo"].strip())] = (accion, fila["clase_nueva"].strip())
    return correcciones


def redimensionar(origen: Path, destino: Path) -> None:
    """Recorte central cuadrado + redimensionado a TAMANO x TAMANO."""
    with Image.open(origen) as img:
        img = img.convert("RGB")
        lado = min(img.size)
        izq = (img.width - lado) // 2
        arriba = (img.height - lado) // 2
        img = img.crop((izq, arriba, izq + lado, arriba + lado))
        img = img.resize((TAMANO, TAMANO), Image.BICUBIC)
        img.save(destino, "JPEG", quality=88)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--salida", default="mi_dataset")
    parser.add_argument("--descargas", default="descargas")
    parser.add_argument("--correcciones", default="correcciones_dataset.csv")
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    args = parser.parse_args()

    origen = descargar(Path(args.descargas))
    correcciones = leer_correcciones(Path(args.correcciones))

    # 1. Lista de fotos de cada clase después de aplicar las correcciones
    fotos = {clase: [] for clase in CLASES.values()}
    usadas = set()
    eliminadas = movidas = 0
    for clase_en, clase_es in CLASES.items():
        for foto in sorted((origen / clase_en).glob("*.jpg")):
            accion, clase_nueva = correcciones.get((clase_es, foto.name), (None, None))
            usadas.add((clase_es, foto.name))
            if accion == "eliminar":
                eliminadas += 1
            elif accion == "mover":
                fotos[clase_nueva].append(foto)
                movidas += 1
            else:
                fotos[clase_es].append(foto)
    sin_usar = set(correcciones) - usadas
    if sin_usar:
        print(f"Aviso: {len(sin_usar)} correcciones no corresponden a ninguna foto: {sorted(sin_usar)[:5]}...")

    # 2. Reparto en train / val / test (antes de cualquier transformación)
    salida = Path(args.salida)
    if salida.exists():
        shutil.rmtree(salida)
    rng = random.Random(SEED)
    resumen = []
    for clase in sorted(fotos):
        lista = sorted(fotos[clase], key=lambda p: p.name)
        rng.shuffle(lista)
        n_val = int(len(lista) * args.val)
        n_test = int(len(lista) * args.test)
        reparto = {
            "val": lista[:n_val],
            "test": lista[n_val:n_val + n_test],
            "train": lista[n_val + n_test:],
        }
        for split, elegidas in reparto.items():
            carpeta = salida / split / clase
            carpeta.mkdir(parents=True, exist_ok=True)
            for foto in elegidas:
                redimensionar(foto, carpeta / foto.name)
        resumen.append((clase, *(len(reparto[s]) for s in ("train", "val", "test"))))

    shutil.copy(origen / "LICENSE.txt", salida / "LICENCIA_IMAGENES.txt")

    print(f"\nCorrecciones aplicadas: {eliminadas} eliminadas, {movidas} movidas de clase")
    print(f"\n{'clase':<16}{'train':>7}{'val':>7}{'test':>7}{'total':>7}")
    for fila in resumen:
        print(f"{fila[0]:<16}{fila[1]:>7}{fila[2]:>7}{fila[3]:>7}{sum(fila[1:]):>7}")
    totales = [sum(f[i] for f in resumen) for i in (1, 2, 3)]
    print(f"{'TOTAL':<16}" + "".join(f"{t:>7}" for t in totales) + f"{sum(totales):>7}")
    print("\nDataset listo en", salida.resolve())


if __name__ == "__main__":
    main()
