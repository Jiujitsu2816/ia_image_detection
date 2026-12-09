"""
Prepara la base de datos de imágenes del proyecto.

Descarga el conjunto público "Flower Photos" de TensorFlow (fotografías reales
de Flickr con licencia CC-BY 2.0), traduce las clases al español, redimensiona
las imágenes a 160x160 y las reparte en train / val / test con la estructura
que espera torchvision.datasets.ImageFolder:

    mi_dataset/
    ├── train/  (70 %)
    │   ├── diente_de_leon/
    │   ├── girasol/
    │   ├── margarita/
    │   ├── rosa/
    │   └── tulipan/
    ├── val/    (15 %)
    └── test/   (15 %)

El repositorio ya incluye la carpeta mi_dataset/ generada, así que solo hace
falta ejecutar este script si se quiere regenerar desde cero:

    python preparar_dataset.py
"""

import argparse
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
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    args = parser.parse_args()

    origen = descargar(Path(args.descargas))
    salida = Path(args.salida)
    if salida.exists():
        shutil.rmtree(salida)

    rng = random.Random(SEED)
    resumen = []
    for clase_en, clase_es in CLASES.items():
        fotos = sorted((origen / clase_en).glob("*.jpg"))
        rng.shuffle(fotos)
        n_val = int(len(fotos) * args.val)
        n_test = int(len(fotos) * args.test)
        reparto = {
            "val": fotos[:n_val],
            "test": fotos[n_val:n_val + n_test],
            "train": fotos[n_val + n_test:],
        }
        for split, lista in reparto.items():
            carpeta = salida / split / clase_es
            carpeta.mkdir(parents=True, exist_ok=True)
            for foto in lista:
                redimensionar(foto, carpeta / foto.name)
        resumen.append((clase_es, *(len(reparto[s]) for s in ("train", "val", "test"))))

    shutil.copy(origen / "LICENSE.txt", salida / "LICENCIA_IMAGENES.txt")

    print(f"\n{'clase':<16}{'train':>7}{'val':>7}{'test':>7}")
    for fila in resumen:
        print(f"{fila[0]:<16}{fila[1]:>7}{fila[2]:>7}{fila[3]:>7}")
    print(f"{'TOTAL':<16}" + "".join(f"{sum(f[i] for f in resumen):>7}" for i in (1, 2, 3)))
    print("\nDataset listo en", salida.resolve())


if __name__ == "__main__":
    main()
