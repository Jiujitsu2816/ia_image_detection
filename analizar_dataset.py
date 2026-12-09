"""
Comprueba la base de datos en busca de problemas técnicos:

  - imágenes duplicadas (archivos idénticos byte a byte, aunque tengan otro nombre)
  - imágenes dañadas (que no se pueden abrir)
  - imágenes pequeñas (menos de 100 px de ancho o alto)

    python analizar_dataset.py
"""

from pathlib import Path

from PIL import Image
import hashlib

CARPETA_DATASET = Path("mi_dataset")
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    hashes = {}
    danadas = []
    pequenas = []
    duplicadas = []

    for conjunto in ("train", "val", "test"):
        carpeta = CARPETA_DATASET / conjunto

        if not carpeta.exists():
            continue

        for archivo in carpeta.rglob("*"):
            if not archivo.is_file() or archivo.suffix.lower() not in EXTENSIONES:
                continue

            try:
                contenido = archivo.read_bytes()
                identificador = hashlib.sha256(contenido).hexdigest()

                if identificador in hashes:
                    duplicadas.append((archivo, hashes[identificador]))
                else:
                    hashes[identificador] = archivo

                with Image.open(archivo) as imagen:
                    ancho, alto = imagen.size

                    if ancho < 100 or alto < 100:
                        pequenas.append((archivo, ancho, alto))

                    imagen.verify()

            except Exception:
                danadas.append(archivo)

    print("\n========== RESULTADOS ==========")
    print(f"Imágenes analizadas: {len(hashes) + len(duplicadas)}")
    print(f"Imágenes duplicadas: {len(duplicadas)}")
    print(f"Imágenes dañadas: {len(danadas)}")
    print(f"Imágenes pequeñas: {len(pequenas)}")

    if duplicadas:
        print("\nDUPLICADAS:")
        for archivo, original in duplicadas:
            print(f"{archivo} -> {original}")

    if danadas:
        print("\nDAÑADAS:")
        for archivo in danadas:
            print(archivo)

    if pequenas:
        print("\nPEQUEÑAS:")
        for archivo, ancho, alto in pequenas:
            print(f"{archivo} ({ancho}x{alto})")


if __name__ == "__main__":
    main()
