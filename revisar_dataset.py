"""
Genera hojas de miniaturas numeradas para revisar a ojo la base de datos y
encontrar imágenes mal etiquetadas.

    python revisar_dataset.py                 # todas las clases
    python revisar_dataset.py --clase tulipan # solo una clase

Crea la carpeta revision/ con:
    tulipan_00.jpg, tulipan_01.jpg ...   hojas de 70 miniaturas con un número
    indice.csv                           número -> ruta de cada imagen

Si en la hoja ves una imagen que no corresponde (p. ej. la 37 de tulipan es una
rosa), busca su archivo en indice.csv y añade una fila a correcciones_dataset.csv:

    tulipan,NOMBRE_DEL_ARCHIVO.jpg,mover,rosa,es una rosa
    tulipan,NOMBRE_DEL_ARCHIVO.jpg,eliminar,,no se ve ninguna flor

Después regenera el dataset con:  python preparar_dataset.py
"""

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLUMNAS, FILAS, LADO = 10, 7, 120


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datos", default="mi_dataset")
    parser.add_argument("--salida", default="revision")
    parser.add_argument("--clase", default=None, help="revisar solo esta clase")
    args = parser.parse_args()

    datos, salida = Path(args.datos), Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    clases = sorted(p.name for p in (datos / "train").iterdir() if p.is_dir())
    if args.clase:
        if args.clase not in clases:
            raise SystemExit(f"Clase desconocida: {args.clase}. Opciones: {clases}")
        clases = [args.clase]

    fuente = ImageFont.load_default(size=16)
    por_hoja = COLUMNAS * FILAS
    filas_indice = []
    for clase in clases:
        fotos = []
        for split in ("train", "val", "test"):
            fotos += sorted((datos / split / clase).glob("*.jpg"))
        for inicio in range(0, len(fotos), por_hoja):
            nombre_hoja = f"{clase}_{inicio // por_hoja:02d}.jpg"
            hoja = Image.new("RGB", (COLUMNAS * LADO, FILAS * LADO), "white")
            dibujo = ImageDraw.Draw(hoja)
            for k, foto in enumerate(fotos[inicio:inicio + por_hoja]):
                numero = inicio + k
                x, y = (k % COLUMNAS) * LADO, (k // COLUMNAS) * LADO
                with Image.open(foto) as img:
                    hoja.paste(img.convert("RGB").resize((LADO - 4, LADO - 4)), (x + 2, y + 2))
                dibujo.rectangle((x + 2, y + 2, x + 42, y + 20), fill="black")
                dibujo.text((x + 4, y + 2), str(numero), fill="yellow", font=fuente)
                filas_indice.append([clase, numero, nombre_hoja, foto.parent.parent.name, foto.name])
            hoja.save(salida / nombre_hoja, quality=85)
        print(f"{clase:<16}{len(fotos):>5} imágenes, {-(-len(fotos) // por_hoja)} hojas")

    with open(salida / "indice.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(["clase", "numero", "hoja", "split", "archivo"])
        escritor.writerows(filas_indice)
    print(f"\nHojas e índice guardados en {salida.resolve()}")


if __name__ == "__main__":
    main()
