"""
Usa un modelo ya entrenado para reconocer una o varias imágenes nuevas.

    python predecir.py foto.jpg                     # usa el MEJOR experimento (accuracy en test)
    python predecir.py foto1.jpg foto2.png --ultimo # usa el último experimento
    python predecir.py foto.jpg --experimento 2026-12-10_20-35-48_cnn
    python predecir.py                              # sin fotos: elige 2 al azar de cada clase de mi_dataset/test
    python predecir.py --cantidad 5 --dataset mi_dataset/val
"""


import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image

import entrenar
from entrenar import completar_config, crear_modelo, crear_transformaciones, leer_experimentos


def elegir_experimento(carpeta_resultados, nombre=None, ultimo=False):
    carpeta_resultados = Path(carpeta_resultados)

    if nombre:
        return carpeta_resultados / nombre

    exps = [e for e in leer_experimentos(carpeta_resultados) if e.get("test_acc")]

    if not exps:
        raise SystemExit(
            f"No hay experimentos en {carpeta_resultados}. Ejecuta antes entrenar.py"
        )

    elegido = exps[-1] if ultimo else max(
        exps, key=lambda e: float(e["test_acc"])
    )

    return carpeta_resultados / elegido["carpeta"]


def seleccionar_imagenes(dataset, cantidad):
    dataset = Path(dataset)

    if not dataset.is_dir():
        raise SystemExit(f"No existe la carpeta: {dataset}")

    extensiones = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    imagenes = []

    for clase in sorted(dataset.iterdir()):
        if not clase.is_dir():
            continue

        fotos = [
            f for f in clase.iterdir()
            if f.is_file() and f.suffix.lower() in extensiones
        ]

        seleccionadas = random.sample(fotos, min(cantidad, len(fotos)))

        imagenes.extend(seleccionadas)

    if not imagenes:
        raise SystemExit(f"No se encontraron imágenes en {dataset}")

    return imagenes


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    p.add_argument("imagenes", nargs="*", help="Imágenes que se quieren clasificar")
    p.add_argument("--experimento", help="Nombre de la carpeta dentro de resultados/")
    p.add_argument("--ultimo", action="store_true", help="Usa el último experimento entrenado")
    p.add_argument("--resultados", default="resultados")
    p.add_argument("--dataset", default="mi_dataset/test")
    p.add_argument("--cantidad", type=int, default=2)

    args = p.parse_args()

    if args.cantidad < 1:
        p.error("--cantidad debe ser como mínimo 1")

    if args.imagenes:
        imagenes = [Path(ruta) for ruta in args.imagenes]
    else:
        imagenes = seleccionar_imagenes(args.dataset, args.cantidad)
        print(f"Seleccionadas {len(imagenes)} imágenes de {args.dataset}")

    carpeta = elegir_experimento(
        args.resultados,
        args.experimento,
        args.ultimo
    )

    config_path = carpeta / "config.json"
    modelo_path = carpeta / "mejor_modelo.pt"

    if not config_path.is_file() or not modelo_path.is_file():
        raise SystemExit(f"El experimento no contiene los archivos necesarios: {carpeta}")

    info = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = completar_config(info["config"])
    clases = info["clases"]

    # Recuperar las estadísticas de normalización del entrenamiento
    # (los experimentos antiguos, sin este dato, usaban la de ImageNet).
    normalizacion = info.get("normalizacion") or {
        "MEAN": entrenar.IMAGENET_MEAN, "STD": entrenar.IMAGENET_STD}

    entrenar.MEAN = normalizacion["MEAN"]
    entrenar.STD = normalizacion["STD"]

    print(
        f"Modelo: {carpeta.name} "
        f"(accuracy en test: {info.get('test_acc', '?')}%)"
    )

    modelo = crear_modelo(cfg, len(clases), preentrenado=False)
    modelo.load_state_dict(torch.load(modelo_path, map_location="cpu"))
    modelo.eval()

    _, eval_tf = crear_transformaciones(cfg["TAMANO_IMAGEN"])

    for ruta in imagenes:
        if not ruta.is_file():
            print(f"\nNo se encuentra la imagen: {ruta}")
            continue

        x = eval_tf(Image.open(ruta).convert("RGB")).unsqueeze(0)

        with torch.no_grad():
            probs = torch.softmax(modelo(x), 1)[0]

        orden = probs.argsort(descending=True)

        print(f"\n{ruta} -> {clases[int(orden[0])].upper()} "
              f"({100 * probs[orden[0]]:.1f}%)")

        for i in orden:
            indice = int(i)
            barra = "█" * int(probs[indice] * 30)

            print(
                f"   {clases[indice]:<16}"
                f"{100 * probs[indice]:5.1f}%  {barra}"
            )


if __name__ == "__main__":
    main()
