"""
Usa un modelo ya entrenado para reconocer una o varias imágenes nuevas.

    python predecir.py foto.jpg                     # usa el MEJOR experimento (accuracy en test)
    python predecir.py foto1.jpg foto2.png --ultimo # usa el último experimento
    python predecir.py foto.jpg --experimento 2026-12-09_15-24-00_cnn
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from entrenar import completar_config, crear_modelo, crear_transformaciones, leer_experimentos


def elegir_experimento(carpeta_resultados, nombre=None, ultimo=False):
    carpeta_resultados = Path(carpeta_resultados)
    if nombre:
        return carpeta_resultados / nombre
    exps = [e for e in leer_experimentos(carpeta_resultados) if e.get("test_acc")]
    if not exps:
        raise SystemExit(f"No hay experimentos en {carpeta_resultados}. Ejecuta antes entrenar.py")
    elegido = exps[-1] if ultimo else max(exps, key=lambda e: float(e["test_acc"]))
    return carpeta_resultados / elegido["carpeta"]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("imagenes", nargs="+")
    p.add_argument("--experimento", help="Nombre de la carpeta dentro de resultados/")
    p.add_argument("--ultimo", action="store_true", help="Usa el último experimento entrenado")
    p.add_argument("--resultados", default="resultados")
    args = p.parse_args()

    carpeta = elegir_experimento(args.resultados, args.experimento, args.ultimo)
    info = json.loads((carpeta / "config.json").read_text(encoding="utf-8"))
    cfg = completar_config(info["config"])
    clases = info["clases"]
    print(f"Modelo: {carpeta.name}  (accuracy en test: {info.get('test_acc', '?')}%)")

    modelo = crear_modelo(cfg, len(clases), preentrenado=False)
    modelo.load_state_dict(torch.load(carpeta / "mejor_modelo.pt", map_location="cpu"))
    modelo.eval()
    _, eval_tf = crear_transformaciones(cfg["TAMANO_IMAGEN"])

    for ruta in args.imagenes:
        x = eval_tf(Image.open(ruta).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(modelo(x), 1)[0]
        orden = probs.argsort(descending=True)
        print(f"\n{ruta}  ->  {clases[orden[0]].upper()} ({100 * probs[orden[0]]:.1f}%)")
        for i in orden:
            barra = "█" * int(probs[i] * 30)
            print(f"   {clases[i]:<16}{100 * probs[i]:5.1f}%  {barra}")


if __name__ == "__main__":
    main()
