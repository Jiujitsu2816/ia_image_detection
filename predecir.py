"""
Usa un modelo ya entrenado para reconocer una o varias imágenes nuevas.

    python predecir.py foto.jpg
    python predecir.py foto1.jpg foto2.png --modelo resnet18
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from entrenar import crear_modelo, crear_transformaciones


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("imagenes", nargs="+")
    p.add_argument("--modelo", choices=["cnn", "resnet18"], default="cnn")
    p.add_argument("--resultados", default="resultados")
    args = p.parse_args()

    carpeta = Path(args.resultados) / args.modelo
    config = json.loads((carpeta / "config.json").read_text())
    clases = config["clases"]

    modelo = crear_modelo(args.modelo, len(clases), preentrenado=False)
    modelo.load_state_dict(torch.load(carpeta / "mejor_modelo.pt", map_location="cpu"))
    modelo.eval()
    _, eval_tf = crear_transformaciones(config["tam"])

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
