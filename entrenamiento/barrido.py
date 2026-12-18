# barrido de hiperparametros: cambia uno cada vez (el resto como en su yaml base), con varias semillas
# lanza varios entrenamientos a la vez y se salta los que ya estan hechos
# uso: python entrenamiento/barrido.py configs/barrido_lr_y_C.yaml

import os
import sys
# se ejecuta desde cualquier sitio: la carpeta del trabajo va al path (para importar metodos/, entrenamiento/...)
# y se trabaja desde ella (para que las rutas configs/ y resultados/ funcionen)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import contextlib
from multiprocessing import Pool
import yaml
from entrenamiento.entrenar import entrenar


# un entrenamiento, con los prints a su txt
def lanzar(prueba):
    params, carpeta, nombre = prueba
    os.makedirs(carpeta, exist_ok=True)
    with open(os.path.join(carpeta, nombre + ".txt"), "w") as log:
        with contextlib.redirect_stdout(log):
            entrenar(params, carpeta, nombre)
    return nombre


if __name__ == "__main__":
    archivo = "configs/barrido_lr_y_C.yaml"
    if len(sys.argv) > 1:
        archivo = sys.argv[1]
    with open(archivo) as f:
        barrido = yaml.safe_load(f)
    with open(barrido["base"]) as f:
        base = yaml.safe_load(f)
    carpeta = barrido["carpeta"]

    # lista de entrenamientos
    pruebas = []
    hechos = []
    for hiper, valores in barrido["barrer"].items():
        for valor in valores:
            for seed in barrido["semillas"]:
                params = dict(base)
                params[hiper] = valor
                params["seed"] = seed
                # nombre con los valores barridos (asi la prueba lr=0.0001, C=1000 no se repite)
                nombre = ""
                for h in barrido["barrer"]:
                    nombre = nombre + h + "_" + str(params[h]) + "_"
                nombre = nombre + "seed" + str(seed)
                # para los finales: nombre corto (el prefijo puede depender del valor, p. ej. dqn / double_dqn)
                if "prefijo" in barrido:
                    prefijo = barrido["prefijo"]
                    if isinstance(prefijo, dict):
                        prefijo = prefijo[valor]
                    nombre = prefijo + "_seed" + str(seed)
                if nombre in hechos:
                    continue
                hechos.append(nombre)
                if os.path.exists(os.path.join(carpeta, nombre + ".json")):
                    print("ya hecho:", nombre)
                    continue
                pruebas.append((params, carpeta, nombre))

    print("entrenamientos que faltan:", len(pruebas), "| a la vez:", barrido["procesos_a_la_vez"])
    # varios entrenamientos a la vez
    with Pool(barrido["procesos_a_la_vez"]) as pool:
        for nombre in pool.imap_unordered(lanzar, pruebas):
            print("terminado:", nombre, flush=True)
    print("barrido terminado")
