# evaluacion final (test): todos los agentes en los mismos 50 mapas nuevos (5000-5049), sin azar
# aleatorio, regla simple y DQN, Double DQN y PPO (2M pasos, 3 semillas cada uno)
# uso: python evaluacion/evaluar_test.py          (todos)
#      python evaluacion/evaluar_test.py PPO      (solo ese metodo; el resto de resultados se queda igual)

import os
import sys
# se ejecuta desde cualquier sitio: la carpeta del trabajo va al path (para importar metodos/, entrenamiento/...)
# y se trabaja desde ella (para que las rutas configs/ y resultados/ funcionen)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import json
from multiprocessing import Pool
import numpy as np
import yaml
from metodos.cargar_red import REDES

with open("configs/dqn_barrido.yaml") as f:
    base = yaml.safe_load(f)

# ajustes del test
TEST = dict(base)
TEST["episodios_eval"] = base["episodios_test"]
TEST["semilla_eval"] = base["semilla_test"]

AGENTES = REDES  # las redes finales de cada metodo (metodos/cargar_red.py)
CONFIG_PPO = {"PPO": "configs/ppo_final.yaml"}


# una red entrenada: la cargo y juego los mapas de test
def evaluar_red(metodo, fichero):
    import torch
    from entrenamiento import entrenar
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if metodo in CONFIG_PPO:
        from metodos.ppo import AgentePPO
        with open(CONFIG_PPO[metodo]) as f:
            params = yaml.safe_load(f)
        agente = AgentePPO(2, params, device)
    else:
        from metodos.dqn import AgenteDQN
        params = dict(base)
        params["buffer_capacity"] = 1  # para jugar no hace falta memoria
        agente = AgenteDQN(2, params, device)
    agente.cargar(fichero)
    rec, tub = entrenar.evaluar(agente, TEST)
    return metodo, fichero, rec, tub


def evaluar_azar():
    from metodos.imagenes import FlappyImagenes
    env = FlappyImagenes(max_pasos=base["eval_max_pasos"], limite_tuberias=base["eval_limite_tuberias"])
    env.env.action_space.seed(base["semilla_test"])
    rec = []
    tub = []
    for i in range(base["episodios_test"]):
        env.reset(seed=base["semilla_test"] + i)
        total = 0
        fin = False
        while not fin:
            _, r, t, tr, info = env.step(env.env.action_space.sample())
            total = total + r
            fin = t or tr
        rec.append(total)
        tub.append(info["score"])
    env.close()
    return "Aleatorio", "-", rec, tub


def evaluar_regla():
    from metodos import regla
    rec, tub = regla.jugar(base["episodios_test"], base["semilla_test"], base["eval_limite_tuberias"], base["eval_max_pasos"])
    return "Regla simple", "-", rec.tolist(), tub.tolist()


if __name__ == "__main__":
    print("test:", base["episodios_test"], "mapas desde el", base["semilla_test"],
          "| hasta", base["eval_limite_tuberias"], "tuberias", flush=True)
    # que metodos evaluo: todos, o solo los que se pongan al ejecutarlo
    metodos = list(AGENTES)
    if len(sys.argv) > 1:
        metodos = sys.argv[1:]
    resultados = {}
    # 4 evaluaciones a la vez
    with Pool(4) as pool:
        trabajos = []
        if len(sys.argv) == 1:
            trabajos = [pool.apply_async(evaluar_azar), pool.apply_async(evaluar_regla)]
        for metodo in metodos:
            ficheros = AGENTES[metodo]
            for f in ficheros:
                # si falta una red, me la salto
                if not os.path.exists(f):
                    print("no encuentro", f, "-> me lo salto", flush=True)
                    continue
                trabajos.append(pool.apply_async(evaluar_red, (metodo, f)))
        for t in trabajos:
            metodo, fichero, rec, tub = t.get()
            if metodo not in resultados:
                resultados[metodo] = []
            resultados[metodo].append({"red": fichero, "recompensas": [float(x) for x in rec], "tuberias": [int(x) for x in tub]})
            print(metodo, os.path.basename(fichero), "-> tuberias media", round(np.mean(tub), 1),
                  "| exito", round(100 * np.mean(np.array(tub) >= base["eval_limite_tuberias"])), "%", flush=True)

    # si solo se evaluan algunos metodos, los resultados que ya habia de los demas se conservan
    os.makedirs("resultados/test", exist_ok=True)
    if os.path.exists("resultados/test/eval_test.json"):
        with open("resultados/test/eval_test.json") as f:
            anteriores = json.load(f)["resultados"]
        for metodo in anteriores:
            if metodo not in resultados:
                resultados[metodo] = anteriores[metodo]
        # mismo orden que antes, y los nuevos al final
        ordenados = {}
        for metodo in list(anteriores) + list(resultados):
            ordenados[metodo] = resultados[metodo]
        resultados = ordenados
    datos = {"mapas": base["episodios_test"], "semilla_test": base["semilla_test"],
             "limite_tuberias": base["eval_limite_tuberias"], "resultados": resultados}
    with open("resultados/test/eval_test.json", "w") as f:
        json.dump(datos, f)
    print("guardado resultados/test/eval_test.json")
