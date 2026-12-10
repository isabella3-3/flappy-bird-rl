# evaluacion final (test): todos los agentes en los mismos 50 mapas nuevos (5000-5049), sin azar
# el A2C no esta porque se paro a mitad y no tiene red final
# uso: python evaluar_test.py

import json
import os
from multiprocessing import Pool
import numpy as np
import yaml

with open("configs/base.yaml") as f:
    base = yaml.safe_load(f)

# ajustes del test
TEST = dict(base)
TEST["episodios_eval"] = base["episodios_test"]
TEST["semilla_eval"] = base["semilla_test"]

AGENTES = {
    "DQN": ["resultados/final/dqn_seed0.pt", "resultados/final/dqn_seed1.pt", "resultados/final/dqn_seed2.pt"],
    "Double DQN": ["resultados/final/double_dqn_seed0.pt", "resultados/final/double_dqn_seed1.pt", "resultados/final/double_dqn_seed2.pt"],
    "PPO (valores de las diapositivas)": ["resultados/ppo/ppo_seed0.pt"],
    "PPO (basado en Schulman 2017, Atari)": ["resultados/ppo_atari/ppo_atari_seed0.pt"],
}
CONFIG_PPO = {
    "PPO (valores de las diapositivas)": "configs/ppo.yaml",
    "PPO (basado en Schulman 2017, Atari)": "configs/ppo_atari.yaml",
}


# una red entrenada: la cargo y juego los mapas de test
def evaluar_red(metodo, fichero):
    import torch
    import entrenar
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if metodo in CONFIG_PPO:
        from ppo import AgentePPO
        with open(CONFIG_PPO[metodo]) as f:
            params = yaml.safe_load(f)
        agente = AgentePPO(2, params, device)
    else:
        from dqn import AgenteDQN
        params = dict(base)
        params["buffer_capacity"] = 1  # para jugar no hace falta memoria
        agente = AgenteDQN(2, params, device)
    agente.cargar(fichero)
    rec, tub = entrenar.evaluar(agente, TEST)
    return metodo, fichero, rec, tub


def evaluar_azar():
    from imagenes import FlappyImagenes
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
    import regla
    rec, tub = regla.jugar(base["episodios_test"], base["semilla_test"], base["eval_limite_tuberias"], base["eval_max_pasos"])
    return "Regla simple", "-", rec.tolist(), tub.tolist()


if __name__ == "__main__":
    print("test:", base["episodios_test"], "mapas desde el", base["semilla_test"],
          "| hasta", base["eval_limite_tuberias"], "tuberias", flush=True)
    resultados = {}
    # 4 evaluaciones a la vez
    with Pool(4) as pool:
        trabajos = [pool.apply_async(evaluar_azar), pool.apply_async(evaluar_regla)]
        for metodo, ficheros in AGENTES.items():
            for f in ficheros:
                # las redes de PPO no estan en GitHub (no aprendieron); si falta una, me la salto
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

    os.makedirs("resultados/test", exist_ok=True)
    datos = {"mapas": base["episodios_test"], "semilla_test": base["semilla_test"],
             "limite_tuberias": base["eval_limite_tuberias"], "resultados": resultados}
    with open("resultados/test/eval_test.json", "w") as f:
        json.dump(datos, f)
    print("guardado resultados/test/eval_test.json")
