# entrenar el actor-critico (A2C) en flappy bird con imagenes
# jugar n pasos, actualizar actor y critico con ellos y tirarlos
# uso: python entrenar_a2c.py configs/a2c.yaml

import json
import os
import sys
import time
import numpy as np
import torch
import yaml
import entrenar  # modo determinista y la funcion evaluar (la misma que el DQN)
from imagenes import FlappyImagenes
from a2c import AgenteA2C


def entrenar_a2c(params, carpeta, nombre):
    np.random.seed(params["seed"])
    torch.manual_seed(params["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("usando:", device, flush=True)

    env = FlappyImagenes(max_pasos=params["max_pasos"])
    agente = AgenteA2C(env.n_actions, params, device)
    os.makedirs(carpeta, exist_ok=True)

    recompensas_ep = []
    tuberias_ep = []
    pasos_ep = []
    total = 0
    inicio = time.time()
    # lo que se guarda durante los n pasos (luego se tira)
    states, actions, rewards, next_states, terminateds, fines = [], [], [], [], [], []

    state = env.reset(seed=params["seed"])
    for step in range(1, params["pasos_totales"] + 1):
        # 1. jugar con la politica actual (la accion se sortea)
        action = agente.act(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        next_states.append(next_state)
        terminateds.append(terminated)
        fines.append(terminated or truncated)
        state = next_state
        total = total + reward

        # fin del episodio: apuntar y empezar otro
        if terminated or truncated:
            recompensas_ep.append(total)
            tuberias_ep.append(info["score"])
            pasos_ep.append(step)
            if len(recompensas_ep) % 100 == 0:
                print("paso", step, "| episodio", len(recompensas_ep),
                      "| recompensa media (ult. 20):", round(np.mean(recompensas_ep[-20:]), 2),
                      "| tuberias media:", round(np.mean(tuberias_ep[-20:]), 2), flush=True)
            total = 0
            state = env.reset()

        # 2-4. cada n pasos: actualizar actor y critico y tirar los datos (on-policy)
        if len(states) == agente.n_pasos:
            agente.update(states, actions, rewards, next_states, terminateds, fines)
            states, actions, rewards, next_states, terminateds, fines = [], [], [], [], [], []

        if step % params["guardar_cada"] == 0 and step < params["pasos_totales"]:
            agente.guardar(os.path.join(carpeta, nombre + "_paso" + str(step) + ".pt"))
    env.close()

    tiempo = time.time() - inicio
    print("tiempo de entrenamiento:", round(tiempo / 60, 1), "min", flush=True)

    # evaluacion igual que el DQN
    rec_eval, tub_eval = entrenar.evaluar(agente, params)
    print("evaluacion (", params["episodios_eval"], "partidas, sin azar): recompensa",
          round(np.mean(rec_eval), 2), "+-", round(np.std(rec_eval), 2), "| tuberias", np.mean(tub_eval), flush=True)

    datos = {
        "nombre": nombre, "params": params, "device": device, "tiempo_seg": tiempo,
        "recompensas_ep": recompensas_ep, "tuberias_ep": tuberias_ep, "pasos_ep": pasos_ep,
        "eval_recompensas": rec_eval, "eval_tuberias": tub_eval,
        "eval_limite_tuberias": params["eval_limite_tuberias"],
        "eval_exito": float(np.mean(np.array(tub_eval) >= params["eval_limite_tuberias"])),
    }
    with open(os.path.join(carpeta, nombre + ".json"), "w") as f:
        json.dump(datos, f)
    agente.guardar(os.path.join(carpeta, nombre + ".pt"))
    print("guardado en", os.path.join(carpeta, nombre + ".json"), flush=True)


if __name__ == "__main__":
    archivo = "configs/a2c.yaml"
    if len(sys.argv) > 1:
        archivo = sys.argv[1]
    with open(archivo) as f:
        params = yaml.safe_load(f)
    entrenar_a2c(params, "resultados/a2c", "a2c_seed" + str(params["seed"]))
