# entrenar PPO en flappy bird con imagenes
# jugar n pasos, repasar el lote K veces con el recorte y tirarlo
# cada cierto numero de pasos se valida y se guarda la mejor red (PPO sube y baja mucho)
# uso: python entrenamiento/entrenar_ppo.py configs/ppo_final.yaml [semilla]

import os
import sys
# se ejecuta desde cualquier sitio: la carpeta del trabajo va al path (para importar metodos/, entrenamiento/...)
# y se trabaja desde ella (para que las rutas configs/ y resultados/ funcionen)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import json
import time
import numpy as np
import torch
import yaml
from entrenamiento import entrenar  # modo determinista y la funcion evaluar (la misma que el DQN)
from metodos.imagenes import FlappyImagenes
from metodos.ppo import AgentePPO


def entrenar_ppo(params, carpeta, nombre):
    np.random.seed(params["seed"])
    torch.manual_seed(params["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("usando:", device, flush=True)

    env = FlappyImagenes(max_pasos=params["max_pasos"])
    agente = AgentePPO(env.n_actions, params, device)
    os.makedirs(carpeta, exist_ok=True)

    recompensas_ep = []
    tuberias_ep = []
    pasos_ep = []
    validaciones = []  # [paso, tuberias media] en los mapas de validacion
    mejor = -1.0       # mejor media de tuberias en validacion hasta ahora
    total = 0
    inicio = time.time()
    # el lote de n pasos (luego se tira)
    states, actions, rewards, next_states, terminateds, fines, log_probs = [], [], [], [], [], [], []

    state = env.reset(seed=params["seed"])
    for step in range(1, params["pasos_totales"] + 1):
        # 1. jugar con la politica actual, guardando tambien log pi(a|s)
        action, log_prob = agente.act(state, con_log_prob=True)
        next_state, reward, terminated, truncated, info = env.step(action)
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        next_states.append(next_state)
        terminateds.append(terminated)
        fines.append(terminated or truncated)
        log_probs.append(log_prob)
        state = next_state
        total = total + reward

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

        # 2-3. cada n pasos: GAE, K pasadas con recorte, y tirar el lote
        if len(states) == agente.n_pasos:
            agente.update(states, actions, rewards, next_states, terminateds, fines, log_probs)
            states, actions, rewards, next_states, terminateds, fines, log_probs = [], [], [], [], [], [], []

        # cada validar_cada pasos: jugar sin azar en los mapas de validacion y guardar la mejor red
        # (con el nombre de siempre, asi evaluacion/evaluar_test.py la usa sin cambios)
        if step % params.get("validar_cada", 100000) == 0 or step == params["pasos_totales"]:
            _, tub_val = entrenar.evaluar(agente, params)
            validaciones.append([step, float(np.mean(tub_val))])
            print("paso", step, "| validacion: tuberias", np.mean(tub_val), tub_val, flush=True)
            if np.mean(tub_val) >= mejor:
                mejor = float(np.mean(tub_val))
                agente.guardar(os.path.join(carpeta, nombre + ".pt"))

        if step % params["guardar_cada"] == 0 and step < params["pasos_totales"]:
            agente.guardar(os.path.join(carpeta, nombre + "_paso" + str(step) + ".pt"))
    env.close()

    tiempo = time.time() - inicio
    print("tiempo de entrenamiento:", round(tiempo / 60, 1), "min", flush=True)

    agente.guardar(os.path.join(carpeta, nombre + "_final.pt"))  # la ultima red, por si acaso
    agente.cargar(os.path.join(carpeta, nombre + ".pt"))         # se evalua la mejor en validacion

    # evaluacion igual que el DQN
    rec_eval, tub_eval = entrenar.evaluar(agente, params)
    print("evaluacion (", params["episodios_eval"], "partidas, sin azar): recompensa",
          round(np.mean(rec_eval), 2), "+-", round(np.std(rec_eval), 2), "| tuberias", np.mean(tub_eval), flush=True)

    datos = {
        "nombre": nombre, "params": params, "device": device, "tiempo_seg": tiempo,
        "recompensas_ep": recompensas_ep, "tuberias_ep": tuberias_ep, "pasos_ep": pasos_ep,
        "eval_recompensas": rec_eval, "eval_tuberias": tub_eval,
        "eval_limite_tuberias": params["eval_limite_tuberias"],
        "validaciones": validaciones,
        "eval_exito": float(np.mean(np.array(tub_eval) >= params["eval_limite_tuberias"])),
    }
    with open(os.path.join(carpeta, nombre + ".json"), "w") as f:
        json.dump(datos, f)
    print("guardado en", os.path.join(carpeta, nombre + ".json"), flush=True)


if __name__ == "__main__":
    archivo = "configs/ppo_final.yaml"
    if len(sys.argv) > 1:
        archivo = sys.argv[1]
    with open(archivo) as f:
        params = yaml.safe_load(f)
    if len(sys.argv) > 2:
        params["seed"] = int(sys.argv[2])  # otra semilla sin tocar el yaml
    carpeta = params.get("carpeta", "resultados/ppo_final")
    prefijo = params.get("prefijo", os.path.basename(carpeta))  # ppo -> ppo_seed0, ppo_seed1...
    entrenar_ppo(params, carpeta, prefijo + "_seed" + str(params["seed"]))
