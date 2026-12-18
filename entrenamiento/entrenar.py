# entrenar el DQN en flappy bird con imagenes
# el bucle va por pasos, no por episodios (Tema 7)
# uso: python entrenamiento/entrenar.py configs/dqn_barrido.yaml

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
from metodos.imagenes import FlappyImagenes
from metodos.dqn import AgenteDQN

# modo determinista: con la misma semilla sale lo mismo tambien en la GPU
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False


# jugar sin explorar (epsilon = 0). la partida acaba al chocar o al pasar eval_limite_tuberias
def evaluar(agente, params):
    env = FlappyImagenes(max_pasos=params["eval_max_pasos"],
                         limite_tuberias=params["eval_limite_tuberias"])
    recompensas = []
    tuberias = []
    for i in range(params["episodios_eval"]):
        state = env.reset(seed=params["semilla_eval"] + i)
        total = 0
        fin = False
        while not fin:
            action = agente.act(state, epsilon=0.0)
            state, reward, terminated, truncated, info = env.step(action)
            total = total + reward
            fin = terminated or truncated
        recompensas.append(total)
        tuberias.append(info["score"])
    env.close()
    return recompensas, tuberias


def entrenar(params, carpeta, nombre):
    # semillas para que se pueda repetir
    np.random.seed(params["seed"])
    torch.manual_seed(params["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("usando:", device, flush=True)

    env = FlappyImagenes(max_pasos=params["max_pasos"])
    agente = AgenteDQN(env.n_actions, params, device)
    os.makedirs(carpeta, exist_ok=True)

    # para guardar como va
    recompensas_ep = []
    tuberias_ep = []
    pasos_ep = []  # en que paso acaba cada episodio
    # si el yaml tiene validar_cada: validar cada cierto numero de pasos y quedarse con la mejor red
    # (igual que en entrenamiento/entrenar_ppo.py). si no, se guarda la ultima, como antes
    validar_cada = params.get("validar_cada")
    validaciones = []  # [paso, tuberias media] en los mapas de validacion
    mejor = -1.0
    total = 0
    inicio = time.time()

    state = env.reset(seed=params["seed"])
    for step in range(1, params["pasos_totales"] + 1):
        # a) elegir la accion
        epsilon = agente.epsilon(step)
        action = agente.act(state, epsilon)
        # b) hacerla en el juego
        next_state, reward, terminated, truncated, info = env.step(action)
        # c) guardar en la memoria
        agente.buffer.store(state, action, reward, next_state, terminated)
        # i) seguir desde donde ha llegado
        state = next_state
        total = total + reward
        # d) a g) aprender
        agente.update()
        # h) cada C pasos copiar a la red objetivo
        if step % agente.target_update_freq == 0:
            agente.sync_target_network()
        # validacion: jugar sin azar en los mapas de validacion y guardar la mejor red
        if validar_cada and (step % validar_cada == 0 or step == params["pasos_totales"]):
            _, tub_val = evaluar(agente, params)
            validaciones.append([step, float(np.mean(tub_val))])
            print("paso", step, "| validacion: tuberias", np.mean(tub_val), tub_val, flush=True)
            if np.mean(tub_val) >= mejor:
                mejor = float(np.mean(tub_val))
                os.makedirs(carpeta, exist_ok=True)
                agente.guardar(os.path.join(carpeta, nombre + ".pt"))
        # copia de la red cada cierto numero de pasos, para ver luego como jugaba en cada momento
        if step % params["guardar_cada"] == 0 and step < params["pasos_totales"]:
            agente.guardar(os.path.join(carpeta, nombre + "_paso" + str(step) + ".pt"))
        # fin del episodio: apuntar y empezar otro
        if terminated or truncated:
            recompensas_ep.append(total)
            tuberias_ep.append(info["score"])
            pasos_ep.append(step)
            if len(recompensas_ep) % 100 == 0:
                print("paso", step, "| episodio", len(recompensas_ep),
                      "| recompensa media (ult. 20):", round(np.mean(recompensas_ep[-20:]), 2),
                      "| tuberias media:", round(np.mean(tuberias_ep[-20:]), 2),
                      "| epsilon:", round(epsilon, 3), flush=True)
            total = 0
            state = env.reset()
    env.close()

    tiempo = time.time() - inicio
    print("tiempo de entrenamiento:", round(tiempo / 60, 1), "min", flush=True)

    if validar_cada:
        agente.guardar(os.path.join(carpeta, nombre + "_final.pt"))  # la ultima red, por si acaso
        agente.cargar(os.path.join(carpeta, nombre + ".pt"))         # se evalua la mejor en validacion

    # evaluacion final sin explorar
    rec_eval, tub_eval = evaluar(agente, params)
    print("evaluacion (", params["episodios_eval"], "partidas, epsilon=0): recompensa",
          round(np.mean(rec_eval), 2), "+-", round(np.std(rec_eval), 2),
          "| tuberias", np.mean(tub_eval), flush=True)

    # guardar resultados y modelo
    os.makedirs(carpeta, exist_ok=True)
    datos = {
        "nombre": nombre,
        "params": params,
        "device": device,
        "tiempo_seg": tiempo,
        "recompensas_ep": recompensas_ep,
        "tuberias_ep": tuberias_ep,
        "pasos_ep": pasos_ep,
        "eval_recompensas": rec_eval,
        "eval_tuberias": tub_eval,
        "eval_limite_tuberias": params["eval_limite_tuberias"],
        "eval_exito": float(np.mean(np.array(tub_eval) >= params["eval_limite_tuberias"])),
    }
    if validar_cada:
        datos["validaciones"] = validaciones
    with open(os.path.join(carpeta, nombre + ".json"), "w") as f:
        json.dump(datos, f)
    if not validar_cada:
        agente.guardar(os.path.join(carpeta, nombre + ".pt"))  # sin validacion: la ultima
    print("guardado en", os.path.join(carpeta, nombre + ".json"), flush=True)


if __name__ == "__main__":
    archivo = "configs/dqn_barrido.yaml"
    if len(sys.argv) > 1:
        archivo = sys.argv[1]
    with open(archivo) as f:
        params = yaml.safe_load(f)
    if params["double"]:
        nombre = "double_dqn_seed" + str(params["seed"])
    else:
        nombre = "dqn_seed" + str(params["seed"])
    entrenar(params, "resultados", nombre)
