# curvas de aprendizaje de los metodos on-policy (A2C, PPO) frente al DQN, misma semilla (0)
# un punto cada 100 partidas: media de las ultimas 20
# el A2C se paro a mitad y no tiene json, asi que sus datos salen de su txt
# uso: python comparar_familias.py

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# del json de un entrenamiento: cada 100 partidas, la media de las ultimas 20
def leer_json(archivo):
    d = json.load(open(archivo))
    pasos = []
    recompensas = []
    tuberias = []
    for k in range(100, len(d["pasos_ep"]) + 1, 100):
        pasos.append(d["pasos_ep"][k - 1])
        recompensas.append(np.mean(d["recompensas_ep"][k - 20:k]))
        tuberias.append(np.mean(d["tuberias_ep"][k - 20:k]))
    return pasos, recompensas, tuberias


# del txt (lo que se escribia cada 100 partidas):
# "paso 5000 | episodio 100 | recompensa media (ult. 20): -6.75 | tuberias media: 0.0 | ..."
def leer_txt(archivo):
    pasos = []
    recompensas = []
    tuberias = []
    for linea in open(archivo):
        if linea.startswith("paso "):
            partes = linea.split("|")
            pasos.append(int(partes[0].split()[1]))
            recompensas.append(float(partes[2].split(":")[1]))
            tuberias.append(float(partes[3].split(":")[1]))
    return pasos, recompensas, tuberias


metodos = [
    ["DQN", leer_json("resultados/final/dqn_seed0.json"), "tab:blue"],
    ["A2C (parado tras la partida 1100)", leer_txt("resultados/a2c/a2c_seed0.txt"), "tab:orange"],
    ["PPO 1 (valores de las diapositivas)", leer_json("resultados/ppo/ppo_seed0.json"), "tab:red"],
    ["PPO 2 (basado en Schulman 2017, Atari)", leer_json("resultados/ppo_atari/ppo_atari_seed0.json"), "tab:green"],
]

fig, ejes = plt.subplots(1, 2, figsize=(13, 4.5))
for nombre, (pasos, recompensas, tuberias), color in metodos:
    ejes[0].plot(pasos, recompensas, color=color, label=nombre, marker=".", markersize=3)
    ejes[1].plot(pasos, tuberias, color=color, label=nombre, marker=".", markersize=3)
ejes[0].axhline(-7.5, color="gray", linestyle="--", linewidth=1)  # pajaro al azar
for e in ejes:
    e.set_xlabel("pasos de entrenamiento")
    e.grid(alpha=0.3)
ejes[0].set_ylabel("retorno por partida (media ult. 20)")
ejes[1].set_ylabel("tuberias por partida (media ult. 20)")
ejes[1].axhline(0, color="gray", linestyle="--", linewidth=1)
ejes[0].legend(fontsize=8)
ejes[0].set_title("Retorno (linea gris: pajaro al azar)")
ejes[1].set_title("Tuberias")
fig.suptitle("Metodos on-policy frente a DQN (semilla 0, mismo presupuesto de 200.000 pasos)")
fig.tight_layout()
fig.savefig("resultados/comparar_familias.png", dpi=150)
print("guardado resultados/comparar_familias.png")
