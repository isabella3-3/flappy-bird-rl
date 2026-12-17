# validacion cada 100.000 pasos de DQN, Double DQN (off-policy) y PPO (on-policy)
# tuberias de media en los 10 mapas de validacion, sin azar (la que se usa para quedarse con la mejor red)
# uso: python comparar_familias.py

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ENTRENAMIENTOS = {
    "DQN": ["resultados/dqn_final/dqn_seed0.json", "resultados/dqn_final/dqn_seed1.json", "resultados/dqn_final/dqn_seed2.json"],
    "Double DQN": ["resultados/double_dqn_final/double_dqn_seed0.json", "resultados/double_dqn_final/double_dqn_seed1.json", "resultados/double_dqn_final/double_dqn_seed2.json"],
    "PPO": ["resultados/ppo_final/ppo_seed0.json", "resultados/ppo_final/ppo_seed1.json", "resultados/ppo_final/ppo_seed2.json"],
}
COLORES = {"DQN": "tab:blue", "Double DQN": "tab:red", "PPO": "tab:green"}

fig, ejes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for k, (nombre, archivos) in enumerate(ENTRENAMIENTOS.items()):
    curvas = []
    for f in archivos:
        validaciones = json.load(open(f))["validaciones"]
        pasos = []
        tuberias = []
        for paso, tub in validaciones:
            pasos.append(paso / 1e6)
            tuberias.append(tub)
        curvas.append(tuberias)
        ejes[k].plot(pasos, tuberias, color=COLORES[nombre], alpha=0.3, linewidth=1)  # cada semilla
    curvas = np.array(curvas)
    ejes[k].plot(pasos, curvas.mean(axis=0), color=COLORES[nombre], marker="o", markersize=4,
                 label="media de " + str(len(archivos)) + " semillas")
    ejes[k].fill_between(pasos, curvas.mean(axis=0) - curvas.std(axis=0), curvas.mean(axis=0) + curvas.std(axis=0),
                         color=COLORES[nombre], alpha=0.15)
    ejes[k].set_title(nombre)
    ejes[k].set_xlabel("pasos de entrenamiento (millones)")
    ejes[k].grid(alpha=0.3)
    ejes[k].legend(fontsize=8, loc="lower right")
ejes[0].set_ylabel("tuberias en validacion (media de 10 mapas)")
fig.suptitle("Validacion cada 100.000 pasos (sin azar, hasta 50 tuberias). lineas finas: cada semilla")
fig.tight_layout()
fig.savefig("resultados/comparar_familias.png", dpi=150)
print("guardado resultados/comparar_familias.png")
