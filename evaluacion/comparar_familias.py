# validacion cada 100.000 pasos de DQN, Double DQN (off-policy) y PPO (on-policy)
# tuberias de media en los 10 mapas de validacion, sin azar (la que se usa para quedarse con la mejor red)
# uso: python evaluacion/comparar_familias.py

import os
import sys
# se ejecuta desde cualquier sitio: la carpeta del trabajo va al path (para importar metodos/, entrenamiento/...)
# y se trabaja desde ella (para que las rutas configs/ y resultados/ funcionen)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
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

# un panel por metodo, uno encima de otro y a todo el ancho, para que se lea en la memoria
plt.rcParams["font.size"] = 11
fig, ejes = plt.subplots(3, 1, figsize=(7, 5.6), sharex=True, sharey=True)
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
    ejes[k].text(0.01, 0.95, nombre, transform=ejes[k].transAxes, fontsize=12, fontweight="bold",
                 color=COLORES[nombre], va="top")  # nombre del metodo dentro del panel
    ejes[k].set_ylim(0, 52)
    ejes[k].grid(alpha=0.3)
    ejes[k].legend(fontsize=9, loc="lower right")
ejes[1].set_ylabel("tuberías en validación (media de 10 mapas)")
ejes[2].set_xlabel("pasos de entrenamiento (millones)")
fig.tight_layout()
fig.savefig("resultados/comparar_familias.png", dpi=150)
print("guardado resultados/comparar_familias.png")
