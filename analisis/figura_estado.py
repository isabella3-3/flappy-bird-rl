# figura de la memoria: de la pantalla del juego al estado que ve la red (4 imagenes de 84x84 en gris)
# juega unos pasos con la red final de Double DQN en un mapa del test y dibuja la pantalla en color
# y las 4 imagenes del estado en ese momento
# uso: python analisis/figura_estado.py   -> resultados/estado_pajaro.png

import os
import sys
# se ejecuta desde cualquier sitio: la carpeta del trabajo va al path (para importar metodos/, entrenamiento/...)
# y se trabaja desde ella (para que las rutas configs/ y resultados/ funcionen)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from entrenamiento import entrenar  # modo determinista
from metodos.imagenes import FlappyImagenes
from metodos.cargar_red import cargar

MAPA = 5000
PASOS = 75  # a los 75 pasos la primera tuberia esta justo delante del pajaro

elegir = cargar("resultados/double_dqn_final/double_dqn_seed1.pt")
env = FlappyImagenes(max_pasos=1000)
state = env.reset(seed=MAPA)
for i in range(PASOS):
    state, reward, terminated, truncated, info = env.step(elegir(state))
foto = env.env.render()  # la pantalla en color (512 x 288)
env.close()

plt.rcParams["font.size"] = 12
# la pantalla es alta y estrecha y las 4 imagenes son cuadradas: anchos distintos para que encajen
fig, ejes = plt.subplots(1, 5, figsize=(10, 3.2), gridspec_kw={"width_ratios": [288 / 512, 1, 1, 1, 1]})
ejes[0].imshow(foto)
ejes[0].set_title("pantalla")
for k in range(4):
    ejes[k + 1].imshow(state[k], cmap="gray", vmin=0, vmax=255)
    ejes[k + 1].set_title("imagen " + str(k + 1))
ejes[4].set_title("imagen 4 (actual)")
for e in ejes:
    e.set_xticks([])
    e.set_yticks([])
fig.tight_layout()
fig.savefig("resultados/estado_pajaro.png", dpi=150, bbox_inches="tight")
print("guardado resultados/estado_pajaro.png")
