# primera prueba: ver jugar al pajaro pulsando al azar
# (el aleatorio de la tabla final sale de evaluacion/evaluar_test.py)

import os
import sys
# se ejecuta desde cualquier sitio: la carpeta del trabajo va al path (para importar metodos/, entrenamiento/...)
# y se trabaja desde ella (para que las rutas configs/ y resultados/ funcionen)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import gymnasium as gym
import flappy_bird_gymnasium
import numpy as np


# juega una partida pulsando al azar
# devuelve los pasos, las tuberias que pasa y la recompensa total
def jugar(env, semilla):
    estado, info = env.reset(seed=semilla)
    env.action_space.seed(semilla)  # si no, cada vez sale distinto
    pasos = 0
    total = 0
    fin = False
    while not fin:
        accion = env.action_space.sample()  # 0 = nada, 1 = saltar
        estado, recompensa, terminated, truncated, info = env.step(accion)
        total = total + recompensa
        pasos = pasos + 1
        fin = terminated or truncated
    return pasos, info["score"], total


# primero 3 partidas con ventana para verlo
env = gym.make("FlappyBird-v0", render_mode="human", use_lidar=False)
for i in range(3):
    pasos, tuberias, total = jugar(env, i)
    print("partida", i + 1, "->", pasos, "pasos,", tuberias, "tuberias, recompensa", round(total, 1))
env.close()

# ahora 100 partidas sin ventana (mas rapido) y saco la media
env = gym.make("FlappyBird-v0", use_lidar=False)
lista_pasos = []
lista_tuberias = []
lista_recompensas = []
for i in range(100):
    pasos, tuberias, total = jugar(env, 100 + i)
    lista_pasos.append(pasos)
    lista_tuberias.append(tuberias)
    lista_recompensas.append(total)
env.close()

print()
print("baseline azar (100 partidas):")
print("pasos medios:", np.mean(lista_pasos))
print("tuberias medias:", np.mean(lista_tuberias))
print("recompensa media:", round(np.mean(lista_recompensas), 2), "+-", round(np.std(lista_recompensas), 2))
