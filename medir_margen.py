# con cuanto margen pasa el pajaro por los huecos (distancia minima al borde del tubo, en px)
# hueco de 100 px y pajaro de 24 px: por el centro el margen seria 38 px
# juega los mapas de test hasta 50 tuberias con las redes finales y guarda resultados/analisis/margen.txt
# uso: python medir_margen.py

import os
import numpy as np
import torch
import yaml
import entrenar  # modo determinista
from imagenes import FlappyImagenes
from dqn import RedQ

ALTO_PAJARO = 24
ANCHO_PAJARO = 34
ANCHO_TUBO = 52
ALTO_TUBO = 320

with open("configs/base.yaml") as f:
    base = yaml.safe_load(f)
metodos = {
    "DQN": ["resultados/final/dqn_seed0.pt", "resultados/final/dqn_seed1.pt", "resultados/final/dqn_seed2.pt"],
    "Double DQN": ["resultados/final/double_dqn_seed0.pt", "resultados/final/double_dqn_seed1.pt", "resultados/final/double_dqn_seed2.pt"],
}
device = "cuda" if torch.cuda.is_available() else "cpu"
env = FlappyImagenes(max_pasos=base["eval_max_pasos"], limite_tuberias=base["eval_limite_tuberias"])
juego = env.env.unwrapped


# margen minimo en cada tuberia que pasa (las de una red, en todos los mapas de test)
def medir(archivo):
    red = RedQ(2).to(device)
    red.load_state_dict(torch.load(archivo, map_location=device))
    margenes = []
    for i in range(base["episodios_test"]):
        state = env.reset(seed=base["semilla_test"] + i)
        margen_tubo = {}  # para cada tuberia, el minimo margen visto
        dentro_ahora = []
        paso = 0
        fin = False
        while not fin:
            paso = paso + 1
            with torch.no_grad():
                q = red(torch.as_tensor(state, device=device).unsqueeze(0))
            action = int(torch.argmax(q).item())
            state, reward, terminated, truncated, info = env.step(action)
            fin = terminated or truncated
            if terminated:
                # la tuberia donde se choca no cuenta como pasada
                for clave in dentro_ahora:
                    if clave in margen_tubo:
                        del margen_tubo[clave]
                break
            dentro_ahora = []
            # miro si el pajaro esta dentro de alguna tuberia
            for arriba, abajo in zip(juego._upper_pipes, juego._lower_pipes):
                dentro = (juego._player_x + ANCHO_PAJARO > abajo["x"]) and (juego._player_x < abajo["x"] + ANCHO_TUBO)
                if dentro:
                    borde_arriba = arriba["y"] + ALTO_TUBO  # donde acaba el tubo de arriba
                    borde_abajo = abajo["y"]                # donde empieza el tubo de abajo
                    m_arriba = juego._player_y - borde_arriba
                    m_abajo = borde_abajo - (juego._player_y + ALTO_PAJARO)
                    m = min(m_arriba, m_abajo)
                    # x + 4*paso sirve para reconocer cada tuberia (avanzan 4 px por paso)
                    clave = round(abajo["x"] + 4 * paso)
                    dentro_ahora.append(clave)
                    if clave not in margen_tubo or m < margen_tubo[clave]:
                        margen_tubo[clave] = m
        margenes = margenes + list(margen_tubo.values())
    return np.array(margenes)


lineas = ["margen al pasar por los huecos (mapas de test " + str(base["semilla_test"]) + "-" +
          str(base["semilla_test"] + base["episodios_test"] - 1) + ", hasta " + str(base["eval_limite_tuberias"]) +
          " tuberias). maximo posible 38 px", ""]
for metodo, archivos in metodos.items():
    todos = []
    for archivo in archivos:
        m = medir(archivo)
        todos = todos + list(m)
        lineas.append(metodo + " " + os.path.basename(archivo) + ": " + str(len(m)) + " tuberias | margen medio " +
                      str(round(m.mean(), 1)) + " px | con menos de 5 px: " + str(round(100 * np.mean(m < 5), 1)) + " %")
        print(lineas[-1], flush=True)
    todos = np.array(todos)
    lineas.append(metodo + " (3 semillas juntas): " + str(len(todos)) + " tuberias | margen medio " +
                  str(round(todos.mean(), 1)) + " px | minimo " + str(todos.min()) + " px | con menos de 5 px: " +
                  str(round(100 * np.mean(todos < 5), 1)) + " %")
    lineas.append("")
env.close()

os.makedirs("resultados/analisis", exist_ok=True)
with open("resultados/analisis/margen.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lineas) + "\n")
print("\n".join(lineas))
print("guardado resultados/analisis/margen.txt")
