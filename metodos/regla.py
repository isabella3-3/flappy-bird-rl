# baseline 2: una regla muy simple, sin aprendizaje
# "si el pajaro esta demasiado cerca del tubo de abajo de la siguiente tuberia, salta"
# no mira las imagenes: lee las posiciones del juego
# uso: python metodos/regla.py            (calcula los resultados)
#      python metodos/regla.py ver 5000   (la ves jugar en una ventana, en el mapa 5000)

import os
import sys
# se ejecuta desde cualquier sitio: la carpeta del trabajo va al path (para importar metodos/, entrenamiento/...)
# y se trabaja desde ella (para que las rutas configs/ y resultados/ funcionen)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import json
import numpy as np
import yaml
from metodos.imagenes import FlappyImagenes

ALTO_PAJARO = 24
ANCHO_TUBO = 52
MARGEN = 15  # salta si la parte de abajo del pajaro esta a menos de 15 px del tubo de abajo

with open("configs/dqn_barrido.yaml") as f:
    base = yaml.safe_load(f)


def accion_regla(juego):
    # la siguiente tuberia: la mas cercana que el pajaro todavia no ha dejado atras
    siguiente = None
    for abajo in juego._lower_pipes:
        if abajo["x"] + ANCHO_TUBO > juego._player_x:
            if siguiente is None or abajo["x"] < siguiente["x"]:
                siguiente = abajo
    if siguiente is None:
        return 0
    if juego._player_y + ALTO_PAJARO > siguiente["y"] - MARGEN:
        return 1  # saltar
    return 0


def jugar(partidas, semilla, limite=None, max_pasos=1000):
    env = FlappyImagenes(max_pasos=max_pasos, limite_tuberias=limite)
    juego = env.env.unwrapped
    recompensas = []
    tuberias = []
    for i in range(partidas):
        env.reset(seed=semilla + i)
        total = 0
        fin = False
        while not fin:
            _, r, t, tr, info = env.step(accion_regla(juego))
            total = total + r
            fin = t or tr
        recompensas.append(total)
        tuberias.append(info["score"])
    env.close()
    return np.array(recompensas), np.array(tuberias)


def ver_jugar(mapa):
    import pygame
    env = FlappyImagenes(max_pasos=base["eval_max_pasos"], limite_tuberias=base["eval_limite_tuberias"])
    juego = env.env.unwrapped
    pygame.init()
    pantalla = pygame.display.set_mode((288, 512))
    reloj = pygame.time.Clock()
    env.reset(seed=mapa)
    fin = False
    while not fin:
        pygame.event.pump()
        _, r, t, tr, info = env.step(accion_regla(juego))
        fin = t or tr
        foto = env.env.render()
        pantalla.blit(pygame.surfarray.make_surface(foto.swapaxes(0, 1)), (0, 0))
        pygame.display.flip()
        reloj.tick(30)
    print("regla, mapa", mapa, "-> tuberias:", info["score"])
    env.close()
    pygame.quit()


if __name__ == "__main__" and "ver" in sys.argv:
    mapa = 5000  # el primer mapa del test
    if len(sys.argv) > 2:
        mapa = int(sys.argv[2])
    ver_jugar(mapa)
    sys.exit()

if __name__ == "__main__":
    # como el aleatorio: 100 partidas con el limite del entrenamiento (1000 pasos)
    rec, tub = jugar(100, 100)
    print("regla, 100 partidas (max 1000 pasos): recompensa", round(rec.mean(), 2), "+-", round(rec.std(), 2),
          "| tuberias", round(tub.mean(), 1))
    # en los mapas de validacion y con el limite de 50, como la evaluacion de cada entrenamiento
    rec_eval, tub_eval = jugar(base["episodios_eval"], base["semilla_eval"], base["eval_limite_tuberias"], base["eval_max_pasos"])
    print("regla, evaluacion (", base["episodios_eval"], "mapas, hasta", base["eval_limite_tuberias"], "tuberias):",
          "tuberias", [int(x) for x in tub_eval], "| media", tub_eval.mean(),
          "| exito", round(100 * np.mean(tub_eval >= base["eval_limite_tuberias"])), "%",
          "| recompensa", round(rec_eval.mean(), 1), "+-", round(rec_eval.std(), 1))
    # lo guardo para la linea de la regla en las curvas (evaluacion/resultados_finales.py)
    os.makedirs("resultados/comparacion", exist_ok=True)
    with open("resultados/comparacion/regla.json", "w") as f:
        json.dump({"recompensas_100": rec.tolist(), "tuberias_100": tub.tolist(),
                   "eval_recompensas": rec_eval.tolist(), "eval_tuberias": tub_eval.tolist()}, f)
