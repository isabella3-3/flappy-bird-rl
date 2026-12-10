# flappy bird devolviendo imagenes en vez de los 12 numeros (Tema 7)

from collections import deque
from itertools import cycle
import numpy as np
import gymnasium as gym
import flappy_bird_gymnasium
from PIL import Image


# foto del juego (512x288 color) -> 84x84 gris
def simplificar(foto):
    foto = foto[:404]  # quito el suelo de abajo, no aporta nada
    img = Image.fromarray(foto)
    img = img.convert("L")  # gris
    img = img.resize((84, 84))
    return np.array(img, dtype=np.uint8)


class FlappyImagenes:
    def __init__(self, max_pasos=1000, limite_tuberias=None):
        # max_pasos: corto la partida si dura mucho. limite_tuberias: para la evaluacion
        self.env = gym.make("FlappyBird-v0", render_mode="rgb_array",
                            use_lidar=False, max_episode_steps=max_pasos,
                            score_limit=limite_tuberias)
        self.n_actions = 2  # 0 = nada, 1 = saltar
        self.pila = deque(maxlen=4)  # las 4 ultimas imagenes

    def reset(self, seed=None):
        self.env.reset(seed=seed)
        # reinicio la animacion de las alas (si no, el mismo mapa no da siempre lo mismo)
        self.env.unwrapped._player_idx_gen = cycle([0, 1, 2, 1])
        img = simplificar(self.env.render())
        # al principio no hay 4 imagenes, asi que repito la primera
        for i in range(4):
            self.pila.append(img)
        return np.array(self.pila)  # forma (4, 84, 84)

    def step(self, accion):
        _, reward, terminated, truncated, info = self.env.step(accion)
        self.pila.append(simplificar(self.env.render()))  # entra la nueva, sale la mas vieja
        return np.array(self.pila), reward, terminated, truncated, info

    def close(self):
        self.env.close()
