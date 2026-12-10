# probar las redes finales en recorridos dificiles hechos a mano (no al azar), hasta 50 tuberias
# el juego tiene 8 alturas de hueco: 0 = el mas alto ... 7 = el mas bajo
# recorridos: zigzag (bajo, alto, bajo, alto...), bajo, alto, escalera
# uso: python probar_dificil.py                     (las 6 redes finales, guarda resultados/analisis/recorridos_dificiles.txt)
#      python probar_dificil.py red.pt zigzag ver   (una red y un recorrido, en una ventana)

import os
import sys
import pygame
import torch
import yaml
import entrenar  # modo determinista
from imagenes import FlappyImagenes
from dqn import RedQ

ALTURAS = [20, 30, 40, 50, 60, 70, 80, 90]  # las 8 alturas de hueco del juego
RECORRIDOS = ["zigzag", "bajo", "alto", "escalera"]

with open("configs/base.yaml") as f:
    base = yaml.safe_load(f)
redes = ["resultados/final/dqn_seed0.pt", "resultados/final/dqn_seed1.pt", "resultados/final/dqn_seed2.pt",
         "resultados/final/double_dqn_seed0.pt", "resultados/final/double_dqn_seed1.pt", "resultados/final/double_dqn_seed2.pt"]
recorridos = RECORRIDOS
if len(sys.argv) > 1:
    redes = [sys.argv[1]]
if len(sys.argv) > 2:
    recorridos = [sys.argv[2]]
ver = "ver" in sys.argv


# que altura toca en la tuberia numero k
def altura(nombre, k):
    if nombre == "zigzag":
        if k % 2 == 0:
            return 7  # lo mas bajo
        return 0      # lo mas alto
    if nombre == "bajo":
        return 7
    if nombre == "alto":
        return 0
    if nombre == "escalera":
        # sube de 1 en 1 y luego baja: 7 6 5 4 3 2 1 0 1 2 ... 7 6 ...
        k = k % 14
        if k < 8:
            return 7 - k
        return k - 7


env = FlappyImagenes(max_pasos=base["eval_max_pasos"], limite_tuberias=base["eval_limite_tuberias"])
juego = env.env.unwrapped

# cambio la funcion del juego que crea las tuberias por esta, que sigue mi recorrido
nombre = ""
contador = 0  # cuantas tuberias lleva


def tuberia_a_mano():
    global contador
    hueco = ALTURAS[altura(nombre, contador)] + int(juego._ground["y"] * 0.2)
    contador = contador + 1
    x = juego._screen_width + 52 + juego._screen_width * 0.2
    return [{"x": x, "y": hueco - 320},              # tubo de arriba
            {"x": x, "y": hueco + juego._pipe_gap}]  # tubo de abajo


juego._get_random_pipe = tuberia_a_mano

device = "cuda" if torch.cuda.is_available() else "cpu"
if ver:
    pygame.init()
    pantalla = pygame.display.set_mode((288, 512))
    reloj = pygame.time.Clock()

lineas = ["recorridos dificiles hechos a mano, hasta " + str(base["eval_limite_tuberias"]) + " tuberias",
          "red".ljust(22) + " | " + " | ".join(r.ljust(8) for r in recorridos)]
for archivo in redes:
    red = RedQ(2).to(device)
    red.load_state_dict(torch.load(archivo, map_location=device))
    fila = []
    for nombre in recorridos:
        contador = 0
        state = env.reset(seed=0)
        fin = False
        while not fin:
            with torch.no_grad():
                q = red(torch.as_tensor(state, device=device).unsqueeze(0))
            action = int(torch.argmax(q).item())
            state, reward, terminated, truncated, info = env.step(action)
            fin = terminated or truncated
            if ver:
                pygame.event.pump()
                foto = env.env.render()
                pantalla.blit(pygame.surfarray.make_surface(foto.swapaxes(0, 1)), (0, 0))
                pygame.display.flip()
                reloj.tick(30)
        fila.append(str(info["score"]).ljust(8))
    lineas.append(os.path.basename(archivo).ljust(22) + " | " + " | ".join(fila))
    print(lineas[-1], flush=True)
env.close()
if ver:
    pygame.quit()

# con todas las redes y recorridos, lo guardo
if len(redes) > 1 and len(recorridos) == len(RECORRIDOS):
    os.makedirs("resultados/analisis", exist_ok=True)
    with open("resultados/analisis/recorridos_dificiles.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")
    print("guardado resultados/analisis/recorridos_dificiles.txt")
