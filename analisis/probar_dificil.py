# probar las redes finales en recorridos dificiles hechos a mano (no al azar), hasta 50 tuberias
# el juego tiene 8 alturas de hueco: 0 = el mas alto ... 7 = el mas bajo
# recorridos: zigzag (bajo, alto, bajo, alto...), bajo, alto, escalera
# uso: python analisis/probar_dificil.py                     (las 9 redes finales, guarda resultados/analisis/recorridos_dificiles.txt)
#      python analisis/probar_dificil.py red.pt zigzag ver   (una red y un recorrido, en una ventana)

import os
import sys
# se ejecuta desde cualquier sitio: la carpeta del trabajo va al path (para importar metodos/, entrenamiento/...)
# y se trabaja desde ella (para que las rutas configs/ y resultados/ funcionen)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import pygame
import yaml
from entrenamiento import entrenar  # modo determinista
from metodos.imagenes import FlappyImagenes
from metodos.cargar_red import cargar, REDES

ALTURAS = [20, 30, 40, 50, 60, 70, 80, 90]  # las 8 alturas de hueco del juego
RECORRIDOS = ["zigzag", "bajo", "alto", "escalera"]

with open("configs/dqn_barrido.yaml") as f:
    base = yaml.safe_load(f)
redes = REDES["DQN"] + REDES["Double DQN"] + REDES["PPO"]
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

if ver:
    pygame.init()
    pantalla = pygame.display.set_mode((288, 512))
    reloj = pygame.time.Clock()

lineas = ["recorridos dificiles hechos a mano, hasta " + str(base["eval_limite_tuberias"]) + " tuberias",
          "red".ljust(22) + " | " + " | ".join(r.ljust(8) for r in recorridos)]
for archivo in redes:
    elegir = cargar(archivo)
    fila = []
    for nombre in recorridos:
        contador = 0
        state = env.reset(seed=0)
        fin = False
        while not fin:
            action = elegir(state)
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
