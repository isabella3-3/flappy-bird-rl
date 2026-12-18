# ver jugar una red de cada metodo en el mismo mapa, una detras de otra
# en el mapa 5043 se ve bien donde falla cada uno: DQN choca con el tubo de abajo y Double DQN y PPO con el de arriba
# uso: python jugar/ver_choques.py [mapa] [imagenes por segundo]
# ej:  python jugar/ver_choques.py 5043 60   (60 = el doble de rapido)

import os
import sys
# se ejecuta desde cualquier sitio: la carpeta del trabajo va al path (para importar metodos/, entrenamiento/...)
# y se trabaja desde ella (para que las rutas configs/ y resultados/ funcionen)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import pygame
from metodos.imagenes import FlappyImagenes
from metodos.cargar_red import cargar

mapa = 5043
if len(sys.argv) > 1:
    mapa = int(sys.argv[1])
velocidad = 30
if len(sys.argv) > 2:
    velocidad = int(sys.argv[2])

# las tres llegan lejos en el 5043 antes de chocar (38, 47 y 48 tuberias)
JUGADORES = [
    ["DQN (semilla 1)", "resultados/dqn_final/dqn_seed1.pt"],
    ["Double DQN (semilla 1)", "resultados/double_dqn_final/double_dqn_seed1.pt"],
    ["PPO (semilla 0)", "resultados/ppo_final/ppo_seed0.pt"],
]

ALTO_PAJARO = 24
ANCHO_PAJARO = 34
ALTO_TUBO = 320
ANCHO_TUBO = 52

env = FlappyImagenes(max_pasos=100000, limite_tuberias=50)
juego = env.env.unwrapped
pygame.init()
pantalla = pygame.display.set_mode((288, 512))
reloj = pygame.time.Clock()
letra = pygame.font.SysFont("arial", 18, bold=True)


# escribe un texto con fondo negro para que se lea encima del juego
def escribir(texto, y):
    dibujo = letra.render(texto, True, (255, 255, 255))
    fondo = pygame.Surface((dibujo.get_width() + 10, dibujo.get_height() + 4))
    fondo.fill((0, 0, 0))
    fondo.blit(dibujo, (5, 2))
    pantalla.blit(fondo, (144 - fondo.get_width() // 2, y))


# espera unos segundos sin que se cuelgue la ventana
def esperar(segundos):
    for i in range(int(segundos * 30)):
        pygame.event.pump()
        reloj.tick(30)


for nombre, archivo in JUGADORES:
    elegir = cargar(archivo)
    pygame.display.set_caption(nombre + " - mapa " + str(mapa))
    state = env.reset(seed=mapa)
    fin = False
    while not fin:
        pygame.event.pump()
        action = elegir(state)  # sin azar
        state, reward, terminated, truncated, info = env.step(action)
        fin = terminated or truncated
        foto = env.env.render()
        pantalla.blit(pygame.surfarray.make_surface(foto.swapaxes(0, 1)), (0, 0))
        escribir(nombre, 60)
        pygame.display.flip()
        reloj.tick(velocidad)

    # contra que ha chocado (igual que en analisis/analizar_choques.py)
    tipo = "llega a 50 sin chocar"
    if terminated:
        tipo = "choca con el suelo"
        y = juego._player_y
        for arriba, abajo in zip(juego._upper_pipes, juego._lower_pipes):
            if juego._player_x + ANCHO_PAJARO > int(abajo["x"]) and juego._player_x < int(abajo["x"]) + ANCHO_TUBO:
                if y < arriba["y"] + ALTO_TUBO:
                    tipo = "choca con el tubo de ARRIBA"
                elif y + ALTO_PAJARO > abajo["y"]:
                    tipo = "choca con el tubo de ABAJO"
    print(nombre, "-> tuberias:", info["score"], "|", tipo)
    escribir(str(info["score"]) + " tuberias", 220)
    escribir(tipo, 250)
    pygame.display.flip()
    esperar(3)  # 3 segundos para ver el choque

env.close()
pygame.quit()
