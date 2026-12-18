# ver jugar al agente entrenado en una ventana
# uso: python jugar/ver_jugar.py [modelo.pt] [partidas] [primer mapa] [limite de tuberias]
# ej:  python jugar/ver_jugar.py resultados/ppo_final/ppo_seed2.pt 1 5000   (sirve para DQN, Double DQN y PPO)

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

archivo = "resultados/double_dqn_final/double_dqn_seed1.pt"  # Double DQN, semilla 1 (la mejor en el test)
if len(sys.argv) > 1:
    archivo = sys.argv[1]
partidas = 3
if len(sys.argv) > 2:
    partidas = int(sys.argv[2])
primer_mapa = 5000  # el primer mapa del test
if len(sys.argv) > 3:
    primer_mapa = int(sys.argv[3])
limite = 50  # como la evaluacion final
if len(sys.argv) > 4:
    limite = int(sys.argv[4])

elegir = cargar(archivo)

env = FlappyImagenes(max_pasos=100000, limite_tuberias=limite)  # hasta 'limite' tuberias (50 por defecto)
pygame.init()
pantalla = pygame.display.set_mode((288, 512))
reloj = pygame.time.Clock()

for partida in range(partidas):
    state = env.reset(seed=primer_mapa + partida)
    total = 0
    fin = False
    while not fin:
        pygame.event.pump()  # para que la ventana no se quede colgada
        action = elegir(state)  # sin azar
        state, reward, terminated, truncated, info = env.step(action)
        total = total + reward
        fin = terminated or truncated
        # dibujar la foto del juego en la ventana
        foto = env.env.render()
        pantalla.blit(pygame.surfarray.make_surface(foto.swapaxes(0, 1)), (0, 0))
        pygame.display.flip()
        reloj.tick(30)  # 30 imagenes por segundo
    print("partida", partida + 1, "-> tuberias:", info["score"], "| recompensa:", round(total, 1))

env.close()
pygame.quit()
