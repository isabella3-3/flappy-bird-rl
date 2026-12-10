# ver jugar al agente entrenado en una ventana
# uso: python ver_jugar.py [modelo.pt] [partidas] [primer mapa] [limite de tuberias]
# ej:  python ver_jugar.py resultados/final/double_dqn_seed0.pt 1 5000

import sys
import pygame
import torch
from imagenes import FlappyImagenes
from dqn import RedQ

archivo = "resultados/final/dqn_seed0.pt"  # DQN final, semilla 0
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

device = "cuda" if torch.cuda.is_available() else "cpu"
red = RedQ(2).to(device)
red.load_state_dict(torch.load(archivo, map_location=device))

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
        # la accion con mas Q (sin azar)
        with torch.no_grad():
            q = red(torch.as_tensor(state, device=device).unsqueeze(0))
        action = int(torch.argmax(q).item())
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
