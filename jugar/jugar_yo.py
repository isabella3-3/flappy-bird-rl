# juego yo (con la barra espaciadora) y luego comparo con la IA en los mismos mapas, hasta 50 tuberias
# uso: python jugar/jugar_yo.py

import os
import sys
# se ejecuta desde cualquier sitio: la carpeta del trabajo va al path (para importar metodos/, entrenamiento/...)
# y se trabaja desde ella (para que las rutas configs/ y resultados/ funcionen)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import pygame
import yaml
from metodos.imagenes import FlappyImagenes
from metodos.cargar_red import cargar

partidas = 3
semillas = [3000, 3001, 3002]  # mismos mapas para mi y para la IA

with open("configs/dqn_barrido.yaml") as f:
    base = yaml.safe_load(f)
env = FlappyImagenes(max_pasos=base["eval_max_pasos"], limite_tuberias=base["eval_limite_tuberias"])
pygame.init()
pantalla = pygame.display.set_mode((288, 512))
pygame.display.set_caption("Flappy Bird - espacio para saltar")
reloj = pygame.time.Clock()

def dibujar():
    foto = env.env.render()
    pantalla.blit(pygame.surfarray.make_surface(foto.swapaxes(0, 1)), (0, 0))
    pygame.display.flip()

# ---- yo ----
mis_tuberias = []
for p in range(partidas):
    env.reset(seed=semillas[p])
    dibujar()
    print("partida", p + 1, ": pulsa ESPACIO para empezar")
    # espero a que pulse espacio
    esperando = True
    while esperando:
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit
            if evento.type == pygame.KEYDOWN and evento.key == pygame.K_SPACE:
                esperando = False
        reloj.tick(30)

    fin = False
    while not fin:
        action = 0
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit
            if evento.type == pygame.KEYDOWN and evento.key in (pygame.K_SPACE, pygame.K_UP):
                action = 1  # saltar
        state, reward, terminated, truncated, info = env.step(action)
        fin = terminated or truncated
        dibujar()
        reloj.tick(30)  # misma velocidad que el juego original
    print("   tuberias:", info["score"])
    mis_tuberias.append(info["score"])
pygame.quit()

# ---- la IA en los mismos mapas (sin ventana, va rapido) ----
elegir = cargar("resultados/double_dqn_final/double_dqn_seed1.pt")  # Double DQN, semilla 1 (la mejor en el test)
ia_tuberias = []
for p in range(partidas):
    state = env.reset(seed=semillas[p])
    fin = False
    while not fin:
        action = elegir(state)
        state, reward, terminated, truncated, info = env.step(action)
        fin = terminated or truncated
    ia_tuberias.append(info["score"])
env.close()

print()
print("partida | yo | IA")
for p in range(partidas):
    print("   ", p + 1, "  |", mis_tuberias[p], " |", ia_tuberias[p])
print("media   |", round(sum(mis_tuberias) / partidas, 1), "|", round(sum(ia_tuberias) / partidas, 1))
print("(el maximo son", base["eval_limite_tuberias"], "tuberias, como en la evaluacion)")
