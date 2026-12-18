# hipotesis: el riesgo de chocar tiene forma de "U" segun cuanto cambia la altura del hueco
# (cambios grandes dificiles, misma altura pide saltos precisos, cambios pequeños lo mas facil)
# juega los mapas de test con DQN, Double DQN y PPO (3 semillas cada uno) y para cada cambio de altura
# cuenta tuberias pasadas y choques: riesgo = choques / (pasadas + choques)
# guarda resultados/riesgo_por_cambio.txt, .json y .png
# uso: python analisis/riesgo_por_cambio.py           (juega y lo calcula todo, ~1 h)
#      python analisis/riesgo_por_cambio.py grafica   (solo vuelve a dibujar la grafica)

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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from entrenamiento import entrenar  # modo determinista
from metodos.imagenes import FlappyImagenes
from metodos.cargar_red import cargar, REDES


# grafica: una barra por cada cambio de altura. rojo = el hueco baja, gris = misma altura, azul = sube
def dibujar(filas):
    x = []
    y = []
    colores = []
    for f in filas:
        x.append(f["cambio"])
        y.append(100 * f["riesgo"])
        if f["cambio"] < 0:
            colores.append("tab:red")
        elif f["cambio"] == 0:
            colores.append("tab:gray")
        else:
            colores.append("tab:blue")
    plt.rcParams["font.size"] = 11
    plt.figure(figsize=(7, 3.6))
    plt.bar(x, y, width=7, color=colores)
    plt.xlabel("cambio de altura del hueco respecto a la tubería anterior (píxeles)")
    plt.ylabel("% de tuberías con choque")
    plt.xticks(x, fontsize=9)
    plt.grid(axis="y", alpha=0.3)
    # rotulos para que se vea de un vistazo que lado es bajar y cual subir
    arriba = max(y) * 1.05
    plt.text(-40, arriba, "← el hueco baja", color="tab:red", ha="center", fontsize=11)
    plt.text(40, arriba, "el hueco sube →", color="tab:blue", ha="center", fontsize=11)
    plt.text(0, arriba, "igual", color="tab:gray", ha="center", fontsize=11)
    plt.ylim(0, max(y) * 1.18)
    plt.tight_layout()
    plt.savefig("resultados/riesgo_por_cambio.png", dpi=150)
    print("guardado resultados/riesgo_por_cambio.png")


# python analisis/riesgo_por_cambio.py grafica -> solo vuelve a dibujar la grafica con el .json guardado (sin jugar)
if len(sys.argv) > 1 and sys.argv[1] == "grafica":
    with open("resultados/riesgo_por_cambio.json") as f:
        dibujar(json.load(f))
    sys.exit()

ANCHO_PAJARO = 34
ANCHO_TUBO = 52
with open("configs/dqn_barrido.yaml") as f:
    base = yaml.safe_load(f)
redes = REDES["DQN"] + REDES["Double DQN"] + REDES["PPO"]
env = FlappyImagenes(max_pasos=base["eval_max_pasos"], limite_tuberias=base["eval_limite_tuberias"])
juego = env.env.unwrapped

pasadas = {}  # cambio (px, + = subir) -> tuberias pasadas con ese cambio
choques = {}  # cambio -> choques en una tuberia con ese cambio
for archivo in redes:
    elegir = cargar(archivo)
    for i in range(base["episodios_test"]):
        state = env.reset(seed=base["semilla_test"] + i)
        huecos = {}  # igual que en analisis/analizar_choques.py
        paso = 0
        fin = False
        while not fin:
            paso = paso + 1
            action = elegir(state)
            state, reward, terminated, truncated, info = env.step(action)
            fin = terminated or truncated
            for abajo in juego._lower_pipes:
                clave = round(abajo["x"] + 4 * paso)
                if clave not in huecos:
                    huecos[clave] = abajo["y"]
        orden = []
        for clave in sorted(huecos):
            orden.append(huecos[clave])
        n = info["score"]  # tuberias que ha pasado de verdad (se corrige abajo si choca)
        # choque, solo si es contra una tuberia (el pajaro esta dentro de una)
        dentro = False
        if terminated:
            for t in juego._lower_pipes:
                x_tubo = int(t["x"])  # el juego usa pygame.Rect, que se queda con la parte entera
                if juego._player_x + ANCHO_PAJARO > x_tubo and juego._player_x < x_tubo + ANCHO_TUBO:
                    dentro = True
                    # la tuberia del choque se busca por su posicion y no con el score: el juego suma el punto
                    # antes de mover las tuberias y mira el choque despues, asi que el score puede no cuadrar.
                    # las tuberias que hay antes que ella en el orden son las que ha pasado
                    n = sorted(huecos).index(round(t["x"] + 4 * paso))
        # tuberias pasadas (la primera no cuenta, no tiene anterior)
        for k in range(1, min(n, len(orden))):
            c = orden[k - 1] - orden[k]
            if c not in pasadas:
                pasadas[c] = 0
            pasadas[c] = pasadas[c] + 1
        if dentro and 0 < n < len(orden):
            c = orden[n - 1] - orden[n]
            if c not in choques:
                choques[c] = 0
            choques[c] = choques[c] + 1
    print("hecho", archivo, flush=True)

texto = ["riesgo de choque segun el cambio de altura (DQN, Double DQN y PPO, 3 semillas cada uno, mapas de test)", "",
         "cambio (px, + = subir) | tuberias pasadas | choques | riesgo"]
todos = sorted(set(pasadas) | set(choques))
filas = []
for c in todos:
    p = pasadas.get(c, 0)
    ch = choques.get(c, 0)
    filas.append({"cambio": c, "pasadas": p, "choques": ch, "riesgo": ch / (p + ch)})
    texto.append("   " + str(c).rjust(4) + " | " + str(p).rjust(5) + " | " + str(ch).rjust(3) + " | " + str(round(100 * ch / (p + ch), 2)) + " %")

texto.append("")
texto.append("agrupado por tamaño del cambio (sin importar si sube o baja):")
grupos = [[0, 0, "misma altura (0)"], [10, 20, "pequeño (10-20)"], [30, 40, "medio (30-40)"], [50, 70, "grande (50-70)"]]
for desde, hasta, nombre in grupos:
    p = 0
    ch = 0
    for f in filas:
        if desde <= abs(f["cambio"]) <= hasta:
            p = p + f["pasadas"]
            ch = ch + f["choques"]
    texto.append("   " + nombre.ljust(18) + " | " + str(p) + " pasadas | " + str(ch) + " choques | riesgo " + str(round(100 * ch / (p + ch), 2)) + " %")
with open("resultados/riesgo_por_cambio.txt", "w", encoding="utf-8") as f:
    for linea in texto:
        f.write(linea + "\n")
for linea in texto:
    print(linea)
with open("resultados/riesgo_por_cambio.json", "w") as f:
    json.dump(filas, f)

dibujar(filas)
