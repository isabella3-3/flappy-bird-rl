# hipotesis: el riesgo de chocar tiene forma de "U" segun cuanto cambia la altura del hueco
# (cambios grandes dificiles, misma altura pide saltos precisos, cambios pequeños lo mas facil)
# juega los mapas de test con DQN y Double DQN (3 semillas) y para cada cambio de altura
# cuenta tuberias pasadas y choques: riesgo = choques / (pasadas + choques)
# guarda resultados/riesgo_por_cambio.txt, .json y .png
# uso: python riesgo_por_cambio.py

import json
import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import entrenar  # modo determinista
from imagenes import FlappyImagenes
from dqn import RedQ

ANCHO_PAJARO = 34
ANCHO_TUBO = 52
with open("configs/base.yaml") as f:
    base = yaml.safe_load(f)
redes = ["resultados/final/dqn_seed0.pt", "resultados/final/dqn_seed1.pt", "resultados/final/dqn_seed2.pt",
         "resultados/final/double_dqn_seed0.pt", "resultados/final/double_dqn_seed1.pt", "resultados/final/double_dqn_seed2.pt"]
device = "cuda" if torch.cuda.is_available() else "cpu"
env = FlappyImagenes(max_pasos=base["eval_max_pasos"], limite_tuberias=base["eval_limite_tuberias"])
juego = env.env.unwrapped

pasadas = {}  # cambio (px, + = subir) -> tuberias pasadas con ese cambio
choques = {}  # cambio -> choques en una tuberia con ese cambio
for archivo in redes:
    red = RedQ(2).to(device)
    red.load_state_dict(torch.load(archivo, map_location=device))
    for i in range(base["episodios_test"]):
        state = env.reset(seed=base["semilla_test"] + i)
        huecos = {}  # igual que en analizar_choques.py
        paso = 0
        fin = False
        while not fin:
            paso = paso + 1
            with torch.no_grad():
                q = red(torch.as_tensor(state, device=device).unsqueeze(0))
            action = int(torch.argmax(q).item())
            state, reward, terminated, truncated, info = env.step(action)
            fin = terminated or truncated
            for abajo in juego._lower_pipes:
                clave = round(abajo["x"] + 4 * paso)
                if clave not in huecos:
                    huecos[clave] = abajo["y"]
        orden = []
        for clave in sorted(huecos):
            orden.append(huecos[clave])
        n = info["score"]
        # tuberias pasadas (la primera no cuenta, no tiene anterior)
        for k in range(1, min(n, len(orden))):
            c = orden[k - 1] - orden[k]
            if c not in pasadas:
                pasadas[c] = 0
            pasadas[c] = pasadas[c] + 1
        # choque, solo si es contra una tuberia (el pajaro esta dentro de una)
        if terminated and 0 < n < len(orden):
            dentro = False
            for t in juego._lower_pipes:
                if juego._player_x + ANCHO_PAJARO > t["x"] and juego._player_x < t["x"] + ANCHO_TUBO:
                    dentro = True
            if dentro:
                c = orden[n - 1] - orden[n]
                if c not in choques:
                    choques[c] = 0
                choques[c] = choques[c] + 1
    print("hecho", archivo, flush=True)

texto = ["riesgo de choque segun el cambio de altura (DQN y Double DQN, 3 semillas, mapas de test)", "",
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

# grafica: rojo = bajar, gris = misma altura, azul = subir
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
plt.figure(figsize=(8, 4))
plt.bar(x, y, width=7, color=colores)
plt.xlabel("cambio de altura del hueco respecto a la tuberia anterior (px)   <- bajar | subir ->")
plt.ylabel("riesgo de chocar en esa tuberia (%)")
plt.title("Riesgo de choque segun el cambio de altura\n(DQN y Double DQN, 3 semillas, 50 mapas de test)", fontsize=10)
plt.xticks(x)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("resultados/riesgo_por_cambio.png", dpi=150)
print("guardado resultados/riesgo_por_cambio.png")
