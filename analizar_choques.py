# donde se choca el pajaro: contra que tubo, y si se choca mas cuando el hueco cambia mucho de altura
# juega los mapas de test hasta 50 tuberias con las redes finales
# uso: python analizar_choques.py                   (DQN y Double DQN, guarda resultados/analisis/choques_*.txt)
#      python analizar_choques.py red1.pt red2.pt   (las redes que quieras, solo lo escribe)

import os
import sys
import numpy as np
import torch
import yaml
import entrenar  # modo determinista
from imagenes import FlappyImagenes
from dqn import RedQ

ALTO_PAJARO = 24
ANCHO_PAJARO = 34
ALTO_TUBO = 320
ANCHO_TUBO = 52
with open("configs/base.yaml") as f:
    base = yaml.safe_load(f)
partidas = base["episodios_test"]
semilla = base["semilla_test"]
device = "cuda" if torch.cuda.is_available() else "cpu"


# juega con las redes y devuelve el resumen (lineas de texto)
def analizar(archivos):
    choques = []     # [tipo, cambio de altura] de cada choque
    cambios_ok = []  # cambio de altura de cada tuberia que pasa
    tuberias_total = []

    for archivo in archivos:
        red = RedQ(2).to(device)
        red.load_state_dict(torch.load(archivo, map_location=device))
        env = FlappyImagenes(max_pasos=base["eval_max_pasos"], limite_tuberias=base["eval_limite_tuberias"])
        juego = env.env.unwrapped

        for i in range(partidas):
            state = env.reset(seed=semilla + i)
            # altura del hueco de cada tuberia. las tuberias se mueven 4 px por paso,
            # asi que x + 4*paso es siempre igual para la misma tuberia y sirve para reconocerla
            huecos = {}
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

            # alturas en orden y cambio respecto a la anterior (+ = subir, - = bajar)
            # la primera no tiene anterior: None (no cuenta)
            orden = []
            for clave in sorted(huecos):
                orden.append(huecos[clave])
            cambios = [None]
            for j in range(1, len(orden)):
                cambios.append(orden[j - 1] - orden[j])
            n = info["score"]
            for c in cambios[:n]:  # las n primeras las ha pasado
                if c is not None:
                    cambios_ok.append(c)
            tuberias_total.append(n)

            if terminated:
                # contra que ha chocado
                y = juego._player_y
                tipo = "suelo"
                for arriba, abajo in zip(juego._upper_pipes, juego._lower_pipes):
                    if juego._player_x + ANCHO_PAJARO > abajo["x"] and juego._player_x < abajo["x"] + ANCHO_TUBO:
                        if y < arriba["y"] + ALTO_TUBO:
                            tipo = "tubo de arriba"
                        elif y + ALTO_PAJARO > abajo["y"]:
                            tipo = "tubo de abajo"
                if n < len(cambios):
                    choques.append([tipo, cambios[n]])
                else:
                    choques.append([tipo, None])
        env.close()

    texto = []
    texto.append("partidas: " + str(len(tuberias_total)) + " | tuberias media: " + str(round(np.mean(tuberias_total), 1)) +
                 " | llegan a 50: " + str(round(100 * np.mean(np.array(tuberias_total) >= 50))) + " %")
    texto.append("choques: " + str(len(choques)))
    for tipo in ["tubo de arriba", "tubo de abajo", "suelo"]:
        n = 0
        for c in choques:
            if c[0] == tipo:
                n = n + 1
        texto.append("   " + tipo + " : " + str(n) + " (" + str(round(100 * n / max(1, len(choques)))) + " %)")

    # riesgo de chocar segun el cambio de altura del hueco
    texto.append("")
    texto.append("cambio de altura del hueco (px, + = subir) | tuberias | choques | % choque")
    grupos = [[-200, -45, "bajar mucho (< -40)"], [-45, -5, "bajar un poco"], [-5, 5, "misma altura"],
              [5, 45, "subir un poco"], [45, 200, "subir mucho (> 40)"]]
    for desde, hasta, nombre in grupos:
        ok = 0
        for c in cambios_ok:
            if desde <= c < hasta:
                ok = ok + 1
        mal = 0
        for tipo, c in choques:
            if c is not None and desde <= c < hasta and tipo != "suelo":
                mal = mal + 1
        if ok + mal > 0:
            texto.append("   " + nombre.ljust(22) + " | " + str(ok + mal).rjust(5) + " | " + str(mal).rjust(4) + " | " +
                         str(round(100 * mal / (ok + mal), 1)) + " %")
    return texto


if len(sys.argv) > 1:
    for linea in analizar(sys.argv[1:]):
        print(linea)
else:
    # las 3 redes de cada metodo juntas
    metodos = {
        "dqn": ["resultados/final/dqn_seed0.pt", "resultados/final/dqn_seed1.pt", "resultados/final/dqn_seed2.pt"],
        "double": ["resultados/final/double_dqn_seed0.pt", "resultados/final/double_dqn_seed1.pt", "resultados/final/double_dqn_seed2.pt"],
    }
    os.makedirs("resultados/analisis", exist_ok=True)
    for nombre, redes in metodos.items():
        texto = analizar(redes)
        with open("resultados/analisis/choques_" + nombre + ".txt", "w", encoding="utf-8") as f:
            for linea in texto:
                f.write(linea + "\n")
        for linea in texto:
            print(linea)
        print("guardado resultados/analisis/choques_" + nombre + ".txt")
