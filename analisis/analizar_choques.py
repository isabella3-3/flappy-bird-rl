# donde se choca el pajaro: contra que tubo, y si se choca mas cuando el hueco cambia mucho de altura
# juega los mapas de test hasta 50 tuberias con las redes finales
# uso: python analisis/analizar_choques.py                  (DQN, Double DQN y PPO, guarda resultados/analisis/choques_*.txt)
#      python analisis/analizar_choques.py DQN PPO          (solo esos metodos)
#      python analisis/analizar_choques.py red1.pt red2.pt  (las redes que quieras, solo lo escribe)

import os
import sys
# se ejecuta desde cualquier sitio: la carpeta del trabajo va al path (para importar metodos/, entrenamiento/...)
# y se trabaja desde ella (para que las rutas configs/ y resultados/ funcionen)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import numpy as np
import yaml
from entrenamiento import entrenar  # modo determinista
from metodos.imagenes import FlappyImagenes
from metodos.cargar_red import cargar, REDES

ALTO_PAJARO = 24
ANCHO_PAJARO = 34
ALTO_TUBO = 320
ANCHO_TUBO = 52
with open("configs/dqn_barrido.yaml") as f:
    base = yaml.safe_load(f)
partidas = base["episodios_test"]
semilla = base["semilla_test"]


# juega con las redes y devuelve el resumen (lineas de texto)
def analizar(archivos):
    choques = []     # [tipo, cambio de altura] de cada choque
    cambios_ok = []  # cambio de altura de cada tuberia que pasa
    tuberias_total = []

    for archivo in archivos:
        elegir = cargar(archivo)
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
                action = elegir(state)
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
            tuberias_total.append(n)
            pasadas = n  # tuberias que ha pasado de verdad

            if terminated:
                # contra que ha chocado
                y = juego._player_y
                tipo = "suelo"
                for arriba, abajo in zip(juego._upper_pipes, juego._lower_pipes):
                    # el juego usa pygame.Rect, que se queda con la parte entera de la x del tubo
                    x_tubo = int(abajo["x"])
                    if juego._player_x + ANCHO_PAJARO > x_tubo and juego._player_x < x_tubo + ANCHO_TUBO:
                        if y < arriba["y"] + ALTO_TUBO:
                            tipo = "tubo de arriba"
                        elif y + ALTO_PAJARO > abajo["y"]:
                            tipo = "tubo de abajo"
                        # la tuberia del choque se busca por su posicion y no con el score: el juego suma el punto
                        # antes de mover las tuberias y mira el choque despues, asi que el score puede no cuadrar.
                        # las tuberias que hay antes que ella en el orden son las que ha pasado
                        if tipo != "suelo":
                            pasadas = sorted(huecos).index(round(abajo["x"] + 4 * paso))
                if pasadas < len(cambios):
                    choques.append([tipo, cambios[pasadas]])
                else:
                    choques.append([tipo, None])

            for c in cambios[:pasadas]:  # las primeras 'pasadas' las ha pasado
                if c is not None:
                    cambios_ok.append(c)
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

    # las dos cosas juntas: en cada tipo de tramo, cuantos choques son arriba y cuantos abajo
    texto.append("")
    texto.append("contra que tubo segun el cambio de altura | tubo de arriba | tubo de abajo")
    for desde, hasta, nombre in grupos:
        arriba = 0
        abajo = 0
        for tipo, c in choques:
            if c is not None and desde <= c < hasta:
                if tipo == "tubo de arriba":
                    arriba = arriba + 1
                if tipo == "tubo de abajo":
                    abajo = abajo + 1
        texto.append("   " + nombre.ljust(22) + " | " + str(arriba).rjust(5) + " | " + str(abajo).rjust(5))
    primera = 0
    for tipo, c in choques:
        if c is None:
            primera = primera + 1
    texto.append("   (choques en la primera tuberia, sin cambio de altura: " + str(primera) + ")")
    return texto


# archivo de resultados de cada metodo
NOMBRES = {"DQN": "dqn", "Double DQN": "double", "PPO": "ppo"}

if len(sys.argv) > 1 and sys.argv[1].endswith(".pt"):
    # redes sueltas: solo lo escribe
    for linea in analizar(sys.argv[1:]):
        print(linea)
else:
    # todos los metodos, o solo los que se pongan (p. ej. python analisis/analizar_choques.py DQN PPO)
    nombres = list(REDES)
    if len(sys.argv) > 1:
        nombres = sys.argv[1:]
    os.makedirs("resultados/analisis", exist_ok=True)
    for nombre in nombres:
        texto = analizar(REDES[nombre])
        with open("resultados/analisis/choques_" + NOMBRES[nombre] + ".txt", "w", encoding="utf-8") as f:
            for linea in texto:
                f.write(linea + "\n")
        print(nombre)
        for linea in texto:
            print(linea)
        print("guardado resultados/analisis/choques_" + NOMBRES[nombre] + ".txt")
