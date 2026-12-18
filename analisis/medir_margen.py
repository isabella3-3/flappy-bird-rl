# con cuanto margen pasa el pajaro por los huecos (distancia minima al borde del tubo, en px)
# hueco de 100 px y pajaro de 24 px: por el centro el margen seria 38 px
# tambien el margen con el tubo de arriba y con el de abajo por separado (para ver si va alto o bajo)
# juega los mapas de test hasta 50 tuberias con las redes finales y guarda resultados/analisis/margen.txt
# uso: python analisis/medir_margen.py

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
ANCHO_TUBO = 52
ALTO_TUBO = 320

with open("configs/dqn_barrido.yaml") as f:
    base = yaml.safe_load(f)
env = FlappyImagenes(max_pasos=base["eval_max_pasos"], limite_tuberias=base["eval_limite_tuberias"])
juego = env.env.unwrapped


# en cada tuberia que pasa: el margen minimo, y el minimo con el tubo de arriba y con el de abajo
def medir(archivo):
    elegir = cargar(archivo)
    margenes = []
    margenes_arriba = []
    margenes_abajo = []
    for i in range(base["episodios_test"]):
        state = env.reset(seed=base["semilla_test"] + i)
        margen_tubo = {}  # para cada tuberia: [minimo, minimo arriba, minimo abajo]
        dentro_ahora = []
        paso = 0
        fin = False
        while not fin:
            paso = paso + 1
            action = elegir(state)
            state, reward, terminated, truncated, info = env.step(action)
            fin = terminated or truncated
            if terminated:
                # la tuberia donde se choca no cuenta como pasada
                for clave in dentro_ahora:
                    if clave in margen_tubo:
                        del margen_tubo[clave]
                break
            dentro_ahora = []
            # miro si el pajaro esta dentro de alguna tuberia
            for arriba, abajo in zip(juego._upper_pipes, juego._lower_pipes):
                # el juego usa pygame.Rect, que se queda con la parte entera de la x del tubo. si no, cuando
                # el tubo esta en x = 5.6 parece que solapa 0.6 px con el pajaro y sale un margen negativo falso
                x_tubo = int(abajo["x"])
                dentro = (juego._player_x + ANCHO_PAJARO > x_tubo) and (juego._player_x < x_tubo + ANCHO_TUBO)
                if dentro:
                    borde_arriba = arriba["y"] + ALTO_TUBO  # donde acaba el tubo de arriba
                    borde_abajo = abajo["y"]                # donde empieza el tubo de abajo
                    m_arriba = juego._player_y - borde_arriba
                    m_abajo = borde_abajo - (juego._player_y + ALTO_PAJARO)
                    # x + 4*paso sirve para reconocer cada tuberia (avanzan 4 px por paso)
                    clave = round(abajo["x"] + 4 * paso)
                    dentro_ahora.append(clave)
                    if clave not in margen_tubo:
                        margen_tubo[clave] = [999, 999, 999]
                    margen_tubo[clave][0] = min(margen_tubo[clave][0], m_arriba, m_abajo)
                    margen_tubo[clave][1] = min(margen_tubo[clave][1], m_arriba)
                    margen_tubo[clave][2] = min(margen_tubo[clave][2], m_abajo)
        for m, m_arr, m_ab in margen_tubo.values():
            margenes.append(m)
            margenes_arriba.append(m_arr)
            margenes_abajo.append(m_ab)
    return np.array(margenes), np.array(margenes_arriba), np.array(margenes_abajo)


lineas = ["margen al pasar por los huecos (mapas de test " + str(base["semilla_test"]) + "-" +
          str(base["semilla_test"] + base["episodios_test"] - 1) + ", hasta " + str(base["eval_limite_tuberias"]) +
          " tuberias). maximo posible 38 px", ""]
for metodo, archivos in REDES.items():
    todos = []
    todos_arriba = []
    todos_abajo = []
    for archivo in archivos:
        m, m_arr, m_ab = medir(archivo)
        todos = todos + list(m)
        todos_arriba = todos_arriba + list(m_arr)
        todos_abajo = todos_abajo + list(m_ab)
        lineas.append(metodo + " " + os.path.basename(archivo) + ": " + str(len(m)) + " tuberias | margen medio " +
                      str(round(m.mean(), 1)) + " px | con menos de 5 px: " + str(round(100 * np.mean(m < 5), 1)) + " %")
        print(lineas[-1], flush=True)
    todos = np.array(todos)
    lineas.append(metodo + " (3 semillas juntas): " + str(len(todos)) + " tuberias | margen medio " +
                  str(round(todos.mean(), 1)) + " px | minimo " + str(todos.min()) + " px | con menos de 5 px: " +
                  str(round(100 * np.mean(todos < 5), 1)) + " %")
    lineas.append("   margen medio con el tubo de arriba: " + str(round(np.mean(todos_arriba), 1)) +
                  " px | con el de abajo: " + str(round(np.mean(todos_abajo), 1)) + " px")
    lineas.append("")
env.close()

os.makedirs("resultados/analisis", exist_ok=True)
with open("resultados/analisis/margen.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lineas) + "\n")
print("\n".join(lineas))
print("guardado resultados/analisis/margen.txt")
