# curvas de aprendizaje (DQN, Double DQN y PPO, con el aleatorio y la regla) y tabla final del test
# antes hay que ejecutar evaluacion/evaluar_test.py y metodos/regla.py
# uso: python evaluacion/resultados_finales.py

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
from metodos.imagenes import FlappyImagenes

with open("configs/dqn_barrido.yaml") as f:
    base = yaml.safe_load(f)
with open("configs/dqn_final.yaml") as f:
    dqn_final = yaml.safe_load(f)
UMBRAL = 3  # eficiencia: pasos hasta llegar a 3 tuberias de media (ult. 20 partidas)
VENTANA_FIGURA = 100  # la figura se suaviza con la media de las ult. 100 partidas (como en la practica del DQN)
carpeta = "resultados/comparacion"
LIMITE = base["eval_limite_tuberias"]

# entrenamientos de cada metodo (2M pasos, 3 semillas)
ENTRENAMIENTOS = {
    "DQN": ["resultados/dqn_final/dqn_seed0.json", "resultados/dqn_final/dqn_seed1.json", "resultados/dqn_final/dqn_seed2.json"],
    "Double DQN": ["resultados/double_dqn_final/double_dqn_seed0.json", "resultados/double_dqn_final/double_dqn_seed1.json", "resultados/double_dqn_final/double_dqn_seed2.json"],
    "PPO": ["resultados/ppo_final/ppo_seed0.json", "resultados/ppo_final/ppo_seed1.json", "resultados/ppo_final/ppo_seed2.json"],
}
COLORES = {"DQN": "tab:blue", "Double DQN": "tab:red", "PPO": "tab:green"}
eje = np.arange(5000, dqn_final["pasos_totales"] + 1, 5000)


# curva de una ejecucion: media de las ult. 'ventana' partidas en cada punto del eje (media movil)
def curva(run, clave, eje=eje, ventana=20):
    valores = np.array(run[clave], dtype=float)
    suave = [valores[max(0, i - ventana + 1):i + 1].mean() for i in range(len(valores))]
    return np.interp(eje, run["pasos_ep"], suave)


# aleatorio, para la linea de las curvas
def azar_entrenamiento(partidas, semilla):
    env = FlappyImagenes(max_pasos=base["max_pasos"])
    env.env.action_space.seed(semilla)
    rec = []
    tub = []
    for i in range(partidas):
        env.reset(seed=semilla + i)
        total = 0
        fin = False
        while not fin:
            _, r, t, tr, info = env.step(env.env.action_space.sample())
            total = total + r
            fin = t or tr
        rec.append(total)
        tub.append(info["score"])
    env.close()
    return np.array(rec), np.array(tub)


# ---------- curvas (durante el entrenamiento) ----------
# los dos paneles uno encima de otro y a todo el ancho, con letra grande, para que se lean en la memoria
plt.rcParams["font.size"] = 11
fig, ejes = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True)
for nombre, archivos in ENTRENAMIENTOS.items():
    runs = [json.load(open(f)) for f in archivos]
    for k, clave in enumerate(["recompensas_ep", "tuberias_ep"]):
        c = np.array([curva(r, clave, eje, VENTANA_FIGURA) for r in runs])
        ejes[k].plot(eje / 1e6, c.mean(axis=0), color=COLORES[nombre], label=nombre + " (" + str(len(runs)) + " semillas)")
        ejes[k].fill_between(eje / 1e6, c.mean(axis=0) - c.std(axis=0), c.mean(axis=0) + c.std(axis=0),
                             color=COLORES[nombre], alpha=0.15)
azar_rec, azar_tub = azar_entrenamiento(100, 100)
for k, datos in enumerate([azar_rec, azar_tub]):
    ejes[k].axhline(datos.mean(), color="gray", linestyle="--", label="aleatorio (100 partidas)")
if os.path.exists(os.path.join(carpeta, "regla.json")):
    regla = json.load(open(os.path.join(carpeta, "regla.json")))
    ejes[0].axhline(np.mean(regla["recompensas_100"]), color="black", linestyle=":", label="regla simple (100 partidas)")
    ejes[1].axhline(np.mean(regla["tuberias_100"]), color="black", linestyle=":", label="regla simple (100 partidas)")
ejes[0].set_ylabel("retorno por partida")
ejes[1].set_ylabel("tuberías por partida")
ejes[1].set_xlabel("pasos de entrenamiento (millones)")
for e in ejes:
    e.grid(alpha=0.3)
# una sola leyenda debajo de los dos paneles (sin titulo: eso lo dice el pie de la figura en la memoria)
lineas, nombres = ejes[0].get_legend_handles_labels()
fig.legend(lineas, nombres, loc="lower center", ncol=3, fontsize=10, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(os.path.join(carpeta, "curvas_final.png"), dpi=150)
print("guardado", os.path.join(carpeta, "curvas_final.png"))

# ---------- tabla (evaluacion final: test) ----------
test = json.load(open("resultados/test/eval_test.json"))
cabecera = ["metodo", "semillas", "tuberias (test, " + str(test["mapas"]) + " mapas)", "exito (llega a " + str(LIMITE) + ")",
            "retorno", "pasos hasta " + str(UMBRAL) + " tuberias (entrenamiento)", "tiempo por entrenamiento (min)"]
filas = []
for metodo, ejecuciones in test["resultados"].items():
    # media +- desv. entre semillas (aleatorio y regla no tienen semillas: entre mapas)
    if len(ejecuciones) > 1:
        tub = np.array([np.mean(e["tuberias"]) for e in ejecuciones])
        rec = np.array([np.mean(e["recompensas"]) for e in ejecuciones])
    else:
        tub = np.array(ejecuciones[0]["tuberias"])
        rec = np.array(ejecuciones[0]["recompensas"])
    exito = np.array([100 * np.mean(np.array(e["tuberias"]) >= LIMITE) for e in ejecuciones])
    eficiencia = "-"
    tiempo = "-"
    semillas = "-"
    if metodo in ENTRENAMIENTOS:
        pasos = []
        minutos = []
        for f in ENTRENAMIENTOS[metodo]:
            run = json.load(open(f))
            c = curva(run, "tuberias_ep")
            llega = np.where(c >= UMBRAL)[0]
            if len(llega) > 0:
                pasos.append(eje[llega[0]])
            minutos.append(run["tiempo_seg"] / 60)
        if len(pasos) > 0:
            eficiencia = str(int(np.mean(pasos)))
        else:
            eficiencia = "no llega"
        tiempo = str(int(np.mean(minutos)))
        semillas = str(len(ejecuciones))
    texto_exito = str(round(exito.mean(), 1)) + " %"
    if len(ejecuciones) > 1:
        texto_exito = texto_exito + " +- " + str(round(exito.std(), 1))
    filas.append([metodo, semillas,
                  str(round(tub.mean(), 1)) + " +- " + str(round(tub.std(), 1)),
                  texto_exito,
                  str(round(rec.mean(), 1)) + " +- " + str(round(rec.std(), 1)),
                  eficiencia, tiempo])

with open(os.path.join(carpeta, "tabla_final.csv"), "w", encoding="utf-8") as f:
    f.write(";".join(cabecera) + "\n")
    for fila in filas:
        f.write(";".join(str(x) for x in fila) + "\n")
print(" | ".join(cabecera))
for fila in filas:
    print(" | ".join(str(x) for x in fila))
print("guardado", os.path.join(carpeta, "tabla_final.csv"))
