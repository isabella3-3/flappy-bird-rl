# curvas de aprendizaje (DQN y Double DQN) y tabla final con los resultados del test
# antes hay que ejecutar evaluar_test.py y regla.py
# uso: python resultados_finales.py

import json
import os
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from imagenes import FlappyImagenes

with open("configs/base.yaml") as f:
    base = yaml.safe_load(f)
UMBRAL = 3  # eficiencia: pasos hasta llegar a 3 tuberias de media
carpeta = "resultados/final"
LIMITE = base["eval_limite_tuberias"]

# entrenamientos de cada metodo
ENTRENAMIENTOS = {
    "DQN": ["resultados/final/dqn_seed0.json", "resultados/final/dqn_seed1.json", "resultados/final/dqn_seed2.json"],
    "Double DQN": ["resultados/final/double_dqn_seed0.json", "resultados/final/double_dqn_seed1.json", "resultados/final/double_dqn_seed2.json"],
    "PPO (valores de las diapositivas)": ["resultados/ppo/ppo_seed0.json"],
    "PPO (basado en Schulman 2017, Atari)": ["resultados/ppo_atari/ppo_atari_seed0.json"],
}
eje = np.arange(5000, base["pasos_totales"] + 1, 5000)


# curva de una ejecucion: media de las ult. 20 partidas en cada punto del eje
def curva(run, clave):
    valores = np.array(run[clave], dtype=float)
    suave = [valores[max(0, i - 19):i + 1].mean() for i in range(len(valores))]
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
fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
colores = {"DQN": "tab:blue", "Double DQN": "tab:red"}
for nombre in ["DQN", "Double DQN"]:
    runs = [json.load(open(f)) for f in ENTRENAMIENTOS[nombre]]
    for k, clave in enumerate(["recompensas_ep", "tuberias_ep"]):
        c = np.array([curva(r, clave) for r in runs])
        ejes[k].plot(eje, c.mean(axis=0), color=colores[nombre], label=nombre + " (" + str(len(runs)) + " semillas)")
        ejes[k].fill_between(eje, c.mean(axis=0) - c.std(axis=0), c.mean(axis=0) + c.std(axis=0),
                             color=colores[nombre], alpha=0.15)
azar_rec, azar_tub = azar_entrenamiento(100, 100)
for k, datos in enumerate([azar_rec, azar_tub]):
    ejes[k].axhline(datos.mean(), color="gray", linestyle="--", label="aleatorio (100 partidas)")
if os.path.exists(os.path.join(carpeta, "regla.json")):
    regla = json.load(open(os.path.join(carpeta, "regla.json")))
    ejes[0].axhline(np.mean(regla["recompensas_100"]), color="green", linestyle=":", label="regla simple, sin azar (100 partidas)")
    ejes[1].axhline(np.mean(regla["tuberias_100"]), color="green", linestyle=":", label="regla simple, sin azar (100 partidas)")
ejes[0].set_ylabel("retorno por partida (media ult. 20)")
ejes[1].set_ylabel("tuberias por partida (media ult. 20)")
for e in ejes:
    e.set_xlabel("pasos de entrenamiento")
    e.grid(alpha=0.3)
    e.legend(fontsize=8)
fig.suptitle("Curvas de aprendizaje (media +- desv. entre semillas; durante el entrenamiento, con epsilon)")
fig.tight_layout()
fig.savefig(os.path.join(carpeta, "curvas_final.png"), dpi=150)
print("guardado", os.path.join(carpeta, "curvas_final.png"))

# ---------- tabla (evaluacion final: test) ----------
test = json.load(open("resultados/test/eval_test.json"))
cabecera = ["metodo", "semillas", "tuberias (test, " + str(test["mapas"]) + " mapas)", "exito (llega a " + str(LIMITE) + ")",
            "retorno", "pasos hasta " + str(UMBRAL) + " tuberias (entrenamiento)"]
filas = []
for metodo, ejecuciones in test["resultados"].items():
    # media +- desv. entre semillas (si solo hay una: entre mapas)
    if len(ejecuciones) > 1:
        tub = np.array([np.mean(e["tuberias"]) for e in ejecuciones])
        rec = np.array([np.mean(e["recompensas"]) for e in ejecuciones])
    else:
        tub = np.array(ejecuciones[0]["tuberias"])
        rec = np.array(ejecuciones[0]["recompensas"])
    exito = np.mean([np.mean(np.array(e["tuberias"]) >= LIMITE) for e in ejecuciones])
    eficiencia = "-"
    if metodo in ENTRENAMIENTOS:
        pasos = []
        for f in ENTRENAMIENTOS[metodo]:
            c = curva(json.load(open(f)), "tuberias_ep")
            llega = np.where(c >= UMBRAL)[0]
            pasos.append(eje[llega[0]] if len(llega) > 0 else np.nan)
        eficiencia = str(int(np.nanmean(pasos))) if not np.all(np.isnan(pasos)) else "no llega"
    semillas = str(len(ejecuciones)) if metodo in ENTRENAMIENTOS else "-"
    filas.append([metodo, semillas,
                  str(round(tub.mean(), 1)) + " +- " + str(round(tub.std(), 1)),
                  str(round(100 * exito)) + " %",
                  str(round(rec.mean(), 1)) + " +- " + str(round(rec.std(), 1)),
                  eficiencia])
filas.append(["A2C", "1", "no evaluado (se atasca en 'no saltar nunca'; parado tras la partida 1100, paso ~37.400)", "-", "-", "no llega"])

with open(os.path.join(carpeta, "tabla_final.csv"), "w", encoding="utf-8") as f:
    f.write(";".join(cabecera) + "\n")
    for fila in filas:
        f.write(";".join(str(x) for x in fila) + "\n")
print(" | ".join(cabecera))
for fila in filas:
    print(" | ".join(str(x) for x in fila))
print("guardado", os.path.join(carpeta, "tabla_final.csv"))
