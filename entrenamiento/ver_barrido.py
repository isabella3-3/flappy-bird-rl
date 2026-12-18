# graficas del barrido: barrido.html (tabla + curvas), barrido_<hiper>.png (resultado segun el valor)
# y curvas_<hiper>.png (curvas de aprendizaje de cada valor)
# uso: python entrenamiento/ver_barrido.py configs/barrido_lr_y_C.yaml

import os
import sys
# se ejecuta desde cualquier sitio: la carpeta del trabajo va al path (para importar metodos/, entrenamiento/...)
# y se trabaja desde ella (para que las rutas configs/ y resultados/ funcionen)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import glob
import json
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

archivo = "configs/barrido_lr_y_C.yaml"
if len(sys.argv) > 1:
    archivo = sys.argv[1]
with open(archivo) as f:
    barrido = yaml.safe_load(f)
with open(barrido["base"]) as f:
    base = yaml.safe_load(f)
carpeta = barrido["carpeta"]
hipers = list(barrido["barrer"].keys())
# nombres de los hiperparametros para los ejes de las graficas
NOMBRES = {"lr": "tasa de aprendizaje", "target_update_freq": "C (pasos entre copias)",
           "batch_size": "tamaño del minilote"}

# cargar todos los resultados
runs = []
for fichero in sorted(glob.glob(os.path.join(carpeta, "*.json"))):
    with open(fichero) as f:
        run = json.load(f)
    if "params" in run:  # solo los entrenamientos
        runs.append(run)
print("entrenamientos terminados:", len(runs))
if len(runs) == 0:
    sys.exit()

# eje x comun para las curvas: cada 5000 pasos
eje = np.arange(5000, base["pasos_totales"] + 1, 5000)


# curva de un entrenamiento: tuberias (media de las ult. 20 partidas) en cada punto del eje
def curva(run):
    pasos = np.array(run["pasos_ep"])
    tub = np.array(run["tuberias_ep"], dtype=float)
    suave = []
    for i in range(len(tub)):
        suave.append(tub[max(0, i - 19):i + 1].mean())
    return np.interp(eje, pasos, suave)


# ---------- HTML ----------
fig = make_subplots(rows=2, cols=1, row_heights=[0.3, 0.7], vertical_spacing=0.05,
                    specs=[[{"type": "table"}], [{"type": "scatter"}]])
columnas = {"nombre": [], "seed": [], "tuberias eval": [], "exito %": [], "recompensa eval": [], "minutos": []}
for h in hipers:
    columnas[h] = []
for run in runs:
    columnas["nombre"].append(run["nombre"])
    columnas["seed"].append(run["params"]["seed"])
    for h in hipers:
        columnas[h].append(run["params"][h])
    columnas["tuberias eval"].append(round(np.mean(run["eval_tuberias"]), 1))
    columnas["exito %"].append(round(100 * run.get("eval_exito", 0)))
    columnas["recompensa eval"].append(str(round(np.mean(run["eval_recompensas"]), 1)) + " +- " +
                                       str(round(np.std(run["eval_recompensas"]), 1)))
    columnas["minutos"].append(round(run["tiempo_seg"] / 60, 1))
orden = ["nombre"] + hipers + ["seed", "tuberias eval", "exito %", "recompensa eval", "minutos"]
fig.add_trace(go.Table(header=dict(values=["<b>" + c + "</b>" for c in orden], fill_color="paleturquoise", align="left"),
                       cells=dict(values=[columnas[c] for c in orden], fill_color="lavender", align="left")),
              row=1, col=1)
for run in runs:
    fig.add_trace(go.Scatter(x=eje, y=curva(run), mode="lines", name=run["nombre"],
                             hovertemplate="paso %{x}<br>tuberias %{y:.2f}"), row=2, col=1)
fig.update_layout(title="Barrido de hiperparametros (DQN) - curvas: tuberias por partida, media de las ult. 20",
                  xaxis_title="pasos de entrenamiento", yaxis_title="tuberias", height=1200)
fig.write_html(os.path.join(carpeta, "barrido.html"))
print("guardado", os.path.join(carpeta, "barrido.html"))

# ---------- PNG por hiperparametro ----------
for h in hipers:
    valores = barrido["barrer"][h]
    medias = []
    desv = []
    n_semillas = []
    curvas_valor = {}
    for v in valores:
        # los entrenamientos con este valor y el resto como en base
        elegidos = []
        for run in runs:
            ok = run["params"][h] == v
            for otro in hipers:
                if otro != h and run["params"][otro] != base[otro]:
                    ok = False
            if ok:
                elegidos.append(run)
        tub = [np.mean(r["eval_tuberias"]) for r in elegidos]
        n_semillas.append(len(tub))
        medias.append(np.mean(tub) if len(tub) > 0 else np.nan)
        desv.append(np.std(tub) if len(tub) > 0 else np.nan)
        if len(elegidos) > 0:
            curvas_valor[v] = np.array([curva(r) for r in elegidos])

    # resultado final segun el valor (pequeña y con letra grande porque en la memoria van 3 en fila;
    # sin titulo, eso ya lo dice el pie de la figura)
    plt.figure(figsize=(4, 3.2))
    plt.errorbar(valores, medias, yerr=desv, marker="o", capsize=4)
    plt.xscale("log")
    plt.minorticks_off()  # si no, salen numeros pequeños encima de los mios
    plt.xticks(valores, [str(v) for v in valores], fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlabel(NOMBRES.get(h, h), fontsize=12)
    plt.ylabel("tuberías en validación", fontsize=12)
    plt.ylim(0, base["eval_limite_tuberias"] + 1)  # el maximo es el limite de la evaluacion
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(carpeta, "barrido_" + h + ".png"), dpi=150)
    plt.close()

    # curvas de aprendizaje de cada valor
    plt.figure(figsize=(7, 4))
    for v in curvas_valor:
        c = curvas_valor[v]
        plt.plot(eje, c.mean(axis=0), label=h + " = " + str(v) + " (" + str(len(c)) + " sem.)")
        plt.fill_between(eje, c.mean(axis=0) - c.std(axis=0), c.mean(axis=0) + c.std(axis=0), alpha=0.15)
    plt.xlabel("pasos de entrenamiento")
    plt.ylabel("tuberias por partida (media ult. 20)")
    plt.title("Curvas de aprendizaje segun " + h + " (media +- desv.)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(carpeta, "curvas_" + h + ".png"), dpi=150)
    plt.close()

    print(h, "->", [(v, round(m, 1), n) for v, m, n in zip(valores, medias, n_semillas)])
