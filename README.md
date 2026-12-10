# Flappy Bird desde imágenes con DQN y Double DQN

Trabajo de **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, UMH, curso 2026/27).
Autora: Isabella Salas Gómez.

Un agente aprende a jugar a Flappy Bird **solo a partir de los píxeles** de la pantalla
(entorno [`flappy-bird-gymnasium`](https://github.com/markub3327/flappy-bird-gymnasium)).
Se comparan **DQN** y **Double DQN** (van Hasselt et al., 2016) con dos baselines, se hace un barrido de
hiperparámetros y, además, se prueban dos métodos on-policy (actor-crítico A2C y PPO).

## El problema (MDP)

- **Estado:** las 4 últimas imágenes del juego, sin el suelo, en escala de grises y reducidas a 84×84 (4 × 84 × 84 valores de 0 a 255).
- **Acciones:** 0 = no hacer nada, 1 = aletear. Una decisión por fotograma.
- **Recompensas** (las del entorno, sin modificar): +0.1 por paso vivo, +1 por tubería, −1 al chocar y −0.5 por estar por encima de la pantalla.
- **γ = 0.99.** El episodio termina al chocar. Durante el entrenamiento se trunca a 1000 pasos (unas 25 tuberías); el truncamiento no se trata como estado terminal.

## Protocolo experimental

Se usan tres grupos de mapas (secuencias de alturas de los huecos) que no se mezclan:

| | Mapas | Para qué |
|---|---|---|
| Entrenamiento | Uno nuevo en cada partida (~2.000 por entrenamiento), sorteado a partir de la semilla | Aprender |
| Validación | 10 mapas (semillas 1000–1009) | Elegir los hiperparámetros en los barridos |
| Test | 50 mapas (semillas 5000–5049), no usados para nada más | Evaluación final de todos los agentes |

Todos los métodos tienen el mismo presupuesto (**200.000 pasos**) y la misma red convolucional (Mnih et al., 2015).
En validación y test se juega sin exploración y la partida acaba al chocar o al pasar **50 tuberías**.

## Resultados (test)

DQN y Double DQN: media ± desviación entre 3 semillas. Baselines: media ± desviación entre mapas.

| Método | Semillas | Tuberías por partida | Éxito (llega a 50) | Retorno |
|---|---|---|---|---|
| Aleatorio | – | 0.0 ± 0.0 | 0 % | −7.6 |
| Regla simple (ve las posiciones exactas, no aprende) | – | 30.3 ± 16.9 | 30 % | 144.5 |
| **DQN** | 3 | **30.4 ± 3.0** | **35 %** | 144.8 |
| **Double DQN** | 3 | **34.6 ± 5.2** | **49 %** | 164.3 |
| PPO, valores de las diapositivas | 1 | 0.0 (colapsa) | 0 % | 4.1 |
| PPO, basado en los valores de Schulman et al. (2017) para Atari | 1 | 0.0 (se estanca) | 0 % | 2.0 |
| A2C | 1 | no aprende (colapsa a «no saltar nunca»; parado tras la partida 1100) | – | – |

- DQN y Double DQN tienen un rendimiento similar. En el test, Double DQN sale algo mejor (mejor en 31 de los 50 mapas), pero la diferencia es comparable a la variación entre semillas.
- Con el mismo presupuesto, los métodos on-policy (A2C y PPO) no llegan a aprender.

## Análisis de los fallos (test, 3 semillas por método)

- **Contra qué se choca:** casi siempre con el tubo de abajo (DQN 94 %, Double DQN 78 % de los choques): vuela bajo y salta tarde.
- **Pasa muy justo:** el margen medio con el borde del tubo es de unos 9 px, de 38 posibles, en los dos métodos.
- **Riesgo según el cambio de altura del hueco:** forma de «U». Los cambios medios (30–40 px) son los más seguros (1,1 % de choque
  por tubería) y los grandes los más peligrosos (2,8 %), sobre todo las bajadas de 70 px (9,2 %).
- **Cada método falla en sitios distintos:** el Double DQN tiene menos de un 1 % de riesgo en casi todos los tramos, pero sube al 6,3 %
  en las bajadas grandes; el DQN falla un poco en todas partes (~2 %).
- **Recorridos difíciles hechos a mano:** el zigzag (alternar el hueco más bajo y el más alto) es lo más difícil: el DQN pasa
  6 tuberías de media y el Double DQN 27, con mucha diferencia entre semillas.

Figuras: `resultados/final/curvas_final.png` (curvas de aprendizaje), `resultados/barrido/barrido_*.png` y
`resultados/barrido_batch/barrido_batch_size.png` (barridos), `resultados/comparar_familias.png`
(on-policy frente a DQN) y `resultados/riesgo_por_cambio.png` (riesgo de choque según el cambio de altura del hueco).

## Barrido de hiperparámetros (DQN, validación)

Se cambia un hiperparámetro cada vez; el resto se queda como en `configs/base.yaml`. Tuberías por partida (media de 3 semillas):

| `lr` | 0.00001 | 0.00003 | **0.0001** | 0.0003 | 0.001 |
|---|---|---|---|---|---|
| Tuberías | 0.3 | 9.3 | **37.8** | 17.6 | 3.9 |

| C (actualización de la red objetivo) | 250 | 500 | **1000** | 2500 | 5000 |
|---|---|---|---|---|---|
| Tuberías | 23.9 | 34.0 | **37.8** | 21.8 | 18.1 |

| `batch_size` | 16 | **32** | 64 | 128 |
|---|---|---|---|---|
| Tuberías | 22.9 | **37.8** | 29.1 | 33.3 |

Valores elegidos: `lr` = 0.0001, C = 1000 y `batch_size` = 32, que coinciden con los de
[RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) para DQN en Atari. Double DQN usa los mismos.

## Instalación

Probado con Python 3.13.14 en Windows 11 con una GPU NVIDIA RTX 5070 Laptop (CUDA 13.0).

```bash
python -m venv venv
venv\Scripts\activate            # en Linux/Mac: source venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # PyTorch con GPU
pip install -r requirements.txt
```

Sin GPU también funciona (instalando el `torch` normal), pero cada entrenamiento tarda mucho más.

## Cómo repetir los experimentos

Todos los ajustes están en `configs/*.yaml`. Las semillas del entorno, NumPy y PyTorch se fijan en cada
entrenamiento y se usa el modo determinista de PyTorch, así que con la misma configuración sale el mismo resultado.

| Qué | Comando | Tiempo aprox. (RTX 5070) |
|---|---|---|
| Barrido de `lr` y C (27 entrenamientos) | `python barrido.py configs/barrido.yaml` | ~5,5 h (4 a la vez) |
| Barrido de `batch_size` (9 entrenamientos nuevos + los 3 de `batch_size` = 32) | `python barrido.py configs/barrido_batch.yaml` | ~2,5 h (4 a la vez) |
| Gráficas y HTML de un barrido | `python ver_barrido.py configs/barrido.yaml` | segundos |
| Double DQN final (3 semillas) | `python barrido.py configs/final.yaml` | ~67 min (3 a la vez) |
| A2C | `python entrenar_a2c.py configs/a2c.yaml` | se paró tras ~37.400 pasos (~1100 partidas) porque no aprendía |
| PPO (valores de las diapositivas) | `python entrenar_ppo.py configs/ppo.yaml` | ~23 min |
| PPO (valores basados en Atari) | `python entrenar_ppo.py configs/ppo_atari.yaml` | ~24 min |
| Regla simple (para la línea de las curvas) | `python regla.py` | ~5 min |
| **Evaluación final (test)** de todos los agentes (\*) | `python evaluar_test.py` | ~40 min |
| Tabla y curvas finales | `python resultados_finales.py` | ~1 min |
| Análisis de choques (DQN y Double DQN) | `python analizar_choques.py` | ~15 min |
| Riesgo según el cambio de altura | `python riesgo_por_cambio.py` | ~20 min |
| Margen al pasar por los huecos | `python medir_margen.py` | ~10 min |
| Recorridos difíciles | `python probar_dificil.py` | ~3 min |
| Gráfica de A2C y PPO frente a DQN | `python comparar_familias.py` | segundos |

(\*) Las redes de los dos PPO no se suben (no aprendieron y no hacen falta para ver los resultados), así que desde
el repositorio `evaluar_test.py` se las salta. Sus resultados están en `resultados/test/eval_test.json`.

Las redes finales están en `resultados/final/`: `dqn_seed0-2` y `double_dqn_seed0-2`. El DQN final son los 3 entrenamientos del barrido con los valores elegidos (`lr` = 0.0001, C = 1000), copiados ahí con un nombre más claro.
Un solo entrenamiento de DQN: `python entrenar.py configs/base.yaml` (~22 min).

Para ver jugar a una red en una ventana:

```bash
python ver_jugar.py resultados/final/dqn_seed0.pt 1 5000
# argumentos: red, número de partidas, primer mapa, límite de tuberías (50 por defecto)
```

## Archivos

**Entorno y métodos**
- `imagenes.py`: el juego devolviendo la pila de 4 imágenes en gris de 84×84 (Tema 7, apartado 8).
- `dqn.py`: red convolucional (Mnih et al., 2015), memoria de repetición y agente DQN / Double DQN.
- `entrenar.py`: bucle de entrenamiento por pasos (Tema 7) y función de evaluación.
- `a2c.py`, `entrenar_a2c.py`: actor-crítico (Tema 7, parte 2, apartado 6).
- `ppo.py`, `entrenar_ppo.py`: PPO (Tema 7, parte 2, apartado 7).
- `regla.py`: baseline con una regla fija.

**Experimentos**
- `barrido.py`, `ver_barrido.py`: barridos de hiperparámetros, gráficas y HTML con la tabla de ejecuciones.
- `evaluar_test.py`: evaluación final de todos los agentes en los mapas de test.
- `resultados_finales.py`: tabla y curvas finales.

**Análisis**
- `analizar_choques.py`: contra qué tubo se choca y en qué tipo de tramo (→ `resultados/analisis/choques_*.txt`).
- `riesgo_por_cambio.py`: riesgo de choque según el cambio de altura del hueco (→ `resultados/riesgo_por_cambio.*`).
- `medir_margen.py`: con cuánto margen pasa el pájaro por los huecos (→ `resultados/analisis/margen.txt`).
- `probar_dificil.py`: recorridos difíciles hechos a mano: zigzag, todo abajo, todo arriba y escalera (→ `resultados/analisis/recorridos_dificiles.txt`).
- `comparar_familias.py`: curvas de A2C y PPO frente al DQN.

**Demostraciones**
- `prueba1_azar.py`: ver jugar al pájaro pulsando al azar.
- `ver_jugar.py`: ver jugar una red entrenada.
- `jugar_yo.py`: jugar con el teclado y compararse con la IA en los mismos mapas.

**Resultados** (`resultados/`): un `.json` con los datos de cada entrenamiento (partidas y evaluación),
la evaluación de test (`resultados/test/`), los análisis, las figuras y las 6 redes finales (`.pt`).
El A2C solo tiene su registro de texto porque se paró a mitad. Las copias intermedias y el resto de redes
no se suben porque pesan demasiado.

## Uso de IA

Se ha usado un asistente de IA (Claude) para ayudar a programar, depurar y analizar los resultados.
El detalle está en la memoria.
