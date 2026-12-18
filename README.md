# Flappy Bird desde imágenes con DQN, Double DQN y PPO

Trabajo de **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, UMH, curso 2026/27).
Autora: Isabella Salas Gómez.

Un agente aprende a jugar a Flappy Bird **solo a partir de los píxeles** de la pantalla
(entorno [`flappy-bird-gymnasium`](https://github.com/markub3327/flappy-bird-gymnasium)).
Se comparan **DQN** y **Double DQN** (van Hasselt et al., 2016) con dos baselines y, como tercer método,
**PPO** (Schulman et al., 2017), un actor-crítico on-policy. Los hiperparámetros del DQN se eligen con un barrido.

## El problema (MDP)

- **Estado:** las 4 últimas imágenes del juego, sin el suelo, en escala de grises y reducidas a 84×84 (4 × 84 × 84 valores de 0 a 255).
- **Acciones:** 0 = no hacer nada, 1 = aletear. Una decisión por fotograma.
- **Recompensas** (las del entorno, sin modificar): +0.1 por paso vivo, +1 por tubería, −1 al chocar y −0.5 por estar por encima de la pantalla.
- **γ = 0.99.** El episodio termina al chocar. Durante el entrenamiento se trunca a 1000 pasos (unas 25 tuberías); el truncamiento no se trata como estado terminal.

## Protocolo experimental

Se usan tres grupos de mapas (secuencias de alturas de los huecos) que no se mezclan:

| | Mapas | Para qué |
|---|---|---|
| Entrenamiento | Uno nuevo en cada partida, sorteado a partir de la semilla | Aprender |
| Validación | 10 mapas (semillas 1000–1009) | Elegir los hiperparámetros (barrido) y la mejor red de cada entrenamiento |
| Test | 50 mapas (semillas 5000–5049), no usados para nada más | Evaluación final de todos los agentes |

1. **Barrido** (DQN): 200.000 pasos por ejecución, 3 semillas por valor, un hiperparámetro cada vez.
2. **Modelos finales:** DQN, Double DQN y PPO con el **mismo presupuesto de 2.000.000 de pasos**, 3 semillas cada uno y la misma red convolucional (Mnih et al., 2015).
   Cada 100.000 pasos se valida y se guarda la mejor red, porque el rendimiento oscila mucho durante el entrenamiento.
3. **Test:** cada red final juega los 50 mapas de test.

En validación y test se juega sin azar (la acción con más Q, o la más probable en PPO) y la partida acaba al chocar o al pasar **50 tuberías**.

## Resultados (test)

DQN, Double DQN y PPO: media ± desviación típica entre 3 semillas. Baselines: media ± desviación entre mapas.

| Método | Tuberías por partida | Éxito (llega a 50) | Retorno | Pasos hasta 3 tuberías de media (entrenamiento) |
|---|---|---|---|---|
| Aleatorio | 0.0 ± 0.0 | 0 % | −7.6 | – |
| Regla simple (ve las posiciones exactas, no aprende) | 30.3 ± 16.9 | 30 % | 144.5 | – |
| DQN | 39.1 ± 7.5 | 58.7 % ± 15.9 | 185.5 ± 34.6 | ~108.000 |
| **Double DQN** | **41.5 ± 1.9** | **68.7 % ± 7.4** | **195.9 ± 8.7** | ~112.000 |
| PPO | 35.7 ± 6.5 | 49.3 % ± 17.2 | 169.2 ± 30.3 | ~483.000 |

- **Double DQN** obtiene el mejor resultado medio y es, sobre todo, el más estable entre semillas. Su ventaja media sobre DQN es menor que la variación entre semillas de DQN.
- **PPO** llega a un nivel parecido, pero necesita unas 4 veces más pasos para empezar a aprender y depende mucho de la semilla (26.9 / 37.5 / 42.6).
- El rendimiento en validación sube y baja mucho durante el entrenamiento (`resultados/comparar_familias.png`); por eso se guarda la mejor red de cada ejecución.

Coste: con una GPU NVIDIA RTX 5070 Laptop, cada entrenamiento de DQN o Double DQN de 2M pasos tarda ~6,5 h (4 a la vez) y cada PPO ~2,5–4 h.

Figuras: `resultados/comparacion/curvas_final.png` (curvas de aprendizaje con los baselines), `resultados/comparar_familias.png`
(validación cada 100.000 pasos), `resultados/barrido/barrido_*.png`, `resultados/barrido_batch/barrido_batch_size.png` (barridos)
y `resultados/riesgo_por_cambio.png` (riesgo de choque según el cambio de altura del hueco).

## Análisis de los fallos (test, 3 semillas por método)

- **Mapa a mapa:** los fallos dependen más de la red que del mapa (solo 1 de los 50 mapas lo completan las 9 redes y ninguno es imposible para todas); Double DQN es el más regular y PPO con la semilla 1, el más irregular.
- **Contra qué se choca:** DQN choca sobre todo con el tubo de abajo (76 %); Double DQN y PPO, con el de arriba (79 % y 67 %). Nadie choca con el suelo.
- **Margen:** los tres pasan muy justos (7,8 / 9,3 / 11,2 px de media, de 38 posibles). DQN vuela más cerca del tubo de abajo y Double DQN y PPO, del de arriba, lo que explica contra qué se chocan.
- **Riesgo según el cambio de altura del hueco:** mantener la altura tiene poco riesgo (0,65 % de choque por tubería), parecido al de los cambios de 10–40 px (~1 %). El riesgo alto se concentra en las bajadas grandes (bajar 60 px: 4,6 %; bajar 70 px: 5,2 %), mientras que subir 50–70 px es de lo más seguro (0,4–0,5 %).
- **Recorridos difíciles hechos a mano:** Double DQN supera todos (zigzag, todo abajo, todo arriba y escalera) salvo el zigzag en 2 semillas; DQN falla según la semilla y PPO falla mucho con la semilla 1.

## Barrido de hiperparámetros (DQN, validación)

Se cambia un hiperparámetro cada vez; el resto se queda como en `configs/dqn_barrido.yaml`. Tuberías por partida (media de 3 semillas, 200.000 pasos):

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
Por coste, el barrido se hizo con 200.000 pasos y los valores elegidos se usaron en los entrenamientos de 2M pasos.
PPO usa los valores habituales para Atari (Schulman et al., 2017) sin barrido propio.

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
| Barrido de `lr` y C (27 entrenamientos) | `python entrenamiento/barrido.py configs/barrido_lr_y_C.yaml` | ~5,5 h (4 a la vez) |
| Barrido de `batch_size` (9 nuevos + los 3 de `batch_size` = 32) | `python entrenamiento/barrido.py configs/barrido_batch_size.yaml` | ~2,5 h (4 a la vez) |
| Gráficas y HTML de un barrido | `python entrenamiento/ver_barrido.py configs/barrido_lr_y_C.yaml` | segundos |
| DQN final (2M pasos, 3 semillas) | `python entrenamiento/barrido.py configs/entrenar_dqn_final.yaml` | ~6,5 h (3 a la vez) |
| Double DQN final (2M pasos, 3 semillas) | `python entrenamiento/barrido.py configs/entrenar_double_dqn_final.yaml` | ~6,5 h (3 a la vez) |
| PPO final (2M pasos), una semilla | `python entrenamiento/entrenar_ppo.py configs/ppo_final.yaml 0` (y 1, 2) | ~2,5 h cada uno |
| Regla simple (para la línea de las curvas) | `python metodos/regla.py` | ~5 min |
| **Evaluación final (test)** de todos los agentes | `python evaluacion/evaluar_test.py` | ~20 min |
| Tabla y curvas finales | `python evaluacion/resultados_finales.py` | ~1 min |
| Validación cada 100.000 pasos | `python evaluacion/comparar_familias.py` | segundos |
| Análisis de choques | `python analisis/analizar_choques.py` | ~15 min |
| Riesgo según el cambio de altura | `python analisis/riesgo_por_cambio.py` | ~1 h |
| Solo redibujar la gráfica del riesgo | `python analisis/riesgo_por_cambio.py grafica` | segundos |
| Figura del estado (lo que ve la red) | `python analisis/figura_estado.py` | segundos |
| Margen al pasar por los huecos | `python analisis/medir_margen.py` | ~30 min |
| Recorridos difíciles | `python analisis/probar_dificil.py` | ~15 min |

Las redes finales (la mejor en validación de cada entrenamiento) están en `resultados/dqn_final/`, `resultados/double_dqn_final/` y `resultados/ppo_final/`.

Para ver jugar a una red en una ventana (DQN, Double DQN o PPO):

```bash
python jugar/ver_jugar.py resultados/double_dqn_final/double_dqn_seed1.pt 1 5000
# argumentos: red, número de partidas, primer mapa, límite de tuberías (50 por defecto)
```

## Organización del repositorio

```
flappy-bird-rl/
├── metodos/         el entorno con imágenes, los agentes (DQN, Double DQN, PPO) y la regla simple
├── entrenamiento/   entrenar, barridos de hiperparámetros y sus gráficas
├── evaluacion/      evaluación final en test, tabla y curvas
├── analisis/        análisis de los fallos y figuras de la memoria
├── jugar/           ver jugar a las redes o jugar tú
├── configs/         configuración de cada experimento (YAML)
└── resultados/      resultados en crudo (JSON), figuras y las 9 redes finales
```

Todos los scripts se ejecutan desde la carpeta principal, por ejemplo `python analisis/analizar_choques.py`.

**`metodos/`**
- `imagenes.py`: el juego devolviendo la pila de 4 imágenes en gris de 84×84.
- `dqn.py`: red convolucional (Mnih et al., 2015), memoria de repetición y agente DQN / Double DQN.
- `ppo.py`: PPO con actor y crítico que comparten la parte convolucional.
- `regla.py`: baseline con una regla fija.
- `cargar_red.py`: carga cualquier red final para jugar sin azar.

**`entrenamiento/`**
- `entrenar.py`: bucle de entrenamiento del DQN por pasos, validación periódica y función de evaluación.
- `entrenar_ppo.py`: bucle de entrenamiento de PPO.
- `barrido.py`, `ver_barrido.py`: barridos de hiperparámetros (y entrenamientos finales), gráficas y HTML.

**`evaluacion/`**
- `evaluar_test.py`: evaluación final de todos los agentes en los mapas de test.
- `resultados_finales.py`: tabla y curvas finales.
- `comparar_familias.py`: validación cada 100.000 pasos de DQN, Double DQN y PPO.

**`analisis/`**
- `analizar_choques.py`: contra qué tubo se choca y en qué tipo de tramo (→ `resultados/analisis/choques_*.txt`).
- `riesgo_por_cambio.py`: riesgo de choque según el cambio de altura del hueco (→ `resultados/riesgo_por_cambio.*`).
- `medir_margen.py`: con cuánto margen pasa el pájaro por los huecos (→ `resultados/analisis/margen.txt`).
- `probar_dificil.py`: recorridos difíciles hechos a mano: zigzag, todo abajo, todo arriba y escalera (→ `resultados/analisis/recorridos_dificiles.txt`).
- `figura_estado.py`: figura de la pantalla del juego y las 4 imágenes del estado (→ `resultados/estado_pajaro.png`).

**`jugar/`**
- `ver_jugar.py`: ver jugar una red entrenada.
- `ver_choques.py`: una red de cada método en el mismo mapa, para ver contra qué tubo choca cada una.
- `jugar_yo.py`: jugar con el teclado y compararse con la IA en los mismos mapas.
- `prueba1_azar.py`: ver jugar al pájaro pulsando al azar.

**`resultados/`**: un `.json` con los datos de cada entrenamiento (partidas, validaciones y evaluación),
la evaluación de test (`resultados/test/`), los análisis, las figuras y las 9 redes finales (`.pt`).
Las copias intermedias y las redes del barrido no se suben porque pesan demasiado.

## Uso de IA

Se ha usado un asistente de IA (Claude) para ayudar a programar, depurar y analizar los resultados.
El detalle está en la memoria.
