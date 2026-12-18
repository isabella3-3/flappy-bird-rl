# cargar una red entrenada (DQN, Double DQN o PPO) para jugar sin azar
# devuelve una funcion: estado -> accion (DQN: la de mas Q; PPO: la mas probable)
# la usan los analisis y las demostraciones

import torch
import yaml
from metodos.dqn import RedQ
from metodos.ppo import AgentePPO

# las redes finales (2M pasos, 3 semillas): las mejores en validacion
REDES = {
    "DQN": ["resultados/dqn_final/dqn_seed0.pt", "resultados/dqn_final/dqn_seed1.pt", "resultados/dqn_final/dqn_seed2.pt"],
    "Double DQN": ["resultados/double_dqn_final/double_dqn_seed0.pt", "resultados/double_dqn_final/double_dqn_seed1.pt", "resultados/double_dqn_final/double_dqn_seed2.pt"],
    "PPO": ["resultados/ppo_final/ppo_seed0.pt", "resultados/ppo_final/ppo_seed1.pt", "resultados/ppo_final/ppo_seed2.pt"],
}


def cargar(archivo, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if "ppo" in archivo:
        with open("configs/ppo_final.yaml") as f:
            params = yaml.safe_load(f)
        agente = AgentePPO(2, params, device)
        agente.cargar(archivo)

        def accion_ppo(state):
            return agente.act(state, epsilon=0.0)
        return accion_ppo

    red = RedQ(2).to(device)
    red.load_state_dict(torch.load(archivo, map_location=device))

    def accion_dqn(state):
        with torch.no_grad():
            q = red(torch.as_tensor(state, device=device).unsqueeze(0))
        return int(torch.argmax(q).item())
    return accion_dqn
