# PPO (Tema 7 parte 2): cada lote se repasa K veces con el cociente pi_nueva / pi_antigua recortado,
# para que la politica no cambie de golpe
# actor y critico comparten la parte convolucional (dos cabezas) y se entrenan con una sola perdida

import math
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


# la parte convolucional, igual que en RedQ (metodos/dqn.py)
def capas_conv():
    return nn.Sequential(
        nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
    )


# ventaja con GAE. terminated: choca (V del siguiente = 0). fin: acaba la partida (la suma no sigue)
def generalized_advantage_estimation(rewards, values, next_values, terminated, fin, gamma, lam):
    advantages = np.zeros(len(rewards), dtype=np.float32)
    A = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - terminated[t]) - values[t]
        A = delta + gamma * lam * (1.0 - fin[t]) * A
        advantages[t] = A
    return advantages


# pesos iniciales ortogonales
def iniciar(capa, ganancia):
    nn.init.orthogonal_(capa.weight, ganancia)
    nn.init.zeros_(capa.bias)


# parte convolucional compartida y dos cabezas independientes
class RedActorCritico(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.conv = capas_conv()                  # 3 convolucionales + densa de 512 (compartida)
        self.actor = nn.Linear(512, n_actions)    # cabeza del actor: un logit por accion
        self.critico = nn.Linear(512, 1)          # cabeza del critico: V(s)
        for capa in self.conv:
            if isinstance(capa, (nn.Conv2d, nn.Linear)):
                iniciar(capa, math.sqrt(2))
        iniciar(self.actor, 0.01)  # al principio las dos acciones casi igual de probables
        iniciar(self.critico, 1.0)

    def forward(self, states):
        rasgos = self.conv(states.float() / 255)
        return Categorical(logits=self.actor(rasgos)), self.critico(rasgos).squeeze(1)


class AgentePPO:
    def __init__(self, n_actions, params, device):
        self.device = device
        self.gamma = params["gamma"]
        self.lam = params["gae_lambda"]
        self.n_pasos = params["n_pasos"]              # tamaño del lote (pasos jugados antes de aprender)
        self.n_epochs = params["n_epochs"]            # K: cuantas veces se repasa el lote
        self.minibatch_size = params["minibatch_size"]
        self.clip_epsilon = params["clip_epsilon"]
        self.entropy_coef = params.get("entropy_coef", 0.0)                # premio por explorar
        self.normalizar_ventaja = params.get("normalizar_ventaja", False)  # media 0 y desv. 1 en cada minilote
        self.coef_valor = params.get("coef_valor", 0.5)                    # peso del critico en la perdida
        self.max_norma_grad = params.get("max_norma_grad", 0.5)            # recorte de la norma del gradiente
        self.red = RedActorCritico(n_actions).to(device)
        self.optimizer = torch.optim.Adam(self.red.parameters(), lr=params["lr_actor"])

    # sortea la accion y devuelve su log-probabilidad. con epsilon=0.0 (para evaluar) coge la mas probable
    def act(self, state, epsilon=None, con_log_prob=False):
        with torch.no_grad():
            state_tensor = torch.as_tensor(state, device=self.device).unsqueeze(0)
            distribution, _ = self.red(state_tensor)
            if epsilon == 0.0:
                return int(torch.argmax(distribution.probs, dim=1).item())
            action = distribution.sample()
            if con_log_prob:
                return int(action.item()), float(distribution.log_prob(action).item())
            return int(action.item())

    # V(s) de muchos estados, por trozos de 256 y sin gradiente
    def valores(self, states):
        trozos = []
        with torch.no_grad():
            for i in range(0, len(states), 256):
                _, v = self.red(states[i:i + 256])
                trozos.append(v)
        return torch.cat(trozos).cpu().numpy()

    # pasos 2 y 3 del pseudocodigo
    def update(self, states, actions, rewards, next_states, terminated, fin, log_probs):
        states = torch.as_tensor(np.array(states), device=self.device)
        next_states = torch.as_tensor(np.array(next_states), device=self.device)
        actions = torch.as_tensor(np.array(actions), dtype=torch.int64, device=self.device)
        old_log_probs = torch.as_tensor(np.array(log_probs, dtype=np.float32), device=self.device)

        # 2. GAE: una sola vez y sin gradiente
        values = self.valores(states)
        next_values = self.valores(next_states)
        advantages = generalized_advantage_estimation(rewards, values, next_values,
                                                      np.array(terminated, dtype=np.float32),
                                                      np.array(fin, dtype=np.float32), self.gamma, self.lam)
        value_targets = torch.as_tensor(advantages + values, device=self.device)
        advantages = torch.as_tensor(advantages, device=self.device)

        # 3. K pasadas por minilotes barajados
        n = len(states)
        indices = np.arange(n)
        for epoch in range(self.n_epochs):
            np.random.shuffle(indices)
            for start in range(0, n, self.minibatch_size):
                idx = torch.as_tensor(indices[start:start + self.minibatch_size], device=self.device)
                self.update_minilote(states[idx], actions[idx], old_log_probs[idx], advantages[idx], value_targets[idx])

    # actor y critico a la vez: una perdida, un optimizador y el gradiente recortado
    def update_minilote(self, states, actions, old_log_probs, advantages, value_targets):
        distribution, values = self.red(states)
        log_probabilities = distribution.log_prob(actions)
        if self.normalizar_ventaja:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        ratio = torch.exp(log_probabilities - old_log_probs)   # pi_nueva / pi_antigua
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        policy_loss = -torch.min(unclipped, clipped).mean()
        value_loss = ((values - value_targets) ** 2).mean()
        # perdida = actor con recorte + 0.5 * error del critico - 0.01 * entropia
        loss = policy_loss + self.coef_valor * value_loss - self.entropy_coef * distribution.entropy().mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.red.parameters(), self.max_norma_grad)
        self.optimizer.step()

    def guardar(self, archivo):
        torch.save(self.red.state_dict(), archivo)

    def cargar(self, archivo):
        self.red.load_state_dict(torch.load(archivo, map_location=self.device))
