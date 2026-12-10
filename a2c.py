# actor-critico (A2C, Tema 7 parte 2)
# actor: probabilidad de cada accion. critico: V(s). on-policy, sin memoria de repeticion

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


# la parte convolucional, igual que en RedQ (dqn.py)
def capas_conv():
    return nn.Sequential(
        nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
    )


# actor: un logit por accion (sin softmax, Categorical lo hace por dentro)
class RedPolitica(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.net = nn.Sequential(capas_conv(), nn.Linear(512, n_actions))

    def distribution(self, states):
        return Categorical(logits=self.net(states.float() / 255))

    def forward(self, states, actions):
        distribution = self.distribution(states)
        log_probabilities = distribution.log_prob(actions)
        return distribution, log_probabilities


# critico: un solo numero, V(s)
class RedValor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(capas_conv(), nn.Linear(512, 1))

    def forward(self, states):
        return self.net(states.float() / 255).squeeze(1)


# ventaja con GAE. terminated: choca (V del siguiente = 0). fin: acaba la partida (la suma no sigue)
def generalized_advantage_estimation(rewards, values, next_values, terminated, fin, gamma, lam):
    advantages = np.zeros(len(rewards), dtype=np.float32)
    A = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - terminated[t]) - values[t]
        A = delta + gamma * lam * (1.0 - fin[t]) * A
        advantages[t] = A
    return advantages


class AgenteA2C:
    def __init__(self, n_actions, params, device):
        self.device = device
        self.gamma = params["gamma"]
        self.lam = params["gae_lambda"]
        self.n_pasos = params["n_pasos"]              # pasos que se juegan antes de cada actualizacion
        self.entropy_coef = params["entropy_coef"]
        self.policy_net = RedPolitica(n_actions).to(device)
        self.value_net = RedValor().to(device)
        # dos optimizadores: cada red da su propio paso
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=params["lr_actor"])
        self.value_optimizer = torch.optim.Adam(self.value_net.parameters(), lr=params["lr_critico"])

    # sortea la accion (asi explora). con epsilon=0.0 (para evaluar) coge la mas probable
    @torch.no_grad()
    def act(self, state, epsilon=None):
        state_tensor = torch.as_tensor(state, device=self.device).unsqueeze(0)
        distribution = self.policy_net.distribution(state_tensor)
        if epsilon == 0.0:
            return int(torch.argmax(distribution.probs, dim=1).item())
        return int(distribution.sample().item())

    # pasos 2 a 4: ventaja, actor y critico, con los n pasos que se acaban de jugar
    def update(self, states, actions, rewards, next_states, terminated, fin):
        states = torch.as_tensor(np.array(states), device=self.device)
        next_states = torch.as_tensor(np.array(next_states), device=self.device)
        actions = torch.as_tensor(np.array(actions), dtype=torch.int64, device=self.device)

        # 2. ventaja de cada paso (sin gradiente: es un peso, no se deriva)
        with torch.no_grad():
            values = self.value_net(states).cpu().numpy()
            next_values = self.value_net(next_states).cpu().numpy()
        advantages = generalized_advantage_estimation(rewards, values, next_values,
                                                      np.array(terminated, dtype=np.float32),
                                                      np.array(fin, dtype=np.float32), self.gamma, self.lam)
        value_targets = advantages + values  # objetivos del critico
        advantages = torch.as_tensor(advantages, device=self.device)
        value_targets = torch.as_tensor(value_targets, device=self.device)

        # 3. actor: gradiente de politica
        # entropia: pequeño premio por no estar demasiado seguro (para que no deje de explorar)
        distribution, log_probabilities = self.policy_net(states, actions)
        policy_loss = -(log_probabilities * advantages).mean() - self.entropy_coef * distribution.entropy().mean()
        self.optimizer.zero_grad()
        policy_loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
        self.optimizer.step()

        # 4. critico: regresion hacia el objetivo
        value_loss = ((self.value_net(states) - value_targets) ** 2).mean()
        self.value_optimizer.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(self.value_net.parameters(), 0.5)
        self.value_optimizer.step()
        return policy_loss.item(), value_loss.item()

    def guardar(self, archivo):
        torch.save({"actor": self.policy_net.state_dict(), "critico": self.value_net.state_dict()}, archivo)

    def cargar(self, archivo):
        datos = torch.load(archivo, map_location=self.device)
        self.policy_net.load_state_dict(datos["actor"])
        self.value_net.load_state_dict(datos["critico"])
