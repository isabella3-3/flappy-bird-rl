# PPO (Tema 7 parte 2): el actor-critico de a2c.py, pero cada lote se repasa K veces
# con el cociente pi_nueva / pi_antigua recortado, para que la politica no cambie de golpe

import numpy as np
import torch
from a2c import RedPolitica, RedValor, generalized_advantage_estimation


class AgentePPO:
    def __init__(self, n_actions, params, device):
        self.device = device
        self.gamma = params["gamma"]
        self.lam = params["gae_lambda"]
        self.n_pasos = params["n_pasos"]              # tamaño del lote (pasos jugados antes de aprender)
        self.n_epochs = params["n_epochs"]            # K: cuantas veces se repasa el lote
        self.minibatch_size = params["minibatch_size"]
        self.clip_epsilon = params["clip_epsilon"]
        # opcionales (para la segunda version de PPO); si no estan en el yaml no se usan
        self.entropy_coef = params.get("entropy_coef", 0.0)            # premio por explorar
        self.normalizar_ventaja = params.get("normalizar_ventaja", False)  # ventaja con media 0 y desv. 1 en cada minilote
        self.policy_net = RedPolitica(n_actions).to(device)
        self.value_net = RedValor().to(device)
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=params["lr_actor"])
        self.value_optimizer = torch.optim.Adam(self.value_net.parameters(), lr=params["lr_critico"])

    # sortea la accion y devuelve su log-probabilidad. con epsilon=0.0 coge la mas probable
    @torch.no_grad()
    def act(self, state, epsilon=None, con_log_prob=False):
        state_tensor = torch.as_tensor(state, device=self.device).unsqueeze(0)
        distribution = self.policy_net.distribution(state_tensor)
        if epsilon == 0.0:
            return int(torch.argmax(distribution.probs, dim=1).item())
        action = distribution.sample()
        if con_log_prob:
            return int(action.item()), float(distribution.log_prob(action).item())
        return int(action.item())

    # pasos 2 y 3 del pseudocodigo
    def update(self, states, actions, rewards, next_states, terminated, fin, log_probs):
        states = torch.as_tensor(np.array(states), device=self.device)
        next_states = torch.as_tensor(np.array(next_states), device=self.device)
        actions = torch.as_tensor(np.array(actions), dtype=torch.int64, device=self.device)
        old_log_probs = torch.as_tensor(np.array(log_probs, dtype=np.float32), device=self.device)

        # 2. GAE: una sola vez y sin gradiente
        with torch.no_grad():
            values = torch.cat([self.value_net(states[i:i + 256]) for i in range(0, len(states), 256)]).cpu().numpy()
            next_values = torch.cat([self.value_net(next_states[i:i + 256]) for i in range(0, len(states), 256)]).cpu().numpy()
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
                self.update_actor(states[idx], actions[idx], old_log_probs[idx], advantages[idx])
                self.update_critic(states[idx], value_targets[idx])

    def update_actor(self, states, actions, old_log_probs, advantages):
        distribution, log_probabilities = self.policy_net(states, actions)
        if self.normalizar_ventaja:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        ratio = torch.exp(log_probabilities - old_log_probs)   # pi_nueva / pi_antigua
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        policy_loss = -torch.min(unclipped, clipped).mean() - self.entropy_coef * distribution.entropy().mean()
        self.optimizer.zero_grad()
        policy_loss.backward()
        self.optimizer.step()

    def update_critic(self, states, value_targets):
        value_loss = ((self.value_net(states) - value_targets) ** 2).mean()
        self.value_optimizer.zero_grad()
        value_loss.backward()
        self.value_optimizer.step()

    def guardar(self, archivo):
        torch.save({"actor": self.policy_net.state_dict(), "critico": self.value_net.state_dict()}, archivo)

    def cargar(self, archivo):
        datos = torch.load(archivo, map_location=self.device)
        self.policy_net.load_state_dict(datos["actor"])
        self.value_net.load_state_dict(datos["critico"])
