# DQN (Tema 7): red Q, memoria de repeticion y red objetivo
# con double=True es Double DQN (solo cambia el calculo del objetivo)

import math
import numpy as np
import torch
import torch.nn as nn


# red Q: entra la pila de 4 imagenes (4x84x84), sale un Q por accion
class RedQ(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),   # 32 filtros 8x8, paso 4
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),  # 64 filtros 4x4, paso 2
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),  # 64 filtros 3x3, paso 1
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),  # densa de 512
            nn.ReLU(),
            nn.Linear(512, n_actions),   # salida sin activacion (son Q-valores)
        )

    def forward(self, x):
        x = x.float() / 255  # pixeles de 0-255 a 0-1
        return self.capas(x)


# memoria de repeticion: vectores reservados y un puntero
# del estado siguiente solo guardo la imagen nueva (las otras 3 ya estan en el estado) para gastar menos RAM
class ReplayBuffer:
    def __init__(self, capacity, device):
        self.capacity = capacity
        self.device = device
        self.states = np.zeros((capacity, 4, 84, 84), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.new_frames = np.zeros((capacity, 84, 84), dtype=np.uint8)  # solo la imagen nueva
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0

    def store(self, state, action, reward, next_state, done):
        p = self.position
        self.states[p] = state
        self.actions[p] = action
        self.rewards[p] = reward
        self.new_frames[p] = next_state[-1]  # la ultima imagen es la nueva
        self.dones[p] = float(done)
        # avanzar el puntero; al final vuelve a 0
        self.position = (p + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indices = np.random.randint(0, self.size, size=batch_size)
        # estado siguiente = las 3 ultimas del estado + la imagen nueva
        next_states = np.concatenate([self.states[indices, 1:],
                                      self.new_frames[indices][:, None]], axis=1)
        return (torch.as_tensor(self.states[indices], device=self.device),
                torch.as_tensor(self.actions[indices], device=self.device),
                torch.as_tensor(self.rewards[indices], device=self.device),
                torch.as_tensor(next_states, device=self.device),
                torch.as_tensor(self.dones[indices], device=self.device))

    def __len__(self):
        return self.size


class AgenteDQN:
    def __init__(self, n_actions, params, device):
        self.n_actions = n_actions
        self.device = device
        self.gamma = params["gamma"]
        self.batch_size = params["batch_size"]
        self.learning_starts = params["learning_starts"]
        self.target_update_freq = params["target_update_freq"]  # C
        self.epsilon_start = params["epsilon_start"]
        self.epsilon_end = params["epsilon_end"]
        self.epsilon_decay_steps = params["epsilon_decay_steps"]
        self.double = params.get("double", False)  # True = Double DQN

        # red principal y red objetivo (empiezan iguales)
        self.q_net = RedQ(n_actions).to(device)
        self.target_net = RedQ(n_actions).to(device)
        self.sync_target_network()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=params["lr"])
        self.loss_function = nn.SmoothL1Loss()  # perdida de Huber
        self.buffer = ReplayBuffer(params["buffer_capacity"], device)

    # epsilon baja de forma exponencial con los pasos
    def epsilon(self, step):
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            math.exp(-step / self.epsilon_decay_steps)

    # epsilon-greedy: explorar o explotar
    @torch.no_grad()
    def act(self, state, epsilon=0.0):
        if np.random.rand() < epsilon:
            return int(np.random.randint(self.n_actions))  # al azar
        state_tensor = torch.as_tensor(state, device=self.device).unsqueeze(0)  # añado la dimension del lote
        q_values = self.q_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())  # la de mayor Q

    # un paso de aprendizaje (pasos d) a g) del algoritmo)
    def update(self):
        if len(self.buffer) < self.learning_starts:
            return None  # aun no hay datos suficientes
        # d) sacar un minilote de la memoria
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        # e) el objetivo, con la red objetivo
        with torch.no_grad():
            if self.double:
                # Double DQN: la principal elige la accion y la objetivo dice cuanto vale
                mejor_accion = self.q_net(next_states).argmax(dim=1)
                next_q = self.target_net(next_states).gather(1, mejor_accion.unsqueeze(1)).squeeze(1)
            else:
                # DQN normal: la objetivo elige y valora (el max)
                next_q = self.target_net(next_states).max(dim=1)[0]
            targets = rewards + self.gamma * next_q * (1 - dones)
        # e) la prediccion, con la red principal (solo la accion que se hizo)
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        # f) la perdida
        loss = self.loss_function(q_values, targets)
        # g) descenso de gradiente
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_value_(self.q_net.parameters(), 100)
        self.optimizer.step()
        return loss.item()

    # h) copiar la red principal en la objetivo
    def sync_target_network(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

    def guardar(self, archivo):
        torch.save(self.q_net.state_dict(), archivo)

    def cargar(self, archivo):
        self.q_net.load_state_dict(torch.load(archivo, map_location=self.device))
        self.sync_target_network()
