import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import os
import pickle
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder

class QNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, output_dim) 

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class DQNProviderAgent:
    def __init__(self, provider_id, state_dim, action_dim):
        self.provider_id = provider_id
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        self.lr = 0.001
        self.gamma = 0.90 
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        self.batch_size = 32
        self.memory = deque(maxlen=2000)

        self.model_dir = Path(__file__).parent / 'provider_models' / f'provider_{provider_id}'
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.model_dir / 'dqn_model.pth'

        self.q_network = QNetwork(state_dim, action_dim)
        self.target_network = QNetwork(state_dim, action_dim)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.lr)
        
        self.load_model()
        self.update_target()

    def update_target(self):
        self.target_network.load_state_dict(self.q_network.state_dict())

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()

    def replay(self):
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)
        
        states = torch.FloatTensor(np.array([i[0] for i in batch]))
        actions = torch.LongTensor([i[1] for i in batch])
        rewards = torch.FloatTensor([i[2] for i in batch])
        next_states = torch.FloatTensor(np.array([i[3] for i in batch]))
        dones = torch.FloatTensor([i[4] for i in batch])

        curr_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        next_q = self.target_network(next_states).max(1)[0]
        expected_q = rewards + (self.gamma * next_q * (1 - dones))

        loss = nn.MSELoss()(curr_q, expected_q.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save_model(self):
        torch.save(self.q_network.state_dict(), self.model_path)

    def load_model(self):
        if self.model_path.exists():
            try:
                self.q_network.load_state_dict(torch.load(self.model_path))
                self.q_network.eval()
            except:
                pass