"""
cartpole_dqn.py — DQN agent for CartPole-v1.
Implements experience replay, epsilon-greedy exploration, and a target network.
Usually solves it (200 reward) in ~150-250 episodes.
"""

import random
import os
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym


# hyperparameters — tuned empirically for CartPole
GAMMA = 0.99           # discount factor
LR = 1e-3              # learning rate
BATCH_SIZE = 64        # minibatch size from replay buffer
BUFFER_SIZE = 10_000   # replay buffer capacity
MIN_BUFFER = 1_000     # don't start training until buffer has this many samples
TARGET_UPDATE_FREQ = 10  # sync target network every N episodes
EPS_START = 1.0        # initial epsilon
EPS_END = 0.01         # minimum epsilon
EPS_DECAY = 0.995      # epsilon decay per episode
SOLVE_REWARD = 195.0   # CartPole-v1 is "solved" at 195 avg over 100 episodes
MAX_EPISODES = 500


@dataclass
class Transition:
    """One step of environment interaction."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """
    Fixed-size circular buffer for experience replay.
    Stores (s, a, r, s', done) transitions and samples random minibatches.
    Without this, training is unstable because consecutive samples are highly correlated.
    """

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, transition: Transition):
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):
    """
    Simple MLP that maps states to Q-values for each action.
    CartPole state: [cart_pos, cart_vel, pole_angle, pole_angular_vel]
    CartPole actions: 0 = push left, 1 = push right
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent:
    """
    DQN agent. Maintains an online network (trained every step)
    and a target network (updated periodically) to stabilize training.

    The target network avoids the "moving target" problem — if we update
    Q(s,a) toward Q(s',a') using the same network, we're chasing a
    constantly changing target which causes oscillations.
    """

    def __init__(self, state_dim: int, action_dim: int):
        self.action_dim = action_dim
        self.epsilon = EPS_START
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # online network (trained) and target network (lagged copy)
        self.online_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()  # target net never needs gradients

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=LR)
        self.buffer = ReplayBuffer(BUFFER_SIZE)
        self.step_count = 0

    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.online_net(state_t)
            return int(q_values.argmax().item())

    def store(self, transition: Transition):
        self.buffer.push(transition)

    def train_step(self) -> float:
        """
        Sample a minibatch from the replay buffer and do one gradient step.

        Loss = MSE(Q(s,a), r + gamma * max_a' Q_target(s', a'))
        The second term is the Bellman target — what we want Q(s,a) to be.
        We detach it so gradients don't flow through the target network.
        """
        if len(self.buffer) < MIN_BUFFER:
            return 0.0

        batch = self.buffer.sample(BATCH_SIZE)

        states = torch.FloatTensor([t.state for t in batch]).to(self.device)
        actions = torch.LongTensor([t.action for t in batch]).to(self.device)
        rewards = torch.FloatTensor([t.reward for t in batch]).to(self.device)
        next_states = torch.FloatTensor([t.next_state for t in batch]).to(self.device)
        dones = torch.FloatTensor([float(t.done) for t in batch]).to(self.device)

        # current Q-values for the actions we took
        current_q = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # target Q-values using target network
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + GAMMA * next_q * (1 - dones)

        loss = nn.MSELoss()(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # gradient clipping — prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    def sync_target(self):
        """Copy online network weights to target network."""
        self.target_net.load_state_dict(self.online_net.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(EPS_END, self.epsilon * EPS_DECAY)


def train():
    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(state_dim, action_dim)
    reward_history = deque(maxlen=100)

    print(f"Training DQN on CartPole-v1 | device: {agent.device}")
    print(f"{'Episode':>8} {'Reward':>8} {'Avg100':>8} {'Epsilon':>8} {'Loss':>10}")
    print("-" * 50)

    for episode in range(1, MAX_EPISODES + 1):
        state, _ = env.reset()
        total_reward = 0
        total_loss = 0
        steps = 0

        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store(Transition(state, action, float(reward), next_state, done))
            loss = agent.train_step()

            state = next_state
            total_reward += reward
            total_loss += loss
            steps += 1

            if done:
                break

        agent.decay_epsilon()
        reward_history.append(total_reward)
        avg_reward = np.mean(reward_history)

        if episode % target_update := TARGET_UPDATE_FREQ == 0:
            agent.sync_target()

        # sync target network
        if episode % TARGET_UPDATE_FREQ == 0:
            agent.sync_target()

        if episode % 10 == 0:
            avg_loss = total_loss / max(steps, 1)
            print(f"{episode:>8} {total_reward:>8.0f} {avg_reward:>8.1f} {agent.epsilon:>8.3f} {avg_loss:>10.4f}")

        if avg_reward >= SOLVE_REWARD and len(reward_history) == 100:
            print(f"\nsolved in {episode} episodes! avg reward: {avg_reward:.1f}")
            break

    env.close()
    return agent


if __name__ == "__main__":
    train()
