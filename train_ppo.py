import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal

import mani_skill.envs
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

# --- 1. Hyperparameters ---
ENV_ID = "UnitreeG1TransportBox-v1"
NUM_ENVS = 512           # Number of parallel GPU environments
NUM_STEPS = 100           # Steps per environment per PPO rollout phase
TOTAL_TIMESTEPS = 10_000_000
LR = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
UPDATE_EPOCHS = 8
NUM_MINIBATCHES = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. Environment Setup (Native GPU Vectorization) ---
# num_envs is passed directly to gym.make in ManiSkill 3 for GPU parallelism
env = gym.make(
    ENV_ID,
    num_envs=NUM_ENVS,
    obs_mode="state",
    control_mode="pd_joint_delta_pos",
    render_mode=None,
)
# Wrap with ManiSkill GPU Vector wrapper
env = ManiSkillVectorEnv(env)

obs_dim = env.single_observation_space.shape[0]
act_dim = env.single_action_space.shape[0]

# --- 3. Actor-Critic Policy Network ---
class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.actor_mean = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, act_dim),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        mean = self.actor_mean(x)
        action_std = torch.exp(self.actor_logstd.expand_as(mean))
        probs = Normal(mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(-1), probs.entropy().sum(-1), self.critic(x)

agent = Agent(obs_dim, act_dim).to(DEVICE)
optimizer = optim.Adam(agent.parameters(), lr=LR, eps=1e-5)

# --- 4. Rollout Storage (Kept entirely on GPU) ---
obs = torch.zeros((NUM_STEPS, NUM_ENVS, obs_dim), device=DEVICE)
actions = torch.zeros((NUM_STEPS, NUM_ENVS, act_dim), device=DEVICE)
logprobs = torch.zeros((NUM_STEPS, NUM_ENVS), device=DEVICE)
rewards = torch.zeros((NUM_STEPS, NUM_ENVS), device=DEVICE)
dones = torch.zeros((NUM_STEPS, NUM_ENVS), device=DEVICE)
values = torch.zeros((NUM_STEPS, NUM_ENVS), device=DEVICE)

# --- 5. Training Loop ---
global_step = 0
next_obs, _ = env.reset()
next_obs = torch.as_tensor(next_obs, device=DEVICE, dtype=torch.float32)
next_done = torch.zeros(NUM_ENVS, device=DEVICE)

batch_size = NUM_ENVS * NUM_STEPS
minibatch_size = batch_size // NUM_MINIBATCHES
num_updates = TOTAL_TIMESTEPS // batch_size

print(f"Starting GPU parallel training on {NUM_ENVS} environments...")

for update in range(1, num_updates + 1):
    # --- Rollout Phase ---
    for step in range(NUM_STEPS):
        global_step += NUM_ENVS
        obs[step] = next_obs
        dones[step] = next_done

        with torch.no_grad():
            action, logprob, _, value = agent.get_action_and_value(next_obs)
            values[step] = value.flatten()
        
        actions[step] = action
        logprobs[step] = logprob

        # Step the parallel GPU environment directly with CUDA tensors
        next_obs, reward, terminations, truncations, infos = env.step(action)
        next_done = (terminations | truncations).to(torch.float32)
        rewards[step] = reward.view(-1)
        next_obs = torch.as_tensor(next_obs, device=DEVICE, dtype=torch.float32)

    # --- Compute Advantage (GAE) ---
    with torch.no_grad():
        next_value = agent.get_value(next_obs).reshape(-1)
        advantages = torch.zeros_like(rewards, device=DEVICE)
        lastgaelam = 0
        for t in reversed(range(NUM_STEPS)):
            if t == NUM_STEPS - 1:
                nextnonterminal = 1.0 - next_done
                nextvalues = next_value
            else:
                nextnonterminal = 1.0 - dones[t + 1]
                nextvalues = values[t + 1]
            delta = rewards[t] + GAMMA * nextvalues * nextnonterminal - values[t]
            advantages[t] = lastgaelam = delta + GAMMA * GAE_LAMBDA * nextnonterminal * lastgaelam
        returns = advantages + values

    # Flatten rollouts for mini-batch SGD
    b_obs = obs.reshape(-1, obs_dim)
    b_logprobs = logprobs.reshape(-1)
    b_actions = actions.reshape(-1, act_dim)
    b_advantages = advantages.reshape(-1)
    b_returns = returns.reshape(-1)
    b_values = values.reshape(-1)

    # --- PPO Optimization Epochs ---
    b_inds = torch.randperm(batch_size, device=DEVICE)
    for epoch in range(UPDATE_EPOCHS):
        for start in range(0, batch_size, minibatch_size):
            end = start + minibatch_size
            mb_inds = b_inds[start:end]

            _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                b_obs[mb_inds], b_actions[mb_inds]
            )
            logratio = newlogprob - b_logprobs[mb_inds]
            ratio = logratio.exp()

            mb_advantages = b_advantages[mb_inds]
            mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

            # Policy Loss
            pg_loss1 = -mb_advantages * ratio
            pg_loss2 = -mb_advantages * torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            # Value Loss
            v_loss = 0.5 * ((newvalue.flatten() - b_returns[mb_inds]) ** 2).mean()

            loss = pg_loss + 0.5 * v_loss - 0.0 * entropy.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            optimizer.step()

    if update % 10 == 0:
        print(f"Update {update}/{num_updates} | Global Step: {global_step} | Mean Reward: {rewards.mean().item():.2f}")

torch.save(agent.state_dict(), "g1_transport_ppo_gpu.pt")
print("Training Complete!")