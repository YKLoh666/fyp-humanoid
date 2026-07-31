import torch
import torch.nn as nn
from torch.distributions.normal import Normal
import gymnasium as gym
import numpy as np
import mani_skill.envs
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

# --- 1. Policy Network (Must match training architecture) ---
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

    def get_action(self, x, deterministic=True):
        mean = self.actor_mean(x)
        if deterministic:
            return mean
        action_std = torch.exp(self.actor_logstd.expand_as(mean))
        probs = Normal(mean, action_std)
        return probs.sample()

# --- 2. Evaluation Setup ---
def evaluate_model(
    model_path="g1_transport_ppo_gpu.pt",
    env_id="UnitreeG1TransportBox-v1",
    num_envs=16,
    num_episodes=100,
    device="cuda"
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    # Initialize parallel GPU evaluation environment
    env = gym.make(
        env_id,
        num_envs=num_envs,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        render_mode=None
    )
    env = ManiSkillVectorEnv(env)

    obs_dim = env.single_observation_space.shape[0]
    act_dim = env.single_action_space.shape[0]

    # Load agent
    agent = Agent(obs_dim, act_dim).to(device)
    agent.load_state_dict(torch.load(model_path, map_location=device))
    agent.eval()

    print(f"Evaluating {model_path} across {num_episodes} episodes using {num_envs} GPU envs...")

    completed_episodes = 0
    episode_rewards = []

    # Track per-environment accumulated rewards
    current_rewards = torch.zeros(num_envs, device=device)

    obs, _ = env.reset()
    obs = torch.as_tensor(obs, device=device, dtype=torch.float32)

    with torch.no_grad():
        while completed_episodes < num_episodes:
            # Deterministic action selection for evaluation
            action = agent.get_action(obs, deterministic=True)

            obs, reward, terminations, truncations, infos = env.step(action)
            obs = torch.as_tensor(obs, device=device, dtype=torch.float32)

            current_rewards += reward.view(-1)
            dones = (terminations | truncations).view(-1)

            # Check for finished episodes
            for idx, done in enumerate(dones):
                if done and completed_episodes < num_episodes:
                    completed_episodes += 1
                    episode_rewards.append(current_rewards[idx].item())
                    current_rewards[idx] = 0.0

    env.close()

    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)

    print("\n" + "=" * 40)
    print(f"Evaluation Complete!")
    print(f"Total Episodes : {completed_episodes}")
    print(f"Mean Reward    : {mean_reward:.2f} +/- {std_reward:.2f}")
    print("=" * 40)

if __name__ == "__main__":
    evaluate_model()