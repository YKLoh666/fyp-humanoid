import torch
import torch.nn as nn
from torch.distributions.normal import Normal
import gymnasium as gym
import numpy as np
import imageio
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

# --- 2. Demo & Video Generation ---
def run_demo(
    model_path="g1_transport_ppo_gpu.pt",
    env_id="UnitreeG1TransportBox-v1",
    output_video_path="g1_transport_demo.mp4",
    max_steps=500,
    device="cuda"
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    # Setup single rendering environment on GPU
    env = gym.make(
        env_id,
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        render_mode="rgb_array"
    )
    env = ManiSkillVectorEnv(env)

    obs_dim = env.single_observation_space.shape[0]
    act_dim = env.single_action_space.shape[0]

    # Load agent
    agent = Agent(obs_dim, act_dim).to(device)
    agent.load_state_dict(torch.load(model_path, map_location=device))
    agent.eval()

    obs, _ = env.reset()
    obs = torch.as_tensor(obs, device=device, dtype=torch.float32)

    frames = []
    print("Running demo episode and recording frames...")

    with torch.no_grad():
        for step in range(max_steps):
            # Predict action
            action = agent.get_action(obs, deterministic=True)
            obs, reward, terminations, truncations, infos = env.step(action)
            obs = torch.as_tensor(obs, device=device, dtype=torch.float32)

            # Capture frame
            frame = env.render()
            
            # Convert GPU Tensor to CPU NumPy image array
            if hasattr(frame, "cpu"):
                frame = frame.cpu().numpy()
            frame = np.asarray(frame)

            # Squeeze extra dimensions if environment returns batched images (1, H, W, C) -> (H, W, C)
            if frame.ndim == 4:
                frame = frame[0]

            frames.append(frame)

            done = (terminations | truncations).item()
            if done:
                print(f"Episode finished early at step {step + 1}")
                break

    env.close()

    # Save to MP4 video
    print(f"Saving recorded video to {output_video_path}...")
    imageio.mimsave(output_video_path, frames, fps=30)
    print("Done! Video saved successfully.")

if __name__ == "__main__":
    run_demo()