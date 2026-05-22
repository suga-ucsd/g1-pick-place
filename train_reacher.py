"""
train_reacher.py — Train a custom right-arm reacher with PPO.

Whole body frozen at default pose; only 7 right-arm joints are controlled.
Random cylinder targets in reachable workspace each episode.
Saves trained policy to my_reacher.onnx for use with grab pipeline.

Run:
    pip install gymnasium stable-baselines3 torch
    python train_reacher.py                       # train + save
    python train_reacher.py --eval my_reacher.zip # visual eval
"""

import argparse, json, os
from pathlib import Path

import numpy as np
import mujoco
import torch
import torch.nn as nn
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

SCRIPT_DIR = Path(__file__).resolve().parent

RIGHT_ARM_NAMES = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",   "right_elbow_joint",
    "right_wrist_roll_joint",     "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# Workspace box (pelvis frame) — sample targets here. Tuned to be reachable.
WORKSPACE_LO = np.array([0.20, -0.45, -0.25], dtype=np.float32)
WORKSPACE_HI = np.array([0.55,  0.05,  0.30], dtype=np.float32)

# ── Env ──────────────────────────────────────────────────────────────────────
class ReacherEnv(gym.Env):
    def __init__(self, max_steps=200):
        super().__init__()
        with open(SCRIPT_DIR / "model_config.json") as f:
            self.config = json.load(f)
        self.joint_names = self.config["joint_names"]
        self.model = mujoco.MjModel.from_xml_path(str(SCRIPT_DIR / "scene.xml"))
        self.model.opt.timestep = 0.005
        self.data  = mujoco.MjData(self.model)

        # Cache arm joint info
        self.arm_jids   = [self.model.joint(n).id for n in RIGHT_ARM_NAMES]
        self.arm_qadrs  = [self.model.jnt_qposadr[j] for j in self.arm_jids]
        self.arm_dofs   = [self.model.jnt_dofadr[j]  for j in self.arm_jids]
        self.arm_aids   = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                           for n in RIGHT_ARM_NAMES]
        self.palm_site  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")

        # Default pose for the whole body — held constant
        self.default_qpos = np.zeros(self.model.nq, dtype=np.float64)
        # Joint limits for arm (clamp actions)
        self.q_lo = np.array([self.model.jnt_range[j][0] for j in self.arm_jids], dtype=np.float32)
        self.q_hi = np.array([self.model.jnt_range[j][1] for j in self.arm_jids], dtype=np.float32)

        # Action: 7 normalized joint targets in [-1, 1] → mapped to joint range
        self.action_space      = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        # Obs: arm joint pos (7) + arm joint vel (7) + palm pos in pelvis (3) + target in pelvis (3)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(20,), dtype=np.float32)

        self.max_steps = max_steps
        self.target_pelvis = np.zeros(3, dtype=np.float32)
        self.steps         = 0

    def _reset_pose(self):
        mujoco.mj_resetData(self.model, self.data)
        # Stand at default pose
        self.data.qpos[0] = -0.6
        self.data.qpos[2] = 0.76
        self.data.qpos[3:7] = [1, 0, 0, 0]
        for name, val in self.config["default_joint_pos"].items():
            if name in self.joint_names:
                self.data.qpos[7 + self.joint_names.index(name)] = val
        mujoco.mj_forward(self.model, self.data)
        self.default_qpos = self.data.qpos.copy()

    def _palm_pelvis(self):
        palm_w = self.data.site_xpos[self.palm_site].copy()
        pos    = self.data.qpos[:3]
        q      = self.data.qpos[3:7]
        w, xyz = q[0], q[1:4]
        d = palm_w - pos
        t = np.cross(xyz, d) * 2
        return (d - w*t + np.cross(xyz, t)).astype(np.float32)

    def _get_obs(self):
        q   = np.array([self.data.qpos[a] for a in self.arm_qadrs], dtype=np.float32)
        qv  = np.array([self.data.qvel[d] for d in self.arm_dofs],  dtype=np.float32)
        palm = self._palm_pelvis()
        return np.concatenate([q, qv, palm, self.target_pelvis]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_pose()
        # Sample random target in the workspace
        self.target_pelvis = self.np_random.uniform(
            WORKSPACE_LO, WORKSPACE_HI).astype(np.float32)
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action):
        # Map normalized action [-1,1] → joint range
        action = np.clip(action, -1.0, 1.0)
        q_target = self.q_lo + 0.5 * (action + 1) * (self.q_hi - self.q_lo)

        # Drive ONLY the arm actuators; freeze everything else at default
        # by writing default qpos every step (whole body fixed)
        for i, aid in enumerate(self.arm_aids):
            if aid >= 0:
                self.data.ctrl[aid] = q_target[i]

        # Step physics 4 times (50 Hz control rate, 200 Hz physics)
        for _ in range(4):
            # Hold rest of body at default — pin non-arm dofs
            self._pin_non_arm()
            mujoco.mj_step(self.model, self.data)

        palm = self._palm_pelvis()
        dist = float(np.linalg.norm(palm - self.target_pelvis))

        # Reward: dense distance + bonus for being close
        reward = -dist
        if dist < 0.05:
            reward += 1.0
        if dist < 0.02:
            reward += 5.0

        self.steps += 1
        terminated = dist < 0.02
        truncated  = self.steps >= self.max_steps

        return self._get_obs(), reward, terminated, truncated, {"dist": dist}

    def _pin_non_arm(self):
        """Force whole body except right arm to default qpos / zero qvel."""
        arm_qadrs_set = set(self.arm_qadrs)
        for i in range(self.model.nq):
            if i not in arm_qadrs_set and i >= 7:   # don't pin freejoint base, just joints
                self.data.qpos[i] = self.default_qpos[i]
        # Pelvis stays at default too
        self.data.qpos[:7] = self.default_qpos[:7]
        # Zero non-arm velocities
        arm_dof_set = set(self.arm_dofs)
        for i in range(self.model.nv):
            if i not in arm_dof_set:
                self.data.qvel[i] = 0.0


# ── ONNX export ──────────────────────────────────────────────────────────────
class ActorOnly(nn.Module):
    """Wrap SB3 PPO policy to expose only the actor's mean for ONNX export."""
    def __init__(self, sb3_policy):
        super().__init__()
        self.policy = sb3_policy

    def forward(self, obs):
        # SB3 PPO: features → mlp → action_net (mean)
        features = self.policy.extract_features(obs)
        latent_pi = self.policy.mlp_extractor.forward_actor(features)
        return self.policy.action_net(latent_pi)

def export_onnx(model, path):
    model.policy.set_training_mode(False)
    actor = ActorOnly(model.policy).cpu()
    dummy = torch.zeros(1, model.observation_space.shape[0])
    torch.onnx.export(
        actor, dummy, path,
        input_names=["observation"], output_names=["action"],
        dynamic_axes={"observation": {0: "batch"}, "action": {0: "batch"}},
        opset_version=14,
    )
    print(f"[ONNX] saved → {path}")

# ── Main ─────────────────────────────────────────────────────────────────────
def make_env():
    return ReacherEnv()

def train(total_steps=500_000, n_envs=8, save="my_reacher"):
    vec_env = SubprocVecEnv([make_env for _ in range(n_envs)])
    model   = PPO("MlpPolicy", vec_env, verbose=1,
                  n_steps=2048, batch_size=256, learning_rate=3e-4,
                  policy_kwargs=dict(net_arch=[128, 128]))
    model.learn(total_timesteps=total_steps, progress_bar=True)
    model.save(save + ".zip")
    print(f"[SB3] saved → {save}.zip")
    export_onnx(model, save + ".onnx")
    vec_env.close()

def evaluate(zip_path, episodes=5):
    """Visual eval — needs glfw display."""
    import mujoco.viewer, time
    model = PPO.load(zip_path)
    env   = ReacherEnv(max_steps=400)
    obs, _ = env.reset()

    with mujoco.viewer.launch_passive(env.model, env.data) as v:
        for ep in range(episodes):
            obs, _ = env.reset()
            done = False
            ep_ret = 0
            while not done and v.is_running():
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(action)
                ep_ret += r
                v.sync()
                time.sleep(0.02)
                done = term or trunc
            print(f"ep{ep}: return={ep_ret:.2f} final_dist={info['dist']:.3f}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps",  type=int, default=500_000, help="total env steps")
    p.add_argument("--envs",   type=int, default=8,        help="parallel envs")
    p.add_argument("--save",   type=str, default="my_reacher")
    p.add_argument("--eval",   type=str, default=None,     help="path to .zip to evaluate")
    args = p.parse_args()

    if args.eval:
        evaluate(args.eval)
    else:
        train(args.steps, args.envs, args.save)
