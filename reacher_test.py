#!/usr/bin/env python3
"""
reacher_test.py — Test right_reacher.onnx on random targets

- Spawns robot
- Samples reachable targets in front of robot
- Converts target → pelvis frame
- Runs reacher ONNX
- Applies PD control
"""

import json, time
from pathlib import Path
import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent

# -----------------------------
# ONNX wrapper
# -----------------------------
class ONNXPolicy:
    def __init__(self, path):
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.iname = self.sess.get_inputs()[0].name
        self.oname = self.sess.get_outputs()[0].name

    def __call__(self, obs):
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
        return self.sess.run([self.oname], {self.iname: obs.astype(np.float32)})[0][0]


# -----------------------------
# Load model
# -----------------------------
with open(SCRIPT_DIR / "model_config.json") as f:
    config = json.load(f)

joint_names = config["joint_names"]

model = mujoco.MjModel.from_xml_path(str(SCRIPT_DIR / "scene.xml"))
data  = mujoco.MjData(model)
model.opt.timestep = 0.005

# -----------------------------
# Spawn robot
# -----------------------------
def reset():
    mujoco.mj_resetData(model, data)

    data.qpos[0] = -0.6
    data.qpos[2] = 0.76
    data.qpos[3:7] = [1,0,0,0]

    for name, val in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7 + joint_names.index(name)] = val

    mujoco.mj_forward(model, data)

reset()

# -----------------------------
# Load reacher
# -----------------------------
policy = ONNXPolicy(str(SCRIPT_DIR / "right_reacher.onnx"))

# -----------------------------
# Joint mapping
# -----------------------------
arm_names = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

arm_idx = [joint_names.index(n) for n in arm_names]

joint_qpos = {n: 7 + i for i,n in enumerate(joint_names)}
joint_qvel = {n: 6 + i for i,n in enumerate(joint_names)}

# PD gains (reuse your controller logic)
KP = 80
KD = 5

# Palm site
PALM = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")

# -----------------------------
# Helpers
# -----------------------------
def quat_inv_apply(q, v):
    w, xyz = q[0], q[1:]
    t = np.cross(xyz, v) * 2
    return v - w*t + np.cross(xyz, t)

def get_pelvis_frame():
    pos = data.qpos[:3].copy()
    quat = data.qpos[3:7].copy()
    return pos, quat

def palm_pos_pelvis():
    p = data.site_xpos[PALM].copy()
    pos, quat = get_pelvis_frame()
    return quat_inv_apply(quat, p - pos)

def projected_gravity():
    _, quat = get_pelvis_frame()
    return quat_inv_apply(quat, np.array([0,0,-1]))

def joint_pos():
    out = []
    for n in arm_names:
        out.append(data.qpos[joint_qpos[n]])
    return np.array(out, dtype=np.float32)

def joint_vel():
    out = []
    for n in arm_names:
        out.append(data.qvel[joint_qvel[n]])
    return np.array(out, dtype=np.float32)

# -----------------------------
# Target sampling
# -----------------------------
def sample_target():
    # reachable region in FRONT of robot
    return np.array([
        np.random.uniform(0.25, 0.5),   # forward
        np.random.uniform(-0.3, 0.1),   # side
        np.random.uniform(0.0, 0.4)     # height
    ])

# -----------------------------
# Cylinder visualization
# -----------------------------
red_id = model.joint("red_block_joint").id
red_qadr = model.jnt_qposadr[red_id]

def set_target_world(pos):
    data.qpos[red_qadr:red_qadr+3] = pos
    data.qpos[red_qadr+3:red_qadr+7] = [1,0,0,0]

# -----------------------------
# Main loop
# -----------------------------
target_world = np.zeros(3)
target_local = np.zeros(3)

last_action = np.zeros(7, dtype=np.float32)

def new_target():
    global target_world, target_local
    target_local = sample_target()

    pos, quat = get_pelvis_frame()
    # convert to world for visualization
    target_world = pos + quat_inv_apply([quat[0], -quat[1], -quat[2], -quat[3]], target_local)

    set_target_world(target_world)
    print("New target:", target_local)

new_target()

step = 0

with mujoco.viewer.launch_passive(model, data) as v:
    while v.is_running():

        # build observation
        obs = np.concatenate([
            target_local,
            np.zeros(3),                     # orientation unused
            palm_pos_pelvis(),
            np.zeros(3),
            joint_pos(),
            joint_vel(),
            last_action,
            projected_gravity()
        ]).astype(np.float32)

        action = policy(obs)
        last_action = action.copy()

        # convert to joint targets
        target = action  # assuming already scaled (adjust if needed)

        # PD control
        for i, j in enumerate(arm_idx):
            q = data.qpos[7 + j]
            qd = data.qvel[6 + j]
            tau = KP*(target[i] - q) - KD*qd
            data.ctrl[j] = tau

        mujoco.mj_step(model, data)

        # check success
        if step % 200 == 0:
            palm = data.site_xpos[PALM]
            dist = np.linalg.norm(palm - target_world)
            print("dist:", dist)

            if dist < 0.05:
                new_target()

        step += 1
        v.sync()
