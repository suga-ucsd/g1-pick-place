"""
crouch.py — Just the croucher. Robot crouches autonomously. Space to reset.

Croucher obs is 101D = walker's 99D + 2 extra: [height_offset, height_vel]
The height_offset tells the policy how far to crouch (negative = lower).
"""

import json, time
from pathlib import Path
import mujoco, mujoco.viewer, numpy as np, onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent

with open(SCRIPT_DIR / "model_config.json") as f:
    config = json.load(f)
joint_names = config["joint_names"]

model = mujoco.MjModel.from_xml_path(str(SCRIPT_DIR / "scene.xml"))
model.opt.timestep = 0.005
data  = mujoco.MjData(model)

for i, name in enumerate(joint_names):
    dof = 6 + i
    if   "hip_roll" in name or "knee" in name:                              model.dof_armature[dof] = 0.02510192
    elif "hip_pitch" in name or "hip_yaw" in name or "waist_yaw" in name:  model.dof_armature[dof] = 0.01017752
    elif "ankle" in name or "waist_pitch" in name or "waist_roll" in name: model.dof_armature[dof] = 0.00721945
    elif "wrist_pitch" in name or "wrist_yaw" in name:                     model.dof_armature[dof] = 0.00425000
    else:                                                                    model.dof_armature[dof] = 0.00360972

default_pos   = np.zeros(len(joint_names), dtype=np.float32)
action_scales = np.array([config["action_scales"][n] for n in joint_names], dtype=np.float32)
for name, val in config["default_joint_pos"].items():
    if name in joint_names:
        default_pos[joint_names.index(name)] = val

actuator_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in joint_names]

sess        = ort.InferenceSession(str(SCRIPT_DIR / "croucher.onnx"), providers=["CPUExecutionProvider"])
input_name  = sess.get_inputs()[0].name
output_name = sess.get_outputs()[0].name

# ── How much to crouch — negative = lower, 0 = standing ─────────────────────
# TUNE: try -0.2 for a gentle crouch, -0.4 for deep crouch
HEIGHT_OFFSET = -0.3
HEIGHT_VEL    =  0.0   # rate of height change (usually 0 for a held crouch)

WALKER_HEIGHT = 0.80   # nominal standing pelvis height

def reset():
    mujoco.mj_resetData(model, data)
    data.qpos[0] = -0.6
    data.qpos[2] = 0.76
    data.qpos[3:7] = [1, 0, 0, 0]
    for name, val in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7 + joint_names.index(name)] = val
    mujoco.mj_forward(model, data)
    last_action[:] = 0

last_action = np.zeros(len(joint_names), dtype=np.float32)
do_reset    = [False]

def on_key(key):
    if key == 32:
        do_reset[0] = True

reset()

step_count, sim_time = 0, 0.0

with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as v:
    t0 = time.time()
    while v.is_running():
        if do_reset[0]:
            reset()
            do_reset[0] = False

        wall = time.time() - t0
        if wall - sim_time > 0.05:
            sim_time = wall - 0.05

        while sim_time < wall:
            if step_count % 4 == 0:
                quat = data.qpos[3:7]
                w, xyz = quat[0], quat[1:4]
                def rot(v):
                    t = np.cross(xyz, v) * 2
                    return v - w * t + np.cross(xyz, t)

                obs = np.concatenate([
                    rot(data.qvel[:3]),                  # lin vel      (3)
                    data.qvel[3:6],                      # ang vel      (3)
                    rot(np.array([0., 0., -1.])),         # gravity      (3)
                    np.array([data.qpos[7+i] - default_pos[i] for i in range(len(joint_names))]),  # joint pos (29)
                    np.array([data.qvel[6+i]               for i in range(len(joint_names))]),     # joint vel (29)
                    last_action,                         # last action  (29)
                    [0.0, 0.0, 0.0],                     # walk cmd     (3)
                    [HEIGHT_OFFSET, HEIGHT_VEL],         # crouch cmd   (2) → total 101
                ]).astype(np.float32)

                action      = np.clip(sess.run([output_name], {input_name: obs[None]})[0][0], -1, 1)
                last_action[:] = action
                target      = default_pos + action * action_scales
                for i, aid in enumerate(actuator_ids):
                    if aid >= 0:
                        data.ctrl[aid] = target[i]

            mujoco.mj_step(model, data)
            step_count += 1
            sim_time   += model.opt.timestep

        v.sync()
