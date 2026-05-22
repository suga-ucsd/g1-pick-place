"""
reach.py — Just the right reacher. Arm reaches to a fixed target. Space to reset.

Reacher obs is 36D (from run.py):
  reach_target        (3)  — target position in pelvis frame
  reach_orientation   (3)  — target orientation (roll/pitch/yaw), zeros = don't care
  palm_pos_in_pelvis  (3)  — current palm position in pelvis frame
  palm_ori_in_pelvis  (3)  — current palm orientation in pelvis frame
  arm_joint_pos       (7)  — right arm joint positions (relative to default)
  arm_joint_vel       (7)  — right arm joint velocities
  last_arm_action     (7)  — last action output
  projected_gravity   (3)  — gravity vector in body frame
                            total: 36

The reacher only controls the 7 right arm joints.
Legs are held at default pose (robot stands still).

TUNE: REACH_TARGET is in pelvis frame — (forward, left, up).
  Positive x = in front of robot
  Negative y = to the robot's right
  Negative z = below pelvis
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

# Right arm joints and their scales/defaults (from run.py _build_reacher_mappings)
rc = config.get("right_reacher", {})
right_arm_joint_names = rc.get("arm_joint_names", [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",   "right_elbow_joint",
    "right_wrist_roll_joint",     "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
])
right_arm_indices = [joint_names.index(n) for n in right_arm_joint_names if n in joint_names]

arm_scales_cfg = rc.get("arm_action_scales", {})
arm_action_scales = np.array([
    arm_scales_cfg.get(n, action_scales[joint_names.index(n)])
    for n in right_arm_joint_names
], dtype=np.float32)

arm_defaults_cfg = rc.get("arm_default_pos", {})
arm_default_pos = np.array([
    arm_defaults_cfg.get(n, default_pos[joint_names.index(n)])
    for n in right_arm_joint_names
], dtype=np.float32)

# Palm site for reading current hand position/orientation
palm_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")

sess        = ort.InferenceSession(str(SCRIPT_DIR / "right_reacher.onnx"), providers=["CPUExecutionProvider"])
input_name  = sess.get_inputs()[0].name
output_name = sess.get_outputs()[0].name

# ── Reach target in pelvis frame (forward, left, up) ─────────────────────────
# TUNE: adjust these to point at whatever you want to reach
REACH_TARGET = np.array([0.4, -0.2, -0.3], dtype=np.float32)  # in front, slightly right, below pelvis
REACH_ORI    = np.zeros(3, dtype=np.float32)                   # don't care about orientation

# Smoothing — prevents jerky arm motion (matches run.py arm_max_delta)
ARM_MAX_DELTA = 0.012

def get_palm_pos_in_pelvis():
    palm_world = data.site_xpos[palm_site_id].copy()
    pos  = data.qpos[:3]
    quat = data.qpos[3:7]
    w, xyz = quat[0], quat[1:4]
    delta = palm_world - pos
    t = np.cross(xyz, delta) * 2
    return delta - w * t + np.cross(xyz, t)

def get_palm_ori_in_pelvis():
    mat    = data.site_xmat[palm_site_id].reshape(3, 3)
    palm_q = np.zeros(4)
    mujoco.mju_mat2Quat(palm_q, mat.flatten())
    pq     = data.qpos[3:7]
    pinv   = np.array([pq[0], -pq[1], -pq[2], -pq[3]])
    w1,x1,y1,z1 = pinv
    w2,x2,y2,z2 = palm_q
    rel = np.array([
        w1*w2-x1*x2-y1*y2-z1*z2,
        w1*x2+x1*w2+y1*z2-z1*y2,
        w1*y2-x1*z2+y1*w2+z1*x2,
        w1*z2+x1*y2-y1*x2+z1*w2,
    ])
    w,x,y,z = rel
    return np.array([
        np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
        np.arcsin(np.clip(2*(w*y-z*x), -1, 1)),
        np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)),
    ], dtype=np.float32)

def get_arm_joint_pos():
    return np.array([
        data.qpos[7 + joint_names.index(n)] - arm_default_pos[i]
        for i, n in enumerate(right_arm_joint_names)
    ], dtype=np.float32)

def get_arm_joint_vel():
    return np.array([
        data.qvel[6 + joint_names.index(n)]
        for n in right_arm_joint_names
    ], dtype=np.float32)

def get_gravity():
    quat = data.qpos[3:7]
    w, xyz = quat[0], quat[1:4]
    v = np.array([0., 0., -1.])
    t = np.cross(xyz, v) * 2
    return v - w * t + np.cross(xyz, t)

def reset():
    mujoco.mj_resetData(model, data)
    data.qpos[0] = -0.6
    data.qpos[2] = 0.76
    data.qpos[3:7] = [1, 0, 0, 0]
    for name, val in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7 + joint_names.index(name)] = val
    mujoco.mj_forward(model, data)
    last_arm_action[:] = 0
    last_arm_target[:] = arm_default_pos

last_arm_action = np.zeros(7, dtype=np.float32)
last_arm_target = arm_default_pos.copy()
do_reset        = [False]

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
                obs = np.concatenate([
                    REACH_TARGET,           # (3)
                    REACH_ORI,              # (3)
                    get_palm_pos_in_pelvis(),  # (3)
                    get_palm_ori_in_pelvis(),  # (3)
                    get_arm_joint_pos(),    # (7)
                    get_arm_joint_vel(),    # (7)
                    last_arm_action,        # (7)
                    get_gravity(),          # (3) → total 36
                ]).astype(np.float32)

                arm_action  = np.clip(sess.run([output_name], {input_name: obs[None]})[0][0], -1, 1)
                arm_target  = arm_default_pos + arm_action * arm_action_scales

                # Smooth — clamp per-step delta to avoid jerking
                delta       = np.clip(arm_target - last_arm_target, -ARM_MAX_DELTA, ARM_MAX_DELTA)
                arm_target  = last_arm_target + delta
                last_arm_target[:] = arm_target
                last_arm_action[:] = arm_action

                # Hold legs at default, overlay arm joints
                target = default_pos.copy()
                for i, full_idx in enumerate(right_arm_indices):
                    target[full_idx] = arm_target[i]

                for i, aid in enumerate(actuator_ids):
                    if aid >= 0:
                        data.ctrl[aid] = target[i]

            mujoco.mj_step(model, data)
            step_count += 1
            sim_time   += model.opt.timestep

        v.sync()
