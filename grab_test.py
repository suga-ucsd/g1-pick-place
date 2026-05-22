"""
grab_test.py

Robot spawns close to the table, body fully locked, arm tracks the cylinder.
Press G to start closing the gripper slowly.  Press G again to open it.
Tune GRIP_SPEED at the top to control how fast the fingers close.
Press Space to reset.
"""

import json, time
from pathlib import Path
import mujoco, mujoco.viewer, numpy as np
from run import G1Controller, ONNXPolicy, set_armature
from cylinder_vision import CylinderOrientationEstimator

SCRIPT_DIR = Path(__file__).resolve().parent

# ── Spawn ─────────────────────────────────────────────────────────────────────
SPAWN_X   = -0.3
SPAWN_Y   =  0.0
SPAWN_YAW =  0.0        # facing +X toward cylinder at origin

# ── Reacher ───────────────────────────────────────────────────────────────────
GRASP_OFFSET    = np.array([0.00, 0.00, 0.00])
TARGET_ALPHA    = 0.0005
ARM_MAX_DELTA   = 0.001

# ── Wrist PID gains ───────────────────────────────────────────────────────────
# Output is a position target fed directly to the actuator.
# Tune Kp up for faster tracking, Kd up to damp oscillation.
WRIST_KP = 3.0
WRIST_KI = 0.01
WRIST_KD = 0.5

# Palm orientation in pelvis frame [roll, pitch, yaw].
# [0, -pi/2, 0] = palm facing straight down (top-down grasp).
# Tune pitch between -pi/2 (straight down) and 0 (forward) to match your scene.
PALM_ORIENTATION = np.array([0.0, -np.pi/2, 0.0], dtype=np.float32)
# Smoothed target is always advancing, but capped this far ahead of the palm.
# Palm always has a nearby target to chase — never stalls, never races ahead.
MAX_LEAD        = 0.06   # metres
GRASP_THRESHOLD = 0.06
VISION_EVERY = 15
# ── Grip speed ────────────────────────────────────────────────────────────────
# Fraction of full close applied per sim step.
# 1.0 = instant   0.005 = ~1s   0.001 = ~5s   0.0002 = ~25s
GRIP_SPEED = 0.005

# ── Model ─────────────────────────────────────────────────────────────────────
with open(SCRIPT_DIR / "model_config.json") as f:
    config = json.load(f)
joint_names = config["joint_names"]

model = mujoco.MjModel.from_xml_path(str(SCRIPT_DIR / "scene.xml"))
model.opt.timestep = 0.005
set_armature(model, joint_names)
data = mujoco.MjData(model)

walker        = ONNXPolicy(str(SCRIPT_DIR / "walker.onnx"))
croucher      = ONNXPolicy(str(SCRIPT_DIR / "croucher.onnx"))
rotator       = ONNXPolicy(str(SCRIPT_DIR / "rotator.onnx"))
right_reacher = ONNXPolicy(str(SCRIPT_DIR / "right_reacher.onnx"))

ctrl = G1Controller(model, data, walker, croucher, rotator, config,
                    right_reacher=right_reacher)

estimator = CylinderOrientationEstimator(
    model, data,
    head_cam  = "head_cam",   # ← match your XML camera names
    wrist_cam = "wrist_cam",
    render_w  = 320,
    render_h  = 240,
)
estimator.show_debug = True

# ── Joints to freeze (everything except right arm + fingers) ──────────────────
FREEZE_PATTERNS = ["hip", "knee", "ankle", "waist"]
freeze_indices  = [i for i, n in enumerate(joint_names)
                   if any(p in n for p in FREEZE_PATTERNS)]

# ── PID controller ────────────────────────────────────────────────────────────
class PID:
    def __init__(self, kp, ki, kd, dt, clamp=2.0):
        self.kp = kp; self.ki = ki; self.kd = kd
        self.dt = dt; self.clamp = clamp
        self.integral   = 0.0
        self.prev_error = 0.0

    def reset(self):
        self.integral = 0.0; self.prev_error = 0.0

    def update(self, error):
        self.integral  = np.clip(
            self.integral + error * self.dt, -self.clamp, self.clamp)
        derivative     = (error - self.prev_error) / self.dt
        self.prev_error = error
        return (self.kp * error
              + self.ki * self.integral
              + self.kd * derivative)

DT = float(model.opt.timestep)

# One PID per wrist joint  (pitch, roll, yaw)
wrist_joints = [
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
    "right_wrist_yaw_joint",
]
wrist_pids = {
    name: PID(WRIST_KP, WRIST_KI, WRIST_KD, DT)
    for name in wrist_joints
}
# Cache qpos / actuator ids for wrist joints
wrist_qpos_ids = {
    name: model.jnt_qposadr[model.joint(name).id]
    for name in wrist_joints
}
wrist_act_ids = {
    name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    for name in wrist_joints
}

# ── Coord helpers ─────────────────────────────────────────────────────────────
def quat_from_yaw(yaw):
    return np.array([np.cos(yaw/2), 0., 0., np.sin(yaw/2)])

def quat_rotate(q, v):
    w, xyz = q[0], q[1:4]; t = np.cross(xyz, v) * 2
    return v + w * t + np.cross(xyz, t)

def world_to_pelvis(wp):
    pos, q = ctrl._get_base_pose()
    return quat_rotate(np.array([q[0],-q[1],-q[2],-q[3]]), wp - pos)

def pelvis_to_world(pp):
    pos, q = ctrl._get_base_pose()
    return pos + quat_rotate(q, pp)

# ── Vis helpers ───────────────────────────────────────────────────────────────
def add_sphere(scn, pos, r, color):
    if scn.ngeom >= scn.maxgeom: return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([r,0.,0.]), np.asarray(pos,dtype=np.float64),
                        np.eye(3).flatten(), np.asarray(color,dtype=np.float32))
    scn.ngeom += 1

def add_line(scn, p1, p2, thickness, color):
    if scn.ngeom >= scn.maxgeom: return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE,
                        np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                        np.asarray(color,dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, thickness,
                         np.asarray(p1,dtype=np.float64), np.asarray(p2,dtype=np.float64))
    scn.ngeom += 1

# ── Spawn ─────────────────────────────────────────────────────────────────────
def spawn():
    mujoco.mj_resetData(model, data)
    data.qpos[0] = SPAWN_X; data.qpos[1] = SPAWN_Y; data.qpos[2] = 0.76
    data.qpos[3:7] = quat_from_yaw(SPAWN_YAW)
    for name, val in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7 + joint_names.index(name)] = val
    mujoco.mj_forward(model, data)

# ── State ─────────────────────────────────────────────────────────────────────
smoothed_tgt  = np.array([0.3, -0.2, 0.2], dtype=np.float32)
grip_progress = [0.0]   # 0.0 = open, 1.0 = fully closed
grip_dir      = [0]     # +1 = closing, -1 = opening, 0 = idle
do_reset      = [False]
last_print    = [0.0]
notified      = [False] # whether we've printed IN RANGE yet

LOCKED_QPOS   = np.zeros(7)
LOCKED_QVEL   = np.zeros(6)

def full_reset():
    global smoothed_tgt, LOCKED_QPOS
    spawn()
    ctrl.last_action[:]       = 0
    ctrl.last_arm_action[:]   = 0
    ctrl.last_arm_target      = ctrl._get_arm_joint_positions() + ctrl.arm_default_pos
    ctrl.frozen_arm_pos       = None
    ctrl.grip_closed          = False
    ctrl.lin_vel_x = ctrl.lin_vel_y = ctrl.ang_vel_z = 0.0
    ctrl.reach_active         = True
    ctrl.input_mode           = "reach"
    ctrl.reach_orientation[:] = PALM_ORIENTATION
    ctrl.arm_max_delta        = ARM_MAX_DELTA

    smoothed_tgt     = ctrl._get_palm_pos_in_pelvis().copy()
    ctrl.reach_target[:] = smoothed_tgt
    grip_progress[0] = 0.0
    grip_dir[0]      = 0
    do_reset[0]      = False
    notified[0]      = False
    for pid in wrist_pids.values(): pid.reset()
    LOCKED_QPOS      = data.qpos[:7].copy()

    cyl = data.body("red_block").xpos.copy()
    print(f"\n{'='*52}")
    print(f"GRAB TEST  cylinder={np.round(cyl,3)}")
    print(f"  goal={np.round(cyl+GRASP_OFFSET,3)}   GRIP_SPEED={GRIP_SPEED}")
    print(f"  G = start closing / open   Space = reset")
    print(f"{'='*52}")

def on_key(key):
    if key == 32: do_reset[0] = True
    if key == ord('G'):
        if grip_dir[0] <= 0:
            grip_dir[0] = 1    # start closing
            print(f"[GRIP] closing  (speed={GRIP_SPEED}/step)")
        else:
            grip_dir[0] = -1   # start opening
            print("[GRIP] opening")

# ── Main loop ─────────────────────────────────────────────────────────────────
full_reset()
sim_time  = 0.0
ctrl_step = 0

with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as v:
    t0 = time.time()
    while v.is_running():

        if do_reset[0]: full_reset()

        wall = time.time() - t0
        if wall - sim_time > 0.05: sim_time = wall - 0.05

        while sim_time < wall:

            # ── Hard-lock root ────────────────────────────────────────────────
            data.qpos[:7] = LOCKED_QPOS
            data.qvel[:6] = LOCKED_QVEL

            # ── Reacher tracks cylinder ───────────────────────────────────────
            cyl_world   = data.body("red_block").xpos.copy()
            goal_world  = cyl_world + GRASP_OFFSET
            goal_pelvis = world_to_pelvis(goal_world)

            # Always advance toward goal, but clamp so target stays within
            # MAX_LEAD of the actual palm — never stalls, never races ahead
            smoothed_tgt += TARGET_ALPHA * (goal_pelvis - smoothed_tgt)
            palm_pelvis   = ctrl._get_palm_pos_in_pelvis()
            lead          = smoothed_tgt - palm_pelvis
            lead_dist     = float(np.linalg.norm(lead))
            if lead_dist > MAX_LEAD:
                smoothed_tgt = palm_pelvis + lead * (MAX_LEAD / lead_dist)

            ctrl.reach_target[:] = smoothed_tgt
            ctrl.reach_orientation[:] = PALM_ORIENTATION

            # ── Step: freeze legs/waist, let arm move ─────────────────────────
            target_pos = ctrl.step()
            for i in freeze_indices:
                target_pos[i] = ctrl.default_joint_pos[i]

            # ── Advance grip_progress, apply interpolated finger torques ───────
            if grip_dir[0] != 0:
                grip_progress[0] = float(np.clip(
                    grip_progress[0] + grip_dir[0] * GRIP_SPEED, 0.0, 1.0))
                if grip_progress[0] >= 1.0: grip_dir[0] = 0   # fully closed
                if grip_progress[0] <= 0.0: grip_dir[0] = 0   # fully open

            ctrl.apply_pd_control(target_pos)

            # ── Vision-based cylinder orientation ─────────────────────────────
            if ctrl_step % VISION_EVERY == 0:
                palm_w = data.site_xpos[ctrl.right_palm_site_id].copy()
                cyl_w  = data.body("red_block").xpos.copy()
                axis, conf = estimator.update(palm_world=palm_w, cyl_world=cyl_w)
     
            # Get wrist_yaw from vision if confident, else fall back to geometry
            vision_yaw = estimator.wrist_yaw_for_grab(ctrl)
            if vision_yaw is not None and estimator.confidence > 0.4:
                desired_yaw = vision_yaw
                src = f"vision(conf={estimator.confidence:.2f})"
            else:
                # Geometric fallback (what was there before)
                cyl_world_w  = data.body("red_block").xpos.copy()
                palm_world_w = data.site_xpos[ctrl.right_palm_site_id].copy()
                to_cyl       = cyl_world_w[:2] - palm_world_w[:2]
                approach_angle = np.arctan2(to_cyl[1], to_cyl[0])
                _, pelvis_quat = ctrl._get_base_pose()
                pelvis_yaw = np.arctan2(
                    2*(pelvis_quat[0]*pelvis_quat[3] + pelvis_quat[1]*pelvis_quat[2]),
                    1 - 2*(pelvis_quat[2]**2 + pelvis_quat[3]**2))
                desired_yaw = approach_angle - pelvis_yaw
                src = "geometry"

            desired_wrist = {
                "right_wrist_pitch_joint": 0.0,          # horizontal
                "right_wrist_roll_joint":  0.0,          # no roll
                "right_wrist_yaw_joint":   desired_yaw, # face cylinder
            }


            for name, desired in desired_wrist.items():
                act_id = wrist_act_ids[name]
                if act_id < 0: continue
                current = data.qpos[wrist_qpos_ids[name]]
                error   = desired - current
                # Wrap angle error to [-pi, pi]
                error   = (error + np.pi) % (2*np.pi) - np.pi
                correction = wrist_pids[name].update(error)
                # PID output is a delta; command current + correction as position target
                data.ctrl[act_id] = current + correction

            # Override finger actuators with interpolated position
            for act_id, closed_val in ctrl.right_finger_actuators:
                data.ctrl[act_id] = closed_val * grip_progress[0]

            mujoco.mj_step(model, data)

            # ── IN RANGE notification ─────────────────────────────────────────
            palm_world = data.site_xpos[ctrl.right_palm_site_id].copy()
            palm_err   = float(np.linalg.norm(palm_world - goal_world))
            if palm_err < GRASP_THRESHOLD and not notified[0]:
                print(f"[IN RANGE] palm_err={palm_err:.3f}m — press G to grab")
                notified[0] = True
            elif palm_err >= GRASP_THRESHOLD:
                notified[0] = False

            ctrl_step += 1; sim_time += model.opt.timestep

        # ── Vis ───────────────────────────────────────────────────────────────
        scn = v.user_scn; scn.ngeom = 0
        cyl_world  = data.body("red_block").xpos.copy()
        goal_world = cyl_world + GRASP_OFFSET
        palm_world = data.site_xpos[ctrl.right_palm_site_id].copy()
        st_world   = pelvis_to_world(smoothed_tgt)

        add_sphere(scn, goal_world, 0.022, [1.0, 0.15, 0.15, 0.9])
        add_sphere(scn, st_world,   0.014, [1.0, 0.55, 0.00, 0.9])
        add_sphere(scn, palm_world, 0.014, [1.0, 0.95, 0.10, 1.0])
        add_line(scn, palm_world, st_world,   0.004, [0.2, 0.9, 0.9, 0.8])
        add_line(scn, st_world,   goal_world, 0.003, [1.0, 0.4, 0.4, 0.5])
        v.sync()

        # ── Status ────────────────────────────────────────────────────────────
        if time.time() - last_print[0] > 1.0:
            last_print[0] = time.time()
            palm  = data.site_xpos[ctrl.right_palm_site_id].copy()
            cyl   = data.body("red_block").xpos.copy()
            p_err = float(np.linalg.norm(palm - (cyl + GRASP_OFFSET)))
            gstr  = f"{grip_progress[0]*100:.0f}%"
            state = ("CLOSING" if grip_dir[0] > 0 else
                     "OPENING" if grip_dir[0] < 0 else
                     "CLOSED"  if grip_progress[0] >= 1.0 else
                     "OPEN"    if grip_progress[0] <= 0.0 else "HELD")
            print(f"[{state:7s}]  palm_err={p_err:.3f}m  grip={gstr}")
