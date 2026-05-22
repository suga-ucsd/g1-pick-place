"""
grab.py — Walk to table, reach to red cylinder, grab it, lift it.

Uses G1Controller unchanged. Simulates key presses to control it.
Phases: WALK → HOVER → DESCEND → GRASP → LIFT

Tune the constants at the top. Space to reset.
"""

import json, time
from pathlib import Path
import mujoco, mujoco.viewer, numpy as np

from run import G1Controller, ONNXPolicy, set_armature

SCRIPT_DIR = Path(__file__).resolve().parent

# ── POSITIONS FROM scene.xml ─────────────────────────────────────────────────
# Table surface Z = 0.713 (body) + 0.02 (half) = 0.733
# Cylinder rest Z = 0.733 + 0.035 (half-height) = 0.768
# Cylinder world XY = (0.0, 0.026)
# Robot spawns at X=-0.6, pelvis Z=0.76

WALK_STOP_X   = -0.55   # further back so arm arcs over table edge      # 0.35m behind cylinder in X
WALK_STOP_Y   =  0.026     # lined up with cylinder Y
STOP_RADIUS   =  0.08

# Reach target in pelvis frame [forward, left, up]
# forward=0.35 (cylinder 0.35m ahead), left~0 (cylinder straight ahead),
# up=0.008 (cylinder almost exactly at pelvis height)
REACH_GRASP   = np.array([0.55, -0.15,  0.12], dtype=np.float32)

GRASP_DIST    = 0.07   # palm→cylinder metres that triggers grip
HOVER_SETTLE  = 120    # steps to let arm settle before checking dist
GRASP_SETTLE  = 80     # steps to wait after closing fingers
CYL_LIFT_Z    = 0.788  # cylinder Z above this = successfully lifted
# ─────────────────────────────────────────────────────────────────────────────

with open(SCRIPT_DIR / "model_config.json") as f:
    config = json.load(f)
joint_names = config["joint_names"]

model = mujoco.MjModel.from_xml_path(str(SCRIPT_DIR / "scene.xml"))
model.opt.timestep = 0.005
set_armature(model, joint_names)
data = mujoco.MjData(model)

def spawn():
    mujoco.mj_resetData(model, data)
    data.qpos[0] = -0.6
    data.qpos[2] = 0.76
    data.qpos[3:7] = [1, 0, 0, 0]
    for name, val in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7 + joint_names.index(name)] = val
    mujoco.mj_forward(model, data)

spawn()

walker        = ONNXPolicy(str(SCRIPT_DIR / "walker.onnx"))
croucher      = ONNXPolicy(str(SCRIPT_DIR / "croucher.onnx"))
rotator       = ONNXPolicy(str(SCRIPT_DIR / "rotator.onnx"))
right_reacher = ONNXPolicy(str(SCRIPT_DIR / "right_reacher.onnx"))

ctrl = G1Controller(model, data, walker, croucher, rotator, config,
                    right_reacher=right_reacher)

# ── Helpers ───────────────────────────────────────────────────────────────────
def get_cylinder_pos():
    for name in ["red_block", "red_cylinder", "cylinder"]:
        try:
            return data.body(name).xpos.copy()
        except KeyError:
            pass
    return data.qpos[36:39].copy()

def get_palm_pos():
    return data.site_xpos[ctrl.right_palm_site_id].copy()

def enter_walk_mode(speed_presses=3):
    """Simulate pressing UP arrow N times to set walking speed."""
    ctrl.input_mode   = "walk"
    ctrl.reach_active = False
    ctrl.lin_vel_x    = 0.0
    ctrl.lin_vel_y    = 0.0
    for _ in range(speed_presses):
        ctrl.key_callback(ctrl.KEY_UP)   # each press adds 0.2 → 3 presses = 0.6

def enter_reach_mode(target):
    """Switch to reach mode and set target — mirrors pressing '.' then adjusting."""
    ctrl.key_callback(ctrl.KEY_PERIOD)   # toggles to reach mode
    ctrl.reach_target[:] = target

def stop_walking():
    ctrl.key_callback(ctrl.KEY_BACKSLASH)   # zeros all velocity

# ── State machine ─────────────────────────────────────────────────────────────
phase    = ["WALK"]
timer    = [0]
do_reset = [False]

def init_walk():
    phase[0] = "WALK"
    timer[0] = 0
    enter_walk_mode(speed_presses=3)
    print(f"[WALK] heading to ({WALK_STOP_X:.2f}, {WALK_STOP_Y:.2f})  vx={ctrl.lin_vel_x:.1f}")

def on_key(key):
    if key == 32:
        do_reset[0] = True

init_walk()

decimation = 4
ctrl_step  = 0
sim_time   = 0.0
last_print = 0.0
target_pos = ctrl.default_joint_pos.copy()
stop_xy    = np.array([WALK_STOP_X, WALK_STOP_Y])

with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as v:
    t0 = time.time()
    while v.is_running():

        if do_reset[0]:
            spawn()
            ctrl.last_action[:]    = 0
            ctrl.last_arm_action[:] = 0
            ctrl.last_arm_target   = None
            ctrl.frozen_arm_pos    = None
            ctrl.grip_closed       = False
            do_reset[0]            = False
            init_walk()

        wall = time.time() - t0
        if wall - sim_time > 0.05:
            sim_time = wall - 0.05

        while sim_time < wall:
            if ctrl_step % decimation == 0:

                px      = float(data.qpos[0])
                py      = float(data.qpos[1])
                dist_xy = np.linalg.norm(stop_xy - [px, py])
                cyl_pos = get_cylinder_pos()
                palm_pos = get_palm_pos()
                palm_dist = np.linalg.norm(palm_pos - cyl_pos)

                # ── WALK ─────────────────────────────────────────────────────
                if phase[0] == "WALK":
                    if dist_xy < STOP_RADIUS:
                        stop_walking()
                        enter_reach_mode(REACH_GRASP)
                        phase[0] = "HOVER"
                        timer[0] = 0
                        print(f"[HOVER]   stopped at ({px:.3f}, {py:.3f})")

                # ── HOVER: arm moves to cylinder, grabs when close ───────────
                elif phase[0] == "HOVER":
                    ctrl.reach_target[:] = REACH_GRASP
                    if timer[0] > HOVER_SETTLE and palm_dist < GRASP_DIST:
                        phase[0] = "GRASP"
                        timer[0] = 0
                        print(f"[GRASP]   palm_dist={palm_dist:.3f}")

                # ── GRASP: close fingers, verify lift ────────────────────────
                elif phase[0] == "GRASP":
                    ctrl.reach_target[:] = REACH_GRASP
                    ctrl.grip_closed = True
                    if timer[0] > GRASP_SETTLE:
                        if cyl_pos[2] > CYL_LIFT_Z:
                            phase[0] = "LIFT"
                            timer[0] = 0
                            print(f"[LIFT]    cyl_z={cyl_pos[2]:.3f} ✓")
                        else:
                            ctrl.grip_closed = False
                            ctrl.reach_target[:] = REACH_GRASP
                            phase[0] = "HOVER"
                            timer[0] = 0
                            print(f"[RETRY]   cyl_z={cyl_pos[2]:.3f}, reopening")

                # ── LIFT: raise arm with cylinder ─────────────────────────────
                elif phase[0] == "LIFT":
                    ctrl.grip_closed = True
                    # Move reach target up gradually
                    ctrl.reach_target[2] = min(ctrl.reach_target[2] + 0.001, 0.1)

                timer[0]  += 1
                target_pos = ctrl.step()

            ctrl.apply_pd_control(target_pos)
            mujoco.mj_step(model, data)
            ctrl_step += 1
            sim_time  += model.opt.timestep

        v.sync()

        if time.time() - last_print > 1.0:
            px, py    = float(data.qpos[0]), float(data.qpos[1])
            cyl_pos   = get_cylinder_pos()
            palm_pos  = get_palm_pos()
            palm_dist = np.linalg.norm(palm_pos - cyl_pos)
            print(f"phase={phase[0]:8s}  pelvis=({px:.2f},{py:.2f})  palm_dist={palm_dist:.3f}  cyl_z={cyl_pos[2]:.3f}")
            last_print = time.time()
