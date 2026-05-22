"""
grab_test.py

Robot spawns close to the table with the arm already raised.
Body is fully fixed. Only the right arm moves — tests whether
the reacher can reach and grab the cylinder.

Press Space to reset.
Press G to manually close/open the gripper.
"""

import json, time
from pathlib import Path
import mujoco, mujoco.viewer, numpy as np
from run import G1Controller, ONNXPolicy, set_armature

SCRIPT_DIR = Path(__file__).resolve().parent

# ── Spawn position — put the robot right in front of the table ────────────────
SPAWN_X   = -0.5    # cylinder is at X=0, robot faces +X from here
SPAWN_Y   =  0.0
SPAWN_YAW =  0.0    # facing +X toward the cylinder

# Cylinder is at [0, 0.026, 0.85].
# Right arm hangs on -Y side when facing +X, so offset is negative Y.
GRASP_OFFSET    = np.array([0.00, -0.10, 0.00])
TARGET_ALPHA    = 0.0005
ARM_MAX_DELTA   = 0.001
GRASP_THRESHOLD = 0.06
GRAB_HOLD_STEPS = 300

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

# ── Freeze the whole body except the right arm ────────────────────────────────
# We weld the root by zeroing all base velocity commands and never calling
# walker — instead we apply zero torque to all leg/waist joints each step.
LEG_WAIST_PATTERNS = [
    "hip", "knee", "ankle", "waist"
]
def is_leg_or_waist(name):
    return any(p in name for p in LEG_WAIST_PATTERNS)

leg_waist_indices = [i for i, n in enumerate(joint_names) if is_leg_or_waist(n)]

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
                         np.asarray(p1,dtype=np.float64),
                         np.asarray(p2,dtype=np.float64))
    scn.ngeom += 1

# ── Spawn ─────────────────────────────────────────────────────────────────────
def spawn():
    mujoco.mj_resetData(model, data)
    data.qpos[0] = SPAWN_X
    data.qpos[1] = SPAWN_Y
    data.qpos[2] = 0.76
    data.qpos[3:7] = quat_from_yaw(SPAWN_YAW)
    for name, val in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7 + joint_names.index(name)] = val
    mujoco.mj_forward(model, data)

    # Lock the root in place by making the freejoint have zero velocity
    # and we'll keep zeroing it every step
    data.qvel[:6] = 0.0

# ── State ─────────────────────────────────────────────────────────────────────
smoothed_tgt  = np.array([0.3, -0.2, 0.2], dtype=np.float32)
grabbed       = [False]
grab_counter  = [0]
do_reset      = [False]
last_print    = [0.0]
manual_grip   = [False]

def full_reset():
    spawn()
    ctrl.last_action[:]       = 0
    ctrl.last_arm_action[:]   = 0
    ctrl.last_arm_target      = ctrl._get_arm_joint_positions() + ctrl.arm_default_pos
    ctrl.frozen_arm_pos       = None
    ctrl.grip_closed          = False
    ctrl.lin_vel_x = ctrl.lin_vel_y = ctrl.ang_vel_z = 0.0
    ctrl.reach_active         = True
    ctrl.input_mode           = "reach"
    ctrl.reach_orientation[:] = 0.0
    ctrl.arm_max_delta        = ARM_MAX_DELTA

    global smoothed_tgt
    smoothed_tgt    = ctrl._get_palm_pos_in_pelvis().copy()
    ctrl.reach_target[:] = smoothed_tgt
    grabbed[0]      = False
    grab_counter[0] = 0
    do_reset[0]     = False
    manual_grip[0]  = False

    cyl = data.body("red_block").xpos.copy()
    print(f"\n{'='*50}")
    print(f"GRAB TEST  cylinder={np.round(cyl,3)}")
    print(f"  pelvis=({SPAWN_X},{SPAWN_Y})  yaw={np.degrees(SPAWN_YAW):.0f}°")
    print(f"  Space=reset  G=toggle grip")
    print(f"{'='*50}")

def on_key(key):
    if key == 32:      do_reset[0] = True
    if key == ord('G'):
        ctrl.grip_closed  = not ctrl.grip_closed
        manual_grip[0]    = True
        print(f"[GRIP] {'CLOSED' if ctrl.grip_closed else 'OPEN'}")

# ── Main loop ─────────────────────────────────────────────────────────────────
full_reset()
sim_time  = 0.0
ctrl_step = 0

with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as v:
    t0 = time.time()
    while v.is_running():

        if do_reset[0]:
            full_reset()

        wall = time.time() - t0
        if wall - sim_time > 0.05: sim_time = wall - 0.05

        while sim_time < wall:

            # ── Lock body: zero root velocity every step ──────────────────────
            data.qvel[:6] = 0.0

            # ── Reacher tracks cylinder ───────────────────────────────────────
            cyl_world  = data.body("red_block").xpos.copy()
            goal_world = cyl_world + GRASP_OFFSET
            goal_pelvis = world_to_pelvis(goal_world)
            smoothed_tgt += TARGET_ALPHA * (goal_pelvis - smoothed_tgt)
            ctrl.reach_target[:] = smoothed_tgt

            # ── Build target_pos: legs/waist at default, arm from reacher ─────
            target_pos = ctrl.step()

            # Force legs + waist to their default positions (body stays put)
            for i in leg_waist_indices:
                target_pos[i] = ctrl.default_joint_pos[i]

            ctrl.apply_pd_control(target_pos)
            mujoco.mj_step(model, data)

            # ── Auto grab ─────────────────────────────────────────────────────
            if not manual_grip[0] and not grabbed[0]:
                palm_world = data.site_xpos[ctrl.right_palm_site_id].copy()
                palm_err   = float(np.linalg.norm(palm_world - goal_world))
                if palm_err < GRASP_THRESHOLD:
                    ctrl.grip_closed = True
                    grab_counter[0] += 1
                    if grab_counter[0] == 1:
                        print(f"[GRAB] palm_err={palm_err:.3f}m — closing gripper")
                    if grab_counter[0] >= GRAB_HOLD_STEPS:
                        grabbed[0] = True
                        print(f"[SUCCESS] held for {GRAB_HOLD_STEPS} steps")
                else:
                    grab_counter[0] = 0

            ctrl_step += 1
            sim_time  += model.opt.timestep

        # ── Vis ───────────────────────────────────────────────────────────────
        scn = v.user_scn; scn.ngeom = 0

        cyl_world  = data.body("red_block").xpos.copy()
        goal_world = cyl_world + GRASP_OFFSET
        palm_world = data.site_xpos[ctrl.right_palm_site_id].copy()
        st_world   = pelvis_to_world(smoothed_tgt)

        add_sphere(scn, goal_world, 0.022, goal_world)   # red    = goal
        add_sphere(scn, st_world,   0.014, [1.0, 0.55, 0.00, 0.9])   # orange = smoothed tgt
        add_sphere(scn, palm_world, 0.014, [1.0, 0.95, 0.10, 1.0])   # yellow = palm
        add_line(scn, palm_world, st_world,   0.004, [0.2, 0.9, 0.9, 0.8])
        add_line(scn, st_world,   goal_world, 0.003, [1.0, 0.4, 0.4, 0.5])

        v.sync()

        # ── Status ────────────────────────────────────────────────────────────
        if time.time() - last_print[0] > 1.0:
            last_print[0] = time.time()
            palm   = data.site_xpos[ctrl.right_palm_site_id].copy()
            cyl    = data.body("red_block").xpos.copy()
            p_err  = float(np.linalg.norm(palm - (cyl + GRASP_OFFSET)))
            state  = "SUCCESS" if grabbed[0] else "GRABBING" if ctrl.grip_closed else "REACHING"
            print(f"[{state:8s}]  palm_err={p_err:.4f}m  "
                  f"palm={np.round(palm,3)}  grip={ctrl.grip_closed}")
