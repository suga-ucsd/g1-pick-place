"""
orchestrate.py — Reacher-centric orchestration.

The reacher is always active, always tracking the cylinder.
The body is purely a vehicle — it walks only when the cylinder is too far
for the arm to reach, and stops the moment it's close enough.

Loop (runs continuously, no explicit phases):

  every step:
    1. Compute goal in pelvis-relative frame (cylinder world pos → pelvis frame)
    2. Smooth the reacher target toward that goal
    3. If cylinder is too far from pelvis → walk toward it
       If close enough              → stop walking
    4. If palm is within GRASP_THRESHOLD of goal → grab

Press Space to reset.
"""

import json, time
from pathlib import Path
import mujoco, mujoco.viewer, numpy as np
from run import G1Controller, ONNXPolicy, set_armature

SCRIPT_DIR = Path(__file__).resolve().parent

# ── Tuning ────────────────────────────────────────────────────────────────────
GRASP_OFFSET      = np.array([0.00, 0.08, 0.02])  # world offset from cylinder centre to palm goal

BODY_MOVE_DIST    = 0.45   # (m) walk while cylinder is farther than this from pelvis
BODY_STOP_DIST    = 0.30   # (m) stop walking once this close (hysteresis band)

GRASP_THRESHOLD   = 0.06   # (m) palm→goal distance at which to close gripper
GRAB_HOLD_STEPS   = 300    # steps to hold grip before declaring success

TARGET_ALPHA      = 0.0005  # low-pass filter — how fast smoothed target moves
ARM_MAX_DELTA     = 0.001   # max joint delta per step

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

# ── Coord helpers ─────────────────────────────────────────────────────────────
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
    data.qpos[0] = -0.6; data.qpos[2] = 0.76
    data.qpos[3:7] = [1, 0, 0, 0]
    for name, val in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7 + joint_names.index(name)] = val
    mujoco.mj_forward(model, data)

# ── State ─────────────────────────────────────────────────────────────────────
smoothed_tgt  = np.array([0.3, -0.2, 0.2], dtype=np.float32)
walking       = [False]
grabbed       = [False]
grab_counter  = [0]
do_reset      = [False]
last_print    = [0.0]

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
    smoothed_tgt   = ctrl._get_palm_pos_in_pelvis().copy()
    ctrl.reach_target[:] = smoothed_tgt
    walking[0]     = False
    grabbed[0]     = False
    grab_counter[0]= 0
    do_reset[0]    = False

    cyl = data.body("red_block").xpos.copy()
    px, py = float(data.qpos[0]), float(data.qpos[1])
    dist = float(np.linalg.norm(cyl[:2] - [px, py]))
    print(f"\n{'='*55}")
    print(f"START  cylinder={np.round(cyl,3)}  dist={dist:.3f}m")
    print(f"  arm will track cylinder; body walks if dist > {BODY_MOVE_DIST}m")
    print(f"{'='*55}")

def on_key(key):
    if key == 32: do_reset[0] = True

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

            if not grabbed[0]:
                cyl_world  = data.body("red_block").xpos.copy()
                goal_world = cyl_world + GRASP_OFFSET
                px, py     = float(data.qpos[0]), float(data.qpos[1])
                dist       = float(np.linalg.norm(cyl_world[:2] - [px, py]))

                # ── Reacher always tracks the cylinder ────────────────────────
                goal_pelvis = world_to_pelvis(goal_world)
                smoothed_tgt += TARGET_ALPHA * (goal_pelvis - smoothed_tgt)
                ctrl.reach_target[:] = smoothed_tgt

                # ── Body: walk only when cylinder is out of arm range ─────────
                if not walking[0] and dist > BODY_MOVE_DIST:
                    # Too far — start walking toward cylinder
                    ctrl.key_callback(ctrl.KEY_UP)
                    ctrl.key_callback(ctrl.KEY_UP)
                    ctrl.key_callback(ctrl.KEY_UP)
                    walking[0] = True
                    print(f"[WALKING]  dist={dist:.3f}m > {BODY_MOVE_DIST}m — moving closer")

                elif walking[0] and dist < BODY_STOP_DIST:
                    # Close enough — stop body, let reacher work
                    ctrl.lin_vel_x = ctrl.lin_vel_y = ctrl.ang_vel_z = 0.0
                    ctrl.key_callback(ctrl.KEY_BACKSLASH)
                    walking[0] = False
                    print(f"[STOPPED]  dist={dist:.3f}m < {BODY_STOP_DIST}m — reacher taking over")

                # ── Grab when palm is close enough to goal ────────────────────
                palm_world = data.site_xpos[ctrl.right_palm_site_id].copy()
                palm_err   = float(np.linalg.norm(palm_world - goal_world))

                if palm_err < GRASP_THRESHOLD and not walking[0]:
                    ctrl.grip_closed = True
                    grab_counter[0] += 1
                    if grab_counter[0] == 1:
                        print(f"[GRABBING] palm_err={palm_err:.3f}m  closing gripper")
                    if grab_counter[0] >= GRAB_HOLD_STEPS:
                        grabbed[0] = True
                        print(f"[SUCCESS]  held for {GRAB_HOLD_STEPS} steps")
                else:
                    grab_counter[0] = 0   # reset if palm drifts away before grab

            target_pos = ctrl.step()
            ctrl.apply_pd_control(target_pos)
            mujoco.mj_step(model, data)
            ctrl_step += 1
            sim_time  += model.opt.timestep

        # ── Vis ───────────────────────────────────────────────────────────────
        scn = v.user_scn; scn.ngeom = 0

        cyl_world  = data.body("red_block").xpos.copy()
        goal_world = cyl_world + GRASP_OFFSET
        palm_world = data.site_xpos[ctrl.right_palm_site_id].copy()
        st_world   = pelvis_to_world(smoothed_tgt)

        # Body move threshold ring (on ground)
        for a in np.linspace(0, 2*np.pi, 32):
            p1 = cyl_world + np.array([np.cos(a)*BODY_MOVE_DIST,
                                       np.sin(a)*BODY_MOVE_DIST, 0.01])
            p2 = cyl_world + np.array([np.cos(a+0.2)*BODY_MOVE_DIST,
                                       np.sin(a+0.2)*BODY_MOVE_DIST, 0.01])
            add_line(scn, p1, p2, 0.003,
                     [1.0,0.6,0.1,0.4] if walking[0] else [0.4,0.8,0.4,0.3])

        add_sphere(scn, goal_world, 0.022, [1.0,0.15,0.15,0.9])   # red   = grasp goal
        add_sphere(scn, st_world,   0.014, [1.0,0.55,0.0, 0.9])   # orange= smoothed target
        add_sphere(scn, palm_world, 0.014, [1.0,0.95,0.1, 1.0])   # yellow= palm

        # Line: palm → smoothed target → goal
        add_line(scn, palm_world, st_world,  0.004, [0.2,0.9,0.9,0.8])
        add_line(scn, st_world,   goal_world,0.003, [1.0,0.4,0.4,0.4])

        v.sync()

        # ── Status ────────────────────────────────────────────────────────────
        if time.time() - last_print[0] > 1.0:
            last_print[0] = time.time()
            cyl    = data.body("red_block").xpos.copy()
            px, py = float(data.qpos[0]), float(data.qpos[1])
            dist   = float(np.linalg.norm(cyl[:2] - [px, py]))
            palm   = data.site_xpos[ctrl.right_palm_site_id].copy()
            p_err  = float(np.linalg.norm(palm - (cyl + GRASP_OFFSET)))
            state  = ("GRABBED" if grabbed[0]
                      else "WALKING" if walking[0]
                      else "REACHING")
            print(f"[{state:8s}]  body_dist={dist:.3f}m  "
                  f"palm_err={p_err:.3f}m  grip={ctrl.grip_closed}")
