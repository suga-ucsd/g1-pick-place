"""
reacher_line_test.py

Generates short straight and curved paths near the arm's natural reach zone.
Press Space to cycle through a new random path.
"""

import json, time, random
from pathlib import Path
import mujoco, mujoco.viewer, numpy as np
from run import G1Controller, ONNXPolicy, set_armature

SCRIPT_DIR = Path(__file__).resolve().parent

N_WAYPOINTS = 16
EPSILON     = 0.01

# Centre of the test region — near the arm's natural resting reach
HOME = np.array([0.3, -0.2, 0.2], dtype=np.float32)

# How far from HOME the random start/end points can be
SPREAD = 0.12   # metres — keep paths short and close

# ── Damping ───────────────────────────────────────────────────────────────────
# Low-pass filter on the target fed to the reacher each step.
# alpha=1.0 = instant jump (no smoothing), alpha=0.01 = very slow/smooth.
TARGET_ALPHA  = 0.0005

# Max joint delta per step — lower = slower arm movement.
ARM_MAX_DELTA = 0.001   # was 0.012 in the controller default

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

def quat_rotate(q, v):
    w, xyz = q[0], q[1:4]; t = np.cross(xyz, v) * 2
    return v + w * t + np.cross(xyz, t)

def pelvis_to_world(p):
    pos, q = ctrl._get_base_pose()
    return pos + quat_rotate(q, p)

# ── Path generators ───────────────────────────────────────────────────────────
def rand_near():
    return HOME + np.random.uniform(-SPREAD, SPREAD, 3).astype(np.float32)

def path_straight(n=N_WAYPOINTS):
    a, b = rand_near(), rand_near()
    return [a + (b - a) * t for t in np.linspace(0, 1, n)]

def path_arc(n=N_WAYPOINTS):
    """Quarter-to-half arc around HOME using a random rotation axis."""
    radius = random.uniform(0.05, SPREAD)
    axis   = np.random.randn(3); axis /= np.linalg.norm(axis)
    angle  = random.uniform(np.pi/4, np.pi)   # 45°–180° sweep
    start  = np.random.randn(3); start -= start.dot(axis)*axis; start /= np.linalg.norm(start)
    wps = []
    for t in np.linspace(0, angle, n):
        c, s   = np.cos(t), np.sin(t)
        perp   = np.cross(axis, start)
        pt     = HOME + radius * (c * start + s * perp)
        wps.append(pt.astype(np.float32))
    return wps

def path_wave(n=N_WAYPOINTS):
    """Straight line with a sinusoidal lateral wiggle."""
    a, b   = rand_near(), rand_near()
    tang   = b - a; length = np.linalg.norm(tang)
    if length < 1e-4: return path_straight(n)
    tang  /= length
    perp   = np.cross(tang, np.array([0.,0.,1.]))
    if np.linalg.norm(perp) < 1e-4: perp = np.cross(tang, np.array([0.,1.,0.]))
    perp  /= np.linalg.norm(perp)
    amp    = random.uniform(0.03, 0.08)
    freq   = random.uniform(1.5, 3.0)   # cycles along the path
    wps = []
    for t in np.linspace(0, 1, n):
        pt = a + t*(b-a) + amp * np.sin(freq * 2*np.pi * t) * perp
        wps.append(pt.astype(np.float32))
    return wps

def path_spiral(n=N_WAYPOINTS):
    """Tight outward spiral in a random plane."""
    axis   = np.random.randn(3); axis /= np.linalg.norm(axis)
    start  = np.random.randn(3); start -= start.dot(axis)*axis; start /= np.linalg.norm(start)
    perp   = np.cross(axis, start)
    r_start, r_end = 0.02, SPREAD
    angle  = random.uniform(np.pi, 2*np.pi)
    wps = []
    for t in np.linspace(0, 1, n):
        r  = r_start + (r_end - r_start) * t
        th = angle * t
        pt = HOME + r * (np.cos(th)*start + np.sin(th)*perp)
        wps.append(pt.astype(np.float32))
    return wps

PATH_TYPES = [path_straight, path_arc, path_wave, path_spiral]
PATH_NAMES = ["straight", "arc", "wave", "spiral"]

# ── Spawn / reset ─────────────────────────────────────────────────────────────
def spawn():
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 0.76; data.qpos[3:7] = [1,0,0,0]
    for name, val in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7 + joint_names.index(name)] = val
    mujoco.mj_forward(model, data)

def reset_ctrl():
    ctrl.last_action[:] = 0; ctrl.last_arm_action[:] = 0
    ctrl.last_arm_target  = ctrl._get_arm_joint_positions() + ctrl.arm_default_pos
    ctrl.frozen_arm_pos   = None; ctrl.grip_closed = False
    ctrl.lin_vel_x = ctrl.lin_vel_y = ctrl.ang_vel_z = 0.0
    ctrl.reach_active = True; ctrl.input_mode = "reach"
    ctrl.reach_orientation[:] = 0.0
    ctrl.arm_max_delta = ARM_MAX_DELTA   # override controller default

# ── State ─────────────────────────────────────────────────────────────────────
waypoints      = []
wp_idx         = [0]
done           = [False]
do_new         = [True]
stall_timer    = [0]
last_print     = [0.0]
path_label     = [""]
smoothed_target = [HOME.copy()]   # low-pass filtered target fed to reacher

def new_path():
    spawn(); reset_ctrl()
    fn = random.choice(list(zip(PATH_NAMES, PATH_TYPES)))
    path_label[0] = fn[0]
    wps = fn[1]()
    waypoints.clear(); waypoints.extend(wps)
    wp_idx[0] = 0; done[0] = False; do_new[0] = False; stall_timer[0] = 0
    ctrl.reach_target[:] = waypoints[0]
    smoothed_target[0]   = waypoints[0].copy()   # start filter at first waypoint
    print(f"\n{'='*55}")
    print(f"PATH: {fn[0].upper()}  ({len(wps)} waypoints)")
    print(f"  start={np.round(wps[0],3)}  end={np.round(wps[-1],3)}")
    print(f"{'='*55}")

def on_key(key):
    if key == 32: do_new[0] = True

# ── Main loop ─────────────────────────────────────────────────────────────────
sim_time = 0.0; ctrl_step = 0

with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as v:
    t0 = time.time()
    while v.is_running():

        if do_new[0]: new_path()

        wall = time.time() - t0
        if wall - sim_time > 0.05: sim_time = wall - 0.05

        while sim_time < wall:
            if not done[0] and waypoints:
                palm = ctrl._get_palm_pos_in_pelvis()
                cur  = waypoints[wp_idx[0]]
                err  = float(np.linalg.norm(palm - cur))

                # Low-pass filter: nudge smoothed target toward current waypoint
                desired = waypoints[wp_idx[0]]
                smoothed_target[0] += TARGET_ALPHA * (desired - smoothed_target[0])
                ctrl.reach_target[:] = smoothed_target[0]

                # Advance when the SMOOTHED TARGET is close to the waypoint
                # (palm chases smoothed_target, so check filter convergence not palm)
                filter_err = float(np.linalg.norm(smoothed_target[0] - desired))
                if filter_err < EPSILON and wp_idx[0] < len(waypoints)-1:
                    print(f"  wp {wp_idx[0]:2d}→{wp_idx[0]+1:2d}  palm_err={err:.3f}m ✓")
                    wp_idx[0] += 1; stall_timer[0] = 0
                elif filter_err < EPSILON and wp_idx[0] == len(waypoints)-1:
                    print(f"  wp {wp_idx[0]:2d} GOAL  palm_err={err:.3f}m ✓")
                    done[0] = True

            target_pos = ctrl.step()
            ctrl.apply_pd_control(target_pos)
            mujoco.mj_step(model, data)
            ctrl_step += 1; sim_time += model.opt.timestep

        # ── Vis ───────────────────────────────────────────────────────────────
        scn = v.user_scn; scn.ngeom = 0

        if waypoints:
            palm_world = data.site_xpos[ctrl.right_palm_site_id].copy()
            idx = wp_idx[0]

            for k, wp in enumerate(waypoints):
                wp_w = pelvis_to_world(wp)
                if k < idx:             color = [0.2, 0.9, 0.3, 0.5]   # green done
                elif k == idx:          color = [1.0, 0.5, 0.0, 1.0]   # orange current
                elif k == len(waypoints)-1: color = [1.0, 0.15, 0.15, 1.0]  # red goal
                else:                   color = [0.9, 0.9, 0.9, 0.55]  # white pending
                r = 0.018 if k in (0, idx, len(waypoints)-1) else 0.009
                add_sphere(scn, wp_w, r, color)

            for k in range(len(waypoints)-1):
                col = [0.2,0.8,0.2,0.4] if k < idx else [0.7,0.7,0.7,0.25]
                add_line(scn, pelvis_to_world(waypoints[k]),
                              pelvis_to_world(waypoints[k+1]), 0.003, col)

            # Palm → current wp (cyan)
            add_line(scn, palm_world, pelvis_to_world(waypoints[idx]),
                     0.005, [0.1, 0.9, 0.9, 0.9])
            add_sphere(scn, palm_world, 0.014, [1.0, 0.95, 0.1, 1.0])   # yellow palm

        v.sync()

        if time.time() - last_print[0] > 1.0:
            last_print[0] = time.time()
            if waypoints and not done[0]:
                palm = ctrl._get_palm_pos_in_pelvis()
                err  = float(np.linalg.norm(palm - waypoints[wp_idx[0]]))
                print(f"  [{path_label[0]}] wp={wp_idx[0]}/{len(waypoints)-1}  err={err:.3f}m")
            elif done[0]:
                print("  DONE — Space for next path")
