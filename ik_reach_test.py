"""
ik_reach_test.py — Body frozen, right arm moves to random cylinder targets.

For each episode:
  1. Spawn cylinder at a random reachable position
  2. Plan straight-line path from current palm to cylinder
  3. Use IK to track the line, one waypoint at a time
  4. When reached → spawn new random target

Watch the viewer to see the arm trace straight lines through space.
Press Space to immediately retarget to a new random position.
"""

import json, time
from pathlib import Path
import mujoco, mujoco.viewer, numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent

# ── Config ────────────────────────────────────────────────────────────────────
RIGHT_ARM_NAMES = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",   "right_elbow_joint",
    "right_wrist_roll_joint",     "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# Random target box (world frame) — in front and right of robot
TARGET_LO = np.array([-0.2, 0.0, 1.0])
TARGET_HI = np.array([ 0.0,  -0.2, 1.0])

# Path planning
WAYPOINT_SPACING = 0.02   # 2cm between waypoints on the line
ARRIVAL_TOL      = 0.02

# Path planning
WAYPOINT_SPACING = 0.02   # 2cm between waypoints on the line
ARRIVAL_TOL      = 0.02
 
# IK
IK_DAMPING   = 0.3
IK_STEP      = 0.2
IK_MAX_DELTA = 0.02

KP = 200
KD = 20

def apply_pd(q_target):
    for i, aid in enumerate(arm_aids):
        if aid < 0:
            continue
        q  = data.qpos[arm_qadrs[i]]
        qd = data.qvel[arm_dofs[i]]
        data.ctrl[aid] = KP * (q_target[i] - q) - KD * qd
 
# ─────────────────────────────────────────────────────────────────────────────
with open(SCRIPT_DIR / "model_config.json") as f:
    config = json.load(f)
joint_names = config["joint_names"]
 
model = mujoco.MjModel.from_xml_path(str(SCRIPT_DIR / "scene.xml"))
model.opt.timestep = 0.005
data  = mujoco.MjData(model)
 
def spawn_robot():
    mujoco.mj_resetData(model, data)
    data.qpos[0] = -0.6
    data.qpos[2] = 0.76
    data.qpos[3:7] = [1, 0, 0, 0]
    for name, val in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7 + joint_names.index(name)] = val
    mujoco.mj_forward(model, data)
 
spawn_robot()
DEFAULT_QPOS = data.qpos.copy()
 
# ── Cache joint info ──────────────────────────────────────────────────────────
arm_jids   = [model.joint(n).id          for n in RIGHT_ARM_NAMES]
arm_dofs   = [model.jnt_dofadr[j]        for j in arm_jids]
arm_qadrs  = [model.jnt_qposadr[j]       for j in arm_jids]
arm_aids   = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
              for n in RIGHT_ARM_NAMES]
PALM_SITE  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
 
# ── Cylinder body for visualizing the target ─────────────────────────────────
# Use the existing red_block in scene.xml — we'll teleport it via its freejoint
red_jid       = model.joint("red_block_joint").id
red_qpos_adr  = model.jnt_qposadr[red_jid]   # 7-dim freejoint: [x,y,z, qw,qx,qy,qz]
 
red_dof_adr = model.jnt_dofadr[red_jid]
cyl_pinned_pos = [None]   # latest commanded position; None = not yet placed
 
def teleport_cylinder(world_pos):
    data.qpos[red_qpos_adr:red_qpos_adr+3] = world_pos
    data.qpos[red_qpos_adr+3:red_qpos_adr+7] = [1, 0, 0, 0]
    data.qvel[red_dof_adr:red_dof_adr+6] = 0.0
    cyl_pinned_pos[0] = world_pos.copy()
 
def pin_cylinder():
    """Re-clamp cylinder pose every step so gravity has no effect."""
    if cyl_pinned_pos[0] is None: return
    data.qpos[red_qpos_adr:red_qpos_adr+3] = cyl_pinned_pos[0]
    data.qpos[red_qpos_adr+3:red_qpos_adr+7] = [1, 0, 0, 0]
    data.qvel[red_dof_adr:red_dof_adr+6] = 0.0
 
# ── Body freezing ─────────────────────────────────────────────────────────────
arm_qadr_set = set(arm_qadrs)
arm_dof_set  = set(arm_dofs)
 
def freeze_body():
    """Pin everything except the right arm to default, leave cylinder alone."""
    # Pelvis fixed
    data.qpos[:7] = DEFAULT_QPOS[:7]
    # All non-arm robot joints fixed at default
    # Robot joints sit at qpos[7..7+nJoints-1]; freejoint of cylinder is later
    for i, name in enumerate(joint_names):
        adr = 7 + i
        if adr not in arm_qadr_set:
            data.qpos[adr] = DEFAULT_QPOS[adr]
    # Zero non-arm velocities (pelvis dofs are 0..5; robot joints 6..6+nJoints-1)
    data.qvel[:6] = 0.0
    for i in range(len(joint_names)):
        dof = 6 + i
        if dof not in arm_dof_set:
            data.qvel[dof] = 0.0
 
# ── IK ───────────────────────────────────────────────────────────────────────
def ik_step(target_world):
    palm = data.site_xpos[PALM_SITE].copy()
    err  = target_world - palm

    jacp = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, None, PALM_SITE)
    J = jacp[:, arm_dofs]

    # Damped least squares
    JJt = J @ J.T + (IK_DAMPING ** 2) * np.eye(3)
    J_pinv = J.T @ np.linalg.solve(JJt, np.eye(3))

    # Main IK
    alpha = 2.0
    dq = J_pinv @ (alpha * err)

    # Null-space stabilization
    q_now     = np.array([data.qpos[a] for a in arm_qadrs])
    q_default = np.array([DEFAULT_QPOS[a] for a in arm_qadrs])

    N = np.eye(len(q_now)) - J_pinv @ J
    k_null = 0.5
    dq += N @ (k_null * (q_default - q_now))

    # Adaptive step size
    step = IK_STEP * np.tanh(np.linalg.norm(err) * 5.0)
    dq = dq * step
    dq = np.clip(dq, -IK_MAX_DELTA, IK_MAX_DELTA)

    q_target = q_now + dq

    apply_pd(q_target)

# ── Path planning ────────────────────────────────────────────────────────────
def plan_line(start, end, spacing=WAYPOINT_SPACING):
    """Generate evenly-spaced waypoints from start to end."""
    dist = np.linalg.norm(end - start)
    n    = max(2, int(np.ceil(dist / spacing)))
    return [start + (end - start) * (i / (n - 1)) for i in range(n)]

# ── Visualization helpers (debug geoms in viewer) ────────────────────────────
WP_SPHERE_RADIUS  = 0.012
TARGET_RADIUS     = 0.020
LINE_THICKNESS    = 0.004
COLOR_WP          = np.array([0.2, 0.9, 0.2, 0.7])   # green
COLOR_WP_DONE     = np.array([0.4, 0.4, 0.4, 0.5])   # grey (already passed)
COLOR_CURRENT_WP  = np.array([1.0, 0.6, 0.0, 1.0])   # orange
COLOR_LINE        = np.array([0.2, 0.5, 1.0, 0.6])   # blue
COLOR_TRAIL       = np.array([1.0, 1.0, 0.2, 0.9])   # yellow palm trail

palm_trail = []   # list of recent palm world positions

def add_sphere(scene, pos, radius, color):
    if scene.ngeom >= scene.maxgeom: return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([radius, 0, 0]), pos.astype(np.float64),
                        np.eye(3).flatten(), color.astype(np.float32))
    scene.ngeom += 1

def add_line(scene, p1, p2, thickness, color):
    """Draw a line segment as a thin capsule between p1 and p2."""
    if scene.ngeom >= scene.maxgeom: return
    g = scene.geoms[scene.ngeom]
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE,
                        np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                        color.astype(np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, thickness, p1, p2)
    scene.ngeom += 1

def update_visualization(viewer):
    """Refresh all debug geoms in the viewer's user scene."""
    scene = viewer.user_scn
    scene.ngeom = 0   # clear previous frame

    if not waypoints:
        return

    # Connecting line through all waypoints
    for i in range(len(waypoints) - 1):
        add_line(scene, waypoints[i], waypoints[i+1], LINE_THICKNESS, COLOR_LINE)
 
    # Spheres at each waypoint
    for i, wp in enumerate(waypoints):
        if i < wp_idx[0]:
            add_sphere(scene, wp, WP_SPHERE_RADIUS, COLOR_WP_DONE)
        elif i == wp_idx[0]:
            add_sphere(scene, wp, WP_SPHERE_RADIUS * 1.4, COLOR_CURRENT_WP)
        else:
            add_sphere(scene, wp, WP_SPHERE_RADIUS, COLOR_WP)
 
    # Big sphere at the final target
    add_sphere(scene, target_world, TARGET_RADIUS, np.array([1.0, 0.1, 0.1, 0.4]))
 
    # Yellow trail of where the palm has actually gone
    for p in palm_trail[-100:]:
        add_sphere(scene, p, 0.005, COLOR_TRAIL)
 
# ── Episode state ─────────────────────────────────────────────────────────────
target_world = np.zeros(3)
waypoints    = []
wp_idx       = [0]
last_palm    = [None]    # for stuck detection
stuck_steps  = [0]
ep_count     = [0]
do_new       = [True]
 
def new_episode():
    global target_world, waypoints
    target_world = np.random.uniform(TARGET_LO, TARGET_HI)
    teleport_cylinder(target_world)
    palm_now  = data.site_xpos[PALM_SITE].copy()
    waypoints = plan_line(palm_now, target_world)
    wp_idx[0] = 0
    ep_count[0] += 1
    palm_trail.clear()
    last_palm[0]   = None
    stuck_steps[0] = 0
    print(f"\n[EP {ep_count[0]}] target=({target_world[0]:+.2f},{target_world[1]:+.2f},"
          f"{target_world[2]:+.2f})  palm=({palm_now[0]:+.2f},{palm_now[1]:+.2f},"
          f"{palm_now[2]:+.2f})  waypoints={len(waypoints)}")
 
def on_key(key):
    if key == 32:
        do_new[0] = True
 
step_count = 0
sim_time   = 0.0
last_print = 0.0
 
with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as v:
    t0 = time.time()
    while v.is_running():
        if do_new[0]:
            new_episode()
            do_new[0] = False
 
        wall = time.time() - t0
        if wall - sim_time > 0.05:
            sim_time = wall - 0.05
 
        while sim_time < wall:
            if waypoints:
                palm = data.site_xpos[PALM_SITE].copy()
 
                # ── Skip-ahead: advance past any waypoints already within tolerance
                # (the line is straight so if palm is near wp[i+1], no point in stopping at wp[i])
                while (wp_idx[0] < len(waypoints) - 1 and
                       np.linalg.norm(waypoints[wp_idx[0]] - palm) < ARRIVAL_TOL):
                    wp_idx[0] += 1
 
                # ── Stuck detection: if palm hasn't moved much for STUCK_LIMIT steps,
                # force-advance the waypoint so we keep making progress
                STUCK_LIMIT = 20
                STUCK_DELTA = 0.003   # 3mm
                if last_palm[0] is not None:
                    if np.linalg.norm(palm - last_palm[0]) < STUCK_DELTA:
                        stuck_steps[0] += 1
                    else:
                        stuck_steps[0] = 0
                last_palm[0] = palm
 
                if stuck_steps[0] >= STUCK_LIMIT:
                    if wp_idx[0] < len(waypoints) - 1:
                        wp_idx[0] += 1
                        print(f"  [STUCK] skipping to wp {wp_idx[0]+1}/{len(waypoints)}")
                        stuck_steps[0] = 0
                    else:
                        # Stuck on the final waypoint — give up and start a new episode
                        final_dist = np.linalg.norm(target_world - palm)
                        print(f"[EP {ep_count[0]}] STUCK on final wp  dist={final_dist:.3f} — new episode")
                        time.sleep(0.3)
                        do_new[0] = True
                        stuck_steps[0] = 0
                        # Skip rest of this control step
                        freeze_body()
                        pin_cylinder()
                        mujoco.mj_step(model, data)
                        step_count += 1
                        sim_time   += model.opt.timestep
                        continue
 
                # ── Drive IK toward current waypoint
                wp = waypoints[wp_idx[0]]
                ik_step(wp)
 
                # Final waypoint reached cleanly
                if (wp_idx[0] == len(waypoints) - 1 and
                    np.linalg.norm(wp - palm) < ARRIVAL_TOL):
                    final_dist = np.linalg.norm(target_world - palm)
                    print(f"[EP {ep_count[0]}] DONE  final_dist={final_dist:.3f}")
                    time.sleep(0.5)
                    do_new[0] = True
 
            freeze_body()           # pin body AFTER step to override physics drift
            pin_cylinder()          # cylinder ignores gravity
            mujoco.mj_step(model, data)
            step_count += 1
            sim_time   += model.opt.timestep
 
        # Sample palm position for trail (every viewer frame)
        palm_trail.append(data.site_xpos[PALM_SITE].copy())
        update_visualization(v)
        v.sync()
 
        if time.time() - last_print > 0.5:
            last_print = time.time()
            palm = data.site_xpos[PALM_SITE].copy()
            if waypoints:
                wp = waypoints[wp_idx[0]]
                print(f"  wp {wp_idx[0]+1}/{len(waypoints)}  "
                      f"palm=({palm[0]:+.2f},{palm[1]:+.2f},{palm[2]:+.2f})  "
                      f"to_wp={np.linalg.norm(wp-palm):.3f}  "
                      f"to_target={np.linalg.norm(target_world-palm):.3f}")
 

