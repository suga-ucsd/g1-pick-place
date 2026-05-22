"""
visual_servo.py — Ground-truth orientation matching pipeline.

The "visual" part of the name is now legacy: vision is used only for
display, not control.  Cylinder pose is read directly from MuJoCo
(data.body("red_block").xmat) — the wrist orientation PID drives the
palm to match the cylinder's orientation analytically.

States (one-way):

  RAISE   Arm raises to a forward bent-elbow pose.  Walker stopped.
          → WALK after RAISE_STEPS sim steps.

  WALK    Walker drives toward cylinder, steering via pelvis-yaw.
          Reacher pre-aims at cylinder (clipped to safe range).
          → REACH when ||pelvis_xy - cylinder_xy|| < STOP_DIST.

  REACH   Walker stopped.  Reacher tracks grasp position (cyl + GRASP_OFFSET).
          GT orientation PIDs match palm pose to cylinder pose simultaneously.
          Press G to close gripper when in range.
          → WALK_BACK once grip is fully closed (palm locked from here on).

  WALK_BACK   Walker drives backward BACK_DIST m, palm fully frozen.
              → TURN.

  TURN        Rotator policy turns the robot right by TURN_ANGLE rad.
              → WALK_FORWARD.

  WALK_FORWARD  Walker drives forward FORWARD_DIST m.
                → DELIVER.

  DELIVER     Stopped.  Press G to open the gripper.

Press G to close/open grip, Space to reset, Q to quit.
"""

import json, time, argparse
from pathlib import Path
import cv2
import mujoco, mujoco.viewer
import numpy as np
from run import G1Controller, ONNXPolicy, set_armature
from cylinder_vision import (
    CylinderOrientationEstimator,
    _red_mask, _largest_contour, _pca_axis,
)

_parser = argparse.ArgumentParser()
_parser.add_argument("--no-vis", action="store_true",
                     help="Disable cv2 windows and camera rendering for speed")
VIS = not _parser.parse_args().no_vis

SCRIPT_DIR = Path(__file__).resolve().parent

# ── Spawn ─────────────────────────────────────────────────────────────────────
SPAWN_X      = -0.6
SPAWN_Y      =  0.0

GRASP_OFFSET    = np.array([0.0, 0.0, 0.0])
GRASP_THRESHOLD = 0.07

TARGET_ALPHA    = 0.005
ARM_MAX_DELTA   = 0.001
GRIP_SPEED      = 0.005

# ── State machine constants ───────────────────────────────────────────────────
RAISE_STEPS    = 1000       # ~1 s at dt=0.005
STOP_DIST      = 0.40      # WALK → REACH when pelvis within this of cylinder
RAISE_POSE     = np.array([0.25, -0.2, 0.25], dtype=np.float32)

# Carry phase (after grip closes)
BACK_DIST      = 0.10      # WALK_BACK travel distance (m)
TURN_ANGLE     = -np.pi/2  # TURN target yaw delta (negative = right)
FORWARD_DIST   = 0.30      # WALK_FORWARD travel distance (m)

# ── Wrist orientation PID gains (ground-truth pose matching) ──────────────────
# One PID per wrist joint.  Output is a *correction* added to current qpos
# each step, written directly to the actuator.
ORIENT_KP = 0.001
ORIENT_KI = 0.01
ORIENT_KD = 0.1

# ── Vision (display-only) ─────────────────────────────────────────────────────
VISION_EVERY = 4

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
    model, data, head_cam="head_cam", wrist_cam="wrist_cam",
    render_w=320, render_h=240,
)

# ── Joint caches ──────────────────────────────────────────────────────────────
wrist_joints = {
    "yaw":   "right_wrist_yaw_joint",
    "pitch": "right_wrist_pitch_joint",
    "roll":  "right_wrist_roll_joint",
}
DT = float(model.opt.timestep)

class PID:
    def __init__(self,kp,ki,kd,dt,clamp=2.0):
        self.kp=kp;self.ki=ki;self.kd=kd;self.dt=dt;self.clamp=clamp
        self.integral=0.0;self.prev_error=0.0
    def reset(self): self.integral=0.0;self.prev_error=0.0
    def update(self,error):
        self.integral=np.clip(self.integral+error*self.dt,-self.clamp,self.clamp)
        d=(error-self.prev_error)/self.dt;self.prev_error=error
        return self.kp*error+self.ki*self.integral+self.kd*d

orient_pids = {axis: PID(ORIENT_KP, ORIENT_KI, ORIENT_KD, DT)
               for axis in wrist_joints}

wrist_qpos_ids = {k: model.jnt_qposadr[model.joint(n).id]
                  for k, n in wrist_joints.items()}
wrist_act_ids  = {k: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                  for k, n in wrist_joints.items()}

# ── Coord helpers ─────────────────────────────────────────────────────────────
def quat_rotate(q,v):
    w,xyz=q[0],q[1:4];t=np.cross(xyz,v)*2
    return v+w*t+np.cross(xyz,t)

def world_to_pelvis(wp):
    pos,q=ctrl._get_base_pose()
    return quat_rotate(np.array([q[0],-q[1],-q[2],-q[3]]),wp-pos)

def world_dir_to_pelvis(wv):
    """Rotate a world-frame direction vector into pelvis frame (no translation)."""
    _,q=ctrl._get_base_pose()
    return quat_rotate(np.array([q[0],-q[1],-q[2],-q[3]]),wv)

def pelvis_yaw_now():
    _,pq=ctrl._get_base_pose()
    return np.arctan2(2*(pq[0]*pq[3]+pq[1]*pq[2]),1-2*(pq[2]**2+pq[3]**2))

def cylinder_in_wrist_fov():
    """Ground-truth projection check for the wrist-cam display badge."""
    w_id = estimator.wrist_cam_id
    if w_id < 0: return False
    cam_pos = data.cam_xpos[w_id].copy()
    R       = data.cam_xmat[w_id].reshape(3, 3)
    cyl_w   = data.body("red_block").xpos.copy()
    dir_cam = R.T @ (cyl_w - cam_pos)
    depth   = -dir_cam[2]
    if depth <= 0: return False
    px = estimator.wrist_K @ np.array([dir_cam[0]/depth, -dir_cam[1]/depth, 1.0])
    return (0 <= px[0] < estimator.W) and (0 <= px[1] < estimator.H)


# ── GT orientation matching ───────────────────────────────────────────────────
def compute_gt_wrist_targets():
    """
    Read cylinder world pose, compute pelvis-frame wrist target angles that
    align the palm to grasp the cylinder.

    Returns dict { "yaw","pitch","roll" : target_angle_rad }.
    """
    cyl_xmat       = data.body("red_block").xmat.reshape(3, 3)
    cyl_axis_world = cyl_xmat[:, 2]
    cyl_pos_world  = data.body("red_block").xpos.copy()

    # Cylinder length axis in pelvis frame, normalised, forced upward
    axis_pelvis = world_dir_to_pelvis(cyl_axis_world)
    axis_pelvis /= max(np.linalg.norm(axis_pelvis), 1e-6)
    if axis_pelvis[2] < 0: axis_pelvis = -axis_pelvis

    # Yaw: face cylinder horizontally
    palm_w   = data.site_xpos[ctrl.right_palm_site_id].copy()
    to_cyl_w = cyl_pos_world[:2] - palm_w[:2]
    desired_yaw = np.arctan2(to_cyl_w[1], to_cyl_w[0]) - pelvis_yaw_now()

    # Pitch: match cylinder forward/back lean.  Roll: match sideways lean.
    desired_pitch = np.arctan2(-axis_pelvis[0], axis_pelvis[2])
    desired_roll  = np.arctan2( axis_pelvis[1], axis_pelvis[2])

    return {"yaw": desired_yaw, "pitch": desired_pitch, "roll": desired_roll}


def apply_orient_pids(targets):
    """
    Run one PID step per wrist joint toward the target angles, write the
    corrected position directly to data.ctrl.  Call AFTER ctrl.apply_pd_control
    so the reacher policy's wrist commands get overridden.
    """
    currents = {}
    for axis, des in targets.items():
        aid = wrist_act_ids[axis]
        if aid < 0: continue
        cur = data.qpos[wrist_qpos_ids[axis]]
        err = (des - cur + np.pi) % (2*np.pi) - np.pi    # wrap to [-π, π]
        data.ctrl[aid] = cur + orient_pids[axis].update(err)
        currents[axis] = float(cur)
    return currents


# ── Wrist-view analysis (display only) ────────────────────────────────────────
def analyze_wrist_view(bgr_wrist):
    """
    Run mask + contour + PCA on the wrist frame purely for the debug overlay.
    Returns debug dict (or {} on no detection).
    """
    if bgr_wrist is None: return {}
    mask = _red_mask(bgr_wrist)
    cntr = _largest_contour(mask)
    if cntr is None: return {}
    H, W = bgr_wrist.shape[:2]
    centre, major, _, aspect = _pca_axis(cntr)
    return {"cx": float(centre[0]), "cy": float(centre[1]),
            "aspect": aspect, "area": cv2.contourArea(cntr),
            "cntr": cntr, "major": major, "W": W, "H": H}


# ── Spawn ─────────────────────────────────────────────────────────────────────
def spawn():
    mujoco.mj_resetData(model,data)
    data.qpos[0]=SPAWN_X;data.qpos[1]=SPAWN_Y;data.qpos[2]=0.76
    data.qpos[3:7]=[1,0,0,0]
    for name,val in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7+joint_names.index(name)]=val
    mujoco.mj_forward(model,data)

# ── State ─────────────────────────────────────────────────────────────────────
state         = ["RAISE"]
raise_counter = [0]
smoothed_tgt  = np.array([0.3,-0.2,0.2],dtype=np.float32)
grip_progress = [0.0]
grip_dir      = [0]
notified      = [False]
frozen        = [False]    # one-way: True once palm comes within GRASP_THRESHOLD
do_reset      = [False]
last_debug    = [{}]
last_wrist_bgr= [None]
last_in_fov   = [False]
fill_ratio    = [0.0]
last_gt_tgt   = [{"yaw":0.0,"pitch":0.0,"roll":0.0}]   # for debug panel
# Carry-phase tracking
back_start_xy    = [np.zeros(2)]
turn_start_yaw   = [0.0]
forward_start_xy = [np.zeros(2)]
frozen_wrist_ctrl = [{}]    # cached wrist actuator values once carrying

def full_reset():
    global smoothed_tgt
    spawn()
    ctrl.last_action[:]=0;ctrl.last_arm_action[:]=0
    ctrl.last_arm_target=ctrl._get_arm_joint_positions()+ctrl.arm_default_pos
    ctrl.frozen_arm_pos=None;ctrl.grip_closed=False
    ctrl.lin_vel_x=ctrl.lin_vel_y=ctrl.ang_vel_z=0.0
    ctrl.reach_active=True;ctrl.input_mode="reach"
    ctrl.reach_orientation[:]=0.0;ctrl.arm_max_delta=ARM_MAX_DELTA
    smoothed_tgt=np.array([0.3,-0.2,0.2],dtype=np.float32)
    ctrl.reach_target[:]=smoothed_tgt
    grip_progress[0]=0.0;grip_dir[0]=0;notified[0]=False;do_reset[0]=False
    frozen[0]=False
    last_debug[0]={};last_in_fov[0]=False; fill_ratio[0]=0.0
    state[0]="RAISE"; raise_counter[0]=0
    frozen_wrist_ctrl[0] = {}
    for pid in orient_pids.values(): pid.reset()
    print(f"\n[RESET → RAISE]  cylinder={data.body('red_block').xpos.round(3)}")

def on_key(key):
    if key==32: do_reset[0]=True
    if key == ord('G'):
        if state[0] == "DELIVER":
            grip_dir[0] = -1
            print("[GRIP] opening (deliver)")
        elif state[0] == "REACH" and frozen[0]:
            grip_dir[0] = 1
            print("[GRIP] closing (grasp)")

# ── Debug overlays ────────────────────────────────────────────────────────────
def annotate_wrist(bgr, debug):
    if bgr is None:
        v = np.zeros((estimator.H,estimator.W,3),np.uint8)
        cv2.putText(v,"wrist cam N/A",(20,v.shape[0]//2),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(80,80,80),1)
        return v

    vis = bgr.copy()
    H, W = vis.shape[:2]
    cv2.line(vis, (W//2-15, H//2), (W//2+15, H//2), (60,60,60), 1)
    cv2.line(vis, (W//2, H//2-15), (W//2, H//2+15), (60,60,60), 1)

    mask = _red_mask(bgr)
    tint = vis.copy(); tint[mask>0]=(180,180,0)
    vis = cv2.addWeighted(vis,0.7,tint,0.3,0)

    if debug and "cntr" in debug:
        cntr   = debug["cntr"]
        cx, cy = int(debug["cx"]), int(debug["cy"])
        major  = debug["major"]
        cv2.drawContours(vis,[cntr],-1,(0,255,0),2)
        ln = min(80, int(np.sqrt(debug["area"])*0.6))
        ex, ey = int(cx+major[0]*ln), int(cy+major[1]*ln)
        bx, by = int(cx-major[0]*ln), int(cy-major[1]*ln)
        cv2.line(vis, (bx,by), (ex,ey), (255,0,255), 2)
        cv2.circle(vis, (cx,cy), 6, (0,255,255), -1)
        cv2.putText(vis, f"area:{debug['area']:.0f}px²", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,255,200), 1)
        cv2.putText(vis, f"aspect:{debug['aspect']:.2f}", (8, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,255,200), 1)
    else:
        cv2.putText(vis, "NO DETECTION", (W//2-80, H//2-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    col = (0,255,0) if "cntr" in debug else (0,0,200)
    cv2.rectangle(vis, (0,0), (W-1,H-1), col, 3)
    cv2.putText(vis, "WRIST CAM (display only)", (8, H-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    fov_ok = last_in_fov[0]
    badge_col = (0,200,0) if fov_ok else (0,0,200)
    badge_txt = "GT FOV: IN" if fov_ok else "GT FOV: OUT"
    cv2.putText(vis, badge_txt, (W-130, H-30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, badge_col, 1)
    return vis


def annotate_head(bgr):
    if bgr is None:
        v = np.zeros((estimator.H,estimator.W,3),np.uint8)
        cv2.putText(v,"head cam N/A",(20,v.shape[0]//2),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(80,80,80),1)
        return v
    vis = bgr.copy()
    H, W = vis.shape[:2]
    mask = _red_mask(bgr)
    tint = vis.copy(); tint[mask>0]=(200,200,0)
    vis = cv2.addWeighted(vis,0.6,tint,0.4,0)
    cntr = _largest_contour(mask)
    if cntr is not None:
        cv2.drawContours(vis,[cntr],-1,(0,255,0),2)
    col = (0,255,0) if cntr is not None else (0,0,200)
    cv2.rectangle(vis,(0,0),(W-1,H-1),col,3)
    cv2.putText(vis,"HEAD CAM (display only)",(8,H-10),
                cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)
    return vis


def make_diag(W_total, st, gt_tgt, gt_cur):
    H_panel = 220
    p = np.zeros((H_panel, W_total, 3), np.uint8)

    sc={"RAISE":(255,180,0),"WALK":(0,180,255),"REACH":(0,255,100),
        "WALK_BACK":(180,140,255),"TURN":(220,100,200),
        "WALK_FORWARD":(180,140,255),"DELIVER":(140,255,140)}
    cv2.rectangle(p,(8,6),(180,32),sc.get(st,(160,160,160)),-1)
    cv2.putText(p,f"STATE: {st}",(12,26),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),2)

    orient_on = (st == "REACH")
    cv2.putText(p, ("GT ORIENT PID: ON" if orient_on else "GT ORIENT PID: off"),
                (200,26), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (100,255,100) if orient_on else (140,140,140), 1)

    # ── Fill ratio (display only) ─────────────────────────────────────────────
    fr_y0 = 42
    cv2.putText(p, "FILL", (12, fr_y0+18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
    fr_bx = 92; fr_bw = W_total - 92 - 12; fr_bh = 18
    cv2.rectangle(p,(fr_bx,fr_y0),(fr_bx+fr_bw,fr_y0+fr_bh),(40,40,40),-1)
    fr = float(min(fill_ratio[0], 1.0))
    cv2.rectangle(p,(fr_bx,fr_y0),(fr_bx+int(fr_bw*fr),fr_y0+fr_bh),
                  (0,180,220),-1)
    cv2.rectangle(p,(fr_bx,fr_y0),(fr_bx+fr_bw,fr_y0+fr_bh),(110,110,110),1)
    cv2.putText(p, f"{fr*100:.1f}%  (info only)",
                (fr_bx+fr_bw-150, fr_y0+14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255,255,255), 1)

    # ── Wrist target vs current (degrees) ────────────────────────────────────
    cv2.putText(p, "Wrist  target  →  current", (12, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    deg = np.degrees
    for i, axis in enumerate(["yaw","pitch","roll"]):
        y0 = 100 + i*32
        t  = float(gt_tgt.get(axis, 0.0))
        c  = float(gt_cur.get(axis, 0.0))
        err= ((t - c + np.pi) % (2*np.pi)) - np.pi
        cv2.putText(p, f"{axis.upper():5s}", (12, y0+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
        cv2.putText(p, f"{deg(t):+6.1f}°  →  {deg(c):+6.1f}°",
                    (100, y0+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,255), 1)
        ec = (60,255,60) if abs(deg(err))<3 else (60,200,255) if abs(deg(err))<10 else (60,60,255)
        cv2.putText(p, f"err {deg(err):+6.1f}°", (300, y0+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, ec, 1)
    return p


# ── Boot ──────────────────────────────────────────────────────────────────────
full_reset()
if VIS:
    cv2.namedWindow("Visual Servo",cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Visual Servo",660,460)

sim_time=0.0;ctrl_step=0
gt_cur = {"yaw":0.0,"pitch":0.0,"roll":0.0}

with mujoco.viewer.launch_passive(model,data,key_callback=on_key) as v:
    t0 = time.time()
    while v.is_running():
        if do_reset[0]: full_reset()
        wall = time.time()-t0
        if wall-sim_time>0.05: sim_time = wall-0.05

        # ── Vision tick (display only) ────────────────────────────────────────
        if VIS and ctrl_step % VISION_EVERY == 0:
            w_id = estimator.wrist_cam_id
            bgr_wrist = estimator._render(w_id) if w_id>=0 else None
            last_wrist_bgr[0] = bgr_wrist
            last_in_fov[0] = cylinder_in_wrist_fov()
            debug = analyze_wrist_view(bgr_wrist)
            last_debug[0] = debug
            fill_ratio[0] = (debug["area"]/(estimator.W*estimator.H)
                             if "area" in debug else 0.0)

        # ── Sim ───────────────────────────────────────────────────────────────
        while sim_time < wall:
            cyl_w  = data.body("red_block").xpos.copy()
            palm_w = data.site_xpos[ctrl.right_palm_site_id].copy()
            goal_world = cyl_w + GRASP_OFFSET

            # State transitions
            if state[0] == "RAISE":
                raise_counter[0] += 1
                if raise_counter[0] >= RAISE_STEPS:
                    state[0] = "WALK"
                    ctrl.lin_vel_x = 0.6
                    ctrl.lin_vel_y = 0.2
                    print(f"[RAISE → WALK]")

            elif state[0] == "WALK":
                d_pelvis = float(np.linalg.norm(cyl_w[:2] - data.qpos[:2]))
                if d_pelvis < STOP_DIST:
                    ctrl.lin_vel_x = ctrl.lin_vel_y = ctrl.ang_vel_z = 0.0
                    state[0] = "REACH"
                    for pid in orient_pids.values(): pid.reset()
                    print(f"[WALK → REACH]  pelvis_dist={d_pelvis:.3f}m")

            elif state[0] == "REACH":
                # Transition once grip is fully closed
                if grip_progress[0] >= 1.0 and grip_dir[0] == 0:
                    # Cache wrist actuator commands so we can re-write them
                    # every step in the carry states (palm fully frozen).
                    frozen_wrist_ctrl[0] = {
                        axis: float(data.ctrl[wrist_act_ids[axis]])
                        for axis in wrist_joints
                    }
                    state[0] = "WALK_BACK"
                    back_start_xy[0] = data.qpos[:2].copy()
                    ctrl.lin_vel_x = -0.6
                    print(f"[REACH → WALK_BACK]  grip closed, palm locked")

            elif state[0] == "WALK_BACK":
                d_back = float(np.linalg.norm(data.qpos[:2] - back_start_xy[0]))
                if d_back >= BACK_DIST:
                    ctrl.lin_vel_x = 0.0
                    ctrl.ang_vel_z = -0.8     # turn right
                    turn_start_yaw[0] = pelvis_yaw_now()
                    state[0] = "TURN"
                    print(f"[WALK_BACK → TURN]  walked {d_back:.3f}m")

            elif state[0] == "TURN":
                dyaw = (pelvis_yaw_now() - turn_start_yaw[0] + np.pi) % (2*np.pi) - np.pi
                if dyaw <= TURN_ANGLE:    # both negative; reached -π/2
                    ctrl.ang_vel_z = 0.0
                    ctrl.lin_vel_x = 0.6
                    forward_start_xy[0] = data.qpos[:2].copy()
                    state[0] = "WALK_FORWARD"
                    print(f"[TURN → WALK_FORWARD]  yaw delta={np.degrees(dyaw):.1f}°")

            elif state[0] == "WALK_FORWARD":
                d_fwd = float(np.linalg.norm(data.qpos[:2] - forward_start_xy[0]))
                if d_fwd >= FORWARD_DIST:
                    ctrl.lin_vel_x = 0.0
                    state[0] = "DELIVER"
                    print(f"[WALK_FORWARD → DELIVER]  walked {d_fwd:.3f}m — press G to open")

            # Walker steering (WALK only — search-and-approach phase)
            if state[0] == "WALK":
                to_cyl  = cyl_w[:2] - data.qpos[:2]
                ang_err = (np.arctan2(to_cyl[1], to_cyl[0]) - pelvis_yaw_now()
                           + np.pi) % (2*np.pi) - np.pi
                ctrl.ang_vel_z = float(np.clip(ang_err*1.5, -1.0, 1.0))

            # Reacher target (position)
            if state[0] == "RAISE":
                desired_p = RAISE_POSE
            elif state[0] == "WALK":
                desired_p = world_to_pelvis(cyl_w)
                desired_p = np.clip(desired_p, [-0.3,-0.6,-0.4], [0.6,0.3,0.6])
            else:  # REACH and all carry phases
                desired_p = world_to_pelvis(goal_world)

            # Reacher target: stop updating once frozen so the arm holds in place
            if not frozen[0]:
                smoothed_tgt += TARGET_ALPHA * (desired_p.astype(np.float32) - smoothed_tgt)
            ctrl.reach_target[:] = smoothed_tgt

            # Choose locomotion policy: rotator during TURN, walker otherwise.
            # Done by temporarily swapping ctrl.walker_policy (cleanest way to
            # use ctrl.step() unchanged for the arm-reacher overlay).
            if state[0] == "TURN":
                _saved = ctrl.walker_policy
                ctrl.walker_policy = ctrl.rotator_policy
                target_pos = ctrl.step()
                ctrl.walker_policy = _saved
            else:
                target_pos = ctrl.step()

            # Set frozen + in-range notification (REACH only)
            if state[0] == "REACH":
                p_err = float(np.linalg.norm(palm_w - goal_world))
                if p_err < GRASP_THRESHOLD and not frozen[0]:
                    frozen[0] = True
                    print(f"[FROZEN] palm_err={p_err:.3f}m — arm held, press G")
                if p_err < GRASP_THRESHOLD and not notified[0]:
                    print(f"[IN RANGE] palm_err={p_err:.3f}m — press G")
                    notified[0] = True
                elif p_err >= GRASP_THRESHOLD:
                    notified[0] = False

            ctrl.apply_pd_control(target_pos)

            # ── AFTER apply_pd_control so these aren't overwritten ────────────
            # Grip — interpolated finger commands
            if grip_dir[0] != 0:
                grip_progress[0] = float(np.clip(
                    grip_progress[0] + grip_dir[0]*GRIP_SPEED, 0.0, 1.0))
                if grip_progress[0] >= 1.0: grip_dir[0] = 0
                if grip_progress[0] <= 0.0: grip_dir[0] = 0
            for act_id, closed_val in ctrl.right_finger_actuators:
                data.ctrl[act_id] = closed_val * grip_progress[0]

            # GT orientation PIDs (REACH only).  Targets frozen on lock-in.
            if state[0] == "REACH":
                if not frozen[0]:
                    last_gt_tgt[0] = compute_gt_wrist_targets()
                gt_cur_now = apply_orient_pids(last_gt_tgt[0])
                gt_cur.update(gt_cur_now)

            # Carry phases: re-write cached wrist actuator values every step
            # so the policies running for legs can't disturb the palm.
            if state[0] in ("WALK_BACK","TURN","WALK_FORWARD","DELIVER"):
                for axis, val in frozen_wrist_ctrl[0].items():
                    aid = wrist_act_ids[axis]
                    if aid >= 0:
                        data.ctrl[aid] = val

            mujoco.mj_step(model, data)
            ctrl_step += 1; sim_time += model.opt.timestep

        # ── Debug window ──────────────────────────────────────────────────────
        if VIS:
            bgr_head = (estimator._render(estimator.head_cam_id)
                        if estimator.head_cam_id>=0 else None)
            ann_head  = annotate_head(bgr_head)
            ann_wrist = annotate_wrist(last_wrist_bgr[0], last_debug[0])

            top  = np.hstack([ann_head, ann_wrist])
            diag = make_diag(top.shape[1], state[0], last_gt_tgt[0], gt_cur)
            divider = np.full((4, top.shape[1], 3), 50, np.uint8)
            display = np.vstack([top, divider, diag])

            cv2.imshow("Visual Servo", display)
            if cv2.waitKey(1) in (ord('q'),27): break
        v.sync()

if VIS:
    cv2.destroyAllWindows()
