"""
visual_servo.py — State-managed visual servoing pipeline.

States (one-way except internal logic):

  RAISE   Arm raises to a forward bent-elbow pose so the wrist cam can
          see the cylinder and the arm clears the table.  Walker stopped.
          → WALK after RAISE_STEPS sim steps.

  WALK    Walker drives toward cylinder, steering via pelvis-yaw.
          Reacher pre-aims at cylinder (clipped to safe range).  VS off.
          → REACH when pelvis is within STOP_DIST of the cylinder.

  REACH   Walker stopped.  Reacher tracks grasp position
          (cylinder + GRASP_OFFSET) so palm gets as close as possible.
          VS still off — we want pose first, then orientation.
          → SERVO when ||palm - goal|| < PALM_REACH_OK
                  AND wrist-cam fill ratio > FILL_RATIO_STOP (extra check).

  SERVO   Reacher keeps tracking the (possibly moving) cylinder.
          Visual servo runs: image errors drive wrist pitch/roll/yaw.

Press G to close/open grip (works any state), Space to reset, Q to quit.
"""

import json, time
from pathlib import Path
import cv2
import mujoco, mujoco.viewer
import numpy as np
from run import G1Controller, ONNXPolicy, set_armature
from cylinder_vision import (
    CylinderOrientationEstimator,
    _red_mask, _largest_contour, _pca_axis,
)

SCRIPT_DIR = Path(__file__).resolve().parent

# ── Spawn / phases ────────────────────────────────────────────────────────────
SPAWN_X      = -0.6
SPAWN_Y      =  0.0

# Walker stops one-way when cylinder contour fills more than this fraction
# of the wrist camera image (area-based).  Once stopped, never restarts.
FILL_RATIO_STOP = 0.20

GRASP_OFFSET    = np.array([0.0, 0.0, 0.0])
GRASP_THRESHOLD = 0.06

TARGET_ALPHA    = 0.005
ARM_MAX_DELTA   = 0.001
GRIP_SPEED      = 0.005

# ── State machine constants ───────────────────────────────────────────────────
# RAISE: hold for this many sim steps before transitioning to WALK
RAISE_STEPS    = 1000    # ~1 s at dt=0.005
# WALK → REACH trigger: pelvis world-distance to cylinder (hardcoded)
STOP_DIST      = 0.45
# REACH → SERVO trigger: palm world-distance to grasp goal
PALM_REACH_OK  = 0.05
# Target pelvis-relative palm position during RAISE: forward, slight right,
# slightly elevated.  Produces ~right-angle elbow with palm facing forward.
RAISE_POSE     = np.array([0.25, -0.2, 0.25], dtype=np.float32)

# ── Visual servoing gains (tune these per-axis) ───────────────────────────────
# Inputs are unit-less:
#   yaw/pitch err ∈ [-0.5, 0.5]   (normalised by frame width/height)
#   roll      err ∈ [-π/2, π/2]   (radians)
# Output is a *delta* added to the current wrist angle each step.
VS_GAINS = {
    "yaw":   {"kp": 0.0005, "ki": 0.0, "kd": 0.01, "sign": +1},
    "pitch": {"kp": 0.0005, "ki": 0.0, "kd": 0.01, "sign": +1},
    "roll":  {"kp": 0.0005, "ki": 0.0, "kd": 0.01, "sign": +1},
}

# Per-step clamp on the command delta (radians)
VS_MAX_DELTA = 0.015

VISION_EVERY = 4   # sim steps between vision updates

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

vs_pids = {
    axis: PID(g["kp"], g["ki"], g["kd"], DT)
    for axis, g in VS_GAINS.items()
}

# Persistent target angle per wrist joint — accumulates VS deltas,
# re-applied every sim step so the reacher policy can't overwrite it.
vs_target = {"yaw": None, "pitch": None, "roll": None}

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

def pelvis_yaw_now():
    _,pq=ctrl._get_base_pose()
    return np.arctan2(2*(pq[0]*pq[3]+pq[1]*pq[2]),1-2*(pq[2]**2+pq[3]**2))

def cylinder_in_wrist_fov():
    """
    Ground-truth check: project cylinder world position through the wrist
    camera's intrinsics + extrinsics.  Returns True only if the cylinder
    is in front of the camera AND its projection falls inside the image.
    """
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

# ── Visual servoing core ──────────────────────────────────────────────────────
def compute_vs_errors(bgr_wrist):
    """
    Extract image-space errors from the wrist camera frame.
    Returns (errors_dict, debug_info_dict) or (None, {}) on no detection.
    """
    if bgr_wrist is None:
        return None, {}

    mask = _red_mask(bgr_wrist)
    cntr = _largest_contour(mask)
    if cntr is None:
        return None, {}

    H, W = bgr_wrist.shape[:2]
    centre, major, _, aspect = _pca_axis(cntr)
    cx, cy = float(centre[0]), float(centre[1])

    angle = np.arctan2(major[1], major[0])
    a2 = 2*angle
    temp_ang = 0
    err_roll = 0.5 * np.arctan2(np.sin(a2 - temp_ang), np.cos(a2 - temp_ang))

    err_yaw   = (cx - W/2) / W
    err_pitch = (cy - H/2) / H

    errors = {"yaw": err_yaw, "pitch": err_pitch, "roll": err_roll}
    debug  = {"cx": cx, "cy": cy, "angle": angle, "aspect": aspect,
              "area": cv2.contourArea(cntr), "cntr": cntr,
              "major": major, "W": W, "H": H}
    return errors, debug


def apply_vs(errors):
    """Update persistent wrist target angles based on image errors."""
    deltas = {}
    for axis, err in errors.items():
        if vs_target[axis] is None:
            vs_target[axis] = float(data.qpos[wrist_qpos_ids[axis]])

        sign = VS_GAINS[axis]["sign"]
        out  = sign * vs_pids[axis].update(err)
        out  = float(np.clip(out, -VS_MAX_DELTA, VS_MAX_DELTA))
        vs_target[axis] += out
        deltas[axis] = out
    return deltas


def write_vs_targets():
    """Write persistent vs_target angles to wrist actuators, every sim step."""
    for axis, tgt in vs_target.items():
        if tgt is None: continue
        aid = wrist_act_ids[axis]
        if aid < 0: continue
        data.ctrl[aid] = tgt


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
state         = ["RAISE"]     # RAISE → WALK → REACH → SERVO
raise_counter = [0]
smoothed_tgt  = np.array([0.3,-0.2,0.2],dtype=np.float32)
grip_progress = [0.0]
grip_dir      = [0]
notified      = [False]
do_reset      = [False]
last_errors   = [{}]
last_deltas   = [{}]
last_debug    = [{}]
last_wrist_bgr= [None]
last_in_fov   = [False]
fill_ratio    = [0.0]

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
    last_errors[0]={};last_deltas[0]={};last_debug[0]={}
    last_in_fov[0]=False; fill_ratio[0]=0.0
    state[0]="RAISE"; raise_counter[0]=0
    for pid in vs_pids.values(): pid.reset()
    for k in vs_target: vs_target[k] = None
    print(f"\n[RESET → RAISE]  cylinder={data.body('red_block').xpos.round(3)}")

def on_key(key):
    if key==32: do_reset[0]=True
    if key==ord('G'):
        if grip_dir[0]<=0: grip_dir[0]=1; print("[GRIP] closing")
        else: grip_dir[0]=-1; print("[GRIP] opening")

# ── Debug overlays ────────────────────────────────────────────────────────────
def annotate_wrist(bgr, debug, errors, deltas):
    if bgr is None:
        v = np.zeros((estimator.H,estimator.W,3),np.uint8)
        cv2.putText(v,"wrist cam N/A",(20,v.shape[0]//2),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(80,80,80),1)
        return v

    vis = bgr.copy()
    H, W = vis.shape[:2]

    cv2.line(vis, (W//2-15, H//2), (W//2+15, H//2), (60,60,60), 1)
    cv2.line(vis, (W//2, H//2-15), (W//2, H//2+15), (60,60,60), 1)
    cv2.line(vis, (W//2, 0), (W//2, H), (40,40,40), 1)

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
        cv2.arrowedLine(vis, (cx,cy), (W//2,H//2),
                        (0,200,255), 1, tipLength=0.2)

        for i,(k,v) in enumerate(errors.items()):
            color = (60,255,60) if abs(v)<0.05 else (60,200,255) if abs(v)<0.15 else (60,60,255)
            cv2.putText(vis, f"err_{k:5s}: {v:+.3f}", (8, 18+i*18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        for i,(k,v) in enumerate(deltas.items()):
            cv2.putText(vis, f"d{k:5s}: {v:+.4f}", (W-130, 18+i*18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,200,255), 1)
    else:
        cv2.putText(vis, "NO DETECTION", (W//2-80, H//2-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    col = (0,255,0) if "cntr" in debug else (0,0,200)
    cv2.rectangle(vis, (0,0), (W-1,H-1), col, 3)
    cv2.putText(vis, "WRIST CAM (servoing)", (8, H-10),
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
    cv2.putText(vis,"HEAD CAM (reference)",(8,H-10),
                cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)
    return vis


def make_diag(W_total, st, errors, deltas):
    H_panel = 250
    p = np.zeros((H_panel, W_total, 3), np.uint8)

    sc={"RAISE":(255,180,0),"WALK":(0,180,255),
        "REACH":(0,220,180),"SERVO":(0,255,100)}
    cv2.rectangle(p,(8,6),(180,32),sc.get(st,(160,160,160)),-1)
    cv2.putText(p,f"STATE: {st}",(12,26),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),2)

    title = ("VS ACTIVE" if (errors and st=="SERVO")
             else "VS off (only runs in SERVO)" if st!="SERVO"
             else "VS waiting (no FOV/detection)")
    cv2.putText(p,title,(200,26),cv2.FONT_HERSHEY_SIMPLEX,0.55,(100,255,255),1)

    # ── Fill ratio bar (drives WALK→REACH) ───────────────────────────────────
    fr_y0 = 42
    cv2.putText(p, "FILL", (12, fr_y0+18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
    fr_bx = 92; fr_bw = W_total - 92 - 12; fr_bh = 22
    cv2.rectangle(p,(fr_bx,fr_y0),(fr_bx+fr_bw,fr_y0+fr_bh),(40,40,40),-1)
    fr = float(min(fill_ratio[0], 1.0))
    fill_col = (0,200,0) if fr > FILL_RATIO_STOP else (0,180,220)
    cv2.rectangle(p,(fr_bx,fr_y0),(fr_bx+int(fr_bw*fr),fr_y0+fr_bh),fill_col,-1)
    tx = fr_bx + int(fr_bw * FILL_RATIO_STOP)
    cv2.line(p,(tx,fr_y0-3),(tx,fr_y0+fr_bh+3),(255,200,0),2)
    cv2.rectangle(p,(fr_bx,fr_y0),(fr_bx+fr_bw,fr_y0+fr_bh),(110,110,110),1)
    cv2.putText(p, f"{fr*100:.1f}% / {FILL_RATIO_STOP*100:.0f}%",
                (fr_bx+fr_bw-100, fr_y0+16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

    # Error bars
    bar_x0   = 12
    bar_w    = W_total - 24
    label_w  = 80
    for i,axis in enumerate(["yaw","pitch","roll"]):
        y0 = 86 + i*48
        cv2.putText(p, axis.upper(), (bar_x0, y0+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

        err = errors.get(axis, 0.0) if errors else 0.0
        if axis == "roll":
            norm = err / (np.pi/2)
        else:
            norm = err / 0.5
        norm = float(np.clip(norm, -1.0, 1.0))

        bx = bar_x0 + label_w; bw = bar_w - label_w - 10; by = y0; bh = 26
        cv2.rectangle(p,(bx,by),(bx+bw,by+bh),(40,40,40),-1)
        cv2.line(p,(bx+bw//2,by-2),(bx+bw//2,by+bh+2),(120,120,120),1)
        cx_bar = bx + bw//2
        fill_w = int(abs(norm) * bw/2)
        if norm >= 0:
            cv2.rectangle(p,(cx_bar,by+3),(cx_bar+fill_w,by+bh-3),(0,200,200),-1)
        else:
            cv2.rectangle(p,(cx_bar-fill_w,by+3),(cx_bar,by+bh-3),(0,200,200),-1)
        cv2.rectangle(p,(bx,by),(bx+bw,by+bh),(110,110,110),1)

        unit = "rad" if axis == "roll" else ""
        cv2.putText(p, f"{err:+.3f}{unit}", (bx+bw-90, by+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        d = deltas.get(axis, 0.0)
        cv2.putText(p, f"Δ{d:+.4f}", (bx+10, by+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,255), 1)

    return p


# ── Boot ──────────────────────────────────────────────────────────────────────
full_reset()
cv2.namedWindow("Visual Servo",cv2.WINDOW_NORMAL)
cv2.resizeWindow("Visual Servo",660,480)

sim_time=0.0;ctrl_step=0

with mujoco.viewer.launch_passive(model,data,key_callback=on_key) as v:
    t0 = time.time()
    while v.is_running():
        if do_reset[0]: full_reset()
        wall = time.time()-t0
        if wall-sim_time>0.05: sim_time = wall-0.05

        # ── Vision tick ───────────────────────────────────────────────────────
        run_vs_now = False
        if ctrl_step % VISION_EVERY == 0:
            w_id = estimator.wrist_cam_id
            bgr_wrist = estimator._render(w_id) if w_id>=0 else None
            last_wrist_bgr[0] = bgr_wrist

            in_fov = cylinder_in_wrist_fov()
            last_in_fov[0] = in_fov

            if in_fov:
                errors, debug = compute_vs_errors(bgr_wrist)
            else:
                errors, debug = None, {}
            last_errors[0] = errors or {}
            last_debug[0]  = debug or {}
            run_vs_now = errors is not None

            if debug and "area" in debug:
                fill_ratio[0] = debug["area"] / (estimator.W * estimator.H)
            else:
                fill_ratio[0] = 0.0

        # ── Sim ───────────────────────────────────────────────────────────────
        while sim_time < wall:
            cyl_w  = data.body("red_block").xpos.copy()
            palm_w = data.site_xpos[ctrl.right_palm_site_id].copy()
            goal_world = cyl_w + GRASP_OFFSET

            # ── State transitions (the ones that fire per sim step) ──────────
            if state[0] == "RAISE":
                raise_counter[0] += 1
                if raise_counter[0] >= RAISE_STEPS:
                    state[0] = "WALK"
                    ctrl.lin_vel_x = 0.6
                    ctrl.lin_vel_y = 0.2

                    print(f"[RAISE → WALK]  starting walk")

            elif state[0] == "WALK":
                d_pelvis = float(np.linalg.norm(cyl_w[:2] - data.qpos[:2]))
                if d_pelvis < STOP_DIST:
                    ctrl.lin_vel_x = ctrl.lin_vel_y = ctrl.ang_vel_z = 0.0
                    state[0] = "REACH"
                    print(f"[WALK → REACH]  pelvis_dist={d_pelvis:.3f}m")

            elif state[0] == "REACH":
                p_err = float(np.linalg.norm(palm_w - goal_world))
                # print(p_err)
                # Require BOTH: palm close enough AND wrist cam confirms fill.
                # print(fill_ratio[0])
                if p_err < PALM_REACH_OK: #and fill_ratio[0] > FILL_RATIO_STOP:
                    state[0] = "SERVO"
                    print(f"[REACH → SERVO]  palm_err={p_err:.3f}m  "
                          f"fill={fill_ratio[0]:.2%}")

            # ── Walker steering (WALK only) ──────────────────────────────────
            if state[0] == "WALK":
                to_cyl  = cyl_w[:2] - data.qpos[:2]
                ang_err = (np.arctan2(to_cyl[1], to_cyl[0]) - pelvis_yaw_now()
                           + np.pi) % (2*np.pi) - np.pi
                ctrl.ang_vel_z = float(np.clip(ang_err*1.5, -1.0, 1.0))

            # ── Reacher target depends on state ──────────────────────────────
            if state[0] == "RAISE":
                desired_p = RAISE_POSE
            elif state[0] == "WALK":
                desired_p = world_to_pelvis(cyl_w)
                desired_p = np.clip(desired_p, [-0.3,-0.6,-0.4], [0.6,0.3,0.6])
            else:  # REACH, SERVO
                desired_p = world_to_pelvis(goal_world)
                # desired_p = np.clip(desired_p, [-0.3,-0.6,-0.4], [0.6,0.3,0.6])

            smoothed_tgt += TARGET_ALPHA * (desired_p.astype(np.float32) - smoothed_tgt)
            ctrl.reach_target[:] = smoothed_tgt

            target_pos = ctrl.step()

            # ── Grip (works any state) ────────────────────────────────────────
            if grip_dir[0] != 0:
                grip_progress[0] = float(np.clip(
                    grip_progress[0] + grip_dir[0]*GRIP_SPEED, 0.0, 1.0))
                if grip_progress[0] >= 1.0: grip_dir[0] = 0
                if grip_progress[0] <= 0.0: grip_dir[0] = 0
            for act_id, closed_val in ctrl.right_finger_actuators:
                data.ctrl[act_id] = closed_val * grip_progress[0]

            # ── In-range hint (SERVO only) ───────────────────────────────────
            if state[0] == "SERVO":
                p_err = float(np.linalg.norm(palm_w - goal_world))
                if p_err < GRASP_THRESHOLD and not notified[0]:
                    print(f"[IN RANGE] palm_err={p_err:.3f}m — press G")
                    notified[0] = True
                elif p_err >= GRASP_THRESHOLD:
                    notified[0] = False

            ctrl.apply_pd_control(target_pos)
            # ── Visual servo: only in SERVO state, only when wrist FOV is in ─
            if state[0] == "SERVO":
                if run_vs_now and last_errors[0]:
                    last_deltas[0] = apply_vs(last_errors[0])
                if last_in_fov[0]:
                    write_vs_targets()
            mujoco.mj_step(model, data)
            ctrl_step += 1; sim_time += model.opt.timestep

        # ── Debug window ──────────────────────────────────────────────────────
        bgr_head = (estimator._render(estimator.head_cam_id)
                    if estimator.head_cam_id>=0 else None)
        ann_head  = annotate_head(bgr_head)
        ann_wrist = annotate_wrist(last_wrist_bgr[0],
                                    last_debug[0],
                                    last_errors[0],
                                    last_deltas[0])

        top  = np.hstack([ann_head, ann_wrist])
        diag = make_diag(top.shape[1], state[0],
                         last_errors[0], last_deltas[0])
        divider = np.full((4, top.shape[1], 3), 50, np.uint8)
        display = np.vstack([top, divider, diag])

        cv2.imshow("Visual Servo", display)
        if cv2.waitKey(1) in (ord('q'),27): break
        v.sync()

cv2.destroyAllWindows()
