"""
vision_controller.py  —  Pose-matching pick

We already know the cylinder's full 6-DoF pose from MuJoCo (no vision
needed for control), so the wrist PID directly matches the palm
orientation to the cylinder's orientation matrix.

Cameras are kept ONLY for the debug visualization — they don't drive
any control logic.

States:
  WALK   Walking toward cylinder, arm raised and pre-aimed
  REACH  Within REACH_DIST — body locked, palm tracks cylinder pose
  GRAB   Palm close enough — press G to close gripper

How palm-to-cylinder pose matching works
─────────────────────────────────────────
Cylinder length axis Z is read from data.body("red_block").xmat.
Transformed into pelvis frame, it gives us three wrist joint targets:

  wrist_yaw   = atan2(palm→cyl direction in pelvis XY)
                  → palm faces the cylinder horizontally
  wrist_pitch = atan2(-axis.x, axis.z)
                  → tilts palm to match forward/back lean of cylinder
  wrist_roll  = atan2( axis.y, axis.z)
                  → rolls palm to match sideways lean of cylinder

For a vertical cylinder all three resolve to: palm horizontal, facing it.
For any tilt, the palm tilts with it so the fingers wrap correctly.
"""

import json, time
from pathlib import Path
import cv2
import mujoco, mujoco.viewer
import numpy as np
from run import G1Controller, ONNXPolicy, set_armature
from cylinder_vision import (
    CylinderOrientationEstimator,
    _red_mask, _largest_contour, _pca_axis, _backproject_ray,
)

SCRIPT_DIR = Path(__file__).resolve().parent

# ── Tuning ────────────────────────────────────────────────────────────────────
SPAWN_X         = -0.7
SPAWN_Y         =  0.0

REACH_DIST      = 0.45       # stop walking when this close (XY, m)
GRASP_OFFSET    = np.array([0.0, 0.0, 0.0])
GRASP_THRESHOLD = 0.06

TARGET_ALPHA    = 0.0005
ARM_MAX_DELTA   = 0.001
GRIP_SPEED      = 0.005

WRIST_KP, WRIST_KI, WRIST_KD = 3.0, 0.01, 0.5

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

# Cameras (for debug view only)
estimator = CylinderOrientationEstimator(
    model, data,
    head_cam="head_cam", wrist_cam="wrist_cam",
    render_w=320, render_h=240,
)

# ── Joint caches ──────────────────────────────────────────────────────────────
FREEZE_PATS = ["hip","knee","ankle","waist"]
freeze_idx  = [i for i,n in enumerate(joint_names)
               if any(p in n for p in FREEZE_PATS)]

wrist_joints   = ["right_wrist_pitch_joint",
                  "right_wrist_roll_joint",
                  "right_wrist_yaw_joint"]
DT             = float(model.opt.timestep)

class PID:
    def __init__(self,kp,ki,kd,dt,clamp=2.0):
        self.kp=kp;self.ki=ki;self.kd=kd;self.dt=dt;self.clamp=clamp
        self.integral=0.0;self.prev_error=0.0
    def reset(self): self.integral=0.0;self.prev_error=0.0
    def update(self,error):
        self.integral=np.clip(self.integral+error*self.dt,-self.clamp,self.clamp)
        d=(error-self.prev_error)/self.dt;self.prev_error=error
        return self.kp*error+self.ki*self.integral+self.kd*d

wrist_pids     = {n:PID(WRIST_KP,WRIST_KI,WRIST_KD,DT) for n in wrist_joints}
wrist_qpos_ids = {n:model.jnt_qposadr[model.joint(n).id] for n in wrist_joints}
wrist_act_ids  = {n:mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_ACTUATOR,n)
                  for n in wrist_joints}

# ── Coord helpers ─────────────────────────────────────────────────────────────
def quat_rotate(q,v):
    w,xyz=q[0],q[1:4];t=np.cross(xyz,v)*2
    return v+w*t+np.cross(xyz,t)

def world_to_pelvis(wp):
    pos,q=ctrl._get_base_pose()
    return quat_rotate(np.array([q[0],-q[1],-q[2],-q[3]]),wp-pos)

def world_to_pelvis_rot(world_vec):
    """Rotate a world-frame direction vector into pelvis frame (no translation)."""
    _,q=ctrl._get_base_pose()
    return quat_rotate(np.array([q[0],-q[1],-q[2],-q[3]]), world_vec)

def pelvis_yaw_now():
    _,pq=ctrl._get_base_pose()
    return np.arctan2(2*(pq[0]*pq[3]+pq[1]*pq[2]),1-2*(pq[2]**2+pq[3]**2))

# ── Cylinder pose → wrist joint targets ───────────────────────────────────────
def cylinder_pose_to_wrist_targets():
    """
    Read cylinder world pose, convert to pelvis frame,
    derive 3 wrist joint targets that match the palm to the cylinder.

    Returns dict { joint_name: target_angle_rad }.
    """
    # Cylinder length axis in world frame (column 2 of its rotation matrix)
    cyl_xmat       = data.body("red_block").xmat.reshape(3,3)
    cyl_axis_world = cyl_xmat[:,2]
    cyl_pos_world  = data.body("red_block").xpos.copy()

    # Transform axis direction into pelvis frame
    axis_pelvis = world_to_pelvis_rot(cyl_axis_world)
    axis_pelvis /= max(np.linalg.norm(axis_pelvis), 1e-6)
    # Make axis point "up" consistently
    if axis_pelvis[2] < 0: axis_pelvis = -axis_pelvis

    # Yaw: palm faces the cylinder horizontally
    palm_w   = data.site_xpos[ctrl.right_palm_site_id].copy()
    to_cyl_w = cyl_pos_world[:2] - palm_w[:2]
    yaw_world  = np.arctan2(to_cyl_w[1], to_cyl_w[0])
    desired_yaw = yaw_world - pelvis_yaw_now()

    # Pitch: match cylinder forward/back lean
    desired_pitch = np.arctan2(-axis_pelvis[0], axis_pelvis[2])
    # Roll: match cylinder sideways lean
    desired_roll  = np.arctan2( axis_pelvis[1], axis_pelvis[2])

    return {
        "right_wrist_yaw_joint":   desired_yaw,
        "right_wrist_pitch_joint": desired_pitch,
        "right_wrist_roll_joint":  desired_roll,
    }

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
state         = ["WALK"]
smoothed_tgt  = np.array([0.3,-0.2,0.2],dtype=np.float32)
grip_progress = [0.0]
grip_dir      = [0]
notified      = [False]
do_reset      = [False]

def full_reset():
    global smoothed_tgt
    spawn()
    ctrl.last_action[:]=0;ctrl.last_arm_action[:]=0
    ctrl.last_arm_target=ctrl._get_arm_joint_positions()+ctrl.arm_default_pos
    ctrl.frozen_arm_pos=None;ctrl.grip_closed=False
    ctrl.lin_vel_x=ctrl.lin_vel_y=ctrl.ang_vel_z=0.0
    ctrl.reach_active=True;ctrl.input_mode="reach"   # arm up from start
    ctrl.reach_orientation[:]=0.0;ctrl.arm_max_delta=ARM_MAX_DELTA
    smoothed_tgt=np.array([0.3,-0.2,0.2],dtype=np.float32)
    ctrl.reach_target[:]=smoothed_tgt
    grip_progress[0]=0.0;grip_dir[0]=0;notified[0]=False;do_reset[0]=False
    state[0]="WALK"
    for pid in wrist_pids.values(): pid.reset()
    ctrl.key_callback(ctrl.KEY_UP)
    ctrl.key_callback(ctrl.KEY_UP)
    ctrl.key_callback(ctrl.KEY_UP)
    cyl=data.body("red_block").xpos.copy()
    print(f"\n[RESET]  cylinder={cyl.round(3)}  arm up + walking")

def on_key(key):
    if key==32: do_reset[0]=True
    if key==ord('G'):
        if grip_dir[0]<=0: grip_dir[0]=1;print("[GRIP] closing")
        else: grip_dir[0]=-1;print("[GRIP] opening")

# ── Debug overlays (vision is display-only now) ──────────────────────────────
def annotate(bgr, cam_id, K, label):
    if bgr is None:
        v = np.zeros((estimator.H,estimator.W,3),np.uint8)
        cv2.putText(v,f"{label} N/A",(20,v.shape[0]//2),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(80,80,80),1)
        return v
    vis = bgr.copy()
    H,W = vis.shape[:2]
    mask = _red_mask(bgr)
    tint = vis.copy(); tint[mask>0]=(200,200,0)
    vis = cv2.addWeighted(vis,0.6,tint,0.4,0)
    cntr = _largest_contour(mask)
    if cntr is not None:
        cv2.drawContours(vis,[cntr],-1,(0,255,0),2)
        c,major,_,asp = _pca_axis(cntr)
        cx,cy=int(c[0]),int(c[1])
        ln=min(60,int(np.sqrt(cv2.contourArea(cntr))*0.4))
        cv2.arrowedLine(vis,(cx,cy),
                        (int(cx+major[0]*ln),int(cy+major[1]*ln)),
                        (255,0,255),2,tipLength=0.3)
        cv2.circle(vis,(cx,cy),5,(0,255,255),-1)
        cv2.putText(vis,f"area:{cv2.contourArea(cntr):.0f}px²",
                    (8,18),cv2.FONT_HERSHEY_SIMPLEX,0.45,(200,255,200),1)
        cv2.putText(vis,f"aspect:{asp:.2f}",
                    (8,36),cv2.FONT_HERSHEY_SIMPLEX,0.45,(200,255,200),1)
    else:
        cv2.putText(vis,"NO DETECTION",(W//2-70,H//2),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
    col=(0,255,0) if cntr is not None else (0,0,200)
    cv2.rectangle(vis,(0,0),(W-1,H-1),col,3)
    cv2.putText(vis,label,(8,H-10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)
    return vis


def make_diag(W_total, st, cyl_pos, axis_pelvis, dist, wrist_tgt, wrist_cur):
    H_panel = 230
    p = np.zeros((H_panel, W_total, 3), np.uint8)

    sc={"WALK":(0,180,255),"REACH":(0,255,100),"GRAB":(0,100,255)}
    cv2.rectangle(p,(8,6),(180,32),sc.get(st,(160,160,160)),-1)
    cv2.putText(p,f"STATE: {st}",(12,26),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)

    deg = np.degrees
    lines = [
        f"CYLINDER pos: [{cyl_pos[0]:+.3f} {cyl_pos[1]:+.3f} {cyl_pos[2]:+.3f}]",
        f"CYL axis (pelvis): [{axis_pelvis[0]:+.3f} {axis_pelvis[1]:+.3f} {axis_pelvis[2]:+.3f}]",
        f"WALK dist: {dist:.3f}m",
        "",
        "Wrist target  →  current",
        f" yaw   : {deg(wrist_tgt['right_wrist_yaw_joint']):+6.1f}° → {deg(wrist_cur['right_wrist_yaw_joint']):+6.1f}°",
        f" pitch : {deg(wrist_tgt['right_wrist_pitch_joint']):+6.1f}° → {deg(wrist_cur['right_wrist_pitch_joint']):+6.1f}°",
        f" roll  : {deg(wrist_tgt['right_wrist_roll_joint']):+6.1f}° → {deg(wrist_cur['right_wrist_roll_joint']):+6.1f}°",
    ]
    for i,line in enumerate(lines):
        cv2.putText(p,line,(8,54+i*22),cv2.FONT_HERSHEY_SIMPLEX,0.45,(220,220,220),1)
    return p

# ── Boot ──────────────────────────────────────────────────────────────────────
full_reset()
cv2.namedWindow("Pose-Match Controller",cv2.WINDOW_NORMAL)
cv2.resizeWindow("Pose-Match Controller",660,500)

sim_time=0.0;ctrl_step=0

with mujoco.viewer.launch_passive(model,data,key_callback=on_key) as v:
    t0=time.time()
    last_wrist_tgt = {n:0.0 for n in wrist_joints}

    while v.is_running():
        if do_reset[0]: full_reset()

        wall=time.time()-t0
        if wall-sim_time>0.05: sim_time=wall-0.05

        # ── Sim ───────────────────────────────────────────────────────────────
        while sim_time < wall:
            cyl_w  = data.body("red_block").xpos.copy()
            palm_w = data.site_xpos[ctrl.right_palm_site_id].copy()
            dist   = float(np.linalg.norm(cyl_w[:2]-data.qpos[:2]))

            # State transitions
            if state[0]=="WALK" and dist < REACH_DIST:
                ctrl.lin_vel_x=ctrl.lin_vel_y=ctrl.ang_vel_z=0.0
                ctrl.key_callback(ctrl.KEY_BACKSLASH)
                ctrl.last_arm_target=(ctrl._get_arm_joint_positions()
                                      +ctrl.arm_default_pos)
                smoothed_tgt=ctrl._get_palm_pos_in_pelvis().copy()
                ctrl.reach_target[:]=smoothed_tgt
                state[0]="REACH"
                print(f"[→ REACH]  dist={dist:.3f}m")

            # ── WALK ───────────────────────────────────────────────────────────
            if state[0]=="WALK":
                # Steer toward cylinder XY
                to_cyl  = cyl_w[:2]-data.qpos[:2]
                ang_err = (np.arctan2(to_cyl[1],to_cyl[0])-pelvis_yaw_now()
                           +np.pi)%(2*np.pi)-np.pi
                ctrl.ang_vel_z = float(np.clip(ang_err*1.5,-1.0,1.0))

                # Arm pre-aim at cylinder
                aim_pelvis = world_to_pelvis(cyl_w)
                aim_pelvis = np.clip(aim_pelvis,[-0.3,-0.6,-0.4],[0.6,0.3,0.6])
                smoothed_tgt += TARGET_ALPHA*(aim_pelvis.astype(np.float32)-smoothed_tgt)
                ctrl.reach_target[:]=smoothed_tgt

                target_pos = ctrl.step()

            # ── REACH / GRAB ──────────────────────────────────────────────────
            else:
                goal_world  = cyl_w + GRASP_OFFSET
                goal_pelvis = world_to_pelvis(goal_world)
                smoothed_tgt += TARGET_ALPHA*(goal_pelvis.astype(np.float32)-smoothed_tgt)
                ctrl.reach_target[:]=smoothed_tgt

                target_pos=ctrl.step()
                for i in freeze_idx:
                    target_pos[i]=ctrl.default_joint_pos[i]

                # ── Wrist PID matches palm pose to cylinder pose ──────────────
                wrist_tgt = cylinder_pose_to_wrist_targets()
                last_wrist_tgt = wrist_tgt
                for name, des in wrist_tgt.items():
                    aid = wrist_act_ids[name]
                    if aid < 0: continue
                    cur = data.qpos[wrist_qpos_ids[name]]
                    err = (des-cur+np.pi)%(2*np.pi)-np.pi
                    data.ctrl[aid] = cur + wrist_pids[name].update(err)

                # Grip
                if grip_dir[0] != 0:
                    grip_progress[0]=float(np.clip(
                        grip_progress[0]+grip_dir[0]*GRIP_SPEED,0.0,1.0))
                    if grip_progress[0]>=1.0: grip_dir[0]=0
                    if grip_progress[0]<=0.0: grip_dir[0]=0
                for act_id,closed_val in ctrl.right_finger_actuators:
                    data.ctrl[act_id] = closed_val * grip_progress[0]

                p_err = float(np.linalg.norm(palm_w-goal_world))
                if p_err < GRASP_THRESHOLD and not notified[0]:
                    state[0]="GRAB"
                    print(f"[IN RANGE] palm_err={p_err:.3f}m — press G")
                    notified[0]=True
                elif p_err >= GRASP_THRESHOLD:
                    notified[0]=False

            ctrl.apply_pd_control(target_pos)
            mujoco.mj_step(model,data)
            ctrl_step += 1; sim_time += model.opt.timestep

        # ── Debug window ──────────────────────────────────────────────────────
        h_id = estimator.head_cam_id
        w_id = estimator.wrist_cam_id
        bgr_head  = estimator._render(h_id) if h_id  >= 0 else None
        bgr_wrist = estimator._render(w_id) if w_id >= 0 else None

        H,W = estimator.H, estimator.W
        ann_head  = annotate(bgr_head,  h_id, estimator.head_K,  "HEAD CAM")
        ann_wrist = annotate(bgr_wrist, w_id, estimator.wrist_K, "WRIST CAM")

        sc={"WALK":(0,180,255),"REACH":(0,255,100),"GRAB":(0,100,255)}
        cv2.putText(ann_wrist,state[0],(W//2-30,22),
                    cv2.FONT_HERSHEY_SIMPLEX,0.65,sc.get(state[0],(200,200,200)),2)

        top = np.hstack([ann_head, ann_wrist])

        # Build pose info for panel
        cyl_w   = data.body("red_block").xpos.copy()
        cyl_xmat= data.body("red_block").xmat.reshape(3,3)
        cyl_ax  = world_to_pelvis_rot(cyl_xmat[:,2])
        cyl_ax  = cyl_ax / max(np.linalg.norm(cyl_ax),1e-6)
        if cyl_ax[2]<0: cyl_ax=-cyl_ax
        dist    = float(np.linalg.norm(cyl_w[:2]-data.qpos[:2]))

        # Current wrist angles
        wrist_cur = {n: float(data.qpos[wrist_qpos_ids[n]]) for n in wrist_joints}
        wrist_tgt = (last_wrist_tgt if state[0]!="WALK"
                     else cylinder_pose_to_wrist_targets())

        diag = make_diag(top.shape[1], state[0],
                         cyl_w, cyl_ax, dist, wrist_tgt, wrist_cur)

        divider = np.full((4, top.shape[1], 3), 50, np.uint8)
        display = np.vstack([top, divider, diag])

        cv2.imshow("Pose-Match Controller", display)
        if cv2.waitKey(1) in (ord('q'),27): break
        v.sync()

cv2.destroyAllWindows()
