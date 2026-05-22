"""
full_pipeline.py — Vision-guided pick-and-place with strict distance zones.

CRITICAL: Robot stops EARLY based on head-cam contour area BEFORE reaching.
This prevents collision with the table.

ZONES (head cam contour area in pixels):
    A < 1500         → FAR        → walk forward (vx=+0.3)
    1500 <= A <= 5000 → STOP ZONE  → halt + stabilise + reach
    A > 5000         → TOO CLOSE  → back off (vx=-0.2), abort reach

Phases: SEARCH → WALK → STABILISE → REACH → GRAB → ROTATE → PLACE → RELEASE

Run:
    python full_pipeline.py
    python full_pipeline.py --no-cameras
"""

import argparse, json, time
from pathlib import Path

import cv2
cv2.setNumThreads(0)

import mujoco
import numpy as np
import onnxruntime as ort
from mujoco import viewer

from run import G1Controller, ONNXPolicy, set_armature

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--no-cameras", action="store_true", help="Skip cv2 windows for speed")
args = parser.parse_args()
SHOW_CAMERAS = not args.no_cameras

SCRIPT_DIR = Path(__file__).resolve().parent

# ── Vision distance zones (PIXEL contour area, NOT fraction) ─────────────────
A_FAR  = 1500   # below this → far → walk forward
A_NEAR = 5000   # above this → too close → back up

CAM_W, CAM_H = 320, 240

# HSV red
LO1 = np.array([0,   120, 70]); HI1 = np.array([10,  255, 255])
LO2 = np.array([170, 120, 70]); HI2 = np.array([180, 255, 255])

# ── Phase / control parameters ────────────────────────────────────────────────
STABILISE_STEPS  = 20      # hold still in STOP ZONE before reaching
WRIST_GRASP_AREA = 4000    # wrist cam contour area (pixels) to trigger grip
GRASP_HOLD       = 80
ROTATE_STEPS     = 200
PLACE_HOLD       = 80
CYL_REST_Z       = 0.768
LIFT_Z           = CYL_REST_Z + 0.025

# Reach geometry
ARM_REACH_MAX   = 0.55
ARM_SIDE_OFFSET = -0.15
ARM_Z_ABOVE     =  0.10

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
ctrl          = G1Controller(model, data, walker, croucher, rotator, config,
                             right_reacher=right_reacher)

# ── Cameras ───────────────────────────────────────────────────────────────────
head_ren  = mujoco.Renderer(model, CAM_H, CAM_W)
wrist_ren = mujoco.Renderer(model, CAM_H, CAM_W)

last_head    = [None]
last_wrist   = [None]
last_cam_t   = [0.0]

def detect_red(bgr):
    """Returns (cx_px, cy_px, area_pixels, bbox_h) or None."""
    if bgr is None: return None
    hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, LO1, HI1),
                          cv2.inRange(hsv, LO2, HI2))
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 50: return None
    M = cv2.moments(c)
    if M["m00"] == 0: return None
    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]
    _, _, _, bh = cv2.boundingRect(c)
    return cx, cy, area, bh

def render_cameras():
    if time.time() - last_cam_t[0] < 0.08: return
    last_cam_t[0] = time.time()
    try:
        head_ren.update_scene(data, camera="head_cam")
        h = cv2.cvtColor(head_ren.render().copy(), cv2.COLOR_RGB2BGR)
        wrist_ren.update_scene(data, camera="wrist_cam")
        w = cv2.cvtColor(wrist_ren.render().copy(), cv2.COLOR_RGB2BGR)
        last_head[0]  = h
        last_wrist[0] = w
        if not SHOW_CAMERAS: return
        for img, label in [(h, "HEAD"), (w, "WRIST")]:
            d = detect_red(img)
            ih, iw = img.shape[:2]
            cv2.line(img,(iw//2-10,ih//2),(iw//2+10,ih//2),(0,255,0),1)
            cv2.line(img,(iw//2,ih//2-10),(iw//2,ih//2+10),(0,255,0),1)
            if d:
                cx, cy, area, bh = d
                cv2.circle(img,(int(cx),int(cy)),6,(0,0,255),-1)
                cv2.putText(img,f"{label} A={int(area)} h={bh}",(5,18),
                            cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)
            else:
                cv2.putText(img,f"{label} --",(5,18),
                            cv2.FONT_HERSHEY_SIMPLEX,0.5,(140,140,140),1)
        cv2.imshow("Head",  h)
        cv2.imshow("Wrist", w)
        cv2.waitKey(1)
    except Exception:
        pass

# ── Coordinate helpers ────────────────────────────────────────────────────────
def world_to_pelvis(pt):
    pos  = data.qpos[:3]; q = data.qpos[3:7]
    w, xyz = q[0], q[1:4]
    d = np.array(pt) - pos
    t = np.cross(xyz, d) * 2
    return (d - w*t + np.cross(xyz, t)).astype(np.float32)

def cyl_world(): return data.body("red_block").xpos.copy()

def geometric_reach():
    p = world_to_pelvis(cyl_world())
    p[2] += ARM_Z_ABOVE
    p[1]  = ARM_SIDE_OFFSET
    p[0]  = np.clip(p[0], 0.15, ARM_REACH_MAX)
    return p

def place_target_pelvis():
    place_world = np.array([-0.3, -0.8, 0.633 + 0.05])
    p = world_to_pelvis(place_world)
    p[1] = ARM_SIDE_OFFSET
    p[0] = np.clip(p[0], 0.15, ARM_REACH_MAX)
    return p

# ── Velocity command setters (used directly, no key spamming) ────────────────
def cmd(vx=0.0, vy=0.0, yaw=0.0):
    ctrl.lin_vel_x = float(vx)
    ctrl.lin_vel_y = float(vy)
    ctrl.ang_vel_z = float(yaw)

def enter_reach_mode():
    ctrl.input_mode      = "reach"
    ctrl.reach_active    = True
    ctrl.reach_target[:] = geometric_reach()
    ctrl.last_arm_target = ctrl._get_arm_joint_positions() + ctrl.arm_default_pos

def exit_reach_mode():
    ctrl.reach_active = False
    ctrl.input_mode   = "walk"

# ── State machine ─────────────────────────────────────────────────────────────
phase    = ["SEARCH"]   # SEARCH → WALK → STABILISE → REACH → GRAB → ROTATE → PLACE → RELEASE → DONE
timer    = [0]
do_reset = [False]

def init_phase():
    phase[0] = "SEARCH"; timer[0] = 0
    ctrl.last_action[:]     = 0
    ctrl.last_arm_action[:] = 0
    ctrl.last_arm_target    = None
    ctrl.frozen_arm_pos     = None
    ctrl.grip_closed        = False
    ctrl.input_mode         = "walk"
    ctrl.reach_active       = False
    cmd(0, 0, 0)
    print("[PHASE] SEARCH")

def on_key(key):
    if key == 32: do_reset[0] = True

init_phase()

ctrl_step  = 0
sim_time   = 0.0
last_print = 0.0
target_pos = ctrl.default_joint_pos.copy()

with viewer.launch_passive(model, data, key_callback=on_key) as v:
    t0 = time.time()
    while v.is_running():
        if do_reset[0]:
            spawn(); do_reset[0] = False; init_phase()

        wall = time.time() - t0
        if wall - sim_time > 0.05: sim_time = wall - 0.05

        while sim_time < wall:
            if ctrl_step % 4 == 0:
                head_det  = detect_red(last_head[0])
                wrist_det = detect_red(last_wrist[0])
                cyl       = cyl_world()

                # ── PHASE 1: SEARCH — rotate slowly until cylinder visible ──
                if phase[0] == "SEARCH":
                    if head_det is None:
                        cmd(0.0, 0.0, 0.3)   # turn left slowly
                    else:
                        cmd(0, 0, 0)
                        phase[0] = "WALK"; timer[0] = 0
                        print(f"[PHASE] WALK  initial_A={head_det[2]:.0f}")

                # ── PHASE 2: WALK with hard distance zones ──────────────────
                elif phase[0] == "WALK":
                    if head_det is None:
                        # Lost cylinder → search again
                        phase[0] = "SEARCH"; timer[0] = 0
                        cmd(0, 0, 0)
                        print("[PHASE] SEARCH (lost target)")
                    else:
                        cx_px, cy_px, A, bh = head_det
                        err_x = cx_px - CAM_W / 2.0
                        yaw   = float(np.clip(-0.002 * err_x, -0.4, 0.4))

                        if A < A_FAR:
                            cmd(+0.3, 0.0, yaw)              # FAR → forward
                        elif A > A_NEAR:
                            cmd(-0.2, 0.0, yaw)              # TOO CLOSE → back off
                        else:
                            cmd(0.0, 0.0, yaw * 0.3)         # STOP ZONE
                            if abs(err_x) < 30:
                                cmd(0, 0, 0)
                                phase[0] = "STABILISE"; timer[0] = 0
                                print(f"[PHASE] STABILISE  A={int(A)}  err_x={int(err_x)}")

                # ── PHASE 3: STABILISE — stand still 20 steps ───────────────
                elif phase[0] == "STABILISE":
                    cmd(0, 0, 0)
                    if timer[0] >= STABILISE_STEPS:
                        # Sanity check: still in STOP zone?
                        if head_det and A_FAR <= head_det[2] <= A_NEAR:
                            enter_reach_mode()
                            phase[0] = "REACH"; timer[0] = 0
                            print(f"[PHASE] REACH  head_A={int(head_det[2])}")
                        else:
                            phase[0] = "WALK"; timer[0] = 0
                            print("[PHASE] WALK (re-evaluate distance)")

                # ── PHASE 4: REACH — wrist cam fine alignment ───────────────
                elif phase[0] == "REACH":
                    cmd(0, 0, 0)   # base must NOT move while reaching

                    # ANTI-SLAM safety: if head shows we got too close, abort
                    if head_det and head_det[2] > A_NEAR * 1.2:
                        exit_reach_mode()
                        phase[0] = "WALK"; timer[0] = 0
                        print(f"[ABORT REACH] A={int(head_det[2])} → backing off")
                    else:
                        # Build reach target: geometric base + small wrist corrections
                        target = geometric_reach()
                        if wrist_det is not None:
                            cx_w, cy_w, area_w, _ = wrist_det
                            err_x = (cx_w - CAM_W / 2.0) / (CAM_W / 2.0)
                            err_y = (cy_w - CAM_H / 2.0) / (CAM_H / 2.0)
                            target[1] += -err_x * 0.05
                            target[2] += -err_y * 0.05
                            if timer[0] > 60 and area_w > WRIST_GRASP_AREA:
                                ctrl.reach_target[:] = target
                                ctrl.grip_closed = True
                                phase[0] = "GRAB"; timer[0] = 0
                                print(f"[PHASE] GRAB  wrist_A={int(area_w)}")
                        target[0] = np.clip(target[0], 0.15, ARM_REACH_MAX)
                        target[1] = np.clip(target[1], -0.45, 0.05)
                        target[2] = np.clip(target[2], -0.30, 0.40)
                        ctrl.reach_target[:] = target

                # ── PHASE 5: GRAB — hold + verify lift ──────────────────────
                elif phase[0] == "GRAB":
                    cmd(0, 0, 0)
                    ctrl.grip_closed = True
                    if timer[0] > GRASP_HOLD:
                        if cyl[2] > LIFT_Z:
                            ctrl.reach_target[2] = min(ctrl.reach_target[2] + 0.001, 0.30)
                            phase[0] = "ROTATE"; timer[0] = 0
                            ctrl.input_mode = "walk"
                            cmd(0.0, 0.0, -0.6)   # rotate right
                            print(f"[PHASE] ROTATE  cyl_z={cyl[2]:.3f}")
                        else:
                            ctrl.grip_closed = False
                            phase[0] = "REACH"; timer[0] = 0
                            print(f"[RETRY REACH]  cyl_z={cyl[2]:.3f}")

                # ── PHASE 6: ROTATE ─────────────────────────────────────────
                elif phase[0] == "ROTATE":
                    ctrl.grip_closed = True
                    ctrl.reach_active = True
                    ctrl.reach_target[2] = min(0.30, ctrl.reach_target[2])
                    cmd(0.0, 0.0, -0.6)
                    if timer[0] > ROTATE_STEPS:
                        cmd(0, 0, 0)
                        ctrl.reach_target[:] = place_target_pelvis()
                        phase[0] = "PLACE"; timer[0] = 0
                        print("[PHASE] PLACE")

                # ── PHASE 7: PLACE ──────────────────────────────────────────
                elif phase[0] == "PLACE":
                    cmd(0, 0, 0)
                    ctrl.grip_closed = True
                    ctrl.reach_target[:] = place_target_pelvis()
                    if timer[0] > PLACE_HOLD:
                        ctrl.grip_closed = False
                        phase[0] = "RELEASE"; timer[0] = 0
                        print("[PHASE] RELEASE")

                # ── PHASE 8: RELEASE ────────────────────────────────────────
                elif phase[0] == "RELEASE":
                    cmd(0, 0, 0)
                    ctrl.grip_closed = False
                    if timer[0] > 60:
                        ctrl.reach_target[:] = np.array([0.3, ARM_SIDE_OFFSET, 0.0],
                                                        dtype=np.float32)
                        phase[0] = "DONE"; timer[0] = 0
                        print("[PHASE] DONE")

                elif phase[0] == "DONE":
                    cmd(0, 0, 0)
                    ctrl.grip_closed = False

                timer[0] += 1
                target_pos = ctrl.step()

            ctrl.apply_pd_control(target_pos)
            mujoco.mj_step(model, data)
            ctrl_step += 1
            sim_time  += model.opt.timestep

        v.sync()
        render_cameras()

        if time.time() - last_print > 1.0:
            last_print = time.time()
            hd = detect_red(last_head[0])
            wd = detect_red(last_wrist[0])
            ha = f"{int(hd[2])}" if hd else "--"
            wa = f"{int(wd[2])}" if wd else "--"
            print(f"phase={phase[0]:10s}  vx={ctrl.lin_vel_x:+.2f}  yaw={ctrl.ang_vel_z:+.2f}  "
                  f"head_A={ha}  wrist_A={wa}  cyl_z={cyl_world()[2]:.3f}")

if SHOW_CAMERAS:
    cv2.destroyAllWindows()
print("Finished.")
