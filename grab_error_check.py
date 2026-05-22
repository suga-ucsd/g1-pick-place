"""
grab_error_check.py — Walker + wrist camera error checking.

Computes error between:
  - cylinder position estimated from wrist cam (vision pipeline)
  - actual cylinder world position from sim (ground truth)

Both compared in WORLD FRAME so the error is meaningful.

Fixes vs original:
  1. viewer imported correctly (from mujoco import viewer)
  2. head_rgb_ren created
  3. rot() renamed to avoid shadowing viewer variable v
  4. det / wrist_depth initialised before loop (no UnboundLocalError)
  5. error computed in world frame (not mixed pelvis vs world)
  6. cameras rendered only in render_cameras(), not also in sim loop
"""

import json, time
from pathlib import Path

import cv2
cv2.setNumThreads(0)

import mujoco
import numpy as np
from mujoco import viewer          # FIX 1: correct import — was 'import mujoco.viewer'
from run import G1Controller, set_armature, ONNXPolicy

SCRIPT_DIR = Path(__file__).resolve().parent

CAM_W, CAM_H = 320, 240
RED_LO1 = np.array([0,   120, 80]);  RED_HI1 = np.array([10,  255, 255])
RED_LO2 = np.array([170, 120, 80]);  RED_HI2 = np.array([180, 255, 255])

with open(SCRIPT_DIR / "model_config.json") as f:
    config = json.load(f)
joint_names = config["joint_names"]

model = mujoco.MjModel.from_xml_path(str(SCRIPT_DIR / "scene.xml"))
model.opt.timestep = 0.005
set_armature(model, joint_names)
data  = mujoco.MjData(model)

default_pos   = np.zeros(len(joint_names), dtype=np.float32)
action_scales = np.array([config["action_scales"][n] for n in joint_names], dtype=np.float32)
for name, val in config["default_joint_pos"].items():
    if name in joint_names:
        default_pos[joint_names.index(name)] = val

actuator_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in joint_names]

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

walker = ONNXPolicy(str(SCRIPT_DIR / "walker.onnx"))
walker_in  = walker.session.get_inputs()[0].name
walker_out = walker.session.get_outputs()[0].name

# ── Camera renderers  FIX 2: head_rgb_ren was missing ────────────────────────
head_rgb_ren  = mujoco.Renderer(model, CAM_H, CAM_W)   # FIX 2
wrist_rgb_ren = mujoco.Renderer(model, CAM_H, CAM_W)
wrist_dep_ren = mujoco.Renderer(model, CAM_H, CAM_W)
wrist_dep_ren.enable_depth_rendering()

WRIST_ID = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
fovy     = np.deg2rad(model.cam_fovy[WRIST_ID])
W_FY     = CAM_H / (2.0 * np.tan(fovy / 2.0))
W_FX     = W_FY
W_CX, W_CY = CAM_W / 2.0, CAM_H / 2.0
print(f"Wrist intrinsics: fx={W_FX:.1f} cx={W_CX} cy={W_CY}")

# ── Detection ─────────────────────────────────────────────────────────────────
def detect_red(bgr):
    if bgr is None: return None
    hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, RED_LO1, RED_HI1),
                          cv2.inRange(hsv, RED_LO2, RED_HI2))
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    area = cv2.countNonZero(mask)
    if area < 80: return None
    M = cv2.moments(mask)
    if M["m00"] == 0: return None
    return M["m10"]/M["m00"], M["m01"]/M["m00"], area/(bgr.shape[0]*bgr.shape[1])

# ── Coordinate transforms ─────────────────────────────────────────────────────
def cam_to_world(p_cam, cam_id):
    """Camera frame (right,down,fwd) → world frame."""
    pos = data.cam_xpos[cam_id].copy()
    mat = data.cam_xmat[cam_id].reshape(3, 3)
    # MuJoCo cam: +x right, +y up, +z back → flip y,z
    return pos + mat @ np.array([p_cam[0], -p_cam[1], -p_cam[2]])

def pixel_to_world(u, v, depth):
    """Pixel + depth → world frame (NOT pelvis frame). FIX 5: compare in world."""
    p_cam   = np.array([(u - W_CX)*depth/W_FX,
                         (v - W_CY)*depth/W_FY,
                         depth])
    return cam_to_world(p_cam, WRIST_ID)

# ── Walker obs builder  FIX 3: renamed rot arg from v → vec ──────────────────
def build_walker_obs(cmd_vx=0.0, cmd_vy=0.0, cmd_yaw=0.0):
    quat = data.qpos[3:7]
    qw, xyz = quat[0], quat[1:4]
    def qrot(vec):                              # FIX 3: was rot(v), shadowed viewer v
        t = np.cross(xyz, vec) * 2
        return vec - qw * t + np.cross(xyz, t)
    return np.concatenate([
        qrot(data.qvel[:3]),
        data.qvel[3:6],
        qrot(np.array([0., 0., -1.])),
        np.array([data.qpos[7+i] - default_pos[i] for i in range(len(joint_names))]),
        np.array([data.qvel[6+i]                  for i in range(len(joint_names))]),
        last_action,
        [cmd_vx, cmd_vy, cmd_yaw],
    ]).astype(np.float32)

# ── Camera render (10 Hz, inline — no double-render) ─────────────────────────
last_cam_t   = [0.0]
last_wrist_bgr = [None]
last_wrist_dep = [None]

def render_cameras():
    # FIX 6: cameras only rendered here, not also in sim loop
    if time.time() - last_cam_t[0] < 0.1: return
    last_cam_t[0] = time.time()
    try:
        head_rgb_ren.update_scene(data, camera="head_cam")
        h = cv2.cvtColor(head_rgb_ren.render().copy(), cv2.COLOR_RGB2BGR)

        wrist_rgb_ren.update_scene(data, camera="wrist_cam")
        w = cv2.cvtColor(wrist_rgb_ren.render().copy(), cv2.COLOR_RGB2BGR)

        wrist_dep_ren.update_scene(data, camera="wrist_cam")
        d = wrist_dep_ren.render().copy()

        last_wrist_bgr[0] = w
        last_wrist_dep[0] = d

        for frame, det in [(h, detect_red(h)), (w, detect_red(w))]:
            fh, fw = frame.shape[:2]
            cv2.line(frame,(fw//2-12,fh//2),(fw//2+12,fh//2),(0,255,0),1)
            cv2.line(frame,(fw//2,fh//2-12),(fw//2,fh//2+12),(0,255,0),1)
            if det:
                cx,cy,ar = det
                cv2.circle(frame,(int(cx),int(cy)),7,(0,0,255),-1)
                cv2.putText(frame,f"area={ar:.3f}",(5,18),
                            cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)
        cv2.imshow("Head Camera",  h)
        cv2.imshow("Wrist Camera", w)
        cv2.waitKey(1)
    except Exception:
        pass

# ── State ─────────────────────────────────────────────────────────────────────
last_action = np.zeros(len(joint_names), dtype=np.float32)
do_reset    = [False]

# FIX 4: initialise so 1s print never hits UnboundLocalError
det          = None
vision_world = None
error        = None
wrist_depth  = np.zeros((CAM_H, CAM_W), dtype=np.float32)

def on_key(key):
    if key == 32: do_reset[0] = True

print(f"\nRobot at:   {data.qpos[:3].round(3)}")
print(f"Cylinder:   {data.body('red_block').xpos.round(3)}")
print(f"XY dist:    {np.linalg.norm(data.qpos[:2] - data.body('red_block').xpos[:2]):.3f}m")

step_count = 0
sim_time   = 0.0
last_print = 0.0

with viewer.launch_passive(model, data, key_callback=on_key) as v:
    t0 = time.time()
    while v.is_running():
        if do_reset[0]:
            spawn()
            last_action[:] = 0
            det = vision_world = error = None
            do_reset[0] = False
            print(f"\n[RESET] pelvis={data.qpos[:3].round(3)}"
                  f"  cyl={data.body('red_block').xpos.round(3)}")

        wall = time.time() - t0
        if wall - sim_time > 0.05: sim_time = wall - 0.05

        while sim_time < wall:
            if step_count % 4 == 0:
                # ── Vision pipeline (uses latest frame from render_cameras) ──
                # FIX 6: reads from cached frames, not re-rendering every step
                w_bgr = last_wrist_bgr[0]
                w_dep = last_wrist_dep[0]

                det          = detect_red(w_bgr)
                vision_world = None
                error        = None

                if det is not None and w_dep is not None:
                    cx_px, cy_px, area = det
                    u, v_px = int(cx_px), int(cy_px)
                    patch = w_dep[max(0,v_px-3):min(CAM_H,v_px+3),
                                  max(0,u-3):min(CAM_W,u+3)]
                    depth = float(np.median(patch))

                    if 0.02 < depth < 3.0:
                        # FIX 5: pixel → WORLD frame (not pelvis) for fair comparison
                        vision_world = pixel_to_world(cx_px, cy_px, depth)
                        actual_world = data.body("red_block").xpos.copy()
                        error        = float(np.linalg.norm(vision_world - actual_world))

                # ── Walker (stand still, cmd=0) ───────────────────────────
                obs    = build_walker_obs(0.0, 0.0, 0.0)
                action = np.clip(walker.session.run([walker_out], {walker_in: obs[None]})[0][0], -1, 1)
                last_action[:] = action
                target = default_pos + action * action_scales
                for i, aid in enumerate(actuator_ids):
                    if aid >= 0:
                        data.ctrl[aid] = target[i]

            mujoco.mj_step(model, data)
            step_count += 1
            sim_time   += model.opt.timestep

        v.sync()
        render_cameras()

        if time.time() - last_print > 1.0:
            last_print = time.time()
            actual = data.body("red_block").xpos.copy()
            dist   = float(np.linalg.norm(actual[:2] - data.qpos[:2]))

            if det is not None:
                print(f"\n[VISION] DETECTED  area={det[2]:.4f}")
                if vision_world is not None:
                    print(f"  vision world = {vision_world.round(4)}")
                    print(f"  actual world = {actual.round(4)}")
                    print(f"  error        = {error:.4f} m")
                else:
                    print("  depth reading invalid")
            else:
                print(f"\n[VISION] NO DETECTION")

            w_dep = last_wrist_dep[0]
            if w_dep is not None:
                print(f"[DEPTH]  min={w_dep.min():.3f}  max={w_dep.max():.3f}  mean={w_dep.mean():.3f}")
            print(f"[ROBOT]  pelvis={data.qpos[:3].round(3)}  dist_xy={dist:.3f}m")

cv2.destroyAllWindows()
print("Done.")
