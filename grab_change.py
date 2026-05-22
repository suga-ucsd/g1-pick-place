"""
grab_error_check.py — Check wrist camera error in finding cylinder world position.

Uses G1Controller with walker/reacher policies. Captures wrist camera image,
detects red cylinder, converts to world coordinates, and compares with actual
world position to quantify error.
"""

import json, time
from pathlib import Path

import cv2
cv2.setNumThreads(0)

import mujoco
import numpy as np
from mujoco import viewer

from run import G1Controller, ONNXPolicy, set_armature

SCRIPT_DIR = Path(__file__).resolve().parent

# ── TUNE ──────────────────────────────────────────────────────────────────────
CAM_W, CAM_H = 320, 240
RED_LO1 = np.array([0,   120, 80]);  RED_HI1 = np.array([10,  255, 255])
RED_LO2 = np.array([170, 120, 80]);  RED_HI2 = np.array([180, 255, 255])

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

# Load policies
print("Loading policies...")
walker        = ONNXPolicy(str(SCRIPT_DIR / "walker.onnx"))
croucher      = ONNXPolicy(str(SCRIPT_DIR / "croucher.onnx"))
rotator       = ONNXPolicy(str(SCRIPT_DIR / "rotator.onnx"))
right_reacher = ONNXPolicy(str(SCRIPT_DIR / "right_reacher.onnx"))

ctrl = G1Controller(model, data, walker, croucher, rotator, config,
                    right_reacher=right_reacher)

print("Policies loaded.")
print(f"Robot starting at: pelvis={data.qpos[:3].round(3)}")
print(f"Cylinder world pos: {data.body('red_block').xpos.round(3)}")
print(f"Distance to cylinder: {np.linalg.norm(data.qpos[:2] - data.body('red_block').xpos[:2]):.3f}m")

# ── Camera Setup ──────────────────────────────────────────────────────────────
wrist_rgb_ren = mujoco.Renderer(model, CAM_H, CAM_W)
wrist_dep_ren = mujoco.Renderer(model, CAM_H, CAM_W)
wrist_dep_ren.enable_depth_rendering()

WRIST_ID = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")

def cam_intrinsics(cam_id, w, h):
    fovy = np.deg2rad(model.cam_fovy[cam_id])
    f    = h / (2.0 * np.tan(fovy / 2.0))
    return f, f, w / 2.0, h / 2.0

W_FX, W_FY, W_CX, W_CY = cam_intrinsics(WRIST_ID, CAM_W, CAM_H)
print(f"\nWrist camera intrinsics: fx={W_FX:.1f}, cx={W_CX}, cy={W_CY}")

# ── Red Blob Detection ────────────────────────────────────────────────────────
def detect_red(bgr):
    """Returns (cx_px, cy_px, area_frac) or None."""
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

# ── Coordinate Transforms ─────────────────────────────────────────────────────
def world_to_pelvis(pt):
    """World → pelvis frame."""
    pos  = data.qpos[:3];  q = data.qpos[3:7]
    w, xyz = q[0], q[1:4]
    d = np.array(pt) - pos
    t = np.cross(xyz, d) * 2
    return (d - w*t + np.cross(xyz, t)).astype(np.float32)

def cam_to_world(p_cam, cam_id):
    """Camera frame (right,down,forward) → world."""
    pos = data.cam_xpos[cam_id].copy()
    mat = data.cam_xmat[cam_id].reshape(3, 3)
    # MuJoCo cam: +x right, +y up, +z back → flip y,z from our convention
    return pos + mat @ np.array([p_cam[0], -p_cam[1], -p_cam[2]])

def pixel_to_pelvis(u, v, depth, fx, fy, cx, cy, cam_id):
    """Full pipeline: pixel + depth → camera frame → world → pelvis."""
    p_cam   = np.array([(u-cx)*depth/fx, (v-cy)*depth/fy, depth])
    p_world = cam_to_world(p_cam, cam_id)
    return world_to_pelvis(p_world)

# ── Error Metrics ─────────────────────────────────────────────────────────────
def compute_error(vision_pos, actual_pos):
    """Compute Euclidean distance error between vision and actual."""
    if vision_pos is None:
        return None
    error = np.linalg.norm(vision_pos - actual_pos)
    return error

# ── Main Loop ─────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("ERROR CHECKING LOOP")
print("="*60)
print("Press SPACE to reset")
print("="*60)

do_reset = [False]

def on_key(key):
    if key == 32:
        do_reset[0] = True

last_wrist_bgr = [None]
last_wrist_dep = [None]

# Warm up renderer
print("\nWarming up renderer...")
wrist_dep_ren.update_scene(data, camera="wrist_cam")

ctrl_step = 0
sim_time = 0.0
last_print = 0.0
target_pos = ctrl.default_joint_pos.copy()

with viewer.launch_passive(model, data, key_callback=on_key) as v:
    t0 = time.time()
    while v.is_running():
        if do_reset[0]:
            spawn()
            ctrl.last_action[:] = 0
            ctrl.last_arm_action[:] = 0
            ctrl.last_arm_target = None
            ctrl.frozen_arm_pos = None
            ctrl.grip_closed = False
            ctrl.reach_active = False
            ctrl.reach_target[:] = [0.3, -0.2, 0.2]
            ctrl.last_arm_target = ctrl._get_arm_joint_positions() + ctrl.arm_default_pos
            do_reset[0] = False
            print("\n" + "="*60)
            print("RESET")
            print("="*60)
            print(f"Robot starting at: pelvis={data.qpos[:3].round(3)}")
            print(f"Cylinder world pos: {data.body('red_block').xpos.round(3)}")
            print(f"Distance to cylinder: {np.linalg.norm(data.qpos[:2] - data.body('red_block').xpos[:2]):.3f}m")

        wall = time.time() - t0
        if wall - sim_time > 0.05:
            sim_time = wall - 0.05

        while sim_time < wall:
            if ctrl_step % 4 == 0:
                # Get actual cylinder world position
                actual_pos = data.body("red_block").xpos.copy()

                # Try to detect red cylinder in wrist camera
                wrist_rgb = wrist_rgb_ren.render()
                wrist_rgb_bgr = cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR)
                last_wrist_bgr[0] = wrist_rgb_bgr

                # Get depth from wrist camera
                wrist_depth = wrist_dep_ren.render()

                # Detect red blob
                det = detect_red(wrist_rgb_bgr)
                vision_pos = None
                error = None

                if det is not None:
                    cx_px, cy_px, area = det
                    u, v = int(cx_px), int(cy_px)

                    # Extract depth patch around blob
                    patch = wrist_depth[max(0,v-3):min(CAM_H,v+3), max(0,u-3):min(CAM_W,u+3)]
                    depth = float(np.median(patch))

                    # Convert to world position
                    if depth > 0.02 and depth < 3.0:
                        vision_pos = pixel_to_pelvis(cx_px, cy_px, depth, W_FX, W_FY, W_CX, W_CY, WRIST_ID)
                        error = compute_error(vision_pos, actual_pos)

            ctrl.apply_pd_control(target_pos)
            mujoco.mj_step(model, data)
            ctrl_step += 1
            sim_time += model.opt.timestep

        v.sync()

        # Print status every second
        if time.time() - last_print > 1.0:
            last_print = time.time()
            actual_pos = data.body("red_block").xpos.copy()
            dist = np.linalg.norm(actual_pos[:2] - data.qpos[:2])

            if det is not None:
                status = f"✓ DETECTED area={det[2]:.3f}"
                if error is not None:
                    status += f"  error={error:.3f}m"
                    print(f"\n[VISION] {status}")
                    print(f"  Vision pos: {vision_pos.round(3)}")
                    print(f"  Actual pos: {actual_pos.round(3)}")
                    print(f"  Error: {error:.4f}m")
            else:
                status = "✗ NO DETECTION"
                print(f"\n[VISION] {status}")

            print(f"[ROBOT]  pelvis={data.qpos[:3].round(3)}  dist={dist:.3f}m")
            print(f"[DEPTH]  {wrist_depth.max():.3f}m min={wrist_depth.min():.3f}m mean={wrist_depth.mean():.3f}m")

cv2.destroyAllWindows()
