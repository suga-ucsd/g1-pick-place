"""
vision_debug.py

Standalone troubleshooter for cylinder_vision.py.
Spawns the robot in place and opens a live OpenCV window showing:

  LEFT  : head camera   — red mask, contour, PCA axis, backprojected ray
  RIGHT : wrist camera  — same overlays
  BOTTOM: diagnostic panel — confidence, estimated axis, wrist_yaw, strategy

Press Q or Esc to quit.  Space to reset robot pose.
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
    WRIST_ENGAGE_DIST,
)

SCRIPT_DIR = Path(__file__).resolve().parent

SPAWN_X = -0.5
SPAWN_Y =  0.0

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
    model, data,
    head_cam  = "head_cam",
    wrist_cam = "wrist_cam",
    render_w  = 320,
    render_h  = 240,
)

LOCKED_QPOS = np.zeros(7)

def spawn():
    mujoco.mj_resetData(model, data)
    data.qpos[0] = SPAWN_X; data.qpos[1] = SPAWN_Y; data.qpos[2] = 0.76
    data.qpos[3:7] = [1, 0, 0, 0]
    for name, val in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7 + joint_names.index(name)] = val
    mujoco.mj_forward(model, data)
    global LOCKED_QPOS
    LOCKED_QPOS = data.qpos[:7].copy()

spawn()

# ── Annotated camera frame builder ────────────────────────────────────────────

def annotate_frame(bgr, cam_id, K, cam_label):
    """
    Draw diagnostic overlays on a camera frame and return the annotated image.
    Shows: red mask, contour, PCA axis, backprojected ray direction, confidence.
    """
    vis    = bgr.copy()
    H, W   = vis.shape[:2]

    # ── Red mask ──────────────────────────────────────────────────────────────
    mask   = _red_mask(bgr)
    # Tint masked pixels cyan so they're obvious
    tint   = vis.copy()
    tint[mask > 0] = (200, 200, 0)   # cyan tint
    vis    = cv2.addWeighted(vis, 0.6, tint, 0.4, 0)

    # ── Contour ───────────────────────────────────────────────────────────────
    cntr   = _largest_contour(mask)
    detected = cntr is not None

    if detected:
        cv2.drawContours(vis, [cntr], -1, (0, 255, 0), 2)
        area = cv2.contourArea(cntr)

        centre, major, minor, aspect = _pca_axis(cntr)
        cx, cy = int(centre[0]), int(centre[1])

        # Major axis arrow (magenta)
        length = min(60, int(np.sqrt(area) * 0.4))
        ex = int(centre[0] + major[0] * length)
        ey = int(centre[1] + major[1] * length)
        cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255, 0, 255), 2, tipLength=0.3)

        # Minor axis arrow (yellow)
        mx = int(centre[0] + minor[0] * length * 0.5)
        my = int(centre[1] + minor[1] * length * 0.5)
        cv2.arrowedLine(vis, (cx, cy), (mx, my), (0, 220, 220), 1, tipLength=0.3)

        # Centre dot
        cv2.circle(vis, (cx, cy), 5, (0, 255, 255), -1)

        # Ellipse fit
        if len(cntr) >= 5:
            ell = cv2.fitEllipse(cntr)
            cv2.ellipse(vis, ell, (0, 160, 255), 1)

        # Backprojected ray direction text
        ray = _backproject_ray(centre[0], centre[1], K)
        ray_str = f"ray:[{ray[0]:.2f},{ray[1]:.2f},{ray[2]:.2f}]"

        # Stats overlay
        stats = [
            f"area:   {area:.0f}px²",
            f"aspect: {aspect:.2f}",
            f"centre: ({cx},{cy})",
            ray_str,
        ]
        for i, s in enumerate(stats):
            cv2.putText(vis, s, (8, 18 + i*18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 255, 200), 1)
    else:
        cv2.putText(vis, "NO DETECTION", (W//2 - 70, H//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # ── Camera label + border ─────────────────────────────────────────────────
    color = (0, 200, 0) if detected else (0, 0, 200)
    cv2.rectangle(vis, (0, 0), (W-1, H-1), color, 3)
    cv2.putText(vis, cam_label, (8, H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    return vis, detected


def make_diag_panel(W_total, estimator, ctrl, cyl_world, palm_world,
                    strategy, vision_yaw, geo_yaw):
    """
    Build a text + bar diagnostic strip below the cameras.
    """
    H_panel = 180
    panel   = np.zeros((H_panel, W_total, 3), dtype=np.uint8)

    axis    = estimator.axis_world
    conf    = estimator.confidence
    dist    = float(np.linalg.norm(
        np.array(palm_world)[:2] - np.array(cyl_world)[:2]))

    lines = [
        f"STRATEGY : {strategy}",
        f"CONFIDENCE: {conf:.3f}  {'[OK]' if conf > 0.4 else '[LOW - using geometry]'}",
        f"AXIS (world): [{axis[0]:+.3f}  {axis[1]:+.3f}  {axis[2]:+.3f}]",
        f"PALM→CYL dist: {dist:.3f}m  "
          f"{'[STEREO ACTIVE]' if dist < WRIST_ENGAGE_DIST else '[HEAD ONLY]'}",
        f"VISION wrist_yaw : {np.degrees(vision_yaw):.1f}°"
          if vision_yaw is not None else "VISION wrist_yaw : N/A",
        f"GEO    wrist_yaw : {np.degrees(geo_yaw):.1f}°",
    ]

    for i, line in enumerate(lines):
        color = (180, 255, 180) if i == 0 else (220, 220, 220)
        cv2.putText(panel, line, (12, 22 + i*26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)

    # Confidence bar
    bar_x, bar_y, bar_w, bar_h = 12, H_panel - 28, W_total - 24, 16
    cv2.rectangle(panel, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (60, 60, 60), -1)
    filled = int(bar_w * conf)
    bar_col = ((0, 200, 0)   if conf > 0.6 else
               (0, 200, 200) if conf > 0.3 else (0, 0, 220))
    cv2.rectangle(panel, (bar_x, bar_y),
                  (bar_x + filled, bar_y + bar_h), bar_col, -1)
    cv2.rectangle(panel, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (120, 120, 120), 1)
    cv2.putText(panel, "confidence", (bar_x + 4, bar_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # Threshold marker
    thresh_x = bar_x + int(bar_w * 0.4)
    cv2.line(panel, (thresh_x, bar_y - 4), (thresh_x, bar_y + bar_h + 4),
             (255, 200, 0), 2)

    return panel


def compute_geo_yaw(ctrl):
    cyl_w  = data.body("red_block").xpos.copy()
    palm_w = data.site_xpos[ctrl.right_palm_site_id].copy()
    to_cyl = cyl_w[:2] - palm_w[:2]
    approach = np.arctan2(to_cyl[1], to_cyl[0])
    _, pq = ctrl._get_base_pose()
    pyaw = np.arctan2(2*(pq[0]*pq[3]+pq[1]*pq[2]),
                      1 - 2*(pq[2]**2+pq[3]**2))
    return approach - pyaw

# ── Main loop ─────────────────────────────────────────────────────────────────
cv2.namedWindow("Vision Debug", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Vision Debug", 640 + 20, 240 + 180 + 20)

sim_time  = 0.0
ctrl_step = 0
do_reset  = [False]

def on_key_mujoco(key):
    if key == 32: do_reset[0] = True

with mujoco.viewer.launch_passive(model, data, key_callback=on_key_mujoco) as v:
    t0 = time.time()
    while v.is_running():

        if do_reset[0]:
            spawn(); do_reset[0] = False

        wall = time.time() - t0
        if wall - sim_time > 0.05: sim_time = wall - 0.05

        while sim_time < wall:
            data.qpos[:7] = LOCKED_QPOS
            data.qvel[:6] = 0.0

            # Keep reacher active pointing at cylinder
            ctrl.reach_active = True; ctrl.input_mode = "reach"
            cyl_w   = data.body("red_block").xpos.copy()
            palm_w  = data.site_xpos[ctrl.right_palm_site_id].copy()

            target_pos = ctrl.step()
            ctrl.apply_pd_control(target_pos)
            mujoco.mj_step(model, data)
            ctrl_step += 1; sim_time += model.opt.timestep

        # ── Vision update ─────────────────────────────────────────────────────
        head_id  = estimator.head_cam_id
        wrist_id = estimator.wrist_cam_id

        bgr_head  = estimator._render(head_id)  if head_id  >= 0 else None
        bgr_wrist = estimator._render(wrist_id) if wrist_id >= 0 else None

        cyl_w  = data.body("red_block").xpos.copy()
        palm_w = data.site_xpos[ctrl.right_palm_site_id].copy()
        dist   = float(np.linalg.norm(palm_w[:2] - cyl_w[:2]))
        use_stereo = (dist < WRIST_ENGAGE_DIST
                      and head_id >= 0 and wrist_id >= 0)

        strategy = "STEREO (head+wrist)" if use_stereo else "SINGLE (head)"
        if head_id < 0 and wrist_id >= 0:
            strategy = "SINGLE (wrist)"

        # Run estimator
        axis, conf = estimator.update(palm_world=palm_w, cyl_world=cyl_w)
        vision_yaw = estimator.wrist_yaw_for_grab(ctrl)
        geo_yaw    = compute_geo_yaw(ctrl)

        # ── Build annotated frames ─────────────────────────────────────────────
        H, W = estimator.H, estimator.W

        if bgr_head is not None:
            ann_head, _ = annotate_frame(
                bgr_head, head_id, estimator.head_K, "HEAD CAMERA")
        else:
            ann_head = np.zeros((H, W, 3), dtype=np.uint8)
            cv2.putText(ann_head, "head cam N/A", (20, H//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 80), 1)

        if bgr_wrist is not None:
            ann_wrist, _ = annotate_frame(
                bgr_wrist, wrist_id, estimator.wrist_K, "WRIST CAMERA")
        else:
            ann_wrist = np.zeros((H, W, 3), dtype=np.uint8)
            cv2.putText(ann_wrist, "wrist cam N/A", (20, H//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 80), 1)

        # Add stereo indicator
        if use_stereo:
            for img in (ann_head, ann_wrist):
                cv2.putText(img, "STEREO", (img.shape[1]//2 - 40, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        top_row = np.hstack([ann_head, ann_wrist])

        diag = make_diag_panel(
            top_row.shape[1], estimator, ctrl,
            cyl_w, palm_w, strategy, vision_yaw, geo_yaw)

        # Divider line
        divider = np.full((4, top_row.shape[1], 3), 60, dtype=np.uint8)
        display = np.vstack([top_row, divider, diag])

        cv2.imshow("Vision Debug", display)
        key = cv2.waitKey(1)
        if key in (ord('q'), 27):   # Q or Esc
            break

        v.sync()

cv2.destroyAllWindows()
