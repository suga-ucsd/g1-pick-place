"""
auto_pick_place.py — Scripted pick-and-place for the G1 robot.

Reuses G1Controller, ONNXPolicy, CameraRenderer, set_armature from run.py verbatim.
Adds only: a 5-phase state machine that sets velocity commands and reach targets
automatically instead of reading keyboard input.

Phases:
  WALK_TO_TABLE → REACH_DOWN → GRASP → TRANSPORT → PLACE → DONE

Usage:
  python auto_pick_place.py
"""

import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# ── Reuse everything from run.py ────────────────────────────────────────────
from run import G1Controller, ONNXPolicy, CameraRenderer, set_armature

SCRIPT_DIR = Path(__file__).resolve().parent

# ── TUNE: pelvis XY stop positions (world frame) ────────────────────────────
# Run run.py manually, walk to a good spot, and read data.qpos[:2] to find these.
BROWN_TABLE_XY  = np.array([0.10, 0.0])   # stop here to reach the cylinder
BLUE_TABLE_XY   = np.array([0.10, -0.65]) # stop here to place on blue table

WALK_THRESH     = 0.08   # metres — arrival tolerance
GRASP_THRESH    = 0.07   # metres — wrist-to-cylinder distance that triggers grasp

# ── TUNE: reach targets in pelvis frame (forward, left, up) ─────────────────
# Use run.py reach mode to find a target that puts the palm near the cylinder.
# The reacher coordinate frame: +x = forward (in front of pelvis),
#                               +y = left,  +z = up.
# The cylinder is on the brown table at ~71.3 cm height.
# With the robot standing ~0.76 m at pelvis, the cylinder is ~below pelvis level.
REACH_ABOVE_CYL = np.array([ 0.40, -0.15, -0.30], dtype=np.float32)  # approach
REACH_AT_CYL    = np.array([ 0.40, -0.15, -0.45], dtype=np.float32)  # grasp depth
REACH_CARRY     = np.array([ 0.35, -0.15, -0.10], dtype=np.float32)  # raised for transport
REACH_PLACE     = np.array([ 0.40, -0.20, -0.35], dtype=np.float32)  # over blue table

# ── Simple proportional walk-toward controller ───────────────────────────────
def walk_toward(current_xy, target_xy, max_speed=0.25):
    err  = target_xy - current_xy
    dist = np.linalg.norm(err)
    if dist < 0.01:
        return 0.0, 0.0
    speed = min(max_speed, dist * 1.2)
    d = err / dist
    return float(d[0] * speed), float(d[1] * speed)


# ── State machine ────────────────────────────────────────────────────────────
class PickPlaceStateMachine:

    def __init__(self, model, data, ctrl: G1Controller):
        self.model = model
        self.data  = data
        self.ctrl  = ctrl
        self.phase = "WALK_TO_TABLE"
        self.timer = 0   # steps in current phase

    def _pelvis_xy(self):
        return self.data.qpos[:2].copy()

    def _cylinder_pos(self):
        # Adjust body name to match your scene.xml
        for name in ["red_cylinder", "cylinder", "object"]:
            try:
                return self.data.body(name).xpos.copy()
            except KeyError:
                pass
        # Fallback: robot uses qpos[0..35], cylinder freejoint starts at qpos[36]
        return self.data.qpos[36:39].copy()

    def _wrist_pos(self):
        return self.data.site_xpos[self.ctrl.right_palm_site_id].copy()

    def step(self):
        pelvis_xy  = self._pelvis_xy()
        cyl_pos    = self._cylinder_pos()
        wrist_pos  = self._wrist_pos()
        wrist_dist = np.linalg.norm(wrist_pos - cyl_pos)

        # ── WALK_TO_TABLE ───────────────────────────────────────────────────
        if self.phase == "WALK_TO_TABLE":
            vx, vy = walk_toward(pelvis_xy, BROWN_TABLE_XY)
            self.ctrl.lin_vel_x = vx
            self.ctrl.lin_vel_y = vy
            if np.linalg.norm(pelvis_xy - BROWN_TABLE_XY) < WALK_THRESH:
                self._next("REACH_DOWN")
                self.ctrl.lin_vel_x = self.ctrl.lin_vel_y = 0.0
                self.ctrl.reach_active = True
                self.ctrl.input_mode   = "reach"
                self.ctrl.reach_target[:] = REACH_ABOVE_CYL

        # ── REACH_DOWN ──────────────────────────────────────────────────────
        elif self.phase == "REACH_DOWN":
            # Approach from above first, then descend to grasp depth
            self.ctrl.reach_target[:] = REACH_ABOVE_CYL if self.timer < 80 else REACH_AT_CYL
            if wrist_dist < GRASP_THRESH and self.timer > 80:
                self._next("GRASP")
            if self.timer > 300:   # timeout — retry descent
                self.timer = 80

        # ── GRASP ───────────────────────────────────────────────────────────
        elif self.phase == "GRASP":
            self.ctrl.reach_target[:] = REACH_AT_CYL
            self.ctrl.grip_closed = True
            if self.timer > 60:   # wait ~0.3 s for fingers to close
                # Brown table surface ≈ 0.713 m + cylinder half-height 0.035 m
                if cyl_pos[2] > 0.748 + 0.015:
                    print(f"[GRASP] Lifted to z={cyl_pos[2]:.3f} ✓")
                    self._next("TRANSPORT")
                    self.ctrl.reach_target[:] = REACH_CARRY
                else:
                    print(f"[GRASP] Not lifted (z={cyl_pos[2]:.3f}), retrying")
                    self.ctrl.grip_closed = False
                    self._next("REACH_DOWN")

        # ── TRANSPORT ───────────────────────────────────────────────────────
        elif self.phase == "TRANSPORT":
            self.ctrl.grip_closed = True
            self.ctrl.reach_target[:] = REACH_CARRY
            vx, vy = walk_toward(pelvis_xy, BLUE_TABLE_XY)
            self.ctrl.lin_vel_x = vx
            self.ctrl.lin_vel_y = vy
            if np.linalg.norm(pelvis_xy - BLUE_TABLE_XY) < WALK_THRESH:
                self._next("PLACE")
                self.ctrl.lin_vel_x = self.ctrl.lin_vel_y = 0.0
                self.ctrl.reach_target[:] = REACH_PLACE

        # ── PLACE ───────────────────────────────────────────────────────────
        elif self.phase == "PLACE":
            self.ctrl.grip_closed = True
            self.ctrl.reach_target[:] = REACH_PLACE
            if self.timer > 80:   # wait for arm to settle, then release
                self.ctrl.grip_closed = False
                print("[PLACE] Released ✓")
                self._next("DONE")

        # ── DONE ────────────────────────────────────────────────────────────
        elif self.phase == "DONE":
            self.ctrl.lin_vel_x = self.ctrl.lin_vel_y = 0.0
            return False

        self.timer += 1
        return True

    def _next(self, phase):
        print(f"[PHASE] {self.phase} → {phase}  (timer={self.timer})")
        self.phase = phase
        self.timer = 0


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    with open(SCRIPT_DIR / "model_config.json") as f:
        config = json.load(f)
    joint_names = config["joint_names"]

    model = mujoco.MjModel.from_xml_path(str(SCRIPT_DIR / "scene.xml"))
    model.opt.timestep = 0.005
    set_armature(model, joint_names)
    data = mujoco.MjData(model)

    # Same spawn as run.py
    data.qpos[0] = -0.6
    data.qpos[2] = 0.76
    data.qpos[3:7] = [1, 0, 0, 0]
    for name, value in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7 + joint_names.index(name)] = value
    mujoco.mj_forward(model, data)

    ctrl = G1Controller(
        model, data,
        ONNXPolicy(str(SCRIPT_DIR / "walker.onnx")),
        ONNXPolicy(str(SCRIPT_DIR / "croucher.onnx")),
        ONNXPolicy(str(SCRIPT_DIR / "rotator.onnx")),
        config,
        right_reacher=ONNXPolicy(str(SCRIPT_DIR / "right_reacher.onnx")),
    )
    sm = PickPlaceStateMachine(model, data, ctrl)

    try:
        import cv2
        cam     = CameraRenderer(model, data, 320, 240)
        use_cam = True
    except Exception:
        use_cam = False

    decimation = 4
    ctrl_step  = 0
    target_pos = ctrl.default_joint_pos.copy()
    sim_time   = 0.0
    last_cam   = 0.0

    with mujoco.viewer.launch_passive(model, data) as v:
        t0 = time.time()
        while v.is_running():
            wall = time.time() - t0
            if wall - sim_time > 0.05:
                sim_time = wall - 0.05

            while sim_time < wall:
                if ctrl_step % decimation == 0:
                    if not sm.step():
                        print("Done.")
                        time.sleep(3)
                        return
                    target_pos = ctrl.step()
                ctrl.apply_pd_control(target_pos)
                mujoco.mj_step(model, data)
                ctrl_step += 1
                sim_time  += model.opt.timestep

            v.sync()

            if use_cam and time.time() - last_cam > 0.1:
                last_cam = time.time()
                cv2.imshow("Head",  cv2.cvtColor(cam.render("head_cam"),  cv2.COLOR_RGB2BGR))
                cv2.imshow("Wrist", cv2.cvtColor(cam.render("wrist_cam"), cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)

    if use_cam:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
