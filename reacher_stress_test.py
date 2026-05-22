"""
reacher_stress_test.py

Sweeps the right_reacher policy through a grid of reach targets covering
its full claimed range, then logs how close the palm actually gets.

No walking — robot is spawned standing still.  The reacher runs for a fixed
number of steps at each target, then results are printed as a table.
"""

import json, time, itertools
from pathlib import Path
import mujoco, mujoco.viewer, numpy as np
from run import G1Controller, ONNXPolicy, set_armature

SCRIPT_DIR = Path(__file__).resolve().parent

# ── Target grid  (fwd, side, up) ─────────────────────────────────────────────
# These match the clip ranges used in G1Controller._handle_reach_key
FWD_VALS  = [-0.3, -0.1,  0.0,  0.2,  0.4,  0.6]   # forward/back
SIDE_VALS = [-0.6, -0.3, -0.2,  0.0,  0.1,  0.3]   # left/right
UP_VALS   = [-0.4, -0.2,  0.0,  0.2,  0.4,  0.6]   # down/up

STEPS_PER_TARGET = 300    # ~1.5 s of sim per target at dt=0.005
ARM_MAX_DELTA    = 0.012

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

ctrl = G1Controller(
    model, data,
    walker, croucher, rotator, config,
    right_reacher=right_reacher,
)

def spawn():
    mujoco.mj_resetData(model, data)
    data.qpos[0] = 0.0
    data.qpos[2] = 0.76
    data.qpos[3:7] = [1, 0, 0, 0]
    for name, val in config["default_joint_pos"].items():
        if name in joint_names:
            data.qpos[7 + joint_names.index(name)] = val
    mujoco.mj_forward(model, data)

# ── Build target list ─────────────────────────────────────────────────────────
targets = list(itertools.product(FWD_VALS, SIDE_VALS, UP_VALS))
total   = len(targets)
print(f"Stress test: {total} targets × {STEPS_PER_TARGET} steps each")
print(f"Est. sim time: {total * STEPS_PER_TARGET * model.opt.timestep:.0f}s  "
      f"(wall time much less)\n")

results = []   # (fwd, side, up, final_palm_err, reached_ok)

# ── Run ───────────────────────────────────────────────────────────────────────
with mujoco.viewer.launch_passive(model, data) as v:
    for i, (fwd, side, up) in enumerate(targets):
        spawn()

        # Reset controller state
        ctrl.last_action[:]     = 0
        ctrl.last_arm_action[:] = 0
        ctrl.last_arm_target    = ctrl._get_arm_joint_positions() + ctrl.arm_default_pos
        ctrl.frozen_arm_pos     = None
        ctrl.grip_closed        = False
        ctrl.lin_vel_x = ctrl.lin_vel_y = ctrl.ang_vel_z = 0.0
        ctrl.reach_active  = True
        ctrl.input_mode    = "reach"
        ctrl.reach_target[:]      = [fwd, side, up]
        ctrl.reach_orientation[:] = 0.0

        for _ in range(STEPS_PER_TARGET):
            target_pos = ctrl.step()
            ctrl.apply_pd_control(target_pos)
            mujoco.mj_step(model, data)

        palm = data.site_xpos[ctrl.right_palm_site_id].copy()
        pelvis_pos, pelvis_quat = ctrl._get_base_pose()

        # Convert reach_target (pelvis-relative) to world for comparison
        def quat_rotate(q, v):
            w, xyz = q[0], q[1:4]
            t = np.cross(xyz, v) * 2
            return v + w * t + np.cross(xyz, t)

        target_world = pelvis_pos + quat_rotate(pelvis_quat, ctrl.reach_target)
        err = float(np.linalg.norm(palm - target_world))
        ok  = err < 0.08   # within 8 cm = "reached"

        results.append((fwd, side, up, err, ok))

        status = "OK  " if ok else "MISS"
        print(f"[{i+1:4d}/{total}] {status}  fwd={fwd:+.2f} side={side:+.2f} "
              f"up={up:+.2f}  palm_err={err:.3f}m")
        v.sync()

# ── Summary ───────────────────────────────────────────────────────────────────
errs    = [r[3] for r in results]
reached = [r for r in results if r[4]]
missed  = [r for r in results if not r[4]]

print("\n" + "=" * 60)
print(f"RESULTS: {len(reached)}/{total} targets reached  "
      f"({100*len(reached)/total:.1f}%)")
print(f"  mean err : {np.mean(errs):.3f} m")
print(f"  max  err : {np.max(errs):.3f} m  "
      f"@ fwd={results[np.argmax(errs)][0]:+.2f} "
      f"side={results[np.argmax(errs)][1]:+.2f} "
      f"up={results[np.argmax(errs)][2]:+.2f}")
print(f"  min  err : {np.min(errs):.3f} m  "
      f"@ fwd={results[np.argmin(errs)][0]:+.2f} "
      f"side={results[np.argmin(errs)][1]:+.2f} "
      f"up={results[np.argmin(errs)][2]:+.2f}")

if missed:
    print(f"\nMISSED targets ({len(missed)}):")
    for fwd, side, up, err, _ in missed:
        print(f"  fwd={fwd:+.2f}  side={side:+.2f}  up={up:+.2f}  err={err:.3f}m")
print("=" * 60)
