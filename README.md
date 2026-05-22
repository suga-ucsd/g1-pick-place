# Visual Servo (Ground-Truth Orientation Control)

This project implements a **state-machine-driven humanoid manipulation pipeline** in MuJoCo using pretrained ONNX policies and ground-truth orientation control.

The robot:
1. Walks to a cylinder  
2. Reaches and aligns wrist using PID  
3. Grasps  
4. Carries  
5. Delivers and releases  

---

## 🚀 Features

- Hybrid control:
  - Learned policies (walker, reacher, rotator)
  - Analytical control (wrist orientation PID)
- Ground-truth pose from MuJoCo (no perception in control loop)
- Debug visualization (OpenCV + camera overlays)
- Modular state machine

---

## 📦 Requirements

### System
- Linux (tested on Ubuntu)
- Python ≥ 3.8

### Dependencies

```bash
pip install numpy opencv-python mujoco
