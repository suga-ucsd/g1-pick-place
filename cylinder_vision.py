"""
cylinder_vision.py

Estimates the cylinder's 3D axis orientation from the head and wrist cameras
using OpenCV.  No depth sensor needed — uses:

  1. Color segmentation (HSV) to isolate the cylinder in each view
  2. PCA on the 2D contour to get image-plane axis direction per camera
  3. Back-projection through the camera intrinsics to get a 3D ray per camera
  4. When wrist camera is close enough, stereo triangulation of matched edge
     points gives a real 3D point cloud → PCA on that cloud gives the axis

The estimated axis is returned as a unit vector in world frame and fed
directly into the wrist PID in grab_test.py.

Usage (add to grab_test.py):
    from cylinder_vision import CylinderOrientationEstimator
    estimator = CylinderOrientationEstimator(model, data)

    # In the sim loop (call at whatever rate you want, e.g. every 10 steps):
    result = estimator.update()
    if result is not None:
        desired_yaw = estimator.wrist_yaw_for_grab(ctrl)
        # feed desired_yaw into your wrist_yaw PID
"""

import cv2
import numpy as np
import mujoco

# ── HSV colour range for the red cylinder ─────────────────────────────────────
# Red wraps around 0° in HSV — we need two ranges.
RED_LOWER1 = np.array([  0,  80, 80])
RED_UPPER1 = np.array([ 10, 255, 255])
RED_LOWER2 = np.array([165,  80, 80])
RED_UPPER2 = np.array([180, 255, 255])

# Minimum contour area to count as a detection (pixels²)
MIN_CONTOUR_AREA = 200

# Stereo triangulation: use wrist camera when palm is within this world dist
WRIST_ENGAGE_DIST = 0.4   # metres

def _red_mask(bgr_frame):
    """Return a binary mask for red pixels in a BGR image."""
    hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
    m1  = cv2.inRange(hsv, RED_LOWER1, RED_UPPER1)
    m2  = cv2.inRange(hsv, RED_LOWER2, RED_UPPER2)
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8), iterations=2)
    return mask


def _largest_contour(mask):
    """Return the largest contour in mask, or None."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    return c if cv2.contourArea(c) > MIN_CONTOUR_AREA else None


def _pca_axis(contour):
    """
    Run PCA on contour points.
    Returns (centre_2d, principal_axis_2d, minor_axis_2d, aspect_ratio).
    aspect_ratio ≈ 1  → circular (top view)
    aspect_ratio >> 1 → elongated (side view)
    """
    pts  = contour.reshape(-1, 2).astype(np.float32)
    mean = pts.mean(axis=0)
    pts_c = pts - mean
    cov   = (pts_c.T @ pts_c) / len(pts_c)
    evals, evecs = np.linalg.eigh(cov)
    # eigh returns ascending order
    major = evecs[:, 1]   # largest eigenvalue
    minor = evecs[:, 0]
    ratio = np.sqrt(evals[1] / (evals[0] + 1e-9))
    return mean, major, minor, ratio


def _backproject_ray(px, py, K):
    """
    Given pixel (px, py) and 3×3 intrinsic matrix K,
    return unit ray in camera frame.
    """
    ray = np.linalg.inv(K) @ np.array([px, py, 1.0])
    return ray / np.linalg.norm(ray)


def _triangulate(p1, d1, p2, d2):
    """
    Triangulate a 3-D point from two rays:
      ray1: origin p1, direction d1
      ray2: origin p2, direction d2
    Returns midpoint of the closest approach segment.
    """
    n   = np.cross(d1, d2)
    n1  = np.cross(d1, n)
    n2  = np.cross(d2, n)
    d   = p2 - p1
    t1  = np.dot(d, n2) / (np.dot(d1, n2) + 1e-9)
    t2  = np.dot(-d, n1) / (np.dot(d2, n1) + 1e-9)
    pt1 = p1 + t1 * d1
    pt2 = p2 + t2 * d2
    return (pt1 + pt2) * 0.5


# ── Main estimator class ──────────────────────────────────────────────────────

class CylinderOrientationEstimator:
    """
    Estimates cylinder axis in world frame from head + wrist cameras.

    Parameters
    ----------
    model, data : mujoco.MjModel, mujoco.MjData
    head_cam    : name of the head camera in the XML
    wrist_cam   : name of the wrist camera in the XML
    render_w/h  : resolution to render at
    """

    def __init__(self, model, data,
                 head_cam="head_camera", wrist_cam="wrist_camera",
                 render_w=320, render_h=240):
        self.model = model
        self.data  = data
        self.W     = render_w
        self.H     = render_h

        self.head_cam_id  = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, head_cam)
        self.wrist_cam_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, wrist_cam)

        if self.head_cam_id  < 0: print(f"[WARN] camera '{head_cam}' not found")
        if self.wrist_cam_id < 0: print(f"[WARN] camera '{wrist_cam}' not found")

        self.renderer = mujoco.Renderer(model, height=render_h, width=render_w)

        # Intrinsics — derived from MuJoCo fovy
        self.head_K  = self._intrinsics(head_cam)
        self.wrist_K = self._intrinsics(wrist_cam)

        # Running estimate (world frame unit vector, initially vertical)
        self.axis_world   = np.array([0., 0., 1.], dtype=float)
        self.confidence   = 0.0   # 0–1

        # History for smoothing (EMA)
        self._ema_alpha   = 0.15

        # Debug frames (set show_debug=True to open cv2 windows)
        self.show_debug   = False

    # ── Intrinsics ────────────────────────────────────────────────────────────

    def _intrinsics(self, cam_name):
        """Build a 3×3 K matrix from the MuJoCo camera fovy."""
        cam_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id < 0:
            # Fallback: assume 60° fovy
            fovy = 60.0
        else:
            fovy = self.model.cam_fovy[cam_id]
        fy = (self.H / 2.0) / np.tan(np.radians(fovy / 2.0))
        fx = fy   # square pixels in MuJoCo
        cx, cy = self.W / 2.0, self.H / 2.0
        return np.array([[fx, 0, cx],
                         [0, fy, cy],
                         [0,  0,  1]], dtype=float)

    # ── Camera rendering ──────────────────────────────────────────────────────

    def _render(self, cam_id):
        """Render a BGR frame for the given camera id."""
        self.renderer.update_scene(self.data, camera=cam_id)
        rgb = self.renderer.render()
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # ── Camera extrinsics ─────────────────────────────────────────────────────

    def _cam_pose(self, cam_id):
        """
        Returns (pos, R) in world frame for a MuJoCo camera.
        pos : (3,) world position
        R   : (3,3) rotation — columns are cam X,Y,Z axes in world frame
        """
        pos = self.data.cam_xpos[cam_id].copy()
        R   = self.data.cam_xmat[cam_id].reshape(3, 3).copy()
        return pos, R

    # ── Single-camera axis estimate ───────────────────────────────────────────

    def _axis_from_single_cam(self, bgr, cam_id, K):
        """
        Estimate the cylinder axis direction (world frame) from one camera.
        Uses the elongation of the red mask contour.

        Returns (axis_world, confidence) or (None, 0).
        """
        mask  = _red_mask(bgr)
        cntr  = _largest_contour(mask)
        if cntr is None:
            return None, 0.0

        centre_px, major_2d, _, aspect = _pca_axis(cntr)

        # aspect ratio: high → we see the cylinder from the side (axis visible)
        #               low  → we see the top (axis ≈ camera Z)
        conf = float(np.clip((aspect - 1.0) / 4.0, 0.0, 1.0))

        if aspect < 1.3:
            # nearly circular → cylinder points toward the camera
            pos, R = self._cam_pose(cam_id)
            # Cylinder axis ≈ camera optical axis (cam Z in world)
            axis_cam   = np.array([0., 0., 1.])
            axis_world = R @ axis_cam
            return axis_world / np.linalg.norm(axis_world), conf * 0.3

        # Elongated: major_2d is the image-plane projection of the 3-D axis.
        # Back-project both endpoints of the major axis.
        length     = np.sqrt(cv2.contourArea(cntr) * aspect) * 0.5
        pt_a_px    = centre_px + major_2d * length
        pt_b_px    = centre_px - major_2d * length

        ray_a = _backproject_ray(pt_a_px[0], pt_a_px[1], K)
        ray_b = _backproject_ray(pt_b_px[0], pt_b_px[1], K)

        pos, R = self._cam_pose(cam_id)
        ray_a_w = R @ ray_a
        ray_b_w = R @ ray_b

        # The axis direction is the difference of the back-projected rays
        axis_world = ray_a_w - ray_b_w
        n = np.linalg.norm(axis_world)
        if n < 1e-6:
            return None, 0.0

        if self.show_debug:
            vis = bgr.copy()
            cv2.drawContours(vis, [cntr], -1, (0, 255, 0), 2)
            c = tuple(centre_px.astype(int))
            e = tuple((centre_px + major_2d * 40).astype(int))
            cv2.arrowedLine(vis, c, e, (255, 0, 255), 2)
            cv2.imshow(f"cam_{cam_id}", vis)
            cv2.waitKey(1)

        return axis_world / n, conf

    # ── Stereo point cloud ────────────────────────────────────────────────────

    def _axis_from_stereo(self, bgr_head, bgr_wrist):
        """
        Triangulate edge points of the cylinder from head + wrist cameras
        to build a 3-D point cloud, then PCA to get the axis.

        Returns (axis_world, confidence) or (None, 0).
        """
        def edge_pixels(bgr, K_mat):
            mask  = _red_mask(bgr)
            cntr  = _largest_contour(mask)
            if cntr is None:
                return None
            # Take every 5th contour point as a sample
            pts = cntr[::5].reshape(-1, 2).astype(float)
            return pts

        pts_h = edge_pixels(bgr_head,  self.head_K)
        pts_w = edge_pixels(bgr_wrist, self.wrist_K)
        if pts_h is None or pts_w is None:
            return None, 0.0

        pos_h, R_h = self._cam_pose(self.head_cam_id)
        pos_w, R_w = self._cam_pose(self.wrist_cam_id)

        # Triangulate each head-pixel ray against the wrist camera centre ray
        # (approximate: pair each head point with the wrist cam centroid ray)
        wrist_cntr  = pts_w.mean(axis=0)
        wrist_ray_w = R_w @ _backproject_ray(wrist_cntr[0], wrist_cntr[1],
                                              self.wrist_K)

        cloud = []
        for px, py in pts_h:
            ray_h_w = R_h @ _backproject_ray(px, py, self.head_K)
            pt3d    = _triangulate(pos_h, ray_h_w, pos_w, wrist_ray_w)
            cloud.append(pt3d)

        cloud = np.array(cloud)
        if len(cloud) < 6:
            return None, 0.0

        # PCA on the 3-D cloud
        centroid = cloud.mean(axis=0)
        cov      = (cloud - centroid).T @ (cloud - centroid)
        evals, evecs = np.linalg.eigh(cov)
        axis_world = evecs[:, -1]   # principal axis

        conf = float(np.clip(len(cloud) / 30.0, 0.0, 1.0))
        return axis_world / np.linalg.norm(axis_world), conf

    # ── Public API ────────────────────────────────────────────────────────────

    def update(self, palm_world=None, cyl_world=None):
        """
        Run one estimation cycle.  Call this every N sim steps.

        Parameters
        ----------
        palm_world : (3,) palm position in world — used to decide whether
                     to engage the wrist camera for stereo
        cyl_world  : (3,) cylinder position — used for distance check

        Returns
        -------
        axis_world : (3,) smoothed cylinder axis unit vector in world frame
        confidence : float 0–1
        """
        head_ok  = self.head_cam_id  >= 0
        wrist_ok = self.wrist_cam_id >= 0

        bgr_head  = self._render(self.head_cam_id)  if head_ok  else None
        bgr_wrist = self._render(self.wrist_cam_id) if wrist_ok else None

        # Decide strategy
        use_stereo = False
        if palm_world is not None and cyl_world is not None:
            dist = float(np.linalg.norm(
                np.array(palm_world)[:2] - np.array(cyl_world)[:2]))
            use_stereo = (dist < WRIST_ENGAGE_DIST and head_ok and wrist_ok)

        if use_stereo:
            axis, conf = self._axis_from_stereo(bgr_head, bgr_wrist)
        else:
            axis, conf = None, 0.0
            # Try head first, fall back to wrist
            if head_ok:
                axis, conf = self._axis_from_single_cam(
                    bgr_head, self.head_cam_id, self.head_K)
            if (axis is None or conf < 0.3) and wrist_ok:
                ax2, cf2 = self._axis_from_single_cam(
                    bgr_wrist, self.wrist_cam_id, self.wrist_K)
                if ax2 is not None and cf2 > conf:
                    axis, conf = ax2, cf2

        if axis is not None:
            # Ensure axis always points "up" (consistent sign)
            if axis[2] < 0:
                axis = -axis
            # EMA smoothing
            self.axis_world = (self._ema_alpha * axis
                               + (1 - self._ema_alpha) * self.axis_world)
            n = np.linalg.norm(self.axis_world)
            if n > 1e-6:
                self.axis_world /= n
            self.confidence = (self._ema_alpha * conf
                               + (1 - self._ema_alpha) * self.confidence)

        return self.axis_world.copy(), self.confidence

    def wrist_yaw_for_grab(self, ctrl):
        """
        Convert the estimated cylinder axis to a wrist_yaw target
        in pelvis-relative frame.

        The axis is projected to the XY plane → gives the approach angle
        the wrist should match.
        """
        axis_xy = self.axis_world[:2].copy()
        n = np.linalg.norm(axis_xy)
        if n < 1e-4:
            # Cylinder is vertical — face palm toward it based on position
            return None   # caller should fall back to position-based yaw

        # Perpendicular to the cylinder axis in XY = the approach direction
        perp = np.array([-axis_xy[1], axis_xy[0]]) / n
        approach_angle = np.arctan2(perp[1], perp[0])

        _, pelvis_quat = ctrl._get_base_pose()
        pelvis_yaw = np.arctan2(
            2*(pelvis_quat[0]*pelvis_quat[3] + pelvis_quat[1]*pelvis_quat[2]),
            1 - 2*(pelvis_quat[2]**2 + pelvis_quat[3]**2))

        return approach_angle - pelvis_yaw

    def debug_frame(self, cam="head"):
        """Return the latest BGR frame for external display."""
        cam_id = self.head_cam_id if cam == "head" else self.wrist_cam_id
        if cam_id < 0: return None
        return self._render(cam_id)
