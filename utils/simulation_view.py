"""
Simulation view rendering utilities for 3D visualization.
"""
import cv2
import numpy as np
import math


def _rot_x(a: float) -> np.ndarray:
    """Rotation matrix around X-axis"""
    ca, sa = math.cos(a), math.sin(a)
    return np.array([
        [1, 0, 0],
        [0, ca, -sa],
        [0, sa, ca]
    ], dtype=float)


def _rot_y(a: float) -> np.ndarray:
    """Rotation matrix around Y-axis"""
    ca, sa = math.cos(a), math.sin(a)
    return np.array([
        [ca, 0, sa],
        [0, 1, 0],
        [-sa, 0, ca]
    ], dtype=float)


def _normalize(v) -> np.ndarray:
    """Normalize a vector"""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _focal_px(width: int, fov_deg: float) -> float:
    """Calculate horizontal pinhole focal length"""
    return 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)


def render_simulation_view_orbit(
    h: int,
    w: int,
    orbit_yaw: float = 0.0,
    orbit_pitch: float = 0.0,
    orbit_radius: float = 1500.0,
    orbit_fov_deg: float = 50.0,
    sim_world_frozen: bool = False,
    orbit_pivot_frozen: np.ndarray = None,
    units_per_cm: float = 1.0,
    head_center3d: np.ndarray = None,
    sphere_world_l: np.ndarray = None,
    scaled_radius_l: float = None,
    sphere_world_r: np.ndarray = None,
    scaled_radius_r: float = None,
    iris3d_l: np.ndarray = None,
    iris3d_r: np.ndarray = None,
    left_locked: bool = False,
    right_locked: bool = False,
    landmarks3d: np.ndarray = None,
    combined_dir: np.ndarray = None,
    gaze_len: float = 430.0,
    monitor_corners: list = None,
    monitor_center: np.ndarray = None,
    monitor_normal: np.ndarray = None,
) -> np.ndarray:
    """
    Render a simulation 3D view from an orbiting camera perspective.
    
    Args:
        h: Image height
        w: Image width
        orbit_yaw: Camera yaw angle in radians (left/right)
        orbit_pitch: Camera pitch angle in radians (up/down)
        orbit_radius: Distance from pivot point
        orbit_fov_deg: Horizontal field of view in degrees
        sim_world_frozen: Whether the world is frozen at calibration
        orbit_pivot_frozen: Frozen pivot point (world space)
        units_per_cm: World units per centimeter
        head_center3d: Head center point in 3D (world space)
        sphere_world_l: Left eye sphere center (world space)
        scaled_radius_l: Scaled radius for left eye sphere
        sphere_world_r: Right eye sphere center (world space)
        scaled_radius_r: Scaled radius for right eye sphere
        iris3d_l: Left iris 3D position
        iris3d_r: Right iris 3D position
        left_locked: Whether left eye is locked
        right_locked: Whether right eye is locked
        landmarks3d: 3D landmarks array
        combined_dir: Combined gaze direction vector
        gaze_len: Length of gaze visualization
        monitor_corners: List of 4 monitor corner points (world space)
        monitor_center: Monitor center point (world space)
        monitor_normal: Monitor normal vector (world space)
        
    Returns:
        numpy.ndarray: Simulation view image (BGR)
    """
    if head_center3d is None:
        return np.zeros((h, w, 3), dtype=np.uint8)

    sim = np.zeros((h, w, 3), dtype=np.uint8)

    # Choose orbit pivot
    head_w = np.asarray(head_center3d, dtype=float)

    # If we've frozen the world, orbit around the frozen pivot (monitor center at calib)
    if sim_world_frozen and orbit_pivot_frozen is not None:
        pivot_w = np.asarray(orbit_pivot_frozen, dtype=float)
    else:
        if monitor_center is not None:
            pivot_w = (head_w + np.asarray(monitor_center, dtype=float)) * 0.5
        else:
            pivot_w = head_w

    # Camera pose (orbit around pivot_w)
    f_px = _focal_px(w, orbit_fov_deg)
    cam_offset = _rot_y(orbit_yaw) @ (_rot_x(orbit_pitch) @ np.array([0.0, 0.0, orbit_radius]))
    cam_pos = pivot_w + cam_offset

    up_world = np.array([0.0, -1.0, 0.0])  # image-space up is -Y
    fwd = _normalize(pivot_w - cam_pos)  # look at pivot
    right = _normalize(np.cross(fwd, up_world))
    up = _normalize(np.cross(right, fwd))
    V = np.stack([right, up, fwd], axis=0)

    def project_point(P):
        Pw = np.asarray(P, dtype=float)
        Pc = V @ (Pw - cam_pos)
        if Pc[2] <= 1e-3:
            return None
        x = f_px * (Pc[0] / Pc[2]) + w * 0.5
        y = -f_px * (Pc[1] / Pc[2]) + h * 0.5
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
        return (int(x), int(y)), Pc[2]

    # Helper draw functions
    def draw_poly_3d(pts, color=(0, 200, 255), thickness=2):
        projs = [project_point(p) for p in pts]
        if any(p is None for p in projs):
            return
        p2 = [p[0] for p in projs]
        for a, b in zip(p2, p2[1:] + [p2[0]]):
            cv2.line(sim, a, b, color, thickness)

    def draw_cross_3d(P, size=12, color=(255, 0, 255), thickness=2):
        res = project_point(P)
        if res is None:
            return
        (x, y), _ = res
        cv2.line(sim, (x - size, y), (x + size, y), color, thickness)
        cv2.line(sim, (x, y - size), (x, y + size), color, thickness)

    def draw_arrow_3d(P0, P1, color=(0, 200, 255), thickness=3):
        a = project_point(P0)
        b = project_point(P1)
        if a is None or b is None:
            return
        p0, p1 = a[0], b[0]
        cv2.line(sim, p0, p1, color, thickness)
        v = np.array([p1[0] - p0[0], p1[1] - p0[1]], dtype=float)
        n = np.linalg.norm(v)
        if n > 1e-3:
            v /= n
            l = np.array([-v[1], v[0]])
            ah = 10
            a1 = (int(p1[0] - v[0] * ah + l[0] * ah * 0.6), int(p1[1] - v[1] * ah + l[1] * ah * 0.6))
            a2 = (int(p1[0] - v[0] * ah - l[0] * ah * 0.6), int(p1[1] - v[1] * ah - l[1] * ah * 0.6))
            cv2.line(sim, p1, a1, color, thickness)
            cv2.line(sim, p1, a2, color, thickness)

    # Draw landmarks
    if landmarks3d is not None:
        for P in landmarks3d:
            res = project_point(P)
            if res is not None:
                cv2.circle(sim, res[0], 0, (200, 200, 200), -1)

    # Draw head center
    draw_cross_3d(head_w, size=12, color=(255, 0, 255), thickness=2)
    hc2d = project_point(head_w)
    if hc2d is not None:
        cv2.putText(sim, "Head Center", (hc2d[0][0] + 12, hc2d[0][1] - 12),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)

    # Draw pivot visual (small cross + line to head and monitor)
    draw_cross_3d(pivot_w, size=8, color=(180, 120, 255), thickness=2)
    if monitor_center is not None:
        mc2d = project_point(monitor_center)
        pv2d = project_point(pivot_w)
        if mc2d is not None and pv2d is not None and hc2d is not None:
            cv2.line(sim, pv2d[0], hc2d[0], (160, 100, 255), 1)
            cv2.line(sim, pv2d[0], mc2d[0], (160, 100, 255), 1)

    # Draw eyes + per-eye gaze
    left_dir = None
    right_dir = None

    if left_locked and sphere_world_l is not None:
        res = project_point(sphere_world_l)
        if res is not None:
            (cx, cy), z = res
            r_px = max(2, int((scaled_radius_l if scaled_radius_l else 6) * f_px / max(z, 1e-3)))
            cv2.circle(sim, (cx, cy), r_px, (255, 255, 25), 1)
            if iris3d_l is not None:
                left_dir = np.asarray(iris3d_l) - np.asarray(sphere_world_l)
                p1 = project_point(np.asarray(sphere_world_l) + _normalize(left_dir) * gaze_len)
                if p1 is not None:
                    cv2.line(sim, (cx, cy), p1[0], (155, 155, 25), 1)
    elif iris3d_l is not None:
        res = project_point(iris3d_l)
        if res is not None:
            cv2.circle(sim, res[0], 2, (255, 255, 25), 1)

    if right_locked and sphere_world_r is not None:
        res = project_point(sphere_world_r)
        if res is not None:
            (cx, cy), z = res
            r_px = max(2, int((scaled_radius_r if scaled_radius_r else 6) * f_px / max(z, 1e-3)))
            cv2.circle(sim, (cx, cy), r_px, (25, 255, 255), 1)
            if iris3d_r is not None:
                right_dir = np.asarray(iris3d_r) - np.asarray(sphere_world_r)
                p1 = project_point(np.asarray(sphere_world_r) + _normalize(right_dir) * gaze_len)
                if p1 is not None:
                    cv2.line(sim, (cx, cy), p1[0], (25, 155, 155), 1)
    elif iris3d_r is not None:
        res = project_point(iris3d_r)
        if res is not None:
            cv2.circle(sim, res[0], 2, (25, 255, 255), 1)

    if left_locked and right_locked and sphere_world_l is not None and sphere_world_r is not None:
        origin_mid = (np.asarray(sphere_world_l) + np.asarray(sphere_world_r)) / 2.0
        if combined_dir is None and (left_dir is not None or right_dir is not None):
            parts = []
            if left_dir is not None:
                parts.append(_normalize(left_dir))
            if right_dir is not None:
                parts.append(_normalize(right_dir))
            if parts:
                combined_dir = _normalize(np.mean(parts, axis=0))
        if combined_dir is not None:
            p0 = project_point(origin_mid)
            p1 = project_point(origin_mid + _normalize(combined_dir) * (gaze_len * 1.2))
            if p0 is not None and p1 is not None:
                cv2.line(sim, p0[0], p1[0], (155, 200, 10), 2)

    # Draw monitor plane
    if monitor_corners is not None:
        def draw_poly(points, color, thickness):
            projs = [project_point(p) for p in points]
            if any(p is None for p in projs):
                return
            p2 = [p[0] for p in projs]
            for a, b in zip(p2, p2[1:] + [p2[0]]):
                cv2.line(sim, a, b, color, thickness)

        draw_poly(monitor_corners, (0, 200, 255), 2)
        draw_poly([monitor_corners[0], monitor_corners[2]], (0, 150, 210), 1)
        draw_poly([monitor_corners[1], monitor_corners[3]], (0, 150, 210), 1)
        if monitor_center is not None:
            draw_cross_3d(monitor_center, size=8, color=(0, 200, 255), thickness=2)
            if monitor_normal is not None:
                tip = np.asarray(monitor_center) + np.asarray(monitor_normal) * (20.0 * units_per_cm)
                draw_arrow_3d(monitor_center, tip, color=(0, 220, 255), thickness=2)

    # Draw gaze hit on monitor plane (circle at intersection)
    if (monitor_corners is not None and monitor_center is not None and monitor_normal is not None
        and combined_dir is not None and sphere_world_l is not None and sphere_world_r is not None):

        # Ray: origin at midpoint between eyes; direction = combined gaze
        O = (np.asarray(sphere_world_l, dtype=float) + np.asarray(sphere_world_r, dtype=float)) * 0.5
        D = _normalize(np.asarray(combined_dir, dtype=float))

        # Plane: through monitor_center with normal = monitor_normal
        C = np.asarray(monitor_center, dtype=float)
        N = _normalize(np.asarray(monitor_normal, dtype=float))

        denom = float(np.dot(N, D))
        if abs(denom) > 1e-6:
            t = float(np.dot(N, (C - O)) / denom)
            if t > 0.0:
                P = O + t * D  # world-space intersection point

                # Inside-quad test using monitor's local axes
                p0, p1, p2, p3 = [np.asarray(p, dtype=float) for p in monitor_corners]
                u = p1 - p0  # horizontal (width) vector
                v = p3 - p0  # vertical (height) vector
                wv = P - p0

                u_len2 = float(np.dot(u, u))
                v_len2 = float(np.dot(v, v))
                if u_len2 > 1e-9 and v_len2 > 1e-9:
                    a = float(np.dot(wv, u) / u_len2)  # 0..1 across width
                    b = float(np.dot(wv, v) / v_len2)  # 0..1 across height

                    if 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0:
                        # Project center to pixels
                        projP = project_point(P)
                        if projP is not None:
                            center_px = projP[0]

                            # Circle radius = 5% of monitor width (world), projected to pixels
                            width_world = math.sqrt(u_len2)
                            r_world = 0.05 * width_world
                            u_hat = u / max(width_world, 1e-9)

                            projR = project_point(P + u_hat * r_world)
                            if projR is not None:
                                r_px = int(max(1, np.linalg.norm(np.array(projR[0]) - np.array(center_px))))
                                cv2.circle(sim, center_px, r_px, (0, 255, 255), 2, lineType=cv2.LINE_AA)

    return sim

