import cv2
import numpy as np
import math
import sys
import os
import mediapipe as mp
from scipy.spatial.transform import Rotation as Rscipy

# Add parent directory to path to allow importing from features
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features.virtualMonitor import create_monitor_plane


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


def compute_head_pose_pca(face_landmarks, indices, ref_matrix_container, w, h):
    """
    Compute head pose (position and orientation) using PCA on selected landmark region.
    """
    # Extract 3D positions of selected landmarks
    points_3d = np.array([
        [face_landmarks[i].x * w, face_landmarks[i].y * h, face_landmarks[i].z * w]
        for i in indices
    ], dtype=float)
    
    # Compute the average position as the center of this substructure
    center = np.mean(points_3d, axis=0)
    
    # PCA-based orientation: Compute eigenvectors of the covariance matrix
    centered = points_3d - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvecs = eigvecs[:, np.argsort(-eigvals)]  # Sort by descending eigenvalue (major axes)
    
    # Ensure the orientation matrix is right-handed
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 2] *= -1
    
    # Convert to Euler angles and re-construct rotation matrix
    r = Rscipy.from_matrix(eigvecs)
    roll, pitch, yaw = r.as_euler('zyx', degrees=False)
    yaw *= 1
    roll *= 1
    R_final = Rscipy.from_euler('zyx', [roll, pitch, yaw]).as_matrix()
    
    # Stabilize rotation with reference matrix to avoid flipping during eigenvector sign change
    if ref_matrix_container[0] is None:
        ref_matrix_container[0] = R_final.copy()
    else:
        R_ref = ref_matrix_container[0]
        for i in range(3):
            if np.dot(R_final[:, i], R_ref[:, i]) < 0:
                R_final[:, i] *= -1
        ref_matrix_container[0] = R_final.copy()
    
    return center, R_final, points_3d


def main():
    """
    Main function that displays a 3D face from MediaPipe in a 3D scene.
    Shows both camera feed and simulation 3D visualization.
    Press 'q' to quit.
    """
    # Initialize MediaPipe Face Mesh
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        refine_landmarks=True,
        max_num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Unable to access webcam")
    
    # Get camera dimensions
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    
    # Nose-only landmark indices for stable scale tracking
    nose_indices = [4, 45, 275, 220, 440, 1, 5, 51, 281, 44, 274, 241, 
                    461, 125, 354, 218, 438, 195, 167, 393, 165, 391, 3, 248]
    
    # Reference matrix container for stable head pose
    R_ref_nose = [None]
    
    # Orbit camera settings (fixed - no keyboard controls)
    orbit_yaw = math.radians(-45.0)  # radians, left/right
    orbit_pitch = math.radians(10.0)  # radians, up/down
    orbit_radius = 1500.0  # distance from pivot point
    orbit_fov_deg = 50.0  # horizontal FOV for projection
    
    print("Secondary Window - 3D Face Visualization with MediaPipe")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        
        # Update actual frame dimensions
        h, w = frame.shape[:2]
        
        # Create black background for simulation view 
        sim = np.zeros((h, w, 3), dtype=np.uint8)
        
        head_center3d = None
        landmarks3d = None
        monitor_corners = None
        monitor_center = None
        monitor_normal = None
        units_per_cm = None
        
        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0].landmark
            
            # Compute head pose from nose landmarks
            head_center3d, R_final, nose_points_3d = compute_head_pose_pca(
                face_landmarks, nose_indices, R_ref_nose, w, h
            )
            
            # Build 3D landmarks in existing scale (x*w, y*h, z*w)
            landmarks3d = np.array([[p.x * w, p.y * h, p.z * w] for p in face_landmarks], dtype=float)
            
            # Create virtual monitor plane
            monitor_corners, monitor_center, monitor_normal, units_per_cm = create_monitor_plane(
                head_center3d, R_final, face_landmarks, w, h
            )
        
        if head_center3d is not None:
            # Compute pivot point (head center serves as pivot)
            pivot_w = head_center3d
            
            # --- Camera pose (orbit around pivot_w) ---
            f_px = _focal_px(w, orbit_fov_deg)
            cam_offset = _rot_y(orbit_yaw) @ (_rot_x(orbit_pitch) @ np.array([0.0, 0.0, orbit_radius]))
            cam_pos = pivot_w + cam_offset
            
            up_world = np.array([0.0, -1.0, 0.0])  # image-space up is -Y
            fwd = _normalize(pivot_w - cam_pos)  # look at pivot
            right = _normalize(np.cross(fwd, up_world))
            up = _normalize(np.cross(right, fwd))
            V = np.stack([right, up, fwd], axis=0)
            
            def project_point(P):
                """Project 3D point to 2D screen coordinates"""
                Pw = np.asarray(P, dtype=float)
                Pc = V @ (Pw - cam_pos)
                if Pc[2] <= 1e-3:
                    return None
                x = f_px * (Pc[0] / Pc[2]) + w * 0.5
                y = -f_px * (Pc[1] / Pc[2]) + h * 0.5
                if not (np.isfinite(x) and np.isfinite(y)):
                    return None
                return (int(x), int(y)), Pc[2]
            
            def draw_cross_3d(P, size=12, color=(255, 0, 255), thickness=2):
                """Draw a cross at 3D point P"""
                res = project_point(P)
                if res is None:
                    return
                (x, y), _ = res
                cv2.line(sim, (x - size, y), (x + size, y), color, thickness)
                cv2.line(sim, (x, y - size), (x, y + size), color, thickness)
            
            def draw_poly_3d(points, color=(0, 200, 255), thickness=2):
                """Draw a polygon from 3D points"""
                projs = [project_point(p) for p in points]
                if any(p is None for p in projs):
                    return
                p2 = [p[0] for p in projs]
                for a, b in zip(p2, p2[1:] + [p2[0]]):
                    cv2.line(sim, a, b, color, thickness)
            
            def draw_arrow_3d(P0, P1, color=(0, 200, 255), thickness=3):
                """Draw an arrow from P0 to P1"""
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
            
            # --- Landmarks ---
            if landmarks3d is not None:
                for P in landmarks3d:
                    res = project_point(P)
                    if res is not None:
                        cv2.circle(sim, res[0], 0, (200, 200, 200), -1)
            
            # --- Head center ---
            draw_cross_3d(head_center3d, size=12, color=(255, 0, 255), thickness=2)
            hc2d = project_point(head_center3d)
            if hc2d is not None:
                cv2.putText(sim, "Head Center", (hc2d[0][0] + 12, hc2d[0][1] - 12),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)
            
            # --- Monitor plane ---
            if monitor_corners is not None:
                # Draw monitor rectangle
                draw_poly_3d(monitor_corners, color=(0, 200, 255), thickness=2)
                # Draw diagonals
                draw_poly_3d([monitor_corners[0], monitor_corners[2]], color=(0, 150, 210), thickness=1)
                draw_poly_3d([monitor_corners[1], monitor_corners[3]], color=(0, 150, 210), thickness=1)
                
                # Draw monitor center
                if monitor_center is not None:
                    draw_cross_3d(monitor_center, size=8, color=(0, 200, 255), thickness=2)
                    # Draw monitor normal arrow
                    if monitor_normal is not None and units_per_cm is not None:
                        tip = np.asarray(monitor_center) + np.asarray(monitor_normal) * (20.0 * units_per_cm)
                        draw_arrow_3d(monitor_center, tip, color=(0, 220, 255), thickness=2)
        
        # Display both windows
        cv2.imshow("Camera Feed", frame)
        cv2.imshow("Head/Eye Simulation", sim)  
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

