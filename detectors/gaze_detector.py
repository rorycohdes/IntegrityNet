import cv2
import mediapipe as mp
import numpy as np
import math
from collections import deque



mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    refine_landmarks=True,
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ========== Eye Sphere Tracking State (from reference repo) ==========
# Nose-only landmark indices for stable scale tracking
nose_indices = [4, 45, 275, 220, 440, 1, 5, 51, 281, 44, 274, 241, 
                461, 125, 354, 218, 438, 195, 167, 393, 165, 391, 3, 248]

# Eye sphere calibration state
left_sphere_locked = False
right_sphere_locked = False
left_sphere_local_offset = None
right_sphere_local_offset = None
left_calibration_nose_scale = None
right_calibration_nose_scale = None
base_radius = 20.0  # reference script uses ~20 px radius at calibration distance
R_ref_nose = [None]

# ========== Helper Functions ==========
def compute_scale(points_3d):
    """Robust scale estimate using average pairwise distance (matches reference repo)."""
    n = len(points_3d)
    if n < 2:
        return 1.0
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += np.linalg.norm(points_3d[i] - points_3d[j])
            count += 1
    return total / count if count else 1.0

def get_iris_3d(face_landmarks, img_w, img_h, eye='left'):
    """Get 3D position of iris center"""
    if eye == 'left':
        # Left iris center (landmark 468)
        lm = face_landmarks.landmark[468]
        return np.array([lm.x * img_w, lm.y * img_h, lm.z * img_w], dtype=float)
    else:
        # Right iris center (landmark 473)
        lm = face_landmarks.landmark[473]
        return np.array([lm.x * img_w, lm.y * img_h, lm.z * img_w], dtype=float)

def get_nose_points_3d(face_landmarks, nose_indices, img_w, img_h):
    """Get 3D positions of nose landmarks for scale calculation"""
    points = []
    for idx in nose_indices:
        if idx < len(face_landmarks.landmark):
            lm = face_landmarks.landmark[idx]
            points.append([lm.x * img_w, lm.y * img_h, lm.z * img_w])
    return np.array(points, dtype=float)

def draw_gaze(frame, eye_center, iris_center, eye_radius, color, gaze_length):
    """Draw per-eye gaze rays (reference-style)."""
    gaze_direction = iris_center - eye_center
    norm = np.linalg.norm(gaze_direction)
    if norm < 1e-6:
        return
    gaze_direction /= norm
    gaze_endpoint = eye_center + gaze_direction * gaze_length

    cv2.line(
        frame,
        (int(eye_center[0]), int(eye_center[1])),
        (int(gaze_endpoint[0]), int(gaze_endpoint[1])),
        color,
        2,
    )

    iris_offset = eye_center + gaze_direction * (1.2 * eye_radius)
    cv2.line(
        frame,
        (int(eye_center[0]), int(eye_center[1])),
        (int(iris_offset[0]), int(iris_offset[1])),
        color,
        1,
    )
    cv2.line(
        frame,
        (int(iris_offset[0]), int(iris_offset[1])),
        (int(gaze_endpoint[0]), int(gaze_endpoint[1])),
        color,
        1,
    )




def compute_head_pose_pca(face_landmarks, indices, ref_matrix_container, frame_w, frame_h):
    """Compute head pose (position and orientation) using PCA on selected landmark region."""
    points_3d = np.array([
        [face_landmarks[i].x * frame_w,
         face_landmarks[i].y * frame_h,
         face_landmarks[i].z * frame_w]
        for i in indices
    ], dtype=float)

    center = np.mean(points_3d, axis=0)

    # Compute head pose 
    centered = points_3d - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(-eigvals)
    eigvecs = eigvecs[:, order]
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 2] *= -1

    R_final = eigvecs
    if ref_matrix_container[0] is None:
        ref_matrix_container[0] = R_final.copy()
    else:
        R_ref = ref_matrix_container[0]
        for i in range(3):
            if np.dot(R_final[:, i], R_ref[:, i]) < 0:
                R_final[:, i] *= -1
        ref_matrix_container[0] = R_final.copy()

    return center, R_final, points_3d


def get_eye_sphere_local_offset(head_center, iris_3d, rmat, units_per_cm,
                                sphere_local_offset=None, calibration_scale=None, current_nose_scale=None):
    """
    Return the eye-sphere offset expressed in head-local coordinates.
    Uses locked calibration when available, otherwise derives it on the fly.
    """
    if (sphere_local_offset is not None and calibration_scale is not None
            and current_nose_scale is not None and calibration_scale > 1e-6):
        scale_ratio = current_nose_scale / calibration_scale
        return sphere_local_offset * scale_ratio

    camera_dir_world = np.array([0, 0, 1], dtype=float)
    camera_dir_local = rmat.T @ camera_dir_world
    iris_local = rmat.T @ (iris_3d - head_center)
    return iris_local + (base_radius * units_per_cm) * camera_dir_local


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Unable to access webcam")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    print("Eye Sphere Gaze Tracking (reference-style)")
    print("Press 'c' to lock spheres, 'q' to quit")

    combined_gaze_directions = deque(maxlen=10)
    sphere_world_l = None
    sphere_world_r = None
    scaled_radius_l = None
    scaled_radius_r = None
    latest_state = {}

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        frame_h, frame_w = frame.shape[:2]

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0].landmark
            left_iris = face_landmarks[468]
            right_iris = face_landmarks[473]

            head_center, R_final, nose_points_3d = compute_head_pose_pca(
                face_landmarks, nose_indices, R_ref_nose, frame_w, frame_h
            )

            current_nose_scale = compute_scale(nose_points_3d)
            iris_3d_left = np.array([left_iris.x * frame_w, left_iris.y * frame_h, left_iris.z * frame_w], dtype=float)
            iris_3d_right = np.array([right_iris.x * frame_w, right_iris.y * frame_h, right_iris.z * frame_w], dtype=float)

            latest_state = {
                "head_center": head_center,
                "R_final": R_final,
                "nose_points": nose_points_3d,
                "iris_left": iris_3d_left,
                "iris_right": iris_3d_right,
            }

            if left_sphere_locked and left_sphere_local_offset is not None and left_calibration_nose_scale:
                scale_ratio_l = current_nose_scale / left_qcalibration_nose_scale
                sphere_world_l = head_center + R_final @ (left_sphere_local_offset * scale_ratio_l)
                scaled_radius_l = max(4, int(base_radius * scale_ratio_l))
                cv2.circle(frame, (int(sphere_world_l[0]), int(sphere_world_l[1])), scaled_radius_l, (255, 255, 25), 2)
            else:
                scaled_radius_l = None
                cv2.circle(frame, (int(iris_3d_left[0]), int(iris_3d_left[1])), 10, (255, 25, 25), 2)

            if right_sphere_locked and right_sphere_local_offset is not None and right_calibration_nose_scale:
                scale_ratio_r = current_nose_scale / right_calibration_nose_scale
                sphere_world_r = head_center + R_final @ (right_sphere_local_offset * scale_ratio_r)
                scaled_radius_r = max(4, int(base_radius * scale_ratio_r))
                cv2.circle(frame, (int(sphere_world_r[0]), int(sphere_world_r[1])), scaled_radius_r, (25, 255, 255), 2)
            else:
                scaled_radius_r = None
                cv2.circle(frame, (int(iris_3d_right[0]), int(iris_3d_right[1])), 10, (25, 255, 25), 2)

            if left_sphere_locked and right_sphere_locked and sphere_world_l is not None and sphere_world_r is not None:
                draw_gaze(frame, sphere_world_l, iris_3d_left, scaled_radius_l or base_radius, (55, 255, 0), 130)
                draw_gaze(frame, sphere_world_r, iris_3d_right, scaled_radius_r or base_radius, (55, 255, 0), 130)

                left_dir = iris_3d_left - sphere_world_l
                right_dir = iris_3d_right - sphere_world_r
                left_dir /= np.linalg.norm(left_dir)
                right_dir /= np.linalg.norm(right_dir)

                combined_dir = (left_dir + right_dir) / 2.0
                combined_dir /= np.linalg.norm(combined_dir)
                combined_gaze_directions.append(combined_dir)

                avg_combined_direction = np.mean(combined_gaze_directions, axis=0)
                avg_combined_direction /= np.linalg.norm(avg_combined_direction)

                origin = (sphere_world_l + sphere_world_r) / 2.0
                endpoint = origin + avg_combined_direction * 200
                cv2.line(
                    frame,
                    (int(origin[0]), int(origin[1])),
                    (int(endpoint[0]), int(endpoint[1])),
                    (255, 255, 10),
                    3,
                )

                cv2.putText(
                    frame,
                    f"Gaze dir: ({avg_combined_direction[0]:.2f}, {avg_combined_direction[1]:.2f}, {avg_combined_direction[2]:.2f})",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                )

            status_text = "Eye Spheres: LOCKED" if left_sphere_locked and right_sphere_locked else "Press 'c' to lock eye spheres"
            status_color = (0, 255, 0) if left_sphere_locked and right_sphere_locked else (0, 0, 255)
            cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        cv2.imshow("Eye Sphere Gaze Tracking", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') and latest_state:
            head_center = latest_state["head_center"]
            R_final = latest_state["R_final"]
            nose_points_3d = latest_state["nose_points"]
            iris_3d_left = latest_state["iris_left"]
            iris_3d_right = latest_state["iris_right"]

            current_nose_scale = compute_scale(nose_points_3d)
            units_per_cm = current_nose_scale / 15.0 if current_nose_scale > 0 else 5.0

            camera_dir_world = np.array([0, 0, 1], dtype=float)
            camera_dir_local = R_final.T @ camera_dir_world

            left_sphere_local_offset = R_final.T @ (iris_3d_left - head_center)
            left_sphere_local_offset += (base_radius * units_per_cm) * camera_dir_local
            left_calibration_nose_scale = current_nose_scale
            left_sphere_locked = True

            right_sphere_local_offset = R_final.T @ (iris_3d_right - head_center)
            right_sphere_local_offset += (base_radius * units_per_cm) * camera_dir_local
            right_calibration_nose_scale = current_nose_scale
            right_sphere_locked = True

            print("[Calibration] Both eye spheres locked!")
            print(f"  Left sphere offset: {left_sphere_local_offset}")
            print(f"  Right sphere offset: {right_sphere_local_offset}")
            print(f"  Nose scale: {current_nose_scale:.3f}")

    cap.release()
    cv2.destroyAllWindows()


class GazeDetector:
    def __init__(self, x_score_multiplier=10, y_score_multiplier=10, threshold=.3):

        self.x_score_multiplier = x_score_multiplier
        self.y_score_multiplier = y_score_multiplier
        self.threshold = threshold


        self.last_lx = 0
        self.last_ly = 0
        self.last_rx = 0
        self.last_ry = 0

        self.face_3d = np.array([
            [0.0, 0.0, 0.0],            # Nose tip
            [0.0, -330.0, -65.0],       # Chin
            [-225.0, 170.0, -135.0],    # Left eye left corner
            [225.0, 170.0, -135.0],     # Right eye right corner
            [-150.0, -150.0, -125.0],   # Left Mouth corner
            [150.0, -150.0, -125.0]     # Right mouth corner
        ], dtype=np.float64)

        self.leye_3d = np.array(self.face_3d)
        self.leye_3d[:,0] += 225
        self.leye_3d[:,1] -= 175
        self.leye_3d[:,2] += 135

        self.reye_3d = np.array(self.face_3d)
        self.reye_3d[:,0] -= 225
        self.reye_3d[:,1] -= 175
        self.reye_3d[:,2] += 135

    

    def calculate_gaze_scores(self, face_2d):
        """
            Calculate gaze scores for both eyes based on iris positions.
            Returns: (lx_score, ly_score, rx_score, ry_score)
        """
        lx_score, ly_score = self.last_lx, self.last_ly
        rx_score, ry_score = self.last_rx, self.last_ry
            
        # Calculate left x gaze score
        if (face_2d[243, 0] - face_2d[130, 0]) != 0:
            lx_score = (face_2d[468, 0] - face_2d[130, 0]) / (face_2d[243, 0] - face_2d[130, 0])
            if abs(lx_score - self.last_lx) < self.threshold:
                lx_score = (lx_score + self.last_lx) / 2
            self.last_lx = lx_score

        # Calculate left y gaze score
        if (face_2d[23, 1] - face_2d[27, 1]) != 0:
            ly_score = (face_2d[468, 1] - face_2d[27, 1]) / (face_2d[23, 1] - face_2d[27, 1])
            if abs(ly_score - self.last_ly) < self.threshold:
                ly_score = (ly_score + self.last_ly) / 2
            self.last_ly = ly_score

        # Calculate right x gaze score
        if (face_2d[359, 0] - face_2d[463, 0]) != 0:
            rx_score = (face_2d[473, 0] - face_2d[463, 0]) / (face_2d[359, 0] - face_2d[463, 0])
            if abs(rx_score - self.last_rx) < self.threshold:
                rx_score = (rx_score + self.last_rx) / 2
            self.last_rx = rx_score

        # Calculate right y gaze score
        if (face_2d[253, 1] - face_2d[257, 1]) != 0:
            ry_score = (face_2d[473, 1] - face_2d[257, 1]) / (face_2d[253, 1] - face_2d[257, 1])
            if abs(ry_score - self.last_ry) < self.threshold:
                ry_score = (ry_score + self.last_ry) / 2
            self.last_ry = ry_score
            
        return lx_score, ly_score, rx_score, ry_score
    
    def compute_gaze_vectors(self, face_2d, face_2d_head, img_w, img_h):
        """
        Compute gaze rotation vectors for both eyes.
        Returns: Dictionary with gaze data for left and right eyes
        """
        gaze_scores = self.calculate_gaze_scores(face_2d)
        lx_score, ly_score, rx_score, ry_score = gaze_scores
        
        # Camera matrix
        focal_length = 1 * img_w
        cam_matrix = np.array([[focal_length, 0, img_h / 2],
                              [0, focal_length, img_w / 2],
                              [0, 0, 1]])
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        
        # Solve PnP for both eyes
        _, l_rvec, l_tvec = cv2.solvePnP(self.leye_3d, face_2d_head, cam_matrix, 
                                         dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
        _, r_rvec, r_tvec = cv2.solvePnP(self.reye_3d, face_2d_head, cam_matrix, 
                                         dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
        
        # Adjust headpose vector with gaze score
        l_gaze_rvec = np.array(l_rvec)
        l_gaze_rvec[2][0] -= (lx_score - 0.5) * self.x_score_multiplier
        l_gaze_rvec[0][0] += (ly_score - 0.5) * self.y_score_multiplier
        
        r_gaze_rvec = np.array(r_rvec)
        r_gaze_rvec[2][0] -= (rx_score - 0.5) * self.x_score_multiplier
        r_gaze_rvec[0][0] += (ry_score - 0.5) * self.y_score_multiplier
        
        return {
            'left': {
                'rvec': l_rvec,
                'tvec': l_tvec,
                'gaze_rvec': l_gaze_rvec,
                'corner': face_2d_head[2].astype(np.int32),
                'scores': (lx_score, ly_score)
            },
            'right': {
                'rvec': r_rvec,
                'tvec': r_tvec,
                'gaze_rvec': r_gaze_rvec,
                'corner': face_2d_head[3].astype(np.int32),
                'scores': (rx_score, ry_score)
            },
            'cam_matrix': cam_matrix,
            'dist_coeffs': dist_coeffs
        }

    def draw_gaze(self, img, gaze_data, draw_full_axis=True, draw_headpose=False):
        """
        Draw gaze vectors on the image.
        """
        cam_matrix = gaze_data['cam_matrix']
        dist_coeffs = gaze_data['dist_coeffs']
        axis = np.float32([[-100, 0, 0], [0, 100, 0], [0, 0, 300]]).reshape(-1, 3)
        
        for eye in ['left', 'right']:
            eye_data = gaze_data[eye]
            corner = eye_data['corner']
            
            # Project axes
            gaze_axis, _ = cv2.projectPoints(axis, eye_data['gaze_rvec'], 
                                             eye_data['tvec'], cam_matrix, dist_coeffs)
            
            # Draw gaze vector (blue z-axis)
            if draw_full_axis:
                cv2.line(img, corner, tuple(np.ravel(gaze_axis[0]).astype(np.int32)), 
                        (255, 0, 0), 3)  # X-axis red
                cv2.line(img, corner, tuple(np.ravel(gaze_axis[1]).astype(np.int32)), 
                        (0, 255, 0), 3)  # Y-axis green
            cv2.line(img, corner, tuple(np.ravel(gaze_axis[2]).astype(np.int32)), 
                    (0, 0, 255), 3)  # Z-axis blue (main gaze direction)
            
            
        return img