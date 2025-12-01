import cv2
import numpy as np
import mediapipe as mp
from scipy.spatial.transform import Rotation as Rscipy


class HeadPoseEstimator_legacy:
    def __init__(self,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5) -> None:
        self._mp_face_mesh = mp.solutions.face_mesh
        self._face_mesh = self._mp_face_mesh.FaceMesh(
            min_tracking_confidence=min_tracking_confidence,
            min_detection_confidence=min_detection_confidence
        )
        self._mp_drawing = mp.solutions.drawing_utils

    def _camera_matrix(self, img_w: int, img_h: int) -> np.ndarray:
        focal_length = 1 * img_w
        cam_matrix = np.array([
            [focal_length, 0, img_h / 2],
            [0, focal_length, img_w / 2],
            [0, 0, 1],
        ], dtype=np.float64)
        return cam_matrix

    def estimate_and_annotate(self, image: np.ndarray) -> tuple[np.ndarray, dict]:
        # Expect BGR image, will convert internally like vid_capture.py
        img_h, img_w = image.shape[:2]

        # Flip + convert BGR->RGB for mediapipe consistency with vid_capture
        rgb = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._face_mesh.process(rgb)
        rgb.flags.writeable = True
        annotated = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        info = {
            "angles": (0.0, 0.0, 0.0),
            "direction": "",
            "has_face": False,
        }

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                info["has_face"] = True

                nose_2d = None
                nose_3d = None
                face_2d = []
                face_3d = []

                for idx, lm in enumerate(face_landmarks.landmark):
                    if idx == 1:
                        nose_2d = (lm.x * img_w, lm.y * img_h)
                        nose_3d = (lm.x * img_w, lm.y * img_h, lm.z * 3000)

                    if idx in (3, 263, 61, 291, 199):
                        x, y = int(lm.x * img_w), int(lm.y * img_h)
                        face_2d.append([x, y])
                        face_3d.append([x, y, lm.z])

                if len(face_2d) < 5 or nose_2d is None or nose_3d is None:
                    continue

                face_2d_np = np.array(face_2d, dtype=np.float64)
                face_3d_np = np.array(face_3d, dtype=np.float64)

                cam_matrix = self._camera_matrix(img_w, img_h)
                dist_matrix = np.zeros((4, 1), dtype=np.float64)

                success, rot_vec, trans_vec = cv2.solvePnP(
                    face_3d_np, face_2d_np, cam_matrix, dist_matrix
                )
                if not success:
                    continue

                rmat, _ = cv2.Rodrigues(rot_vec)
                angles, *_ = cv2.RQDecomp3x3(rmat)

                x_deg = angles[0] * 360
                y_deg = angles[1] * 360
                z_deg = angles[2] * 360

                if y_deg < -10:
                    text = "Looking Left"
                elif y_deg > 10:
                    text = "Looking Right"
                elif x_deg < -10:
                    text = "Looking Down"
                elif x_deg > 10:
                    text = "Looking Up"
                else:
                    text = "Looking Forward"

                if nose_3d is not None and nose_2d is not None:
                    nose_3d_projection, _ = cv2.projectPoints(
                        np.array([nose_3d], dtype=np.float64),
                        rot_vec,
                        trans_vec,
                        cam_matrix,
                        dist_matrix,
                    )
                    p1 = (int(nose_2d[0]), int(nose_2d[1]))
                    p2 = (int(nose_2d[0] + y_deg * 10), int(nose_2d[1] - x_deg * 10))
                    cv2.line(annotated, p1, p2, (255, 0, 0), 3)

                cv2.putText(annotated, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2)

                # Optional: draw landmarks like vid_capture
                self._mp_drawing.draw_landmarks(
                    annotated,
                    face_landmarks,
                    self._mp_face_mesh.FACEMESH_CONTOURS,
                    self._mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=1, circle_radius=1),
                    self._mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1),
                )

                info["angles"] = (float(x_deg), float(y_deg), float(z_deg))
                info["direction"] = text

                # Only handle the first detected face for consistency with vid_capture
                break

        return annotated, info


class HeadPoseEstimator:
    """
    A class for visualizing 3D coordinate boxes and computing scales.
    Functions adapted from Webcam3DTracker/MonitorTracking.py
    """
    
    def draw_wire_frame_cube(self, frame: np.ndarray, center: np.ndarray, R: np.ndarray, size: int = 80) -> None:
        """
        Given a center and rotation matrix, draw a cube aligned to that orientation.
        
        Args:
            frame: The image frame to draw on
            center: 3D center point of the cube (numpy array)
            R: Rotation matrix (3x3 numpy array)
            size: Size of the cube (default: 80)
        """
        right = R[:, 0]
        up = -R[:, 1]
        forward = -R[:, 2]

        hw, hh, hd = size * 1, size * 1, size * 1

        def corner(x_sign, y_sign, z_sign):
            return (center +
                    x_sign * hw * right +
                    y_sign * hh * up +
                    z_sign * hd * forward)

        # 8 corners of the cube
        corners = [corner(x, y, z) for x in [-1, 1] for y in [1, -1] for z in [-1, 1]]
        projected = [(int(pt[0]), int(pt[1])) for pt in corners]

        # Edges connecting the corners
        edges = [
            (0, 1), (1, 3), (3, 2), (2, 0),
            (4, 5), (5, 7), (7, 6), (6, 4),
            (0, 4), (1, 5), (2, 6), (3, 7)
        ]
        for i, j in edges:
            cv2.line(frame, projected[i], projected[j], (255, 128, 0), 2)

    def compute_and_draw_coordinate_box(
        self,
        frame: np.ndarray,
        face_landmarks,
        indices: list,
        ref_matrix_container: list,
        img_w: int,
        img_h: int,
        color: tuple = (0, 255, 0),
        size: int = 80
    ) -> tuple:
        """
        Extract 3D positions of selected landmarks, compute orientation via PCA,
        and draw a coordinate box with axes.
        
        Args:
            frame: The image frame to draw on
            face_landmarks: Face landmarks from MediaPipe
            indices: List of landmark indices to use
            ref_matrix_container: List containing reference rotation matrix (for stability)
            img_w: Image width
            img_h: Image height
            color: Color for drawing landmarks (default: green)
            size: Size of the coordinate box (default: 80)
            
        Returns:
            tuple: (center, R_final, points_3d) where:
                center: 3D center point
                R_final: Final rotation matrix
                points_3d: 3D points array
        """
        # Extract 3D positions of selected landmarks
        points_3d = np.array([
            [face_landmarks[i].x * img_w, face_landmarks[i].y * img_h, face_landmarks[i].z * img_w]
            for i in indices
        ])

        # Compute the average position as the center of this substructure
        center = np.mean(points_3d, axis=0)

        # Draw the raw 2D landmark points
        for i in indices:
            x, y = int(face_landmarks[i].x * img_w), int(face_landmarks[i].y * img_h)
            cv2.circle(frame, (x, y), 3, color, -1)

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

        # Draw cube and orientation axes on the image
        self.draw_wire_frame_cube(frame, center, R_final, size)

        # Draw X (green), Y (blue), Z (red) axes
        axis_length = size * 1.2
        axis_dirs = [R_final[:, 0], -R_final[:, 1], -R_final[:, 2]]
        axis_colors = [(0, 255, 0), (0, 0, 255), (255, 0, 0)]

        for i in range(3):
            end_pt = center + axis_dirs[i] * axis_length
            cv2.line(frame, (int(center[0]), int(center[1])), (int(end_pt[0]), int(end_pt[1])), axis_colors[i], 2)

        return center, R_final, points_3d

    def compute_scale(self, points_3d: np.ndarray) -> float:
        """
        Compute scale using average pairwise distance for robustness.
        
        Args:
            points_3d: Array of 3D points (n x 3 numpy array)
            
        Returns:
            float: Average pairwise distance, or 1.0 if invalid
        """
        # Use average pairwise distance for robustness
        n = len(points_3d)
        total = 0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(points_3d[i] - points_3d[j])
                total += dist
                count += 1
        return total / count if count > 0 else 1.0

