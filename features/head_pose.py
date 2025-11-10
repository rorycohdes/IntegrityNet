import cv2
import numpy as np
import mediapipe as mp


class HeadPoseEstimator:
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


