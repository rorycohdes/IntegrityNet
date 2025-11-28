import cv2
import mediapipe as mp
import numpy as np
import sys
import math
import csv
import time
from scipy.spatial.transform import Rotation as Rscipy
from collections import deque

from features.gaze_detector import (
    draw_gaze,
    nose_indices,
)
from features.head_pose import HeadPoseEstimator
from features.virtualMonitor import create_monitor_plane
from features.face_recognizer import FaceRecognizer, MultiFaceTracker
from features.phone_detector import AsyncPhoneDetector
from utils.simulation_view import render_simulation_view_orbit


def main():
    # Initialize video capture
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Unable to access webcam")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    # Initialize MediaPipe Face Mesh
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        refine_landmarks=True,
        max_num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # ========== Initialize Face Recognition ==========
    # Uses DeepFace for driver verification + multi-face detection
    try:
        face_recognizer = FaceRecognizer(
            reference_image_path='reference_image.jpg',
            check_interval=30  # Check every 30 frames
        )
        use_face_recognition = True
        print("[FaceRecognizer] Initialized with reference image")
    except Exception as e:
        print(f"[FaceRecognizer] Could not initialize: {e}")
        print("[FaceRecognizer] Using MultiFaceTracker instead (no verification)")
        face_recognizer = MultiFaceTracker(max_faces=5)
        use_face_recognition = False

    # ========== Initialize Phone Detection ==========
    # Uses YOLO for phone detection (async for performance)
    try:
        phone_detector = AsyncPhoneDetector(
            model_path='yolov8n.pt',
            confidence_threshold=0.5,
            check_interval=5  # Check every 5 frames
        )
        use_phone_detection = phone_detector.detector._model_loaded
        if use_phone_detection:
            print("[PhoneDetector] YOLO model loaded successfully")
        else:
            print("[PhoneDetector] YOLO model failed to load - phone detection disabled")
    except Exception as e:
        print(f"[PhoneDetector] Could not initialize: {e}")
        phone_detector = None
        use_phone_detection = False

    print("\n" + "=" * 50)
    print("Eye Sphere Gaze Tracking (reference-style)")
    print("=" * 50)
    print("Controls:")
    print("  'c' - Calibrate eye spheres & virtual monitor")
    print("  'q' - Quit")
    print("=" * 50 + "\n")

    # Initialize HeadPoseEstimator for coordinate box visualization
    head_pose_estimator = HeadPoseEstimator()

    # Initialize CSV logging with extended columns
    log_file = open('gaze_log.csv', 'w', newline='')
    csv_writer = csv.writer(log_file)
    csv_writer.writerow([
        'timestamp', 
        'head_x', 'head_y', 'head_z', 
        'head_yaw', 'head_pitch', 'head_roll',
        'gaze_dir_x', 'gaze_dir_y', 'gaze_dir_z',
        'l_eye_x', 'l_eye_y', 'l_eye_z',
        'r_eye_x', 'r_eye_y', 'r_eye_z',
        'l_iris_x', 'l_iris_y', 'l_iris_z',
        'r_iris_x', 'r_iris_y', 'r_iris_z',
        # New columns for face/phone detection
        'face_count', 'driver_verified', 'phone_detected'
    ])

    # ========== Orbit camera state for the simulation view ==========
    orbit_yaw = math.radians(-151.0)  # radians, left/right
    orbit_pitch = 0.0  # radians, up/down
    orbit_radius = 1500.0  # distance from head center
    orbit_fov_deg = 50.0  # horizontal FOV for projection

    # ========== Simulation view world freeze (pivot fixed after center calibration) ==========
    sim_world_frozen = False
    orbit_pivot_frozen = None  # world-space point the simulation camera orbits (monitor center at calib)

    # ========== 3D monitor plane state (world space) ==========
    monitor_corners = None  # list of 4 world points (p0..p3)
    monitor_center_w = None  # world center of the plane
    monitor_normal_w = None  # world normal
    units_per_cm = None  # world units per centimeter (computed at calibration)

    # ========== Eye Sphere Tracking State ==========
    # Eye sphere calibration state
    left_sphere_locked = False
    right_sphere_locked = False
    left_sphere_local_offset = None
    right_sphere_local_offset = None
    left_calibration_nose_scale = None
    right_calibration_nose_scale = None
    base_radius = 20.0  # reference script uses ~20 px radius at calibration distance
    R_ref_nose = [None]

    # Gaze tracking state
    combined_gaze_directions = deque(maxlen=10)
    sphere_world_l = None
    sphere_world_r = None
    scaled_radius_l = None
    scaled_radius_r = None
    latest_state = {}
    avg_combined_direction = None
    landmarks3d = None

    # Detection state for logging
    current_face_count = 0
    driver_verified = False
    phone_detected = False

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        frame_h, frame_w = frame.shape[:2]

        # ========== Face Recognition / Multi-face Detection ==========
        if use_face_recognition:
            face_result = face_recognizer.process_frame(frame)
            current_face_count = face_result.get('face_count', 0)
            driver_verified = face_result.get('face_match', False)
        else:
            face_result = face_recognizer.process_frame(frame)
            current_face_count = face_result.get('face_count', 0)
            driver_verified = False

        # ========== Phone Detection ==========
        if use_phone_detection and phone_detector is not None:
            phone_result = phone_detector.process_frame(frame)
            phone_detected = phone_result.get('phone_detected', False)
        else:
            phone_detected = False

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0].landmark
            left_iris = face_landmarks[468]
            right_iris = face_landmarks[473]

            head_center, R_final, nose_points_3d = head_pose_estimator.compute_and_draw_coordinate_box(
                frame, face_landmarks, nose_indices, R_ref_nose, frame_w, frame_h
            )

            current_nose_scale = head_pose_estimator.compute_scale(nose_points_3d)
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
                scale_ratio_l = current_nose_scale / left_calibration_nose_scale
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
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                )
            else:
                avg_combined_direction = None

            # Build 3D landmarks array for simulation view
            landmarks3d = np.array([[lm.x * frame_w, lm.y * frame_h, lm.z * frame_w] for lm in face_landmarks], dtype=float)

            status_text = "Eye Spheres: LOCKED" if left_sphere_locked and right_sphere_locked else "Press 'c' to lock eye spheres"
            status_color = (0, 255, 0) if left_sphere_locked and right_sphere_locked else (0, 0, 255)
            cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

            # --- Logging ---
            try:
                # Convert rotation matrix to Euler angles (degrees)
                r_obj = Rscipy.from_matrix(R_final)
                yaw, pitch, roll = r_obj.as_euler('yxz', degrees=True)
                
                row = [
                    time.time(),
                    head_center[0], head_center[1], head_center[2],
                    yaw, pitch, roll
                ]
                
                # Gaze direction
                if avg_combined_direction is not None:
                    row.extend([avg_combined_direction[0], avg_combined_direction[1], avg_combined_direction[2]])
                else:
                    row.extend(['', '', ''])
                    
                # Eye centers (spheres)
                if sphere_world_l is not None:
                     row.extend([sphere_world_l[0], sphere_world_l[1], sphere_world_l[2]])
                else:
                     row.extend(['', '', ''])
                     
                if sphere_world_r is not None:
                     row.extend([sphere_world_r[0], sphere_world_r[1], sphere_world_r[2]])
                else:
                     row.extend(['', '', ''])
                     
                # Iris centers
                row.extend([iris_3d_left[0], iris_3d_left[1], iris_3d_left[2]])
                row.extend([iris_3d_right[0], iris_3d_right[1], iris_3d_right[2]])
                
                # Face/Phone detection
                row.extend([current_face_count, 1 if driver_verified else 0, 1 if phone_detected else 0])
                
                csv_writer.writerow(row)
            except Exception as e:
                # In case of any shape mismatch or transient error, print but don't crash
                print(f"Logging error: {e}")
            # ----------------
        else:
            # No face detected - reset some variables
            landmarks3d = None
            avg_combined_direction = None

        # ========== Draw Face Recognition Results ==========
        if use_face_recognition:
            frame = face_recognizer.draw_result(frame, draw_all_faces=True)
        else:
            frame = face_recognizer.draw_faces(frame)

        # ========== Draw Phone Detection Results ==========
        if use_phone_detection and phone_detector is not None:
            frame = phone_detector.draw_result(frame)

        # ========== Draw Detection Status Panel ==========
        # Status panel background
        panel_y = 60
        cv2.rectangle(frame, (5, panel_y), (220, panel_y + 25), (0, 0, 0), -1)
        cv2.rectangle(frame, (5, panel_y), (220, panel_y + 25), (100, 100, 100), 1)
        
        # Face count indicator
        face_color = (0, 255, 0) if current_face_count == 1 else (0, 165, 255) if current_face_count > 1 else (0, 0, 255)
        cv2.putText(frame, f"Faces: {current_face_count}", (10, panel_y + 18),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, face_color, 1)
        
        # Phone indicator
        phone_color = (0, 0, 255) if phone_detected else (0, 255, 0)
        phone_text = "PHONE!" if phone_detected else "No Phone"
        cv2.putText(frame, phone_text, (100, panel_y + 18),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, phone_color, 1)

        # Render simulation view (always called, even if no face detected)
        sim_view = render_simulation_view_orbit(
            frame_h, frame_w,
            orbit_yaw=orbit_yaw,
            orbit_pitch=orbit_pitch,
            orbit_radius=orbit_radius,
            orbit_fov_deg=orbit_fov_deg,
            sim_world_frozen=sim_world_frozen,
            orbit_pivot_frozen=orbit_pivot_frozen,
            units_per_cm=units_per_cm or 1.0,
            head_center3d=latest_state.get("head_center") if latest_state else None,
            sphere_world_l=sphere_world_l if left_sphere_locked and sphere_world_l is not None else None,
            scaled_radius_l=scaled_radius_l if left_sphere_locked and scaled_radius_l is not None else None,
            sphere_world_r=sphere_world_r if right_sphere_locked and sphere_world_r is not None else None,
            scaled_radius_r=scaled_radius_r if right_sphere_locked and scaled_radius_r is not None else None,
            iris3d_l=latest_state.get("iris_left") if latest_state else None,
            iris3d_r=latest_state.get("iris_right") if latest_state else None,
            left_locked=left_sphere_locked,
            right_locked=right_sphere_locked,
            landmarks3d=landmarks3d,
            combined_dir=avg_combined_direction if avg_combined_direction is not None else None,
            gaze_len=430.0,
            monitor_corners=monitor_corners,
            monitor_center=monitor_center_w,
            monitor_normal=monitor_normal_w,
        )
        cv2.imshow("Head/Eye Simulation", sim_view)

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

            current_nose_scale = head_pose_estimator.compute_scale(nose_points_3d)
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

            # === Create 3D monitor plane at calibration ===
            # Compute instantaneous sphere positions at calibration distance (scale=1)
            sphere_world_l_calib = head_center + R_final @ left_sphere_local_offset
            sphere_world_r_calib = head_center + R_final @ right_sphere_local_offset

            # Estimate a forward gaze direction from the two eyes
            left_dir  = iris_3d_left  - sphere_world_l_calib
            right_dir = iris_3d_right - sphere_world_r_calib
            # Normalize (guard zero)
            if np.linalg.norm(left_dir)  > 1e-9: left_dir  /= np.linalg.norm(left_dir)
            if np.linalg.norm(right_dir) > 1e-9: right_dir /= np.linalg.norm(right_dir)
            forward_hint = (left_dir + right_dir) * 0.5
            if np.linalg.norm(forward_hint) > 1e-9:
                forward_hint /= np.linalg.norm(forward_hint)
            else:
                forward_hint = None  # fallback to head frame

            gaze_origin = (sphere_world_l_calib + sphere_world_r_calib) / 2
            gaze_dir = forward_hint  # already normalized

            # Create 3D monitor plane at calibration
            monitor_corners, monitor_center_w, monitor_normal_w, units_per_cm = create_monitor_plane(
                head_center, R_final, face_landmarks, frame_w, frame_h,
                forward_hint=forward_hint,
                gaze_origin=gaze_origin,
                gaze_dir=gaze_dir
            )

            # Freeze the simulation world's orbit pivot at the calibrated monitor center
            sim_world_frozen = True
            orbit_pivot_frozen = monitor_center_w.copy() if monitor_center_w is not None else None
            print("[Simulation View] World pivot frozen at monitor center.")

            print("[Calibration] Both eye spheres locked!")
            print(f"  Left sphere offset: {left_sphere_local_offset}")
            print(f"  Right sphere offset: {right_sphere_local_offset}")
            print(f"  Nose scale: {current_nose_scale:.3f}")
            print(f"  Monitor: units_per_cm={units_per_cm:.3f}, center={monitor_center_w}, normal={monitor_normal_w}")

    log_file.close()
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
