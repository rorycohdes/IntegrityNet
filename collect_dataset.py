"""
LSTM Autoencoder Dataset Collector
==================================
Collects time-series data for driver attention monitoring with:
- Real-time labeling via keyboard
- Virtual monitor features (research contribution)
- Sequence-aware data structure for LSTM

Dataset Structure:
    Raw: (N_frames, 22_features) saved as CSV
    LSTM: (N_sequences, seq_length, 22_features) created by prepare_sequences()

Controls:
    0-9: Set current label
    SPACE: Toggle recording
    c: Calibrate (required for virtual monitor features)
    s: Save session
    q: Quit

Author: Senior Research Project
"""

import cv2
import mediapipe as mp
import numpy as np
import csv
import time
import os
from datetime import datetime
from collections import deque
from scipy.spatial.transform import Rotation as Rscipy

from features.gaze_detector import nose_indices, draw_gaze
from features.head_pose import HeadPoseEstimator
from features.virtualMonitor import create_monitor_plane, check_gaze_on_monitor
from features.face_recognizer import MultiFaceTracker
from features.phone_detector import AsyncPhoneDetector


class LSTMDatasetCollector:
    """
    Collects and labels driver attention data for LSTM autoencoder training.
    
    The key insight: LSTM autoencoders learn TEMPORAL PATTERNS, not just
    individual frames. A sequence of 30 frames captures:
    - How gaze MOVES over time
    - Head pose CHANGES
    - Patterns of looking on/off screen
    
    For anomaly detection:
    - Train on "normal" sequences (attentive driving)
    - High reconstruction error = anomaly (distraction)
    """
    
    # Label definitions for supervised data collection
    LABELS = {
        0: "normal_attentive",      # Looking at road/screen
        1: "distracted_left",       # Looking left (mirror, window)
        2: "distracted_right",      # Looking right
        3: "distracted_down",       # Looking down (phone, controls)
        4: "distracted_up",         # Looking up (rearview, ceiling)
        5: "phone_interaction",     # Using phone
        6: "drowsy_eyes_closing",   # Eyes closing, drowsy
        7: "talking_passenger",     # Talking to passenger
        8: "reaching",              # Reaching for something
        9: "other_distraction"      # Other distraction
    }
    
    # Feature columns - 22 features total
    FEATURE_COLUMNS = [
        # Detection features (3)
        'face_present',           # Binary: face detected
        'no_of_face',             # Count: number of faces
        'phone_present',          # Binary: phone detected
        
        # Eye position features (4) - normalized to frame size
        'left_eye_x', 'left_eye_y',
        'right_eye_x', 'right_eye_y',
        
        # Pupil/Iris features (4) - normalized
        'pupil_left_x', 'pupil_left_y',
        'pupil_right_x', 'pupil_right_y',
        
        # Nose position (2) - face anchor
        'nose_tip_x', 'nose_tip_y',
        
        # Head pose (3) - Euler angles in degrees
        'head_pitch', 'head_yaw', 'head_roll',
        
        # === VIRTUAL MONITOR FEATURES (6) - Research Contribution ===
        'gaze_on_monitor',        # Binary: looking at screen (0 or 1)
        'monitor_x',              # Normalized X on monitor (-inf to +inf, 0-1 = on screen)
        'monitor_y',              # Normalized Y on monitor
        'monitor_deviation',      # Distance from screen center (0 = center)
        'off_screen_magnitude',   # How far off-screen (0 = on screen)
        'gaze_angle_to_normal',   # Angle between gaze and screen normal (degrees)
    ]
    
    def __init__(self, sequence_length=30, output_dir="dataset"):
        """
        Initialize the dataset collector.
        
        Args:
            sequence_length: Frames per LSTM sequence (30 = 1 sec at 30fps)
            output_dir: Directory to save dataset files
        """
        self.sequence_length = sequence_length
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Recording state
        self.is_recording = False
        self.current_label = 0
        self.session_data = []
        self.frame_id = 0
        
        # Statistics
        self.label_counts = {i: 0 for i in range(10)}
        self.session_start_time = None
        
        # Timer and sequence tracking
        self.last_sequence_alert_time = 0  # Track when last 30s alert occurred
        self.sequence_count = 0  # Number of complete sequences
        self.show_sequence_alert = False  # Flash alert on screen
        self.alert_start_time = 0  # When alert started showing
        
        # ========== MediaPipe Face Mesh ==========
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            refine_landmarks=True,
            max_num_faces=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # ========== Feature Extractors ==========
        self.head_pose_estimator = HeadPoseEstimator()
        self.face_tracker = MultiFaceTracker(max_faces=5)
        
        # Phone detector (may fail if YOLO not installed)
        try:
            self.phone_detector = AsyncPhoneDetector(
                confidence_threshold=0.5,
                check_interval=5
            )
            self.use_phone_detection = self.phone_detector.detector._model_loaded
        except Exception:
            self.phone_detector = None
            self.use_phone_detection = False
        
        # ========== Eye Sphere Calibration State ==========
        self.left_sphere_locked = False
        self.right_sphere_locked = False
        self.left_sphere_local_offset = None
        self.right_sphere_local_offset = None
        self.left_calibration_nose_scale = None
        self.right_calibration_nose_scale = None
        self.base_radius = 20.0
        self.R_ref_nose = [None]
        
        # ========== Virtual Monitor State ==========
        self.monitor_corners = None
        self.monitor_center = None
        self.monitor_normal = None
        self.units_per_cm = None
        self.is_calibrated = False
        
        # Gaze smoothing
        self.combined_gaze_directions = deque(maxlen=10)
        
        # Gaze visualization state (updated each frame for drawing)
        self.viz_sphere_left = None
        self.viz_sphere_right = None
        self.viz_iris_left = None
        self.viz_iris_right = None
        self.viz_combined_gaze = None
        self.viz_gaze_origin = None
        self.viz_on_monitor = False
        
        print("\n" + "=" * 60)
        print("LSTM Dataset Collector")
        print("=" * 60)
        print(f"Sequence Length: {sequence_length} frames")
        print(f"Features: {len(self.FEATURE_COLUMNS)}")
        print(f"Output Directory: {output_dir}")
        print("=" * 60)
        print("\nLabels:")
        for k, v in self.LABELS.items():
            print(f"  {k}: {v}")
        print("=" * 60 + "\n")
    
    def extract_features(self, frame, face_results):
        """
        Extract all 22 features from a single frame.
        
        Returns:
            dict: Feature dictionary with all 22 features + metadata
        """
        frame_h, frame_w = frame.shape[:2]
        
        # Initialize with defaults
        features = {col: 0.0 for col in self.FEATURE_COLUMNS}
        features['timestamp'] = time.time()
        features['frame_id'] = self.frame_id
        features['label'] = self.current_label
        
        # ========== Phone Detection ==========
        if self.use_phone_detection and self.phone_detector:
            phone_result = self.phone_detector.process_frame(frame)
            features['phone_present'] = 1 if phone_result.get('phone_detected', False) else 0
        
        # ========== Face Detection ==========
        face_track_result = self.face_tracker.process_frame(frame)
        features['no_of_face'] = face_track_result.get('face_count', 0)
        
        if not face_results.multi_face_landmarks:
            features['face_present'] = 0
            return features, None, None, None, None, None
        
        features['face_present'] = 1
        face_landmarks = face_results.multi_face_landmarks[0].landmark
        
        # ========== Nose Position ==========
        nose_tip = face_landmarks[1]  # Landmark 1 is nose tip
        features['nose_tip_x'] = nose_tip.x  # Already normalized 0-1
        features['nose_tip_y'] = nose_tip.y
        
        # ========== Eye/Pupil Positions ==========
        # Left iris center (landmark 468)
        left_iris = face_landmarks[468]
        features['left_eye_x'] = left_iris.x
        features['left_eye_y'] = left_iris.y
        features['pupil_left_x'] = left_iris.x
        features['pupil_left_y'] = left_iris.y
        
        # Right iris center (landmark 473)
        right_iris = face_landmarks[473]
        features['right_eye_x'] = right_iris.x
        features['right_eye_y'] = right_iris.y
        features['pupil_right_x'] = right_iris.x
        features['pupil_right_y'] = right_iris.y
        
        # ========== Head Pose ==========
        head_center, R_final, nose_points_3d = self.head_pose_estimator.compute_and_draw_coordinate_box(
            frame, face_landmarks, nose_indices, self.R_ref_nose, frame_w, frame_h
        )
        
        try:
            r_obj = Rscipy.from_matrix(R_final)
            yaw, pitch, roll = r_obj.as_euler('yxz', degrees=True)
            features['head_yaw'] = yaw
            features['head_pitch'] = pitch
            features['head_roll'] = roll
        except Exception:
            pass
        
        # ========== 3D Iris Positions (for gaze calculation) ==========
        iris_3d_left = np.array([
            left_iris.x * frame_w,
            left_iris.y * frame_h,
            left_iris.z * frame_w
        ], dtype=float)
        
        iris_3d_right = np.array([
            right_iris.x * frame_w,
            right_iris.y * frame_h,
            right_iris.z * frame_w
        ], dtype=float)
        
        # ========== Virtual Monitor Features ==========
        self._extract_monitor_features(
            features, head_center, R_final, nose_points_3d,
            iris_3d_left, iris_3d_right, frame_w, frame_h
        )
        
        return features, head_center, R_final, nose_points_3d, iris_3d_left, iris_3d_right
    
    def _extract_monitor_features(self, features, head_center, R_final, nose_points_3d,
                                   iris_3d_left, iris_3d_right, frame_w, frame_h):
        """
        Extract virtual monitor features - THE RESEARCH CONTRIBUTION.
        
        These features capture WHERE on the calibrated screen the user is looking,
        not just the raw gaze direction. This is semantically meaningful:
        - monitor_x, monitor_y in [0,1] means on-screen
        - Values outside [0,1] indicate off-screen distraction
        - off_screen_magnitude captures HOW distracted (distance off screen)
        """
        if not self.is_calibrated or self.monitor_corners is None:
            # Not calibrated - use defaults
            features['gaze_on_monitor'] = 0
            features['monitor_x'] = 0.5
            features['monitor_y'] = 0.5
            features['monitor_deviation'] = 0.0
            features['off_screen_magnitude'] = 0.0
            features['gaze_angle_to_normal'] = 0.0
            return
        
        # Calculate current eye sphere positions
        current_nose_scale = self.head_pose_estimator.compute_scale(nose_points_3d)
        
        sphere_world_l = None
        sphere_world_r = None
        
        if self.left_sphere_locked and self.left_sphere_local_offset is not None:
            scale_ratio = current_nose_scale / self.left_calibration_nose_scale
            sphere_world_l = head_center + R_final @ (self.left_sphere_local_offset * scale_ratio)
        
        if self.right_sphere_locked and self.right_sphere_local_offset is not None:
            scale_ratio = current_nose_scale / self.right_calibration_nose_scale
            sphere_world_r = head_center + R_final @ (self.right_sphere_local_offset * scale_ratio)
        
        if sphere_world_l is None or sphere_world_r is None:
            return
        
        # Store for visualization
        self.viz_sphere_left = sphere_world_l.copy()
        self.viz_sphere_right = sphere_world_r.copy()
        self.viz_iris_left = iris_3d_left.copy()
        self.viz_iris_right = iris_3d_right.copy()
        
        # Calculate gaze direction
        left_dir = iris_3d_left - sphere_world_l
        right_dir = iris_3d_right - sphere_world_r
        
        if np.linalg.norm(left_dir) > 1e-6:
            left_dir /= np.linalg.norm(left_dir)
        if np.linalg.norm(right_dir) > 1e-6:
            right_dir /= np.linalg.norm(right_dir)
        
        combined_dir = (left_dir + right_dir) / 2.0
        if np.linalg.norm(combined_dir) > 1e-6:
            combined_dir /= np.linalg.norm(combined_dir)
        else:
            return
        
        # Smooth gaze
        self.combined_gaze_directions.append(combined_dir)
        avg_gaze = np.mean(self.combined_gaze_directions, axis=0)
        avg_gaze /= np.linalg.norm(avg_gaze)
        
        # Gaze origin (midpoint between eyes)
        gaze_origin = (sphere_world_l + sphere_world_r) / 2.0
        
        # Store for visualization
        self.viz_combined_gaze = avg_gaze.copy()
        self.viz_gaze_origin = gaze_origin.copy()
        
        # Check intersection with virtual monitor
        is_on, intersection, a, b = check_gaze_on_monitor(
            gaze_origin, avg_gaze,
            self.monitor_corners, self.monitor_center, self.monitor_normal
        )
        
        # Store on-monitor state for visualization
        self.viz_on_monitor = is_on if is_on is not None else False
        
        if a is not None and b is not None:
            features['gaze_on_monitor'] = 1 if is_on else 0
            features['monitor_x'] = a
            features['monitor_y'] = b
            
            # Distance from monitor center (0.5, 0.5)
            features['monitor_deviation'] = np.sqrt((a - 0.5)**2 + (b - 0.5)**2)
            
            # Off-screen magnitude: how far outside [0,1] bounds
            off_x = max(0, -a, a - 1)
            off_y = max(0, -b, b - 1)
            features['off_screen_magnitude'] = np.sqrt(off_x**2 + off_y**2)
            
            # Angle between gaze and monitor normal
            cos_angle = np.dot(avg_gaze, -self.monitor_normal)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            features['gaze_angle_to_normal'] = np.degrees(np.arccos(cos_angle))
    
    def calibrate(self, frame, face_landmarks, head_center, R_final, 
                  nose_points_3d, iris_left, iris_right, frame_w, frame_h):
        """
        Calibrate eye spheres and create virtual monitor plane.
        MUST be called before virtual monitor features work!
        """
        current_nose_scale = self.head_pose_estimator.compute_scale(nose_points_3d)
        self.units_per_cm = current_nose_scale / 15.0 if current_nose_scale > 0 else 5.0
        
        camera_dir_world = np.array([0, 0, 1], dtype=float)
        camera_dir_local = R_final.T @ camera_dir_world
        
        # Lock left eye sphere
        self.left_sphere_local_offset = R_final.T @ (iris_left - head_center)
        self.left_sphere_local_offset += (self.base_radius * self.units_per_cm) * camera_dir_local
        self.left_calibration_nose_scale = current_nose_scale
        self.left_sphere_locked = True
        
        # Lock right eye sphere
        self.right_sphere_local_offset = R_final.T @ (iris_right - head_center)
        self.right_sphere_local_offset += (self.base_radius * self.units_per_cm) * camera_dir_local
        self.right_calibration_nose_scale = current_nose_scale
        self.right_sphere_locked = True
        
        # Create virtual monitor
        sphere_l = head_center + R_final @ self.left_sphere_local_offset
        sphere_r = head_center + R_final @ self.right_sphere_local_offset
        
        left_dir = iris_left - sphere_l
        right_dir = iris_right - sphere_r
        if np.linalg.norm(left_dir) > 1e-9:
            left_dir /= np.linalg.norm(left_dir)
        if np.linalg.norm(right_dir) > 1e-9:
            right_dir /= np.linalg.norm(right_dir)
        
        forward_hint = (left_dir + right_dir) / 2.0
        if np.linalg.norm(forward_hint) > 1e-9:
            forward_hint /= np.linalg.norm(forward_hint)
        else:
            forward_hint = None
        
        gaze_origin = (sphere_l + sphere_r) / 2.0
        
        self.monitor_corners, self.monitor_center, self.monitor_normal, self.units_per_cm = create_monitor_plane(
            head_center, R_final, face_landmarks, frame_w, frame_h,
            forward_hint=forward_hint,
            gaze_origin=gaze_origin,
            gaze_dir=forward_hint
        )
        
        self.is_calibrated = True
        print("\n[CALIBRATION] Eye spheres locked + Virtual monitor created!")
        print(f"  Monitor center: {self.monitor_center}")
        print(f"  Virtual monitor features now active!\n")
    
    def save_session(self):
        """Save collected data to CSV file."""
        if not self.session_data:
            print("No data to save!")
            return None
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.output_dir, f"lstm_dataset_{timestamp}.csv")
        
        # Full column list including metadata
        all_columns = ['timestamp', 'frame_id'] + self.FEATURE_COLUMNS + ['label']
        
        with open(filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_columns)
            writer.writeheader()
            writer.writerows(self.session_data)
        
        duration = time.time() - self.session_start_time if self.session_start_time else 0
        
        print("\n" + "=" * 50)
        print(f"SESSION SAVED: {filename}")
        print("=" * 50)
        print(f"Total frames: {len(self.session_data)}")
        print(f"Duration: {duration:.1f} seconds")
        print(f"Possible sequences: {max(0, len(self.session_data) - self.sequence_length + 1)}")
        print("\nLabel distribution:")
        for label_id, count in self.label_counts.items():
            if count > 0:
                print(f"  {label_id} ({self.LABELS[label_id]}): {count} frames")
        print("=" * 50 + "\n")
        
        # Reset
        saved_data = self.session_data.copy()
        self.session_data = []
        self.label_counts = {i: 0 for i in range(10)}
        self.session_start_time = None
        self.sequence_count = 0
        self.show_sequence_alert = False
        
        return filename
    
    def draw_ui(self, frame):
        """Draw recording UI overlay with timer and sequence alerts."""
        h, w = frame.shape[:2]
        current_time = time.time()
        
        # Calculate elapsed time if recording
        elapsed_seconds = 0
        if self.is_recording and self.session_start_time:
            elapsed_seconds = current_time - self.session_start_time
        
        # Check for 30-second sequence milestone
        if self.is_recording and elapsed_seconds > 0:
            current_sequence = int(elapsed_seconds // 30)
            if current_sequence > self.sequence_count:
                self.sequence_count = current_sequence
                self.show_sequence_alert = True
                self.alert_start_time = current_time
                print(f"\n{'='*40}")
                print(f"  SEQUENCE {self.sequence_count} COMPLETE! ({self.sequence_count * 30}s)")
                print(f"  Frames collected: {len(self.session_data)}")
                print(f"{'='*40}\n")
        
        # Clear alert after 2 seconds
        if self.show_sequence_alert and (current_time - self.alert_start_time) > 2.0:
            self.show_sequence_alert = False
        
        # ========== SEQUENCE ALERT BANNER ==========
        if self.show_sequence_alert:
            # Flash banner at top
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 70), (0, 200, 255), -1)  # Orange banner
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            alert_text = f"SEQUENCE {self.sequence_count} COMPLETE!"
            text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
            text_x = (w - text_size[0]) // 2
            cv2.putText(frame, alert_text, (text_x, 45), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        
        # ========== RECORDING INDICATOR ==========
        rec_color = (0, 0, 255) if self.is_recording else (100, 100, 100)
        # Blinking effect when recording
        if self.is_recording and int(current_time * 2) % 2 == 0:
            cv2.circle(frame, (25, 25), 12, rec_color, -1)
        else:
            cv2.circle(frame, (25, 25), 12, rec_color, 2 if self.is_recording else -1)
        
        status = "REC" if self.is_recording else "PAUSED"
        cv2.putText(frame, status, (45, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, rec_color, 2)
        
        # ========== TIMER DISPLAY ==========
        if self.is_recording and self.session_start_time:
            # Format as MM:SS
            minutes = int(elapsed_seconds // 60)
            seconds = int(elapsed_seconds % 60)
            timer_text = f"{minutes:02d}:{seconds:02d}"
            
            # Timer background
            cv2.rectangle(frame, (100, 10), (200, 40), (0, 0, 0), -1)
            cv2.rectangle(frame, (100, 10), (200, 40), rec_color, 2)
            cv2.putText(frame, timer_text, (110, 33), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Sequence progress bar (fills up every 30 seconds)
            progress_in_sequence = (elapsed_seconds % 30) / 30.0
            bar_width = int(100 * progress_in_sequence)
            cv2.rectangle(frame, (100, 42), (200, 50), (50, 50, 50), -1)
            cv2.rectangle(frame, (100, 42), (100 + bar_width, 50), (0, 255, 0), -1)
            cv2.rectangle(frame, (100, 42), (200, 50), (100, 100, 100), 1)
            
            # Sequence counter
            cv2.putText(frame, f"Seq: {self.sequence_count}", (205, 48),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # ========== CURRENT LABEL ==========
        label_name = self.LABELS.get(self.current_label, "unknown")
        # Label background for visibility
        cv2.rectangle(frame, (5, 55), (280, 80), (0, 0, 0), -1)
        cv2.putText(frame, f"Label: {self.current_label} ({label_name})", (10, 73),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # ========== FRAME COUNT ==========
        cv2.putText(frame, f"Frames: {len(self.session_data)}", (10, 98),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # ========== CALIBRATION STATUS ==========
        calib_text = "CALIBRATED" if self.is_calibrated else "Press 'c' to calibrate"
        calib_color = (0, 255, 0) if self.is_calibrated else (0, 0, 255)
        cv2.putText(frame, calib_text, (10, 123), cv2.FONT_HERSHEY_SIMPLEX, 0.5, calib_color, 1)
        
        # ========== CONTROLS PANEL ==========
        controls = [
            "0-9: Set label",
            "SPACE: Record",
            "c: Calibrate",
            "s: Save",
            "q: Quit"
        ]
        # Controls background
        cv2.rectangle(frame, (w - 140, 5), (w - 5, 115), (0, 0, 0), -1)
        cv2.rectangle(frame, (w - 140, 5), (w - 5, 115), (100, 100, 100), 1)
        for i, text in enumerate(controls):
            cv2.putText(frame, text, (w - 135, 25 + i * 18),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # ========== 30-SECOND WARNING (last 5 seconds of each sequence) ==========
        if self.is_recording and elapsed_seconds > 0:
            time_in_sequence = elapsed_seconds % 30
            if time_in_sequence >= 25:  # Last 5 seconds
                countdown = int(30 - time_in_sequence)
                # Warning text
                warn_text = f"Next sequence in {countdown}s"
                cv2.putText(frame, warn_text, (w // 2 - 100, h - 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        
        return frame
    
    def draw_gaze_vectors(self, frame):
        """
        Draw gaze visualization using the EXACT same draw_gaze function 
        from gaze_detector.py - no custom implementations.
        """
        if not self.is_calibrated:
            return frame
        
        # Check if we have valid visualization data
        if self.viz_sphere_left is None or self.viz_sphere_right is None:
            return frame
        if self.viz_iris_left is None or self.viz_iris_right is None:
            return frame
        
        h, w = frame.shape[:2]
        
        # ========== Draw Eye Spheres (same as main.py) ==========
        scaled_radius = 12  # Default radius for visualization
        
        # Left eye sphere
        cv2.circle(frame, 
                   (int(self.viz_sphere_left[0]), int(self.viz_sphere_left[1])), 
                   scaled_radius, (255, 255, 25), 2)
        
        # Right eye sphere
        cv2.circle(frame, 
                   (int(self.viz_sphere_right[0]), int(self.viz_sphere_right[1])), 
                   scaled_radius, (25, 255, 255), 2)
        
        # ========== Draw Per-Eye Gaze Rays using draw_gaze from gaze_detector.py ==========
        # This is the EXACT same function used in main.py
        draw_gaze(frame, self.viz_sphere_left, self.viz_iris_left, 
                  scaled_radius, (55, 255, 0), 130)
        draw_gaze(frame, self.viz_sphere_right, self.viz_iris_right, 
                  scaled_radius, (55, 255, 0), 130)
        
        # ========== Draw Combined Gaze Vector (same as main.py) ==========
        if self.viz_combined_gaze is not None and self.viz_gaze_origin is not None:
            combined_length = 200
            combined_end = self.viz_gaze_origin + self.viz_combined_gaze * combined_length
            
            # Yellow line for combined gaze (same as main.py)
            cv2.line(frame,
                     (int(self.viz_gaze_origin[0]), int(self.viz_gaze_origin[1])),
                     (int(combined_end[0]), int(combined_end[1])),
                     (255, 255, 10), 3)
        
        # ========== Draw Gaze Status ==========
        status_y = h - 60
        if self.viz_on_monitor:
            cv2.putText(frame, "GAZE: ON MONITOR", (10, status_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "GAZE: OFF MONITOR", (10, status_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # ========== Draw Gaze Direction Values ==========
        if self.viz_combined_gaze is not None:
            gaze_text = f"Gaze dir: ({self.viz_combined_gaze[0]:.2f}, {self.viz_combined_gaze[1]:.2f}, {self.viz_combined_gaze[2]:.2f})"
            cv2.putText(frame, gaze_text, (10, status_y + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def run(self):
        """Main collection loop."""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Cannot access webcam")
        
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        
        print("Starting collection... Press SPACE to begin recording.\n")
        
        last_state = None
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(frame_rgb)
            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            frame_h, frame_w = frame.shape[:2]
            
            # Extract features
            extracted = self.extract_features(frame, results)
            features = extracted[0]
            
            # Store state for calibration
            if results.multi_face_landmarks and len(extracted) > 1:
                face_landmarks = results.multi_face_landmarks[0].landmark
                last_state = {
                    'face_landmarks': face_landmarks,
                    'head_center': extracted[1],
                    'R_final': extracted[2],
                    'nose_points': extracted[3],
                    'iris_left': extracted[4],
                    'iris_right': extracted[5],
                    'frame_w': frame_w,
                    'frame_h': frame_h
                }
            
            # Record if enabled
            if self.is_recording:
                if self.session_start_time is None:
                    self.session_start_time = time.time()
                self.session_data.append(features)
                self.label_counts[self.current_label] += 1
            
            self.frame_id += 1
            
            # Draw gaze vectors (before UI so UI draws on top)
            frame = self.draw_gaze_vectors(frame)
            
            # Draw UI
            frame = self.draw_ui(frame)
            
            # Draw face tracking
            frame = self.face_tracker.draw_faces(frame)
            
            # Draw phone detection
            if self.use_phone_detection and self.phone_detector:
                frame = self.phone_detector.draw_result(frame)
            
            cv2.imshow("LSTM Dataset Collector", frame)
            
            # Handle input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                self.is_recording = not self.is_recording
                if self.is_recording:
                    # Reset sequence tracking on new recording
                    self.sequence_count = 0
                    self.show_sequence_alert = False
                    print(f"\nRecording: ON - Timer started")
                else:
                    elapsed = time.time() - self.session_start_time if self.session_start_time else 0
                    print(f"\nRecording: OFF - Total time: {elapsed:.1f}s, Sequences: {self.sequence_count}")
            elif key == ord('c') and last_state:
                self.calibrate(
                    frame,
                    last_state['face_landmarks'],
                    last_state['head_center'],
                    last_state['R_final'],
                    last_state['nose_points'],
                    last_state['iris_left'],
                    last_state['iris_right'],
                    last_state['frame_w'],
                    last_state['frame_h']
                )
            elif key == ord('s'):
                self.save_session()
            elif ord('0') <= key <= ord('9'):
                self.current_label = key - ord('0')
                print(f"Label: {self.current_label} ({self.LABELS[self.current_label]})")
        
        # Prompt to save on exit
        if self.session_data:
            print(f"\nUnsaved data: {len(self.session_data)} frames")
            save = input("Save before exit? (y/n): ")
            if save.lower() == 'y':
                self.save_session()
        
        cap.release()
        cv2.destroyAllWindows()


def prepare_sequences(csv_path, sequence_length=30, stride=1, normalize=True):
    """
    Convert raw CSV data to LSTM-ready sequences.
    
    Args:
        csv_path: Path to collected CSV file
        sequence_length: Frames per sequence (default 30 = 1 second)
        stride: Step between sequences (1 = overlapping, 30 = non-overlapping)
        normalize: Whether to normalize features
    
    Returns:
        X: np.array of shape (n_sequences, sequence_length, n_features)
        y: np.array of labels (majority label per sequence)
        feature_names: List of feature names
    
    Example:
        X, y, features = prepare_sequences("dataset/lstm_dataset_20241128.csv")
        print(f"Shape: {X.shape}")  # (n_seq, 30, 22)
    """
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    
    # Load data
    df = pd.read_csv(csv_path)
    
    # Feature columns (exclude metadata)
    feature_cols = [
        'face_present', 'no_of_face', 'phone_present',
        'left_eye_x', 'left_eye_y', 'right_eye_x', 'right_eye_y',
        'pupil_left_x', 'pupil_left_y', 'pupil_right_x', 'pupil_right_y',
        'nose_tip_x', 'nose_tip_y',
        'head_pitch', 'head_yaw', 'head_roll',
        'gaze_on_monitor', 'monitor_x', 'monitor_y',
        'monitor_deviation', 'off_screen_magnitude', 'gaze_angle_to_normal'
    ]
    
    # Extract features and labels
    data = df[feature_cols].values
    labels = df['label'].values
    
    # Normalize if requested
    if normalize:
        scaler = StandardScaler()
        data = scaler.fit_transform(data)
    
    # Create sequences
    sequences = []
    seq_labels = []
    
    for i in range(0, len(data) - sequence_length + 1, stride):
        seq = data[i:i + sequence_length]
        sequences.append(seq)
        
        # Majority label for the sequence
        seq_label_counts = np.bincount(labels[i:i + sequence_length].astype(int))
        majority_label = np.argmax(seq_label_counts)
        seq_labels.append(majority_label)
    
    X = np.array(sequences)
    y = np.array(seq_labels)
    
    print(f"\nSequence Preparation Complete:")
    print(f"  Input CSV: {csv_path}")
    print(f"  Raw frames: {len(df)}")
    print(f"  Sequences: {len(X)}")
    print(f"  Shape: {X.shape} (sequences, timesteps, features)")
    print(f"  Label distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
    
    return X, y, feature_cols


if __name__ == "__main__":
    collector = LSTMDatasetCollector(
        sequence_length=30,  # 1 second at 30fps
        output_dir="dataset"
    )
    collector.run()

