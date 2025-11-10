import cv2
import mediapipe as mp
import numpy as np
import sys

from features import HeadPoseEstimator, GazeDetector

def main():
    # Initialize video capture
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: could not open camera", file=sys.stderr)
        return 1
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Initialize MediaPipe Face Mesh (for gaze detection)
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        refine_landmarks=True,
        max_num_faces=2,
        min_detection_confidence=0.5
    )
    
    # Initialize modules
    head_pose = HeadPoseEstimator()
    gaze_detector = GazeDetector(x_score_multiplier=10, y_score_multiplier=10, threshold=0.3)
    
    # Configuration
    draw_headpose = True
    draw_gaze = True
    draw_full_axis = True
    
    while cap.isOpened():
        success, img = cap.read()
        if not success:
            continue
        
        # --- HEAD POSE ESTIMATION ---
        annotated_img, pose_info = head_pose.estimate_and_annotate(img)
        
        # --- GAZE DETECTION ---
        if draw_gaze:
            # Get facial landmarks for gaze
            img_h, img_w = img.shape[:2]
            
            # Convert to RGB for mediapipe
            rgb = cv2.cvtColor(cv2.flip(img, 1), cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = face_mesh.process(rgb)
            rgb.flags.writeable = True
            annotated_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    # Convert landmarks to 2D array
                    face_2d = []
                    for idx, lm in enumerate(face_landmarks.landmark):
                        x, y = int(lm.x * img_w), int(lm.y * img_h)
                        face_2d.append((x, y))
                    
                    face_2d = np.asarray(face_2d)
                    
                    # Get head landmarks for gaze estimation
                    face_2d_head = np.array([
                        face_2d[1],      # Nose
                        face_2d[199],    # Chin
                        face_2d[33],     # Left eye left corner
                        face_2d[263],    # Right eye right corner
                        face_2d[61],     # Left mouth corner
                        face_2d[291]     # Right mouth corner
                    ], dtype=np.float64)
                    
                    # Compute and draw gaze vectors
                    gaze_data = gaze_detector.compute_gaze_vectors(
                        face_2d, face_2d_head, img_w, img_h
                    )
                    annotated_img = gaze_detector.draw_gaze(
                        annotated_img, gaze_data, 
                        draw_full_axis=draw_full_axis
                    )
        
        # Display
        cv2.imshow('Head Pose + Gaze Detection', annotated_img)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())