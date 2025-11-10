import cv2
import mediapipe as mp
import sys

from features import HeadPoseEstimator

def main():
    # Initialize video capture
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: could not open camera", file=sys.stderr)
        return 1
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Initialize head pose estimator
    head_pose = HeadPoseEstimator()
    
    # Configuration
    draw_headpose = True
    
    while cap.isOpened():
        success, img = cap.read()
        if not success:
            continue
        
        # Estimate and annotate head pose
        annotated_img, pose_info = head_pose.estimate_and_annotate(img)
        
        if pose_info["has_face"]:
            print(f"Head angles: {pose_info['angles']}, Direction: {pose_info['direction']}")
        
        # Display
        cv2.imshow('Head Pose Estimation', annotated_img)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())