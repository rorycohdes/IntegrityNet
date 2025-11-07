import cv2
import threading
from deepface import DeepFace

class FaceRecognizer:
    def __init__(self, reference_image_path='reference_image.jpg', check_interval=30):
        """
        Initialized the face recognizer.
        
        Args:
            reference_image_path: Path to the reference image for comparison
            check_interval: How often to check face (every N frames)
        """
        self.reference_image = cv2.imread(reference_image_path)
        self.check_interval = check_interval
        self.counter = 0
        self.face_match = False
        
        if self.reference_image is None:
            raise FileNotFoundError(f"Reference image not found: {reference_image_path}")
    
    def check_face(self, frame):
        """
        Checks if the face in the frame matches the reference image.
        Runs in a separate thread to avoid blocking.
        """
        try:
            if DeepFace.verify(frame, self.reference_image.copy())['verified']:
                self.face_match = True
            else:
                self.face_match = False
        except (ValueError, Exception):
            self.face_match = False
    
    def process_frame(self, frame):
        """
        Processes a frame for face recognition (called every frame).
        Only checks face every N frames to improve performance.
        """
        self.counter += 1
        
        if self.counter % self.check_interval == 0:
            try:
                threading.Thread(target=self.check_face, args=(frame.copy(),)).start()
            except (ValueError, Exception):
                pass
        
        return self.face_match
    
    def draw_result(self, img):
        """Draw the face recognition result on the image."""
        if self.face_match:
            cv2.putText(img, 'Match!', (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 
                       2, (0, 255, 0), 3)
        else:
            cv2.putText(img, 'No Match!', (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 
                       2, (0, 0, 255), 3)
        return img