"""
Face Recognition Module with Multi-Face Detection

This module provides:
- Multi-face detection and counting
- Face verification against a reference image
- Thread-safe asynchronous processing for real-time performance
"""

import cv2
import threading
import numpy as np
from deepface import DeepFace


class FaceRecognizer:
    """
    Enhanced face recognizer with multi-face detection capabilities.
    
    Attributes:
        face_count: Number of faces currently detected
        face_match: Whether the reference face is detected
        faces_info: List of detected face bounding boxes and info
    """
    
    def __init__(self, reference_image_path='reference_image.jpg', check_interval=30):
        """
        Initialize the face recognizer.
        
        Args:
            reference_image_path: Path to the reference image for comparison
            check_interval: How often to check face (every N frames)
        """
        self.reference_image_path = reference_image_path
        self.reference_image = cv2.imread(reference_image_path)
        self.check_interval = check_interval
        self.counter = 0
        
        # Face detection state
        self.face_match = False
        self.face_count = 0
        self.faces_info = []  # List of dicts with face info
        self.multiple_faces_detected = False
        
        # Thread safety
        self._lock = threading.Lock()
        self._processing = False
        
        # DeepFace detector backends (in order of preference)
        self.detector_backend = 'opencv'  # Fast and reliable
        
        if self.reference_image is None:
            print(f"Warning: Reference image not found: {reference_image_path}")
            print("Face verification will be disabled, but detection will still work.")
    
    def detect_faces(self, frame):
        """
        Detect all faces in the frame.
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            List of face dictionaries with 'bbox', 'confidence', 'area'
        """
        faces = []
        
        try:
            # Use DeepFace.extract_faces for detection
            detected = DeepFace.extract_faces(
                img_path=frame,
                detector_backend=self.detector_backend,
                enforce_detection=False,
                align=False
            )
            
            for face_data in detected:
                facial_area = face_data.get('facial_area', {})
                confidence = face_data.get('confidence', 0)
                
                # Skip low-confidence detections
                if confidence < 0.5:
                    continue
                
                x = facial_area.get('x', 0)
                y = facial_area.get('y', 0)
                w = facial_area.get('w', 0)
                h = facial_area.get('h', 0)
                
                if w > 0 and h > 0:
                    faces.append({
                        'bbox': (x, y, w, h),
                        'confidence': confidence,
                        'area': w * h,
                        'center': (x + w // 2, y + h // 2)
                    })
            
            # Sort by area (largest first - likely the primary/closest face)
            faces.sort(key=lambda f: f['area'], reverse=True)
            
        except Exception as e:
            # Fallback to OpenCV Haar Cascade if DeepFace fails
            try:
                faces = self._detect_faces_opencv(frame)
            except Exception:
                pass
        
        return faces
    
    def _detect_faces_opencv(self, frame):
        """Fallback face detection using OpenCV Haar Cascade."""
        faces = []
        
        # Load cascade classifier
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        
        for (x, y, w, h) in detected:
            faces.append({
                'bbox': (x, y, w, h),
                'confidence': 0.8,  # Haar doesn't provide confidence
                'area': w * h,
                'center': (x + w // 2, y + h // 2)
            })
        
        faces.sort(key=lambda f: f['area'], reverse=True)
        return faces
    
    def verify_face(self, frame):
        """
        Verify if the reference face is in the frame.
        Runs face detection and verification.
        """
        if self._processing:
            return
        
        self._processing = True
        
        try:
            # Detect all faces
            faces = self.detect_faces(frame)
            
            with self._lock:
                self.faces_info = faces
                self.face_count = len(faces)
                self.multiple_faces_detected = len(faces) > 1
            
            # Verify against reference if available
            if self.reference_image is not None and len(faces) > 0:
                try:
                    result = DeepFace.verify(
                        img1_path=frame,
                        img2_path=self.reference_image.copy(),
                        detector_backend=self.detector_backend,
                        enforce_detection=False
                    )
                    with self._lock:
                        self.face_match = result.get('verified', False)
                except Exception:
                    with self._lock:
                        self.face_match = False
            else:
                with self._lock:
                    self.face_match = False
                    
        except Exception as e:
            with self._lock:
                self.face_count = 0
                self.faces_info = []
                self.face_match = False
                self.multiple_faces_detected = False
        finally:
            self._processing = False
    
    def process_frame(self, frame):
        """
        Process a frame for face recognition (called every frame).
        Only checks face every N frames to improve performance.
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            dict with detection results
        """
        self.counter += 1
        
        if self.counter % self.check_interval == 0:
            try:
                thread = threading.Thread(target=self.verify_face, args=(frame.copy(),))
                thread.daemon = True
                thread.start()
            except Exception:
                pass
        
        with self._lock:
            return {
                'face_match': self.face_match,
                'face_count': self.face_count,
                'multiple_faces': self.multiple_faces_detected,
                'faces': self.faces_info.copy()
            }
    
    def get_face_count(self):
        """Get the current face count (thread-safe)."""
        with self._lock:
            return self.face_count
    
    def has_multiple_faces(self):
        """Check if multiple faces are detected (thread-safe)."""
        with self._lock:
            return self.multiple_faces_detected
    
    def get_primary_face(self):
        """Get the largest/primary face info (thread-safe)."""
        with self._lock:
            if self.faces_info:
                return self.faces_info[0]
            return None
    
    def draw_result(self, img, draw_all_faces=True):
        """
        Draw the face recognition results on the image.
        
        Args:
            img: Image to draw on
            draw_all_faces: If True, draw bounding boxes for all detected faces
        """
        h, w = img.shape[:2]
        
        with self._lock:
            faces = self.faces_info.copy()
            face_match = self.face_match
            face_count = self.face_count
            multiple = self.multiple_faces_detected
        
        # Draw face bounding boxes
        if draw_all_faces:
            for i, face in enumerate(faces):
                x, y, fw, fh = face['bbox']
                
                # Primary face (largest) in green if matched, yellow otherwise
                if i == 0:
                    color = (0, 255, 0) if face_match else (0, 255, 255)
                    thickness = 2
                else:
                    # Secondary faces in red (potential distraction)
                    color = (0, 0, 255)
                    thickness = 2
                
                cv2.rectangle(img, (x, y), (x + fw, y + fh), color, thickness)
                
                # Label
                label = f"Face {i+1}"
                if i == 0 and face_match:
                    label = "DRIVER"
                cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                           0.5, color, 1)
        
        # Status text
        y_offset = 30
        
        # Face count
        count_color = (0, 255, 0) if face_count == 1 else (0, 165, 255) if face_count > 1 else (0, 0, 255)
        cv2.putText(img, f"Faces: {face_count}", (w - 150, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, count_color, 2)
        
        # Multiple faces warning
        if multiple:
            cv2.putText(img, "MULTIPLE FACES!", (w - 180, y_offset + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # Match status (bottom left)
        if face_match:
            cv2.putText(img, 'Driver Verified', (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, (0, 255, 0), 2)
        elif face_count > 0:
            cv2.putText(img, 'Unknown Face', (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, (0, 165, 255), 2)
        else:
            cv2.putText(img, 'No Face Detected', (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, (0, 0, 255), 2)
        
        return img


class MultiFaceTracker:
    """
    Lightweight multi-face tracker using MediaPipe (faster than DeepFace for counting).
    Use this when you only need face count without verification.
    """
    
    def __init__(self, max_faces=5, min_detection_confidence=0.5):
        """
        Initialize the multi-face tracker.
        
        Args:
            max_faces: Maximum number of faces to detect
            min_detection_confidence: Minimum confidence threshold
        """
        import mediapipe as mp
        
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0,  # 0 for short-range (< 2m), 1 for full-range
            min_detection_confidence=min_detection_confidence
        )
        self.max_faces = max_faces
        
        self.face_count = 0
        self.faces_info = []
    
    def process_frame(self, frame):
        """
        Detect faces in frame using MediaPipe.
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            dict with 'face_count' and 'faces' info
        """
        h, w = frame.shape[:2]
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb_frame)
        
        faces = []
        
        if results.detections:
            for detection in results.detections[:self.max_faces]:
                bbox = detection.location_data.relative_bounding_box
                
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                fw = int(bbox.width * w)
                fh = int(bbox.height * h)
                
                faces.append({
                    'bbox': (x, y, fw, fh),
                    'confidence': detection.score[0] if detection.score else 0.5,
                    'area': fw * fh,
                    'center': (x + fw // 2, y + fh // 2)
                })
        
        # Sort by area
        faces.sort(key=lambda f: f['area'], reverse=True)
        
        self.face_count = len(faces)
        self.faces_info = faces
        
        return {
            'face_count': self.face_count,
            'multiple_faces': self.face_count > 1,
            'faces': faces
        }
    
    def draw_faces(self, img):
        """Draw detected faces on image."""
        for i, face in enumerate(self.faces_info):
            x, y, fw, fh = face['bbox']
            color = (0, 255, 0) if i == 0 else (0, 0, 255)
            cv2.rectangle(img, (x, y), (x + fw, y + fh), color, 2)
            cv2.putText(img, f"Face {i+1}", (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return img
