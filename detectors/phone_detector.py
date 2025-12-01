"""
Phone Detection Module using YOLO

This module provides real-time phone detection for driver monitoring systems.
Uses YOLOv8 for accurate and fast object detection.

Usage:
    from detectors.phone_detector import PhoneDetector
    
    detector = PhoneDetector()
    result = detector.detect(frame)
    if result['phone_detected']:
        print(f"Phone detected with {result['confidence']:.2f} confidence")
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
import threading


class PhoneDetector:
    """
    YOLO-based phone detector for driver monitoring.
    
    Detects cell phones in real-time video frames and provides
    bounding boxes, confidence scores, and proximity information.
    """
    
    # COCO class ID for cell phone
    PHONE_CLASS_ID = 67
    PHONE_CLASS_NAME = 'cell phone'
    
    def __init__(self, 
                 model_path: str = 'yolov8n.pt',
                 confidence_threshold: float = 0.5,
                 device: str = 'auto'):
        """
        Initialize the phone detector.
        
        Args:
            model_path: Path to YOLO model weights (downloads automatically if not found)
            confidence_threshold: Minimum confidence for detection (0.0 - 1.0)
            device: Device to run inference on ('auto', 'cpu', 'cuda', or device id)
        """
        self.confidence_threshold = confidence_threshold
        self.model_path = model_path
        self.device = device
        
        # Detection state
        self.phone_detected = False
        self.detections = []
        self.last_detection_frame = None
        
        # Thread safety
        self._lock = threading.Lock()
        self._model = None
        self._model_loaded = False
        
        # Performance tracking
        self.inference_time_ms = 0
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load the YOLO model."""
        try:
            from ultralytics import YOLO
            
            print(f"Loading YOLO model: {self.model_path}")
            self._model = YOLO(self.model_path)
            
            # Set device
            if self.device != 'auto':
                self._model.to(self.device)
            
            self._model_loaded = True
            print("YOLO model loaded successfully!")
            
        except ImportError:
            print("ERROR: ultralytics not installed!")
            print("Install with: pip install ultralytics")
            self._model_loaded = False
        except Exception as e:
            print(f"ERROR loading YOLO model: {e}")
            self._model_loaded = False
    
    def detect(self, frame: np.ndarray, draw: bool = False) -> Dict:
        """
        Detect phones in a frame.
        
        Args:
            frame: BGR image from OpenCV
            draw: If True, draw detections on the frame
            
        Returns:
            Dictionary with detection results:
            {
                'phone_detected': bool,
                'count': int,
                'detections': List[Dict],  # Each with bbox, confidence, area
                'inference_time_ms': float,
                'frame': np.ndarray (if draw=True)
            }
        """
        result = {
            'phone_detected': False,
            'count': 0,
            'detections': [],
            'inference_time_ms': 0,
            'frame': frame if draw else None
        }
        
        if not self._model_loaded or frame is None:
            return result
        
        try:
            import time
            start_time = time.perf_counter()
            
            # Run inference
            results = self._model(
                frame,
                conf=self.confidence_threshold,
                classes=[self.PHONE_CLASS_ID],  # Only detect phones
                verbose=False
            )
            
            self.inference_time_ms = (time.perf_counter() - start_time) * 1000
            result['inference_time_ms'] = self.inference_time_ms
            
            detections = []
            
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    # Get bounding box
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Get confidence
                    confidence = float(box.conf[0].cpu().numpy())
                    
                    # Calculate area and center
                    w, h = x2 - x1, y2 - y1
                    area = w * h
                    center = (x1 + w // 2, y1 + h // 2)
                    
                    # Calculate relative position in frame
                    frame_h, frame_w = frame.shape[:2]
                    relative_x = center[0] / frame_w  # 0 = left, 1 = right
                    relative_y = center[1] / frame_h  # 0 = top, 1 = bottom
                    relative_area = area / (frame_w * frame_h)  # Larger = closer
                    
                    detection = {
                        'bbox': (x1, y1, w, h),
                        'bbox_xyxy': (x1, y1, x2, y2),
                        'confidence': confidence,
                        'area': area,
                        'center': center,
                        'relative_position': (relative_x, relative_y),
                        'relative_area': relative_area,
                        'proximity': self._estimate_proximity(relative_area)
                    }
                    detections.append(detection)
            
            # Sort by confidence
            detections.sort(key=lambda d: d['confidence'], reverse=True)
            
            # Update state
            with self._lock:
                self.detections = detections
                self.phone_detected = len(detections) > 0
            
            result['detections'] = detections
            result['count'] = len(detections)
            result['phone_detected'] = len(detections) > 0
            
            # Draw if requested
            if draw:
                result['frame'] = self.draw_detections(frame.copy())
            
        except Exception as e:
            print(f"Phone detection error: {e}")
        
        return result
    
    def _estimate_proximity(self, relative_area: float) -> str:
        """
        Estimate how close the phone is based on its apparent size.
        
        Args:
            relative_area: Phone area relative to frame area
            
        Returns:
            'far', 'medium', or 'close'
        """
        if relative_area > 0.05:  # Phone takes up >5% of frame
            return 'close'
        elif relative_area > 0.01:  # 1-5%
            return 'medium'
        else:
            return 'far'
    
    def draw_detections(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw phone detections on the frame.
        
        Args:
            frame: Image to draw on
            
        Returns:
            Frame with detections drawn
        """
        with self._lock:
            detections = self.detections.copy()
            phone_detected = self.phone_detected
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox_xyxy']
            conf = det['confidence']
            proximity = det['proximity']
            
            # Color based on proximity (closer = more red)
            if proximity == 'close':
                color = (0, 0, 255)  # Red
            elif proximity == 'medium':
                color = (0, 165, 255)  # Orange
            else:
                color = (0, 255, 255)  # Yellow
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"PHONE {conf:.0%} [{proximity}]"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            # Label background
            cv2.rectangle(frame, 
                         (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0] + 10, y1),
                         color, -1)
            
            # Label text
            cv2.putText(frame, label, (x1 + 5, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Warning overlay if phone detected
        if phone_detected:
            self._draw_warning(frame)
        
        return frame
    
    def _draw_warning(self, frame: np.ndarray):
        """Draw a warning overlay when phone is detected."""
        h, w = frame.shape[:2]
        
        # Semi-transparent red bar at top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        
        # Warning text
        text = "⚠ PHONE DETECTED - DISTRACTION ALERT"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        text_x = (w - text_size[0]) // 2
        cv2.putText(frame, text, (text_x, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    def is_phone_detected(self) -> bool:
        """Thread-safe check if phone is currently detected."""
        with self._lock:
            return self.phone_detected
    
    def get_detections(self) -> List[Dict]:
        """Thread-safe get current detections."""
        with self._lock:
            return self.detections.copy()
    
    def get_phone_position(self) -> Optional[Tuple[float, float]]:
        """
        Get normalized position of detected phone (0-1 range).
        
        Returns:
            (x, y) tuple or None if no phone detected
        """
        with self._lock:
            if self.detections:
                return self.detections[0]['relative_position']
            return None


class AsyncPhoneDetector:
    """
    Asynchronous phone detector for minimal frame rate impact.
    Runs detection in a background thread.
    """
    
    def __init__(self, 
                 model_path: str = 'yolov8n.pt',
                 confidence_threshold: float = 0.5,
                 check_interval: int = 5):
        """
        Initialize async phone detector.
        
        Args:
            model_path: Path to YOLO model
            confidence_threshold: Minimum detection confidence
            check_interval: Run detection every N frames
        """
        self.detector = PhoneDetector(model_path, confidence_threshold)
        self.check_interval = check_interval
        self.frame_count = 0
        
        # Async state
        self._processing = False
        self._lock = threading.Lock()
        self._last_result = {
            'phone_detected': False,
            'count': 0,
            'detections': []
        }
    
    def _run_detection(self, frame: np.ndarray):
        """Background detection thread."""
        if self._processing:
            return
        
        self._processing = True
        try:
            result = self.detector.detect(frame, draw=False)
            with self._lock:
                self._last_result = result
        finally:
            self._processing = False
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        Process a frame (called every frame).
        Only runs actual detection every N frames.
        
        Args:
            frame: BGR image
            
        Returns:
            Last detection result
        """
        self.frame_count += 1
        
        if self.frame_count % self.check_interval == 0:
            thread = threading.Thread(
                target=self._run_detection,
                args=(frame.copy(),)
            )
            thread.daemon = True
            thread.start()
        
        with self._lock:
            return self._last_result.copy()
    
    def is_phone_detected(self) -> bool:
        """Check if phone is detected."""
        with self._lock:
            return self._last_result.get('phone_detected', False)
    
    def draw_result(self, frame: np.ndarray) -> np.ndarray:
        """Draw last detection result on frame."""
        with self._lock:
            detections = self._last_result.get('detections', [])
            phone_detected = self._last_result.get('phone_detected', False)
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox_xyxy']
            conf = det['confidence']
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"PHONE {conf:.0%}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        if phone_detected:
            h, w = frame.shape[:2]
            cv2.putText(frame, "PHONE DETECTED!", (w // 2 - 100, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        return frame


# Standalone test
if __name__ == "__main__":
    print("Phone Detector Test")
    print("=" * 40)
    
    # Initialize detector
    detector = PhoneDetector(confidence_threshold=0.4)
    
    if not detector._model_loaded:
        print("Failed to load model. Exiting.")
        exit(1)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        exit(1)
    
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        
        # Detect phones
        result = detector.detect(frame, draw=True)
        
        # Display info
        info_text = f"Phones: {result['count']} | Inference: {result['inference_time_ms']:.1f}ms"
        cv2.putText(result['frame'], info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow("Phone Detection", result['frame'])
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


