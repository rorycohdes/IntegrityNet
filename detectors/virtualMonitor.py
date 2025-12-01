import numpy as np 
import cv2


def create_monitor_plane(head_center, rotation_matrix, face_landmarks, img_w, img_h, 
                         forward_hint=None, gaze_origin=None, gaze_dir=None):
    """
    Creates a virtual monitor plane in 3D world space.
    Returns corners, center, normal, and scale factor.
    """
    # Estimate scale from chin to forehead distance
    try:
        lm_chin = face_landmarks[152]
        lm_fore = face_landmarks[10]
        chin_w = np.array([lm_chin.x * img_w, lm_chin.y * img_h, lm_chin.z * img_w], dtype=float)
        fore_w = np.array([lm_fore.x * img_w, lm_fore.y * img_h, lm_fore.z * img_w], dtype=float)
        face_h_units = np.linalg.norm(fore_w - chin_w)
        units_per_cm = face_h_units / 15.0  # Approximate face height in cm
    except:
        units_per_cm = 5.0


    # Monitor dimensions (static for now)
    monitor_width_cm = 60.0
    monitor_height_cm = 40.0
    distance_cm = 50.0  # 50cm in front of face

    half_w = (monitor_width_cm * 0.5) * units_per_cm
    half_h = (monitor_height_cm * 0.5) * units_per_cm

    # Head forward direction (negative Z-axis of rotation matrix)
    head_forward = -rotation_matrix[:, 2]
    
    if forward_hint is not None:
        head_forward = forward_hint / np.linalg.norm(forward_hint)
    else:
        head_forward = head_forward / np.linalg.norm(head_forward)
    
    # --- NEW: use gaze ray intersection ---
    if gaze_origin is not None and gaze_dir is not None:
        gaze_dir = gaze_dir / np.linalg.norm(gaze_dir)

        # Place the monitor so its center is exactly at some point on the gaze ray
        # For simplicity: choose intersection at 50 cm from head_center along head_forward
        plane_point = head_center + head_forward * (distance_cm * units_per_cm)
        plane_normal = head_forward

        denom = np.dot(plane_normal, gaze_dir)
        if abs(denom) > 1e-6:
            t = np.dot(plane_normal, plane_point - gaze_origin) / denom
            center_w = gaze_origin + t * gaze_dir
        else:
            # fallback: use fixed distance
            center_w = head_center + head_forward * (distance_cm * units_per_cm)
    else:
        # fallback: original placement
        center_w = head_center + head_forward * (distance_cm * units_per_cm)

    # Calculate right and up vectors for monitor (rectangular plane) orientation in 3d space
    world_up = np.array([0, -1, 0], dtype=float)
    head_right = np.cross(world_up, head_forward)
    head_right = head_right / np.linalg.norm(head_right)
    head_up = np.cross(head_forward, head_right)
    head_up = head_up / np.linalg.norm(head_up)

    # Define 4 corners of monitor plane (p0=top-left, p1=top-right, p2=bottom-right, p3=bottom-left)
    p0 = center_w - head_right * half_w - head_up * half_h
    p1 = center_w + head_right * half_w - head_up * half_h
    p2 = center_w + head_right * half_w + head_up * half_h
    p3 = center_w - head_right * half_w + head_up * half_h

    normal_w = head_forward / np.linalg.norm(head_forward)
    
    return [p0, p1, p2, p3], center_w, normal_w, units_per_cm


def check_gaze_on_monitor(gaze_origin, gaze_direction, monitor_corners, monitor_center, monitor_normal):
    """
    Check if gaze ray intersects the monitor plane and if it's within bounds.
    Returns (is_on_monitor, intersection_point, a, b)
    where a, b are normalized coordinates (0-1 means on monitor)
    """
    # Normalize gaze direction
    gaze_dir = gaze_direction / np.linalg.norm(gaze_direction)
    
    # Ray-plane intersection
    denom = np.dot(monitor_normal, gaze_dir)
    if abs(denom) < 1e-6:
        return False, None, None, None  # Ray parallel to plane
    
    t = np.dot(monitor_normal, (monitor_center - gaze_origin)) / denom
    if t <= 0:
        return False, None, None, None  # Intersection behind eye
    
    # Intersection point in world space
    intersection = gaze_origin + t * gaze_dir
    
    # Map to monitor local coordinates (a, b)
    p0, p1, p2, p3 = [np.asarray(p, dtype=float) for p in monitor_corners]
    
    # Vector from p0 to p1 (width direction)
    u = p1 - p0
    # Vector from p0 to p3 (height direction)
    v = p3 - p0
    
    u_len2 = np.dot(u, u)
    v_len2 = np.dot(v, v)
    
    if u_len2 < 1e-9 or v_len2 < 1e-9:
        return False, intersection, None, None
    
    # Project intersection onto monitor plane
    w = intersection - p0
    a = np.dot(w, u) / u_len2  # Horizontal position (0-1)
    b = np.dot(w, v) / v_len2  # Vertical position (0-1)
    
    # Check if within bounds
    is_on_monitor = (0.0 <= a <= 1.0) and (0.0 <= b <= 1.0)
    
    return is_on_monitor, intersection, a, b

def draw_warning_overlay(img, message="LOOK AT SCREEN!", color=(0, 0, 255)):
    """Draw a warning message on the image"""
    h, w = img.shape[:2]
    
    # Semi-transparent red overlay
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 100), color, -1)
    cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
    
    # Text warning
    font = cv2.FONT_HERSHEY_BOLD
    text_size = cv2.getTextSize(message, font, 2, 3)[0]
    text_x = (w - text_size[0]) // 2
    text_y = (100 + text_size[1]) // 2
    cv2.putText(img, message, (text_x, text_y), font, 2, (255, 255, 255), 3)
    
    return img