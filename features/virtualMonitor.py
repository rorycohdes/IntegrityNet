import numpy as np 


def create_monitor_plane():
    # Monitor dimensions (static for now)
    monitor_width_cm = 60.0
    monitor_height_cm = 40.0
    distance_cm = 50.0  # 50cm in front of face

    half_w = (monitor_width_cm * 0.5) * units_per_cm
    half_h = (monitor_height_cm * 0.5) * units_per_cm

    # Head forward direction (negative Z-axis of rotation matrix)
    head_forward = -rotation_matrix[:, 2]
    head_forward = head_forward / np.linalg.norm(head_forward)
    
    # Calculate monitor center position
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

    return [p0, p1, p2, p3]