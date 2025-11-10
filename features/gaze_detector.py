import cv2
import mediapipe as mp
import numpy as np


############## PARAMETERS #######################################################

# Set these values to show/hide certain vectors of the estimation
draw_gaze = True
draw_full_axis = True
draw_headpose = False

# Gaze Score multiplier (Higher multiplier = Gaze affects headpose estimation more)
x_score_multiplier = 10
y_score_multiplier = 10

# Threshold of how close scores should be to average between frames
threshold = .3

#################################################################################

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    refine_landmarks=True,
    max_num_faces=2,
    min_detection_confidence=0.5
)

face_3d = np.array([
    [0.0, 0.0, 0.0],            # Nose tip
    [0.0, -330.0, -65.0],       # Chin
    [-225.0, 170.0, -135.0],    # Left eye left corner
    [225.0, 170.0, -135.0],     # Right eye right corner
    [-150.0, -150.0, -125.0],   # Left Mouth corner
    [150.0, -150.0, -125.0]     # Right mouth corner
], dtype=np.float64)

# Shift coordinate system to left eye
leye_3d = np.array(face_3d)
leye_3d[:,0] += 225
leye_3d[:,1] -= 175
leye_3d[:,2] += 135

# Shift coordinate system to right eye
reye_3d = np.array(face_3d)
reye_3d[:,0] -= 225
reye_3d[:,1] -= 175
reye_3d[:,2] += 135

# Gaze scores from the previous frame
last_lx, last_rx = 0, 0
last_ly, last_ry = 0, 0


if __name__ == "__main__":
    
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        success, img = cap.read()
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(img)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        (img_h, img_w, img_c) = img.shape
        face_2d = []

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                face_2d = []
                for idx, lm in enumerate(face_landmarks.landmark):
                    x, y = int(lm.x * img_w), int(lm.y * img_h)
                    face_2d.append((x, y))
                    

                # Get the specific landmarks that correspond to our 3D model
                face_2d_head = np.array([
                    face_2d[1],      # Nose
                    face_2d[199],    # Chin
                    face_2d[33],     # Left eye left corner
                    face_2d[263],    # Right eye right corner
                    face_2d[61],     # Left mouth corner
                    face_2d[291]     # Right mouth corner
                ], dtype=np.float64)

                face_2d = np.asarray(face_2d)

                # Calculate left x gaze score
                if (face_2d[243,0] - face_2d[130,0]) != 0:
                    lx_score = (face_2d[468,0] - face_2d[130,0]) / (face_2d[243,0] - face_2d[130,0])
                    if abs(lx_score - last_lx) < threshold:
                        lx_score = (lx_score + last_lx) / 2
                    last_lx = lx_score

                # Calculate left y gaze score
                if (face_2d[23,1] - face_2d[27,1]) != 0:
                    ly_score = (face_2d[468,1] - face_2d[27,1]) / (face_2d[23,1] - face_2d[27,1])
                    if abs(ly_score - last_ly) < threshold:
                        ly_score = (ly_score + last_ly) / 2
                    last_ly = ly_score

                # Calculate right x gaze score
                if (face_2d[359,0] - face_2d[463,0]) != 0:
                    rx_score = (face_2d[473,0] - face_2d[463,0]) / (face_2d[359,0] - face_2d[463,0])
                    if abs(rx_score - last_rx) < threshold:
                        rx_score = (rx_score + last_rx) / 2
                    last_rx = rx_score

                # Calculate right y gaze score
                if (face_2d[253,1] - face_2d[257,1]) != 0:
                    ry_score = (face_2d[473,1] - face_2d[257,1]) / (face_2d[253,1] - face_2d[257,1])
                    if abs(ry_score - last_ry) < threshold:
                        ry_score = (ry_score + last_ry) / 2
                    last_ry = ry_score


                # The camera matrix
                focal_length = 1 * img_w
                cam_matrix = np.array([ [focal_length, 0, img_h / 2],
                                        [0, focal_length, img_w / 2],
                                        [0, 0, 1]])
        
                # Distortion coefficients 
                dist_coeffs = np.zeros((4, 1), dtype=np.float64)

                # Solve for head pose
                _, l_rvec, l_tvec = cv2.solvePnP(leye_3d, face_2d_head, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
                _, r_rvec, r_tvec = cv2.solvePnP(reye_3d, face_2d_head, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)




                # Get rotational matrix from rotational vector
                l_rmat, _ = cv2.Rodrigues(l_rvec)
                r_rmat, _ = cv2.Rodrigues(r_rvec)


                # Modify rotation vector based on gaze scores
                l_gaze_rvec = np.array(l_rvec)
                l_gaze_rvec[2][0] -= (lx_score - 0.5) * 10  # Adjust yaw
                l_gaze_rvec[0][0] += (ly_score - 0.5) * 10  # Adjust pitch

                r_gaze_rvec = np.array(r_rvec)
                r_gaze_rvec[2][0] -= (rx_score-.5) * x_score_multiplier
                r_gaze_rvec[0][0] += (ry_score-.5) * y_score_multiplier


                # --- Projection ---

                # Get left eye corner as integer
                l_corner = face_2d_head[2].astype(np.int32)

                # Project axis of rotation for left eye
                axis = np.float32([[-100, 0, 0], [0, 100, 0], [0, 0, 300]]).reshape(-1, 3)
                l_axis, _ = cv2.projectPoints(axis, l_rvec, l_tvec, cam_matrix, dist_coeffs)
                l_gaze_axis, _ = cv2.projectPoints(axis, l_gaze_rvec, l_tvec, cam_matrix, dist_coeffs)

                # Draw axis of rotation for left eye
                if draw_headpose:
                    if draw_full_axis:
                        cv2.line(img, l_corner, tuple(np.ravel(l_axis[0]).astype(np.int32)), (200,200,0), 3)
                        cv2.line(img, l_corner, tuple(np.ravel(l_axis[1]).astype(np.int32)), (0,200,0), 3)
                    cv2.line(img, l_corner, tuple(np.ravel(l_axis[2]).astype(np.int32)), (0,200,200), 3)

                if draw_gaze:
                    if draw_full_axis:
                        cv2.line(img, l_corner, tuple(np.ravel(l_gaze_axis[0]).astype(np.int32)), (255,0,0), 3)
                        cv2.line(img, l_corner, tuple(np.ravel(l_gaze_axis[1]).astype(np.int32)), (0,255,0), 3)
                    cv2.line(img, l_corner, tuple(np.ravel(l_gaze_axis[2]).astype(np.int32)), (0,0,255), 3)

                
            
                # Get left eye corner as integer
                r_corner = face_2d_head[3].astype(np.int32)

                # Get left eye corner as integer
                r_axis, _ = cv2.projectPoints(axis, r_rvec, r_tvec, cam_matrix, dist_coeffs)
                r_gaze_axis, _ = cv2.projectPoints(axis, r_gaze_rvec, r_tvec, cam_matrix, dist_coeffs)

                # Draw axis of rotation for left eye
                if draw_headpose:
                    if draw_full_axis:
                        cv2.line(img, r_corner, tuple(np.ravel(r_axis[0]).astype(np.int32)), (200,200,0), 3)
                        cv2.line(img, r_corner, tuple(np.ravel(r_axis[1]).astype(np.int32)), (0,200,0), 3)
                    cv2.line(img, r_corner, tuple(np.ravel(r_axis[2]).astype(np.int32)), (0,200,200), 3)

                if draw_gaze:
                    if draw_full_axis:
                        cv2.line(img, r_corner, tuple(np.ravel(r_gaze_axis[0]).astype(np.int32)), (255,0,0), 3)
                        cv2.line(img, r_corner, tuple(np.ravel(r_gaze_axis[1]).astype(np.int32)), (0,255,0), 3)
                    cv2.line(img, r_corner, tuple(np.ravel(r_gaze_axis[2]).astype(np.int32)), (0,0,255), 3)


        cv2.imshow('Face Detection', img)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


class GazeDetector:
    def __init__(self, x_score_multiplier=10, y_score_multiplier=10, threshold=.3):

        self.x_score_multiplier = x_score_multiplier
        self.y_score_multiplier = y_score_multiplier
        self.threshold = threshold


        self.last_lx = 0
        self.last_ly = 0
        self.last_rx = 0
        self.last_ry = 0

        self.face_3d = np.array([
            [0.0, 0.0, 0.0],            # Nose tip
            [0.0, -330.0, -65.0],       # Chin
            [-225.0, 170.0, -135.0],    # Left eye left corner
            [225.0, 170.0, -135.0],     # Right eye right corner
            [-150.0, -150.0, -125.0],   # Left Mouth corner
            [150.0, -150.0, -125.0]     # Right mouth corner
        ], dtype=np.float64)

        self.leye_3d = np.array(self.face_3d)
        self.leye_3d[:,0] += 225
        self.leye_3d[:,1] -= 175
        self.leye_3d[:,2] += 135

        self.reye_3d = np.array(self.face_3d)
        self.reye_3d[:,0] -= 225
        self.reye_3d[:,1] -= 175
        self.reye_3d[:,2] += 135

    

    def calculate_gaze_scores(self, face_2d):
        """
            Calculate gaze scores for both eyes based on iris positions.
            Returns: (lx_score, ly_score, rx_score, ry_score)
        """
        lx_score, ly_score = self.last_lx, self.last_ly
        rx_score, ry_score = self.last_rx, self.last_ry
            
        # Calculate left x gaze score
        if (face_2d[243, 0] - face_2d[130, 0]) != 0:
            lx_score = (face_2d[468, 0] - face_2d[130, 0]) / (face_2d[243, 0] - face_2d[130, 0])
            if abs(lx_score - self.last_lx) < self.threshold:
                lx_score = (lx_score + self.last_lx) / 2
            self.last_lx = lx_score

        # Calculate left y gaze score
        if (face_2d[23, 1] - face_2d[27, 1]) != 0:
            ly_score = (face_2d[468, 1] - face_2d[27, 1]) / (face_2d[23, 1] - face_2d[27, 1])
            if abs(ly_score - self.last_ly) < self.threshold:
                ly_score = (ly_score + self.last_ly) / 2
            self.last_ly = ly_score

        # Calculate right x gaze score
        if (face_2d[359, 0] - face_2d[463, 0]) != 0:
            rx_score = (face_2d[473, 0] - face_2d[463, 0]) / (face_2d[359, 0] - face_2d[463, 0])
            if abs(rx_score - self.last_rx) < self.threshold:
                rx_score = (rx_score + self.last_rx) / 2
            self.last_rx = rx_score

        # Calculate right y gaze score
        if (face_2d[253, 1] - face_2d[257, 1]) != 0:
            ry_score = (face_2d[473, 1] - face_2d[257, 1]) / (face_2d[253, 1] - face_2d[257, 1])
            if abs(ry_score - self.last_ry) < self.threshold:
                ry_score = (ry_score + self.last_ry) / 2
            self.last_ry = ry_score
            
        return lx_score, ly_score, rx_score, ry_score
    
    def compute_gaze_vectors(self, face_2d, face_2d_head, img_w, img_h):
        """
        Compute gaze rotation vectors for both eyes.
        Returns: Dictionary with gaze data for left and right eyes
        """
        gaze_scores = self.calculate_gaze_scores(face_2d)
        lx_score, ly_score, rx_score, ry_score = gaze_scores
        
        # Camera matrix
        focal_length = 1 * img_w
        cam_matrix = np.array([[focal_length, 0, img_h / 2],
                              [0, focal_length, img_w / 2],
                              [0, 0, 1]])
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        
        # Solve PnP for both eyes
        _, l_rvec, l_tvec = cv2.solvePnP(self.leye_3d, face_2d_head, cam_matrix, 
                                         dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
        _, r_rvec, r_tvec = cv2.solvePnP(self.reye_3d, face_2d_head, cam_matrix, 
                                         dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
        
        # Adjust headpose vector with gaze score
        l_gaze_rvec = np.array(l_rvec)
        l_gaze_rvec[2][0] -= (lx_score - 0.5) * self.x_score_multiplier
        l_gaze_rvec[0][0] += (ly_score - 0.5) * self.y_score_multiplier
        
        r_gaze_rvec = np.array(r_rvec)
        r_gaze_rvec[2][0] -= (rx_score - 0.5) * self.x_score_multiplier
        r_gaze_rvec[0][0] += (ry_score - 0.5) * self.y_score_multiplier
        
        return {
            'left': {
                'rvec': l_rvec,
                'tvec': l_tvec,
                'gaze_rvec': l_gaze_rvec,
                'corner': face_2d_head[2].astype(np.int32),
                'scores': (lx_score, ly_score)
            },
            'right': {
                'rvec': r_rvec,
                'tvec': r_tvec,
                'gaze_rvec': r_gaze_rvec,
                'corner': face_2d_head[3].astype(np.int32),
                'scores': (rx_score, ry_score)
            },
            'cam_matrix': cam_matrix,
            'dist_coeffs': dist_coeffs
        }

    def draw_gaze(self, img, gaze_data, draw_full_axis=True, draw_headpose=False):
        """
        Draw gaze vectors on the image.
        """
        cam_matrix = gaze_data['cam_matrix']
        dist_coeffs = gaze_data['dist_coeffs']
        axis = np.float32([[-100, 0, 0], [0, 100, 0], [0, 0, 300]]).reshape(-1, 3)
        
        for eye in ['left', 'right']:
            eye_data = gaze_data[eye]
            corner = eye_data['corner']
            
            # Project axes
            gaze_axis, _ = cv2.projectPoints(axis, eye_data['gaze_rvec'], 
                                             eye_data['tvec'], cam_matrix, dist_coeffs)
            
            # Draw gaze vector (blue z-axis)
            if draw_full_axis:
                cv2.line(img, corner, tuple(np.ravel(gaze_axis[0]).astype(np.int32)), 
                        (255, 0, 0), 3)  # X-axis red
                cv2.line(img, corner, tuple(np.ravel(gaze_axis[1]).astype(np.int32)), 
                        (0, 255, 0), 3)  # Y-axis green
            cv2.line(img, corner, tuple(np.ravel(gaze_axis[2]).astype(np.int32)), 
                    (0, 0, 255), 3)  # Z-axis blue (main gaze direction)
            
            
        return img