import numpy as np
import cv2
import sys 
import threading
from deepface import DeepFace
import time
import mediapipe as mp

def main() -> int:
    cap = cv2.VideoCapture(0, cv2.CAP_ANY)


    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
    min_tracking_confidence=0.5,
    min_detection_confidence=0.5)

    mp_drawing = mp.solutions.drawing_utils

    drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)




    if not cap.isOpened():
        print(
            "Error: could not open camera at index 0. If you're in WSL, there may be no /dev/video* device. "
            "Attach your webcam to WSL (usbipd) or run this on Windows/macOS/Linux outside WSL.",
            file=sys.stderr,
        )
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    #count of the amount of time the faces as been detected instead of checking every frame
    counter = 0

    face_match = False

    reference_image = cv2.imread('reference_image.jpg')

    def check_face(frame):
        global face_match

        try:
            if DeepFace.verify(frame, reference_image.copy())['verified']:
                face_match = True
            else:
                face_match = False

        except ValueError:
            face_match = False


    while True:
        success, image = cap.read()

        start_time = time.time()
        
        if success:
                if counter % 30 == 0:
                    try:
                        threading.Thread(target=check_face, args=(image.copy(),)).start()

                    #catches value error if face is not detected so that if it does not detect the face it does not break the program
                    except ValueError:
                        pass
                counter += 1

                if face_match:
                    cv2.putText(image, 'Match!', (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
                else:
                    cv2.putText(image, 'No Match!', (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
                

        # Flip + convert img from BGR to RGB
        image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)

        # To improve performance
        image.flags.writeable = False
    
        # Get the result
        results = face_mesh.process(image)
        image.flags.writeable = True

        # Convert the color space from RGB to BGR
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        (img_h, img_w, img_c) = image.shape
        face_2d = []
        face_3d = []

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                nose_2d = None
                nose_3d = None
                
                for idx, lm in enumerate(face_landmarks.landmark):
                   # Capture nose tip separately
                   if idx == 1:
                        nose_2d = (lm.x * img_w, lm.y * img_h)
                        nose_3d = (lm.x * img_w, lm.y * img_h, lm.z * 3000)
                   
                   # Capture other facial landmarks for head pose estimation
                   if idx == 3 or idx == 263 or idx == 61 or idx == 291 or idx == 199:
                        x, y = int(lm.x * img_w), int(lm.y * img_h)

                        #get the 2d and 3d coordinates of the face
                        face_2d.append([x, y])

                        face_3d.append([x, y, lm.z ])

                #Convert it to the numpy array
                face_2d = np.array(face_2d, dtype=np.float64)

                face_3d = np.array(face_3d, dtype=np.float64)

                #calibrating camera

                #The camera matrix
                focal_length = 1 * img_w

                cam_matrix = np.array([ [focal_length, 0, img_h / 2],
                                        [0, focal_length, img_w / 2],
                                        [0, 0, 1]])
                # The distortion parameters
                dist_matrix = np.zeros((4, 1), dtype=np.float64)
                
                success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)

                #Get rotation matrix
                rmat, jac = cv2.Rodrigues(rot_vec)

                #Get angle
                angles, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rmat)

                # Get the y rotation degree
                x = angles[0] * 360
                y = angles[1] * 360
                z = angles[2] * 360

                #See where the user's head is tilting
                if y < -10:
                    text = "Looking Left"
                elif y > 10:
                    text = "Looking Right"
                elif x < -10:
                    text = "Looking Down"
                elif x > 10:
                    text = "Looking Up"
                else:
                    text = "Looking Forward"


                #Display the nose direction
                if nose_3d is not None and nose_2d is not None:
                    nose_3d_projection, jacobian = cv2.projectPoints(np.array([nose_3d], dtype=np.float64), rot_vec, trans_vec, cam_matrix, dist_matrix)

                    p1 = (int(nose_2d[0]), int(nose_2d[1]))
                    p2 = (int(nose_2d[0] + y * 10), int(nose_2d[1] - x * 10))

                    cv2.line(image, p1, p2, (255, 0, 0), 3)

                cv2.putText(image, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2)

                mp_drawing.draw_landmarks(image, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS,
                                          mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=1, circle_radius=1),
                                          mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1))
            
        end_time = time.time()
        total_time = end_time - start_time
                
                

        cv2.imshow('face recognition and head pose estimation', image)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break


    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())