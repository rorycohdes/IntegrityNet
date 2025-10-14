import numpy as np
import cv2
import sys 
import threading
from deepface import DeepFace

def main() -> int:
    cap = cv2.VideoCapture(0, cv2.CAP_ANY)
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


        cv2.imshow('face recognition and head pose estimation', image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())