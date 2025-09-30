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
        ret, frame = cap.read()
        
        if not ret or frame is None:
                print("Warning: empty frame received; stopping.", file=sys.stderr)
                break

                if counter % 30 == 0:
                    try:
                        threading.Thread(target=check_face, args=(frame,copy(),)).start()

                    #catches value error if face is not detected so that if it does not detect the face it does not break the program
                    except ValueError:
                        pass
                counter += 1

                if face_match:
                    cv2.putText(frame, 'Match!', (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
                else:
                    cv2.putText(frame, 'No Match!', (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
                
                cv2.imshow('video', frame)


        cv2.imshow('frame', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())