import cv2
import numpy as np



def main():
    """
    Boilerplate main function that displays a black secondary window.
    Press 'q' to quit.
    """
    # Window dimensions
    h = 480
    w = 640
    
    print("Secondary Window - Black Background")
    print("Press 'q' to quit")
    
    while True:
        
        sim = np.zeros((h, w, 3), dtype=np.uint8)
        
        
        cv2.imshow("Head/Eye Simulation", sim)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

