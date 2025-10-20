import cv2

# Test video capture
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, img = cap.read()
    
    cv2.imshow('Test Window', img)
    
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()