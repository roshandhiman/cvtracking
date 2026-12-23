import cv2
# import mediapipe as mp
# import numpy as np
# print("Setup successfull")
# print(cv2.__version__)
# print(mp.__version__)
c=cv2.VideoCapture(0)
while True:
    s,frame=c.read()
    frame=cv2.flip(frame,1)
    if not s:
        break
    cv2.imshow("Hand Tracking",frame)
    if cv2.waitKey(1)==ord('q'):
        break 
    print(frame.shape)
c.release()
cv2.destroyAllWindows()