import cv2
import mediapipe as mp
import time
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker
from mediapipe.tasks.python.vision import HandLandmarkerOptions
from mediapipe.tasks.python.vision import RunningMode
# import mediapipe as mp
# import numpy as np
# print("Setup successfull")
# print(cv2.__version__)
# print(mp.__version__)
options=HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)
detector=HandLandmarker.create_from_options(options)
connections=[(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,8),(8,9),(9,10),(10,11),(11,12),(12,13),(13,14),(14,15),(15,16),(16,17),(17,18),(18,19),(19,20),(0,17)]
c=cv2.VideoCapture(0)
while True:
    success,frame=c.read()
    if not success:
        break
    frame=cv2.flip(frame,1)
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    image=mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )
    timestamp=time.monotonic_ns() // 1_000_000 
    result=detector.detect_for_video(image,timestamp)
    h,w,chan=frame.shape 
    for hand in result.hand_landmarks:
        points=[]
        for landmark in hand:
            x=int(landmark.x * w)
            y=int(landmark.y*h)
            points.append((x,y))
            cv2.circle(frame,(x,y),5,(0,255,0),-1)
        for start,end in connections:
            cv2.line(
                frame,points[start],points[end],(255,255,255),2
            )
    cv2.imshow("Hand Tracking",frame)
    if cv2.waitKey(1)==ord('q'):
        break 
detector.close()
c.release()
cv2.destroyAllWindows()