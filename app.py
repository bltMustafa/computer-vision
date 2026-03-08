import cv2
import numpy as np
from math import hypot
import os
import time
import mediapipe as mp


# Mac volume control
def set_volume(percent):
    percent = max(0, min(100, percent))
    os.system(f"osascript -e 'set volume output volume {percent}'")


# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
)


# Camera
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

cv2.namedWindow("Hand Volume Control", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Hand Volume Control", 1200, 800)


prev_time = 0


while True:

    success, img = cap.read()

    if not success:
        print("kamera okunamadı")
        break

    img = cv2.flip(img, 1)

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            lmList = []

            h, w, c = img.shape

            for id, lm in enumerate(handLms.landmark):

                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append((cx, cy))

            # thumb tip
            x1, y1 = lmList[4]

            # index tip
            x2, y2 = lmList[8]

            cv2.circle(img, (x1, y1), 10, (255,0,0), cv2.FILLED)
            cv2.circle(img, (x2, y2), 10, (255,0,0), cv2.FILLED)

            cv2.line(img, (x1,y1),(x2,y2),(255,0,0),3)

            # distance between fingers
            length = hypot(x2-x1, y2-y1)

            # PINCH (mute)
            if length < 40:

                set_volume(0)

                cv2.circle(img,(x1,y1),20,(0,255,0),cv2.FILLED)

                cv2.putText(
                    img,
                    "MUTE",
                    (500,80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2,
                    (0,0,255),
                    4
                )

                vol_per = 0

            else:

                vol_per = np.interp(length, [40,200], [0,100])
                set_volume(int(vol_per))


            # volume bar
            vol_bar = np.interp(vol_per,[0,100],[400,150])

            cv2.rectangle(img,(50,150),(85,400),(0,255,0),3)
            cv2.rectangle(img,(50,int(vol_bar)),(85,400),(0,255,0),cv2.FILLED)

            cv2.putText(
                img,
                f'{int(vol_per)} %',
                (40,450),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                3
            )

            mp_draw.draw_landmarks(
                img,
                handLms,
                mp_hands.HAND_CONNECTIONS
            )


    # Title
    cv2.putText(
        img,
        "Hand Gesture Volume Control",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,255,255),
        2
    )


    # FPS
    curr_time = time.time()
    fps = 1/(curr_time-prev_time) if prev_time else 0
    prev_time = curr_time

    cv2.putText(
        img,
        f'FPS: {int(fps)}',
        (1000,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,255),
        2
    )


    cv2.imshow("Hand Volume Control", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()