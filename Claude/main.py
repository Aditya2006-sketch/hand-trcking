import cv2
import math
import numpy as np
import subprocess
import mediapipe as mp
import urllib.request
import os

BASE_OPTIONS       = mp.tasks.BaseOptions
HandLandmarker     = mp.tasks.vision.HandLandmarker
HandLandmarkerOpts = mp.tasks.vision.HandLandmarkerOptions
VisionMode         = mp.tasks.vision.RunningMode

MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Model download ho raha hai... ek minute ruko")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        MODEL_PATH
    )
    print("Model ready!")

options  = HandLandmarkerOpts(
    base_options=BASE_OPTIONS(model_asset_path=MODEL_PATH),
    running_mode=VisionMode.IMAGE,
    num_hands=1
)
detector = HandLandmarker.create_from_options(options)

def set_volume(level):
    subprocess.run(
        ["osascript", "-e", f"set volume output volume {level}"],
        capture_output=True
    )

TIP_IDS = [4, 8, 12, 16, 20]

def count_fingers(landmarks, handedness):
    fingers = []
    if handedness == "Right":
        fingers.append(1 if landmarks[4].x < landmarks[3].x else 0)
    else:
        fingers.append(1 if landmarks[4].x > landmarks[3].x else 0)
    for tip in TIP_IDS[1:]:
        fingers.append(1 if landmarks[tip].y < landmarks[tip-2].y else 0)
    return sum(fingers)

cap         = cv2.VideoCapture(0)
vol_pct     = 50
frame_count = 0

print("Camera shuru ho gayi! Q press karo band karne ke liye.")

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame    = cv2.flip(frame, 1)
    h, w     = frame.shape[:2]
    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result   = detector.detect(mp_image)

    if result.hand_landmarks:
        for idx, landmarks in enumerate(result.hand_landmarks):

            for lm in landmarks:
                cv2.circle(frame,
                           (int(lm.x * w), int(lm.y * h)),
                           4, (0, 255, 0), -1)

            for a, b in CONNECTIONS:
                cv2.line(frame,
                         (int(landmarks[a].x*w), int(landmarks[a].y*h)),
                         (int(landmarks[b].x*w), int(landmarks[b].y*h)),
                         (0, 200, 200), 2)

            label = result.handedness[idx][0].display_name
            count = count_fingers(landmarks, label)

            cv2.putText(frame, f"Fingers: {count}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        1.5, (0, 255, 0), 3)

            x1 = int(landmarks[4].x * w)
            y1 = int(landmarks[4].y * h)
            x2 = int(landmarks[8].x * w)
            y2 = int(landmarks[8].y * h)
            cx = (x1+x2)//2
            cy = (y1+y2)//2

            length  = math.hypot(x2-x1, y2-y1)
            vol_pct = int(np.interp(length, [30, 220], [0, 100]))
            vol_bar = int(np.interp(length, [30, 220], [h-80, 150]))

            frame_count += 1
            if frame_count % 5 == 0:
                set_volume(vol_pct)

            cv2.circle(frame, (x1, y1), 10, (255, 0, 255), -1)
            cv2.circle(frame, (x2, y2), 10, (255, 0, 255), -1)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.circle(frame, (cx, cy), 8,
                       (0, 255, 0) if length < 30 else (255, 255, 0), -1)

            cv2.rectangle(frame, (w-60, 150), (w-25, h-80),
                          (200, 200, 200), 2)
            cv2.rectangle(frame, (w-60, vol_bar), (w-25, h-80),
                          (0, 255, 0), -1)
            cv2.putText(frame, f"{vol_pct}%",
                        (w-75, h-50), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)

    cv2.putText(frame, "Thumb+Index=Volume | Q=Quit",
                (10, h-15), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (200, 200, 200), 1)

    cv2.imshow("Hand Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Camera band ho gayi.")