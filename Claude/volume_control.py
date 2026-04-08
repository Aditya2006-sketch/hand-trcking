import cv2, math, numpy as np
import mediapipe as mp
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands    = mp_hands.Hands(max_num_hands=1,
                          min_detection_confidence=0.8)

# System volume access
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_,
                             CLSCTX_ALL, None)
volume = cast(interface, POINTER(IAudioEndpointVolume))

# Volume range pata karo (usually -65 to 0 dB)
vol_range = volume.GetVolumeRange()
min_vol, max_vol = vol_range[0], vol_range[1]

cap = cv2.VideoCapture(0)
h, w = 480, 640
cap.set(3, w); cap.set(4, h)

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0].landmark
        mp_draw.draw_landmarks(
            frame, result.multi_hand_landmarks[0],
            mp_hands.HAND_CONNECTIONS)

        # Thumb tip (4) aur Index tip (8) ke pixel coords
        x1 = int(lm[4].x * w); y1 = int(lm[4].y * h)
        x2 = int(lm[8].x * w); y2 = int(lm[8].y * h)
        cx = (x1 + x2) // 2;   cy = (y1 + y2) // 2

        # Distance calculate karo
        length = math.hypot(x2 - x1, y2 - y1)

        # 30px–220px range ko volume range mein map karo
        vol = np.interp(length, [30, 220], [min_vol, max_vol])
        vol_bar = int(np.interp(length, [30, 220], [400, 150]))
        vol_pct = int(np.interp(length, [30, 220], [0, 100]))

        volume.SetMasterVolumeLevel(vol, None)

        # Visual indicators draw karo
        cv2.circle(frame, (x1,y1), 10, (255,0,255), -1)
        cv2.circle(frame, (x2,y2), 10, (255,0,255), -1)
        cv2.line(frame, (x1,y1), (x2,y2), (255,0,255), 3)
        cv2.circle(frame, (cx,cy), 8,
                   (0,255,0) if length < 30 else (255,255,0), -1)
        # Volume bar
        cv2.rectangle(frame, (50,150), (85,400), (200,200,200), 2)
        cv2.rectangle(frame, (50,vol_bar), (85,400), (0,255,0), -1)
        cv2.putText(frame, f"{vol_pct}%",
                    (40, 430), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0,255,0), 2)

    cv2.imshow("Volume Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()