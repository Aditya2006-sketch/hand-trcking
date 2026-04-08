import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands    = mp_hands.Hands(max_num_hands=1,
                          min_detection_confidence=0.7)

# Finger tip landmark IDs (MediaPipe ke according)
# 4=Thumb, 8=Index, 12=Middle, 16=Ring, 20=Pinky
TIP_IDS = [4, 8, 12, 16, 20]

def count_fingers(hand_lm, handedness):
    lm = hand_lm.landmark
    fingers = []

    # Thumb — x-axis se compare karo (left/right alag hota hai)
    if handedness == "Right":
        fingers.append(1 if lm[4].x < lm[3].x else 0)
    else:
        fingers.append(1 if lm[4].x > lm[3].x else 0)

    # Baaki 4 fingers — y-axis se compare karo
    for tip in TIP_IDS[1:]:
        fingers.append(1 if lm[tip].y < lm[tip - 2].y else 0)

    return sum(fingers)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)   # Mirror effect
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for idx, hand_lm in enumerate(result.multi_hand_landmarks):
            mp_draw.draw_landmarks(
                frame, hand_lm, mp_hands.HAND_CONNECTIONS)

            # Handedness (Right ya Left)
            label = result.multi_handedness[idx].classification[0].label
            count = count_fingers(hand_lm, label)

            cv2.putText(frame, f"Fingers: {count}",
                        (30, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        2, (0, 255, 0), 3)

    cv2.imshow("Finger Counter", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()