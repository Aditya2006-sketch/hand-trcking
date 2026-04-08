import cv2
import mediapipe as mp

# MediaPipe ka hand module load karo
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

# Hand detector banao
hands = mp_hands.Hands(
    static_image_mode=False,   # Video mode
    max_num_hands=2,           # Max 2 haath
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Webcam shuru karo
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # BGR → RGB convert karo (MediaPipe ko RGB chahiye)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Hand detect karo
    result = hands.process(rgb)
    # Agar haath mila toh landmarks draw karo
    if result.multi_hand_landmarks:
        for hand_lm in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, hand_lm,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.imshow("Hand Tracker", frame)

    # 'q' press karo band karne ke liye
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
