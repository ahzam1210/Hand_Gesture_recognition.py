import cv2
import mediapipe as mp
import numpy as np

# setup mediapipe
mp_hand = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hand.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# fingers detection
Tip_ids = [4, 8, 12, 16, 20]

def count_fingers(hand_landmarks, hand_label):
    fingers = []

    # Thumb - compare x axis
    if hand_label == "Right":
        if hand_landmarks.landmark[Tip_ids[0]].x < hand_landmarks.landmark[Tip_ids[0]-1].x:
            fingers.append(1)
        else:
            fingers.append(0)
    else:
        if hand_landmarks.landmark[Tip_ids[0]].x > hand_landmarks.landmark[Tip_ids[0]-1].x:
            fingers.append(1)
        else:
            fingers.append(0)

    # Other 4 fingers - compare y axis
    for tip_id in Tip_ids[1:]:
        if hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[tip_id-2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers

def get_gestures(fingers):
    total = sum(fingers)

    if fingers == [0, 0, 0, 0, 0]:
        return "fist"
    elif fingers == [0, 1, 0, 0, 0]:
        return "up"
    elif fingers == [0, 1, 1, 0, 0]:
        return "peace sign"
    elif fingers == [0, 1, 0, 0, 1]:
        return "web shooters"
    elif fingers == [1, 1, 1, 1, 1]:
        return "open palm"
    elif fingers == [0, 0, 1, 0, 0]:
        return "middle finger"
    elif total == 1:
        return "1 finger"
    elif total == 2:
        return "2 fingers"
    elif total == 3:
        return "3 fingers"
    elif total == 4:
        return "4 fingers"
    elif total == 5:
        return "5 fingers"
    else:
        return "unrecognized"

# loop
cap = cv2.VideoCapture(0)
print("starting hand gesture ......... press q to quit")

while True:
    success, frame = cap.read()
    if not success:
        print("Failed to launch the program")
        break

    # flipping the frame (mirror effect)
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # convert BGR to RGB for mediapipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):

            # label whether hand is left or right
            hand_label = results.multi_handedness[idx].classification[0].label

            # draw points of the hand
            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hand.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
                mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2)
            )

            # count the fingers
            fingers = count_fingers(hand_landmarks, hand_label)
            gestures = get_gestures(fingers)
            total_finger = sum(fingers)

            # get the position of wrist
            wrist = hand_landmarks.landmark[0]
            cx, cy = int(wrist.x * w), int(wrist.y * h)

            # get the gesture text
            cv2.putText(frame, f"{hand_label}:{gestures}",
                        (cx - 50, cy - 50),
                        cv2.FONT_HERSHEY_COMPLEX, 0.8,
                        (0, 255, 0), 2)

            # finger count
            cv2.putText(frame, f"fingers:{total_finger}",
                        (cx - 50, cy + 20),
                        cv2.FONT_HERSHEY_COMPLEX, 0.8,
                        (255, 255, 0), 2)

    # display instructions
    cv2.putText(frame, "press 'q' to quit", (10, 30),
                cv2.FONT_HERSHEY_COMPLEX, 0.7,
                (200, 200, 0), 2)

    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Program Ended")