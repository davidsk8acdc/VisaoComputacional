import cv2
import mediapipe as mp
import math

# Inicializa MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7)

tip_ids = [4, 8, 12, 16, 20]  # Pontas dos dedos

# Função para contar dedos
def count_fingers(hand_landmarks):
    fingers = []
    # Polegar
    fingers.append(1 if hand_landmarks.landmark[tip_ids[0]].x < hand_landmarks.landmark[tip_ids[0]-1].x else 0)
    # Outros dedos
    for id in range(1, 5):
        fingers.append(1 if hand_landmarks.landmark[tip_ids[id]].y < hand_landmarks.landmark[tip_ids[id]-2].y else 0)
    return sum(fingers)

# Objeto inicial (quadrado)
obj_center = [320, 240]
obj_size = 100
holding = False
can_resize = False

# Webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    left_fingers = 0

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, hand_handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = hand_handedness.classification[0].label  # "Left" ou "Right"
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            h, w, _ = frame.shape
            fingers_count = count_fingers(hand_landmarks)

            if label == "Left":
                left_fingers = fingers_count
                # Se indicador levantado (1 dedo) → move objeto
                if fingers_count == 1:
                    obj_center[0] = int(hand_landmarks.landmark[8].x * w)
                    obj_center[1] = int(hand_landmarks.landmark[8].y * h)
                    holding = True
                elif fingers_count == 0:
                    holding = False
                # Se todos os dedos levantados → permite redimensionar
                can_resize = fingers_count == 5

            elif label == "Right" and can_resize:
                # Redimensiona o objeto usando distância polegar ↔ indicador
                x1 = hand_landmarks.landmark[4].x * w
                y1 = hand_landmarks.landmark[4].y * h
                x2 = hand_landmarks.landmark[8].x * w
                y2 = hand_landmarks.landmark[8].y * h
                dist = math.hypot(x2 - x1, y2 - y1)
                obj_size = int(dist * 2)

    # Desenha o objeto
    top_left = (obj_center[0] - obj_size // 2, obj_center[1] - obj_size // 2)
    bottom_right = (obj_center[0] + obj_size // 2, obj_center[1] + obj_size // 2)
    cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 3)

    # Mostra contagem da mão esquerda
    cv2.putText(frame, f"Esquerda dedos: {left_fingers}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("Manipulação com 2 mãos", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
