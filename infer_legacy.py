import cv2
import mediapipe as mp
import numpy as np
import math

# ---------------------- 1. 初始化配置 ----------------------
CAMERA_ID = 0
WINDOW_NAME = "Real-Time Number & Gesture Detection"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    model_complexity=1
)
mp_drawing = mp.solutions.drawing_utils


# ---------------------- 2. 工具函数（保持不变） ----------------------
def calculate_angle(point1, point2, point3):
    v1 = np.array([point1.x - point2.x, point1.y - point2.y])
    v2 = np.array([point3.x - point2.x, point3.y - point2.y])
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))

def is_finger_straight(finger_tip, finger_pip, finger_mcp, wrist):
    return calculate_angle(finger_tip, finger_pip, finger_mcp) > 140

def is_thumb_straight(thumb_tip, thumb_ip, thumb_mcp, wrist):
    return calculate_angle(thumb_tip, thumb_ip, thumb_mcp) > 110

def is_index_bent(index_tip, index_pip, index_dip):
    angle = calculate_angle(index_tip, index_pip, index_dip)
    return angle < 130 or index_tip.y > index_pip.y + 0.02

def calculate_distance(point1, point2):
    return math.sqrt((point1.x - point2.x) ** 2 + (point1.y - point2.y) ** 2)


# ---------------------- 3. 手势识别逻辑（关键调整） ----------------------
def recognize_gesture(landmarks):
    if len(landmarks) == 0:
        return "No Hand"

    # 获取关键点
    wrist = landmarks[0]
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]
    index_tip = landmarks[8]
    index_dip = landmarks[7]
    index_pip = landmarks[6]
    index_mcp = landmarks[5]
    middle_tip = landmarks[12]
    middle_pip = landmarks[10]
    middle_mcp = landmarks[9]
    ring_tip = landmarks[16]
    ring_pip = landmarks[14]
    ring_mcp = landmarks[13]
    pinky_tip = landmarks[20]
    pinky_pip = landmarks[18]
    pinky_mcp = landmarks[17]

    # 判断手指状态
    thumb_straight = is_thumb_straight(thumb_tip, thumb_ip, thumb_mcp, wrist)
    index_straight = is_finger_straight(index_tip, index_pip, index_mcp, wrist)
    middle_straight = is_finger_straight(middle_tip, middle_pip, middle_mcp, wrist)
    ring_straight = is_finger_straight(ring_tip, ring_pip, ring_mcp, wrist)
    pinky_straight = is_finger_straight(pinky_tip, pinky_pip, pinky_mcp, wrist)
    index_bent = is_index_bent(index_tip, index_pip, index_dip)

    # 新增：计算食指指尖到指根的距离（区分握拳/勾状）
    index_tip_to_mcp = calculate_distance(index_tip, index_mcp)
    thumb_index_distance = calculate_distance(thumb_tip, index_tip)

    # 调试信息（新增食指距离）
    print(
        f"拇指直:{thumb_straight}, 食指直:{index_straight}, 食指距指根:{index_tip_to_mcp:.3f}, 拇食距离:{thumb_index_distance:.3f}")


    # ---------------------- 调整1：细化点赞条件（食指必须握拳） ----------------------
    if (thumb_straight and
        not index_straight and
        not middle_straight and
        not ring_straight and
        not pinky_straight and
        thumb_index_distance > 0.1 and
        index_tip_to_mcp < 0.08):  # 食指握拳（指尖靠近指根）
        return "good"


    # 数字判断逻辑
    fingers_straight = [index_straight, middle_straight, ring_straight, pinky_straight]
    straight_count = sum(fingers_straight)


    # ---------------------- 调整2：细化数字9条件（拇指伸直+食指勾状） ----------------------
    if (not index_straight and index_bent and
        not middle_straight and
        not ring_straight and
        not pinky_straight and
        thumb_straight and  # 你的9手势拇指是伸直的
        index_tip_to_mcp > 0.08):  # 食指是勾状（指尖不靠近指根）
        return 9


    # 其他数字判断（保持不变）
    if straight_count == 0 and not thumb_straight:
        return 0
    if straight_count == 1 and index_straight and not thumb_straight:
        return 1
    if straight_count == 2 and index_straight and middle_straight and not thumb_straight:
        return 2
    if straight_count == 3 and index_straight and middle_straight and ring_straight and not thumb_straight:
        return 3
    if straight_count == 4 and not thumb_straight:
        return 4
    if straight_count == 4 and thumb_straight:
        return 5
    if thumb_straight and pinky_straight and straight_count == 1 and pinky_straight:
        return 6
    if thumb_straight and index_straight and middle_straight and straight_count == 2:
        return 7
    if thumb_straight and index_straight and middle_straight and ring_straight and straight_count == 3:
        return 8

    return "Unknown"


# ---------------------- 4. 主函数（保持不变） ----------------------
def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("启动数字手势检测... 按'q'退出")
    print("数字9手势：拇指伸直+食指勾状+其他三指弯曲")
    print("点赞手势：拇指伸直+其他四指握拳")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("从摄像头读取帧失败。")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = hands.process(rgb_frame)
        rgb_frame.flags.writeable = True

        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0]
            result = recognize_gesture(landmarks.landmark)

            mp_drawing.draw_landmarks(
                frame,
                landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=4),
                mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2)
            )

            color = (0, 255, 0) if result != "Unknown" else (0, 0, 255)
            cv2.putText(
                frame,
                f"Detected: {result}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                color,
                3,
                cv2.LINE_AA
            )

            if result == "good":
                cv2.putText(
                    frame,
                    "Thumbs Up!",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )
        else:
            cv2.putText(
                frame,
                "No Hand Detected",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 0, 255),
                3,
                cv2.LINE_AA
            )

        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
