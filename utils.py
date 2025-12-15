# @Time    : 2025-06-25
# @Author  : yeyupiaoling
import cv2

# 定义手部关键点连接关系
HAND_CONNECTIONS = [
    # 拇指
    (0, 1), (1, 2), (2, 3), (3, 4),
    # 食指
    (0, 5), (5, 6), (6, 7), (7, 8),
    # 中指
    (0, 9), (9, 10), (10, 11), (11, 12),
    # 无名指
    (0, 13), (13, 14), (14, 15), (15, 16),
    # 小拇指
    (0, 17), (17, 18), (18, 19), (19, 20),
    # 手掌连接
    (5, 9), (9, 13), (13, 17)
]


def draw_landmarks_and_connections(image, landmarks, connections, color=(0, 255, 0), thickness=2):
    """在图像上绘制关键点和连线"""
    h, w, _ = image.shape

    # 绘制连线
    for connection in connections:
        start_idx, end_idx = connection
        start_point = landmarks[start_idx]
        end_point = landmarks[end_idx]

        start_x = int(start_point.x * w)
        start_y = int(start_point.y * h)
        end_x = int(end_point.x * w)
        end_y = int(end_point.y * h)

        cv2.line(image, (start_x, start_y), (end_x, end_y), color, thickness)

    # 绘制关键点
    for landmark in landmarks:
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        cv2.circle(image, (x, y), 5, (0, 0, 255), -1)


def draw_gesture_info(image, gestures, hand_idx):
    """在图像左上角绘制手势信息"""
    if gestures and len(gestures) > hand_idx:
        gesture = gestures[hand_idx][0]
        text = f"Hand {hand_idx + 1}: {gesture.category_name} ({gesture.score:.1%})"

        # 设置文本属性
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        color = (255, 255, 255)
        thickness = 2

        # 获取文本大小
        (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)

        # 绘制背景矩形
        y_offset = 30 + hand_idx * 40
        cv2.rectangle(image, (10, y_offset - text_height - 10),
                      (20 + text_width, y_offset + 10), (0, 0, 0), -1)

        # 绘制文本
        cv2.putText(image, text, (15, y_offset), font, font_scale, color, thickness)
