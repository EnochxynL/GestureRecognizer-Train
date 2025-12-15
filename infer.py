# @Time    : 2025-06-25
# @Author  : yeyupiaoling
import cv2
import mediapipe as mp

from utils import draw_landmarks_and_connections, draw_gesture_info, HAND_CONNECTIONS

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# 使用图片推理还是视频推理
mode = "video"
# 选择手势分类模型，官方提供的models/gesture_recognizer.task
# 自定训练好的模型：models/custom_gesture_recognizer.task
model_asset_path = 'models/custom_gesture_recognizer.task'
# 视频文件路径或者摄像头ID
video_path_or_id = 0
# 是否显示结果图片或者视频
show_image_or_video = True

if mode == "video":
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头或者视频！")
    
    # 获取视频帧率（如果是摄像头，使用默认值）
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30  # 摄像头默认30fps
    frame_count = 0  # 用于计算时间戳

    options = GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=model_asset_path),
        num_hands=2,
        running_mode=VisionRunningMode.VIDEO)
    with GestureRecognizer.create_from_options(options) as recognizer:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # 创建MediaPipe图像副本用于显示
            display_frame = frame.copy()

            # 计算时间戳（毫秒）
            timestamp_ms = int(frame_count * (1000 / fps))
            frame_count += 1

            # 读取视频帧
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            result = recognizer.recognize_for_video(mp_image, timestamp_ms)

            # 绘制每只手的关键点和连线
            if result.hand_landmarks:
                for i, hand_landmarks in enumerate(result.hand_landmarks):
                    # 绘制关键点和连线
                    draw_landmarks_and_connections(display_frame, hand_landmarks, HAND_CONNECTIONS)
                    # 绘制手势信息
                    draw_gesture_info(display_frame, result.gestures, i)

            # 显示图像
            if show_image_or_video:
                cv2.imshow("Gesture Recognition", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # 打印识别结果
            for i in range(len(result.gestures)):
                print(f"第{i + 1}个手势：{result.gestures[i][0].category_name}，置信度：{result.gestures[i][0].score:.1%}")

    cap.release()
    cv2.destroyAllWindows()
else:
    # 创建一个手势识别器实例，并设置模式为：IMAGE
    options = GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=model_asset_path),
        num_hands=2,
        running_mode=VisionRunningMode.IMAGE)
    with GestureRecognizer.create_from_options(options) as recognizer:
        # 读取图片
        mp_image = mp.Image.create_from_file('test2.jpg')
        result = recognizer.recognize(mp_image)

        # 读取原图用于绘制
        image = cv2.imread('test2.jpg')

        # 绘制每只手的关键点和连线
        if result.hand_landmarks:
            for i, hand_landmarks in enumerate(result.hand_landmarks):
                # 绘制关键点和连线
                draw_landmarks_and_connections(image, hand_landmarks, HAND_CONNECTIONS)
                # 绘制手势信息
                draw_gesture_info(image, result.gestures, i)

        # 显示或保存图像
        if show_image_or_video:
            cv2.imshow("Gesture Recognition", image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        # 保存结果图像
        cv2.imwrite('result_with_landmarks.jpg', image)
        print("结果图像已保存为 result_with_landmarks.jpg")

        # 打印识别结果
        for i in range(len(result.gestures)):
            print(f"第{i + 1}个手势：{result.gestures[i][0].category_name}，置信度：{result.gestures[i][0].score:.1%}")
