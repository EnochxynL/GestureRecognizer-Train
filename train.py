# @Time    : 2025-06-25
# @Author  : yeyupiaoling
import os
import shutil

from mediapipe_model_maker import gesture_recognizer

# 数据集路径
dataset_path = "dataset/images"

# 获取标签， 4个手势标签，其中一个是手势为None
labels = []
for i in os.listdir(dataset_path):
    if os.path.isdir(os.path.join(dataset_path, i)):
        labels.append(i)
print(f"标签列表：{labels}")

# 读取数据，并进行预处理，使用MediaPipe Hands给数据检测手部关键点
data = gesture_recognizer.Dataset.from_folder(
    dirname=dataset_path,
    hparams=gesture_recognizer.HandDataPreprocessingParams()
)
# 80% 用于训练，10% 用于验证，10% 用于测试
train_data, rest_data = data.split(0.8)
validation_data, test_data = rest_data.split(0.5)

# 设置训练参数
hparams = gesture_recognizer.HParams(learning_rate=0.001,
                                     batch_size=2,
                                     epochs=10,
                                     shuffle=True,
                                     export_dir="exported_model")
options = gesture_recognizer.GestureRecognizerOptions(hparams=hparams)
# 开始训练
model = gesture_recognizer.GestureRecognizer.create(
    train_data=train_data,
    validation_data=validation_data,
    options=options
)

# 开始评估
loss, acc = model.evaluate(test_data, batch_size=1)
print(f"\n\nTest loss:{loss}, Test accuracy:{acc}")

# 导出模型
model.export_model(model_name="custom_gesture_recognizer.task")
shutil.copyfile("exported_model/custom_gesture_recognizer.task", "models/custom_gesture_recognizer.task")
