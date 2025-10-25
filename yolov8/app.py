import os
import time
import torch
import torch.nn as nn
import torch.onnx
from sklearn.metrics import confusion_matrix, precision_num, recall_num, f1_num, accuracy_num
from ultralytics import YOLO
from collections import Counter

# ----------------------------
# 1. Dummy PyTorch model (ONNX Export) – not used later
# ----------------------------
class DummyModel(nn.Module):
    def __init__(self):
        super(DummyModel, self).__init__()
        self.fc = nn.Linear(10, 2)  # 2 classes: cat/dog

    def forward(self, x):
        return self.fc(x)

# Export dummy model to ONNX
model = DummyModel()
dummy_input = torch.randn(1, 10)
onnx_path = "dummy_model.onnx"
torch.onnx.export(model, dummy_input, onnx_path, input_names=['input'], output_names=['output'])

# ----------------------------
# 2. Load YOLO classification model (pretrained ImageNet)
# ----------------------------
yolo_model = YOLO("yolov8n-cls.pt")

CAT_CLASSES = [281, 282, 283, 284, 285]  
DOG_CLASSES = [151, 152, 153, 154, 155]

def map_pred(pred_class):
    if pred_class in CAT_CLASSES:
        return 0  # Cat
    elif pred_class in DOG_CLASSES:
        return 1  # Dog
    else:
        return -1  # Unknown

def run_inference_yolo(img_path):
    results = yolo_model(img_path)
    pred_class = int(results[0].probs.top1)
    return map_pred(pred_class)

dataset_folder = "dataset"
y_actual = []
y_pred = []

label_mapping = {"cats": 0, "dogs": 1}

for label_name, label_id in label_mapping.items():
    folder = os.path.join(dataset_folder, label_name)
    if not os.path.exists(folder):
        continue
    for img_file in os.listdir(folder):
        img_path = os.path.join(folder, img_file)
        pred = run_inference_yolo(img_path)
        y_actual.append(label_id)
        y_pred.append(pred)

actual_counts = Counter(y_actual)
pred_counts = Counter(y_pred)

print("===================================================================")
print(f"Actual Labels:    {y_actual}")
print(f"Predicted Labels: {y_pred}")
print("----------------------------------------------------")
print(f"Actual Cats : {actual_counts[0]},Actual Dogs: {actual_counts[1]}")
print(f"Predicted Cats: {pred_counts[0]},Predicted Dogs: {pred_counts[1]},Predicted Unknown: {pred_counts[-1]}")
print("---------------------------------------------------------------------------")
print(f"Total Actual: {len(y_actual)}")
print(f"Total Prediction: {len(y_pred)}")
