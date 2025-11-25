from ultralytics import YOLO

# Load a model
model = YOLO('/suanfa-1/jzp/0002_dataset/0000_blade/EX_test_od/ultralytics-main/runs/detect/2cls9505v560epoch/weights/best.pt')

# Export the model
model.export(format='onnx',opset=12)