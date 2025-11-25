from ultralytics import YOLO
model = YOLO("/home/suanfa-3/jzp/0001_develop/000_blade/yolov8_multi_type/ultralytics-rk3399/1018.pt")
img_path = '/home/suanfa-3/jzp/0001_develop/000_blade/广西国华望海岭/data1104-fig/2025_11_02/2025_11_02_22_51_55.jpg'
results = model(task='detect', mode='predict', source=img_path,line_width=3, show=True, save=True, device='cpu')

'''
/suanfa-1/jzp/0002_dataset/0000_blade/EX_OB/ultralytics-rk3399/ultralytics/engine/model.py
164行指定一下输入的尺寸，以及输出的文件名和位置
'''