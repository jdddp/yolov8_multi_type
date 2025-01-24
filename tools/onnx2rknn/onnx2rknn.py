import os
import urllib
import traceback
import time
import sys
import numpy as np
import cv2
from rknn.api import RKNN
from math import exp
import pdb

ONNX_MODEL = './20250113_rknn.onnx'
RKNN_MODEL = './rknn_models/20250113_rknn.rknn'

# ONNX_MODEL = './best.onnx'
# RKNN_MODEL = './best.rknn'

DATASET = './dataset.txt'

QUANTIZE_ON = False

CLASSES = ['sed_low', 'sed_high','sed_special', 'sed_random']


meshgrid = []

class_num = len(CLASSES)
headNum = 3
strides = [8, 16, 32]
mapSize = [[80, 80], [40, 40], [20, 20]]
nmsThresh = 0.6
objectThresh = 0.6

input_imgH = 640
input_imgW = 640

def exp(x):
    return np.exp(x)

class DetectBox:
    def __init__(self, cls_index, cls_max, xmin, ymin, xmax, ymax):
        self.cls_index = cls_index
        self.cls_max = cls_max
        self.xmin = xmin
        self.ymin = ymin
        self.xmax = xmax
        self.ymax = ymax

    def area(self):
        return (self.xmax - self.xmin) * (self.ymax - self.ymin)

    def iou(self, other):
        # 计算与另一个框的IoU
        xi1 = max(self.xmin, other.xmin)
        yi1 = max(self.ymin, other.ymin)
        xi2 = min(self.xmax, other.xmax)
        yi2 = min(self.ymax, other.ymax)

        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        return inter_area / (self.area() + other.area() - inter_area)

def GenerateMeshgrid():
    for index in range(headNum):
        for i in range(mapSize[index][0]):
            for j in range(mapSize[index][1]):
                meshgrid.append(j + 0.5)
                meshgrid.append(i + 0.5)



def nms(detect_result, iou_threshold=0.5):
    """
    对检测结果应用 NMS（非极大值抑制），按类别分别进行处理。
    """
    if not detect_result:
        return []

    # 按类别分组
    class_boxes = {}
    for box in detect_result:
        if box.cls_index not in class_boxes:
            class_boxes[box.cls_index] = []
        class_boxes[box.cls_index].append(box)

    final_boxes = []
    for cls_index, boxes in class_boxes.items():
        # 按置信度排序
        boxes = sorted(boxes, key=lambda box: box.cls_max, reverse=True)
        selected_boxes = []

        while boxes:
            # 选择置信度最高的框
            best_box = boxes.pop(0)
            selected_boxes.append(best_box)

            # 删除与当前框IoU大于阈值的框
            boxes = [box for box in boxes if best_box.iou(box) < iou_threshold]

        final_boxes.extend(selected_boxes)

    return final_boxes


def sigmoid(x):
    return 1 / (1 + exp(-x))

def softmax_normalize(data, num_classes, index, h, w, map_size):
    """
    对 DFL (Distribution Focal Loss) 的数据进行 softmax 归一化，并计算加权值
    """
    softmax_sum = 0
    normalized_values = []
    for df in range(16):  # 16个分布值
        val = exp(data[(index * 16 + df) * map_size[0] * map_size[1] + h * map_size[1] + w])
        softmax_sum += val
        normalized_values.append(val)
    normalized_values = [val / softmax_sum for val in normalized_values]

    loc_val = sum(df * val for df, val in enumerate(normalized_values))
    return loc_val

def postprocess(out, img_h, img_w):
    print('postprocess ... ')

    print('Postprocessing ...')
    detect_result = []

    output = [out[i].reshape(-1) for i in range(len(out))]

    scale_h = img_h / input_imgH
    scale_w = img_w / input_imgW

    for index in range(headNum):
        cls_data = output[index * 2]
        reg_data = output[index * 2 + 1]

        for h in range(mapSize[index][0]):
            for w in range(mapSize[index][1]):
                # 分类分数解析
                if class_num == 1:
                    cls_max = sigmoid(cls_data[h * mapSize[index][1] + w])
                    cls_index = 0
                else:
                    cls_vals = [
                        cls_data[cl * mapSize[index][0] * mapSize[index][1] + h * mapSize[index][1] + w]
                        for cl in range(class_num)
                    ]
                    cls_index = np.argmax(cls_vals)
                    cls_max = sigmoid(cls_vals[cls_index])

                # if cls_max > objectThresh:
                #     # 回归框解析
                #     reg_dfl = [
                #         softmax_normalize(reg_data, 4, lc, h, w, mapSize[index])
                #         for lc in range(4)
                #     ]

                #     grid_index = (h * mapSize[index][1] + w) * 2
                #     x1 = (meshgrid[grid_index] - reg_dfl[0]) * strides[index]
                #     y1 = (meshgrid[grid_index + 1] - reg_dfl[1]) * strides[index]
                #     x2 = (meshgrid[grid_index] + reg_dfl[2]) * strides[index]
                #     y2 = (meshgrid[grid_index + 1] + reg_dfl[3]) * strides[index]

                #     # 缩放到原始图像坐标
                #     xmin = max(0, min(img_w, x1 * scale_w))
                #     ymin = max(0, min(img_h, y1 * scale_h))
                #     xmax = max(0, min(img_w, x2 * scale_w))
                #     ymax = max(0, min(img_h, y2 * scale_h))

                #     box = DetectBox(cls_index, cls_max, xmin, ymin, xmax, ymax)
                #     print(box)
                #     detect_result.append(box)
                if cls_max > objectThresh:
                    # 回归框解析
                    reg_dfl = [
                        softmax_normalize(reg_data, 4, lc, h, w, mapSize[index])
                        for lc in range(4)
                    ]

                    # 网格位置偏移量
                    grid_x = w + 0.5  # 计算网格的x坐标
                    grid_y = h + 0.5  # 计算网格的y坐标

                    # 使用回归值来调整框的位置
                    x1 = (grid_x - reg_dfl[0]) * strides[index]
                    y1 = (grid_y - reg_dfl[1]) * strides[index]
                    x2 = (grid_x + reg_dfl[2]) * strides[index]
                    y2 = (grid_y + reg_dfl[3]) * strides[index]

                    # 缩放到原始图像坐标
                    xmin = max(0, min(img_w, x1 * scale_w))
                    ymin = max(0, min(img_h, y1 * scale_h))
                    xmax = max(0, min(img_w, x2 * scale_w))
                    ymax = max(0, min(img_h, y2 * scale_h))

                    box = DetectBox(cls_index, cls_max, xmin, ymin, xmax, ymax)
                    detect_result.append(box)

    print(f'Detected {len(detect_result)} objects.')
    final_result = nms(detect_result, iou_threshold=nmsThresh)
    print(f'After NMS, {len(final_result)} objects remaining.')
    return final_result

def export_rknn_inference(img):
    # Create RKNN object
    rknn = RKNN(verbose=False)

    # pre-process config
    print('--> Config model')
    rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], quantized_algorithm='normal', quantized_method='channel', target_platform='rk3588')
    print('done')

    # Load ONNX model
    print('--> Loading model')
    ret = rknn.load_onnx(model=ONNX_MODEL, outputs=['cls1', 'reg1', 'cls2', 'reg2', 'cls3', 'reg3'])
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # Build model
    print('--> Building model')
    ret = rknn.build(do_quantization=QUANTIZE_ON, dataset=DATASET, rknn_batch_size=1)
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # Export RKNN model
    print('--> Export rknn model')
    ret = rknn.export_rknn(RKNN_MODEL)
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    # Init runtime environment
    print('--> Init runtime environment')
    ret = rknn.init_runtime()
    # ret = rknn.init_runtime(target='rk3566')
    if ret != 0:
        print('Init runtime environment failed!')
        exit(ret)
    print('done')

    # Inference
    print('--> Running model')
    outputs = rknn.inference(inputs=[img])
    rknn.release()
    print('done')

    return outputs


if __name__ == '__main__':
    print('This is main ...')
    GenerateMeshgrid()

    img_path = '/suanfa-1/jzp/0002_dataset/0000_blade/EX_OB/onnx2rknn/test.jpg'
    orig_img = cv2.imread(img_path)
    img_h, img_w = orig_img.shape[:2]
    
    
    origimg = cv2.resize(orig_img, (input_imgW, input_imgH), interpolation=cv2.INTER_LINEAR)
    origimg = cv2.cvtColor(origimg, cv2.COLOR_BGR2RGB)
    origimg = origimg
    img = np.expand_dims(origimg, 0)

    outputs = export_rknn_inference(img)

    out = []
    for i in range(len(outputs)):
        out.append(outputs[i])

    predbox = postprocess(out, img_h, img_w)

    print(len(predbox))

    for i in range(len(predbox)):
        xmin = int(predbox[i].xmin)
        ymin = int(predbox[i].ymin)
        xmax = int(predbox[i].xmax)
        ymax = int(predbox[i].ymax)
        classId = predbox[i].cls_index
        score = predbox[i].cls_max
        print([xmin,ymin,xmax,ymax])
        print(score)
        cv2.rectangle(orig_img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        ptext = (xmin, ymin+20)
        # title = CLASSES[classId] + ":%.2f" % (score)
        title = ":%.2f" % (score)

        cv2.putText(orig_img, title, ptext,  cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    cv2.imwrite('./test_rknn.jpg', orig_img)
    # cv2.imshow("test", origimg)
    # cv2.waitKey(0)