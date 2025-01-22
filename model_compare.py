import os
import json
import cv2
import librosa
# import copy

import numpy as np
import os.path as osp
import soundfile as sf

from libs.yolov8onnx import YOLOV8ONNX
from libs.yolov8rknn import YOLOV8RKNN

class compareModel:
    def __init__(self, cfg_path):
        self.model_name_onnx = 'onnx'
        self.model_name_rknn = 'rknn'
        self.cfg_path = cfg_path

    def load_onnx(self):
        self.onnx_model = YOLOV8ONNX(self.model_name_onnx, self.cfg_path)
    
    def load_rknn(self):
        self.rknn_model = YOLOV8RKNN(self.model_name_rknn, self.cfg_path)

    def infer_img(self, img):
        # img_path='./test/test.jpg'
        if isinstance(img, str):
            img_ndarray = cv2.imread(img)
        else:
            img_ndarray = img.copy()
        # img_array_rgb = cv2.cvtColor(img_ndarray, cv2.COLOR_BGR2RGB)
        result_onnx = self.onnx_model.infer(img_ndarray)
        result_rknn = self.rknn_model.infer(img_ndarray)
        print('==================onnx=================')
        print(result_onnx)
        print('==================rknn=================')
        print(result_rknn)


if __name__=="__main__":
    cfg_path = './configs/modelConfig.ini'
    cm_model = compareModel(cfg_path)