import os
import cv2
import pdb
import configparser

import numpy as np
import os.path as osp
import onnxruntime as ort

class YOLOV8ONNX:
    def __init__(self,model_name, cfg_path):
        self.model_name = model_name
        self.cfg_path   = cfg_path
        self.parse_cfg()
        self.load_model()

    def parse_cfg(self):
        self.cf = configparser.ConfigParser()
        self.cf.read(self.cfg_path)
        self.device     = self.cf.get(self.model_name, "device")
        self.weightPath = self.cf.get(self.model_name, 'weightPath')
        self.imgsz      = self.cf.getint(self.model_name, 'img_size')
        self.conf       = self.cf.getfloat(self.model_name, 'conf_threshold')
        self.iou        = self.cf.getfloat(self.model_name, 'iou_threshold')
        self.classes    = [c.strip() for c in self.cf.get(self.model_name, "classes").split(",")]
        self.id2label   = dict(zip(range(len(self.classes)), self.classes))
        self.conf_lst   = [float(c.strip()) for c in self.cf.get(self.model_name, "conf_list").split(",")]
        self.visible_classes = [c.strip() for c in self.cf.get(self.model_name, "visible_classes").split(",")]

    def load_model(self):
        self.model      = ort.InferenceSession(self.weightPath)
        print(f'{self.model_name} v8onnx load success')
        self.input_name = self.model.get_inputs()[0].name
        input_data = np.random.random((1, 3, self.imgsz, self.imgsz)).astype(np.float32)
        output     = self.model.run(None, {self.input_name: input_data})
        print(f'{self.model_name} warmup finished')

    def preprocess(self, img):
        self.x_scale = img.shape[1] / self.imgsz
        self.y_scale = img.shape[0] / self.imgsz
        img = cv2.resize(img, (self.imgsz, self.imgsz))
        img = img / 255.
        img = img.transpose(2,0,1)
        img = np.expand_dims(img, 0).astype(np.float32)
        return img
    
    def nms(self, pred):
        conf = pred[..., 4] > self.conf 
        box = pred[conf == True]
        cls_conf = box[..., 5:]
        cls = [int(np.argmax(cls_conf[i])) for i in range(len(cls_conf))]
        total_cls = list(set(cls))
        output_box = []

        for clss in total_cls:
            cls_box = []
            for j in range(len(cls)):
                if cls[j] == clss:
                    box[j][5] = clss
                    cls_box.append(box[j][:6])
            cls_box = np.array(cls_box)
            box_conf = cls_box[..., 4]
            box_conf_sort = np.argsort(box_conf)
            max_conf_box = cls_box[box_conf_sort[len(box_conf) - 1]]
            output_box.append(max_conf_box)
            cls_box = np.delete(cls_box, 0, 0)
            while len(cls_box) > 0:
                max_conf_box = output_box[len(output_box) - 1]
                del_index = []
                for j in range(len(cls_box)):
                    current_box = cls_box[j]
                    inter_area = self.get_inter(max_conf_box, current_box)
                    iou = self.get_iou(max_conf_box, current_box, inter_area)
                    if iou > self.iou:
                        del_index.append(j)
                cls_box = np.delete(cls_box, del_index, 0)
                if len(cls_box) > 0:
                    output_box.append(cls_box[0])
                    cls_box = np.delete(cls_box, 0, 0)

        return output_box
    
    def get_iou(self, box1, box2, inter_area):
        """计算两个边界框的 IoU"""
        box1_area = box1[2] * box1[3]
        box2_area = box2[2] * box2[3]
        union = box1_area + box2_area - inter_area
        iou = inter_area / union
        return iou
    
    def get_inter(self, box1, box2):
        """计算两个边界框的交集面积"""
        box1_x1, box1_y1, box1_x2, box1_y2 = box1[0] - box1[2] / 2, box1[1] - box1[3] / 2, \
                                                box1[0] + box1[2] / 2, box1[1] + box1[3] / 2
        box2_x1, box2_y1, box2_x2, box2_y2 = box2[0] - box2[2] / 2, box2[1] - box1[3] / 2, \
                                                box2[0] + box2[2] / 2, box2[1] + box2[3] / 2
        if box1_x1 > box2_x2 or box1_x2 < box2_x1:
            return 0
        if box1_y1 > box2_y2 or box1_y2 < box2_y1:
            return 0
        x_list = [box1_x1, box1_x2, box2_x1, box2_x2]
        x_list = np.sort(x_list)
        x_inter = x_list[2] - x_list[1]
        y_list = [box1_y1, box1_y2, box2_y1, box2_y2]
        y_list = np.sort(y_list)
        y_inter = y_list[2] - y_list[1]
        inter = x_inter * y_inter
        return inter

    def reconstruct_ans(self,pred):
        '''filter according to each cate's conf
        '''
        pred_n = []
        for box in pred:
            box_conf = float(box[4])
            class_id = int(box[5])
            category = self.id2label[class_id]
        
            if self.id2label[class_id] not in self.visible_classes:
                continue
            # print(box)
            if box_conf >= self.conf_lst[class_id]:
                x1 = max(int((box[0] - box[2] / 2) * self.x_scale), 0)
                # print(x1)
                y1 = max(int((box[1] - box[3] / 2) * self.y_scale), 0)
                x2 = min(int((box[0] + box[2] / 2) * self.x_scale), 1280)
                # print(x2)
                y2 = min(int((box[1] + box[3] / 2) * self.y_scale), 1280)
                pred_n.append({
                    'bbox':[x1,y1,x2,y2],
                    'conf':box_conf,
                    'category':category
                })
            # print(pred_n)
            # print('ok')
            
        
        return pred_n

    def infer(self, img_src):
        img  = self.preprocess(img_src)
        pred = self.model.run(None, {self.input_name: img})[0]
        pred = np.squeeze(pred)
        pred = np.transpose(pred, (1, 0))
        pred_class = pred[..., 4:]
        pred_conf  = np.max(pred_class, axis=-1)
        pred       = np.insert(pred, 4, pred_conf, axis=-1)
        pred       = self.nms(pred)
        # print(pred)
        pred       = self.reconstruct_ans(pred)
        # self.draw(img_src, pred)
        return pred

    def draw(self, img, pred):
        """visualize"""
        img_copy = img.copy()
        if len(pred):
            for detect in pred:
                score = str(detect[-2])

                detect = [int((detect[0] - detect[2] / 2) * self.x_scale), int((detect[1] - detect[3] / 2) * self.y_scale),
                          int((detect[0] + detect[2] / 2) * self.x_scale), int((detect[1] + detect[3] / 2) * self.y_scale)]
                img_copy = cv2.rectangle(img_copy, (detect[0], detect[1]), (detect[2], detect[3]), (255, 0, 0), 2)
                cv2.putText(img_copy, score, (detect[0]+10, detect[1]+10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        cv2.imwrite('test_onnx.jpg', img_copy)
        return img_copy

# if __name__=="__main__":
#     model = YOLOV8ONNX(
#         model_name = 'sound_event_detection',
#         cfg_path   = '/modeConfig.ini'
#     )
#     img  = cv2.imread('test.jpg')
#     pred = model.infer(img)
#     print(pred)
    




        
