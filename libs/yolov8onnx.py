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
        self.img_shape = img.shape[:2]
        self.x_scale = img.shape[1] / self.imgsz
        self.y_scale = img.shape[0] / self.imgsz
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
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
        box2_x1, box2_y1, box2_x2, box2_y2 = box2[0] - box2[2] / 2, box2[1] - box2[3] / 2, \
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
            if box_conf >= self.conf_lst[class_id]:
                x1 = max(int((box[0] - box[2] / 2) * self.x_scale), 0)
                y1 = max(int((box[1] - box[3] / 2) * self.y_scale), 0)
                x2 = min(int((box[0] + box[2] / 2) * self.x_scale), self.img_shape[1])
                y2 = min(int((box[1] + box[3] / 2) * self.y_scale), self.img_shape[0])
                w = x2 - x1
                h = y2 - y1
                if x1 < 0 or y1 < 0 or w <= 0 or h <= 0:
                    continue

                pred_n.append({
                    'bbox': [x1, y1, x2, y2],
                    'conf': box_conf,
                    'category': category
                })
        #     elif box_conf >= self.conf_lst[4]:
        #         '''报召回。任何框的综合置信度大于等于0.2则至少保留为low'''
        #         if category not in ['sed_high', 'sed_qtj', 'sed_404', 'sed_sd']:
        #             continue
        #         x1 = max(int((box[0] - box[2] / 2) * self.x_scale), 0)
        #         y1 = max(int((box[1] - box[3] / 2) * self.y_scale), 0)
        #         x2 = min(int((box[0] + box[2] / 2) * self.x_scale), self.img_shape[1])
        #         y2 = min(int((box[1] + box[3] / 2) * self.y_scale), self.img_shape[0])
        #         w = x2 - x1
        #         h = y2 - y1
        #         if x1 < 0 or y1 < 0 or w <= 0 or h <= 0:
        #             continue

        #         pred_n.append({
        #             'bbox': [x1, y1, x2, y2],
        #             'conf': box_conf,
        #             'category': 'sed_low'
        #         })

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

def draw_results(image, results, class_names):
    """
    在图片上绘制检测结果。
    """
    for box in results:
        xmin, ymin, xmax, ymax = int(box['bbox'][0]), int(box['bbox'][1]), int(box['bbox'][2]), int(box['bbox'][3])
        category = box['category']
        score = box['conf']
        
        cv2.rectangle(image, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        
        label = f'{category}: {score:.2f}'
        cv2.putText(image, label, (xmin, ymin + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
    return image



if __name__=="__main__":
    model = YOLOV8ONNX(
        model_name = 'sound_event_detection',
        cfg_path   = './modelConfig.ini'
    )
    data_path = '../test/src_imgs'
    dst_path  = '../test/onxx_infer'
    os.makedirs(dst_path, exist_ok=True)
    if osp.isdir(data_path):
        for img_name in os.listdir(data_path):
            img_path = osp.join(data_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Failed to read image from {img_path}")
                continue
            pred = model.infer(img)
            print(pred)
            # 绘制结果
            output_image = draw_results(img.copy(), pred, model.classes)
            # 保存结果图片
            cv2.imwrite(osp.join(dst_path, img_name), output_image)
            print(f"Detection result saved to {dst_path}")
            # 释放资源

    else:
        img  = cv2.imread(data_path)
        if img is None:
            print(f"Failed to read image from {data_path}")
            exit()
        pred = model.infer(img)
        print(pred)
        # 绘制结果
        output_image = draw_results(img.copy(), pred, model.classes)
        # 保存结果图片
        cv2.imwrite(osp.join(dst_path, img_name), output_image)
        print(f"Detection result saved to {dst_path}")


    




        
