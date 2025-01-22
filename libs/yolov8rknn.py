import os
import cv2
import numpy as np
import configparser
from rknnlite.api import RKNNLite

class YOLOV8RKNN():
    def __init__(self, model_name, cfg_path):
        self.model_name = model_name
        self.cfg_path = cfg_path
        self.parse_cfg()
        self.load_model()
        self.warm_up()
        print(f'{model_name} v8 load success')

    def parse_cfg(self):
        self.cf = configparser.ConfigParser()
        self.cf.read(self.cfg_path)
        # 读取配置文件中的参数
        self.device = self.cf.get(self.model_name, "device")
        self.weightPath = self.cf.get(self.model_name, 'weightPath')
        self.imgsz = self.cf.getint(self.model_name, 'img_size')
        self.conf = self.cf.getfloat(self.model_name, 'conf_threshold')
        self.iou = self.cf.getfloat(self.model_name, 'iou_threshold')
        self.classes = [c.strip() for c in self.cf.get(self.model_name, "classes").split(",")]
        self.id2label = dict(zip(range(len(self.classes)), self.classes))
        self.visible_classes = [c.strip() for c in self.cf.get(self.model_name, "visible_classes").split(",")]

    def load_model(self):
        """加载RKNN模型"""
        self.rknn_lite = RKNNLite()
        print('--> Load RKNN model')
        ret = self.rknn_lite.load_rknn(self.weightPath)
        if ret != 0:
            print('Load RKNN model failed')
            exit(ret)
        print('done')
        self.rknn_lite.init_runtime()
        print('--> RKNN model initialized.')

    def warm_up(self):
        """模型预热"""
        # 生成一个全零的输入图像用于预热
        img = np.zeros((1, 3, self.imgsz, self.imgsz), dtype=np.float32)
        self.rknn_lite.inference([img])

    def preprocess(self, img):
        """图像预处理，调整大小并进行填充"""
        pad_color = (0, 0, 0)
        img_resized = self.letter_box(im=img.copy(), new_shape=(self.imgsz, self.imgsz), pad_color=pad_color)
        return np.expand_dims(img_resized, axis=0)

    def letter_box(self, im, new_shape, pad_color=(0, 0, 0), info_need=False):
        shape = im.shape[:2]
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        dw /= 2
        dh /= 2

        if shape[::-1] != new_unpad:
            im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color)

        if info_need:
            return im, r, (dw, dh)
        return im

    def infer(self, img):
        """进行推理"""
        input_data = self.preprocess(img)
        outputs = self.rknn_lite.inference([input_data])
        boxes, classes, scores = self.post_process(outputs)
        return self.format_res(boxes, classes, scores)

    def post_process(self, outputs):
        """后处理，提取出有效的检测框"""
        boxes, scores, classes_conf = [], [], []
        defualt_branch = 3
        pair_per_branch = len(outputs) // defualt_branch
        for i in range(defualt_branch):
            boxes.append(self.box_process(outputs[pair_per_branch * i]))
            classes_conf.append(outputs[pair_per_branch * i + 1])
            scores.append(np.ones_like(outputs[pair_per_branch * i + 1][:, :1, :, :], dtype=np.float32))

        def sp_flatten(_in):
            ch = _in.shape[1]
            _in = _in.transpose(0, 2, 3, 1)
            return _in.reshape(-1, ch)

        boxes = [sp_flatten(_v) for _v in boxes]
        classes_conf = [sp_flatten(_v) for _v in classes_conf]
        scores = [sp_flatten(_v) for _v in scores]

        boxes = np.concatenate(boxes)
        classes_conf = np.concatenate(classes_conf)
        scores = np.concatenate(scores)

        boxes, classes, scores = self.filter_boxes(boxes, scores, classes_conf)
        nboxes, nclasses, nscores = [], [], []
        for c in set(classes):
            inds = np.where(classes == c)
            b = boxes[inds]
            c = classes[inds]
            s = scores[inds]
            keep = self.nms_boxes(b, s)

            if len(keep) != 0:
                nboxes.append(b[keep])
                nclasses.append(c[keep])
                nscores.append(s[keep])

        if not nclasses and not nscores:
            return None, None, None

        boxes = np.concatenate(nboxes)
        classes = np.concatenate(nclasses)
        scores = np.concatenate(nscores)
        return boxes, classes, scores

    def filter_boxes(self, boxes, box_confidences, box_class_probs):
        """过滤掉低置信度的框"""
        box_confidences      = box_confidences.reshape(-1)
        candidate, class_num = box_class_probs.shape
        class_max_score = np.max(box_class_probs, axis=-1)
        classes = np.argmax(box_class_probs, axis=-1)
        _class_pos = np.where(class_max_score * box_confidences >= self.conf)
        scores = (class_max_score * box_confidences)[_class_pos]
        boxes = boxes[_class_pos]
        classes = classes[_class_pos]
        return boxes, classes, scores

    def nms_boxes(self, boxes, scores):
        """非极大值抑制"""
        x = boxes[:, 0]
        y = boxes[:, 1]
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]
        areas = w * h
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x[i], x[order[1:]])
            yy1 = np.maximum(y[i], y[order[1:]])
            xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
            yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])
            w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
            h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
            inter = w1 * h1
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= self.iou)[0]
            order = order[inds + 1]
        keep = np.array(keep)
        return keep

    def format_res(self, boxes, classes, scores):
        """格式化结果"""
        result = []
        for box, cls, score in zip(boxes, classes, scores):
            result.append({
                'box': box.tolist(),
                'class': self.id2label[cls],
                'score': score.tolist()
            })
        return result


