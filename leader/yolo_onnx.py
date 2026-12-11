"""A drop-in for the part of Ultralytics' YOLO API the obstacle projector uses, on OpenCV DNN with the same
YOLOv8n weights exported to ONNX (tools/get_detector.sh):

    model = YOLO("models/yolov8n.onnx"); model.names -> {id: name}
    for result in model.predict(rgb, conf=.., verbose=False, imgsz=416):
        for box in result.boxes: box.cls[0].item(), box.conf[0].item(), box.xyxy[0].cpu().numpy()

Pre-processing as Ultralytics does it: letterbox to imgsz x imgsz (grey 114, centred), RGB, /255; class-wise NMS
at IoU 0.7 (Ultralytics' default).
"""
import cv2
import numpy as np

COCO = ("person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign "
        "parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie "
        "suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard "
        "tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot "
        "hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard "
        "cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier "
        "toothbrush").split()


class _Arr(np.ndarray):
    """numpy array with the torch-style .cpu() / .numpy() the projector calls."""
    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def _a(x):
    return np.asarray(x, dtype=np.float32).view(_Arr)


class _Box:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = _a([xyxy]), _a([conf]), _a([cls])


class _Boxes(list):
    pass


class _Result:
    def __init__(self, boxes):
        self.boxes = _Boxes(boxes)


class YOLO:
    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(path)
        self.names = {i: n.replace("_", " ") for i, n in enumerate(COCO)}

    def predict(self, rgb, conf=0.25, verbose=False, imgsz=416, iou=0.7):
        h, w = rgb.shape[:2]; s = min(imgsz / h, imgsz / w)
        nh, nw = int(round(h * s)), int(round(w * s)); top, left = (imgsz - nh) // 2, (imgsz - nw) // 2
        img = np.full((imgsz, imgsz, 3), 114, np.uint8); img[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh))
        self.net.setInput(cv2.dnn.blobFromImage(img, 1 / 255.0, (imgsz, imgsz), swapRB=False))
        out = self.net.forward()[0].T                                   # N x (4 box + 80 classes)
        cls = out[:, 4:].argmax(1); score = out[np.arange(len(out)), 4 + cls]
        k = score >= conf
        if not k.any():
            return [_Result([])]
        cx, cy, bw, bh = out[k, :4].T; cls, score = cls[k], score[k]
        x1 = (cx - bw / 2 - left) / s; y1 = (cy - bh / 2 - top) / s; x2 = (cx + bw / 2 - left) / s; y2 = (cy + bh / 2 - top) / s
        x1, x2 = np.clip(x1, 0, w - 1), np.clip(x2, 0, w - 1); y1, y2 = np.clip(y1, 0, h - 1), np.clip(y2, 0, h - 1)
        boxes = []
        for c in np.unique(cls):                                        # class-wise NMS
            m = np.where(cls == c)[0]
            keep = cv2.dnn.NMSBoxes(np.c_[x1[m], y1[m], x2[m] - x1[m], y2[m] - y1[m]].tolist(), score[m].tolist(), conf, iou)
            for i in np.array(keep).flatten():
                j = m[i]; boxes.append(_Box((x1[j], y1[j], x2[j], y2[j]), score[j], c))
        boxes.sort(key=lambda b: -float(b.conf[0]))
        return [_Result(boxes)]
