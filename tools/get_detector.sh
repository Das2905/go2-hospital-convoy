#!/bin/sh
# YOLOv8n (COCO) for the leader's obstacle projector (leader/yolo_obstacle_projector_node.py): the stock weights
# (yolov8n.pt), exported to ONNX at inference size 416 so OpenCV DNN runs
# them (leader/yolo_onnx.py; no PyTorch in the ROS environment). The weights are Ultralytics' (AGPL-3.0) and are not
# part of this repository: this script downloads and converts them into models/ (git-ignored) in a throwaway venv.
set -e
cd "$(dirname "$0")/.."
mkdir -p models
[ -f models/yolov8n.onnx ] && { echo "models/yolov8n.onnx is there"; exit 0; }
python3 -m venv out/yolo_venv
out/yolo_venv/bin/pip install -q ultralytics onnx
cd models && ../out/yolo_venv/bin/yolo export model=yolov8n.pt format=onnx imgsz=416 opset=12 simplify=False
echo "models/yolov8n.onnx ready"
