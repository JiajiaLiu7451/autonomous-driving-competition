# VLA 离线模型权重目录（封存评测随包提供）

本目录存放竞赛封存复测所需的全部本地轻量化 ONNX 权重（总计约 44.6 MB，全程零外部网络依赖）：

- `ocr/`（约 31.75 MB）：
  - `PP-OCRv6_det_small.onnx`（9.93 MB）
  - `PP-OCRv6_rec_small.onnx`（21.23 MB）
  - `ch_ppocr_mobile_v2.0_cls_mobile.onnx`（0.59 MB）
  - 来源：RapidOCR / PaddleOCR PP-OCRv6 轻量化 ONNX 导出（Apache-2.0）。
- `det/`（约 12.83 MB）：
  - `yolov8n.onnx`（12.83 MB，COCO 80 类车辆检测，纯 ONNX Runtime 本地推理，无 PyTorch 依赖）。

> 注意：请勿在本目录或说明文件中写入任何个人姓名、学校或指导教师信息，以符合匿名提交规范。
