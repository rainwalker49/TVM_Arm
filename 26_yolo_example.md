# 26. YOLO 目标检测部署

## 概述

本文档展示如何在 ARM 平台部署 YOLO 目标检测模型。

## 1. 模型准备

### 1.1 导入 YOLOv5

```python
# examples/yolo/prepare_yolo.py
"""准备 YOLOv5 模型"""
import torch
import tvm
from tvm import relay

def export_yolov5_to_relay(model_path="yolov5s.pt"):
    """导出 YOLOv5 到 Relay"""
    
    # 加载 YOLOv5 模型
    model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path)
    model.eval()
    
    # 准备输入
    batch_size = 1
    input_shape = (batch_size, 3, 640, 640)
    dummy_input = torch.randn(input_shape)
    
    # Trace
    traced_model = torch.jit.trace(model, dummy_input)
    
    # 转换为 Relay
    input_name = "input"
    shape_list = [(input_name, input_shape)]
    
    mod, params = relay.frontend.from_pytorch(
        traced_model,
        shape_list
    )
    
    return mod, params

if __name__ == "__main__":
    mod, params = export_yolov5_to_relay()
    print("✓ YOLOv5 exported to Relay")
```

## 2. 编译优化

### 2.1 编译 YOLO for ARM

```python
# examples/yolo/compile_yolo.py
"""编译 YOLOv5 for ARM"""
import tvm
from tvm import relay

def compile_yolo_for_arm(mod, params):
    """编译 YOLOv5"""
    
    target = tvm.target.Target("llvm -mcpu=cortex-a72 -mattr=+neon")
    
    # 优化 Pass
    with tvm.transform.PassContext(opt_level=3):
        # 应用优化
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.FoldConstant()(mod)
        mod = relay.transform.FuseOps()(mod)
        mod = relay.transform.ConvertLayout(
            {"nn.conv2d": ["NHWC", "default"]}
        )(mod)
        
        # 编译
        lib = relay.build(mod, target=target, params=params)
    
    return lib

# 使用
from prepare_yolo import export_yolov5_to_relay

mod, params = export_yolov5_to_relay()
lib = compile_yolo_for_arm(mod, params)

lib.export_library("yolov5s_arm.so")
print("✓ YOLOv5 compiled")
```

### 2.2 量化 YOLO

```python
# examples/yolo/quantize_yolo.py
"""量化 YOLOv5"""
import tvm
from tvm import relay
from tvm.relay import quantize as qtz

def quantize_yolo(mod, params, calibration_dataset):
    """INT8 量化 YOLOv5"""
    
    # 量化配置
    with qtz.qconfig(
        calibrate_mode="kl_divergence",
        weight_scale="max",
        skip_conv_layers=[0, 1]  # 跳过前几层
    ):
        # 校准
        with relay.quantize.calibrate(mod, params):
            for data in calibration_dataset:
                pass
        
        # 量化
        qmod = qtz.quantize(mod, params)
    
    # 编译
    target = "llvm -mcpu=cortex-a76 -mattr=+dotprod"
    
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(qmod, target=target)
    
    return lib

# 使用
import numpy as np
from prepare_yolo import export_yolov5_to_relay

mod, params = export_yolov5_to_relay()

# 准备校准数据
calibration_data = [
    np.random.randn(1, 3, 640, 640).astype("float32")
    for _ in range(100)
]

qlib = quantize_yolo(mod, params, calibration_data)
qlib.export_library("yolov5s_int8_arm.so")
print("✓ Quantized YOLOv5 compiled")
```

## 3. 推理实现

### 3.1 Python 推理

```python
# examples/yolo/inference_yolo.py
"""YOLOv5 推理"""
import tvm
from tvm.contrib import graph_executor
import numpy as np
import cv2

def preprocess_image(image_path, input_size=640):
    """预处理图像"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize (保持比例)
    h, w = img.shape[:2]
    scale = input_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    img = cv2.resize(img, (new_w, new_h))
    
    # Padding
    pad_h = input_size - new_h
    pad_w = input_size - new_w
    img = cv2.copyMakeBorder(
        img, 0, pad_h, 0, pad_w,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    
    # Normalize
    img = img.astype("float32") / 255.0
    
    # CHW format
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, 0)
    
    return img, scale

def postprocess_detections(output, conf_threshold=0.25, iou_threshold=0.45):
    """后处理检测结果"""
    # output shape: (1, num_boxes, 85)
    # 85 = x, y, w, h, conf, 80 classes
    
    predictions = output[0]
    
    # 过滤低置信度
    mask = predictions[:, 4] > conf_threshold
    predictions = predictions[mask]
    
    if len(predictions) == 0:
        return []
    
    # 提取信息
    boxes = predictions[:, :4]
    scores = predictions[:, 4]
    class_ids = np.argmax(predictions[:, 5:], axis=1)
    
    # NMS
    from torchvision.ops import nms
    import torch
    
    boxes_tensor = torch.from_numpy(boxes)
    scores_tensor = torch.from_numpy(scores)
    
    keep = nms(boxes_tensor, scores_tensor, iou_threshold)
    
    detections = []
    for idx in keep:
        detections.append({
            "box": boxes[idx].tolist(),
            "score": float(scores[idx]),
            "class_id": int(class_ids[idx])
        })
    
    return detections

def run_yolo_inference(lib_path, image_path):
    """运行 YOLO 推理"""
    
    # 加载模型
    lib = tvm.runtime.load_module(lib_path)
    dev = tvm.cpu(0)
    module = graph_executor.GraphModule(lib["default"](dev))
    
    # 预处理
    input_data, scale = preprocess_image(image_path)
    
    # 推理
    module.set_input("input", input_data)
    module.run()
    
    # 获取输出
    output = module.get_output(0).numpy()
    
    # 后处理
    detections = postprocess_detections(output)
    
    print(f"Detected {len(detections)} objects:")
    for i, det in enumerate(detections):
        print(f"  {i+1}. Class {det['class_id']}: "
              f"{det['score']:.2f} at {det['box']}")
    
    return detections

# 使用
detections = run_yolo_inference("yolov5s_arm.so", "test_image.jpg")
```

### 3.2 可视化结果

```python
# examples/yolo/visualize_results.py
"""可视化 YOLO 检测结果"""
import cv2
import numpy as np

# COCO 类别名称
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
    'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
    # ... 80 classes total
]

def draw_detections(image_path, detections, output_path="output.jpg"):
    """绘制检测框"""
    img = cv2.imread(image_path)
    
    for det in detections:
        x, y, w, h = det["box"]
        score = det["score"]
        class_id = det["class_id"]
        
        # 转换坐标
        x1, y1 = int(x - w/2), int(y - h/2)
        x2, y2 = int(x + w/2), int(y + h/2)
        
        # 绘制框
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # 绘制标签
        label = f"{COCO_CLASSES[class_id]}: {score:.2f}"
        cv2.putText(img, label, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    cv2.imwrite(output_path, img)
    print(f"✓ Result saved to {output_path}")

# 使用
from inference_yolo import run_yolo_inference

detections = run_yolo_inference("yolov5s_arm.so", "test_image.jpg")
draw_detections("test_image.jpg", detections, "detected.jpg")
```

## 4. 性能优化

### 4.1 批处理推理

```python
# examples/yolo/batch_inference.py
"""批处理推理"""
import tvm
from tvm.contrib import graph_executor
import numpy as np

def batch_inference(lib_path, image_list, batch_size=4):
    """批处理推理"""
    
    lib = tvm.runtime.load_module(lib_path)
    dev = tvm.cpu(0)
    module = graph_executor.GraphModule(lib["default"](dev))
    
    results = []
    
    for i in range(0, len(image_list), batch_size):
        batch = image_list[i:i+batch_size]
        
        # 预处理批次
        batch_data = np.stack([
            preprocess_image(img)[0][0]
            for img in batch
        ])
        
        # 推理
        module.set_input("input", batch_data)
        module.run()
        
        # 获取输出
        output = module.get_output(0).numpy()
        
        # 后处理每张图像
        for j in range(len(batch)):
            detections = postprocess_detections(output[j:j+1])
            results.append(detections)
    
    return results
```

### 4.2 多线程推理

```python
# examples/yolo/multithread_inference.py
"""多线程推理"""
import tvm
from tvm.contrib import graph_executor
import threading
import queue

class YOLOInferenceWorker(threading.Thread):
    """推理工作线程"""
    
    def __init__(self, lib_path, input_queue, output_queue):
        super().__init__()
        self.lib_path = lib_path
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.running = True
    
    def run(self):
        # 加载模型
        lib = tvm.runtime.load_module(self.lib_path)
        dev = tvm.cpu(0)
        module = graph_executor.GraphModule(lib["default"](dev))
        
        while self.running:
            try:
                image_path = self.input_queue.get(timeout=1)
                
                # 推理
                input_data, _ = preprocess_image(image_path)
                module.set_input("input", input_data)
                module.run()
                output = module.get_output(0).numpy()
                
                # 后处理
                detections = postprocess_detections(output)
                
                self.output_queue.put((image_path, detections))
                
            except queue.Empty:
                continue

def parallel_inference(lib_path, image_list, num_workers=4):
    """并行推理"""
    input_queue = queue.Queue()
    output_queue = queue.Queue()
    
    # 创建工作线程
    workers = []
    for _ in range(num_workers):
        worker = YOLOInferenceWorker(lib_path, input_queue, output_queue)
        worker.start()
        workers.append(worker)
    
    # 添加任务
    for image_path in image_list:
        input_queue.put(image_path)
    
    # 收集结果
    results = {}
    for _ in range(len(image_list)):
        image_path, detections = output_queue.get()
        results[image_path] = detections
    
    # 停止工作线程
    for worker in workers:
        worker.running = False
        worker.join()
    
    return results
```

## 5. 性能基准测试

```python
# examples/yolo/benchmark_yolo.py
"""YOLOv5 性能测试"""
import tvm
from tvm.contrib import graph_executor
import numpy as np
import time

def benchmark_yolo(lib_path, input_size=640):
    """基准测试 YOLOv5"""
    
    lib = tvm.runtime.load_module(lib_path)
    dev = tvm.cpu(0)
    module = graph_executor.GraphModule(lib["default"](dev))
    
    # 准备输入
    input_data = np.random.randn(1, 3, input_size, input_size).astype("float32")
    module.set_input("input", input_data)
    
    # 预热
    for _ in range(10):
        module.run()
    
    # 测试
    latencies = []
    for _ in range(100):
        start = time.time()
        module.run()
        latencies.append((time.time() - start) * 1000)
    
    print(f"=== YOLOv5 Benchmark (input_size={input_size}) ===")
    print(f"Mean: {np.mean(latencies):.2f} ms")
    print(f"Std: {np.std(latencies):.2f} ms")
    print(f"P50: {np.percentile(latencies, 50):.2f} ms")
    print(f"P95: {np.percentile(latencies, 95):.2f} ms")
    print(f"FPS: {1000.0 / np.mean(latencies):.2f}")

# 测试
print("FP32:")
benchmark_yolo("yolov5s_arm.so")

print("\nINT8:")
benchmark_yolo("yolov5s_int8_arm.so")
```

## 6. 精度评估

```python
# examples/yolo/evaluate_accuracy.py
"""评估 YOLOv5 精度"""
import tvm
from tvm.contrib import graph_executor
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def evaluate_yolo_map(lib_path, coco_annotation_path, image_dir):
    """评估 mAP"""
    
    # 加载 COCO
    coco = COCO(coco_annotation_path)
    image_ids = coco.getImgIds()
    
    # 加载模型
    lib = tvm.runtime.load_module(lib_path)
    dev = tvm.cpu(0)
    module = graph_executor.GraphModule(lib["default"](dev))
    
    # 推理所有图像
    results = []
    
    for img_id in image_ids:
        img_info = coco.loadImgs(img_id)[0]
        image_path = f"{image_dir}/{img_info['file_name']}"
        
        # 推理
        input_data, scale = preprocess_image(image_path)
        module.set_input("input", input_data)
        module.run()
        output = module.get_output(0).numpy()
        
        # 后处理
        detections = postprocess_detections(output)
        
        # 转换为 COCO 格式
        for det in detections:
            x, y, w, h = det["box"]
            results.append({
                "image_id": img_id,
                "category_id": det["class_id"] + 1,
                "bbox": [x - w/2, y - h/2, w, h],
                "score": det["score"]
            })
    
    # 评估
    coco_dt = coco.loadRes(results)
    coco_eval = COCOeval(coco, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    
    return coco_eval.stats[0]  # mAP

# 使用
map_score = evaluate_yolo_map(
    "yolov5s_arm.so",
    "coco/annotations/instances_val2017.json",
    "coco/val2017"
)
print(f"mAP: {map_score:.4f}")
```

## 7. 参考资料

- [YOLOv5](https://github.com/ultralytics/yolov5)
- [COCO Dataset](https://cocodataset.org/)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
