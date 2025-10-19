# 24. MobileNet 部署示例

## 概述

本文档提供 MobileNet 在 ARM 平台完整部署的端到端示例。

## 1. 模型准备

### 1.1 导入 MobileNetV2

```python
# examples/mobilenet/prepare_model.py
"""准备 MobileNetV2 模型"""
import tvm
from tvm import relay
import numpy as np

def prepare_mobilenet_v2():
    """准备 MobileNetV2"""
    
    # 方式 1: 使用 TVM 内置
    mod, params = relay.testing.mobilenet.get_workload(
        batch_size=1,
        num_classes=1000,
        version="v2"
    )
    
    print(f"Model type: {type(mod)}")
    print(f"Parameters: {len(params)} tensors")
    
    return mod, params

# 方式 2: 从 ONNX 导入
def import_from_onnx(onnx_path):
    """从 ONNX 导入"""
    import onnx
    
    onnx_model = onnx.load(onnx_path)
    shape_dict = {"input": (1, 3, 224, 224)}
    
    mod, params = relay.frontend.from_onnx(onnx_model, shape_dict)
    return mod, params

if __name__ == "__main__":
    mod, params = prepare_mobilenet_v2()
    print("✓ Model prepared")
```

## 2. 编译优化

### 2.1 编译 MobileNetV2

```python
# examples/mobilenet/compile_model.py
"""编译 MobileNetV2 for ARM"""
import tvm
from tvm import relay

def compile_mobilenet_for_arm(mod, params, target_device="cortex-a72"):
    """编译 MobileNet for ARM"""
    
    # 定义目标
    target = tvm.target.Target(
        f"llvm -mcpu={target_device} -mattr=+neon"
    )
    
    # 优化配置
    with tvm.transform.PassContext(opt_level=3):
        # 应用优化 Pass
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.FoldConstant()(mod)
        mod = relay.transform.FuseOps()(mod)
        mod = relay.transform.ConvertLayout({"nn.conv2d": ["NHWC", "default"]})(mod)
        
        # 编译
        lib = relay.build(mod, target=target, params=params)
    
    return lib

# 使用
from prepare_model import prepare_mobilenet_v2

mod, params = prepare_mobilenet_v2()
lib = compile_mobilenet_for_arm(mod, params)

# 保存
lib.export_library("mobilenet_v2_arm.so")
print("✓ Model compiled")
```

### 2.2 量化编译

```python
# examples/mobilenet/compile_quantized.py
"""编译量化 MobileNetV2"""
import tvm
from tvm import relay
from tvm.relay import quantize as qtz

def compile_quantized_mobilenet(mod, params):
    """编译 INT8 量化版本"""
    
    # 量化配置
    with qtz.qconfig(
        calibrate_mode="kl_divergence",
        weight_scale="max"
    ):
        qmod = qtz.quantize(mod, params)
    
    # 编译到支持 DotProd 的 ARM
    target = "llvm -mcpu=cortex-a76 -mattr=+neon,+dotprod"
    
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(qmod, target=target)
    
    return lib

# 使用
from prepare_model import prepare_mobilenet_v2

mod, params = prepare_mobilenet_v2()
qlib = compile_quantized_mobilenet(mod, params)

qlib.export_library("mobilenet_v2_int8_arm.so")
print("✓ Quantized model compiled")
```

## 3. 推理部署

### 3.1 Python 推理

```python
# examples/mobilenet/inference.py
"""MobileNetV2 推理"""
import tvm
from tvm.contrib import graph_executor
import numpy as np
from PIL import Image

def preprocess_image(image_path):
    """预处理图像"""
    img = Image.open(image_path)
    img = img.resize((224, 224))
    img = np.array(img).astype("float32")
    
    # Normalize: ImageNet mean/std
    mean = np.array([123.0, 117.0, 104.0])
    img = img - mean
    img = img / 255.0
    
    # CHW format
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, 0)
    
    return img

def run_inference(lib_path, image_path):
    """运行推理"""
    
    # 加载模型
    lib = tvm.runtime.load_module(lib_path)
    
    # 创建执行器
    dev = tvm.cpu(0)
    module = graph_executor.GraphModule(lib["default"](dev))
    
    # 预处理
    input_data = preprocess_image(image_path)
    
    # 推理
    module.set_input("data", input_data)
    module.run()
    
    # 获取输出
    output = module.get_output(0).numpy()
    
    # Top-5
    top5_idx = np.argsort(output[0])[-5:][::-1]
    
    print("Top-5 predictions:")
    for i, idx in enumerate(top5_idx):
        print(f"  {i+1}. Class {idx}: {output[0][idx]:.4f}")
    
    return top5_idx

# 使用
run_inference("mobilenet_v2_arm.so", "cat.jpg")
```

### 3.2 C++ 推理

```cpp
// examples/mobilenet/inference.cpp
#include <tvm/runtime/module.h>
#include <tvm/runtime/packed_func.h>
#include <opencv2/opencv.hpp>
#include <iostream>

using namespace tvm::runtime;

cv::Mat preprocess(const std::string& image_path) {
    cv::Mat img = cv::imread(image_path);
    cv::resize(img, img, cv::Size(224, 224));
    img.convertTo(img, CV_32FC3);
    
    // Normalize
    cv::Mat mean(224, 224, CV_32FC3, cv::Scalar(123, 117, 104));
    img -= mean;
    img /= 255.0;
    
    return img;
}

int main(int argc, char** argv) {
    // 加载模型
    Module mod = Module::LoadFromFile("mobilenet_v2_arm.so");
    
    // 获取函数
    PackedFunc set_input = mod.GetFunction("set_input");
    PackedFunc get_output = mod.GetFunction("get_output");
    PackedFunc run = mod.GetFunction("run");
    
    // 预处理
    cv::Mat img = preprocess("cat.jpg");
    
    // 创建输入 tensor
    std::vector<int64_t> shape = {1, 3, 224, 224};
    DLTensor* input;
    TVMArrayAlloc(shape.data(), 4, kDLFloat, 32, 1,
                  kDLCPU, 0, &input);
    
    // 拷贝数据 (CHW)
    float* input_data = static_cast<float*>(input->data);
    for (int c = 0; c < 3; c++) {
        for (int h = 0; h < 224; h++) {
            for (int w = 0; w < 224; w++) {
                input_data[c*224*224 + h*224 + w] = 
                    img.at<cv::Vec3f>(h, w)[c];
            }
        }
    }
    
    // 推理
    set_input("data", input);
    run();
    
    // 获取输出
    DLTensor* output;
    get_output(0, &output);
    
    float* output_data = static_cast<float*>(output->data);
    
    // Top-5
    std::vector<int> indices(1000);
    std::iota(indices.begin(), indices.end(), 0);
    
    std::partial_sort(indices.begin(), indices.begin() + 5, 
                      indices.end(),
                      [&](int i, int j) {
                          return output_data[i] > output_data[j];
                      });
    
    std::cout << "Top-5 predictions:" << std::endl;
    for (int i = 0; i < 5; i++) {
        std::cout << "  " << (i+1) << ". Class " << indices[i]
                  << ": " << output_data[indices[i]] << std::endl;
    }
    
    TVMArrayFree(input);
    
    return 0;
}
```

## 4. 性能优化

### 4.1 AutoTVM 调优

```python
# examples/mobilenet/tune_model.py
"""调优 MobileNetV2"""
import tvm
from tvm import relay, autotvm

def tune_mobilenet(mod, params, target, log_file):
    """调优 MobileNetV2"""
    
    # 提取任务
    tasks = autotvm.task.extract_from_program(
        mod["main"],
        target=target,
        params=params
    )
    
    print(f"Found {len(tasks)} tasks")
    
    # 调优
    for i, task in enumerate(tasks):
        print(f"Tuning {i+1}/{len(tasks)}: {task.name}")
        
        tuner = autotvm.tuner.XGBTuner(task)
        tuner.tune(
            n_trial=min(2000, len(task.config_space)),
            measure_option=autotvm.measure_option(
                builder=autotvm.LocalBuilder(),
                runner=autotvm.LocalRunner(number=20, repeat=3)
            ),
            callbacks=[autotvm.callback.log_to_file(log_file)]
        )

# 使用
from prepare_model import prepare_mobilenet_v2

mod, params = prepare_mobilenet_v2()
target = "llvm -mcpu=cortex-a72"

tune_mobilenet(mod, params, target, "mobilenet_tuning.log")
```

### 4.2 应用调优结果

```python
# examples/mobilenet/compile_with_tuning.py
"""使用调优结果编译"""
import tvm
from tvm import relay, autotvm

def compile_with_tuning(mod, params, target, log_file):
    """使用调优记录编译"""
    
    with autotvm.apply_history_best(log_file):
        with tvm.transform.PassContext(opt_level=3):
            lib = relay.build(mod, target=target, params=params)
    
    return lib

# 使用
from prepare_model import prepare_mobilenet_v2

mod, params = prepare_mobilenet_v2()
target = "llvm -mcpu=cortex-a72"

lib = compile_with_tuning(mod, params, target, "mobilenet_tuning.log")
lib.export_library("mobilenet_v2_tuned.so")

print("✓ Compiled with tuning")
```

## 5. 性能基准测试

```python
# examples/mobilenet/benchmark.py
"""MobileNetV2 性能测试"""
import tvm
from tvm.contrib import graph_executor
import numpy as np

def benchmark_mobilenet(lib_path, warmup=10, number=100):
    """基准测试"""
    
    lib = tvm.runtime.load_module(lib_path)
    dev = tvm.cpu(0)
    module = graph_executor.GraphModule(lib["default"](dev))
    
    # 准备输入
    input_data = np.random.randn(1, 3, 224, 224).astype("float32")
    module.set_input("data", input_data)
    
    # 预热
    for _ in range(warmup):
        module.run()
    
    # 测试
    evaluator = module.module.time_evaluator("run", dev, number=number)
    result = evaluator()
    
    print(f"Latency: {result.mean * 1000:.2f} ± {result.std * 1000:.2f} ms")
    print(f"Throughput: {1.0 / result.mean:.2f} FPS")

# 测试
print("=== FP32 Performance ===")
benchmark_mobilenet("mobilenet_v2_arm.so")

print("\n=== INT8 Performance ===")
benchmark_mobilenet("mobilenet_v2_int8_arm.so")
```

## 6. 参考资料

- [MobileNetV2 Paper](https://arxiv.org/abs/1801.04381)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
