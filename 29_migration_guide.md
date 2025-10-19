# 29. 从其他框架迁移

## 概述

本文档介绍如何将现有的 TensorFlow、PyTorch、ONNX 模型迁移到 TVM ARM 平台。

## 1. 从 TensorFlow 迁移

### 1.1 TensorFlow SavedModel

```python
# migrate/from_tensorflow.py
"""从 TensorFlow 迁移"""
import tensorflow as tf
import tvm
from tvm import relay

def convert_tf_savedmodel(saved_model_path, output_dir):
    """转换 TensorFlow SavedModel"""
    
    # 加载 TF 模型
    model = tf.saved_model.load(saved_model_path)
    concrete_func = model.signatures["serving_default"]
    
    # 转换为 Relay
    shape_dict = {
        input_name: tuple(tensor.shape.as_list())
        for input_name, tensor in concrete_func.structured_input_signature[1].items()
    }
    
    mod, params = relay.frontend.from_tensorflow(
        concrete_func.graph.as_graph_def(),
        shape=shape_dict
    )
    
    # 优化
    target = "llvm -mcpu=cortex-a72"
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    # 导出
    lib.export_library(f"{output_dir}/model.so")
    
    print("✓ TensorFlow model converted")

# 使用
convert_tf_savedmodel("model/saved_model", "./tvm_output")
```

### 1.2 TensorFlow Lite

```python
# migrate/from_tflite.py
"""从 TFLite 迁移"""
import tvm
from tvm import relay

def convert_tflite(tflite_path, output_dir):
    """转换 TFLite 模型"""
    
    # 加载 TFLite
    with open(tflite_path, "rb") as f:
        tflite_model = f.read()
    
    # 转换为 Relay
    mod, params = relay.frontend.from_tflite(tflite_model)
    
    # 编译
    target = "llvm -mcpu=cortex-a72"
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    lib.export_library(f"{output_dir}/model.so")
    
    print("✓ TFLite model converted")

# 使用
convert_tflite("mobilenet_v2.tflite", "./tvm_output")
```

### 1.3 性能对比

```python
# migrate/compare_tf_tvm.py
"""对比 TF 和 TVM 性能"""
import tensorflow as tf
import tvm
from tvm.contrib import graph_executor
import numpy as np
import time

def benchmark_tf(model_path, input_data):
    """TF 基准测试"""
    model = tf.saved_model.load(model_path)
    infer = model.signatures["serving_default"]
    
    # 预热
    for _ in range(10):
        infer(tf.constant(input_data))
    
    # 测试
    latencies = []
    for _ in range(100):
        start = time.time()
        infer(tf.constant(input_data))
        latencies.append((time.time() - start) * 1000)
    
    return np.mean(latencies)

def benchmark_tvm(lib_path, input_data):
    """TVM 基准测试"""
    lib = tvm.runtime.load_module(lib_path)
    dev = tvm.cpu(0)
    module = graph_executor.GraphModule(lib["default"](dev))
    
    module.set_input("input", input_data)
    
    # 预热
    for _ in range(10):
        module.run()
    
    # 测试
    evaluator = module.module.time_evaluator("run", dev, number=100)
    result = evaluator()
    
    return result.mean * 1000

# 对比
input_data = np.random.randn(1, 224, 224, 3).astype("float32")

tf_latency = benchmark_tf("model/saved_model", input_data)
tvm_latency = benchmark_tvm("tvm_output/model.so", input_data)

print(f"TensorFlow: {tf_latency:.2f} ms")
print(f"TVM: {tvm_latency:.2f} ms")
print(f"Speedup: {tf_latency / tvm_latency:.2f}x")
```

## 2. 从 PyTorch 迁移

### 2.1 PyTorch 模型

```python
# migrate/from_pytorch.py
"""从 PyTorch 迁移"""
import torch
import tvm
from tvm import relay

def convert_pytorch_model(model, input_shape, output_dir):
    """转换 PyTorch 模型"""
    
    model.eval()
    
    # Trace
    dummy_input = torch.randn(input_shape)
    traced_model = torch.jit.trace(model, dummy_input)
    
    # 转换为 Relay
    input_name = "input"
    shape_list = [(input_name, input_shape)]
    
    mod, params = relay.frontend.from_pytorch(traced_model, shape_list)
    
    # 优化和编译
    target = "llvm -mcpu=cortex-a72"
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    # 导出
    lib.export_library(f"{output_dir}/model.so")
    
    # 保存元数据
    import json
    metadata = {
        "input_shape": list(input_shape),
        "input_dtype": "float32"
    }
    with open(f"{output_dir}/metadata.json", "w") as f:
        json.dump(metadata, f)
    
    print("✓ PyTorch model converted")

# 使用
from torchvision.models import resnet18

model = resnet18(pretrained=True)
convert_pytorch_model(model, (1, 3, 224, 224), "./tvm_output")
```

### 2.2 TorchScript

```python
# migrate/from_torchscript.py
"""从 TorchScript 迁移"""
import torch
import tvm
from tvm import relay

def convert_torchscript(script_path, input_shape, output_dir):
    """转换 TorchScript"""
    
    # 加载 TorchScript
    scripted_model = torch.jit.load(script_path)
    scripted_model.eval()
    
    # 转换
    shape_list = [("input", input_shape)]
    mod, params = relay.frontend.from_pytorch(scripted_model, shape_list)
    
    # 编译
    target = "llvm -mcpu=cortex-a72"
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    lib.export_library(f"{output_dir}/model.so")
    
    print("✓ TorchScript converted")

# 使用
convert_torchscript("model.pt", (1, 3, 224, 224), "./tvm_output")
```

## 3. 从 ONNX 迁移

### 3.1 ONNX 模型

```python
# migrate/from_onnx.py
"""从 ONNX 迁移"""
import onnx
import tvm
from tvm import relay

def convert_onnx_model(onnx_path, output_dir):
    """转换 ONNX 模型"""
    
    # 加载 ONNX
    onnx_model = onnx.load(onnx_path)
    
    # 获取输入形状
    shape_dict = {}
    for input in onnx_model.graph.input:
        dims = [d.dim_value for d in input.type.tensor_type.shape.dim]
        shape_dict[input.name] = tuple(dims)
    
    # 转换为 Relay
    mod, params = relay.frontend.from_onnx(onnx_model, shape_dict)
    
    # 编译
    target = "llvm -mcpu=cortex-a72"
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    # 导出
    lib.export_library(f"{output_dir}/model.so")
    
    print("✓ ONNX model converted")
    print(f"Input shapes: {shape_dict}")

# 使用
convert_onnx_model("model.onnx", "./tvm_output")
```

### 3.2 ONNX Runtime 对比

```python
# migrate/compare_onnx_tvm.py
"""对比 ONNX Runtime 和 TVM"""
import onnxruntime as ort
import tvm
from tvm.contrib import graph_executor
import numpy as np

def benchmark_onnx(onnx_path, input_data):
    """ONNX Runtime 基准测试"""
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name
    
    # 预热
    for _ in range(10):
        session.run(None, {input_name: input_data})
    
    # 测试
    import time
    latencies = []
    for _ in range(100):
        start = time.time()
        session.run(None, {input_name: input_data})
        latencies.append((time.time() - start) * 1000)
    
    return np.mean(latencies)

def benchmark_tvm(lib_path, input_data):
    """TVM 基准测试"""
    lib = tvm.runtime.load_module(lib_path)
    dev = tvm.cpu(0)
    module = graph_executor.GraphModule(lib["default"](dev))
    
    module.set_input("input", input_data)
    
    evaluator = module.module.time_evaluator("run", dev, number=100)
    result = evaluator()
    
    return result.mean * 1000

# 对比
input_data = np.random.randn(1, 3, 224, 224).astype("float32")

onnx_latency = benchmark_onnx("model.onnx", input_data)
tvm_latency = benchmark_tvm("tvm_output/model.so", input_data)

print(f"ONNX Runtime: {onnx_latency:.2f} ms")
print(f"TVM: {tvm_latency:.2f} ms")
print(f"Speedup: {onnx_latency / tvm_latency:.2f}x")
```

## 4. 精度验证

### 4.1 输出对比

```python
# migrate/validate_accuracy.py
"""验证转换精度"""
import numpy as np

def validate_conversion(
    original_inference_func,
    tvm_lib_path,
    test_inputs,
    tolerance=1e-5
):
    """验证转换精度"""
    
    # 加载 TVM 模型
    import tvm
    from tvm.contrib import graph_executor
    
    lib = tvm.runtime.load_module(tvm_lib_path)
    dev = tvm.cpu(0)
    tvm_module = graph_executor.GraphModule(lib["default"](dev))
    
    errors = []
    
    for i, input_data in enumerate(test_inputs):
        # 原始模型输出
        original_output = original_inference_func(input_data)
        
        # TVM 输出
        tvm_module.set_input("input", input_data)
        tvm_module.run()
        tvm_output = tvm_module.get_output(0).numpy()
        
        # 比较
        try:
            np.testing.assert_allclose(
                original_output, tvm_output,
                rtol=tolerance, atol=tolerance
            )
            print(f"✓ Test {i+1} passed")
        except AssertionError as e:
            error = np.abs(original_output - tvm_output).max()
            errors.append(error)
            print(f"✗ Test {i+1} failed: max error = {error}")
    
    if errors:
        print(f"\nMax error across all tests: {max(errors)}")
    else:
        print("\n✓ All tests passed")
    
    return len(errors) == 0
```

## 5. 批量迁移工具

```python
# migrate/batch_convert.py
"""批量转换工具"""
import os
from pathlib import Path

def batch_convert(
    model_dir,
    framework,
    output_dir,
    target="llvm -mcpu=cortex-a72"
):
    """批量转换模型"""
    
    # 根据框架选择转换函数
    converters = {
        "tensorflow": convert_tf_savedmodel,
        "pytorch": convert_pytorch_model,
        "onnx": convert_onnx_model
    }
    
    converter = converters.get(framework)
    if not converter:
        raise ValueError(f"Unsupported framework: {framework}")
    
    # 遍历模型目录
    model_files = Path(model_dir).glob("*")
    
    for model_path in model_files:
        print(f"\nConverting {model_path.name}...")
        
        try:
            output_subdir = f"{output_dir}/{model_path.stem}"
            os.makedirs(output_subdir, exist_ok=True)
            
            converter(str(model_path), output_subdir)
            
            print(f"✓ {model_path.name} converted successfully")
            
        except Exception as e:
            print(f"✗ Failed to convert {model_path.name}: {e}")

# 使用
batch_convert(
    model_dir="./models",
    framework="onnx",
    output_dir="./tvm_models",
    target="llvm -mcpu=cortex-a72"
)
```

## 6. 迁移检查清单

```python
# 迁移检查清单
migration_checklist = {
    "模型准备": [
        "✓ 导出模型为支持的格式 (SavedModel/TorchScript/ONNX)",
        "✓ 确认输入/输出形状和数据类型",
        "✓ 测试原始模型的推理功能"
    ],
    
    "转换": [
        "✓ 选择正确的 frontend (from_tensorflow/from_pytorch/from_onnx)",
        "✓ 指定正确的输入形状",
        "✓ 检查转换警告和错误"
    ],
    
    "优化": [
        "✓ 应用 Relay 优化 Pass",
        "✓ 选择合适的 ARM target",
        "✓ 考虑量化 (INT8)",
        "✓ 运行 AutoTVM 调优"
    ],
    
    "验证": [
        "✓ 对比原始模型和 TVM 模型输出",
        "✓ 测试边界情况",
        "✓ 验证精度在可接受范围内"
    ],
    
    "部署": [
        "✓ 导出编译后的模型",
        "✓ 准备推理脚本",
        "✓ 性能基准测试",
        "✓ 文档和示例代码"
    ]
}
```

## 7. 参考资料

- [TVM Frontend Documentation](https://tvm.apache.org/docs/api/python/relay/frontend.html)
- [Model Conversion Examples](https://tvm.apache.org/docs/tutorials/)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
