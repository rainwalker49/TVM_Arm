# 20. 正确性验证

## 概述

本文档介绍 TVM ARM 平台的正确性验证方法，确保编译后的模型输出正确。

## 1. 验证框架

### 1.1 验证流程

```python
# validation/validate_model.py
"""模型正确性验证"""
import tvm
from tvm import relay
import numpy as np

def validate_model(mod, params, target, reference_output):
    """验证模型输出正确性"""
    
    # 编译
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    # 执行
    dev = tvm.cpu(0)
    module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
    
    input_data = np.random.randn(1, 3, 224, 224).astype("float32")
    module.set_input("data", input_data)
    module.run()
    
    output = module.get_output(0).numpy()
    
    # 比较
    np.testing.assert_allclose(output, reference_output, rtol=1e-5, atol=1e-5)
    print("✓ Validation passed")

# 使用
mod, params = relay.testing.mobilenet.get_workload()
target = "llvm -mcpu=cortex-a72"

# 获取参考输出（x86）
ref_target = "llvm"
with tvm.transform.PassContext(opt_level=3):
    ref_lib = relay.build(mod, target=ref_target, params=params)
ref_module = tvm.contrib.graph_executor.GraphModule(ref_lib["default"](tvm.cpu(0)))
input_data = np.random.randn(1, 3, 224, 224).astype("float32")
ref_module.set_input("data", input_data)
ref_module.run()
reference_output = ref_module.get_output(0).numpy()

# 验证 ARM 输出
validate_model(mod, params, target, reference_output)
```

## 2. 算子级验证

```python
# validation/validate_ops.py
"""算子级验证"""
import tvm
from tvm import relay, te
import numpy as np

def validate_conv2d():
    """验证 Conv2D"""
    
    # Relay Conv2D
    data = relay.var("data", shape=(1, 3, 224, 224))
    weight = relay.var("weight", shape=(64, 3, 3, 3))
    conv = relay.nn.conv2d(data, weight, padding=(1, 1))
    func = relay.Function([data, weight], conv)
    
    # 编译 ARM
    target_arm = "llvm -mcpu=cortex-a72"
    with tvm.transform.PassContext(opt_level=3):
        lib_arm = relay.build(func, target=target_arm)
    
    # 编译 x86 (参考)
    target_x86 = "llvm"
    with tvm.transform.PassContext(opt_level=0):
        lib_x86 = relay.build(func, target=target_x86)
    
    # 准备数据
    data_np = np.random.randn(1, 3, 224, 224).astype("float32")
    weight_np = np.random.randn(64, 3, 3, 3).astype("float32")
    
    # ARM 输出
    dev = tvm.cpu(0)
    module_arm = tvm.contrib.graph_executor.GraphModule(lib_arm["default"](dev))
    module_arm.set_input("data", data_np)
    module_arm.set_input("weight", weight_np)
    module_arm.run()
    output_arm = module_arm.get_output(0).numpy()
    
    # x86 输出
    module_x86 = tvm.contrib.graph_executor.GraphModule(lib_x86["default"](dev))
    module_x86.set_input("data", data_np)
    module_x86.set_input("weight", weight_np)
    module_x86.run()
    output_x86 = module_x86.get_output(0).numpy()
    
    # 比较
    np.testing.assert_allclose(output_arm, output_x86, rtol=1e-4, atol=1e-4)
    print("✓ Conv2D validation passed")

if __name__ == "__main__":
    validate_conv2d()
```

## 3. 量化精度验证

```python
# validation/validate_quantization.py
"""量化精度验证"""
import tvm
from tvm import relay
from tvm.relay import quantize as qtz
import numpy as np

def validate_quantization_accuracy(mod, params):
    """验证量化精度"""
    
    target = "llvm -mcpu=cortex-a76 -mattr=+dotprod"
    
    # FP32 模型
    with tvm.transform.PassContext(opt_level=3):
        lib_fp32 = relay.build(mod, target=target, params=params)
    
    # INT8 量化
    with qtz.qconfig(calibrate_mode="kl_divergence"):
        qmod = qtz.quantize(mod, params)
    
    with tvm.transform.PassContext(opt_level=3):
        lib_int8 = relay.build(qmod, target=target)
    
    # 准备测试数据
    input_data = np.random.randn(1, 3, 224, 224).astype("float32")
    
    # FP32 输出
    dev = tvm.cpu(0)
    module_fp32 = tvm.contrib.graph_executor.GraphModule(lib_fp32["default"](dev))
    module_fp32.set_input("data", input_data)
    module_fp32.run()
    output_fp32 = module_fp32.get_output(0).numpy()
    
    # INT8 输出
    module_int8 = tvm.contrib.graph_executor.GraphModule(lib_int8["default"](dev))
    module_int8.set_input("data", input_data)
    module_int8.run()
    output_int8 = module_int8.get_output(0).numpy()
    
    # 计算余弦相似度
    from scipy.spatial.distance import cosine
    similarity = 1 - cosine(output_fp32.flatten(), output_int8.flatten())
    
    print(f"Cosine similarity: {similarity:.4f}")
    assert similarity > 0.95, "Quantization accuracy too low"
    print("✓ Quantization validation passed")

if __name__ == "__main__":
    mod, params = relay.testing.mobilenet.get_workload()
    validate_quantization_accuracy(mod, params)
```

## 4. QEMU 验证

```bash
# validation/qemu_validate.sh
#!/bin/bash
# 使用 QEMU 验证 ARM 二进制

set -e

# 交叉编译
aarch64-linux-gnu-g++ test_inference.cpp \
    -o test_inference_arm \
    -I/path/to/tvm/include \
    -L/path/to/tvm/build_arm \
    -ltvm_runtime \
    -static

# QEMU 运行
qemu-aarch64-static ./test_inference_arm

echo "✓ QEMU validation passed"
```

## 5. 参考资料

- [TVM Testing Guide](https://tvm.apache.org/docs/contribute/testing.html)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
