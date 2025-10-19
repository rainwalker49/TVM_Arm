# 21. FP16/BF16 混合精度

## 概述

本文档介绍 TVM ARM 平台的 FP16 和 BF16 混合精度支持。

## 1. FP16 支持

### 1.1 自动混合精度

```python
# examples/mixed_precision/fp16_conversion.py
"""FP16 自动转换"""
import tvm
from tvm import relay

def convert_to_fp16(mod, params):
    """转换模型为 FP16"""
    
    # 使用 ToMixedPrecision Pass
    from tvm.relay.transform import ToMixedPrecision
    
    mod = ToMixedPrecision("float16")(mod)
    
    # 转换参数
    new_params = {}
    for name, param in params.items():
        new_params[name] = param.astype("float16")
    
    return mod, new_params

# 使用
mod, params = relay.testing.mobilenet.get_workload()
fp16_mod, fp16_params = convert_to_fp16(mod, params)

# 编译
target = "llvm -mcpu=cortex-a76 -mattr=+fp16"
with tvm.transform.PassContext(opt_level=3):
    lib = relay.build(fp16_mod, target=target, params=fp16_params)
```

### 1.2 手动混合精度

```python
# examples/mixed_precision/manual_fp16.py
"""手动 FP16 混合精度"""
import tvm
from tvm import relay

def apply_mixed_precision(mod):
    """手动应用混合精度"""
    
    class FP16Converter(relay.ExprMutator):
        def visit_call(self, call):
            # Conv/Dense 使用 FP16
            if call.op.name in ["nn.conv2d", "nn.dense"]:
                new_args = [self.visit(arg) for arg in call.args]
                
                # 转换输入为 FP16
                new_args = [relay.cast(arg, "float16") for arg in new_args]
                
                # 调用 FP16 算子
                fp16_call = relay.Call(call.op, new_args, call.attrs)
                
                # 转回 FP32
                return relay.cast(fp16_call, "float32")
            
            return super().visit_call(call)
    
    converter = FP16Converter()
    return converter.visit(mod["main"])

# 使用
mod, params = relay.testing.resnet.get_workload(num_layers=18)
mixed_mod = apply_mixed_precision(mod)
```

## 2. BF16 支持

### 2.1 BF16 转换

```python
# examples/mixed_precision/bf16_conversion.py
"""BF16 转换（ARMv9）"""
import tvm
from tvm import relay

def convert_to_bf16(mod, params):
    """转换为 BF16"""
    
    # BF16 需要 ARMv9 支持
    target = "llvm -mcpu=neoverse-v1 -mattr=+bf16"
    
    # 使用 ToMixedPrecision
    mod = relay.transform.ToMixedPrecision("bfloat16")(mod)
    
    return mod

# 使用
mod, params = relay.testing.mobilenet.get_workload()
bf16_mod = convert_to_bf16(mod, params)
```

## 3. 精度分析

```python
# examples/mixed_precision/accuracy_analysis.py
"""混合精度精度分析"""
import numpy as np

def analyze_accuracy(fp32_output, fp16_output):
    """分析精度损失"""
    
    # 计算误差
    abs_error = np.abs(fp32_output - fp16_output)
    rel_error = abs_error / (np.abs(fp32_output) + 1e-7)
    
    print(f"Max absolute error: {np.max(abs_error):.6f}")
    print(f"Mean absolute error: {np.mean(abs_error):.6f}")
    print(f"Max relative error: {np.max(rel_error):.6f}")
    print(f"Mean relative error: {np.mean(rel_error):.6f}")
    
    # 余弦相似度
    from scipy.spatial.distance import cosine
    similarity = 1 - cosine(fp32_output.flatten(), fp16_output.flatten())
    print(f"Cosine similarity: {similarity:.6f}")
```

## 4. 性能对比

```python
# examples/mixed_precision/performance_comparison.py
"""FP32 vs FP16 性能对比"""
import tvm
from tvm import relay

def benchmark_precision(mod, params, dtype, target):
    """基准测试不同精度"""
    
    if dtype == "float16":
        mod = relay.transform.ToMixedPrecision("float16")(mod)
        params = {k: v.astype("float16") for k, v in params.items()}
    
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    dev = tvm.cpu(0)
    module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
    
    import numpy as np
    input_data = np.random.randn(1, 3, 224, 224).astype(dtype)
    module.set_input("data", input_data)
    
    evaluator = module.module.time_evaluator("run", dev, number=100)
    result = evaluator()
    
    return result.mean * 1000

# 测试
mod, params = relay.testing.mobilenet.get_workload()
target = "llvm -mcpu=cortex-a76 -mattr=+fp16"

fp32_latency = benchmark_precision(mod, params, "float32", target)
fp16_latency = benchmark_precision(mod, params, "float16", target)

print(f"FP32: {fp32_latency:.2f} ms")
print(f"FP16: {fp16_latency:.2f} ms")
print(f"Speedup: {fp32_latency / fp16_latency:.2f}x")
```

## 5. 参考资料

- [ARM FP16 Extension](https://developer.arm.com/documentation/102142/latest/)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
