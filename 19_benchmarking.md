# 19. 性能基准测试

## 概述

本文档介绍如何对 TVM ARM 平台进行系统的性能基准测试和分析。

## 1. 基准测试框架

```
Benchmarking Framework
├── 算子级基准测试
│   ├── Conv2D
│   ├── MatMul/GEMM
│   ├── Pooling
│   └── Activation
├── 模型级基准测试
│   ├── ResNet-50
│   ├── MobileNet-V2
│   └── BERT-Base
└── 对比基准测试
    ├── TFLite
    ├── PyTorch Mobile
    └── ONNX Runtime
```

## 2. 算子级基准测试

### 2.1 Conv2D 性能测试

```python
# benchmarks/arm/bench_conv2d.py
"""Conv2D 性能基准测试"""
import tvm
from tvm import te, auto_scheduler
import numpy as np

def benchmark_conv2d(N, C, H, W, K, R, S, stride, padding):
    """基准测试 Conv2D"""
    
    # 定义算子
    data = te.placeholder((N, C, H, W), name="data")
    kernel = te.placeholder((K, C, R, S), name="kernel")
    
    # Compute
    rc = te.reduce_axis((0, C), name="rc")
    rr = te.reduce_axis((0, R), name="rr")
    rs = te.reduce_axis((0, S), name="rs")
    
    P = (H + 2 * padding - R) // stride + 1
    Q = (W + 2 * padding - S) // stride + 1
    
    conv = te.compute(
        (N, K, P, Q),
        lambda n, k, p, q: te.sum(
            data[n, rc, p * stride + rr - padding, q * stride + rs - padding] *
            kernel[k, rc, rr, rs],
            axis=[rc, rr, rs]
        ),
        name="conv"
    )
    
    # Schedule
    s = te.create_schedule(conv.op)
    
    # 优化
    n, k, p, q = conv.op.axis
    ko, ki = s[conv].split(k, factor=16)
    po, pi = s[conv].split(p, factor=4)
    s[conv].reorder(n, ko, po, ki, pi, q)
    s[conv].vectorize(q)
    
    # 构建
    target = "llvm -mcpu=cortex-a72 -mattr=+neon"
    f = tvm.build(s, [data, kernel, conv], target=target)
    
    # 准备数据
    dev = tvm.cpu(0)
    data_np = np.random.randn(N, C, H, W).astype("float32")
    kernel_np = np.random.randn(K, C, R, S).astype("float32")
    conv_np = np.zeros((N, K, P, Q), dtype="float32")
    
    data_tvm = tvm.nd.array(data_np, dev)
    kernel_tvm = tvm.nd.array(kernel_np, dev)
    conv_tvm = tvm.nd.array(conv_np, dev)
    
    # 基准测试
    evaluator = f.time_evaluator(f.entry_name, dev, number=100)
    result = evaluator(data_tvm, kernel_tvm, conv_tvm)
    
    # 计算 GFLOPS
    flops = 2 * N * K * P * Q * C * R * S
    gflops = flops / result.mean / 1e9
    
    return {
        "latency_ms": result.mean * 1000,
        "gflops": gflops,
        "config": f"N={N},C={C},H={H},K={K},R={R},stride={stride}"
    }

if __name__ == "__main__":
    # 测试不同配置
    configs = [
        (1, 64, 56, 56, 64, 3, 3, 1, 1),   # ResNet conv
        (1, 128, 28, 28, 128, 3, 3, 1, 1), # ResNet conv
        (1, 32, 112, 112, 32, 3, 3, 1, 1), # MobileNet depthwise
    ]
    
    print("=== Conv2D Benchmark ===")
    for config in configs:
        result = benchmark_conv2d(*config)
        print(f"{result['config']}: {result['latency_ms']:.2f} ms, {result['gflops']:.2f} GFLOPS")
```

### 2.2 GEMM 性能测试

```python
# benchmarks/arm/bench_gemm.py
"""GEMM 性能基准测试"""
import tvm
from tvm import te
import numpy as np

def benchmark_gemm(M, N, K, use_neon=True):
    """基准测试 GEMM (C = A @ B)"""
    
    A = te.placeholder((M, K), name="A", dtype="float32")
    B = te.placeholder((K, N), name="B", dtype="float32")
    
    k = te.reduce_axis((0, K), name="k")
    C = te.compute((M, N), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="C")
    
    s = te.create_schedule(C.op)
    
    if use_neon:
        # NEON 优化
        i, j = C.op.axis
        io, ii = s[C].split(i, factor=8)
        jo, ji = s[C].split(j, factor=4)
        s[C].reorder(io, jo, ii, ji, k)
        s[C].vectorize(ji)
    
    target = "llvm -mcpu=cortex-a72 -mattr=+neon"
    f = tvm.build(s, [A, B, C], target=target)
    
    # 测试
    dev = tvm.cpu(0)
    A_np = np.random.randn(M, K).astype("float32")
    B_np = np.random.randn(K, N).astype("float32")
    C_np = np.zeros((M, N), dtype="float32")
    
    A_tvm = tvm.nd.array(A_np, dev)
    B_tvm = tvm.nd.array(B_np, dev)
    C_tvm = tvm.nd.array(C_np, dev)
    
    evaluator = f.time_evaluator(f.entry_name, dev, number=100)
    result = evaluator(A_tvm, B_tvm, C_tvm)
    
    flops = 2 * M * N * K
    gflops = flops / result.mean / 1e9
    
    return {
        "latency_ms": result.mean * 1000,
        "gflops": gflops
    }

if __name__ == "__main__":
    sizes = [(512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048)]
    
    print("=== GEMM Benchmark ===")
    for M, N, K in sizes:
        result = benchmark_gemm(M, N, K)
        print(f"M={M},N={N},K={K}: {result['latency_ms']:.2f} ms, {result['gflops']:.2f} GFLOPS")
```

## 3. 模型级基准测试

### 3.1 ResNet-50 基准测试

```python
# benchmarks/arm/bench_resnet50.py
"""ResNet-50 性能基准测试"""
import tvm
from tvm import relay
import numpy as np

def benchmark_resnet50(target, opt_level=3):
    """基准测试 ResNet-50"""
    
    # 加载模型
    mod, params = relay.testing.resnet.get_workload(
        num_layers=50,
        batch_size=1,
        image_shape=(3, 224, 224)
    )
    
    # 编译
    with tvm.transform.PassContext(opt_level=opt_level):
        lib = relay.build(mod, target=target, params=params)
    
    # 准备输入
    dev = tvm.device(str(target), 0)
    input_data = np.random.randn(1, 3, 224, 224).astype("float32")
    
    # 创建执行器
    module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
    module.set_input("data", input_data)
    
    # 预热
    for _ in range(10):
        module.run()
    
    # 基准测试
    evaluator = module.module.time_evaluator("run", dev, number=100, repeat=3)
    results = evaluator()
    
    return {
        "mean_ms": np.mean([r.mean * 1000 for r in results]),
        "std_ms": np.std([r.mean * 1000 for r in results]),
        "min_ms": np.min([r.mean * 1000 for r in results]),
        "max_ms": np.max([r.mean * 1000 for r in results])
    }

if __name__ == "__main__":
    targets = [
        "llvm -mcpu=cortex-a53",
        "llvm -mcpu=cortex-a72 -mattr=+neon",
        "llvm -mcpu=cortex-a76 -mattr=+neon,+dotprod"
    ]
    
    print("=== ResNet-50 Benchmark ===")
    for target in targets:
        result = benchmark_resnet50(target)
        print(f"{target}:")
        print(f"  Mean: {result['mean_ms']:.2f} ± {result['std_ms']:.2f} ms")
        print(f"  Range: [{result['min_ms']:.2f}, {result['max_ms']:.2f}] ms")
```

### 3.2 MobileNetV2 基准测试

```python
# benchmarks/arm/bench_mobilenet.py
"""MobileNetV2 性能基准测试"""
import tvm
from tvm import relay

def benchmark_mobilenet_v2(target, quantize=False):
    """基准测试 MobileNetV2"""
    
    # 加载模型
    mod, params = relay.testing.mobilenet.get_workload(
        batch_size=1, version="v2"
    )
    
    if quantize:
        from tvm.relay import quantize as qtz
        with qtz.qconfig(calibrate_mode="global_scale"):
            mod = qtz.quantize(mod, params)
    
    # 编译
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    # 测试
    dev = tvm.cpu(0)
    module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
    
    import numpy as np
    input_data = np.random.randn(1, 3, 224, 224).astype("float32")
    module.set_input("data", input_data)
    
    evaluator = module.module.time_evaluator("run", dev, number=100)
    result = evaluator()
    
    return result.mean * 1000  # ms

if __name__ == "__main__":
    target = "llvm -mcpu=cortex-a72"
    
    fp32_latency = benchmark_mobilenet_v2(target, quantize=False)
    int8_latency = benchmark_mobilenet_v2(target, quantize=True)
    
    print("=== MobileNetV2 Benchmark ===")
    print(f"FP32: {fp32_latency:.2f} ms")
    print(f"INT8: {int8_latency:.2f} ms")
    print(f"Speedup: {fp32_latency / int8_latency:.2f}x")
```

## 4. 框架对比基准测试

```python
# benchmarks/arm/bench_comparison.py
"""框架对比基准测试"""
import tvm
from tvm import relay
import numpy as np
import json

def benchmark_tvm(model_name, target):
    """TVM 基准测试"""
    if model_name == "resnet50":
        mod, params = relay.testing.resnet.get_workload(num_layers=50)
    
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    dev = tvm.cpu(0)
    module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
    
    input_data = np.random.randn(1, 3, 224, 224).astype("float32")
    module.set_input("data", input_data)
    
    evaluator = module.module.time_evaluator("run", dev, number=100)
    return evaluator().mean * 1000

def benchmark_tflite(model_path):
    """TFLite 基准测试"""
    import tensorflow as tf
    
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    input_data = np.random.randn(*input_details[0]['shape']).astype("float32")
    
    import time
    latencies = []
    for _ in range(100):
        start = time.time()
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        latencies.append((time.time() - start) * 1000)
    
    return np.mean(latencies)

if __name__ == "__main__":
    target = "llvm -mcpu=cortex-a72"
    
    results = {
        "TVM": benchmark_tvm("resnet50", target),
        "TFLite": benchmark_tflite("resnet50.tflite") if False else None
    }
    
    print("=== Framework Comparison ===")
    for framework, latency in results.items():
        if latency:
            print(f"{framework}: {latency:.2f} ms")
```

## 5. 性能分析

```python
# benchmarks/arm/profile_model.py
"""模型性能分析"""
import tvm
from tvm import relay
from tvm.contrib import graph_executor

def profile_model(mod, params, target):
    """分析模型各层性能"""
    
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    dev = tvm.cpu(0)
    module = graph_executor.GraphModule(lib["default"](dev))
    
    # 启用性能分析
    import numpy as np
    input_data = np.random.randn(1, 3, 224, 224).astype("float32")
    module.set_input("data", input_data)
    
    # 运行并收集性能数据
    module.run()
    
    # 获取性能报告
    profile_data = module.profile()
    print(profile_data)

if __name__ == "__main__":
    mod, params = relay.testing.mobilenet.get_workload()
    target = "llvm -mcpu=cortex-a72"
    profile_model(mod, params, target)
```

## 6. 参考资料

- [TVM Benchmark](https://tvm.apache.org/docs/how_to/benchmark/)
- [MLPerf](https://mlcommons.org/en/inference-edge/)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
