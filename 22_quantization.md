# 22. INT8 量化支持

## 概述

本文档介绍 TVM ARM 平台的 INT8 量化支持，利用 DotProd 和 I8MM 指令加速。

## 1. 量化流程

### 1.1 Post-Training Quantization

```python
# examples/quantization/ptq.py
"""训练后量化 (PTQ)"""
import tvm
from tvm import relay
from tvm.relay import quantize as qtz

def quantize_model(mod, params, calibration_dataset):
    """量化模型"""
    
    # 量化配置
    with qtz.qconfig(
        calibrate_mode="kl_divergence",  # KL散度校准
        weight_scale="max",              # 权重缩放方式
        skip_conv_layers=[0]             # 跳过第一层
    ):
        # 校准
        with relay.quantize.calibrate(mod, params):
            for data in calibration_dataset:
                pass
        
        # 量化
        qmod = qtz.quantize(mod, params)
    
    return qmod

# 使用
mod, params = relay.testing.mobilenet.get_workload()

# 准备校准数据
import numpy as np
calibration_data = [
    np.random.randn(1, 3, 224, 224).astype("float32")
    for _ in range(100)
]

qmod = quantize_model(mod, params, calibration_data)
```

### 1.2 Per-Channel 量化

```python
# examples/quantization/per_channel.py
"""Per-Channel 量化"""
import tvm
from tvm import relay

def per_channel_quantize(mod, params):
    """Per-Channel 量化"""
    
    from tvm.relay.quantize import quantize
    
    # 启用 Per-Channel
    with quantize.qconfig(
        calibrate_mode="percentile",
        weight_scale="channel",  # Per-Channel
        activation_scale="tensor"  # Per-Tensor
    ):
        qmod = quantize(mod, params)
    
    return qmod
```

## 2. DotProd 优化

### 2.1 DotProd 算子

```python
# examples/quantization/dotprod_conv.py
"""使用 DotProd 的量化 Conv2D"""
import tvm
from tvm import relay, te

def dotprod_conv2d_schedule(cfg, data, kernel):
    """DotProd Conv2D Schedule"""
    
    # 定义 Compute
    N, CI, H, W = data.shape
    CO, _, KH, KW = kernel.shape
    OH = H - KH + 1
    OW = W - KW + 1
    
    rc = te.reduce_axis((0, CI), name="rc")
    rh = te.reduce_axis((0, KH), name="rh")
    rw = te.reduce_axis((0, KW), name="rw")
    
    output = te.compute(
        (N, CO, OH, OW),
        lambda n, co, h, w: te.sum(
            data[n, rc, h + rh, w + rw].astype("int32") *
            kernel[co, rc, rh, rw].astype("int32"),
            axis=[rc, rh, rw]
        ),
        name="conv2d_int8"
    )
    
    # Schedule
    s = te.create_schedule(output.op)
    
    # 使用 DotProd intrinsic
    n, co, h, w = output.op.axis
    co_outer, co_inner = s[output].split(co, factor=4)
    s[output].reorder(n, co_outer, h, w, co_inner, rc)
    
    # Tensorize
    from tvm.tir.tensor_intrin.arm_cpu import get_dotprod_intrin
    s[output].tensorize(co_inner, get_dotprod_intrin())
    
    return s, [data, kernel, output]
```

## 3. I8MM 优化

### 3.2 I8MM GEMM

```python
# examples/quantization/i8mm_gemm.py
"""使用 I8MM 的 INT8 GEMM"""
import tvm
from tvm import te

def i8mm_gemm(M, N, K):
    """I8MM GEMM"""
    
    A = te.placeholder((M, K), name="A", dtype="int8")
    B = te.placeholder((K, N), name="B", dtype="int8")
    
    k = te.reduce_axis((0, K), name="k")
    C = te.compute(
        (M, N),
        lambda i, j: te.sum(
            A[i, k].astype("int32") * B[k, j].astype("int32"),
            axis=k
        ),
        name="C"
    )
    
    s = te.create_schedule(C.op)
    
    # 使用 I8MM
    from tvm.tir.tensor_intrin.arm_cpu import get_i8mm_intrin
    
    i, j = C.op.axis
    io, ii = s[C].split(i, factor=8)
    jo, ji = s[C].split(j, factor=8)
    ko, ki = s[C].split(k, factor=8)
    
    s[C].reorder(io, jo, ko, ii, ji, ki)
    s[C].tensorize(ii, get_i8mm_intrin())
    
    # 构建
    target = "llvm -mcpu=neoverse-n2 -mattr=+i8mm"
    f = tvm.build(s, [A, B, C], target=target)
    
    return f
```

## 4. 量化精度评估

```python
# examples/quantization/accuracy_eval.py
"""量化精度评估"""
import numpy as np
from sklearn.metrics import accuracy_score

def evaluate_quantized_model(qmod, params, test_dataset):
    """评估量化模型精度"""
    
    target = "llvm -mcpu=cortex-a76 -mattr=+dotprod"
    
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(qmod, target=target, params=params)
    
    dev = tvm.cpu(0)
    module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
    
    predictions = []
    labels = []
    
    for data, label in test_dataset:
        module.set_input("data", data)
        module.run()
        output = module.get_output(0).numpy()
        
        pred = np.argmax(output)
        predictions.append(pred)
        labels.append(label)
    
    accuracy = accuracy_score(labels, predictions)
    print(f"Quantized model accuracy: {accuracy:.4f}")
    
    return accuracy
```

## 5. 参考资料

- [TVM Quantization](https://tvm.apache.org/docs/how_to/deploy/quantization.html)
- [ARM DotProd](https://community.arm.com/arm-community-blogs/b/architectures-and-processors-blog/posts/exploring-the-arm-dot-product-instructions)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
