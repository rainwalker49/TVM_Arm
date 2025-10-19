# 18. ARM 测试套件

## 概述

本文档介绍 TVM ARM 平台的完整测试体系，包括单元测试、集成测试和端到端测试。

## 1. 测试架构

```
ARM Testing Framework
├── Unit Tests (单元测试)
│   ├── Target 解析测试
│   ├── CodeGen 测试
│   └── Runtime 测试
├── Integration Tests (集成测试)
│   ├── 算子正确性测试
│   ├── Pass 测试
│   └── 编译流程测试
└── E2E Tests (端到端测试)
    ├── 模型推理测试
    └── 性能验证测试
```

## 2. C++ 单元测试

### 2.1 Target 解析器测试

```cpp
// tests/cpp/target/parsers/aprofile_test.cc
#include <gtest/gtest.h>
#include <tvm/target/target.h>

namespace tvm {
namespace target {

TEST(ARMTargetTest, ParseCortexA72) {
    Target target = Target("llvm -mcpu=cortex-a72 -mattr=+neon");
    
    EXPECT_EQ(target->kind->name, "llvm");
    EXPECT_TRUE(target->GetAttr<Bool>("has_neon").value());
}

TEST(ARMTargetTest, ParseARMv8) {
    Target target = Target("llvm -mtriple=aarch64-linux-gnu");
    
    EXPECT_TRUE(target->GetAttr<Bool>("is_aarch64").value());
}

TEST(ARMTargetTest, DotProdSupport) {
    Target target = Target("llvm -mcpu=cortex-a76 -mattr=+dotprod");
    
    EXPECT_TRUE(target->GetAttr<Bool>("has_dotprod").value());
}

}  // namespace target
}  // namespace tvm
```

### 2.2 编译并运行

```bash
# 编译测试
cd build
cmake .. -DUSE_LLVM=ON -DBUILD_TESTING=ON
make -j$(nproc)

# 运行测试
ctest --output-on-failure
```

## 3. Python 集成测试

### 3.1 算子正确性测试

```python
# tests/python/relay/test_arm_ops.py
"""ARM 算子正确性测试"""
import tvm
from tvm import relay
import numpy as np

def test_conv2d_arm():
    """测试 ARM Conv2D"""
    
    target = "llvm -mcpu=cortex-a72"
    
    # 构建模型
    data = relay.var("data", shape=(1, 3, 224, 224))
    weight = relay.var("weight", shape=(64, 3, 3, 3))
    conv = relay.nn.conv2d(data, weight, padding=(1, 1))
    func = relay.Function([data, weight], conv)
    
    # 编译
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(func, target=target)
    
    # 准备数据
    data_np = np.random.randn(1, 3, 224, 224).astype("float32")
    weight_np = np.random.randn(64, 3, 3, 3).astype("float32")
    
    # 执行
    dev = tvm.cpu(0)
    module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
    module.set_input("data", data_np)
    module.set_input("weight", weight_np)
    module.run()
    
    # 获取输出
    output = module.get_output(0).numpy()
    
    # 验证形状
    assert output.shape == (1, 64, 224, 224)
    print("✓ Conv2D test passed")

def test_quantized_conv2d():
    """测试量化 Conv2D"""
    
    target = "llvm -mcpu=cortex-a76 -mattr=+dotprod"
    
    # 构建量化模型
    data = relay.var("data", shape=(1, 3, 224, 224), dtype="int8")
    weight = relay.var("weight", shape=(64, 3, 3, 3), dtype="int8")
    
    conv = relay.qnn.op.conv2d(
        data, weight,
        input_zero_point=relay.const(0),
        kernel_zero_point=relay.const(0),
        input_scale=relay.const(0.5),
        kernel_scale=relay.const(0.5),
        padding=(1, 1)
    )
    
    func = relay.Function([data, weight], conv)
    
    # 编译
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(func, target=target)
    
    print("✓ Quantized Conv2D test passed")

if __name__ == "__main__":
    test_conv2d_arm()
    test_quantized_conv2d()
```

### 3.2 NEON 向量化测试

```python
# tests/python/tir/test_arm_vectorize.py
"""ARM NEON 向量化测试"""
import tvm
from tvm import te

def test_neon_vectorize():
    """测试 NEON 向量化"""
    
    n = 1024
    A = te.placeholder((n,), name="A", dtype="float32")
    B = te.placeholder((n,), name="B", dtype="float32")
    C = te.compute((n,), lambda i: A[i] + B[i], name="C")
    
    s = te.create_schedule(C.op)
    
    # 向量化
    xo, xi = s[C].split(C.op.axis[0], factor=4)
    s[C].vectorize(xi)
    
    # 构建
    target = "llvm -mcpu=cortex-a72"
    f = tvm.build(s, [A, B, C], target=target, name="vadd")
    
    # 验证生成的汇编包含 NEON 指令
    asm = f.get_source("asm")
    assert "fadd" in asm.lower() or "vadd" in asm.lower()
    
    print("✓ NEON vectorization test passed")

if __name__ == "__main__":
    test_neon_vectorize()
```

## 4. 端到端模型测试

### 4.1 MobileNetV2 测试

```python
# tests/python/relay/test_arm_mobilenet.py
"""MobileNetV2 端到端测试"""
import tvm
from tvm import relay
import numpy as np

def test_mobilenet_v2():
    """测试 MobileNetV2 编译和推理"""
    
    # 加载模型
    mod, params = relay.testing.mobilenet.get_workload(
        batch_size=1,
        num_classes=1000,
        version="v2"
    )
    
    # 编译
    target = "llvm -mcpu=cortex-a72 -mattr=+neon"
    
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    # 准备输入
    input_shape = (1, 3, 224, 224)
    data = np.random.randn(*input_shape).astype("float32")
    
    # 推理
    dev = tvm.cpu(0)
    module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
    module.set_input("data", data)
    module.run()
    
    # 获取输出
    output = module.get_output(0).numpy()
    
    assert output.shape == (1, 1000)
    print("✓ MobileNetV2 test passed")
    
    # 性能测试
    evaluator = module.module.time_evaluator("run", dev, number=100)
    result = evaluator()
    print(f"  Latency: {result.mean * 1000:.2f} ms")

if __name__ == "__main__":
    test_mobilenet_v2()
```

## 5. 量化模型测试

```python
# tests/python/relay/test_arm_quantization.py
"""INT8 量化测试"""
import tvm
from tvm import relay
from tvm.relay import quantize as qtz

def test_int8_quantization():
    """测试 INT8 量化"""
    
    # 加载 FP32 模型
    mod, params = relay.testing.mobilenet.get_workload()
    
    # 量化配置
    with qtz.qconfig(
        calibrate_mode="kl_divergence",
        weight_scale="max"
    ):
        qmod = qtz.quantize(mod, params)
    
    # 编译
    target = "llvm -mcpu=cortex-a76 -mattr=+dotprod,+i8mm"
    
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(qmod, target=target)
    
    print("✓ INT8 quantization test passed")

if __name__ == "__main__":
    test_int8_quantization()
```

## 6. 测试执行脚本

```bash
# tests/scripts/run_arm_tests.sh
#!/bin/bash

set -e

echo "=== Running ARM Tests ==="

# C++ 测试
echo "Running C++ tests..."
cd build
ctest -R arm --output-on-failure

# Python 测试
echo "Running Python tests..."
cd ..
python3 -m pytest tests/python/relay/test_arm_ops.py -v
python3 -m pytest tests/python/tir/test_arm_vectorize.py -v
python3 -m pytest tests/python/relay/test_arm_mobilenet.py -v

echo "✓ All tests passed"
```

## 7. 覆盖率报告

```bash
# 生成覆盖率报告
cmake .. -DCMAKE_BUILD_TYPE=Debug -DUSE_COVERAGE=ON
make coverage

# 查看报告
genhtml coverage.info -o coverage_report
firefox coverage_report/index.html
```

## 8. 参考资料

- [TVM Testing Guide](https://tvm.apache.org/docs/contribute/testing.html)
- [GoogleTest](https://github.com/google/googletest)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
