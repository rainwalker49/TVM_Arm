# 28. 常见问题排查

## 概述

本文档汇总 TVM ARM 平台开发和部署中的常见问题及解决方案。

## 1. 编译问题

### 1.1 Target 解析失败

**问题**：
```
TVMError: Target "llvm -mcpu=cortex-a72" parse failed
```

**原因**：
- LLVM 版本不支持该 CPU
- Target 字符串格式错误

**解决方案**：
```python
# 检查 LLVM 支持的 CPU
import subprocess
result = subprocess.run(
    ["llc", "--version"],
    capture_output=True, text=True
)
print(result.stdout)

# 使用通用 ARMv8 target
target = "llvm -mtriple=aarch64-linux-gnu -mattr=+neon"

# 或检查 TVM 支持
import tvm
print(tvm.target.Target("llvm").keys)
```

### 1.2 交叉编译链接错误

**问题**：
```
undefined reference to `__stack_chk_guard'
```

**原因**：
- 缺少 sysroot
- 链接库路径不正确

**解决方案**：
```bash
# 设置 sysroot
export SYSROOT=/path/to/aarch64-sysroot

# 编译时指定
cmake .. \
    -DCMAKE_TOOLCHAIN_FILE=../cmake/arm-toolchain.cmake \
    -DCMAKE_SYSROOT=$SYSROOT \
    -DCMAKE_FIND_ROOT_PATH=$SYSROOT

# 静态链接
cmake .. -DBUILD_STATIC_RUNTIME=ON
```

### 1.3 NEON 指令未生成

**问题**：
编译后的代码没有使用 NEON 指令

**检查**：
```python
import tvm
from tvm import te

# 查看生成的汇编
n = te.var("n")
A = te.placeholder((n,), name="A")
B = te.compute((n,), lambda i: A[i] * 2.0, name="B")

s = te.create_schedule(B.op)
s[B].vectorize(B.op.axis[0])

target = "llvm -mcpu=cortex-a72 -mattr=+neon"
f = tvm.build(s, [A, B], target=target)

# 查看汇编
asm = f.get_source("asm")
print(asm)

# 应该包含 NEON 指令如 "fadd v0.4s"
assert "fadd" in asm.lower()
```

**解决方案**：
- 确保 target 包含 `+neon`
- 检查向量化是否应用
- 使用 `-O3` 优化级别

## 2. 运行时问题

### 2.1 模型加载失败

**问题**：
```
OSError: libtvm_runtime.so: cannot open shared object file
```

**解决方案**：
```bash
# 方式 1: 设置 LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/path/to/tvm/build:$LD_LIBRARY_PATH

# 方式 2: 使用 RPATH
cmake .. -DCMAKE_INSTALL_RPATH=/path/to/tvm/build

# 方式 3: 静态链接
lib.export_library("model.so", fcompile=lambda src, dst: 
    subprocess.run(["g++", src, "-o", dst, "-static"]))
```

### 2.2 推理结果错误

**问题**：
推理输出全为 NaN 或异常值

**检查清单**：
```python
# 1. 检查输入数据类型
input_data = input_data.astype("float32")

# 2. 检查输入归一化
print(f"Input range: [{input_data.min()}, {input_data.max()}]")

# 3. 检查参数是否加载
print(f"Params loaded: {len(params)}")

# 4. 对比 CPU 和 ARM 输出
target_cpu = "llvm"
target_arm = "llvm -mcpu=cortex-a72"

lib_cpu = relay.build(mod, target=target_cpu, params=params)
lib_arm = relay.build(mod, target=target_arm, params=params)

# 运行并比较
output_cpu = run_inference(lib_cpu, input_data)
output_arm = run_inference(lib_arm, input_data)

import numpy as np
np.testing.assert_allclose(output_cpu, output_arm, rtol=1e-4)
```

### 2.3 QEMU 运行失败

**问题**：
```
qemu: uncaught target signal 11 (Segmentation fault)
```

**解决方案**：
```bash
# 1. 增加栈大小
qemu-aarch64-static -s 8388608 ./program

# 2. 使用正确的 sysroot
qemu-aarch64-static -L /usr/aarch64-linux-gnu ./program

# 3. 检查共享库
qemu-aarch64-static -E LD_LIBRARY_PATH=/path/to/libs ./program

# 4. 调试模式
qemu-aarch64-static -g 1234 ./program
# 然后用 gdb 连接
gdb-multiarch
(gdb) target remote localhost:1234
```

## 3. 性能问题

### 3.1 性能不达预期

**诊断步骤**：

```python
# 1. 检查 CPU 特性
import subprocess
result = subprocess.run(
    ["cat", "/proc/cpuinfo"],
    capture_output=True, text=True
)
print(result.stdout)

# 2. 检查编译选项
print(lib.get_source())

# 3. 性能分析
import tvm
from tvm.contrib import graph_executor

module = graph_executor.GraphModule(lib["default"](dev))
module.set_input("data", input_data)

# 启用性能分析
import os
os.environ["TVM_BIND_THREADS"] = "1"
os.environ["TVM_NUM_THREADS"] = "4"

# 运行并分析
ftimer = module.module.time_evaluator("run", dev, number=10, repeat=3)
prof_res = ftimer()

print(f"Mean: {prof_res.mean * 1000:.2f} ms")
print(f"Std: {prof_res.std * 1000:.2f} ms")
```

**常见原因**：
1. **未启用 NEON**：检查 target 配置
2. **未进行调优**：使用 AutoTVM
3. **线程数不对**：设置 `TVM_NUM_THREADS`
4. **缓存未优化**：调整分块大小

### 3.2 内存占用过高

**诊断**：
```python
# 监控内存使用
import psutil
import os

process = psutil.Process(os.getpid())

# 推理前
mem_before = process.memory_info().rss / 1024 / 1024
print(f"Memory before: {mem_before:.2f} MB")

# 推理
module.run()

# 推理后
mem_after = process.memory_info().rss / 1024 / 1024
print(f"Memory after: {mem_after:.2f} MB")
print(f"Increase: {mem_after - mem_before:.2f} MB")
```

**解决方案**：
```python
# 1. 启用内存规划
with tvm.transform.PassContext(opt_level=3, config={
    "relay.backend.use_auto_scheduler": True,
    "tir.disable_vectorize": False
}):
    lib = relay.build(mod, target=target, params=params)

# 2. 量化模型
from tvm.relay import quantize as qtz
with qtz.qconfig():
    qmod = qtz.quantize(mod, params)

# 3. 使用 VM (减少内存拷贝)
from tvm.runtime import vm
vm_exec = vm.VirtualMachine(lib, dev)
```

## 4. 量化问题

### 4.1 量化精度下降严重

**问题**：
量化后精度从 75% 降到 50%

**诊断**：
```python
# 1. 检查校准数据
print(f"Calibration samples: {len(calibration_dataset)}")
print(f"Data range: [{min_val}, {max_val}]")

# 2. 分层精度分析
from tvm.relay.quantize import QuantizeContext

with QuantizeContext() as qctx:
    # 记录每层量化参数
    qmod = quantize(mod, params)
    
    # 检查每层的 scale/zero_point
    for node in qmod["main"].body:
        if hasattr(node, "attrs"):
            print(f"{node.op.name}: scale={node.attrs.scale}")

# 3. 对比 FP32 和 INT8 各层输出
def compare_layer_outputs(fp32_mod, int8_mod):
    # 插入钩子收集中间层输出
    pass
```

**解决方案**：
```python
# 1. 增加校准数据
calibration_dataset = load_more_data(num_samples=1000)

# 2. 使用更好的校准方法
with qtz.qconfig(calibrate_mode="kl_divergence"):  # 代替 "global_scale"
    qmod = qtz.quantize(mod, params)

# 3. 跳过敏感层
with qtz.qconfig(skip_conv_layers=[0, -1]):  # 跳过首尾层
    qmod = qtz.quantize(mod, params)

# 4. Per-channel 量化
with qtz.qconfig(weight_scale="channel"):
    qmod = qtz.quantize(mod, params)
```

### 4.2 量化推理速度慢

**问题**：
INT8 模型比 FP32 还慢

**检查**：
```python
# 1. 确认使用了 DotProd/I8MM
target = "llvm -mcpu=cortex-a76 -mattr=+dotprod,+i8mm"

# 2. 检查生成的指令
asm = lib.get_source("asm")
assert "sdot" in asm or "smmla" in asm

# 3. 检查是否真的量化了
print(relay.quantize.get_quantization_info(qmod))
```

## 5. 调优问题

### 5.1 AutoTVM 调优很慢

**优化策略**：
```python
# 1. 减少 trial 数量
tuner.tune(n_trial=500)  # 代替 2000

# 2. 使用更快的 tuner
from tvm.autotvm.tuner import RandomTuner
tuner = RandomTuner(task)  # 代替 XGBTuner

# 3. 并行调优
measure_option = autotvm.measure_option(
    builder=autotvm.LocalBuilder(build_func="ndk", n_parallel=4),
    runner=autotvm.LocalRunner(number=10, repeat=1)
)

# 4. 使用历史记录
with autotvm.apply_history_best("history.log"):
    tuner.tune(n_trial=200)
```

### 5.2 调优结果无效

**问题**：
使用调优记录后性能没有提升

**检查**：
```python
# 1. 验证日志文件
with open("tuning.log") as f:
    lines = f.readlines()
    print(f"Total records: {len(lines)}")
    
    # 检查是否有有效记录
    valid = sum(1 for line in lines if "error" not in line.lower())
    print(f"Valid records: {valid}")

# 2. 确认 target 一致
# 调优时的 target 必须和编译时一致

# 3. 手动应用最佳配置
from tvm import autotvm

@autotvm.register_topi_compute("conv2d.arm")
def conv2d_arm(cfg, data, kernel, strides, padding):
    # 使用最佳配置
    cfg.define_split("tile_y", cfg.axis(1), num_outputs=2)
    cfg.define_split("tile_x", cfg.axis(2), num_outputs=2)
    # ...
```

## 6. 部署问题

### 6.1 Android 部署失败

**问题**：
```
java.lang.UnsatisfiedLinkError: dlopen failed
```

**解决方案**：
```bash
# 1. 检查 ABI 匹配
ls app/src/main/jniLibs/
# 应该有: arm64-v8a/ armeabi-v7a/

# 2. 检查依赖库
adb shell
cd /data/data/com.example.app/lib
ls -la
# 应该有 libtvm_runtime.so

# 3. 检查权限
chmod +x libtvm_runtime.so

# 4. 添加到 build.gradle
android {
    packagingOptions {
        pickFirst 'lib/arm64-v8a/libtvm_runtime.so'
        pickFirst 'lib/armeabi-v7a/libtvm_runtime.so'
    }
}
```

## 7. 调试技巧

### 7.1 启用详细日志

```python
# Python
import logging
logging.basicConfig(level=logging.DEBUG)

# TVM 日志
import tvm
tvm.set_verbosity(10)  # 0-10, 10 最详细
```

```bash
# 环境变量
export TVM_LOG_DEBUG=1
export DMLC_LOG_LEVEL=DEBUG
```

### 7.2 使用 GDB 调试

```bash
# ARM 设备上
gdbserver :1234 ./program

# 主机上
gdb-multiarch
(gdb) target remote device_ip:1234
(gdb) break tvm::runtime::GraphExecutor::Run
(gdb) continue
```

## 8. 参考资料

- [TVM Discuss Forum](https://discuss.tvm.apache.org/)
- [TVM GitHub Issues](https://github.com/apache/tvm/issues)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
