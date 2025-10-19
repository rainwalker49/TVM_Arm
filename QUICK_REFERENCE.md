# ARM 支持快速参考卡

## 🚀 快速开始

### 编译到 ARM64
```bash
# Python
python -c "
import tvm
from tvm import relay

target = tvm.target.Target('llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a78')
# ... 编译代码
"
```

### 编译到 ARM32
```bash
target = tvm.target.Target('llvm -mtriple=arm-linux-gnueabihf -mcpu=cortex-a53 -mattr=+neon')
```

---

## 📋 常用 Target 配置

| 设备 | Target 字符串 |
|------|--------------|
| Raspberry Pi 4 | `llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a72` |
| Raspberry Pi 3 | `llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a53` |
| Jetson Nano | `llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a57` |
| Android 旗舰 | `llvm -mtriple=aarch64-linux-android -mcpu=cortex-a78 -mattr=+dotprod,+i8mm` |
| STM32H7 (M7) | `llvm -mtriple=thumb-none-eabi -mcpu=cortex-m7 -mattr=+dsp,+fp` |

---

## 🎯 CPU 特性速查

| 特性 | mattr | 最低架构 | 用途 |
|------|-------|----------|------|
| NEON | `+neon` | ARMv7-A | SIMD 加速 |
| DotProd | `+dotprod` | ARMv8.2-A | INT8 推理 |
| I8MM | `+i8mm` | ARMv8.4-A | INT8 GEMM |
| SVE | `+sve` | ARMv8.2-A | 可伸缩向量 |
| FP16 | `+fullfp16` | ARMv8.2-A | 半精度 |
| BF16 | `+bf16` | ARMv8.6-A | Brain Float |

---

## 📁 关键文件位置

```
ARM Target 定义:     src/target/parsers/aprofile.cc
ARM CodeGen:         src/target/llvm/codegen_arm.cc
ARM Intrinsics:      python/tvm/tir/tensor_intrin/arm_cpu.py
ARM Compute Lib:     src/runtime/contrib/arm_compute_lib/
ARM 测试:            tests/python/target/test_arm_target.py
```

---

## 🐛 常见问题

### Q1: 如何检查是否支持 DotProd？
```python
target = tvm.target.Target("llvm -mtriple=aarch64-linux-gnu -mattr=+dotprod")
print(target.attrs.get("has_dotprod"))  # True
```

### Q2: 如何启用 ARM Compute Library？
```bash
# CMake 配置
cmake .. -DUSE_ARM_COMPUTE_LIB=ON -DARM_COMPUTE_LIB_HOME=/path/to/acl
```

### Q3: 如何交叉编译？
```bash
# 设置工具链
export CC=aarch64-linux-gnu-gcc
export CXX=aarch64-linux-gnu-g++

# CMake
cmake .. -DCMAKE_TOOLCHAIN_FILE=cmake/modules/contrib/ARM.cmake
```

---

## 📞 获取帮助

- **文档**: [Arm_support/README.md](README.md)
- **TODO**: [Arm_support/TODO_LIST.md](TODO_LIST.md)
- **现状**: [Arm_support/EXISTING_ARM_SUPPORT.md](EXISTING_ARM_SUPPORT.md)

---

**版本**: v1.0
