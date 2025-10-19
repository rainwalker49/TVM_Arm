# TVM 现有 ARM 支持组件清单

## 📊 概述

本文档列出 TVM 代码库中所有与 ARM 平台相关的现有组件，帮助理解 TVM 的 ARM 支持现状。

---

## 🗂️ 文件清单（按目录组织）

### 1. 核心 Target 定义

#### src/target/
```
src/target/parsers/aprofile.cc              # Cortex-A 解析器（已存在）
src/target/parsers/mprofile.cc              # Cortex-M 解析器（已存在）
src/target/llvm/codegen_arm.cc              # ARM LLVM 代码生成（已存在）
```

**状态**: ✅ 完整实现  
**功能**: 
- 解析 ARM target 字符串
- 检测 CPU 特性（NEON, SVE, DotProd等）
- 生成 ARM LLVM IR

---

### 2. ARM Compute Library 集成

#### src/runtime/contrib/arm_compute_lib/
```
acl_runtime.cc                              # ACL 运行时（已存在）
acl_allocator.cc                            # ACL 内存分配器（已存在）
acl_allocator.h                             # ACL 分配器头文件（已存在）
acl_utils.cc                                # ACL 工具函数（已存在）
acl_utils.h                                 # ACL 工具头文件（已存在）
```

**状态**: ✅ 完整实现  
**功能**:
- 集成 ARM Compute Library
- 支持 Conv2D, Dense, Pooling等算子
- 内存管理和张量转换

---

### 3. Tensor Intrinsics

#### python/tvm/tir/tensor_intrin/
```
arm_cpu.py                                  # ARM CPU 内建函数（已存在）
```

**状态**: ✅ 部分实现  
**已实现的 Intrinsics**:
- `get_dotprod_intrin()` - ARMv8.2 DotProd
- `get_i8mm_intrin()` - ARMv8.4 I8MM
- `get_sdot_intrin()` - 有符号点积
- `get_udot_intrin()` - 无符号点积

---

### 4. 测试套件

#### tests/python/
```
tests/python/target/test_arm_target.py      # ARM target 测试（已存在）
tests/python/codegen/test_target_codegen_arm.py  # ARM 代码生成测试（已存在）
```

#### tests/cpp/
```
tests/cpp/target/parsers/aprofile_test.cc   # A-Profile 解析器测试（已存在）
tests/cpp/target/parsers/mprofile_test.cc   # M-Profile 解析器测试（已存在）
```

**状态**: ✅ 完整实现  
**测试覆盖**:
- Target 字符串解析
- CPU 特性检测
- AArch64/ARM32 架构识别
- NEON/SVE/DotProd/I8MM 检测

---

### 5. 构建和 CI

#### docker/
```
docker/Dockerfile.ci_arm                    # ARM CI Docker 镜像（已存在）
docker/install/ubuntu_download_arm_compute_lib_binaries.sh  # ACL 安装脚本（已存在）
```

#### ci/jenkins/
```
ci/jenkins/templates/arm_jenkinsfile.groovy.j2  # ARM Jenkins 模板（已存在）
ci/jenkins/generated/arm_jenkinsfile.groovy     # ARM Jenkins 配置（已存在）
```

#### tests/scripts/
```
tests/scripts/task_config_build_arm.sh      # ARM 构建配置（已存在）
tests/scripts/task_python_arm_compute_library.sh  # ACL 测试脚本（已存在）
```

**状态**: ✅ 完整实现  
**功能**:
- ARM Docker 构建环境
- ARM CI/CD 流程
- 自动化测试

---

## 📈 支持的 ARM 特性

### ✅ 已完全支持

| 特性 | 状态 | 代码位置 |
|------|------|----------|
| AArch64 架构 | ✅ | src/target/parsers/aprofile.cc |
| ARM32 (ARMv7-A) | ✅ | src/target/parsers/aprofile.cc |
| Cortex-M (M0/M3/M4/M7/M33/M55) | ✅ | src/target/parsers/mprofile.cc |
| NEON SIMD | ✅ | src/target/llvm/codegen_arm.cc |
| DotProd (ARMv8.2) | ✅ | python/tvm/tir/tensor_intrin/arm_cpu.py |
| I8MM (ARMv8.4) | ✅ | python/tvm/tir/tensor_intrin/arm_cpu.py |
| SVE | ✅ | src/target/parsers/aprofile.cc |
| FP16 | ✅ | src/target/parsers/aprofile.cc |
| ARM Compute Library | ✅ | src/runtime/contrib/arm_compute_lib/ |

### 🚧 部分支持

| 特性 | 状态 | 缺失组件 |
|------|------|----------|
| CMSIS-NN | 🚧 | 运行时集成 |
| Ethos-U NPU | 🚧 | Vela 集成 |
| BFloat16 | 🚧 | 算子实现 |
| SVE2 | 🚧 | 优化 Pass |
| MVE (Cortex-M55) | 🚧 | 内建函数 |

### ❌ 未支持

| 特性 | 优先级 | 预计工作量 |
|------|--------|-----------|
| ARMv9 SME | P2 | 2-3 周 |
| SVE2.1 | P3 | 1-2 周 |
| CMSIS-NN 完整集成 | P1 | 2-3 周 |
| Ethos-U 完整支持 | P2 | 3-4 周 |

---

## 🔍 关键代码分析

### 1. Target 解析示例

```cpp
// src/target/parsers/aprofile.cc (精简版)
TargetJSON ParseTarget(TargetJSON target) {
  String mtriple = Downcast<String>(target.at("mtriple"));
  
  // 检测 AArch64
  bool is_aarch64 = (mtriple.find("aarch64") != std::string::npos);
  target.Set("is_aarch64", Bool(is_aarch64));
  
  // 检测 NEON
  bool has_neon = is_aarch64;  // AArch64 默认有 NEON
  target.Set("has_neon", Bool(has_neon));
  
  // 检测 DotProd
  Array<String> mattr = GetAttr<Array<String>>(target, "mattr");
  bool has_dotprod = CheckAttr(mattr, "dotprod");
  target.Set("has_dotprod", Bool(has_dotprod));
  
  return target;
}
```

### 2. ACL Runtime 示例

```cpp
// src/runtime/contrib/arm_compute_lib/acl_runtime.cc (精简版)
class ACLRuntime : public JSONRuntimeBase {
 public:
  void Run() override {
    // 1. 准备输入张量
    for (auto& tensor : input_tensors_) {
      tensor->allocator()->allocate();
    }
    
    // 2. 执行 ACL 图
    for (auto& func : functions_) {
      func->run();
    }
    
    // 3. 获取输出
    for (auto& tensor : output_tensors_) {
      // 拷贝到 TVM 内存
    }
  }
};
```

### 3. DotProd Intrinsic 示例

```python
# python/tvm/tir/tensor_intrin/arm_cpu.py (精简版)
def get_dotprod_intrin(dtype="int8"):
    """获取 ARMv8.2 DotProd 内建函数"""
    def intrin_func(ins, outs):
        # 生成 LLVM IR 调用 ARM DotProd 指令
        ib = tvm.tir.ir_builder.create()
        # ... 生成 IR
        return ib.get()
    
    return te.decl_tensor_intrin(
        desc,
        "default",
        intrin_func=intrin_func
    )
```

---

## 📊 代码统计

### 代码行数（估算）
```
ARM Target 定义:        ~2,000 行 (C++)
ARM LLVM CodeGen:       ~1,500 行 (C++)
ARM Compute Library:    ~3,000 行 (C++)
ARM Tensor Intrinsics:  ~500 行 (Python)
ARM 测试:               ~2,000 行 (Python + C++)
ARM CI/CD:              ~500 行 (Shell + Groovy)
-------------------------------------------
总计:                   ~9,500 行
```

### 文件数量
```
核心实现:      8 个文件
测试文件:      4 个文件
构建脚本:      5 个文件
总计:          17 个文件
```

---

## 🎯 支持的 CPU 列表

### Cortex-A 系列（应用处理器）

| CPU | 架构 | 特性 | 典型设备 |
|-----|------|------|----------|
| Cortex-A53 | ARMv8-A | NEON, CRC | Raspberry Pi 3/4 |
| Cortex-A72 | ARMv8-A | NEON, Crypto | Raspberry Pi 4 |
| Cortex-A76 | ARMv8.2-A | DotProd, FP16 | 旗舰手机 |
| Cortex-A78 | ARMv8.2-A | DotProd, I8MM | 旗舰手机 |
| Neoverse-N1 | ARMv8.2-A | SVE, DotProd | 服务器 |
| Neoverse-V1 | ARMv8.4-A | SVE, I8MM, BF16 | 云服务器 |

### Cortex-M 系列（微控制器）

| CPU | 架构 | 特性 | 典型设备 |
|-----|------|------|----------|
| Cortex-M0 | ARMv6-M | - | 低功耗 MCU |
| Cortex-M3 | ARMv7-M | - | STM32 |
| Cortex-M4 | ARMv7E-M | DSP | STM32F4 |
| Cortex-M7 | ARMv7E-M | DSP, FPU | STM32H7 |
| Cortex-M33 | ARMv8-M | DSP, TrustZone | STM32L5 |
| Cortex-M55 | ARMv8.1-M | MVE, Helium | 边缘 AI |

---

## 🛠️ 使用示例

### 编译 ResNet-50 到 ARM

```python
import tvm
from tvm import relay
import numpy as np

# 1. 加载模型
mod, params = relay.frontend.from_onnx(onnx_model)

# 2. 定义 ARM target
target = tvm.target.Target(
    "llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a78 -mattr=+neon,+dotprod,+i8mm"
)

# 3. 编译
with tvm.transform.PassContext(opt_level=3):
    lib = relay.build(mod, target=target, params=params)

# 4. 导出
lib.export_library("resnet50_arm.so")
```

### 使用 ARM Compute Library

```python
# 1. 启用 ACL
target = tvm.target.Target(
    "llvm -mtriple=aarch64-linux-gnu",
    host="llvm -mtriple=aarch64-linux-gnu"
)

# 2. 使用 BYOC 分区
from tvm.relay.op.contrib import arm_compute_lib
mod = arm_compute_lib.partition_for_arm_compute_lib(mod)

# 3. 编译
lib = relay.build(mod, target=target, params=params)
```

---

## 📚 学习路径

### 阶段 1：理解现有实现（1-2 周）
1. 阅读 `src/target/parsers/aprofile.cc`
2. 阅读 `src/target/llvm/codegen_arm.cc`
3. 运行测试 `tests/python/target/test_arm_target.py`
4. 编译简单模型到 ARM

### 阶段 2：扩展功能（2-3 周）
1. 添加新的 CPU 支持
2. 实现新的 Tensor Intrinsics
3. 优化现有算子

### 阶段 3：高级特性（3-4 周）
1. 集成新的外部库
2. 添加 SVE 优化
3. 实现混合精度

---

## ✅ 验证清单

检查 TVM ARM 支持是否正常：

- [ ] 能够解析 ARM target 字符串
- [ ] LLVM 能够生成 ARM 代码
- [ ] 能够在 ARM 设备上运行简单模型
- [ ] ACL 集成正常工作
- [ ] 所有测试通过
- [ ] 性能符合预期

---

## 🔗 相关资源

- **TVM 官方文档**: https://tvm.apache.org/docs/
- **ARM Developer**: https://developer.arm.com/
- **ARM Compute Library**: https://github.com/ARM-software/ComputeLibrary
- **LLVM ARM Backend**: https://llvm.org/docs/CodeGenerator.html

---

**文档版本**: v1.0  
**最后更新**: 2025-01-18  
**统计日期**: 基于 TVM 主分支最新代码
