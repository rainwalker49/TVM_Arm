# 01 - ARM Target 定义和解析

## 📋 概述

本文档详细说明如何在 TVM 中定义和解析 ARM 目标平台，包括 Cortex-A 和 Cortex-M 系列处理器。

---

## 🎯 核心文件

基于 TVM 现有代码，ARM Target 相关的核心文件：

### 已存在的文件
```
src/target/parsers/aprofile.cc       # Cortex-A 系列解析器
src/target/parsers/mprofile.cc       # Cortex-M 系列解析器  
tests/cpp/target/parsers/aprofile_test.cc
tests/cpp/target/parsers/mprofile_test.cc
```

---

## 🔧 Target 字符串格式

### ARM32 (ARMv7-A)
```python
# 格式 1: 使用 mcpu
target = "llvm -mtriple=arm-linux-gnueabihf -mcpu=cortex-a53"

# 格式 2: 使用 mattr
target = "llvm -mtriple=armv7a-arm-none-eabi -mattr=+neon"

# 格式 3: Python API
from tvm.target import Target
target = Target({
    "kind": "llvm",
    "mtriple": "arm-linux-gnueabihf",
    "mcpu": "cortex-a72",
    "mattr": ["+neon", "+fp-armv8"],
})
```

### ARM64 (AArch64)
```python
# 格式 1: 基础配置
target = "llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a76"

# 格式 2: 高级特性
target = "llvm -mtriple=aarch64-linux-gnu -mcpu=neoverse-n1 -mattr=+sve,+dotprod,+i8mm"

# 格式 3: Python API
target = Target({
    "kind": "llvm",
    "mtriple": "aarch64-linux-gnu",
    "mcpu": "cortex-a78",
    "mattr": ["+sve", "+fp16", "+bf16"],
})
```

### Cortex-M (嵌入式)
```python
# Cortex-M4
target = "llvm -mtriple=thumb-none-eabi -mcpu=cortex-m4 -mattr=+dsp"

# Cortex-M7
target = "llvm -mtriple=thumb-none-eabi -mcpu=cortex-m7 -mattr=+dsp,+fp"

# Cortex-M55 (带 MVE)
target = "llvm -mtriple=thumb-none-eabi -mcpu=cortex-m55 -mattr=+mve"
```

---

## 📐 Target 属性

### 核心属性

| 属性 | 类型 | 说明 | 示例 |
|------|------|------|------|
| `kind` | String | 后端类型 | "llvm" |
| `mtriple` | String | LLVM Target Triple | "aarch64-linux-gnu" |
| `mcpu` | String | CPU 型号 | "cortex-a78" |
| `mattr` | Array[String] | CPU 特性 | ["+neon", "+sve"] |
| `num_cores` | Int | 核心数 | 8 |
| `keys` | Array[String] | 调度 key | ["cpu", "arm_cpu"] |

### ARM 特定特性（mattr）

#### ARMv8.0-A 基础特性
```python
"+neon"      # NEON SIMD（默认开启 AArch64）
"+crc"       # CRC32 指令
"+crypto"    # 加密扩展
"+fp-armv8"  # ARMv8 浮点
```

#### ARMv8.2-A 扩展
```python
"+dotprod"   # 点积指令（INT8）
"+fp16fml"   # FP16 浮点乘加
```

#### ARMv8.4-A 扩展
```python
"+i8mm"      # INT8 矩阵乘法
"+bf16"      # BFloat16 支持
```

#### ARMv8.6-A / ARMv9-A 扩展
```python
"+sve"       # Scalable Vector Extension
"+sve2"      # SVE2
```

---

## 🔍 Target 解析流程

### 1. A-Profile 解析器（aprofile.cc）

```cpp
// 文件: src/target/parsers/aprofile.cc
namespace tvm {
namespace target {
namespace parsers {
namespace aprofile {

TargetJSON ParseTarget(TargetJSON target) {
  // 1. 提取 mtriple
  String mtriple = Downcast<String>(target.at("mtriple"));
  
  // 2. 判断是否 AArch64
  bool is_aarch64 = (mtriple.find("aarch64") != std::string::npos);
  target.Set("is_aarch64", Bool(is_aarch64));
  
  // 3. 解析 CPU 特性
  Array<String> mattr = GetAttr<Array<String>>(target, "mattr");
  
  // 4. 检测 NEON
  bool has_neon = is_aarch64;  // AArch64 默认有 NEON
  if (!is_aarch64) {
    has_neon = CheckAttr(mattr, "neon") || CheckAttr(mattr, "simd");
  }
  target.Set("has_neon", Bool(has_neon));
  
  // 5. 检测 DotProd
  bool has_dotprod = CheckAttr(mattr, "dotprod");
  target.Set("has_dotprod", Bool(has_dotprod));
  
  // 6. 检测 I8MM
  bool has_i8mm = CheckAttr(mattr, "i8mm");
  target.Set("has_i8mm", Bool(has_i8mm));
  
  // 7. 检测 SVE
  bool has_sve = CheckAttr(mattr, "sve");
  target.Set("has_sve", Bool(has_sve));
  
  // 8. 检测 FP16
  bool has_fp16 = CheckAttr(mattr, "fullfp16") || CheckAttr(mattr, "fp16");
  target.Set("has_fp16", Bool(has_fp16));
  
  // 9. 添加调度 keys
  Array<String> keys = {"cpu", "arm_cpu"};
  target.Set("keys", keys);
  
  return target;
}

// 注册解析器
TVM_REGISTER_TARGET_PARSER("llvm", ParseTarget);

}  // namespace aprofile
}  // namespace parsers
}  // namespace target
}  // namespace tvm
```

### 2. M-Profile 解析器（mprofile.cc）

```cpp
// 文件: src/target/parsers/mprofile.cc
namespace tvm {
namespace target {
namespace parsers {
namespace mprofile {

TargetJSON ParseTarget(TargetJSON target) {
  String mcpu = Downcast<String>(target.at("mcpu"));
  
  // Cortex-M55 支持 MVE
  if (mcpu == "cortex-m55" || mcpu == "cortex-m85") {
    target.Set("has_mve", Bool(true));
  }
  
  // Cortex-M4/M7/M33 支持 DSP
  if (mcpu == "cortex-m4" || mcpu == "cortex-m7" || 
      mcpu == "cortex-m33" || mcpu == "cortex-m35p") {
    target.Set("has_dsp", Bool(true));
  }
  
  // 添加 keys
  Array<String> keys = {"cpu", "arm_cpu", "arm_cortex_m"};
  target.Set("keys", keys);
  
  return target;
}

TVM_REGISTER_TARGET_PARSER("llvm", ParseTarget);

}  // namespace mprofile
}  // namespace parsers
}  // namespace target
}  // namespace tvm
```

---

## 🧪 测试用例

### Python 测试

```python
# tests/python/target/test_arm_target.py
import tvm
from tvm.target import Target

def test_aarch64_basic():
    target = Target("llvm -mtriple=aarch64-linux-gnu")
    assert target.kind.name == "llvm"
    assert "arm_cpu" in target.keys
    assert target.attrs.get("is_aarch64", False)

def test_neon_detection():
    # AArch64 默认有 NEON
    target = Target("llvm -mtriple=aarch64-linux-gnu")
    assert target.attrs.get("has_neon", False)
    
    # ARMv7 需要显式指定
    target = Target("llvm -mtriple=arm-linux-gnueabihf -mattr=+neon")
    assert target.attrs.get("has_neon", False)

def test_dotprod():
    target = Target("llvm -mtriple=aarch64-linux-gnu -mattr=+dotprod")
    assert target.attrs.get("has_dotprod", False)

def test_sve():
    target = Target("llvm -mtriple=aarch64-linux-gnu -mattr=+sve")
    assert target.attrs.get("has_sve", False)

def test_cortex_m():
    target = Target("llvm -mtriple=thumb-none-eabi -mcpu=cortex-m55")
    assert "arm_cortex_m" in target.keys
    assert target.attrs.get("has_mve", False)
```

### C++ 测试

```cpp
// tests/cpp/target/parsers/aprofile_test.cc
TEST_F(AProfileParser, IsAArch64) {
  TargetJSON target = ParseTarget("llvm -mtriple=aarch64-linux-gnu");
  ASSERT_EQ(Downcast<Bool>(target.at("is_aarch64")), true);
}

TEST_F(AProfileParser, HasNEON) {
  TargetJSON target = ParseTarget("llvm -mtriple=aarch64-linux-gnu");
  ASSERT_EQ(Downcast<Bool>(target.at("has_neon")), true);
}

TEST_F(AProfileParser, DotProd) {
  TargetJSON target = ParseTarget("llvm -mtriple=aarch64-linux-gnu -mattr=+dotprod");
  ASSERT_EQ(Downcast<Bool>(target.at("has_dotprod")), true);
}
```

---

## 📊 常见 CPU 配置

### Cortex-A 系列

| CPU | mtriple | mcpu | 关键特性 |
|-----|---------|------|----------|
| Cortex-A53 | aarch64-linux-gnu | cortex-a53 | neon, crc |
| Cortex-A72 | aarch64-linux-gnu | cortex-a72 | neon, crc, crypto |
| Cortex-A76 | aarch64-linux-gnu | cortex-a76 | neon, dotprod, fp16 |
| Cortex-A78 | aarch64-linux-gnu | cortex-a78 | neon, dotprod, i8mm, sve |
| Neoverse-N1 | aarch64-linux-gnu | neoverse-n1 | neon, dotprod, sve |
| Neoverse-V1 | aarch64-linux-gnu | neoverse-v1 | neon, dotprod, i8mm, sve, bf16 |

### Cortex-M 系列

| CPU | mtriple | mcpu | 关键特性 |
|-----|---------|------|----------|
| Cortex-M0 | thumb-none-eabi | cortex-m0 | - |
| Cortex-M4 | thumb-none-eabi | cortex-m4 | dsp |
| Cortex-M7 | thumb-none-eabi | cortex-m7 | dsp, fp |
| Cortex-M33 | thumb-none-eabi | cortex-m33 | dsp, trustzone |
| Cortex-M55 | thumb-none-eabi | cortex-m55 | dsp, mve, helium |

---

## 🛠️ 实现步骤

如果从零开始实现 ARM Target 定义：

### Step 1: 创建解析器文件
```bash
mkdir -p src/target/parsers
touch src/target/parsers/aprofile.cc
touch src/target/parsers/mprofile.cc
```

### Step 2: 实现基础解析
```cpp
// 在 aprofile.cc 中
#include <tvm/target/target.h>

namespace tvm {
namespace target {
namespace parsers {
namespace aprofile {

TargetJSON ParseTarget(TargetJSON target) {
  // 1. 提取 mtriple
  // 2. 判断架构（ARM32 vs AArch64）
  // 3. 解析 CPU 特性（mattr）
  // 4. 添加调度 keys
  // 5. 返回增强后的 target
  return target;
}

TVM_REGISTER_TARGET_PARSER("llvm", ParseTarget);

}  // namespace aprofile
}  // namespace parsers
}  // namespace target
}  // namespace tvm
```

### Step 3: 更新 CMakeLists.txt
```cmake
# src/target/CMakeLists.txt
file(GLOB TARGET_SRCS
  ...
  parsers/aprofile.cc
  parsers/mprofile.cc
)
```

### Step 4: 添加测试
```python
# tests/python/target/test_arm_target.py
import tvm

def test_arm_target():
    target = tvm.target.Target("llvm -mtriple=aarch64-linux-gnu")
    assert "arm_cpu" in target.keys
```

### Step 5: 编译验证
```bash
mkdir build && cd build
cmake .. -DUSE_LLVM=ON
make -j8
```

---

## 📚 参考资料

### ARM 官方文档
- [ARM Architecture Reference Manual](https://developer.arm.com/documentation/ddi0487/latest)
- [Cortex-A Series Programmer's Guide](https://developer.arm.com/documentation/den0024/latest)
- [NEON Programmer's Guide](https://developer.arm.com/documentation/den0018/latest)

### LLVM 文档
- [LLVM ARM Backend](https://llvm.org/docs/CodeGenerator.html#target-triple)
- [ARM Target Features](https://llvm.org/docs/LangRef.html#target-triple)

### TVM 相关
- [TVM Target System](https://tvm.apache.org/docs/reference/api/python/target.html)
- [TVM LLVM Backend](https://tvm.apache.org/docs/arch/index.html)

---

## ✅ 验收标准

- [ ] 能够正确解析 ARM32 和 AArch64 target 字符串
- [ ] 正确识别 CPU 特性（NEON, SVE, DotProd等）
- [ ] 通过所有单元测试
- [ ] 支持所有主流 Cortex-A/M CPU

---

**文档版本**: v1.0  
**最后更新**: 2025-01-18
