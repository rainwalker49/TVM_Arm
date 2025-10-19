# 27. ARM 架构参考

## 概述

本文档提供 ARM 架构的技术参考，包括指令集、寄存器和性能特性。

## 1. ARM 架构版本

### 1.1 架构演进

```
ARM Architecture Evolution
├── ARMv7-A (2004)
│   ├── Cortex-A5/A7/A8/A9/A15/A17
│   ├── 32-bit
│   └── NEON (Advanced SIMD)
├── ARMv8-A (2011)
│   ├── AArch64 (64-bit)
│   ├── AArch32 (兼容模式)
│   ├── Cortex-A35/A53/A55/A57/A72/A73/A75/A76
│   └── NEON, Crypto, FP16
├── ARMv8.2-A (2016)
│   ├── FP16 arithmetic
│   ├── DotProd (INT8)
│   └── Cortex-A75/A76
├── ARMv8.4-A (2017)
│   ├── DotProd mandatory
│   ├── FP16 improvements
│   └── Cortex-A76/A77
├── ARMv8.6-A (2019)
│   ├── BFloat16 (BF16)
│   ├── I8MM (INT8 matrix multiply)
│   └── Neoverse-V1/N2
└── ARMv9-A (2021)
    ├── SVE2
    ├── TME (Transactional Memory)
    └── Cortex-A510/A710/A715/X1/X2/X3
```

### 1.2 处理器型号

```python
# ARM Processor Database
arm_processors = {
    # Cortex-A 系列 (高性能)
    "cortex-a53": {
        "arch": "ARMv8-A",
        "bits": 64,
        "features": ["neon", "fp16"],
        "cache": {"L1": "32KB", "L2": "256KB-2MB"},
        "typical_freq": "1.0-2.0 GHz"
    },
    "cortex-a72": {
        "arch": "ARMv8-A",
        "bits": 64,
        "features": ["neon", "fp16", "crypto"],
        "cache": {"L1": "48KB", "L2": "512KB-4MB"},
        "typical_freq": "1.5-2.5 GHz"
    },
    "cortex-a76": {
        "arch": "ARMv8.2-A",
        "bits": 64,
        "features": ["neon", "fp16", "dotprod", "crypto"],
        "cache": {"L1": "64KB", "L2": "256KB-512KB"},
        "typical_freq": "2.0-3.0 GHz"
    },
    "neoverse-n1": {
        "arch": "ARMv8.2-A",
        "bits": 64,
        "features": ["neon", "fp16", "dotprod", "i8mm"],
        "cache": {"L1": "64KB", "L2": "512KB-1MB", "L3": "up to 32MB"},
        "typical_freq": "2.0-3.3 GHz"
    },
    "neoverse-v1": {
        "arch": "ARMv8.4-A",
        "bits": 64,
        "features": ["sve", "bf16", "i8mm", "fp16"],
        "sve_width": "256-bit",
        "cache": {"L1": "64KB", "L2": "1MB", "L3": "up to 64MB"},
        "typical_freq": "2.0-3.4 GHz"
    },
    
    # Cortex-M 系列 (微控制器)
    "cortex-m0": {
        "arch": "ARMv6-M",
        "bits": 32,
        "features": [],
        "cache": None,
        "typical_freq": "up to 50 MHz"
    },
    "cortex-m4": {
        "arch": "ARMv7E-M",
        "bits": 32,
        "features": ["dsp"],
        "cache": None,
        "typical_freq": "up to 200 MHz"
    },
    "cortex-m55": {
        "arch": "ARMv8.1-M",
        "bits": 32,
        "features": ["mve", "dsp", "fp"],
        "cache": "Optional",
        "typical_freq": "up to 800 MHz"
    }
}
```

## 2. NEON 指令集

### 2.1 NEON 寄存器

```
NEON Registers (ARMv8)
├── 32 x 128-bit registers (V0-V31)
├── Access modes:
│   ├── Vn.16B (16 x uint8)
│   ├── Vn.8H (8 x uint16)
│   ├── Vn.4S (4 x uint32)
│   ├── Vn.2D (2 x uint64)
│   ├── Vn.4H (4 x float16)
│   └── Vn.4S (4 x float32)
└── Scalar access: Sn, Dn, Qn
```

### 2.2 常用 NEON 指令

```assembly
# 算术运算
FADD  v0.4s, v1.4s, v2.4s    # 4x float32 加法
FMUL  v0.4s, v1.4s, v2.4s    # 4x float32 乘法
FMLA  v0.4s, v1.4s, v2.4s    # 乘加 (v0 += v1 * v2)

# 整数运算
ADD   v0.16b, v1.16b, v2.16b # 16x uint8 加法
MUL   v0.4s, v1.4s, v2.4s    # 4x uint32 乘法
SMAX  v0.4s, v1.4s, v2.4s    # 4x int32 最大值

# 加载/存储
LD1   {v0.4s}, [x0]          # 加载 4x float32
ST1   {v0.4s}, [x0]          # 存储 4x float32
LDP   q0, q1, [x0]           # 加载 2x 128-bit

# DotProd (ARMv8.2+)
SDOT  v0.4s, v1.16b, v2.16b  # INT8 点积
UDOT  v0.4s, v1.16b, v2.16b  # UINT8 点积

# I8MM (ARMv8.6+)
SMMLA v0.4s, v1.16b, v2.16b  # INT8 矩阵乘法
```

## 3. SVE 指令集

### 3.1 SVE 特性

```
SVE (Scalable Vector Extension)
├── 可变长度向量 (128-2048 bits)
├── 谓词寄存器 (Predicate registers)
├── 长度无关的代码
└── ARMv8.2+ (SVE), ARMv9+ (SVE2)
```

### 3.2 SVE 示例

```assembly
# 向量加法 (长度无关)
FADD  z0.s, p0/m, z0.s, z1.s  # 向量加法 (谓词 p0)

# 谓词操作
WHILELT p0.s, x0, x1          # 生成谓词
PTEST   p0, p1.b              # 测试谓词

# 加载/存储 (谓词化)
LD1W  {z0.s}, p0/z, [x0]      # 谓词加载
ST1W  {z0.s}, p0, [x0]        # 谓词存储
```

## 4. 缓存架构

### 4.1 缓存层次

```python
# Cortex-A72 缓存配置示例
cache_config = {
    "L1_instruction": {
        "size": "48 KB",
        "associativity": 3,
        "line_size": 64  # bytes
    },
    "L1_data": {
        "size": "32 KB",
        "associativity": 2,
        "line_size": 64
    },
    "L2_unified": {
        "size": "512 KB - 4 MB",
        "associativity": 16,
        "line_size": 64,
        "shared": "per-core or cluster"
    },
    "L3_shared": {
        "size": "up to 32 MB",  # SoC dependent
        "associativity": 16,
        "line_size": 64,
        "shared": "all cores"
    }
}
```

### 4.2 缓存优化技巧

```python
# 缓存友好的矩阵乘法
def cache_friendly_gemm(M, N, K, L1_size=32*1024):
    """根据 L1 缓存大小选择分块"""
    
    # 计算最优分块大小
    # 3 matrices in L1: A_tile, B_tile, C_tile
    # A: mc x kc, B: kc x nc, C: mc x nc
    # Total: mc*kc + kc*nc + mc*nc elements
    
    # 简化假设: mc = nc = tile_size
    tile_size = int((L1_size / 3 / 4) ** 0.5)  # 4 bytes per float32
    tile_size = min(tile_size, 256)  # 最大 256
    
    print(f"Optimal tile size: {tile_size}")
    
    return tile_size
```

## 5. 性能计数器

### 5.1 PMU 事件

```python
# ARM PMU 事件
pmu_events = {
    # 周期和指令
    "CPU_CYCLES": 0x11,
    "INST_RETIRED": 0x08,
    "INST_SPEC": 0x1B,
    
    # 缓存事件
    "L1D_CACHE": 0x04,
    "L1D_CACHE_REFILL": 0x03,
    "L1I_CACHE": 0x14,
    "L1I_CACHE_REFILL": 0x01,
    "L2D_CACHE": 0x16,
    "L2D_CACHE_REFILL": 0x17,
    
    # 分支预测
    "BR_PRED": 0x12,
    "BR_MIS_PRED": 0x10,
    
    # 内存
    "MEM_ACCESS": 0x13,
    "BUS_ACCESS": 0x19,
    
    # NEON/FP
    "VFP_SPEC": 0x75,
    "ASE_SPEC": 0x74  # Advanced SIMD
}
```

### 5.2 读取性能计数器

```c
// C 代码读取 PMU
#include <stdint.h>

uint64_t read_cycle_counter() {
    uint64_t val;
    asm volatile("mrs %0, pmccntr_el0" : "=r"(val));
    return val;
}

void enable_pmu() {
    uint64_t val = 1;
    asm volatile("msr pmcr_el0, %0" : : "r"(val));
}
```

## 6. TVM Target 字符串

### 6.1 常用配置

```python
# TVM Target 配置示例
target_configs = {
    # Raspberry Pi 4 (Cortex-A72)
    "rpi4": "llvm -mcpu=cortex-a72 -mattr=+neon,+fp-armv8,+crypto",
    
    # Jetson Nano (Cortex-A57)
    "jetson-nano": "llvm -mcpu=cortex-a57 -mattr=+neon",
    
    # AWS Graviton 2 (Neoverse-N1)
    "graviton2": "llvm -mcpu=neoverse-n1 -mattr=+neon,+fp16,+dotprod,+crypto",
    
    # AWS Graviton 3 (Neoverse-V1)
    "graviton3": "llvm -mcpu=neoverse-v1 -mattr=+sve,+bf16,+i8mm",
    
    # Generic ARMv8
    "armv8": "llvm -mtriple=aarch64-linux-gnu -mattr=+neon",
    
    # ARMv8.2 with DotProd
    "armv8.2": "llvm -mtriple=aarch64-linux-gnu -mattr=+neon,+dotprod,+fp16"
}
```

## 7. 参考资料

- [ARM Architecture Reference Manual](https://developer.arm.com/documentation/)
- [ARM NEON Programmer's Guide](https://developer.arm.com/architectures/instruction-sets/simd-isas/neon)
- [ARM Cortex-A Series](https://developer.arm.com/ip-products/processors/cortex-a)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
