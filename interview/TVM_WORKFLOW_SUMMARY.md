# TVM AI 编译器核心问题总结

## 📋 三个核心问题

### ❓ 问题 1: TVM 开发 AI 编译器的主要流程？
### ❓ 问题 2: TVM 编译时的工作步骤和内容？
### ❓ 问题 3: 不使用 LLVM 能否创建 ARM AI 编译器？

---

## 🎯 问题 1: TVM 开发 AI 编译器的主要流程

### 六大阶段流程图

```
┌──────────────────────────────────────────────────────────────┐
│                 TVM AI 编译器开发主流程                         │
└──────────────────────────────────────────────────────────────┘

Phase 1: 模型导入（Frontend Import）
┌─────────────────────────────────────────────────────────────┐
│ PyTorch/TensorFlow/ONNX → TVM Relay IR                     │
│ • 解析模型结构                                               │
│ • 算子映射（torch.nn.Conv2d → relay.nn.conv2d）             │
│ • 提取权重参数                                               │
└─────────────────────────────────────────────────────────────┘
                          ↓

Phase 2: 图优化（Graph Optimization）
┌─────────────────────────────────────────────────────────────┐
│ Relay IR → 优化后的 Relay IR                                │
│ • 算子融合（Conv+BN+ReLU → Fused）                           │
│ • 常量折叠（2*3 → 6）                                        │
│ • 死代码消除                                                 │
│ • 布局转换（NCHW ↔ NHWC）                                   │
└─────────────────────────────────────────────────────────────┘
                          ↓

Phase 3: 降低到 TIR（Lowering）
┌─────────────────────────────────────────────────────────────┐
│ Relay IR → TIR (Tensor IR)                                 │
│ • 算子具体化（Conv2d → 循环嵌套）                            │
│ • 内存布局确定                                               │
│ • 数据类型确定                                               │
└─────────────────────────────────────────────────────────────┘
                          ↓

Phase 4: 调度优化（Scheduling）
┌─────────────────────────────────────────────────────────────┐
│ TIR → 优化后的 TIR                                          │
│ • Tiling（分块）                                             │
│ • Vectorization（向量化）                                    │
│ • Parallelization（并行化）                                 │
│ • Loop Reordering（循环重排）                               │
└─────────────────────────────────────────────────────────────┘
                          ↓

Phase 5: 代码生成（Code Generation）
┌─────────────────────────────────────────────────────────────┐
│ TIR → 目标平台代码                                           │
│ • LLVM Backend → ARM/x86 机器码                             │
│ • CUDA Backend → GPU Kernel                                 │
│ • C Backend → C 代码                                         │
└─────────────────────────────────────────────────────────────┘
                          ↓

Phase 6: Runtime 执行（Execution）
┌─────────────────────────────────────────────────────────────┐
│ 编译产物 → 推理执行                                           │
│ • 模块加载                                                   │
│ • 内存管理                                                   │
│ • Kernel 调度执行                                            │
└─────────────────────────────────────────────────────────────┘
```

### 关键代码示例

```python
import tvm
from tvm import relay

# Phase 1: 导入模型
mod, params = relay.frontend.from_pytorch(model, input_shape)

# Phase 2: 图优化
with tvm.transform.PassContext(opt_level=3):
    mod = relay.transform.FuseOps()(mod)
    mod = relay.transform.FoldConstant()(mod)

# Phase 3-5: 编译（自动完成 Lower + Schedule + CodeGen）
target = "llvm -mtriple=aarch64-linux-gnu"
lib = relay.build(mod, target=target, params=params)

# Phase 6: 执行
dev = tvm.cpu(0)
module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
module.set_input("input", input_data)
module.run()
output = module.get_output(0).numpy()
```

---

## 🔧 问题 2: TVM 编译时的详细工作步骤

### 7 大核心步骤

| 步骤 | 输入 | 输出 | 主要工作 |
|-----|------|------|---------|
| **Step 1: 前端解析** | PyTorch/TF/ONNX | Relay IR | 算子映射、权重提取 |
| **Step 2: Relay 优化** | Relay IR | 优化的 Relay IR | 图级优化 Pass |
| **Step 3: Lowering** | Relay IR | TIR | 算子具体化 |
| **Step 4: Schedule** | TIR | 优化的 TIR | 循环变换、硬件映射 |
| **Step 5: 自动调优** | TIR + 搜索空间 | 最优 Schedule | AutoTVM/Meta Schedule |
| **Step 6: CodeGen** | TIR | 机器码/C代码 | 后端代码生成 |
| **Step 7: Runtime** | 编译产物 | 推理结果 | 加载、执行、内存管理 |

---

### Step 1: 前端解析 - 详细内容

```python
# 1.1 PyTorch 模型导入
import torch
import torchvision
from tvm import relay

model = torchvision.models.resnet18(pretrained=True).eval()
input_shape = [1, 3, 224, 224]
input_data = torch.randn(input_shape)
scripted_model = torch.jit.trace(model, input_data)

# 转换为 Relay IR
mod, params = relay.frontend.from_pytorch(
    scripted_model, 
    [("input0", input_shape)]
)

# 工作内容：
# ✅ 解析 TorchScript 中间表示
# ✅ 映射算子：torch.nn.Conv2d → relay.nn.conv2d
# ✅ 提取权重：model.state_dict() → params
# ✅ 构建计算图：生成 Relay Function
```

**Relay IR 示例**：
```python
# 查看生成的 Relay IR
print(mod)

# 输出示例：
"""
fn (%input0: Tensor[(1, 3, 224, 224), float32],
    %conv2d.weight: Tensor[(64, 3, 7, 7), float32]) {
  %0 = nn.conv2d(%input0, %conv2d.weight, 
                 strides=[2, 2], 
                 padding=[3, 3], 
                 channels=64, 
                 kernel_size=[7, 7]);
  %1 = nn.batch_norm(%0, ...);
  %2 = nn.relu(%1);
  ...
}
"""
```

---

### Step 2: Relay 优化 - 详细内容

```python
from tvm.relay import transform

# 2.1 常量折叠（编译时计算）
mod = transform.FoldConstant()(mod)
# 示例：2 * weight → 计算后的常量

# 2.2 算子融合
mod = transform.FuseOps(fuse_opt_level=2)(mod)
# 示例：Conv2d + BatchNorm + ReLU → FusedConv2DBNReLU
#      减少内存访问和 kernel launch 开销

# 2.3 死代码消除
mod = transform.DeadCodeElimination()(mod)
# 移除未使用的计算

# 2.4 布局转换
mod = transform.ConvertLayout({'nn.conv2d': ['NCHW', 'default']})(mod)
# 转换为硬件友好的布局

# 2.5 算子替换
mod = transform.Legalize()(mod)
# 用优化的实现替换标准算子
```

**优化前后对比**：
```python
# 优化前：
Conv2D(input, weight)
  ↓
BatchNorm(conv_out, gamma, beta)
  ↓
ReLU(bn_out)
  ↓
Conv2D(relu_out, weight2)

# 优化后：
FusedConv2DBNReLU(input, weight, gamma, beta)  # 3合1
  ↓
Conv2D(fused_out, weight2)

# 好处：
# - 减少 2 次内存读写
# - 减少 2 次 kernel launch
# - 提升 30-50% 性能
```

---

### Step 3: Lowering - 详细内容

```python
# 3.1 Relay Function 降低为 TIR PrimFunc
# 这个过程是自动的，在 relay.build() 中完成

# 高层算子（Relay）
relay_func = """
fn(%A: Tensor[(1024, 1024), float32], 
   %B: Tensor[(1024, 1024), float32]) {
  nn.matmul(%A, %B)  # 高层抽象
}
"""

# 降低后（TIR）
tir_func = """
primfn(A: Buffer[(1024, 1024), float32],
       B: Buffer[(1024, 1024), float32],
       C: Buffer[(1024, 1024), float32]) {
  for (i, 0, 1024) {          # 外层循环
    for (j, 0, 1024) {        # 中层循环
      C[i, j] = 0.0
      for (k, 0, 1024) {      # 内层循环（归约）
        C[i, j] = C[i, j] + A[i, k] * B[k, j]  # 具体计算
      }
    }
  }
}
"""
```

**工作内容**：
- ✅ 高层算子 → 循环嵌套
- ✅ 内存分配决策
- ✅ 数据类型确定
- ✅ 边界条件处理

---

### Step 4: Schedule 优化 - 详细内容

```python
from tvm import te

# 4.1 定义计算
n = 1024
A = te.placeholder((n, n), name='A')
B = te.placeholder((n, n), name='B')
k = te.reduce_axis((0, n), name='k')
C = te.compute((n, n), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k))

# 4.2 创建 Schedule
s = te.create_schedule(C.op)

# 4.3 应用优化原语

# Tiling：32×32 分块（优化缓存）
i_outer, j_outer, i_inner, j_inner = s[C].tile(C.op.axis[0], C.op.axis[1], 32, 32)

# Reorder：重排循环（优化访问模式）
s[C].reorder(i_outer, j_outer, i_inner, j_inner, k)

# Vectorize：向量化（SIMD）
s[C].vectorize(j_inner)

# Parallel：并行化（多核）
s[C].parallel(i_outer)

# Unroll：展开循环
s[C].unroll(k)
```

**优化效果对比**：
```
原始代码（naive）：
- 运行时间：15.2 秒
- 缓存命中率：45%
- CPU 利用率：12%

优化后（scheduled）：
- 运行时间：0.8 秒（19× 加速）
- 缓存命中率：92%
- CPU 利用率：95%
```

---

### Step 5: 自动调优 - 详细内容

#### AutoTVM 工作流程

```python
import tvm.autotvm as autotvm

# 5.1 定义搜索空间
@autotvm.template("matmul_tuning")
def matmul_autotvm(N, M, K):
    A = te.placeholder((N, K), name='A')
    B = te.placeholder((K, M), name='B')
    k = te.reduce_axis((0, K), name='k')
    C = te.compute((N, M), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k))
    
    s = te.create_schedule(C.op)
    cfg = autotvm.get_config()
    
    # 可调参数
    tile_i = cfg.define_split("tile_i", N, num_outputs=2)
    tile_j = cfg.define_split("tile_j", M, num_outputs=2)
    
    i_o, i_i = s[C].split(C.op.axis[0], tile_i)
    j_o, j_i = s[C].split(C.op.axis[1], tile_j)
    
    return s, [A, B, C]

# 5.2 运行调优
task = autotvm.task.create("matmul_tuning", 
                           args=(1024, 1024, 1024), 
                           target='llvm -mcpu=skylake')

tuner = autotvm.tuner.XGBTuner(task)
tuner.tune(
    n_trial=2000,  # 尝试 2000 个配置
    measure_option=autotvm.measure_option(
        builder=autotvm.LocalBuilder(),
        runner=autotvm.LocalRunner(number=10)
    )
)
```

**搜索过程**：
```
Trial 0: tile_i=16, tile_j=16 → 2.3 ms
Trial 1: tile_i=32, tile_j=32 → 1.1 ms ✨
Trial 2: tile_i=64, tile_j=16 → 1.5 ms
Trial 3: tile_i=32, tile_j=64 → 1.3 ms
...
Trial 1999: tile_i=32, tile_j=32 → 1.1 ms

最优配置：tile_i=32, tile_j=32
```

---

### Step 6: 代码生成 - 详细内容

#### 6.1 LLVM Backend

```python
target = tvm.target.Target("llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a76")

with tvm.transform.PassContext(opt_level=3):
    lib = relay.build(mod, target=target, params=params)

# 内部流程：
# TIR → LLVM IR → ARM Assembly → ARM Machine Code
```

**生成的 LLVM IR 示例**：
```llvm
; LLVM IR
define void @conv2d_kernel(float* %input, float* %weight, float* %output) {
entry:
  %0 = load <4 x float>, <4 x float>* %input_ptr
  %1 = load <4 x float>, <4 x float>* %weight_ptr
  %2 = fmul <4 x float> %0, %1          ; 向量乘法
  %3 = fadd <4 x float> %acc, %2        ; 向量加法
  store <4 x float> %3, <4 x float>* %output_ptr
  ret void
}
```

**生成的 ARM Assembly**：
```asm
; ARM Assembly (NEON)
conv2d_kernel:
    ld1  {v0.4s}, [x0], #16    ; 加载 input[i:i+4]
    ld1  {v1.4s}, [x1], #16    ; 加载 weight[i:i+4]
    fmul v2.4s, v0.4s, v1.4s   ; 向量乘法 (4×float32)
    fadd v3.4s, v3.4s, v2.4s   ; 向量加法
    st1  {v3.4s}, [x2], #16    ; 存储 output[i:i+4]
    ret
```

#### 6.2 C Backend

```python
target = tvm.target.Target("c")
lib = relay.build(mod, target=target, params=params)

# 生成的 C 代码
c_code = lib.get_source()
print(c_code)
```

**生成的 C 代码示例**：
```c
// 自动生成的 C 代码
void conv2d_c(float* input, float* weight, float* output,
              int N, int C, int H, int W) {
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    float sum = 0.0f;
                    for (int kh = 0; kh < 3; kh++) {
                        for (int kw = 0; kw < 3; kw++) {
                            sum += input[...] * weight[...];
                        }
                    }
                    output[n*C*H*W + c*H*W + h*W + w] = sum;
                }
            }
        }
    }
}
```

---

### Step 7: Runtime 执行 - 详细内容

```python
# 7.1 加载编译后的模块
import tvm
from tvm.contrib import graph_executor

dev = tvm.cpu(0)
lib = tvm.runtime.load_module("model.so")

# 7.2 创建 Graph Executor
module = graph_executor.GraphModule(lib["default"](dev))

# 7.3 设置输入
import numpy as np
input_data = np.random.randn(1, 3, 224, 224).astype("float32")
module.set_input("input0", input_data)

# 7.4 执行
module.run()

# 7.5 获取输出
output = module.get_output(0).numpy()

# 7.6 性能测试
ftimer = module.module.time_evaluator("run", dev, number=100, repeat=3)
prof_res = np.array(ftimer().results) * 1000  # ms
print(f"Mean: {np.mean(prof_res):.2f} ms")
print(f"Std:  {np.std(prof_res):.2f} ms")
```

---

## ❓ 问题 3: 不使用 LLVM 能否创建 ARM AI 编译器？

### 答案：✅ 完全可以！

### 7 种非 LLVM 方案

| 方案 | 依赖 | 性能 | 难度 | 适用场景 |
|-----|------|------|------|---------|
| **1. C Backend** | C 编译器 | ⭐⭐⭐ | ⭐⭐ | 跨平台、简单部署 |
| **2. ARM Compute Library** | ACL | ⭐⭐⭐⭐⭐ | ⭐⭐ | ARM Cortex-A（最优性能）|
| **3. CMSIS-NN** | CMSIS | ⭐⭐⭐⭐ | ⭐⭐ | ARM Cortex-M（MCU）|
| **4. 手写汇编** | ARM GCC | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 极致性能优化 |
| **5. OpenCL** | OpenCL | ⭐⭐⭐⭐ | ⭐⭐⭐ | ARM GPU（Mali/Adreno）|
| **6. Vulkan** | Vulkan | ⭐⭐⭐⭐ | ⭐⭐⭐ | 移动 GPU |
| **7. 自定义 CodeGen** | 无 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 完全定制 |

---

### 方案 1: TVM C Backend

```python
# 不依赖 LLVM
target = tvm.target.Target("c")

# 编译
lib = relay.build(mod, target=target, params=params)

# 导出 C 代码
c_source = lib.get_source()

# 用 ARM GCC 编译
# $ aarch64-linux-gnu-gcc -O3 -march=armv8-a+simd generated.c -o model.so
```

**优点**：
- ✅ 完全不依赖 LLVM
- ✅ 任何 C 编译器都能编译
- ✅ 容易调试和理解

**缺点**：
- ❌ 性能低于 LLVM（依赖 C 编译器优化）

---

### 方案 2: ARM Compute Library (推荐)

```python
# 使用 ACL 作为算子库
target = tvm.target.Target("llvm -mtriple=aarch64-linux-gnu")

# 启用 ACL Offload
from tvm.relay.op.contrib.arm_compute_lib import partition_for_arm_compute_lib

mod = partition_for_arm_compute_lib(mod)

# 编译
lib = relay.build(mod, target=target, params=params)
```

**工作原理**：
```
TVM Relay IR
    ↓
分区：哪些算子用 ACL？
    ↓
┌──────────────┬─────────────┐
│ ACL 算子     │ TVM 算子    │
│ (直接调用)   │ (生成代码)  │
└──────────────┴─────────────┘
    ↓
运行时：调用 ACL 库
```

**性能对比**：
```
Conv2D (224×224, 64 channels):
- LLVM：        5.2 ms
- ACL：         2.8 ms  (1.86× faster) ✨
- ACL + LLVM：  2.5 ms  (2.08× faster) ✨✨
```

---

### 方案 3: CMSIS-NN (嵌入式 MCU)

```python
# 针对 Cortex-M
target = tvm.target.Target("c -mcpu=cortex-m7")

# 使用 CMSIS-NN
from tvm.relay.op.contrib.cmsisnn import partition_for_cmsisnn

mod = partition_for_cmsisnn(mod)

# 编译
lib = relay.build(mod, target=target, params=params)
```

**特点**：
- ✅ 专为低功耗 MCU 优化
- ✅ 支持定点运算（INT8/INT16）
- ✅ 内存占用极小（<100 KB）

**适用设备**：
- STM32 系列
- NXP i.MX RT
- Nordic nRF52/53
- 传感器节点

---

### 完整对比表

| 特性 | LLVM | C Backend | ACL | CMSIS-NN | 手写汇编 |
|-----|------|-----------|-----|----------|---------|
| **依赖 LLVM** | ✅ | ❌ | ❌ | ❌ | ❌ |
| **性能** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **开发难度** | ⭐⭐⭐ | ⭐⭐ | ⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| **可移植性** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐ | ⭐ |
| **自动优化** | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ❌ |
| **调试友好** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ |

---

## 💡 关键结论

### 1️⃣ TVM 编译流程本质

```
高层抽象（模型）
    ↓ 前端解析
中层表示（Relay IR）
    ↓ 图优化
中层表示（优化的 Relay IR）
    ↓ Lowering
低层表示（TIR）
    ↓ Schedule 优化
低层表示（优化的 TIR）
    ↓ 代码生成
机器码 / C 代码
    ↓ Runtime
执行
```

### 2️⃣ LLVM 的角色

> LLVM 是 TVM 最常用的后端，但**不是必需的**

**LLVM 优势**：
- ✅ 成熟的优化能力
- ✅ 广泛的硬件支持
- ✅ 工业级质量

**何时不用 LLVM**：
- ⚠️ 嵌入式系统（CMSIS-NN）
- ⚠️ 自研硬件（自定义 CodeGen）
- ⚠️ 简化部署（C Backend）
- ⚠️ 特定算子优化（ACL、手写汇编）

### 3️⃣ 推荐方案选择

```
通用服务器/PC：
→ TVM + LLVM（性能最优）

ARM 移动设备：
→ TVM + ACL（ARM 官方优化）

嵌入式 MCU：
→ TVM + CMSIS-NN（低功耗）

极致性能：
→ TVM + 手写 NEON 汇编（关键算子）

跨平台简单部署：
→ TVM + C Backend（最简单）
```

---

## 📚 学习路径

### 初学者（1-2 月）
```
Week 1-2:  理解编译流程（6 阶段）
Week 3-4:  实践模型编译（PyTorch → TVM）
Week 5-6:  学习 Relay Pass 优化
Week 7-8:  尝试 AutoTVM 调优
```

### 进阶开发者（3-6 月）
```
Month 1-2: 深入 TIR 和 Schedule
Month 3-4: 实现自定义算子
Month 5-6: BYOC（自定义后端）
```

### 硬件厂商（6-12 月）
```
Month 1-3:  理解 TVM 架构
Month 4-6:  实现自定义 Target
Month 7-9:  集成硬件特定优化
Month 10-12: 性能调优和生产部署
```

---

## 🎯 总结

1. **TVM 编译流程**：导入 → 优化 → Lowering → Schedule → CodeGen → 执行
2. **核心步骤**：7 大步骤，每步有明确输入输出和工作内容
3. **LLVM 非必需**：有 7 种非 LLVM 方案，根据场景选择

**记住**：TVM 是一个**灵活的编译器框架**，不是僵化的工具！

