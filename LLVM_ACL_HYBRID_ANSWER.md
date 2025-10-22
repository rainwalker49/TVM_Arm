# LLVM + ACL 混合方案 - 问题解答

## 您的问题

> **LLVM + ACL 混合？在 Arm_support 文件夹下的哪些文件？怎么实现的？**

---

## ✅ 完整答案

### 📁 Part 1: 在哪些文件？

#### Arm_support 文档中的说明

```
Arm_support/doc_10.18/
├── 06_arm_compute_library.md           ← ACL 完整实现（743 行）⭐⭐⭐⭐⭐
│   - 第 2 节：TVM 集成实现
│   - 第 3 节：BYOC 分区机制
│   - 第 4-5 节：编译配置和使用示例
│
├── LLVM_ACL_HYBRID_IMPLEMENTATION.md   ← 混合方案详解（12,000 字）✨ 新创建
│   - 完整的代码路径清单
│   - 工作流程图
│   - 端到端示例
│
├── LLVM_ACL_HYBRID_QUICK_REF.md        ← 快速参考卡 ✨ 新创建
│   - 核心文件位置
│   - 使用方法
│   - 面试问答
│
├── TVM_COMPILER_WORKFLOW.md            ← 编译流程（25,000 字）
│   - 第 6.3 节：BYOC 自定义后端
│
└── EXISTING_ARM_SUPPORT.md             ← ARM 支持概览
    - 第 300-320 行：ACL 使用示例
```

#### TVM 源码中的实现文件

```
TVM 源码目录/
│
├── python/tvm/relay/op/contrib/
│   └── arm_compute_lib.py              ← 算子分区（Python）⭐
│       - partition_for_arm_compute_lib()
│       - pattern_table()
│       - is_acl_conv2d_supported()
│
├── src/relay/backend/contrib/arm_compute_lib/
│   ├── codegen.h                       ← 代码生成头文件
│   ├── codegen.cc                      ← JSON 序列化（C++）⭐
│   │   - ACLJSONSerializer 类
│   │   - ACLCompiler() 函数
│   └── ...
│
├── src/runtime/contrib/arm_compute_lib/
│   ├── acl_runtime.h                   ← Runtime 头文件
│   ├── acl_runtime.cc                  ← ACL 调用（C++）⭐
│   │   - ACLRuntime 类
│   │   - BuildConv2D(), BuildPooling()
│   │   - CopyToACL(), CopyFromACL()
│   ├── acl_conv2d.cc                   ← Conv2D 实现
│   ├── acl_pooling.cc                  ← Pooling 实现
│   └── acl_utils.cc                    ← 工具函数
│
├── cmake/modules/contrib/
│   └── ArmComputeLib.cmake             ← 构建配置（CMake）⭐
│       - 查找 ACL 库
│       - 链接配置
│       - 定义宏
│
└── tests/python/contrib/
    └── test_arm_compute_lib.py         ← 单元测试
```

---

### ⚙️ Part 2: 怎么实现的？

#### 完整流程（5 个阶段）

```
┌─────────────────────────────────────────────────────────────┐
│ 阶段 1: Python 算子分区                                      │
│ 文件: python/tvm/relay/op/contrib/arm_compute_lib.py       │
└─────────────────────────────────────────────────────────────┘
                          ↓
mod = arm_compute_lib.partition_for_arm_compute_lib(mod)

工作内容：
1. 遍历 Relay IR 计算图
2. 识别 ACL 支持的算子（Conv2D, Pooling, BatchNorm...）
3. 将连续的 ACL 算子合并为子图
4. 标记子图 compiler="arm_compute_lib"

输出：
┌────────────────────────────────┐
│ 原始图：                        │
│ Input → Conv → BN → ReLU →     │
│         Concat → Slice          │
└────────────────────────────────┘
                ↓ 分区
┌────────────────────────────────┐
│ 分区后：                        │
│ ┌─────────────────────┐        │
│ │ ACL 子图             │        │
│ │ Conv → BN → ReLU     │ ✅ ACL │
│ └─────────────────────┘        │
│           ↓                    │
│ ┌─────────────────────┐        │
│ │ TVM 主图             │        │
│ │ Concat → Slice       │ ✅ LLVM │
│ └─────────────────────┘        │
└────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ 阶段 2: C++ 代码生成（ACL 子图）                             │
│ 文件: src/relay/backend/contrib/arm_compute_lib/codegen.cc │
└─────────────────────────────────────────────────────────────┘
                          ↓
ACLJSONSerializer.GetJSON()

工作内容：
1. 遍历 ACL 子图的每个算子
2. 提取算子类型和属性（stride, padding, layout...）
3. 序列化为 JSON 格式（中间表示）

输出 JSON：
{
  "nodes": [
    {
      "op": "input",
      "name": "data",
      "shape": [1, 224, 224, 3]
    },
    {
      "op": "nn.conv2d",
      "inputs": [[0, 0]],
      "attrs": {
        "strides": [1, 1],
        "padding": [1, 1],
        "layout": "NHWC"
      }
    },
    {
      "op": "nn.batch_norm",
      "inputs": [[1, 0]],
      "attrs": {...}
    },
    {
      "op": "nn.relu",
      "inputs": [[2, 0]]
    }
  ],
  "version": "1.0"
}

┌─────────────────────────────────────────────────────────────┐
│ 阶段 3: LLVM 代码生成（TVM 主图）                            │
│ 文件: src/target/llvm/codegen_cpu.cc                       │
└─────────────────────────────────────────────────────────────┘
                          ↓
CodeGenLLVM::VisitExpr()

工作内容：
1. 遍历主图的算子（Concat, Slice...）
2. 生成 LLVM IR
3. LLVM 优化 Pass（向量化、循环展开...）
4. 生成 ARM 机器码

输出：
LLVM IR:
define void @concat(%input, %output) {
  ; ... 拼接逻辑
}

ARM 汇编:
concat:
  ldr q0, [x0]      ; 加载输入
  str q0, [x1]      ; 存储输出
  ...

┌─────────────────────────────────────────────────────────────┐
│ 阶段 4: Runtime 解析和初始化                                 │
│ 文件: src/runtime/contrib/arm_compute_lib/acl_runtime.cc   │
└─────────────────────────────────────────────────────────────┘
                          ↓
ACLRuntime::BuildACLGraph(json)

工作内容：
1. 解析 JSON 字符串
2. 创建 ACL 对象（NEConvolutionLayer, NEPoolingLayer...）
3. 配置参数（stride, padding, layout）
4. 分配 ACL Tensor 内存

代码示例：
// 解析 JSON
picojson::value v;
picojson::parse(v, graph_json);

// 创建 Conv2D
auto conv = std::make_shared<NEConvolutionLayer>();

// 配置
PadStrideInfo pad_stride(strides[1], strides[0], ...);
conv->configure(
  input_tensor,      // ACL Tensor
  weight_tensor,     // ACL Tensor
  nullptr,           // bias
  output_tensor,     // ACL Tensor
  pad_stride
);

// 分配内存
input_tensor->allocator()->allocate();
weight_tensor->allocator()->allocate();
output_tensor->allocator()->allocate();

┌─────────────────────────────────────────────────────────────┐
│ 阶段 5: 运行时执行                                           │
│ 文件: src/runtime/contrib/arm_compute_lib/acl_runtime.cc   │
└─────────────────────────────────────────────────────────────┘
                          ↓
module.run()

工作内容：
1. 拷贝输入数据：DLTensor → ACL Tensor
2. 执行 ACL 算子：layer->run()（ARM 官方优化）
3. 执行 LLVM 算子：调用生成的机器码
4. 拷贝输出数据：ACL Tensor → DLTensor

代码示例：
// 执行入口
PackedFunc([](TVMArgs args, TVMRetValue* rv) {
  // 1. 拷贝输入
  DLTensor* input = args[0];
  CopyToACL(input, acl_input_tensor);
  
  // 2. 执行 ACL 算子
  for (auto& layer : acl_layers_) {
    layer->run();  // ← ARM 优化的实现
  }
  
  // 3. 执行 LLVM 算子
  llvm_concat_func(concat_input, concat_output);
  llvm_slice_func(slice_input, slice_output);
  
  // 4. 拷贝输出
  DLTensor* output = args[1];
  CopyFromACL(acl_output_tensor, output);
})
```

---

### 🔑 关键机制：BYOC (Bring Your Own Codegen)

**什么是 BYOC？**
- TVM 的可插拔编译器架构
- 允许第三方库（ACL、TensorRT、DNNL...）作为自定义后端
- 通过算子分区（Partition）实现混合编译

**BYOC 注册流程**：

```cpp
// 1. 注册 ACL 编译器（C++）
TVM_REGISTER_GLOBAL("relay.ext.arm_compute_lib")
.set_body_typed(ACLCompiler);

// 2. 注册 ACL Runtime 创建函数（C++）
TVM_REGISTER_GLOBAL("runtime.arm_compute_lib_runtime_create")
.set_body_typed(ACLRuntimeCreate);
```

```python
# 3. 注册 ACL 算子模式（Python）
@register_pattern_table("arm_compute_lib")
def pattern_table():
    return [
        ("arm_compute_lib.conv2d", conv2d_pattern()),
        ("arm_compute_lib.pooling", pooling_pattern()),
        ...
    ]
```

**分区机制**：

```python
# TVM Transform Pipeline
tvm.transform.Sequential([
    # 1. 标记 ACL 支持的算子
    relay.transform.MergeComposite(pattern_table()),
    relay.transform.AnnotateTarget("arm_compute_lib"),
    
    # 2. 分区
    relay.transform.PartitionGraph(),
    
    # 3. 内联
    relay.transform.InlineCompilerFunctions(),
])
```

---

### 📊 数据流图

```
用户输入
    ↓
┌─────────────────────────────────────────────┐
│  DLTensor (TVM 标准格式)                     │
│  shape: (1, 224, 224, 3)                    │
│  dtype: float32                             │
│  data: 0x7f1234abcd00                       │
└─────────────────────────────────────────────┘
    ↓
    ↓ CopyToACL()
    ↓
┌─────────────────────────────────────────────┐
│  ACL Tensor (ARM Compute Library 格式)       │
│  TensorShape: [224, 224, 3, 1] (WHCN)       │
│  DataType: F32                              │
│  allocator()->allocate()                    │
└─────────────────────────────────────────────┘
    ↓
    ↓ NEConvolutionLayer::run()
    ↓ (ARM NEON 优化的汇编代码)
    ↓
┌─────────────────────────────────────────────┐
│  ACL Tensor (输出)                           │
│  TensorShape: [224, 224, 64, 1]             │
└─────────────────────────────────────────────┘
    ↓
    ↓ CopyFromACL()
    ↓
┌─────────────────────────────────────────────┐
│  DLTensor (回到 TVM 格式)                    │
│  shape: (1, 224, 224, 64)                   │
└─────────────────────────────────────────────┘
    ↓
    ↓ LLVM 生成的 Concat 函数
    ↓
┌─────────────────────────────────────────────┐
│  最终输出                                    │
└─────────────────────────────────────────────┘
```

---

## 📝 总结

### 核心文件（必看 ⭐）

| 文件 | 功能 | 重要性 |
|-----|------|--------|
| `python/tvm/relay/op/contrib/arm_compute_lib.py` | 算子分区 | ⭐⭐⭐⭐⭐ |
| `src/relay/backend/contrib/arm_compute_lib/codegen.cc` | JSON 代码生成 | ⭐⭐⭐⭐⭐ |
| `src/runtime/contrib/arm_compute_lib/acl_runtime.cc` | ACL 调用 | ⭐⭐⭐⭐⭐ |
| `cmake/modules/contrib/ArmComputeLib.cmake` | 构建配置 | ⭐⭐⭐⭐ |

### 文档（推荐阅读顺序）

1. **快速入门** → `LLVM_ACL_HYBRID_QUICK_REF.md`（3 分钟）
2. **完整实现** → `LLVM_ACL_HYBRID_IMPLEMENTATION.md`（30 分钟）
3. **ACL 详解** → `06_arm_compute_library.md`（1 小时）
4. **编译流程** → `TVM_COMPILER_WORKFLOW.md`（2 小时）

### 关键概念

- **BYOC**: Bring Your Own Codegen，可插拔编译器架构
- **算子分区**: 识别 ACL 支持的算子，打包为子图
- **JSON 序列化**: ACL 子图的中间表示
- **Runtime**: 解析 JSON，创建 ACL 对象，执行推理
- **混合执行**: ACL 算子 + LLVM 算子统一调度

---

## 🎯 验证方法

### 方法 1: 查看分区结果

```python
from tvm.relay.op.contrib import arm_compute_lib

mod = arm_compute_lib.partition_for_arm_compute_lib(mod)
print(mod)

# 查找 "@arm_compute_lib_" 开头的子图
```

### 方法 2: 查看编译产物

```bash
# 导出 .so 文件
lib.export_library("model.so")

# 查看符号表
nm model.so | grep arm_compute_lib

# 输出示例：
# 00001234 T arm_compute_lib_0
# 00005678 T arm_compute_lib_runtime_create
```

### 方法 3: 性能对比

```python
# 纯 LLVM
lib_llvm = relay.build(mod, target)

# LLVM + ACL
mod_acl = arm_compute_lib.partition_for_arm_compute_lib(mod)
lib_acl = relay.build(mod_acl, target)

# 对比速度（应该有 1.6-2.1× 提升）
```

---

**创建日期**: 2025-10-21  
**文档作者**: GitHub Copilot  
**相关问题**: "LLVM + ACL 混合？在Arm_support文件夹下的哪些文件？怎么实现的？"

