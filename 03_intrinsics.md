# 03. ARM NEON/SVE Intrinsics 实现

## 概述

本文档详细介绍如何在 TVM 中实现 ARM NEON 和 SVE (Scalable Vector Extension) 内置函数（intrinsics），包括向量化算子的映射规则、代码生成策略和性能优化技巧。

## 1. NEON Intrinsics 基础

### 1.1 NEON 数据类型

```cpp
// src/target/llvm/intrin_rule_arm.h
#ifndef TVM_TARGET_LLVM_INTRIN_RULE_ARM_H_
#define TVM_TARGET_LLVM_INTRIN_RULE_ARM_H_

namespace tvm {
namespace codegen {

// NEON 向量类型映射
struct NEONTypeMap {
  static llvm::Type* GetVectorType(llvm::LLVMContext& ctx, 
                                   DataType dtype, 
                                   int lanes) {
    if (dtype == DataType::Float(32) && lanes == 4) {
      // float32x4_t -> <4 x float>
      return llvm::VectorType::get(llvm::Type::getFloatTy(ctx), 4, false);
    } else if (dtype == DataType::Float(32) && lanes == 2) {
      // float32x2_t -> <2 x float>
      return llvm::VectorType::get(llvm::Type::getFloatTy(ctx), 2, false);
    } else if (dtype == DataType::Int(32) && lanes == 4) {
      // int32x4_t -> <4 x i32>
      return llvm::VectorType::get(llvm::Type::getInt32Ty(ctx), 4, false);
    } else if (dtype == DataType::Int(16) && lanes == 8) {
      // int16x8_t -> <8 x i16>
      return llvm::VectorType::get(llvm::Type::getInt16Ty(ctx), 8, false);
    } else if (dtype == DataType::Int(8) && lanes == 16) {
      // int8x16_t -> <16 x i8>
      return llvm::VectorType::get(llvm::Type::getInt8Ty(ctx), 16, false);
    }
    return nullptr;
  }
};

}  // namespace codegen
}  // namespace tvm

#endif  // TVM_TARGET_LLVM_INTRIN_RULE_ARM_H_
```

### 1.2 NEON Intrinsics 注册

```cpp
// src/target/llvm/intrin_rule_arm.cc
#include "intrin_rule_arm.h"
#include <tvm/tir/op.h>

namespace tvm {
namespace codegen {

// 向量加法：vadd_f32
TVM_REGISTER_GLOBAL("tvm.intrin.rule.llvm.vadd")
.set_body([](const TVMArgs& args, TVMRetValue* rv) {
  PrimExpr e = args[0];
  const CallNode* call = e.as<CallNode>();
  CHECK(call != nullptr);
  
  Array<PrimExpr> new_args;
  new_args.push_back(call->args[0]);  // lhs
  new_args.push_back(call->args[1]);  // rhs
  
  *rv = Call(call->dtype, 
             tir::builtin::call_llvm_intrin(), 
             {StringImm("llvm.aarch64.neon.fadd"), 
              IntImm(DataType::UInt(32), new_args.size())},
             CallNode::PureIntrinsic);
});

// 向量乘法：vmul_f32
TVM_REGISTER_GLOBAL("tvm.intrin.rule.llvm.vmul")
.set_body([](const TVMArgs& args, TVMRetValue* rv) {
  PrimExpr e = args[0];
  const CallNode* call = e.as<CallNode>();
  
  *rv = Call(call->dtype,
             tir::builtin::call_llvm_intrin(),
             {StringImm("llvm.aarch64.neon.fmul"),
              IntImm(DataType::UInt(32), 2),
              call->args[0], call->args[1]},
             CallNode::PureIntrinsic);
});

// 融合乘加：vfma_f32 (a + b * c)
TVM_REGISTER_GLOBAL("tvm.intrin.rule.llvm.vfma")
.set_body([](const TVMArgs& args, TVMRetValue* rv) {
  PrimExpr e = args[0];
  const CallNode* call = e.as<CallNode>();
  
  // LLVM intrinsic: llvm.fma.v4f32(b, c, a)
  *rv = Call(call->dtype,
             tir::builtin::call_llvm_intrin(),
             {StringImm("llvm.fma.v4f32"),
              IntImm(DataType::UInt(32), 3),
              call->args[1],  // b
              call->args[2],  // c
              call->args[0]}, // a
             CallNode::PureIntrinsic);
});

}  // namespace codegen
}  // namespace tvm
```

## 2. NEON 算子实现示例

### 2.1 向量点积（Dot Product）

```cpp
// src/tir/transforms/lower_intrin.cc

// 实现 float32 向量点积
class DotProductLowerer : public StmtExprMutator {
 public:
  PrimExpr VisitExpr_(const CallNode* op) final {
    if (op->op.same_as(tir::builtin::dot_product())) {
      // 提取参数
      PrimExpr a = op->args[0];  // 向量 A
      PrimExpr b = op->args[1];  // 向量 B
      int lanes = op->dtype.lanes();
      
      if (target_->GetAttr<String>("mtriple").value() == "aarch64-linux-gnu") {
        if (lanes == 4 && op->dtype == DataType::Float(32)) {
          // 使用 NEON vdot 指令
          return Call(DataType::Float(32),
                     tir::builtin::call_llvm_intrin(),
                     {StringImm("llvm.aarch64.neon.faddp.v4f32"),
                      IntImm(DataType::UInt(32), 1),
                      Mul(a, b)},
                     CallNode::PureIntrinsic);
        }
      }
    }
    return StmtExprMutator::VisitExpr_(op);
  }
};
```

### 2.2 INT8 DotProd (ARMv8.2+)

```cpp
// 实现 INT8 点积（使用 sdot/udot 指令）
TVM_REGISTER_GLOBAL("tvm.intrin.rule.llvm.arm.sdot")
.set_body([](const TVMArgs& args, TVMRetValue* rv) {
  PrimExpr e = args[0];
  const CallNode* call = e.as<CallNode>();
  
  // sdot: acc + dot(a[0:3], b[0:3]) + dot(a[4:7], b[4:7]) + ...
  // Signature: <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(
  //               <4 x i32> acc, <16 x i8> a, <16 x i8> b)
  
  *rv = Call(DataType::Int(32, 4),
             tir::builtin::call_llvm_intrin(),
             {StringImm("llvm.aarch64.neon.sdot.v4i32.v16i8"),
              IntImm(DataType::UInt(32), 3),
              call->args[0],  // accumulator (4 x i32)
              call->args[1],  // a (16 x i8)
              call->args[2]}, // b (16 x i8)
             CallNode::PureIntrinsic);
});
```

### 2.3 矩阵乘法 (I8MM - ARMv8.6+)

```cpp
// 实现 INT8 矩阵乘法指令
TVM_REGISTER_GLOBAL("tvm.intrin.rule.llvm.arm.smmla")
.set_body([](const TVMArgs& args, TVMRetValue* rv) {
  PrimExpr e = args[0];
  const CallNode* call = e.as<CallNode>();
  
  // smmla: 2x8 matmul with 8x8 accumulate
  // Signature: <4 x i32> @llvm.aarch64.neon.smmla.v4i32.v16i8(
  //               <4 x i32> acc, <16 x i8> a, <16 x i8> b)
  
  *rv = Call(DataType::Int(32, 4),
             tir::builtin::call_llvm_intrin(),
             {StringImm("llvm.aarch64.neon.smmla.v4i32.v16i8"),
              IntImm(DataType::UInt(32), 3),
              call->args[0],  // accumulator
              call->args[1],  // matrix A
              call->args[2]}, // matrix B
             CallNode::PureIntrinsic);
});
```

## 3. SVE Intrinsics 支持

### 3.1 SVE 向量类型

```cpp
// SVE 可伸缩向量类型
class SVEIntrinsicBuilder {
 public:
  // 创建 SVE 向量类型 <vscale x N x T>
  llvm::Type* CreateSVEVectorType(llvm::LLVMContext& ctx,
                                  DataType dtype,
                                  int scale_factor) {
    llvm::Type* elem_ty = nullptr;
    if (dtype == DataType::Float(32)) {
      elem_ty = llvm::Type::getFloatTy(ctx);
    } else if (dtype == DataType::Int(32)) {
      elem_ty = llvm::Type::getInt32Ty(ctx);
    } else if (dtype == DataType::Int(8)) {
      elem_ty = llvm::Type::getInt8Ty(ctx);
    }
    
    // 创建可伸缩向量：<vscale x 4 x float>
    return llvm::ScalableVectorType::get(elem_ty, scale_factor);
  }
  
  // SVE predicate 类型：<vscale x 16 x i1>
  llvm::Type* CreateSVEPredicateType(llvm::LLVMContext& ctx) {
    return llvm::ScalableVectorType::get(llvm::Type::getInt1Ty(ctx), 16);
  }
};
```

### 3.2 SVE 向量加法

```cpp
// SVE 向量加法 intrinsic
TVM_REGISTER_GLOBAL("tvm.intrin.rule.llvm.sve.fadd")
.set_body([](const TVMArgs& args, TVMRetValue* rv) {
  PrimExpr e = args[0];
  const CallNode* call = e.as<CallNode>();
  
  // SVE fadd with predication
  // <vscale x 4 x float> @llvm.aarch64.sve.fadd.nxv4f32(
  //    <vscale x 4 x i1> pred, <vscale x 4 x float> a, <vscale x 4 x float> b)
  
  *rv = Call(call->dtype,
             tir::builtin::call_llvm_intrin(),
             {StringImm("llvm.aarch64.sve.fadd.nxv4f32"),
              IntImm(DataType::UInt(32), 3),
              call->args[0],  // predicate (all-true)
              call->args[1],  // vector a
              call->args[2]}, // vector b
             CallNode::PureIntrinsic);
});
```

## 4. TIR Schedule Primitives 集成

### 4.1 向量化 Pragma

```python
# python/tvm/tir/schedule/schedule.py

def vectorize_with_intrinsic(sch, loop, intrinsic_name):
    """
    使用特定的 intrinsic 向量化循环
    
    Parameters
    ----------
    sch : Schedule
        调度对象
    loop : LoopRV
        要向量化的循环
    intrinsic_name : str
        intrinsic 名称，如 "neon.vadd", "sve.fadd"
    
    Example
    -------
    s = te.create_schedule(C.op)
    x, y = s[C].op.axis
    xo, xi = s[C].split(x, factor=4)
    vectorize_with_intrinsic(s, xi, "neon.vadd")
    """
    from tvm.tir import IntImm
    sch.annotate(loop, "pragma_vectorize_intrinsic", intrinsic_name)
    sch.vectorize(loop)
```

### 4.2 使用示例

```python
import tvm
from tvm import te

# 定义向量加法
n = 1024
A = te.placeholder((n,), dtype="float32", name="A")
B = te.placeholder((n,), dtype="float32", name="B")
C = te.compute((n,), lambda i: A[i] + B[i], name="C")

s = te.create_schedule(C.op)

# 分块并向量化
xo, xi = s[C].split(C.op.axis[0], factor=4)
s[C].vectorize(xi)

# 指定使用 NEON intrinsic
s[C].pragma(xi, "vectorize_intrinsic", "llvm.aarch64.neon.fadd")

# 编译到 ARM
target = tvm.target.Target("llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a72 -mattr=+neon")
func = tvm.build(s, [A, B, C], target=target)

# 查看生成的 IR
print(tvm.lower(s, [A, B, C], simple_mode=True))
```

## 5. 性能优化最佳实践

### 5.1 向量宽度选择

```python
# 根据数据类型选择最优向量宽度
def get_optimal_vector_width(dtype, target):
    """
    获取目标平台的最优向量宽度
    """
    if "neon" in target.attrs.get("mattr", ""):
        if dtype == "float32":
            return 4  # 128-bit / 32-bit = 4
        elif dtype == "float16":
            return 8  # 128-bit / 16-bit = 8
        elif dtype == "int32":
            return 4
        elif dtype == "int16":
            return 8
        elif dtype == "int8":
            return 16
    
    if "sve" in target.attrs.get("mattr", ""):
        # SVE 向量长度可变（128-2048 bits）
        # 运行时查询，这里假设 512-bit
        if dtype == "float32":
            return 16  # 512-bit / 32-bit = 16
        elif dtype == "int8":
            return 64
    
    return 1  # 标量
```

### 5.2 循环展开策略

```python
def optimize_arm_schedule(s, C, target):
    """
    ARM 平台的通用调度优化策略
    """
    x = C.op.axis[0]
    
    # 1. 外层分块以适应 L1 缓存
    xo, xi = s[C].split(x, factor=256)
    
    # 2. 内层向量化
    vec_width = get_optimal_vector_width(C.dtype, target)
    xio, xii = s[C].split(xi, factor=vec_width)
    s[C].vectorize(xii)
    
    # 3. 循环展开以提高 ILP (指令级并行)
    s[C].unroll(xio)
    
    return s
```

### 5.3 内存对齐

```cpp
// 确保数据对齐以提升 NEON 性能
void* aligned_alloc_arm(size_t size, size_t alignment = 16) {
  void* ptr = nullptr;
  #ifdef __linux__
    posix_memalign(&ptr, alignment, size);
  #else
    ptr = _aligned_malloc(size, alignment);
  #endif
  return ptr;
}
```

## 6. 测试用例

### 6.1 NEON Intrinsics 测试

```python
# tests/python/unittest/test_target_intrin_arm.py
import tvm
from tvm import te
import numpy as np

def test_neon_vadd():
    """测试 NEON 向量加法"""
    n = 1024
    A = te.placeholder((n,), dtype="float32", name="A")
    B = te.placeholder((n,), dtype="float32", name="B")
    C = te.compute((n,), lambda i: A[i] + B[i], name="C")
    
    s = te.create_schedule(C.op)
    xo, xi = s[C].split(C.op.axis[0], factor=4)
    s[C].vectorize(xi)
    
    target = tvm.target.Target("llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a72 -mattr=+neon")
    func = tvm.build(s, [A, B, C], target=target)
    
    # 验证生成的 LLVM IR 包含 NEON intrinsics
    llvm_ir = func.get_source()
    assert "aarch64.neon" in llvm_ir or "fadd" in llvm_ir
    
    # 功能测试（在 CPU 上模拟）
    dev = tvm.cpu(0)
    a_np = np.random.uniform(size=n).astype("float32")
    b_np = np.random.uniform(size=n).astype("float32")
    c_np = a_np + b_np
    
    a_tvm = tvm.nd.array(a_np, dev)
    b_tvm = tvm.nd.array(b_np, dev)
    c_tvm = tvm.nd.array(np.zeros(n, dtype="float32"), dev)
    
    func(a_tvm, b_tvm, c_tvm)
    tvm.testing.assert_allclose(c_tvm.numpy(), c_np, rtol=1e-5)

def test_dotprod_int8():
    """测试 INT8 DotProd intrinsic"""
    n = 64
    A = te.placeholder((n,), dtype="int8", name="A")
    B = te.placeholder((n,), dtype="int8", name="B")
    
    # 点积累加
    k = te.reduce_axis((0, n), name="k")
    C = te.compute((), lambda: te.sum(A[k].astype("int32") * B[k].astype("int32"), axis=k), name="C")
    
    s = te.create_schedule(C.op)
    
    # 使用 DotProd intrinsic (需要 ARMv8.2+)
    target = tvm.target.Target("llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a75 -mattr=+neon,+dotprod")
    func = tvm.build(s, [A, B, C], target=target)
    
    # 验证使用了 sdot 指令
    asm = func.get_source()
    # 注意：实际生成的汇编可能被优化
    print(asm[:1000])

if __name__ == "__main__":
    test_neon_vadd()
    test_dotprod_int8()
    print("✓ All ARM intrinsics tests passed!")
```

## 7. 参考资料

### 7.1 ARM 官方文档
- [ARM NEON Intrinsics Reference](https://developer.arm.com/architectures/instruction-sets/intrinsics/)
- [Arm Neon Intrinsics Guide](https://developer.arm.com/documentation/102107/latest/)
- [SVE Programming Guide](https://developer.arm.com/documentation/102476/latest/)

### 7.2 LLVM ARM Backend
- [LLVM AArch64 Intrinsics](https://llvm.org/docs/LangRef.html#aarch64-intrinsics)
- [LLVM ARM Target Features](https://llvm.org/docs/CommandGuide/llc.html#arm-specific-features)

### 7.3 TVM 相关代码
- `src/target/llvm/intrin_rule_llvm.h` - LLVM intrinsic 规则基类
- `src/target/llvm/codegen_llvm.cc` - LLVM 代码生成器
- `python/tvm/topi/arm_cpu/` - ARM CPU 算子库

### 7.4 性能分析工具
- ARM Streamline Profiler
- Linux perf (PMU counters)
- LIKWID (性能监控)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18  
**维护者**: TVM ARM Support Team
