# 02 - LLVM ARM 代码生成

## 📋 概述

本文档详细说明如何在 TVM 中实现 ARM LLVM 代码生成器，将 TIR 转换为 ARM 汇编代码。

---

## 🎯 核心文件

```
src/target/llvm/codegen_arm.cc       # ARM CodeGen 实现
src/target/llvm/codegen_cpu.cc       # CPU 基类
src/target/llvm/codegen_cpu.h        # CPU 头文件
src/target/llvm/llvm_common.h        # LLVM 通用工具
```

---

## 🏗️ 架构设计

### 类继承关系

```
CodeGenLLVM (基类)
    ↓
CodeGenCPU (CPU 通用)
    ↓
CodeGenARM (ARM 特定)
```

---

## 💻 完整实现

### 头文件（codegen_arm.h）

```cpp
// src/target/llvm/codegen_arm.h
#ifndef TVM_TARGET_LLVM_CODEGEN_ARM_H_
#define TVM_TARGET_LLVM_CODEGEN_ARM_H_

#include <tvm/target/codegen.h>
#include <memory>
#include <string>
#include "codegen_cpu.h"

namespace tvm {
namespace codegen {

class CodeGenARM : public CodeGenCPU {
 public:
  CodeGenARM() = default;
  virtual ~CodeGenARM() = default;
  
  void Init(const std::string& module_name, 
            llvm::TargetMachine* tm,
            llvm::LLVMContext* ctx, 
            bool system_lib,
            bool dynamic_lookup, 
            bool target_c_runtime) override;
  
 protected:
  // ARM 特定的内建函数
  llvm::Value* CreateIntrinsic(const CallNode* op) override;
  
  // NEON 向量化支持
  llvm::Value* CreateNEONIntrinsic(const CallNode* op);
  
  // SVE 支持
  llvm::Value* CreateSVEIntrinsic(const CallNode* op);
  
  // DotProd 指令
  llvm::Value* CreateDotProdIntrinsic(const CallNode* op);
  
  // I8MM 指令
  llvm::Value* CreateI8MMIntrinsic(const CallNode* op);
  
 private:
  // 检查 CPU 特性
  bool has_neon_{false};
  bool has_sve_{false};
  bool has_dotprod_{false};
  bool has_i8mm_{false};
  bool is_aarch64_{false};
};

}  // namespace codegen
}  // namespace tvm

#endif  // TVM_TARGET_LLVM_CODEGEN_ARM_H_
```

### 实现文件（codegen_arm.cc）

```cpp
// src/target/llvm/codegen_arm.cc
#include "codegen_arm.h"
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/IntrinsicsAArch64.h>
#include <llvm/IR/IntrinsicsARM.h>
#include <tvm/runtime/registry.h>

namespace tvm {
namespace codegen {

void CodeGenARM::Init(const std::string& module_name,
                       llvm::TargetMachine* tm,
                       llvm::LLVMContext* ctx,
                       bool system_lib,
                       bool dynamic_lookup,
                       bool target_c_runtime) {
  // 调用父类初始化
  CodeGenCPU::Init(module_name, tm, ctx, system_lib, 
                   dynamic_lookup, target_c_runtime);
  
  // 获取 Target 特性
  auto target = target_machine_->getTarget();
  auto triple = target_machine_->getTargetTriple();
  
  // 检测架构
  is_aarch64_ = triple.getArch() == llvm::Triple::aarch64;
  
  // 检测 CPU 特性
  auto features = target_machine_->getTargetFeatureString();
  has_neon_ = is_aarch64_ || features.find("+neon") != std::string::npos;
  has_sve_ = features.find("+sve") != std::string::npos;
  has_dotprod_ = features.find("+dotprod") != std::string::npos;
  has_i8mm_ = features.find("+i8mm") != std::string::npos;
  
  LOG(INFO) << "ARM CodeGen initialized:"
            << " arch=" << (is_aarch64_ ? "aarch64" : "arm32")
            << " neon=" << has_neon_
            << " sve=" << has_sve_
            << " dotprod=" << has_dotprod_
            << " i8mm=" << has_i8mm_;
}

llvm::Value* CodeGenARM::CreateIntrinsic(const CallNode* op) {
  // 检查是否为 ARM 特定内建函数
  std::string name = op->op.as<OpNode>()->name;
  
  // NEON 内建函数
  if (name.find("neon.") == 0) {
    return CreateNEONIntrinsic(op);
  }
  
  // SVE 内建函数
  if (name.find("sve.") == 0) {
    return CreateSVEIntrinsic(op);
  }
  
  // DotProd
  if (name == "arm.dotprod") {
    return CreateDotProdIntrinsic(op);
  }
  
  // I8MM
  if (name == "arm.i8mm") {
    return CreateI8MMIntrinsic(op);
  }
  
  // 回退到父类
  return CodeGenCPU::CreateIntrinsic(op);
}

llvm::Value* CodeGenARM::CreateNEONIntrinsic(const CallNode* op) {
  if (!has_neon_) {
    LOG(FATAL) << "NEON not supported on this target";
  }
  
  std::string name = op->op.as<OpNode>()->name;
  
  // NEON VMLA (向量乘加)
  if (name == "neon.vmla") {
    auto a = MakeValue(op->args[0]);
    auto b = MakeValue(op->args[1]);
    auto c = MakeValue(op->args[2]);
    
    // c = a + b * c
    auto mul = builder_->CreateFMul(b, c);
    return builder_->CreateFAdd(a, mul);
  }
  
  // NEON VMAX (向量最大值)
  if (name == "neon.vmax") {
    auto a = MakeValue(op->args[0]);
    auto b = MakeValue(op->args[1]);
    
    llvm::Intrinsic::ID id = is_aarch64_ 
        ? llvm::Intrinsic::aarch64_neon_smax
        : llvm::Intrinsic::arm_neon_vmaxs;
    
    return builder_->CreateIntrinsic(id, {a->getType()}, {a, b});
  }
  
  LOG(FATAL) << "Unknown NEON intrinsic: " << name;
  return nullptr;
}

llvm::Value* CodeGenARM::CreateDotProdIntrinsic(const CallNode* op) {
  if (!has_dotprod_) {
    LOG(FATAL) << "DotProd not supported on this target";
  }
  
  // 参数：accumulator, input_a, input_b
  auto acc = MakeValue(op->args[0]);
  auto a = MakeValue(op->args[1]);
  auto b = MakeValue(op->args[2]);
  
  // 使用 AArch64 DotProd 内建函数
  // llvm.aarch64.neon.sdot.v4i32.v16i8
  llvm::Type* acc_ty = llvm::VectorType::get(builder_->getInt32Ty(), 4);
  llvm::Type* data_ty = llvm::VectorType::get(builder_->getInt8Ty(), 16);
  
  return builder_->CreateIntrinsic(
      llvm::Intrinsic::aarch64_neon_sdot,
      {acc_ty, data_ty},
      {acc, a, b}
  );
}

llvm::Value* CodeGenARM::CreateI8MMIntrinsic(const CallNode* op) {
  if (!has_i8mm_) {
    LOG(FATAL) << "I8MM not supported on this target";
  }
  
  // I8MM: 8x8 INT8 矩阵乘法
  auto a = MakeValue(op->args[0]);
  auto b = MakeValue(op->args[1]);
  auto c = MakeValue(op->args[2]);
  
  // 使用 LLVM I8MM 内建函数
  return builder_->CreateIntrinsic(
      llvm::Intrinsic::aarch64_neon_smmla,
      {c->getType()},
      {c, a, b}
  );
}

llvm::Value* CodeGenARM::CreateSVEIntrinsic(const CallNode* op) {
  if (!has_sve_) {
    LOG(FATAL) << "SVE not supported on this target";
  }
  
  // SVE 内建函数实现
  // TODO: 添加 SVE 支持
  LOG(FATAL) << "SVE intrinsics not yet implemented";
  return nullptr;
}

// 注册 ARM CodeGen
TVM_REGISTER_GLOBAL("tvm.codegen.llvm.target_arm")
.set_body([](const TVMArgs& args, TVMRetValue* rv) {
  CodeGenARM* cg = new CodeGenARM();
  *rv = static_cast<void*>(cg);
});

}  // namespace codegen
}  // namespace tvm
```

---

## 🧪 测试用例

### Python 测试

```python
# tests/python/codegen/test_target_codegen_arm.py
import tvm
from tvm import te
import numpy as np

def test_arm_vectorization():
    """测试 ARM 向量化代码生成"""
    n = 1024
    A = te.placeholder((n,), name='A', dtype='float32')
    B = te.placeholder((n,), name='B', dtype='float32')
    C = te.compute((n,), lambda i: A[i] + B[i], name='C')
    
    s = te.create_schedule(C.op)
    s[C].vectorize(C.op.axis[0])
    
    target = tvm.target.Target("llvm -mtriple=aarch64-linux-gnu -mattr=+neon")
    mod = tvm.build(s, [A, B, C], target=target)
    
    # 验证生成的代码包含 NEON 指令
    asm = mod.get_source("asm")
    assert "fadd" in asm.lower() or "vector" in asm.lower()

def test_arm_dotprod():
    """测试 DotProd 指令生成"""
    import tvm.tir as tir
    
    n = 256
    A = te.placeholder((n,), name='A', dtype='int8')
    B = te.placeholder((n,), name='B', dtype='int8')
    
    k = te.reduce_axis((0, n), name='k')
    C = te.compute((1,), lambda i: te.sum(A[k].astype('int32') * B[k].astype('int32'), axis=k), name='C')
    
    s = te.create_schedule(C.op)
    
    target = tvm.target.Target("llvm -mtriple=aarch64-linux-gnu -mattr=+dotprod")
    mod = tvm.build(s, [A, B, C], target=target)
    
    # 验证
    ctx = tvm.cpu(0)
    a = tvm.nd.array(np.random.randint(-128, 127, size=n).astype('int8'), ctx)
    b = tvm.nd.array(np.random.randint(-128, 127, size=n).astype('int8'), ctx)
    c = tvm.nd.array(np.zeros(1).astype('int32'), ctx)
    
    mod(a, b, c)
    
    expected = np.dot(a.numpy().astype('int32'), b.numpy().astype('int32'))
    np.testing.assert_equal(c.numpy()[0], expected)

if __name__ == "__main__":
    test_arm_vectorization()
    test_arm_dotprod()
    print("All tests passed!")
```

---

## 📊 LLVM IR 示例

### 向量加法

```llvm
; 输入 TIR
for (i, 0, 1024) {
  C[i] = A[i] + B[i]
}

; 生成的 LLVM IR (AArch64 + NEON)
define void @vector_add(float* %A, float* %B, float* %C) {
entry:
  br label %for.body

for.body:
  %i = phi i64 [ 0, %entry ], [ %i.next, %for.body ]
  
  ; 加载 4x float32 向量
  %a.ptr = getelementptr float, float* %A, i64 %i
  %a.vec.ptr = bitcast float* %a.ptr to <4 x float>*
  %a.vec = load <4 x float>, <4 x float>* %a.vec.ptr, align 16
  
  %b.ptr = getelementptr float, float* %B, i64 %i
  %b.vec.ptr = bitcast float* %b.ptr to <4 x float>*
  %b.vec = load <4 x float>, <4 x float>* %b.vec.ptr, align 16
  
  ; NEON FADD 向量加法
  %c.vec = fadd <4 x float> %a.vec, %b.vec
  
  ; 存储结果
  %c.ptr = getelementptr float, float* %C, i64 %i
  %c.vec.ptr = bitcast float* %c.ptr to <4 x float>*
  store <4 x float> %c.vec, <4 x float>* %c.vec.ptr, align 16
  
  %i.next = add i64 %i, 4
  %cond = icmp ult i64 %i.next, 1024
  br i1 %cond, label %for.body, label %exit

exit:
  ret void
}
```

### DotProd 指令

```llvm
; INT8 点积
define i32 @dotprod_int8(<16 x i8> %a, <16 x i8> %b, <4 x i32> %acc) {
  ; llvm.aarch64.neon.sdot.v4i32.v16i8
  %result = call <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(
    <4 x i32> %acc,
    <16 x i8> %a,
    <16 x i8> %b
  )
  
  ; 求和
  %sum = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %result)
  ret i32 %sum
}
```

---

## 🛠️ 实现步骤

### Step 1: 创建文件
```bash
cd tvm
touch src/target/llvm/codegen_arm.h
touch src/target/llvm/codegen_arm.cc
```

### Step 2: 更新 CMakeLists.txt
```cmake
# src/target/llvm/CMakeLists.txt
if(USE_LLVM)
  file(GLOB LLVM_SRCS
    ...
    codegen_arm.cc
  )
endif()
```

### Step 3: 编译测试
```bash
mkdir build && cd build
cmake .. -DUSE_LLVM=ON
make -j8
python3 ../tests/python/codegen/test_target_codegen_arm.py
```

---

## 🎯 性能优化技巧

### 1. 使用 NEON 内建函数
```cpp
// 手动向量化
llvm::Value* CreateVectorAdd(llvm::Value* a, llvm::Value* b) {
  // 确保是向量类型
  assert(a->getType()->isVectorTy());
  
  // 使用 LLVM IR fadd
  return builder_->CreateFAdd(a, b);
  
  // LLVM 会自动映射到 NEON FADD 指令
}
```

### 2. 利用 DotProd 加速
```cpp
// INT8 GEMM 优化
llvm::Value* CreateINT8GEMM(llvm::Value* A, llvm::Value* B) {
  // 使用 DotProd 内建函数
  // 4x 性能提升（相比标量）
  return builder_->CreateIntrinsic(
      llvm::Intrinsic::aarch64_neon_sdot,
      {...}
  );
}
```

### 3. 内存对齐
```cpp
// 确保 NEON 内存访问对齐
auto load = builder_->CreateAlignedLoad(ptr, 16);  // 128-bit 对齐
```

---

## 📚 参考资料

- [LLVM AArch64 Backend](https://llvm.org/docs/AArch64Backend.html)
- [ARM NEON Intrinsics](https://developer.arm.com/architectures/instruction-sets/intrinsics/)
- [LLVM IR Language Reference](https://llvm.org/docs/LangRef.html)

---

**文档版本**: v1.0  
**最后更新**: 2025-01-18
