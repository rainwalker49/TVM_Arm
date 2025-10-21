# 模块4：AI编译器技术

## 一、TVM 架构与原理

### 1. TVM 的整体架构是什么？各组件的作用是什么？

**答案：**

TVM 是端到端的深度学习编译框架，架构分为以下层次：

```
前端（Frontend）
    ↓ 导入模型
Relay IR（高层IR）
    ↓ 图优化
TIR（Tensor IR，低层IR）
    ↓ 算子优化
Target Code（C/CUDA/LLVM IR）
    ↓ 编译
Runtime（运行时库）
```

**1. 前端（Frontend）：**

支持多种框架模型导入：

```python
import tvm
from tvm import relay
import torch

# PyTorch 模型导入
torch_model = torchvision.models.resnet18(pretrained=True)
torch_model.eval()

input_shape = (1, 3, 224, 224)
input_data = torch.randn(input_shape)

# 转换为 Relay IR
scripted_model = torch.jit.trace(torch_model, input_data)
mod, params = relay.frontend.from_pytorch(scripted_model, [("input", input_shape)])

print(mod)  # Relay IR 表示
```

**2. Relay IR（高层 IR）：**

类似计算图的中间表示，支持图级优化：

```python
# Relay IR 示例
def @main(%x: Tensor[(1, 3, 224, 224), float32]) {
  %0 = nn.conv2d(%x, %weight1, ...);
  %1 = nn.batch_norm(%0, ...);
  %2 = nn.relu(%1);
  ...
}

# 图优化 Pass
with tvm.transform.PassContext(opt_level=3):
    mod = relay.transform.FoldConstant()(mod)        # 常量折叠
    mod = relay.transform.FuseOps()(mod)             # 算子融合
    mod = relay.transform.SimplifyInference()(mod)   # 推理简化
    mod = relay.transform.EliminateCommonSubexpr()(mod)  # 公共子表达式消除
```

**3. TIR（Tensor IR）：**

张量级的低层 IR，描述具体计算：

```python
import tvm.te as te

# 定义矩阵乘法
n, m, k = 1024, 1024, 1024
A = te.placeholder((n, k), name='A')
B = te.placeholder((k, m), name='B')

k_axis = te.reduce_axis((0, k), name='k')
C = te.compute((n, m), lambda i, j: te.sum(A[i, k_axis] * B[k_axis, j], axis=k_axis), name='C')

# 调度优化
s = te.create_schedule(C.op)

# Tiling
xo, yo, xi, yi = s[C].tile(C.op.axis[0], C.op.axis[1], 32, 32)
ko, ki = s[C].split(k_axis, factor=4)

# 重排序和向量化
s[C].reorder(xo, yo, ko, xi, ki, yi)
s[C].vectorize(yi)

# 生成代码
print(tvm.lower(s, [A, B, C], simple_mode=True))
```

**4. 代码生成（CodeGen）：**

```python
# 编译为 LLVM（CPU）
target = tvm.target.Target("llvm -mcpu=core-avx2")
with tvm.transform.PassContext(opt_level=3):
    lib = relay.build(mod, target=target, params=params)

# 编译为 CUDA（GPU）
target = tvm.target.Target("cuda")
with tvm.transform.PassContext(opt_level=3):
    lib = relay.build(mod, target=target, params=params)
```

**5. Runtime（运行时）：**

```python
import tvm.runtime as runtime

# 加载编译好的模型
dev = tvm.cpu(0)
module = runtime.GraphModule(lib["default"](dev))

# 推理
module.set_input("input", tvm.nd.array(input_data.numpy()))
module.run()
output = module.get_output(0).numpy()
```

---

### 2. Relay IR 和 TIR 的区别是什么？

**答案：**

| 特性 | Relay IR | TIR (Tensor IR) |
|------|----------|-----------------|
| **抽象层级** | 高层（图级） | 低层（算子级） |
| **表达对象** | 算子和数据流 | 循环和张量计算 |
| **优化粒度** | 图优化（融合、剪枝） | 循环优化（tiling、向量化） |
| **类比** | TensorFlow 计算图 | Halide, Polyhedral |
| **可移植性** | 硬件无关 | 可调度到具体硬件 |

**Relay IR 示例：**

```python
# 高层表示：描述"做什么"
def @main(%x: Tensor[(1, 64, 56, 56), float32]) {
  %0 = nn.conv2d(%x, %w1, padding=[1,1,1,1], channels=64, kernel_size=[3,3]);
  %1 = nn.relu(%0);
  %2 = nn.max_pool2d(%1, pool_size=[2,2], strides=[2,2]);
  ret %2;
}
```

**TIR 示例：**

```python
# 低层表示：描述"怎么做"
@tvm.script.ir_module
class MyModule:
    @T.prim_func
    def matmul(A: T.Buffer[(1024, 1024), "float32"],
               B: T.Buffer[(1024, 1024), "float32"],
               C: T.Buffer[(1024, 1024), "float32"]):
        for i, j in T.grid(1024, 1024):
            with T.block("C"):
                vi, vj = T.axis.remap("SS", [i, j])
                with T.init():
                    C[vi, vj] = 0.0
                for k in range(1024):
                    C[vi, vj] = C[vi, vj] + A[vi, k] * B[k, vj]
```

**转换流程：**

```python
# Relay IR → TIR 的降级（Lowering）
relay_func = relay.Function(...)
tir_func = relay.backend.lower(relay_func, target="llvm")

# TIR 可以进行 Schedule 优化
sch = tvm.tir.Schedule(tir_func)
sch.split(sch.get_loops(block)[0], factors=[32, 32])
sch.vectorize(sch.get_loops(block)[-1])
```

---

### 3. TVM 的 AutoTVM 和 AutoScheduler 的原理

**答案：**

**1. AutoTVM（模板驱动）：**

基于手写调度模板 + 搜索空间：

```python
import tvm
from tvm import te, autotvm

# 1. 定义计算
@autotvm.template("matmul")
def matmul_template(N, M, K):
    A = te.placeholder((N, K), name='A')
    B = te.placeholder((K, M), name='B')
    k = te.reduce_axis((0, K), name='k')
    C = te.compute((N, M), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name='C')
    
    s = te.create_schedule(C.op)
    
    # 2. 定义搜索空间
    cfg = autotvm.get_config()
    bn = cfg.define_knob("tile_n", [16, 32, 64])
    bm = cfg.define_knob("tile_m", [16, 32, 64])
    bk = cfg.define_knob("tile_k", [4, 8, 16])
    
    # 3. 应用调度
    xo, yo, xi, yi = s[C].tile(C.op.axis[0], C.op.axis[1], bn, bm)
    ko, ki = s[C].split(k, factor=bk)
    s[C].reorder(xo, yo, ko, xi, ki, yi)
    s[C].vectorize(yi)
    
    return s, [A, B, C]

# 4. 调优
task = autotvm.task.create("matmul", args=(1024, 1024, 1024), target="llvm")
measure_option = autotvm.measure_option(
    builder=autotvm.LocalBuilder(),
    runner=autotvm.LocalRunner(number=10, repeat=3)
)

tuner = autotvm.tuner.XGBTuner(task)
tuner.tune(
    n_trial=100,
    measure_option=measure_option,
    callbacks=[autotvm.callback.log_to_file("matmul.log")]
)

# 5. 应用最优配置
with autotvm.apply_history_best("matmul.log"):
    with tvm.target.Target("llvm"):
        s, args = matmul_template(1024, 1024, 1024)
        func = tvm.build(s, args)
```

**2. AutoScheduler（无模板）：**

自动生成调度，无需手写模板：

```python
from tvm import auto_scheduler

# 1. 定义计算（与 AutoTVM 类似）
@auto_scheduler.register_workload
def matmul(N, M, K):
    A = te.placeholder((N, K), name='A')
    B = te.placeholder((K, M), name='B')
    k = te.reduce_axis((0, K), name='k')
    C = te.compute((N, M), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name='C')
    return [A, B, C]

# 2. 创建搜索任务
target = tvm.target.Target("llvm -mcpu=core-avx2")
task = auto_scheduler.SearchTask(func=matmul, args=(1024, 1024, 1024), target=target)

# 3. 搜索策略
tune_option = auto_scheduler.TuningOptions(
    num_measure_trials=1000,
    measure_callbacks=[auto_scheduler.RecordToFile("matmul.json")],
    runner=auto_scheduler.LocalRunner(repeat=10, timeout=10)
)

# 4. 开始调优
task.tune(tune_option)

# 5. 应用最优调度
sch, args = task.apply_best("matmul.json")
func = tvm.build(sch, args, target)
```

**对比：**

| 特性 | AutoTVM | AutoScheduler |
|------|---------|---------------|
| **模板** | 需要手写 | 自动生成 |
| **搜索空间** | 预定义枚举 | 动态生成 |
| **灵活性** | 低（受模板限制） | 高 |
| **易用性** | 需要专家知识 | 自动化 |
| **效果** | 依赖模板质量 | 通常更好 |

**搜索算法：**

- **XGBoost**: 基于历史测量结果训练代价模型
- **模拟退火**: 随机搜索 + 梯度下降
- **进化算法**: 遗传算法变种

---

### 4. TVM 如何实现算子融合？

**答案：**

**融合规则：**

TVM 定义了四种算子模式：

```python
from tvm.relay.op import OpPattern

OpPattern.ELEMWISE      = 0  # 逐元素（如 relu, add）
OpPattern.BROADCAST     = 1  # 广播（如 bias_add）
OpPattern.INJECTIVE     = 2  # 单射（如 transpose）
OpPattern.COMM_REDUCE   = 3  # 可交换规约（如 sum, max）
OpPattern.OUT_ELEMWISE_FUSABLE = 4  # 输出可融合（如 conv2d）
OpPattern.TUPLE         = 7  # 元组
OpPattern.OPAQUE        = 8  # 不透明（不可融合）
```

**融合策略：**

```python
# 示例：Conv2D + BatchNorm + ReLU 融合

# 原始 Relay IR
def @main(%x: Tensor[(1, 3, 224, 224), float32]) {
  %0 = nn.conv2d(%x, %w, ...);           // OUT_ELEMWISE_FUSABLE
  %1 = nn.batch_norm(%0, %gamma, ...);   // BROADCAST
  %2 = nn.relu(%1);                       // ELEMWISE
  ret %2;
}

# 融合后
def @main(%x: Tensor[(1, 3, 224, 224), float32]) {
  %0 = fn(%p0, %p1, %p2, %p3) {
    %t0 = nn.conv2d(%p0, %w, ...);
    %t1 = nn.batch_norm(%t0, %p1, %p2, %p3, ...);
    %t2 = nn.relu(%t1);
    %t2
  };
  %1 = %0(%x, %gamma, %beta, %mean);
  ret %1;
}
```

**融合实现（源码简化）：**

```python
class FuseOps(ExprMutator):
    def fuse_patterns(self, expr):
        # 1. 构建依赖图
        dep_graph = self.build_dependency_graph(expr)
        
        # 2. 分组可融合的算子
        groups = []
        for node in dep_graph:
            if self.can_fuse(node):
                group = [node]
                # 向上融合 ELEMWISE/BROADCAST
                for parent in node.parents:
                    if parent.pattern <= OpPattern.INJECTIVE:
                        group.append(parent)
                # 向下融合
                for child in node.children:
                    if child.pattern == OpPattern.ELEMWISE:
                        group.append(child)
                groups.append(group)
        
        # 3. 生成融合后的函数
        for group in groups:
            fused_func = self.create_fused_function(group)
            self.replace(group, fused_func)
        
        return expr
    
    def can_fuse(self, node):
        # 融合条件
        if node.pattern == OpPattern.OPAQUE:
            return False
        if len(node.children) > 1:  # 多个消费者
            return False
        return True
```

**代码生成：**

融合后的算子会生成单个 Kernel：

```cpp
// 融合前：3 个 Kernel
__global__ void conv2d_kernel(...) { ... }
__global__ void batch_norm_kernel(...) { ... }
__global__ void relu_kernel(...) { ... }

// 融合后：1 个 Kernel
__global__ void fused_conv2d_batch_norm_relu_kernel(...) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Conv2D
    float conv_out = 0.0f;
    for (int k = 0; k < kernel_size; k++) {
        conv_out += input[...] * weight[...];
    }
    
    // BatchNorm (内联)
    float bn_out = (conv_out - mean) / sqrt(var + eps) * gamma + beta;
    
    // ReLU (内联)
    output[idx] = max(bn_out, 0.0f);
}
```

**性能提升：**

- **减少内存访问**: 3 次全局内存读写 → 1 次
- **减少 Kernel 启动开销**: 3 次启动 → 1 次
- **提升缓存利用**: 中间结果在寄存器中传递

---

## 二、MLIR 框架

### 5. MLIR 的核心概念是什么？

**答案：**

**MLIR（Multi-Level Intermediate Representation）** 是可复用的编译器基础设施：

**1. Dialect（方言）：**

不同抽象层次的 IR 命名空间：

```mlir
// Tensor Dialect（高层）
func.func @matmul(%A: tensor<128x128xf32>, %B: tensor<128x128xf32>) -> tensor<128x128xf32> {
  %C = linalg.matmul ins(%A, %B: tensor<128x128xf32>, tensor<128x128xf32>)
                     outs(%C_init: tensor<128x128xf32>) -> tensor<128x128xf32>
  return %C : tensor<128x128xf32>
}

// Linalg Dialect（中层）
%C = linalg.generic {
  indexing_maps = [#map0, #map1, #map2],
  iterator_types = ["parallel", "parallel", "reduction"]
}
ins(%A, %B : tensor<128x128xf32>, tensor<128x128xf32>)
outs(%C_init : tensor<128x128xf32>) {
^bb0(%a: f32, %b: f32, %c: f32):
  %mul = arith.mulf %a, %b : f32
  %add = arith.addf %c, %mul : f32
  linalg.yield %add : f32
} -> tensor<128x128xf32>

// SCF Dialect（循环）
scf.for %i = %c0 to %c128 step %c1 {
  scf.for %j = %c0 to %c128 step %c1 {
    %sum = scf.for %k = %c0 to %c128 step %c1 iter_args(%acc = %c0_f32) -> (f32) {
      %a = tensor.extract %A[%i, %k] : tensor<128x128xf32>
      %b = tensor.extract %B[%k, %j] : tensor<128x128xf32>
      %mul = arith.mulf %a, %b : f32
      %new_acc = arith.addf %acc, %mul : f32
      scf.yield %new_acc : f32
    }
    tensor.insert %sum into %C[%i, %j] : tensor<128x128xf32>
  }
}

// LLVM Dialect（低层）
llvm.func @matmul(%A: !llvm.ptr<f32>, %B: !llvm.ptr<f32>, %C: !llvm.ptr<f32>) {
  llvm.br ^bb1(%c0 : i64)
^bb1(%i: i64):
  %cond = llvm.icmp "slt" %i, %c128 : i64
  llvm.cond_br %cond, ^bb2, ^bb5
^bb2:
  ...
}
```

**2. Operation（操作）：**

MLIR 的基本单位，包含：

```cpp
// C++ 定义
def AddFOp : Arith_Op<"addf", [Pure, Commutative]> {
  let summary = "floating point addition";
  let arguments = (ins FloatLike:$lhs, FloatLike:$rhs);
  let results = (outs FloatLike:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

// 使用
%result = arith.addf %lhs, %rhs : f32
```

**3. Pass（优化）：**

模块化的转换 pass：

```cpp
// C++ 实现 Pass
class MyFusionPass : public OperationPass<FuncOp> {
  void runOnOperation() override {
    FuncOp func = getOperation();
    
    // 遍历所有操作
    func.walk([&](Operation *op) {
      if (auto conv = dyn_cast<linalg::Conv2DOp>(op)) {
        // 查找后续的 ReLU
        for (auto user : conv.getResult(0).getUsers()) {
          if (isa<linalg::ReluOp>(user)) {
            // 融合 Conv + ReLU
            fuseConvRelu(conv, user);
          }
        }
      }
    });
  }
};
```

**4. Type System（类型系统）：**

```mlir
// 内建类型
%i32 = arith.constant 42 : i32
%f64 = arith.constant 3.14 : f64
%tensor = ... : tensor<10x20xf32>
%memref = ... : memref<10x20xf32>

// 自定义类型
!my_dialect.custom_type<"param1", "param2">
```

---

### 6. MLIR 的 Linalg Dialect 如何表示计算？

**答案：**

**Linalg（Linear Algebra）** 用结构化方式表示张量计算：

**1. Generic Operation：**

```mlir
// 矩阵乘法: C[i,j] = sum_k A[i,k] * B[k,j]
%C = linalg.generic {
  indexing_maps = [
    affine_map<(i, j, k) -> (i, k)>,  // A 的索引
    affine_map<(i, j, k) -> (k, j)>,  // B 的索引
    affine_map<(i, j, k) -> (i, j)>   // C 的索引
  ],
  iterator_types = ["parallel", "parallel", "reduction"]  // 迭代器类型
}
ins(%A, %B : tensor<?x?xf32>, tensor<?x?xf32>)
outs(%C_init : tensor<?x?xf32>) {
^bb0(%a: f32, %b: f32, %c: f32):  // 循环体
  %mul = arith.mulf %a, %b : f32
  %add = arith.addf %c, %mul : f32
  linalg.yield %add : f32
} -> tensor<?x?xf32>
```

**2. Named Operations：**

常见操作有预定义版本：

```mlir
// Convolution
%output = linalg.conv_2d_nchw_fchw 
  ins(%input, %filter : tensor<1x3x224x224xf32>, tensor<64x3x7x7xf32>)
  outs(%output_init : tensor<1x64x112x112xf32>) -> tensor<1x64x112x112xf32>

// Batch MatMul
%output = linalg.batch_matmul
  ins(%A, %B : tensor<10x128x256xf32>, tensor<10x256x512xf32>)
  outs(%C_init : tensor<10x128x512xf32>) -> tensor<10x128x512xf32>

// Element-wise
%output = linalg.map
  ins(%input : tensor<10x20xf32>)
  outs(%output_init : tensor<10x20xf32>)
  (%in: f32) {
    %relu = arith.maxf %in, %c0 : f32
    linalg.yield %relu : f32
  }
```

**3. 变换和优化：**

```cpp
// Tiling
func.func @matmul_tiled(%A: tensor<1024x1024xf32>, %B: tensor<1024x1024xf32>) {
  // 原始
  %C = linalg.matmul ins(%A, %B : ...) outs(%C_init : ...) -> ...
  
  // Tiling 后
  %tiled = scf.for %i = %c0 to %c1024 step %c32 {
    scf.for %j = %c0 to %c1024 step %c32 {
      scf.for %k = %c0 to %c1024 step %c16 {
        %A_tile = tensor.extract_slice %A[%i, %k][32, 16][1, 1]
        %B_tile = tensor.extract_slice %B[%k, %j][16, 32][1, 1]
        %C_tile = linalg.matmul ins(%A_tile, %B_tile : ...) ...
        tensor.insert_slice %C_tile into %C[%i, %j][32, 32][1, 1]
      }
    }
  }
}

// Vectorization
func.func @vectorized(%input: tensor<1024xf32>) {
  // 标量版本
  %result = linalg.map ins(%input : ...) { arith.addf %x, %c1 : f32 }
  
  // 向量化
  %vec_result = vector.transfer_read %input[%c0] : tensor<1024xf32>, vector<8xf32>
  %vec_add = arith.addf %vec_result, %vec_c1 : vector<8xf32>
  vector.transfer_write %vec_add, %output[%c0] : vector<8xf32>, tensor<1024xf32>
}
```

**4. 降级到循环：**

```mlir
// Linalg → SCF
-convert-linalg-to-loops

// 结果
scf.for %i = %c0 to %c1024 step %c1 {
  scf.for %j = %c0 to %c1024 step %c1 {
    %sum = scf.for %k = %c0 to %c1024 step %c1 iter_args(%acc = %c0_f32) -> (f32) {
      %a = memref.load %A[%i, %k] : memref<1024x1024xf32>
      %b = memref.load %B[%k, %j] : memref<1024x1024xf32>
      %mul = arith.mulf %a, %b : f32
      %new_acc = arith.addf %acc, %mul : f32
      scf.yield %new_acc : f32
    }
    memref.store %sum, %C[%i, %j] : memref<1024x1024xf32>
  }
}
```

---

### 7. MLIR 和 LLVM IR 的关系是什么？

**答案：**

**MLIR** 是 **LLVM IR** 的泛化和扩展：

**1. 层次关系：**

```
High-Level Dialects (Tensor, Linalg)
          ↓
Mid-Level Dialects (SCF, Affine)
          ↓
LLVM Dialect (类似 LLVM IR)
          ↓
LLVM IR
          ↓
Machine Code
```

**2. LLVM Dialect：**

MLIR 中的 LLVM Dialect 直接对应 LLVM IR：

```mlir
// MLIR LLVM Dialect
func.func @add(%arg0: i32, %arg1: i32) -> i32 {
  %0 = llvm.add %arg0, %arg1 : i32
  return %0 : i32
}

// 翻译为 LLVM IR
define i32 @add(i32 %arg0, i32 %arg1) {
  %0 = add i32 %arg0, %arg1
  ret i32 %0
}
```

**3. 转换示例：**

```cpp
// MLIR → LLVM IR Pipeline
pm.addPass(createConvertLinalgToLoopsPass());      // Linalg → SCF
pm.addPass(createLowerAffinePass());                // Affine → Std
pm.addPass(createConvertSCFToCFPass());             // SCF → CF (控制流)
pm.addPass(createConvertFuncToLLVMPass());          // Func → LLVM
pm.addPass(createConvertArithToLLVMPass());         // Arith → LLVM
pm.addPass(createConvertMemRefToLLVMPass());        // MemRef → LLVM
pm.addPass(createReconcileUnrealizedCastsPass());   // 清理类型转换

// 最终翻译为 LLVM IR
std::string llvmIR;
llvm::raw_string_ostream os(llvmIR);
mlir::translateModuleToLLVMIR(module, os);
```

**4. 优势对比：**

| 特性 | LLVM IR | MLIR |
|------|---------|------|
| **抽象层次** | 单一（接近机器码） | 多层次 |
| **领域支持** | 通用编程语言 | 可扩展（AI、图形等） |
| **类型系统** | 固定 | 可自定义 Dialect |
| **优化** | 通用优化 | 领域特定优化 |
| **复用性** | 有限 | 高（Dialect 可组合） |

**5. 实际使用：**

```python
# PyTorch → MLIR → LLVM IR → Binary
import torch_mlir

# 1. PyTorch → MLIR
mlir_module = torch_mlir.compile(
    torch_model, 
    example_input, 
    output_type="linalg-on-tensors"
)

# 2. MLIR 优化
pm = PassManager.parse("builtin.module(func.func(tiling, vectorization))")
pm.run(mlir_module)

# 3. MLIR → LLVM IR
llvm_dialect_module = convert_to_llvm_dialect(mlir_module)
llvm_ir = translate_to_llvm_ir(llvm_dialect_module)

# 4. LLVM IR → Machine Code
engine = ExecutionEngine(llvm_ir)
result = engine.invoke("main", input_data)
```

---

## 三、编译优化技术

### 8. 介绍循环优化技术（Tiling、Unrolling、Vectorization）

**答案：**

**1. Tiling（分块）：**

将大循环分解为小块，提升缓存局部性：

```cpp
// 原始矩阵乘法
for (int i = 0; i < N; i++)
  for (int j = 0; j < N; j++)
    for (int k = 0; k < N; k++)
      C[i][j] += A[i][k] * B[k][j];

// Tiling 后
#define TILE 32
for (int ii = 0; ii < N; ii += TILE)
  for (int jj = 0; jj < N; jj += TILE)
    for (int kk = 0; kk < N; kk += TILE)
      // 小块在 L1 Cache 中
      for (int i = ii; i < min(ii+TILE, N); i++)
        for (int j = jj; j < min(jj+TILE, N); j++)
          for (int k = kk; k < min(kk+TILE, N); k++)
            C[i][j] += A[i][k] * B[k][j];

// 性能提升: 2-3× (减少 Cache Miss)
```

**TVM 实现：**

```python
s = te.create_schedule(C.op)

# 2D Tiling
xo, yo, xi, yi = s[C].tile(C.op.axis[0], C.op.axis[1], 32, 32)

# 3D Tiling (包含 reduction 轴)
ko, ki = s[C].split(k_axis, factor=16)
s[C].reorder(xo, yo, ko, xi, yi, ki)
```

**2. Unrolling（循环展开）：**

```cpp
// 原始
for (int i = 0; i < 4; i++)
  sum += array[i];

// 展开后
sum += array[0];
sum += array[1];
sum += array[2];
sum += array[3];

// 优势: 减少循环开销，增加指令级并行
```

**TVM 实现：**

```python
s[C].unroll(ki)  # 展开最内层循环
```

**3. Vectorization（向量化）：**

```cpp
// 标量代码
for (int i = 0; i < N; i++)
  c[i] = a[i] + b[i];

// SIMD 向量化 (AVX-512)
for (int i = 0; i < N; i += 16) {
  __m512 va = _mm512_load_ps(&a[i]);
  __m512 vb = _mm512_load_ps(&b[i]);
  __m512 vc = _mm512_add_ps(va, vb);
  _mm512_store_ps(&c[i], vc);
}

// 性能提升: 16× (单周期处理 16 个元素)
```

**TVM 实现：**

```python
s[C].vectorize(yi)  # 向量化最内层循环

# 生成代码
/*
  for (int y_outer = 0; y_outer < 7; ++y_outer) {
    for (int y_inner_s = 0; y_inner_s < 4; ++y_inner_s) {
      output[((y_outer * 64) + (y_inner_s * 16))] = 
        ((float16x16*)input)[...] + ((float16x16*)bias)[...];  // 向量化
    }
  }
*/
```

**4. 综合应用：**

```python
# Conv2D 优化示例
n, h, w, co, ci, kh, kw = 1, 56, 56, 64, 64, 3, 3

# Tiling
h_outer, h_inner = s[conv].split(conv.op.axis[1], factor=7)
w_outer, w_inner = s[conv].split(conv.op.axis[2], factor=7)
co_outer, co_inner = s[conv].split(conv.op.axis[3], factor=16)

# Reorder
s[conv].reorder(h_outer, w_outer, co_outer, h_inner, w_inner, co_inner, ...)

# Vectorize
s[conv].vectorize(co_inner)

# Unroll
s[conv].unroll(kh)
s[conv].unroll(kw)

# Parallel
s[conv].parallel(h_outer)
```

---

### 9. Polyhedral 模型在编译优化中的作用

**答案：**

**Polyhedral（多面体）模型** 用数学方法表示和优化循环嵌套：

**1. 核心概念：**

```
迭代域（Iteration Domain）: 循环空间
调度（Schedule）: 执行顺序
访问函数（Access Function）: 数组访问模式
依赖关系（Dependence）: 数据依赖
```

**2. 数学表示：**

```c
// 原始代码
for (int i = 0; i < N; i++)
  for (int j = 0; j < M; j++)
    C[i][j] = A[i][j] + B[i][j];

// Polyhedral 表示
Domain: D = {[i, j] : 0 <= i < N and 0 <= j < M}
Schedule: θ(i, j) = [i, j]  // 原始顺序
Access_A: f_A(i, j) = [i, j]
Access_B: f_B(i, j) = [i, j]
Access_C: f_C(i, j) = [i, j]
```

**3. 变换示例：**

```python
# 使用 ISL (Integer Set Library)
import islpy as isl

# 定义迭代域
domain = isl.Set("[N,M] -> {[i,j]: 0 <= i < N and 0 <= j < M}")

# 定义调度（交换循环）
schedule = isl.Map("[N,M] -> {[i,j] -> [j,i]}")  # j 在外层

# 应用调度
transformed = domain.apply(schedule)
print(transformed)  # {[j,i]: 0 <= j < M and 0 <= i < N}

# 生成代码
code = isl.ast_from_schedule(schedule)
```

**4. Tiling（Polyhedral 方式）：**

```python
# 原始调度: θ(i, j) = [i, j]
# Tiling 调度: θ'(i, j) = [i÷32, j÷32, i%32, j%32]

schedule = isl.Map("""
[N,M] -> {[i,j] -> [i_o, j_o, i_i, j_i]:
  i_o = floor(i/32) and j_o = floor(j/32) and
  i_i = i%32 and j_i = j%32}
""")

# 生成代码
for (int i_o = 0; i_o < N/32; i_o++)
  for (int j_o = 0; j_o < M/32; j_o++)
    for (int i_i = 0; i_i < 32; i_i++)
      for (int j_i = 0; j_i < 32; j_i++) {
        int i = i_o * 32 + i_i;
        int j = j_o * 32 + j_i;
        C[i][j] = A[i][j] + B[i][j];
      }
```

**5. 依赖分析：**

```c
// 示例：存在依赖
for (int i = 1; i < N; i++)
  A[i] = A[i-1] + B[i];  // A[i] 依赖 A[i-1]

// Polyhedral 依赖表示
Dependence = {[i] -> [i-1] : 1 <= i < N}

// 合法性检查：调度必须保持依赖顺序
// θ(i-1) < θ(i) 对所有 i ∈ [1, N)
```

**6. MLIR Affine Dialect：**

MLIR 的 Affine Dialect 基于 Polyhedral 模型：

```mlir
func.func @matmul(%A: memref<128x128xf32>, %B: memref<128x128xf32>, %C: memref<128x128xf32>) {
  affine.for %i = 0 to 128 {
    affine.for %j = 0 to 128 {
      affine.for %k = 0 to 128 {
        %a = affine.load %A[%i, %k] : memref<128x128xf32>
        %b = affine.load %B[%k, %j] : memref<128x128xf32>
        %c = affine.load %C[%i, %j] : memref<128x128xf32>
        %prod = arith.mulf %a, %b : f32
        %sum = arith.addf %c, %prod : f32
        affine.store %sum, %C[%i, %j] : memref<128x128xf32>
      }
    }
  }
  return
}

// 自动应用 Polyhedral 优化
-affine-loop-tile="tile-size=32"
-affine-loop-fusion
-affine-vectorize
```

---

### 10. 如何设计一个新的编译器 Pass？

**答案：**

以 **MLIR Pass** 为例：

**1. Pass 框架：**

```cpp
#include "mlir/Pass/Pass.h"
#include "mlir/IR/BuiltinOps.h"

namespace {
// 定义 Pass
class MyOptimizationPass : public mlir::OperationPass<mlir::FuncOp> {
public:
  // Pass 标识
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MyOptimizationPass)
  
  // Pass 名称和描述
  StringRef getArgument() const final { return "my-optimization"; }
  StringRef getDescription() const final { 
    return "My custom optimization pass"; 
  }
  
  // 主要逻辑
  void runOnOperation() override {
    mlir::FuncOp func = getOperation();
    
    // 遍历函数中的所有操作
    func.walk([&](mlir::Operation *op) {
      if (shouldOptimize(op)) {
        optimizeOperation(op);
      }
    });
  }
  
private:
  bool shouldOptimize(mlir::Operation *op) {
    // 判断是否需要优化
    return llvm::isa<mlir::arith::AddFOp>(op);
  }
  
  void optimizeOperation(mlir::Operation *op) {
    // 执行优化
    // 例如: 常量折叠 addrewrite
    auto addOp = llvm::cast<mlir::arith::AddFOp>(op);
    
    // 获取操作数
    auto lhs = addOp.getLhs();
    auto rhs = addOp.getRhs();
    
    // 检查是否为常量
    auto lhsConst = lhs.getDefiningOp<mlir::arith::ConstantOp>();
    auto rhsConst = rhs.getDefiningOp<mlir::arith::ConstantOp>();
    
    if (lhsConst && rhsConst) {
      // 计算结果
      auto lhsValue = lhsConst.getValue();
      auto rhsValue = rhsConst.getValue();
      auto result = /* 执行加法 */;
      
      // 替换为常量
      mlir::OpBuilder builder(op);
      auto newConst = builder.create<mlir::arith::ConstantOp>(
        op->getLoc(), result
      );
      op->replaceAllUsesWith(newConst);
      op->erase();
    }
  }
};

} // namespace

// 注册 Pass
std::unique_ptr<mlir::Pass> createMyOptimizationPass() {
  return std::make_unique<MyOptimizationPass>();
}
```

**2. Pattern Rewriting：**

更高级的 Pass 使用模式匹配：

```cpp
#include "mlir/Transforms/DialectConversion.h"

// 定义重写模式
struct AddZeroElimination : public mlir::OpRewritePattern<mlir::arith::AddFOp> {
  using OpRewritePattern::OpRewritePattern;
  
  mlir::LogicalResult matchAndRewrite(
      mlir::arith::AddFOp op,
      mlir::PatternRewriter &rewriter) const override {
    
    // 匹配模式: x + 0 = x
    auto lhs = op.getLhs();
    auto rhs = op.getRhs();
    
    if (auto rhsConst = rhs.getDefiningOp<mlir::arith::ConstantOp>()) {
      if (isZero(rhsConst.getValue())) {
        // 重写: 用 lhs 替换整个操作
        rewriter.replaceOp(op, lhs);
        return mlir::success();
      }
    }
    
    return mlir::failure();
  }
};

// 应用重写
class MyPass : public mlir::OperationPass<mlir::FuncOp> {
  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&getContext());
    patterns.add<AddZeroElimination>(&getContext());
    
    if (mlir::failed(mlir::applyPatternsAndFoldGreedily(
          getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
```

**3. TVM Pass 示例：**

```python
# Python 层定义 Pass
@tvm.ir.transform.module_pass(opt_level=2)
class MyFusionPass:
    def transform_module(self, mod, ctx):
        # 遍历模块中的所有函数
        for gvar, func in mod.functions.items():
            if isinstance(func, relay.Function):
                func = self.optimize_function(func)
                mod[gvar] = func
        return mod
    
    def optimize_function(self, func):
        # 查找可融合的模式
        class FusionMutator(relay.ExprMutator):
            def visit_call(self, call):
                # 匹配 Conv2D + ReLU
                if isinstance(call.op, relay.Op) and call.op.name == "nn.relu":
                    arg = self.visit(call.args[0])
                    if isinstance(arg, relay.Call) and arg.op.name == "nn.conv2d":
                        # 创建融合算子
                        return relay.Call(
                            relay.Op.get("nn.conv2d_relu"),
                            arg.args,
                            arg.attrs
                        )
                return super().visit_call(call)
        
        return FusionMutator().visit(func)

# 注册和使用
@tvm.ir.transform.module_pass(opt_level=2, name="MyFusion")
def MyFusion():
    return MyFusionPass()

# 应用
with tvm.transform.PassContext(opt_level=3):
    mod = MyFusion()(mod)
```

**4. Pass 组织：**

```cpp
// Pass Pipeline
mlir::PassManager pm(&context);

// 添加 Pass
pm.addPass(mlir::createCSEPass());              // 公共子表达式消除
pm.addPass(mlir::createCanonicalizerPass());    // 规范化
pm.addPass(createMyOptimizationPass());         // 自定义 Pass
pm.addPass(mlir::createLoopFusionPass());       // 循环融合

// 运行
if (mlir::failed(pm.run(module))) {
  llvm::errs() << "Pass failed\n";
}
```

---

## 四、学习资源

### 推荐资料：
1. **TVM 官方文档**: https://tvm.apache.org/docs/
2. **MLIR 官方文档**: https://mlir.llvm.org/
3. **论文**:
   - TVM: An Automated End-to-End Optimizing Compiler for Deep Learning (OSDI 2018)
   - MLIR: A Compiler Infrastructure for the End of Moore's Law (CGO 2020)
4. **课程**:
   - CMU 15-745: Optimizing Compilers
   - MIT 6.172: Performance Engineering

### 实践项目：
1. 使用 TVM 优化自己的模型
2. 为 MLIR 添加自定义 Dialect
3. 实现一个简单的算子融合 Pass
4. 对比不同调度策略的性能

---

**下一步**: 继续学习模块 5（硬件架构与优化）。
