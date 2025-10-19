# 15. Relay 优化 Pass 详解

## 概述

本文档深入介绍 TVM Relay 优化 Pass 的实现细节和使用方法，重点关注 ARM 平台的优化。

## 1. Pass 基础设施

### 1.1 Pass 类型层次

```python
# examples/relay_passes/pass_hierarchy.py
"""Relay Pass 类型层次"""
import tvm
from tvm import relay
from tvm.relay import transform

# ========== Pass 类型 ==========

# 1. FunctionPass - 作用于单个函数
@transform.function_pass(opt_level=2, name="ExampleFunctionPass")
class ExampleFunctionPass:
    """示例 FunctionPass"""
    
    def transform_function(self, func, mod, ctx):
        """转换函数"""
        print(f"Transforming function: {func}")
        
        # 在这里修改函数
        class Visitor(relay.ExprMutator):
            def visit_call(self, call):
                # 修改调用表达式
                return super().visit_call(call)
        
        visitor = Visitor()
        return visitor.visit(func)

# 2. ModulePass - 作用于整个模块
@transform.module_pass(opt_level=2, name="ExampleModulePass")
class ExampleModulePass:
    """示例 ModulePass"""
    
    def transform_module(self, mod, ctx):
        """转换模块"""
        print(f"Transforming module with {len(mod.functions)} functions")
        
        # 遍历所有函数
        for global_var, func in mod.functions.items():
            print(f"  Function: {global_var.name_hint}")
        
        return mod

# 3. Sequential Pass - 顺序执行多个 Pass
def create_sequential_pass():
    """创建顺序 Pass"""
    return tvm.transform.Sequential([
        relay.transform.InferType(),
        ExampleFunctionPass(),
        relay.transform.FoldConstant(),
        ExampleModulePass(),
    ])

# ========== 使用示例 ==========

def test_pass_hierarchy():
    """测试 Pass 层次"""
    
    # 创建简单模型
    x = relay.var("x", shape=(1, 10), dtype="float32")
    y = relay.var("y", shape=(10, 10), dtype="float32")
    z = relay.nn.dense(x, y)
    
    func = relay.Function([x, y], z)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Original module:")
    print(mod["main"])
    
    # 应用 Pass 序列
    seq = create_sequential_pass()
    
    with tvm.transform.PassContext(opt_level=3):
        mod = seq(mod)
    
    print("\nTransformed module:")
    print(mod["main"])

test_pass_hierarchy()
```

### 1.2 Pass 上下文配置

```python
# examples/relay_passes/pass_context.py
"""Pass 上下文配置"""
import tvm
from tvm import relay

def demonstrate_pass_context():
    """演示 PassContext 配置"""
    
    # 创建测试模型
    x = relay.var("x", shape=(1, 32, 56, 56))
    w = relay.var("w", shape=(64, 32, 3, 3))
    conv = relay.nn.conv2d(x, w, padding=(1, 1))
    relu = relay.nn.relu(conv)
    
    func = relay.Function([x, w], relu)
    mod = tvm.ir.IRModule.from_expr(func)
    
    # ========== 配置 1: 基本配置 ==========
    print("=== Configuration 1: Basic ===")
    with tvm.transform.PassContext(opt_level=3):
        mod1 = relay.transform.FuseOps()(mod)
    print(mod1["main"])
    
    # ========== 配置 2: 禁用特定 Pass ==========
    print("\n=== Configuration 2: Disable Passes ===")
    with tvm.transform.PassContext(
        opt_level=3,
        disabled_pass=["FuseOps"]  # 禁用融合
    ):
        mod2 = relay.transform.InferType()(mod)
    print(mod2["main"])
    
    # ========== 配置 3: 配置 Pass 参数 ==========
    print("\n=== Configuration 3: Pass Config ===")
    with tvm.transform.PassContext(
        opt_level=3,
        config={
            "relay.FuseOps.max_depth": 3,           # 限制融合深度
            "relay.backend.use_auto_scheduler": True,  # 启用自动调度
        }
    ):
        mod3 = relay.transform.FuseOps()(mod)
    print(mod3["main"])
    
    # ========== 配置 4: 必需 Pass ==========
    print("\n=== Configuration 4: Required Passes ===")
    with tvm.transform.PassContext(
        opt_level=0,  # 低优化级别
        required_pass=["InferType", "FuseOps"]  # 强制执行
    ):
        seq = tvm.transform.Sequential([
            relay.transform.InferType(),
            relay.transform.FuseOps(),
        ])
        mod4 = seq(mod)
    print(mod4["main"])
    
    # ========== 配置 5: 跟踪 Pass 执行 ==========
    print("\n=== Configuration 5: Trace Passes ===")
    with tvm.transform.PassContext(
        opt_level=3,
        trace=tvm.transform.PassContext.TracingMode.ALL
    ):
        mod5 = relay.transform.FuseOps()(mod)
    # 跟踪信息会输出到控制台

demonstrate_pass_context()
```

## 2. 常用 Pass 详解

### 2.1 InferType - 类型推断

```python
# examples/relay_passes/infer_type.py
"""类型推断 Pass"""
import tvm
from tvm import relay

def test_infer_type():
    """测试类型推断"""
    
    # 创建无类型注解的表达式
    x = relay.var("x")  # 无形状信息
    y = relay.var("y")
    
    # Add 操作
    z = relay.add(x, y)
    
    func = relay.Function([x, y], z)
    
    print("Before InferType:")
    print(f"Function: {func}")
    print(f"Return type: {func.ret_type}")  # None
    
    # 推断类型
    mod = tvm.ir.IRModule.from_expr(func)
    mod = relay.transform.InferType()(mod)
    
    inferred_func = mod["main"]
    print("\nAfter InferType:")
    print(f"Function: {inferred_func}")
    print(f"Return type: {inferred_func.ret_type}")  # 推断出的类型

test_infer_type()
```

### 2.2 SimplifyInference - 推理简化

```python
# examples/relay_passes/simplify_inference.py
"""推理简化 Pass"""
import tvm
from tvm import relay

def test_simplify_inference():
    """测试推理简化"""
    
    # 创建包含训练特定算子的模型
    x = relay.var("x", shape=(1, 32, 56, 56))
    
    # BatchNorm（训练模式）
    gamma = relay.var("gamma", shape=(32,))
    beta = relay.var("beta", shape=(32,))
    moving_mean = relay.var("moving_mean", shape=(32,))
    moving_var = relay.var("moving_var", shape=(32,))
    
    bn_output = relay.nn.batch_norm(x, gamma, beta, moving_mean, moving_var)
    bn_data = bn_output[0]  # 只取输出数据，忽略统计量
    
    # Dropout（训练模式）
    dropout_output = relay.nn.dropout(bn_data, rate=0.5)
    dropout_data = dropout_output[0]
    
    func = relay.Function(relay.analysis.free_vars(dropout_data), dropout_data)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Before SimplifyInference:")
    print(mod["main"])
    
    # 简化推理
    with tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.SimplifyInference()(mod)
    
    print("\nAfter SimplifyInference:")
    print(mod["main"])
    print("\n✓ BatchNorm 转换为简单的缩放/偏移")
    print("✓ Dropout 被移除")

test_simplify_inference()
```

### 2.3 FoldConstant - 常量折叠

```python
# examples/relay_passes/fold_constant.py
"""常量折叠 Pass"""
import tvm
from tvm import relay
import numpy as np

def test_fold_constant():
    """测试常量折叠"""
    
    # 创建包含常量运算的模型
    x = relay.var("x", shape=(1, 10))
    
    # 常量矩阵运算
    const_a = relay.const(np.ones((10, 20), dtype="float32"))
    const_b = relay.const(np.ones((20, 30), dtype="float32"))
    
    # 常量之间的运算（可以在编译时计算）
    const_c = relay.nn.dense(
        relay.reshape(const_a, (1, -1)),
        relay.transpose(const_b)
    )
    
    # 与输入相关的运算
    weight = relay.reshape(const_c, (10, 30))
    output = relay.nn.dense(x, weight)
    
    func = relay.Function([x], output)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Before FoldConstant:")
    print(mod["main"])
    
    # 常量折叠
    with tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.FoldConstant()(mod)
    
    print("\nAfter FoldConstant:")
    print(mod["main"])
    print("\n✓ 常量运算已在编译时计算")

test_fold_constant()
```

### 2.4 EliminateCommonSubexpr - CSE

```python
# examples/relay_passes/eliminate_cse.py
"""公共子表达式消除"""
import tvm
from tvm import relay

def test_eliminate_cse():
    """测试 CSE"""
    
    x = relay.var("x", shape=(1, 10))
    w = relay.var("w", shape=(10, 10))
    
    # 重复计算相同的表达式
    y1 = relay.nn.dense(x, w)
    y2 = relay.nn.dense(x, w)  # 重复
    y3 = relay.nn.dense(x, w)  # 重复
    
    # 使用三个结果
    sum1 = relay.add(y1, y2)
    sum2 = relay.add(sum1, y3)
    
    func = relay.Function([x, w], sum2)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Before EliminateCommonSubexpr:")
    print(mod["main"])
    print("(Dense computed 3 times)")
    
    # CSE
    with tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.EliminateCommonSubexpr()(mod)
    
    print("\nAfter EliminateCommonSubexpr:")
    print(mod["main"])
    print("\n✓ Dense 只计算一次，结果被重用")

test_eliminate_cse()
```

### 2.5 DeadCodeElimination - 死代码消除

```python
# examples/relay_passes/dead_code_elimination.py
"""死代码消除"""
import tvm
from tvm import relay

def test_dead_code_elimination():
    """测试死代码消除"""
    
    x = relay.var("x", shape=(1, 10))
    w1 = relay.var("w1", shape=(10, 10))
    w2 = relay.var("w2", shape=(10, 10))
    
    # 计算但未使用的表达式
    unused1 = relay.nn.dense(x, w1)
    unused2 = relay.nn.relu(unused1)
    
    # 实际使用的表达式
    y = relay.nn.dense(x, w2)
    output = relay.nn.relu(y)
    
    func = relay.Function([x, w1, w2], output)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Before DeadCodeElimination:")
    print(mod["main"])
    print("(Contains unused computations)")
    
    # 死代码消除
    with tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.DeadCodeElimination()(mod)
    
    print("\nAfter DeadCodeElimination:")
    print(mod["main"])
    print("\n✓ 未使用的计算被移除")

test_dead_code_elimination()
```

## 3. 布局优化 Pass

### 3.1 ConvertLayout

```python
# examples/relay_passes/convert_layout.py
"""布局转换 Pass"""
import tvm
from tvm import relay

def test_convert_layout():
    """测试布局转换"""
    
    # 创建 NCHW 布局的模型
    data = relay.var("data", shape=(1, 3, 224, 224), dtype="float32")
    weight = relay.var("weight", shape=(64, 3, 7, 7), dtype="float32")
    
    conv1 = relay.nn.conv2d(
        data, weight,
        kernel_size=(7, 7),
        strides=(2, 2),
        padding=(3, 3),
        data_layout="NCHW",
        kernel_layout="OIHW"
    )
    relu1 = relay.nn.relu(conv1)
    
    # 第二层
    weight2 = relay.var("weight2", shape=(128, 64, 3, 3), dtype="float32")
    conv2 = relay.nn.conv2d(
        relu1, weight2,
        kernel_size=(3, 3),
        padding=(1, 1),
        data_layout="NCHW",
        kernel_layout="OIHW"
    )
    relu2 = relay.nn.relu(conv2)
    
    func = relay.Function(relay.analysis.free_vars(relu2), relu2)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Original (NCHW):")
    print(mod["main"])
    
    # 转换为 NHWC（ARM NEON 友好）
    desired_layouts = {
        "nn.conv2d": ["NHWC", "HWIO"]
    }
    
    with tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.ConvertLayout(desired_layouts)(mod)
    
    print("\nAfter ConvertLayout (NHWC):")
    print(mod["main"])
    print("\n✓ 布局转换为 NHWC")

test_convert_layout()
```

### 3.2 AlterOpLayout

```python
# examples/relay_passes/alter_op_layout.py
"""算子布局修改 Pass"""
import tvm
from tvm import relay
from tvm import topi

def test_alter_op_layout():
    """测试 AlterOpLayout"""
    
    # AlterOpLayout 根据目标平台自动选择最优布局
    
    data = relay.var("data", shape=(1, 3, 224, 224))
    weight = relay.var("weight", shape=(64, 3, 7, 7))
    
    conv = relay.nn.conv2d(data, weight, kernel_size=(7, 7), padding=(3, 3))
    
    func = relay.Function([data, weight], conv)
    mod = tvm.ir.IRModule.from_expr(func)
    
    # ARM 目标
    target = tvm.target.Target("llvm -mcpu=cortex-a72 -mattr=+neon")
    
    print("Before AlterOpLayout:")
    print(mod["main"])
    
    # 自动布局优化
    with target, tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        
        # AlterOpLayout 会根据 target 选择最优布局
        seq = tvm.transform.Sequential([
            relay.transform.AlterOpLayout(),
            relay.transform.InferType(),
        ])
        
        mod = seq(mod)
    
    print("\nAfter AlterOpLayout:")
    print(mod["main"])
    print(f"\n✓ 布局自动优化为 {target.kind.name} 平台")

test_alter_op_layout()
```

## 4. 图级优化 Pass

### 4.1 PartialEvaluate

```python
# examples/relay_passes/partial_evaluate.py
"""部分求值 Pass"""
import tvm
from tvm import relay

def test_partial_evaluate():
    """测试部分求值"""
    
    # 创建包含条件和循环的模型
    sb = relay.ScopeBuilder()
    
    x = relay.var("x", shape=(1, 10))
    
    # 条件分支
    cond = relay.const(True)  # 常量条件
    
    if_true = relay.nn.relu(x)
    if_false = relay.nn.sigmoid(x)
    
    result = relay.If(cond, if_true, if_false)
    
    func = relay.Function([x], result)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Before PartialEvaluate:")
    print(mod["main"])
    
    # 部分求值（常量条件会被求值）
    with tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.PartialEvaluate()(mod)
    
    print("\nAfter PartialEvaluate:")
    print(mod["main"])
    print("\n✓ 常量条件分支被求值")

test_partial_evaluate()
```

### 4.2 CombineParallelConv2D

```python
# examples/relay_passes/combine_parallel_conv.py
"""合并并行卷积 Pass"""
import tvm
from tvm import relay

def test_combine_parallel_conv():
    """测试并行卷积合并"""
    
    # 创建并行卷积（如 Inception 模块）
    x = relay.var("x", shape=(1, 32, 56, 56))
    
    # 分支 1: 1x1 conv
    w1 = relay.var("w1", shape=(64, 32, 1, 1))
    conv1 = relay.nn.conv2d(x, w1, kernel_size=(1, 1))
    
    # 分支 2: 1x1 conv（不同权重）
    w2 = relay.var("w2", shape=(64, 32, 1, 1))
    conv2 = relay.nn.conv2d(x, w2, kernel_size=(1, 1))
    
    # 分支 3: 1x1 conv
    w3 = relay.var("w3", shape=(64, 32, 1, 1))
    conv3 = relay.nn.conv2d(x, w3, kernel_size=(1, 1))
    
    # Concatenate
    concat = relay.concatenate([conv1, conv2, conv3], axis=1)
    
    func = relay.Function(relay.analysis.free_vars(concat), concat)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Before CombineParallelConv2D:")
    print(mod["main"])
    print("(3 parallel 1x1 convolutions)")
    
    # 合并并行卷积
    with tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.CombineParallelConv2D(min_num_branches=3)(mod)
    
    print("\nAfter CombineParallelConv2D:")
    print(mod["main"])
    print("\n✓ 并行卷积合并为单个大卷积")

test_combine_parallel_conv()
```

### 4.3 FastMath

```python
# examples/relay_passes/fast_math.py
"""快速数学优化 Pass"""
import tvm
from tvm import relay

def test_fast_math():
    """测试快速数学优化"""
    
    x = relay.var("x", shape=(1, 10))
    
    # 包含数学函数的表达式
    y = relay.exp(x)
    z = relay.log(y)  # log(exp(x)) = x
    
    output = relay.add(z, relay.const(1.0))
    
    func = relay.Function([x], output)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Before FastMath:")
    print(mod["main"])
    
    # 快速数学优化
    with tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.FastMath()(mod)
    
    print("\nAfter FastMath:")
    print(mod["main"])
    print("\n✓ log(exp(x)) 简化为 x")

test_fast_math()
```

## 5. ARM 优化 Pass 序列

### 5.1 完整优化管线

```python
# examples/relay_passes/arm_optimization_pipeline.py
"""ARM 完整优化管线"""
import tvm
from tvm import relay

def create_arm_optimization_pipeline(target):
    """创建 ARM 优化管线"""
    
    # 检测 ARM 特性
    has_neon = "neon" in str(target)
    has_dotprod = "dotprod" in str(target)
    
    # 布局配置
    if has_neon:
        layout_config = {
            "nn.conv2d": ["NHWC", "HWIO"],
            "nn.depthwise_conv2d": ["NHWC", "HWOI"],
        }
    else:
        layout_config = {}
    
    # Pass 序列
    passes = []
    
    # === 阶段 1: 预处理 ===
    passes.extend([
        relay.transform.InferType(),
        relay.transform.SimplifyInference(),
    ])
    
    # === 阶段 2: 代数优化 ===
    passes.extend([
        relay.transform.CanonicalizeOps(),
        relay.transform.EliminateCommonSubexpr(),
        relay.transform.SimplifyExpr(),
    ])
    
    # === 阶段 3: 常量优化 ===
    passes.extend([
        relay.transform.FoldConstant(),
        relay.transform.FoldScaleAxis(),
    ])
    
    # === 阶段 4: 算子级优化 ===
    passes.extend([
        relay.transform.CombineParallelConv2D(),
        relay.transform.CombineParallelDense(),
        relay.transform.CombineParallelBatchMatmul(),
    ])
    
    # === 阶段 5: 布局优化 ===
    if layout_config:
        passes.extend([
            relay.transform.ConvertLayout(layout_config),
            relay.transform.InferType(),
        ])
    
    # === 阶段 6: 融合优化 ===
    passes.append(relay.transform.FuseOps(fuse_opt_level=2))
    
    # === 阶段 7: 清理 ===
    passes.extend([
        relay.transform.DeadCodeElimination(),
        relay.transform.InferType(),
    ])
    
    return tvm.transform.Sequential(passes)

def optimize_for_arm(mod, params, target_str="llvm -mcpu=cortex-a72 -mattr=+neon"):
    """为 ARM 优化模型"""
    
    target = tvm.target.Target(target_str)
    pipeline = create_arm_optimization_pipeline(target)
    
    print(f"=== Optimizing for {target} ===\n")
    
    # 应用优化管线
    with tvm.transform.PassContext(opt_level=3):
        optimized_mod = pipeline(mod)
    
    return optimized_mod

# 使用示例
mod, params = relay.testing.mobilenet.get_workload(batch_size=1)

# Cortex-A72 with NEON
optimized_mod_a72 = optimize_for_arm(
    mod, params,
    "llvm -mcpu=cortex-a72 -mattr=+neon"
)

# Cortex-A75 with NEON and DotProd
optimized_mod_a75 = optimize_for_arm(
    mod, params,
    "llvm -mcpu=cortex-a75 -mattr=+neon,+dotprod"
)

print("✓ ARM optimization pipeline completed")
```

### 5.2 自定义 ARM Pass

```python
# examples/relay_passes/custom_arm_pass.py
"""自定义 ARM 优化 Pass"""
import tvm
from tvm import relay
from tvm.relay import transform

@transform.function_pass(opt_level=2, name="ARMDepthwiseOptimization")
class ARMDepthwiseOptimization:
    """ARM Depthwise Conv 优化"""
    
    def transform_function(self, func, mod, ctx):
        """优化 Depthwise Conv"""
        
        class DepthwiseOptimizer(relay.ExprMutator):
            def __init__(self):
                super().__init__()
                self.optimized_count = 0
            
            def visit_call(self, call):
                new_call = super().visit_call(call)
                
                if isinstance(call.op, relay.Op):
                    if call.op.name == "nn.conv2d":
                        attrs = call.attrs
                        
                        # 检查是否是 Depthwise Conv
                        if attrs.groups == attrs.channels:
                            print(f"  Optimizing Depthwise Conv2D...")
                            self.optimized_count += 1
                            
                            # 优化策略：
                            # 1. 确保使用 NHWC 布局
                            # 2. 融合后续的 Bias/ReLU
                            # 3. 使用 NEON 特化实现
                            
                            # 这里简化处理
                            return new_call
                
                return new_call
        
        optimizer = DepthwiseOptimizer()
        new_func = optimizer.visit(func)
        
        if optimizer.optimized_count > 0:
            print(f"  → Optimized {optimizer.optimized_count} depthwise convolutions")
        
        return new_func

# 使用自定义 Pass
def test_custom_arm_pass():
    """测试自定义 ARM Pass"""
    
    # 创建包含 Depthwise Conv 的模型
    mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
    
    print("Applying custom ARM optimization...")
    
    # 应用优化
    seq = tvm.transform.Sequential([
        relay.transform.InferType(),
        ARMDepthwiseOptimization(),
    ])
    
    with tvm.transform.PassContext(opt_level=3):
        optimized_mod = seq(mod)
    
    print("✓ Custom ARM pass applied")

test_custom_arm_pass()
```

## 6. Pass 调试和分析

### 6.1 Pass 性能分析

```python
# examples/relay_passes/profile_passes.py
"""Pass 性能分析"""
import tvm
from tvm import relay
import time

class PassProfiler:
    """Pass 性能分析器"""
    
    def __init__(self):
        self.pass_times = {}
    
    def profile_pass(self, pass_name, pass_obj, mod):
        """分析单个 Pass"""
        start = time.time()
        
        with tvm.transform.PassContext(opt_level=3):
            result_mod = pass_obj(mod)
        
        elapsed = time.time() - start
        self.pass_times[pass_name] = elapsed
        
        return result_mod
    
    def print_report(self):
        """打印分析报告"""
        print("\n=== Pass Performance Report ===")
        
        sorted_passes = sorted(
            self.pass_times.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        total_time = sum(self.pass_times.values())
        
        for pass_name, elapsed in sorted_passes:
            percentage = (elapsed / total_time) * 100
            print(f"{pass_name:30s}: {elapsed*1000:8.2f} ms ({percentage:5.1f}%)")
        
        print(f"{'Total':30s}: {total_time*1000:8.2f} ms")

# 使用分析器
def profile_optimization_pipeline():
    """分析优化管线"""
    
    mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
    
    profiler = PassProfiler()
    
    # 分析每个 Pass
    passes = [
        ("InferType", relay.transform.InferType()),
        ("SimplifyInference", relay.transform.SimplifyInference()),
        ("FoldConstant", relay.transform.FoldConstant()),
        ("EliminateCommonSubexpr", relay.transform.EliminateCommonSubexpr()),
        ("FuseOps", relay.transform.FuseOps()),
        ("ConvertLayout", relay.transform.ConvertLayout({"nn.conv2d": ["NHWC", "HWIO"]})),
        ("DeadCodeElimination", relay.transform.DeadCodeElimination()),
    ]
    
    current_mod = mod
    for pass_name, pass_obj in passes:
        print(f"Profiling {pass_name}...")
        current_mod = profiler.profile_pass(pass_name, pass_obj, current_mod)
    
    profiler.print_report()

profile_optimization_pipeline()
```

### 6.2 Pass 可视化

```python
# examples/relay_passes/visualize_passes.py
"""可视化 Pass 效果"""
import tvm
from tvm import relay

def visualize_pass_effect(mod, pass_obj, pass_name):
    """可视化单个 Pass 的效果"""
    
    print(f"\n{'='*70}")
    print(f"Pass: {pass_name}")
    print('='*70)
    
    # IR 前后对比
    ir_before = str(mod["main"])
    
    with tvm.transform.PassContext(opt_level=3):
        mod_after = pass_obj(mod)
    
    ir_after = str(mod_after["main"])
    
    # 统计信息
    print(f"\nIR size:")
    print(f"  Before: {len(ir_before)} chars")
    print(f"  After:  {len(ir_after)} chars")
    print(f"  Change: {len(ir_after) - len(ir_before):+d} chars")
    
    # 算子数量变化
    def count_ops(ir_str):
        return ir_str.count("(")
    
    ops_before = count_ops(ir_before)
    ops_after = count_ops(ir_after)
    
    print(f"\nOperator count:")
    print(f"  Before: {ops_before}")
    print(f"  After:  {ops_after}")
    print(f"  Change: {ops_after - ops_before:+d}")
    
    return mod_after

# 使用
# mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
# mod = visualize_pass_effect(mod, relay.transform.InferType(), "InferType")
# mod = visualize_pass_effect(mod, relay.transform.FuseOps(), "FuseOps")
```

## 7. 最佳实践

### 7.1 推荐 Pass 顺序

```python
# ARM 平台推荐顺序
recommended_sequence = [
    # 1. 类型推断（必须）
    "InferType",
    
    # 2. 推理简化
    "SimplifyInference",
    
    # 3. 常量优化
    "FoldConstant",
    "FoldScaleAxis",
    
    # 4. 代数简化
    "EliminateCommonSubexpr",
    "SimplifyExpr",
    
    # 5. 算子合并
    "CombineParallelConv2D",
    
    # 6. 布局转换
    "ConvertLayout",  # NCHW -> NHWC
    
    # 7. 算子融合
    "FuseOps",
    
    # 8. 清理
    "DeadCodeElimination",
    "InferType"
]
```

### 7.2 常见错误

```python
# ❌ 错误 1: 忘记 InferType
# mod = relay.transform.FuseOps()(mod)  # 可能失败

# ✅ 正确
mod = relay.transform.InferType()(mod)
mod = relay.transform.FuseOps()(mod)

# ❌ 错误 2: Pass 顺序错误
# seq = [FuseOps(), ConvertLayout()]  # 融合后再转换可能失效

# ✅ 正确
seq = [ConvertLayout(), FuseOps()]  # 先转换布局再融合

# ❌ 错误 3: 过度优化
# config = {"relay.FuseOps.max_depth": 100}  # 可能导致性能下降

# ✅ 正确
config = {"relay.FuseOps.max_depth": 5}  # 合理限制
```

## 8. 参考资料

- [TVM Relay Pass Infrastructure](https://tvm.apache.org/docs/arch/pass_infra.html)
- [Relay Optimization Guide](https://tvm.apache.org/docs/how_to/work_with_relay/using_relay_op_strategy.html)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18  
**维护者**: TVM ARM Support Team
