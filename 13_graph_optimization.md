# 13. Relay 图优化 Pass

## 概述

Relay 图优化是 TVM 编译流程的核心环节，通过一系列优化 Pass 来提升模型性能。本文档介绍 ARM 平台相关的图优化技术。

## 1. Relay Pass 架构

### 1.1 Pass 层次结构

```
Relay Pass Hierarchy
├── ModulePass
│   └── 作用于整个 IRModule
├── FunctionPass
│   └── 作用于单个 Function
└── SequentialPass
    └── 按顺序执行多个 Pass

Pass 执行流程:
1. PassContext 配置（opt_level, disabled_pass等）
2. Pass 注册和依赖解析
3. 按依赖顺序执行 Pass
4. 验证和结果返回
```

### 1.2 内置 Pass 列表

```python
# examples/graph_optimization/list_passes.py
"""列出所有可用的 Relay Pass"""
import tvm
from tvm import relay

def list_relay_passes():
    """列出内置 Pass"""
    
    # 获取所有注册的 Pass
    pass_info = relay.transform.PassInfo
    
    print("=== Relay Optimization Passes ===\n")
    
    # 分类列出
    categories = {
        "算子融合": [
            "FuseOps",                    # 算子融合
            "FoldConstant",               # 常量折叠
            "CombineParallelConv2D",      # 并行 Conv2D 合并
            "CombineParallelDense",       # 并行 Dense 合并
            "CombineParallelBatchMatmul", # 并行 BatchMatmul 合并
        ],
        "算子简化": [
            "SimplifyInference",          # 推理简化（移除 Dropout 等）
            "EliminateCommonSubexpr",     # 公共子表达式消除
            "DeadCodeElimination",        # 死代码消除
            "SimplifyExpr",               # 表达式简化
        ],
        "布局优化": [
            "ConvertLayout",              # 布局转换
            "CanonicalizeOps",            # 算子规范化
            "AlterOpLayout",              # 算子布局修改
        ],
        "量化相关": [
            "FoldScaleAxis",              # 缩放轴折叠
            "BackwardFoldScaleAxis",      # 反向缩放轴折叠
            "ForwardFoldScaleAxis",       # 正向缩放轴折叠
            "Legalize",                   # 合法化
        ],
        "图级优化": [
            "InferType",                  # 类型推断
            "PartialEvaluate",            # 部分求值
            "DynamicToStatic",            # 动态形状转静态
            "FastMath",                   # 快速数学优化
        ]
    }
    
    for category, passes in categories.items():
        print(f"\n{category}:")
        for pass_name in passes:
            print(f"  - {pass_name}")

# 列出所有 Pass
list_relay_passes()

# 查看 Pass 详情
print("\n=== Pass Details ===")
print(relay.transform.FuseOps().__doc__)
```

## 2. 常用优化 Pass

### 2.1 算子融合 (FuseOps)

```python
# examples/graph_optimization/fuse_ops.py
"""算子融合优化"""
import tvm
from tvm import relay
import numpy as np

# ========== 1. 创建测试模型 ==========

def create_test_model():
    """创建包含可融合算子的模型"""
    data = relay.var("data", shape=(1, 32, 56, 56), dtype="float32")
    weight = relay.var("weight", shape=(64, 32, 3, 3), dtype="float32")
    
    # Conv2D
    conv = relay.nn.conv2d(data, weight, padding=(1, 1))
    
    # BatchNorm
    gamma = relay.var("gamma", shape=(64,))
    beta = relay.var("beta", shape=(64,))
    moving_mean = relay.var("moving_mean", shape=(64,))
    moving_var = relay.var("moving_var", shape=(64,))
    bn = relay.nn.batch_norm(conv, gamma, beta, moving_mean, moving_var)[0]
    
    # ReLU
    relu = relay.nn.relu(bn)
    
    # MaxPool
    pool = relay.nn.max_pool2d(relu, pool_size=(2, 2), strides=(2, 2))
    
    return relay.Function(relay.analysis.free_vars(pool), pool)

# ========== 2. 应用融合 Pass ==========

# 创建模型
func = create_test_model()
mod = tvm.ir.IRModule.from_expr(func)

print("Original model:")
print(mod["main"])

# 应用融合（opt_level=3 会自动融合）
with tvm.transform.PassContext(opt_level=3):
    # 类型推断
    mod = relay.transform.InferType()(mod)
    
    # 算子融合
    mod = relay.transform.FuseOps(fuse_opt_level=2)(mod)

print("\nAfter FuseOps:")
print(mod["main"])

# ========== 3. 手动控制融合 ==========

# 使用不同的融合级别
fuse_levels = {
    0: "No fusion",
    1: "Fuse element-wise ops",
    2: "Fuse injective ops (default)",
    3: "Fuse all supported ops"
}

for level, desc in fuse_levels.items():
    print(f"\n=== Fuse Level {level}: {desc} ===")
    mod_temp = tvm.ir.IRModule.from_expr(create_test_model())
    
    with tvm.transform.PassContext(opt_level=3):
        mod_temp = relay.transform.InferType()(mod_temp)
        mod_temp = relay.transform.FuseOps(fuse_opt_level=level)(mod_temp)
    
    print(mod_temp["main"])
```

### 2.2 常量折叠 (FoldConstant)

```python
# examples/graph_optimization/fold_constant.py
"""常量折叠优化"""
import tvm
from tvm import relay
import numpy as np

def test_fold_constant():
    """测试常量折叠"""
    
    # 创建包含常量运算的表达式
    x = relay.var("x", shape=(1, 10), dtype="float32")
    
    # 常量 A 和 B
    a = relay.const(np.ones((10, 10), dtype="float32"))
    b = relay.const(np.ones((10, 10), dtype="float32"))
    
    # 常量运算：A + B（可以在编译时计算）
    c = relay.add(a, b)
    
    # 与输入相乘
    output = relay.nn.dense(x, c)
    
    func = relay.Function([x], output)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Before FoldConstant:")
    print(mod["main"])
    
    # 应用常量折叠
    with tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.FoldConstant()(mod)
    
    print("\nAfter FoldConstant:")
    print(mod["main"])
    print("\n✓ Constant A + B is folded into a single constant")

test_fold_constant()
```

### 2.3 布局转换 (AlterOpLayout)

```python
# examples/graph_optimization/alter_layout.py
"""布局转换优化"""
import tvm
from tvm import relay

def test_layout_conversion():
    """测试布局转换"""
    
    # 默认 NCHW 布局
    data = relay.var("data", shape=(1, 3, 224, 224), dtype="float32")
    weight = relay.var("weight", shape=(64, 3, 3, 3), dtype="float32")
    
    conv = relay.nn.conv2d(data, weight, padding=(1, 1), data_layout="NCHW")
    relu = relay.nn.relu(conv)
    
    func = relay.Function([data, weight], relu)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Original (NCHW):")
    print(mod["main"])
    
    # 转换为 NHWC（ARM NEON 更友好）
    target = tvm.target.Target("llvm -mcpu=cortex-a72")
    
    with tvm.transform.PassContext(opt_level=3):
        # 自动布局优化
        mod = relay.transform.InferType()(mod)
        
        # 指定目标布局
        desired_layouts = {
            "nn.conv2d": ["NHWC", "HWIO"]  # data layout, kernel layout
        }
        
        seq = tvm.transform.Sequential([
            relay.transform.ConvertLayout(desired_layouts),
            relay.transform.InferType(),
        ])
        
        mod = seq(mod)
    
    print("\nAfter layout conversion (NHWC):")
    print(mod["main"])

test_layout_conversion()
```

### 2.4 公共子表达式消除 (CSE)

```python
# examples/graph_optimization/common_subexpr.py
"""公共子表达式消除"""
import tvm
from tvm import relay

def test_cse():
    """测试 CSE"""
    
    x = relay.var("x", shape=(1, 10), dtype="float32")
    w = relay.var("w", shape=(10, 10), dtype="float32")
    
    # 计算两次相同的表达式
    y1 = relay.nn.dense(x, w)
    y2 = relay.nn.dense(x, w)  # 重复计算
    
    # 使用两次计算结果
    output = relay.add(y1, y2)
    
    func = relay.Function([x, w], output)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Before CSE (dense computed twice):")
    print(mod["main"])
    
    # 应用 CSE
    with tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.EliminateCommonSubexpr()(mod)
    
    print("\nAfter CSE (dense computed once):")
    print(mod["main"])

test_cse()
```

## 3. ARM 特定优化

### 3.1 ARM NEON 布局优化

```python
# examples/graph_optimization/arm_layout_opt.py
"""ARM NEON 布局优化"""
import tvm
from tvm import relay

def arm_layout_optimization(mod, params):
    """ARM 平台布局优化"""
    
    target = tvm.target.Target("llvm -mcpu=cortex-a72 -mattr=+neon")
    
    # ARM 推荐布局
    arm_layouts = {
        "nn.conv2d": ["NHWC", "HWIO"],       # NHWC 对 NEON 更友好
        "nn.depthwise_conv2d": ["NHWC", "HWOI"],
        "nn.dense": ["default", "default"],   # Dense 保持默认
    }
    
    # 优化 Pass 序列
    seq = tvm.transform.Sequential([
        # 1. 类型推断
        relay.transform.InferType(),
        
        # 2. 推理简化（移除 Dropout/BN 训练参数等）
        relay.transform.SimplifyInference(),
        
        # 3. 布局转换
        relay.transform.ConvertLayout(arm_layouts),
        
        # 4. 常量折叠
        relay.transform.FoldConstant(),
        
        # 5. 算子融合
        relay.transform.FuseOps(fuse_opt_level=2),
        
        # 6. 类型推断
        relay.transform.InferType(),
    ])
    
    with tvm.transform.PassContext(opt_level=3):
        mod = seq(mod)
    
    return mod

# 使用示例
mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
optimized_mod = arm_layout_optimization(mod, params)

print("✓ ARM layout optimization applied")
```

### 3.2 NEON 算子替换

```python
# examples/graph_optimization/neon_op_replacement.py
"""替换为 NEON 优化算子"""
import tvm
from tvm import relay

class NEONOpReplacer(relay.ExprMutator):
    """NEON 算子替换器"""
    
    def visit_call(self, call):
        """访问每个算子调用"""
        new_call = super().visit_call(call)
        
        if isinstance(call.op, relay.Op):
            op_name = call.op.name
            
            # 替换特定算子为 NEON 优化版本
            if op_name == "nn.conv2d":
                return self._replace_conv2d(new_call)
            elif op_name == "nn.dense":
                return self._replace_dense(new_call)
        
        return new_call
    
    def _replace_conv2d(self, call):
        """替换 Conv2D 为 NEON 优化版本"""
        # 检查是否适合使用特定的 NEON 实现
        attrs = call.attrs
        
        # 如果是 Depthwise Conv2D
        if attrs.groups == attrs.channels:
            # 使用 Depthwise 特化版本
            # （实际需要调用 TOPI 注册的 ARM 实现）
            pass
        
        return call
    
    def _replace_dense(self, call):
        """替换 Dense 为 NEON 优化版本"""
        # 使用 NEON GEMM 实现
        return call

def apply_neon_optimization(mod):
    """应用 NEON 优化"""
    replacer = NEONOpReplacer()
    new_func = replacer.visit(mod["main"])
    return tvm.ir.IRModule.from_expr(new_func)

# 使用示例
# mod = apply_neon_optimization(mod)
```

## 4. 自定义 Pass

### 4.1 创建自定义 FunctionPass

```python
# examples/graph_optimization/custom_pass.py
"""创建自定义优化 Pass"""
import tvm
from tvm import relay
from tvm.relay import transform

@transform.function_pass(opt_level=2, name="CustomARMOptimization")
class CustomARMOptimization:
    """自定义 ARM 优化 Pass"""
    
    def transform_function(self, func, mod, ctx):
        """转换函数"""
        
        class ARMOptimizer(relay.ExprMutator):
            """ARM 优化器"""
            
            def visit_call(self, call):
                """访问算子"""
                new_call = super().visit_call(call)
                
                if isinstance(call.op, relay.Op):
                    op_name = call.op.name
                    
                    # 示例：优化小卷积核
                    if op_name == "nn.conv2d":
                        attrs = call.attrs
                        kernel_size = attrs.kernel_size
                        
                        # 1x1 卷积优化
                        if kernel_size == (1, 1):
                            print(f"  Optimizing 1x1 conv...")
                            # 可以转换为 Dense 或使用特殊实现
                        
                        # 3x3 卷积优化
                        elif kernel_size == (3, 3) and attrs.strides == (1, 1):
                            print(f"  Optimizing 3x3 conv (Winograd candidate)...")
                            # 可以使用 Winograd
                
                return new_call
        
        optimizer = ARMOptimizer()
        return optimizer.visit(func)

# 使用自定义 Pass
def test_custom_pass():
    """测试自定义 Pass"""
    
    # 创建模型
    data = relay.var("data", shape=(1, 32, 56, 56))
    w1 = relay.var("w1", shape=(64, 32, 1, 1))
    w2 = relay.var("w2", shape=(128, 64, 3, 3))
    
    conv1 = relay.nn.conv2d(data, w1, kernel_size=(1, 1))
    relu1 = relay.nn.relu(conv1)
    
    conv2 = relay.nn.conv2d(relu1, w2, kernel_size=(3, 3), padding=(1, 1))
    relu2 = relay.nn.relu(conv2)
    
    func = relay.Function(relay.analysis.free_vars(relu2), relu2)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Applying custom ARM optimization...")
    
    # 应用自定义 Pass
    seq = tvm.transform.Sequential([
        relay.transform.InferType(),
        CustomARMOptimization(),
    ])
    
    with tvm.transform.PassContext(opt_level=3):
        mod = seq(mod)
    
    print("✓ Custom pass applied")

test_custom_pass()
```

### 4.2 创建自定义 ModulePass

```python
# examples/graph_optimization/module_pass.py
"""创建 Module 级别的 Pass"""
import tvm
from tvm import relay
from tvm.relay import transform

@transform.module_pass(opt_level=2, name="ARMConvRewriter")
class ARMConvRewriter:
    """ARM 卷积重写 Pass"""
    
    def transform_module(self, mod, ctx):
        """转换整个模块"""
        
        print("=== ARM Conv Rewriter ===")
        
        # 统计卷积层信息
        conv_stats = self._analyze_convs(mod)
        
        print(f"Total convolutions: {conv_stats['total']}")
        print(f"  1x1 convs: {conv_stats['1x1']}")
        print(f"  3x3 convs: {conv_stats['3x3']}")
        print(f"  Depthwise convs: {conv_stats['depthwise']}")
        
        # 根据统计信息决定优化策略
        # ...
        
        return mod
    
    def _analyze_convs(self, mod):
        """分析卷积层"""
        
        stats = {
            'total': 0,
            '1x1': 0,
            '3x3': 0,
            'depthwise': 0
        }
        
        class ConvAnalyzer(relay.ExprVisitor):
            def visit_call(self, call):
                super().visit_call(call)
                
                if isinstance(call.op, relay.Op):
                    if call.op.name == "nn.conv2d":
                        stats['total'] += 1
                        
                        attrs = call.attrs
                        kernel_size = attrs.kernel_size
                        
                        if kernel_size == (1, 1):
                            stats['1x1'] += 1
                        elif kernel_size == (3, 3):
                            stats['3x3'] += 1
                        
                        if attrs.groups == attrs.channels:
                            stats['depthwise'] += 1
        
        analyzer = ConvAnalyzer()
        analyzer.visit(mod["main"])
        
        return stats

# 使用
# mod = ARMConvRewriter()(mod)
```

## 5. Pass 调试

### 5.1 Pass 执行跟踪

```python
# examples/graph_optimization/trace_passes.py
"""跟踪 Pass 执行"""
import tvm
from tvm import relay

def trace_pass_execution(mod, params):
    """跟踪 Pass 执行过程"""
    
    target = tvm.target.Target("llvm -mcpu=cortex-a72")
    
    # 定义 Pass 序列
    passes = [
        ("InferType", relay.transform.InferType()),
        ("SimplifyInference", relay.transform.SimplifyInference()),
        ("FoldConstant", relay.transform.FoldConstant()),
        ("FuseOps", relay.transform.FuseOps(fuse_opt_level=2)),
        ("EliminateCommonSubexpr", relay.transform.EliminateCommonSubexpr()),
        ("DeadCodeElimination", relay.transform.DeadCodeElimination()),
    ]
    
    print("=== Pass Execution Trace ===\n")
    
    for name, pass_obj in passes:
        print(f">>> Applying {name}...")
        
        # 记录之前的 IR
        ir_before = str(mod["main"])
        
        # 应用 Pass
        with tvm.transform.PassContext(opt_level=3):
            mod = pass_obj(mod)
        
        # 记录之后的 IR
        ir_after = str(mod["main"])
        
        # 检查是否有变化
        if ir_before != ir_after:
            print(f"  ✓ IR changed")
            print(f"    Before: {len(ir_before)} chars")
            print(f"    After:  {len(ir_after)} chars")
        else:
            print(f"  - No change")
        
        print()
    
    return mod

# 使用
mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
optimized_mod = trace_pass_execution(mod, params)
```

### 5.2 Pass 性能分析

```python
# examples/graph_optimization/profile_passes.py
"""分析 Pass 的性能影响"""
import tvm
from tvm import relay
import time

def profile_pass_performance(mod, params, target):
    """分析每个 Pass 对性能的影响"""
    
    # 编译并测试基线
    def compile_and_benchmark(mod, params):
        with tvm.transform.PassContext(opt_level=0):  # 无优化
            lib = relay.build(mod, target=target, params=params)
        
        dev = tvm.cpu(0)
        module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
        
        # 测速
        import numpy as np
        input_data = np.random.randn(1, 3, 224, 224).astype("float32")
        module.set_input("data", input_data)
        
        # 预热
        for _ in range(10):
            module.run()
        
        # 测试
        start = time.time()
        for _ in range(100):
            module.run()
        end = time.time()
        
        return (end - start) / 100 * 1000  # ms
    
    # 测试基线
    baseline_time = compile_and_benchmark(mod, params)
    print(f"Baseline (no optimization): {baseline_time:.2f} ms")
    
    # 逐个应用 Pass 并测试
    passes_to_test = [
        ("FuseOps", relay.transform.FuseOps()),
        ("FoldConstant", relay.transform.FoldConstant()),
        ("SimplifyInference", relay.transform.SimplifyInference()),
    ]
    
    cumulative_mod = mod
    
    for name, pass_obj in passes_to_test:
        with tvm.transform.PassContext(opt_level=3):
            cumulative_mod = relay.transform.InferType()(cumulative_mod)
            cumulative_mod = pass_obj(cumulative_mod)
        
        time_after_pass = compile_and_benchmark(cumulative_mod, params)
        speedup = baseline_time / time_after_pass
        
        print(f"\nAfter {name}:")
        print(f"  Time: {time_after_pass:.2f} ms")
        print(f"  Speedup: {speedup:.2f}x")

# 使用
# mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
# target = tvm.target.Target("llvm -mcpu=cortex-a72")
# profile_pass_performance(mod, params, target)
```

## 6. 最佳实践

### 6.1 推荐的 Pass 序列

```python
# examples/graph_optimization/recommended_sequence.py
"""推荐的 ARM 优化 Pass 序列"""
import tvm
from tvm import relay

def get_arm_optimization_sequence(target):
    """获取 ARM 推荐的优化 Pass 序列"""
    
    # 布局配置
    arm_layouts = {
        "nn.conv2d": ["NHWC", "HWIO"],
        "nn.depthwise_conv2d": ["NHWC", "HWOI"],
    }
    
    # Pass 序列
    seq = tvm.transform.Sequential([
        # === 阶段 1: 预处理 ===
        relay.transform.InferType(),
        relay.transform.SimplifyInference(),        # 移除训练相关算子
        
        # === 阶段 2: 代数简化 ===
        relay.transform.EliminateCommonSubexpr(),   # CSE
        relay.transform.SimplifyExpr(),             # 表达式简化
        relay.transform.FoldConstant(),             # 常量折叠
        
        # === 阶段 3: 算子级优化 ===
        relay.transform.CombineParallelConv2D(),    # 合并并行卷积
        relay.transform.CombineParallelDense(),     # 合并并行 Dense
        
        # === 阶段 4: 布局优化 ===
        relay.transform.ConvertLayout(arm_layouts), # NCHW -> NHWC
        relay.transform.InferType(),
        
        # === 阶段 5: 算子融合 ===
        relay.transform.FuseOps(fuse_opt_level=2),  # 融合算子
        
        # === 阶段 6: 清理 ===
        relay.transform.DeadCodeElimination(),      # 移除死代码
        relay.transform.InferType(),
    ])
    
    return seq

# 使用
def optimize_for_arm(mod, params, target_str="llvm -mcpu=cortex-a72"):
    """为 ARM 优化模型"""
    
    target = tvm.target.Target(target_str)
    seq = get_arm_optimization_sequence(target)
    
    with tvm.transform.PassContext(opt_level=3):
        optimized_mod = seq(mod)
    
    return optimized_mod

# 示例
mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
optimized_mod = optimize_for_arm(mod, params)

print("✓ ARM optimization sequence applied")
```

### 6.2 避免的陷阱

```python
# 陷阱 1: 过度融合
# 不好：fuse_opt_level=3 可能导致过大的融合块，增加寄存器压力
# with tvm.transform.PassContext(opt_level=3, config={"relay.FuseOps.max_depth": 10}):
#     ...

# 推荐：使用 level=2，限制融合深度
with tvm.transform.PassContext(
    opt_level=3,
    config={"relay.FuseOps.max_depth": 5}
):
    mod = relay.transform.FuseOps(fuse_opt_level=2)(mod)

# 陷阱 2: 忽略布局转换成本
# 不好：频繁的布局转换可能抵消优化收益
# 推荐：在整个网络使用一致的布局

# 陷阱 3: 跳过类型推断
# 不好：
# mod = relay.transform.FoldConstant()(mod)  # 可能失败

# 推荐：
mod = relay.transform.InferType()(mod)
mod = relay.transform.FoldConstant()(mod)
```

## 7. 参考资料

- [TVM Relay Pass Infrastructure](https://tvm.apache.org/docs/arch/pass_infra.html)
- [Relay Optimization Passes](https://tvm.apache.org/docs/reference/api/python/relay/transform.html)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18  
**维护者**: TVM ARM Support Team
