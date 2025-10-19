# 14. 算子融合规则与策略

## 概述

算子融合是深度学习编译器的核心优化技术，通过减少内存访问和 kernel 启动开销来提升性能。本文档详细介绍 TVM 在 ARM 平台上的算子融合机制。

## 1. 算子融合基础

### 1.1 融合类型

```
Operator Fusion Patterns
├── Element-wise Fusion (逐元素融合)
│   ├── Add, Multiply, ReLU, Sigmoid 等
│   └── 特点: 输入输出形状相同，无依赖
├── Injective Fusion (单射融合)
│   ├── Broadcast, Transpose, Reshape 等
│   └── 特点: 一对一映射，可逆
├── Reduction Fusion (归约融合)
│   ├── Sum, Max, Mean 等
│   └── 特点: 降维操作
├── Out-of-fusion (不可融合)
│   ├── Conv2D, Dense, MatMul 等
│   └── 特点: 计算密集型，独立 kernel
└── Tuple Fusion (元组融合)
    ├── BatchNorm, Split 等
    └── 特点: 多输出算子
```

### 1.2 融合等级

```python
# examples/operator_fusion/fusion_levels.py
"""算子融合等级说明"""
import tvm
from tvm import relay

def demonstrate_fusion_levels():
    """演示不同融合等级的效果"""
    
    # 创建测试模型
    def create_model():
        x = relay.var("x", shape=(1, 32, 56, 56), dtype="float32")
        w = relay.var("w", shape=(64, 32, 3, 3), dtype="float32")
        
        # Conv2D (不可融合)
        conv = relay.nn.conv2d(x, w, padding=(1, 1))
        
        # Add (element-wise)
        bias = relay.var("bias", shape=(64, 1, 1))
        add = relay.add(conv, bias)
        
        # ReLU (element-wise)
        relu = relay.nn.relu(add)
        
        # Multiply (element-wise)
        scale = relay.const(0.5, dtype="float32")
        mul = relay.multiply(relu, scale)
        
        return relay.Function(relay.analysis.free_vars(mul), mul)
    
    # 测试不同融合等级
    levels = {
        0: "No fusion",
        1: "Fuse element-wise only",
        2: "Fuse injective (broadcast, transpose)",
        3: "Aggressive fusion"
    }
    
    for level, desc in levels.items():
        print(f"\n{'='*60}")
        print(f"Fusion Level {level}: {desc}")
        print('='*60)
        
        mod = tvm.ir.IRModule.from_expr(create_model())
        
        with tvm.transform.PassContext(opt_level=3):
            mod = relay.transform.InferType()(mod)
            mod = relay.transform.FuseOps(fuse_opt_level=level)(mod)
        
        print(mod["main"])

# 运行
demonstrate_fusion_levels()
```

## 2. 融合模式识别

### 2.1 常见融合模式

```python
# examples/operator_fusion/fusion_patterns.py
"""常见算子融合模式"""
import tvm
from tvm import relay

class FusionPatternDetector(relay.ExprVisitor):
    """融合模式检测器"""
    
    def __init__(self):
        super().__init__()
        self.patterns = {
            "conv_bn_relu": 0,
            "conv_add_relu": 0,
            "dense_relu": 0,
            "conv_bias_add": 0,
            "residual_add": 0
        }
    
    def visit_call(self, call):
        """检测融合模式"""
        super().visit_call(call)
        
        if isinstance(call.op, relay.Op):
            op_name = call.op.name
            
            # 模式 1: Conv + BN + ReLU
            if op_name == "nn.relu":
                if self._is_batch_norm(call.args[0]):
                    if self._is_conv2d(call.args[0].args[0]):
                        self.patterns["conv_bn_relu"] += 1
            
            # 模式 2: Conv + Add + ReLU
            elif op_name == "nn.relu":
                if self._is_add(call.args[0]):
                    if self._is_conv2d(call.args[0].args[0]):
                        self.patterns["conv_add_relu"] += 1
            
            # 模式 3: Dense + ReLU
            elif op_name == "nn.relu":
                if self._is_dense(call.args[0]):
                    self.patterns["dense_relu"] += 1
            
            # 模式 4: Conv + Bias Add
            elif op_name == "add":
                if self._is_conv2d(call.args[0]) or self._is_conv2d(call.args[1]):
                    self.patterns["conv_bias_add"] += 1
            
            # 模式 5: Residual Connection
            elif op_name == "add":
                # 两个分支都是计算结果（不是常量）
                if not isinstance(call.args[0], relay.Constant) and \
                   not isinstance(call.args[1], relay.Constant):
                    self.patterns["residual_add"] += 1
    
    def _is_conv2d(self, expr):
        """检查是否是 Conv2D"""
        if isinstance(expr, relay.Call) and isinstance(expr.op, relay.Op):
            return expr.op.name == "nn.conv2d"
        return False
    
    def _is_dense(self, expr):
        """检查是否是 Dense"""
        if isinstance(expr, relay.Call) and isinstance(expr.op, relay.Op):
            return expr.op.name == "nn.dense"
        return False
    
    def _is_batch_norm(self, expr):
        """检查是否是 BatchNorm"""
        if isinstance(expr, relay.TupleGetItem):
            if isinstance(expr.tuple_value, relay.Call):
                if isinstance(expr.tuple_value.op, relay.Op):
                    return expr.tuple_value.op.name == "nn.batch_norm"
        return False
    
    def _is_add(self, expr):
        """检查是否是 Add"""
        if isinstance(expr, relay.Call) and isinstance(expr.op, relay.Op):
            return expr.op.name == "add"
        return False

def detect_fusion_patterns(mod):
    """检测模型中的融合模式"""
    detector = FusionPatternDetector()
    detector.visit(mod["main"])
    
    print("\n=== Fusion Pattern Detection ===")
    for pattern, count in detector.patterns.items():
        if count > 0:
            print(f"{pattern}: {count} occurrences")
    
    return detector.patterns

# 使用示例
mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
patterns = detect_fusion_patterns(mod)
```

### 2.2 自定义融合模式

```python
# examples/operator_fusion/custom_patterns.py
"""自定义融合模式"""
import tvm
from tvm import relay
from tvm.relay.dataflow_pattern import *

# ========== 定义融合模式 ==========

def conv_bn_relu_pattern():
    """Conv2D + BatchNorm + ReLU 模式"""
    
    # 定义模式
    conv_pattern = is_op("nn.conv2d")(wildcard(), wildcard())
    bn_pattern = is_op("nn.batch_norm")(conv_pattern, wildcard(), 
                                         wildcard(), wildcard(), wildcard())
    bn_out = is_tuple_get_item(bn_pattern, 0)
    relu_pattern = is_op("nn.relu")(bn_out)
    
    return relu_pattern

def conv_add_relu_pattern():
    """Conv2D + Add + ReLU 模式"""
    
    conv_pattern = is_op("nn.conv2d")(wildcard(), wildcard())
    add_pattern = is_op("add")(conv_pattern, wildcard())
    relu_pattern = is_op("nn.relu")(add_pattern)
    
    return relu_pattern

def residual_block_pattern():
    """残差块模式"""
    
    # 主路径: Conv + BN + ReLU + Conv + BN
    x = wildcard()
    
    conv1 = is_op("nn.conv2d")(x, wildcard())
    bn1 = is_tuple_get_item(is_op("nn.batch_norm")(conv1, wildcard(), 
                            wildcard(), wildcard(), wildcard()), 0)
    relu1 = is_op("nn.relu")(bn1)
    
    conv2 = is_op("nn.conv2d")(relu1, wildcard())
    bn2 = is_tuple_get_item(is_op("nn.batch_norm")(conv2, wildcard(), 
                            wildcard(), wildcard(), wildcard()), 0)
    
    # 残差连接
    add = is_op("add")(bn2, x)
    relu2 = is_op("nn.relu")(add)
    
    return relu2

# ========== 模式匹配和重写 ==========

class PatternFuser(relay.ExprMutator):
    """基于模式的融合器"""
    
    def __init__(self, patterns):
        super().__init__()
        self.patterns = patterns
    
    def visit_call(self, call):
        """匹配和重写"""
        new_call = super().visit_call(call)
        
        # 尝试匹配每个模式
        for pattern_name, pattern in self.patterns.items():
            if pattern.match(new_call):
                print(f"Matched pattern: {pattern_name}")
                # 执行融合重写
                # return self._fuse_pattern(pattern_name, new_call)
        
        return new_call
    
    def _fuse_pattern(self, pattern_name, expr):
        """融合匹配的模式"""
        # 实现具体的融合逻辑
        return expr

# 使用示例
patterns = {
    "conv_bn_relu": conv_bn_relu_pattern(),
    "conv_add_relu": conv_add_relu_pattern(),
    "residual_block": residual_block_pattern()
}

# fuser = PatternFuser(patterns)
# new_func = fuser.visit(mod["main"])
```

## 3. ARM 特定融合策略

### 3.1 NEON 友好的融合

```python
# examples/operator_fusion/neon_fusion.py
"""针对 ARM NEON 的融合策略"""
import tvm
from tvm import relay

class NEONFusionOptimizer(relay.ExprMutator):
    """NEON 融合优化器"""
    
    def __init__(self):
        super().__init__()
        self.neon_vector_size = {
            "float32": 4,  # NEON 128-bit: 4 x float32
            "float16": 8,  # NEON 128-bit: 8 x float16
            "int8": 16     # NEON 128-bit: 16 x int8
        }
    
    def visit_call(self, call):
        """优化融合"""
        new_call = super().visit_call(call)
        
        if isinstance(call.op, relay.Op):
            op_name = call.op.name
            
            # 策略 1: Conv + Bias + ReLU 融合
            # NEON 可以高效执行向量化的 element-wise 操作
            if op_name == "nn.relu":
                if self._is_bias_add(call.args[0]):
                    if self._is_conv2d(call.args[0].args[0]):
                        print("  → Fusing Conv + Bias + ReLU (NEON optimized)")
                        # return self._create_fused_conv_bias_relu(call)
            
            # 策略 2: 向量化友好的 Element-wise 链
            # 示例: Add + Multiply + ReLU
            elif op_name == "nn.relu":
                if self._is_multiply(call.args[0]):
                    if self._is_add(call.args[0].args[0]):
                        print("  → Fusing Add + Mul + ReLU (vectorizable)")
            
            # 策略 3: Depthwise Conv + Bias + ReLU
            # NEON 对 depthwise 有特化实现
            elif op_name == "nn.relu":
                arg = call.args[0]
                if self._is_depthwise_conv(arg) or \
                   (self._is_bias_add(arg) and self._is_depthwise_conv(arg.args[0])):
                    print("  → Fusing Depthwise + Bias + ReLU (NEON)")
        
        return new_call
    
    def _is_conv2d(self, expr):
        if isinstance(expr, relay.Call) and isinstance(expr.op, relay.Op):
            return expr.op.name == "nn.conv2d"
        return False
    
    def _is_depthwise_conv(self, expr):
        if isinstance(expr, relay.Call) and isinstance(expr.op, relay.Op):
            if expr.op.name == "nn.conv2d":
                attrs = expr.attrs
                return attrs.groups == attrs.channels
        return False
    
    def _is_bias_add(self, expr):
        if isinstance(expr, relay.Call) and isinstance(expr.op, relay.Op):
            if expr.op.name in ["add", "nn.bias_add"]:
                # 检查是否是 bias 添加（一个操作数是常量或 1D）
                return True
        return False
    
    def _is_multiply(self, expr):
        if isinstance(expr, relay.Call) and isinstance(expr.op, relay.Op):
            return expr.op.name == "multiply"
        return False
    
    def _is_add(self, expr):
        if isinstance(expr, relay.Call) and isinstance(expr.op, relay.Op):
            return expr.op.name == "add"
        return False

# 应用 NEON 融合优化
def apply_neon_fusion(mod):
    """应用 NEON 融合优化"""
    optimizer = NEONFusionOptimizer()
    
    print("\n=== Applying NEON Fusion Optimization ===")
    new_func = optimizer.visit(mod["main"])
    
    return tvm.ir.IRModule.from_expr(new_func)

# 使用
# mod = apply_neon_fusion(mod)
```

### 3.2 缓存友好的融合

```python
# examples/operator_fusion/cache_friendly_fusion.py
"""缓存友好的融合策略"""
import tvm
from tvm import relay

def estimate_working_set_size(expr):
    """估算工作集大小"""
    
    # 简化实现：计算表达式涉及的数据量
    if isinstance(expr, relay.Var):
        # 获取变量形状
        shape = expr.checked_type.shape
        dtype = expr.checked_type.dtype
        
        # 计算字节数
        import numpy as np
        elem_size = np.dtype(dtype).itemsize
        total_size = 1
        for dim in shape:
            if isinstance(dim, tvm.tir.IntImm):
                total_size *= dim.value
        
        return total_size * elem_size
    
    return 0

class CacheFriendlyFusionOptimizer:
    """缓存友好融合优化器"""
    
    def __init__(self, l1_cache_size=32*1024, l2_cache_size=256*1024):
        self.l1_cache_size = l1_cache_size
        self.l2_cache_size = l2_cache_size
    
    def should_fuse(self, op1, op2):
        """判断是否应该融合两个算子"""
        
        # 估算融合后的工作集大小
        working_set = estimate_working_set_size(op1) + estimate_working_set_size(op2)
        
        # 策略 1: 工作集小于 L1 缓存 -> 激进融合
        if working_set < self.l1_cache_size:
            return True, "fits_in_l1"
        
        # 策略 2: 工作集小于 L2 缓存 -> 适度融合
        elif working_set < self.l2_cache_size:
            # 只融合 element-wise 操作
            if self._is_elementwise(op1) and self._is_elementwise(op2):
                return True, "fits_in_l2_elementwise"
            return False, "too_large_for_l2"
        
        # 策略 3: 工作集过大 -> 不融合
        else:
            return False, "exceeds_l2"
    
    def _is_elementwise(self, expr):
        """检查是否是 element-wise 操作"""
        elementwise_ops = {
            "add", "subtract", "multiply", "divide",
            "nn.relu", "sigmoid", "tanh",
            "exp", "log", "sqrt"
        }
        
        if isinstance(expr, relay.Call) and isinstance(expr.op, relay.Op):
            return expr.op.name in elementwise_ops
        
        return False

# 使用示例
optimizer = CacheFriendlyFusionOptimizer()
# should_fuse, reason = optimizer.should_fuse(op1, op2)
```

## 4. 融合控制

### 4.1 手动控制融合边界

```python
# examples/operator_fusion/manual_fusion_control.py
"""手动控制算子融合边界"""
import tvm
from tvm import relay

def prevent_fusion_example():
    """阻止特定算子融合"""
    
    x = relay.var("x", shape=(1, 32, 56, 56))
    w1 = relay.var("w1", shape=(64, 32, 3, 3))
    
    # Conv1
    conv1 = relay.nn.conv2d(x, w1, padding=(1, 1))
    
    # 阻止融合：使用 stop_fusion
    conv1_no_fuse = relay.annotation.stop_fusion(conv1)
    
    # ReLU（不会与 Conv1 融合）
    relu1 = relay.nn.relu(conv1_no_fuse)
    
    func = relay.Function(relay.analysis.free_vars(relu1), relu1)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Model with fusion boundary:")
    print(mod["main"])
    
    # 应用融合
    with tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.FuseOps()(mod)
    
    print("\nAfter FuseOps (Conv and ReLU are separate):")
    print(mod["main"])

def force_fusion_example():
    """强制融合特定算子组"""
    
    # 使用 compiler_begin/compiler_end 标记融合区域
    # （通常用于 BYOC - Bring Your Own Codegen）
    
    x = relay.var("x", shape=(1, 32, 56, 56))
    w = relay.var("w", shape=(64, 32, 3, 3))
    
    # 标记融合区域开始
    x_annotated = relay.annotation.compiler_begin(x, "custom_fusion")
    
    # Conv + Bias + ReLU
    conv = relay.nn.conv2d(x_annotated, w, padding=(1, 1))
    bias = relay.var("bias", shape=(64, 1, 1))
    add = relay.add(conv, bias)
    relu = relay.nn.relu(add)
    
    # 标记融合区域结束
    output = relay.annotation.compiler_end(relu, "custom_fusion")
    
    func = relay.Function(relay.analysis.free_vars(output), output)
    
    print("Model with forced fusion region:")
    print(func)

# 测试
prevent_fusion_example()
print("\n" + "="*60 + "\n")
force_fusion_example()
```

### 4.2 融合深度限制

```python
# examples/operator_fusion/fusion_depth_limit.py
"""限制融合深度"""
import tvm
from tvm import relay

def test_fusion_depth():
    """测试不同融合深度的效果"""
    
    # 创建深度链式结构
    def create_deep_chain(depth=10):
        x = relay.var("x", shape=(1, 64, 56, 56))
        
        current = x
        for i in range(depth):
            # Add + ReLU
            bias = relay.const(0.1, dtype="float32")
            current = relay.add(current, bias)
            current = relay.nn.relu(current)
        
        return relay.Function([x], current)
    
    # 测试不同深度限制
    max_depths = [1, 3, 5, 10]
    
    for max_depth in max_depths:
        print(f"\n{'='*60}")
        print(f"Max fusion depth: {max_depth}")
        print('='*60)
        
        mod = tvm.ir.IRModule.from_expr(create_deep_chain(10))
        
        # 设置融合深度限制
        with tvm.transform.PassContext(
            opt_level=3,
            config={"relay.FuseOps.max_depth": max_depth}
        ):
            mod = relay.transform.InferType()(mod)
            mod = relay.transform.FuseOps()(mod)
        
        # 统计融合后的函数数量
        num_functions = len([x for x in mod.get_global_vars()])
        print(f"Number of fused functions: {num_functions}")

test_fusion_depth()
```

## 5. 融合性能分析

### 5.1 融合收益评估

```python
# examples/operator_fusion/fusion_benefit_analysis.py
"""评估融合的性能收益"""
import tvm
from tvm import relay
import numpy as np
import time

def benchmark_fusion_impact(mod, params):
    """对比融合前后的性能"""
    
    target = tvm.target.Target("llvm -mcpu=cortex-a72")
    
    def compile_and_run(mod, params, fuse_opt_level):
        """编译并运行"""
        with tvm.transform.PassContext(opt_level=3):
            if fuse_opt_level >= 0:
                mod = relay.transform.InferType()(mod)
                mod = relay.transform.FuseOps(fuse_opt_level=fuse_opt_level)(mod)
            
            lib = relay.build(mod, target=target, params=params)
        
        # 运行
        dev = tvm.cpu(0)
        module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
        
        input_data = np.random.randn(1, 3, 224, 224).astype("float32")
        module.set_input("data", input_data)
        
        # 预热
        for _ in range(10):
            module.run()
        
        # 测速
        start = time.time()
        num_runs = 100
        for _ in range(num_runs):
            module.run()
        end = time.time()
        
        return (end - start) / num_runs * 1000
    
    # 测试不同融合级别
    results = {}
    
    print("=== Fusion Performance Analysis ===\n")
    
    for level in [0, 1, 2]:
        latency = compile_and_run(mod, params, level)
        results[level] = latency
        
        level_desc = {
            0: "No fusion",
            1: "Element-wise only",
            2: "Default fusion"
        }
        
        print(f"Level {level} ({level_desc[level]}): {latency:.2f} ms")
    
    # 计算加速比
    baseline = results[0]
    for level in [1, 2]:
        speedup = baseline / results[level]
        print(f"  → Level {level} speedup: {speedup:.2f}x")
    
    return results

# 使用
mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
results = benchmark_fusion_impact(mod, params)
```

### 5.2 融合内存分析

```python
# examples/operator_fusion/fusion_memory_analysis.py
"""分析融合对内存使用的影响"""
import tvm
from tvm import relay

class MemoryAnalyzer(relay.ExprVisitor):
    """内存使用分析器"""
    
    def __init__(self):
        super().__init__()
        self.memory_usage = {
            "total_params": 0,
            "intermediate_buffers": 0,
            "num_ops": 0
        }
    
    def visit_call(self, call):
        """统计算子和中间缓冲区"""
        super().visit_call(call)
        
        if isinstance(call.op, relay.Op):
            self.memory_usage["num_ops"] += 1
            
            # 估算输出缓冲区大小
            output_type = call.checked_type
            if isinstance(output_type, relay.TensorType):
                shape = output_type.shape
                dtype = output_type.dtype
                
                # 计算大小
                import numpy as np
                elem_size = np.dtype(dtype).itemsize
                buffer_size = elem_size
                
                for dim in shape:
                    if isinstance(dim, tvm.tir.IntImm):
                        buffer_size *= dim.value
                
                self.memory_usage["intermediate_buffers"] += buffer_size

def analyze_memory_impact(mod_before_fusion, mod_after_fusion):
    """对比融合前后的内存使用"""
    
    analyzer_before = MemoryAnalyzer()
    analyzer_before.visit(mod_before_fusion["main"])
    
    analyzer_after = MemoryAnalyzer()
    analyzer_after.visit(mod_after_fusion["main"])
    
    print("\n=== Memory Impact Analysis ===")
    print(f"\nBefore fusion:")
    print(f"  Operators: {analyzer_before.memory_usage['num_ops']}")
    print(f"  Intermediate buffers: {analyzer_before.memory_usage['intermediate_buffers'] / 1024:.2f} KB")
    
    print(f"\nAfter fusion:")
    print(f"  Operators: {analyzer_after.memory_usage['num_ops']}")
    print(f"  Intermediate buffers: {analyzer_after.memory_usage['intermediate_buffers'] / 1024:.2f} KB")
    
    # 计算节省
    saved_ops = analyzer_before.memory_usage['num_ops'] - analyzer_after.memory_usage['num_ops']
    saved_memory = (analyzer_before.memory_usage['intermediate_buffers'] - 
                    analyzer_after.memory_usage['intermediate_buffers']) / 1024
    
    print(f"\nSavings:")
    print(f"  Operators reduced: {saved_ops} ({saved_ops/analyzer_before.memory_usage['num_ops']*100:.1f}%)")
    print(f"  Memory saved: {saved_memory:.2f} KB ({saved_memory/analyzer_before.memory_usage['intermediate_buffers']*1024*100:.1f}%)")

# 使用
# analyze_memory_impact(mod_before, mod_after)
```

## 6. 高级融合技巧

### 6.1 跨层融合

```python
# examples/operator_fusion/cross_layer_fusion.py
"""跨层融合优化"""
import tvm
from tvm import relay

def cross_layer_fusion_example():
    """跨多个卷积层的融合"""
    
    x = relay.var("x", shape=(1, 32, 56, 56))
    
    # Layer 1: Conv + ReLU
    w1 = relay.var("w1", shape=(64, 32, 1, 1))
    conv1 = relay.nn.conv2d(x, w1, kernel_size=(1, 1))
    relu1 = relay.nn.relu(conv1)
    
    # Layer 2: Conv + ReLU
    w2 = relay.var("w2", shape=(64, 64, 3, 3))
    conv2 = relay.nn.conv2d(relu1, w2, padding=(1, 1))
    relu2 = relay.nn.relu(conv2)
    
    # Layer 3: Conv + ReLU
    w3 = relay.var("w3", shape=(128, 64, 1, 1))
    conv3 = relay.nn.conv2d(relu2, w3, kernel_size=(1, 1))
    relu3 = relay.nn.relu(conv3)
    
    func = relay.Function(relay.analysis.free_vars(relu3), relu3)
    mod = tvm.ir.IRModule.from_expr(func)
    
    print("Before fusion (3 Conv layers):")
    print(mod["main"])
    
    # 融合策略：
    # - Conv1 + ReLU1 融合
    # - Conv2 + ReLU2 融合（无法与 Conv3 融合，因为 Conv2 是计算密集型）
    # - Conv3 + ReLU3 融合
    
    with tvm.transform.PassContext(opt_level=3):
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.FuseOps()(mod)
    
    print("\nAfter fusion:")
    print(mod["main"])
    print("\n✓ Each Conv + ReLU pair is fused")

cross_layer_fusion_example()
```

### 6.2 条件融合

```python
# examples/operator_fusion/conditional_fusion.py
"""基于条件的融合决策"""
import tvm
from tvm import relay

class ConditionalFusionOptimizer(relay.ExprMutator):
    """条件融合优化器"""
    
    def __init__(self, target):
        super().__init__()
        self.target = target
        self.has_neon = "neon" in str(target)
        self.has_sve = "sve" in str(target)
    
    def visit_call(self, call):
        """根据硬件能力决定融合策略"""
        new_call = super().visit_call(call)
        
        if isinstance(call.op, relay.Op):
            op_name = call.op.name
            
            # 条件 1: 如果有 NEON，激进融合 element-wise 操作
            if self.has_neon and self._is_elementwise_chain(call):
                print(f"  → Aggressive element-wise fusion (NEON available)")
            
            # 条件 2: 如果有 SVE，可以融合更大的向量操作
            if self.has_sve and self._is_vectorizable(call):
                print(f"  → Large vector fusion (SVE available)")
            
            # 条件 3: 对于 Cortex-M（无 NEON），保守融合
            if not self.has_neon:
                print(f"  → Conservative fusion (no NEON)")
        
        return new_call
    
    def _is_elementwise_chain(self, expr):
        """检查是否是 element-wise 操作链"""
        # 简化实现
        return False
    
    def _is_vectorizable(self, expr):
        """检查是否可向量化"""
        # 简化实现
        return False

# 使用
# target = tvm.target.Target("llvm -mcpu=cortex-a75 -mattr=+neon")
# optimizer = ConditionalFusionOptimizer(target)
# optimized_mod = optimizer.visit(mod["main"])
```

## 7. 融合调试

### 7.1 可视化融合结果

```python
# examples/operator_fusion/visualize_fusion.py
"""可视化融合结果"""
import tvm
from tvm import relay

def visualize_fusion(mod):
    """可视化融合的算子组"""
    
    class FusionVisualizer(relay.ExprVisitor):
        def __init__(self):
            super().__init__()
            self.fusion_groups = []
            self.current_group = []
        
        def visit_function(self, func):
            """访问融合函数"""
            # 每个函数是一个融合组
            self.current_group = []
            super().visit_function(func)
            
            if self.current_group:
                self.fusion_groups.append(self.current_group)
                self.current_group = []
        
        def visit_call(self, call):
            """记录算子"""
            if isinstance(call.op, relay.Op):
                self.current_group.append(call.op.name)
            
            super().visit_call(call)
    
    visualizer = FusionVisualizer()
    visualizer.visit(mod["main"])
    
    print("\n=== Fusion Groups ===")
    for i, group in enumerate(visualizer.fusion_groups):
        print(f"\nGroup {i+1}:")
        for op in group:
            print(f"  - {op}")
    
    return visualizer.fusion_groups

# 使用
# mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
# 
# with tvm.transform.PassContext(opt_level=3):
#     mod = relay.transform.InferType()(mod)
#     mod = relay.transform.FuseOps()(mod)
# 
# groups = visualize_fusion(mod)
```

## 8. 最佳实践总结

### 8.1 融合策略建议

| 场景 | 推荐策略 | 原因 |
|-----|---------|------|
| Cortex-A with NEON | Level 2, 激进融合 element-wise | NEON 向量化友好 |
| Cortex-M (无 NEON) | Level 1, 保守融合 | 避免寄存器压力 |
| 内存受限设备 | 激进融合 | 减少中间缓冲区 |
| 计算受限设备 | 适度融合 | 保持计算并行度 |
| 实时应用 | 限制融合深度 | 避免长延迟 kernel |

### 8.2 常见陷阱

```python
# ❌ 错误 1: 过度融合导致寄存器溢出
# with tvm.transform.PassContext(opt_level=3, 
#                                 config={"relay.FuseOps.max_depth": 100}):
#     # 可能导致性能下降

# ✅ 正确：合理限制融合深度
with tvm.transform.PassContext(opt_level=3,
                                config={"relay.FuseOps.max_depth": 5}):
    mod = relay.transform.FuseOps()(mod)

# ❌ 错误 2: 忽略内存带宽
# 融合过多导致工作集超过缓存

# ✅ 正确：考虑缓存大小
# 使用前面的 CacheFriendlyFusionOptimizer

# ❌ 错误 3: 跨设备融合
# 不同设备的算子不应融合

# ✅ 正确：使用 stop_fusion 标记边界
```

## 9. 参考资料

- [TVM Operator Fusion](https://tvm.apache.org/docs/arch/relay_op_strategy.html)
- [Relay Fusion Patterns](https://tvm.apache.org/docs/reference/api/python/relay/dataflow_pattern.html)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18  
**维护者**: TVM ARM Support Team
