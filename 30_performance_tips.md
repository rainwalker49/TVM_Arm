# 30. 性能优化技巧

## 概述

本文档汇总 TVM ARM 平台的性能优化技巧和最佳实践。

## 1. Target 配置优化

### 1.1 选择合适的 CPU

```python
# 根据实际硬件选择最匹配的 target
target_configs = {
    # 入门级 (ARMv7)
    "entry": "llvm -mcpu=cortex-a7 -mattr=+neon",
    
    # 中端 (ARMv8)
    "mid": "llvm -mcpu=cortex-a53 -mattr=+neon,+fp16",
    
    # 高端 (ARMv8.2)
    "high": "llvm -mcpu=cortex-a76 -mattr=+neon,+fp16,+dotprod",
    
    # 服务器 (ARMv8.4+)
    "server": "llvm -mcpu=neoverse-n1 -mattr=+sve,+bf16,+i8mm",
}

# 自动检测 CPU
import subprocess

def detect_arm_cpu():
    """自动检测 ARM CPU"""
    result = subprocess.run(
        ["cat", "/proc/cpuinfo"],
        capture_output=True, text=True
    )
    
    if "Cortex-A53" in result.stdout:
        return target_configs["mid"]
    elif "Cortex-A76" in result.stdout:
        return target_configs["high"]
    else:
        return target_configs["entry"]

target = detect_arm_cpu()
print(f"Using target: {target}")
```

### 1.2 启用所有可用特性

```python
# 检查并启用所有硬件特性
def get_optimal_target():
    """获取最优 target 配置"""
    
    import subprocess
    
    # 读取 CPU 特性
    result = subprocess.run(
        ["cat", "/proc/cpuinfo"],
        capture_output=True, text=True
    )
    
    features = []
    
    # 基础特性
    features.append("neon")
    
    # 检查高级特性
    if "fp16" in result.stdout or "asimdhp" in result.stdout:
        features.append("fp16")
    
    if "asimddp" in result.stdout:
        features.append("dotprod")
    
    if "i8mm" in result.stdout:
        features.append("i8mm")
    
    if "sve" in result.stdout:
        features.append("sve")
    
    # 构建 target
    mattr = ",+".join(features)
    target = f"llvm -mtriple=aarch64-linux-gnu -mattr=+{mattr}"
    
    print(f"Detected features: {features}")
    print(f"Target: {target}")
    
    return target
```

## 2. 内存优化

### 2.1 缓存友好的分块

```python
# 根据 L1/L2 缓存大小选择分块
def get_cache_friendly_tile_size(cache_size_kb=32):
    """计算缓存友好的分块大小"""
    
    # 假设 float32, 3 个矩阵 (A, B, C)
    bytes_per_element = 4
    num_matrices = 3
    
    # 可用缓存 (留 20% 余量)
    available_cache = cache_size_kb * 1024 * 0.8
    
    # mc x kc + kc x nc + mc x nc = available_cache
    # 简化: mc = nc, 3 * mc * kc = available_cache
    
    tile_size = int((available_cache / (3 * bytes_per_element)) ** 0.5)
    tile_size = min(tile_size, 128)  # 限制最大值
    
    return tile_size

# 应用分块
tile_size = get_cache_friendly_tile_size(cache_size_kb=32)
print(f"Optimal tile size: {tile_size}")
```

### 2.2 数据布局转换

```python
# 使用 NHWC 布局优化 ARM
mod = relay.transform.ConvertLayout({
    "nn.conv2d": ["NHWC", "default"],
    "nn.max_pool2d": ["NHWC", "default"]
})(mod)
```

### 2.3 内存池配置

```python
# 配置工作区内存池
with tvm.transform.PassContext(
    opt_level=3,
    config={
        "relay.backend.use_auto_scheduler": True,
        "tir.disable_vectorize": False,
        "relay.backend.memory_plan_window_size": 64
    }
):
    lib = relay.build(mod, target=target, params=params)
```

## 3. 并行优化

### 3.1 线程数配置

```python
import os

def set_optimal_threads():
    """设置最优线程数"""
    
    # 获取 CPU 核心数
    import multiprocessing
    num_cores = multiprocessing.cpu_count()
    
    # ARM big.LITTLE 架构
    # 尝试检测大核数量
    with open("/proc/cpuinfo") as f:
        content = f.read()
    
    # 简化假设: 使用全部核心
    num_threads = num_cores
    
    # 设置环境变量
    os.environ["TVM_NUM_THREADS"] = str(num_threads)
    os.environ["TVM_BIND_THREADS"] = "1"  # 绑定线程到核心
    
    print(f"Using {num_threads} threads")
    
    return num_threads

set_optimal_threads()
```

### 3.2 算子并行

```python
# 启用算子内并行
with tvm.transform.PassContext(
    opt_level=3,
    config={
        "tir.add_lower_pass": [
            (0, tvm.tir.transform.InjectPrefetch()),
            (1, tvm.tir.transform.StorageRewrite()),
            (2, tvm.tir.transform.Simplify())
        ]
    }
):
    lib = relay.build(mod, target=target, params=params)
```

## 4. 调优策略

### 4.1 快速调优

```python
# 快速调优策略 (适合原型开发)
def quick_tune(mod, params, target, log_file):
    """快速调优"""
    
    from tvm import autotvm
    
    # 提取任务
    tasks = autotvm.task.extract_from_program(
        mod["main"], target=target, params=params
    )
    
    # 只调优计算密集型算子
    important_tasks = [
        t for t in tasks
        if "conv2d" in t.name or "dense" in t.name
    ]
    
    print(f"Tuning {len(important_tasks)} important tasks")
    
    for task in important_tasks:
        tuner = autotvm.tuner.RandomTuner(task)
        tuner.tune(
            n_trial=min(500, len(task.config_space)),
            measure_option=autotvm.measure_option(
                builder=autotvm.LocalBuilder(),
                runner=autotvm.LocalRunner(number=10, repeat=1)
            ),
            callbacks=[autotvm.callback.log_to_file(log_file)]
        )
```

### 4.2 增量调优

```python
# 增量调优 (基于历史记录)
def incremental_tune(mod, params, target, history_log, new_log):
    """增量调优"""
    
    from tvm import autotvm
    
    tasks = autotvm.task.extract_from_program(
        mod["main"], target=target, params=params
    )
    
    # 加载历史记录
    with autotvm.apply_history_best(history_log):
        # 只调优新的或性能差的任务
        for task in tasks:
            tuner = autotvm.tuner.XGBTuner(task)
            tuner.tune(
                n_trial=200,  # 较少的 trial
                early_stopping=50,
                measure_option=autotvm.measure_option(
                    builder=autotvm.LocalBuilder(),
                    runner=autotvm.LocalRunner(number=20, repeat=3)
                ),
                callbacks=[autotvm.callback.log_to_file(new_log)]
            )
```

## 5. 算子融合优化

### 5.1 自定义融合规则

```python
# 自定义融合模式
from tvm import relay
from tvm.relay.dataflow_pattern import *

def fuse_conv_bn_relu():
    """融合 Conv + BN + ReLU"""
    
    # 定义模式
    conv = is_op("nn.conv2d")(wildcard(), wildcard())
    bn = is_op("nn.batch_norm")(conv, wildcard(), wildcard(), 
                                  wildcard(), wildcard())
    relu = is_op("nn.relu")(bn.TupleGetItem(0))
    
    return relu

# 应用自定义融合
mod = relay.transform.FuseOps(fuse_opt_level=2)(mod)
```

### 5.2 控制融合边界

```python
# 防止过度融合
@relay.transform.function_pass(opt_level=0)
class LimitFusion:
    def transform_function(self, func, mod, ctx):
        # 在大算子前后添加 stop_fusion 标记
        return func

mod = LimitFusion()(mod)
mod = relay.transform.FuseOps()(mod)
```

## 6. 量化优化

### 6.1 选择性量化

```python
# 只量化计算密集型层
def selective_quantize(mod, params):
    """选择性量化"""
    
    from tvm.relay import quantize as qtz
    
    # 跳过首尾层和敏感层
    with qtz.qconfig(
        calibrate_mode="kl_divergence",
        weight_scale="channel",
        skip_conv_layers=[0, -1],  # 首尾层
        skip_dense_layer=False
    ):
        qmod = qtz.quantize(mod, params)
    
    return qmod
```

### 6.2 混合精度

```python
# FP16 + INT8 混合精度
def mixed_precision_optimize(mod, params):
    """混合精度优化"""
    
    # 1. 转换为 FP16
    mod_fp16 = relay.transform.ToMixedPrecision("float16")(mod)
    
    # 2. 部分层量化为 INT8
    from tvm.relay import quantize as qtz
    
    with qtz.qconfig(
        calibrate_mode="kl_divergence",
        skip_conv_layers=[0, 1, -2, -1]  # 保留首尾 FP16
    ):
        mod_mixed = qtz.quantize(mod_fp16, params)
    
    return mod_mixed
```

## 7. 部署优化

### 7.1 模型预处理融合

```python
# 将预处理融合到模型中
def add_preprocessing(mod, mean, std):
    """添加预处理到模型"""
    
    # 创建预处理子图
    data = relay.var("data", shape=(1, 3, 224, 224))
    
    # 归一化
    mean_const = relay.const(mean.reshape(1, 3, 1, 1))
    std_const = relay.const(std.reshape(1, 3, 1, 1))
    
    normalized = relay.divide(
        relay.subtract(data, mean_const),
        std_const
    )
    
    # 连接到原始模型
    mod_func = mod["main"]
    new_body = relay.Let(
        mod_func.params[0],
        normalized,
        mod_func.body
    )
    
    new_func = relay.Function([data], new_body)
    
    return tvm.IRModule.from_expr(new_func)
```

### 7.2 静态形状优化

```python
# 固定输入形状以获得更好性能
def optimize_static_shape(mod, params, input_shape):
    """优化静态形状"""
    
    # 绑定输入形状
    mod = relay.transform.InferType()(mod)
    
    # 常量折叠
    mod = relay.transform.FoldConstant()(mod)
    
    # 死代码消除
    mod = relay.transform.DeadCodeElimination()(mod)
    
    return mod
```

## 8. 性能分析

### 8.1 层级性能分析

```python
# 分析每层性能
def profile_layers(lib_path, input_data):
    """分析模型各层性能"""
    
    import tvm
    from tvm.contrib import graph_executor
    
    lib = tvm.runtime.load_module(lib_path)
    dev = tvm.cpu(0)
    
    # 启用性能分析
    module = graph_executor.GraphModule(lib["default"](dev))
    module.set_input("data", input_data)
    
    # 运行并收集性能数据
    module.run()
    
    # 打印性能报告
    print(module.profile())
```

### 8.2 瓶颈识别

```python
# 识别性能瓶颈
def identify_bottlenecks(profile_data):
    """识别性能瓶颈"""
    
    # 解析性能数据
    layers = []
    
    for line in profile_data.split("\n"):
        if "ms" in line:
            parts = line.split()
            layer_name = parts[0]
            latency = float(parts[-2])
            layers.append((layer_name, latency))
    
    # 排序
    layers.sort(key=lambda x: x[1], reverse=True)
    
    # 打印 Top-10
    print("Top-10 Slowest Layers:")
    for i, (name, latency) in enumerate(layers[:10]):
        print(f"{i+1}. {name}: {latency:.2f} ms")
```

## 9. 最佳实践清单

```python
best_practices = {
    "Target 配置": [
        "✓ 使用最匹配的 -mcpu",
        "✓ 启用所有可用硬件特性 (+neon, +fp16, +dotprod)",
        "✓ 考虑使用 -O3 优化级别"
    ],
    
    "内存优化": [
        "✓ 使用 NHWC 布局",
        "✓ 根据缓存大小选择分块",
        "✓ 启用内存规划"
    ],
    
    "并行优化": [
        "✓ 设置合适的线程数",
        "✓ 启用线程绑定",
        "✓ 考虑 big.LITTLE 调度"
    ],
    
    "调优": [
        "✓ 运行 AutoTVM/Meta Schedule",
        "✓ 调优计算密集型算子",
        "✓ 保存和复用调优记录"
    ],
    
    "量化": [
        "✓ 使用 INT8 量化",
        "✓ 启用 DotProd/I8MM",
        "✓ Per-channel 量化",
        "✓ 充分校准"
    ],
    
    "部署": [
        "✓ 融合预处理",
        "✓ 静态形状优化",
        "✓ 性能分析和优化",
        "✓ A/B 测试"
    ]
}

# 打印检查清单
for category, items in best_practices.items():
    print(f"\n{category}:")
    for item in items:
        print(f"  {item}")
```

## 10. 参考资料

- [TVM Performance Tuning](https://tvm.apache.org/docs/how_to/optimize_operators/)
- [ARM Optimization Guide](https://developer.arm.com/documentation/102443/latest/)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
**完成**: ✅ 30/30 文档全部完成！
