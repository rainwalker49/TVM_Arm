# 23. ARM 自动调优

## 概述

本文档介绍 TVM ARM 平台的自动调优系统，包括 AutoTVM 和 Meta Schedule。

## 1. AutoTVM 配置

### 1.1 基础调优

```python
# examples/auto_tuning/autotvm_tune.py
"""AutoTVM ARM 调优"""
import tvm
from tvm import relay, autotvm
from tvm.autotvm.tuner import XGBTuner

def tune_arm_model(mod, params, target, log_file):
    """调优 ARM 模型"""
    
    # 提取调优任务
    tasks = autotvm.task.extract_from_program(
        mod["main"],
        target=target,
        params=params
    )
    
    print(f"Found {len(tasks)} tuning tasks")
    
    # 调优每个任务
    for i, task in enumerate(tasks):
        print(f"Tuning task {i+1}/{len(tasks)}: {task.name}")
        
        # 配置调优器
        tuner = XGBTuner(task, loss_type="rank")
        
        # 调优
        tuner.tune(
            n_trial=min(1000, len(task.config_space)),
            measure_option=autotvm.measure_option(
                builder=autotvm.LocalBuilder(timeout=10),
                runner=autotvm.LocalRunner(
                    number=20,
                    repeat=3,
                    timeout=4,
                    min_repeat_ms=150
                )
            ),
            callbacks=[
                autotvm.callback.log_to_file(log_file),
                autotvm.callback.progress_bar(len(task.config_space))
            ]
        )

# 使用
mod, params = relay.testing.mobilenet.get_workload()
target = "llvm -mcpu=cortex-a72 -mattr=+neon"

tune_arm_model(mod, params, target, "mobilenet_arm.log")
```

### 1.2 远程设备调优

```python
# examples/auto_tuning/remote_tune.py
"""ARM 远程设备调优"""
from tvm import autotvm, relay
from tvm.autotvm.tuner import XGBTuner

def tune_remote_arm(mod, params, target, rpc_host, rpc_port):
    """远程 ARM 设备调优"""
    
    # 提取任务
    tasks = autotvm.task.extract_from_program(
        mod["main"],
        target=target,
        params=params
    )
    
    # RPC 配置
    from tvm import rpc
    
    # 测量选项
    measure_option = autotvm.measure_option(
        builder=autotvm.LocalBuilder(timeout=10),
        runner=autotvm.RPCRunner(
            key="arm_device",
            host=rpc_host,
            port=rpc_port,
            number=20,
            repeat=3,
            timeout=10,
            min_repeat_ms=150
        )
    )
    
    # 调优
    for i, task in enumerate(tasks):
        print(f"Tuning {i+1}/{len(tasks)}: {task.name}")
        
        tuner = XGBTuner(task)
        tuner.tune(
            n_trial=1000,
            measure_option=measure_option,
            callbacks=[
                autotvm.callback.log_to_file(f"arm_remote_{i}.log")
            ]
        )

# 使用
mod, params = relay.testing.resnet.get_workload(num_layers=18)
target = "llvm -mcpu=cortex-a72"

tune_remote_arm(mod, params, target, "192.168.1.100", 9090)
```

## 2. Meta Schedule

### 2.1 Meta Schedule 调优

```python
# examples/auto_tuning/meta_schedule_tune.py
"""Meta Schedule ARM 调优"""
import tvm
from tvm import relay, meta_schedule as ms

def tune_with_meta_schedule(mod, params, target, work_dir):
    """使用 Meta Schedule 调优"""
    
    # 配置数据库
    database = ms.database.JSONDatabase(
        path_workload=f"{work_dir}/workload.json",
        path_tuning_record=f"{work_dir}/records.json"
    )
    
    # 配置调优
    with ms.Profiler() as profiler:
        # 提取任务
        tasks, task_weights = ms.relay_integration.extract_tasks(
            mod,
            target,
            params
        )
        
        # 创建调优上下文
        with target:
            tuner = ms.tune_relay(
                mod=mod,
                target=target,
                params=params,
                work_dir=work_dir,
                max_trials_global=20000,
                num_trials_per_iter=64,
                builder=ms.builder.LocalBuilder(),
                runner=ms.runner.LocalRunner(
                    evaluator_config=ms.runner.EvaluatorConfig(
                        number=3,
                        repeat=1,
                        min_repeat_ms=100
                    )
                ),
                database=database,
                cost_model=ms.cost_model.XGBModel(),
                strategy=ms.search_strategy.EvolutionarySearch()
            )
    
    print(f"Tuning completed in {profiler.get()['Total']} seconds")

# 使用
mod, params = relay.testing.mobilenet.get_workload()
target = tvm.target.Target("llvm -mcpu=cortex-a72 -mattr=+neon")

tune_with_meta_schedule(mod, params, target, "./meta_schedule_logs")
```

### 2.2 自定义调度规则

```python
# examples/auto_tuning/custom_schedule_rule.py
"""自定义 ARM 调度规则"""
from tvm import meta_schedule as ms
from tvm.tir import Schedule

@ms.schedule_rule.register_schedule_rule
class ARMCacheOptimization(ms.schedule_rule.ScheduleRule):
    """ARM 缓存优化规则"""
    
    def apply(self, sch: Schedule, block):
        """应用优化"""
        
        # 获取循环
        loops = sch.get_loops(block)
        
        if len(loops) >= 2:
            # L1 缓存分块 (32KB)
            l1_tile = 256
            sch.split(loops[0], factors=[None, l1_tile])
            
            # L2 缓存分块 (256KB)
            l2_tile = 1024
            sch.split(loops[1], factors=[None, l2_tile])
        
        return sch

# 注册规则
ms.schedule_rule.apply_custom_rule(ARMCacheOptimization())
```

## 3. 调优结果应用

### 3.1 使用调优记录

```python
# examples/auto_tuning/apply_tuning.py
"""应用调优结果"""
import tvm
from tvm import relay, autotvm

def compile_with_tuning(mod, params, target, log_file):
    """使用调优记录编译"""
    
    # 加载调优记录
    with autotvm.apply_history_best(log_file):
        with tvm.transform.PassContext(opt_level=3):
            lib = relay.build(mod, target=target, params=params)
    
    return lib

# 使用
mod, params = relay.testing.mobilenet.get_workload()
target = "llvm -mcpu=cortex-a72"

lib = compile_with_tuning(mod, params, target, "mobilenet_arm.log")

# 保存编译结果
lib.export_library("mobilenet_tuned.so")
```

### 3.2 性能对比

```python
# examples/auto_tuning/compare_performance.py
"""对比调优前后性能"""
import tvm
from tvm import relay, autotvm
import numpy as np

def benchmark_with_without_tuning(mod, params, target, log_file):
    """对比调优前后"""
    
    # 无调优
    with tvm.transform.PassContext(opt_level=3):
        lib_no_tune = relay.build(mod, target=target, params=params)
    
    # 有调优
    with autotvm.apply_history_best(log_file):
        with tvm.transform.PassContext(opt_level=3):
            lib_tuned = relay.build(mod, target=target, params=params)
    
    # 测试
    dev = tvm.cpu(0)
    input_data = np.random.randn(1, 3, 224, 224).astype("float32")
    
    # 无调优性能
    module_no_tune = tvm.contrib.graph_executor.GraphModule(
        lib_no_tune["default"](dev)
    )
    module_no_tune.set_input("data", input_data)
    evaluator = module_no_tune.module.time_evaluator("run", dev, number=100)
    latency_no_tune = evaluator().mean * 1000
    
    # 有调优性能
    module_tuned = tvm.contrib.graph_executor.GraphModule(
        lib_tuned["default"](dev)
    )
    module_tuned.set_input("data", input_data)
    evaluator = module_tuned.module.time_evaluator("run", dev, number=100)
    latency_tuned = evaluator().mean * 1000
    
    print(f"No tuning: {latency_no_tune:.2f} ms")
    print(f"With tuning: {latency_tuned:.2f} ms")
    print(f"Speedup: {latency_no_tune / latency_tuned:.2f}x")

# 使用
mod, params = relay.testing.mobilenet.get_workload()
target = "llvm -mcpu=cortex-a72"

benchmark_with_without_tuning(mod, params, target, "mobilenet_arm.log")
```

## 4. 批量调优

```python
# examples/auto_tuning/batch_tune.py
"""批量调优多个模型"""
import tvm
from tvm import relay, autotvm

def batch_tune_models(models, target, output_dir):
    """批量调优模型"""
    
    for model_name, (mod, params) in models.items():
        print(f"\n=== Tuning {model_name} ===")
        
        log_file = f"{output_dir}/{model_name}_arm.log"
        
        # 提取任务
        tasks = autotvm.task.extract_from_program(
            mod["main"],
            target=target,
            params=params
        )
        
        # 调优
        for i, task in enumerate(tasks):
            tuner = autotvm.tuner.XGBTuner(task)
            tuner.tune(
                n_trial=min(1000, len(task.config_space)),
                measure_option=autotvm.measure_option(
                    builder=autotvm.LocalBuilder(),
                    runner=autotvm.LocalRunner(number=20, repeat=3)
                ),
                callbacks=[autotvm.callback.log_to_file(log_file)]
            )
        
        print(f"✓ {model_name} tuned")

# 使用
models = {
    "mobilenet_v2": relay.testing.mobilenet.get_workload(version="v2"),
    "resnet18": relay.testing.resnet.get_workload(num_layers=18),
    "squeezenet": relay.testing.squeezenet.get_workload()
}

batch_tune_models(models, "llvm -mcpu=cortex-a72", "./tuning_logs")
```

## 5. 参考资料

- [TVM AutoTVM](https://tvm.apache.org/docs/how_to/tune_with_autotvm/)
- [Meta Schedule](https://tvm.apache.org/docs/how_to/tune_with_metaschedule/)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
