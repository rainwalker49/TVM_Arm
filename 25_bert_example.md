# 25. BERT 模型优化示例

## 概述

本文档展示如何在 ARM 平台优化和部署 BERT 模型。

## 1. 模型准备

### 1.1 导入 BERT

```python
# examples/bert/prepare_bert.py
"""准备 BERT 模型"""
import torch
from transformers import BertModel, BertTokenizer
import tvm
from tvm import relay

def export_bert_to_relay():
    """导出 BERT 到 Relay"""
    
    # 加载预训练模型
    model = BertModel.from_pretrained("bert-base-uncased")
    model.eval()
    
    # 准备输入
    batch_size = 1
    seq_length = 128
    
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    token_type_ids = torch.zeros(batch_size, seq_length, dtype=torch.long)
    
    # Trace
    traced = torch.jit.trace(
        model,
        (input_ids, attention_mask, token_type_ids)
    )
    
    # 转换为 Relay
    input_names = ["input_ids", "attention_mask", "token_type_ids"]
    input_shapes = [
        (batch_size, seq_length),
        (batch_size, seq_length),
        (batch_size, seq_length)
    ]
    
    mod, params = relay.frontend.from_pytorch(
        traced,
        input_shapes,
        input_names=input_names
    )
    
    return mod, params

if __name__ == "__main__":
    mod, params = export_bert_to_relay()
    print("✓ BERT exported to Relay")
```

## 2. 编译优化

### 2.1 编译 BERT for ARM

```python
# examples/bert/compile_bert.py
"""编译 BERT for ARM"""
import tvm
from tvm import relay

def compile_bert_for_arm(mod, params):
    """编译 BERT"""
    
    target = tvm.target.Target("llvm -mcpu=cortex-a72 -mattr=+neon")
    
    # 优化 Pass
    with tvm.transform.PassContext(opt_level=3):
        # 应用优化
        mod = relay.transform.InferType()(mod)
        mod = relay.transform.FoldConstant()(mod)
        mod = relay.transform.CombineParallelDense()(mod)
        mod = relay.transform.FuseOps()(mod)
        
        # 编译
        lib = relay.build(mod, target=target, params=params)
    
    return lib

# 使用
from prepare_bert import export_bert_to_relay

mod, params = export_bert_to_relay()
lib = compile_bert_for_arm(mod, params)

lib.export_library("bert_base_arm.so")
print("✓ BERT compiled")
```

### 2.2 量化 BERT

```python
# examples/bert/quantize_bert.py
"""量化 BERT"""
import tvm
from tvm import relay
from tvm.relay import quantize as qtz

def quantize_bert(mod, params):
    """INT8 量化 BERT"""
    
    # 量化配置
    with qtz.qconfig(
        calibrate_mode="kl_divergence",
        weight_scale="max",
        skip_dense_layer=False  # 量化 Dense 层
    ):
        qmod = qtz.quantize(mod, params)
    
    # 编译
    target = "llvm -mcpu=cortex-a76 -mattr=+dotprod,+i8mm"
    
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(qmod, target=target)
    
    return lib

# 使用
from prepare_bert import export_bert_to_relay

mod, params = export_bert_to_relay()
qlib = quantize_bert(mod, params)

qlib.export_library("bert_base_int8_arm.so")
print("✓ Quantized BERT compiled")
```

## 3. 推理

### 3.1 Python 推理

```python
# examples/bert/inference_bert.py
"""BERT 推理"""
import tvm
from tvm.contrib import graph_executor
import numpy as np
from transformers import BertTokenizer

def prepare_inputs(text, tokenizer, max_length=128):
    """准备输入"""
    encoding = tokenizer(
        text,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="np"
    )
    
    return {
        "input_ids": encoding["input_ids"].astype("int64"),
        "attention_mask": encoding["attention_mask"].astype("int64"),
        "token_type_ids": encoding["token_type_ids"].astype("int64")
    }

def run_bert_inference(lib_path, text):
    """运行 BERT 推理"""
    
    # 加载模型
    lib = tvm.runtime.load_module(lib_path)
    dev = tvm.cpu(0)
    module = graph_executor.GraphModule(lib["default"](dev))
    
    # 准备输入
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    inputs = prepare_inputs(text, tokenizer)
    
    # 设置输入
    for name, data in inputs.items():
        module.set_input(name, data)
    
    # 推理
    module.run()
    
    # 获取输出 (last_hidden_state)
    output = module.get_output(0).numpy()
    
    print(f"Output shape: {output.shape}")
    print(f"Mean pooling: {np.mean(output, axis=1)}")
    
    return output

# 使用
text = "Hello, this is a test sentence for BERT."
output = run_bert_inference("bert_base_arm.so", text)
```

## 4. 性能优化

### 4.1 Dense 层优化

```python
# examples/bert/optimize_dense.py
"""优化 BERT Dense 层"""
import tvm
from tvm import relay, te

def optimize_bert_dense(mod, params):
    """优化 Dense 层"""
    
    # 自定义 Dense Schedule
    @autotvm.register_topi_compute("dense.arm")
    def dense_arm(data, weight):
        """ARM 优化的 Dense"""
        M, K = data.shape
        N, _ = weight.shape
        
        k = te.reduce_axis((0, K), name="k")
        output = te.compute(
            (M, N),
            lambda i, j: te.sum(data[i, k] * weight[j, k], axis=k),
            name="dense"
        )
        
        return output
    
    # 应用优化
    with tvm.target.Target("llvm -mcpu=cortex-a72"):
        lib = relay.build(mod, params=params)
    
    return lib
```

### 4.2 多线程优化

```python
# examples/bert/multithread_bert.py
"""多线程优化 BERT"""
import tvm
from tvm.contrib import graph_executor
import os

def run_bert_multithread(lib_path, num_threads=4):
    """多线程运行 BERT"""
    
    # 设置线程数
    os.environ["TVM_NUM_THREADS"] = str(num_threads)
    
    lib = tvm.runtime.load_module(lib_path)
    dev = tvm.cpu(0)
    module = graph_executor.GraphModule(lib["default"](dev))
    
    # 准备输入
    import numpy as np
    batch_size, seq_length = 1, 128
    
    inputs = {
        "input_ids": np.random.randint(0, 1000, (batch_size, seq_length)),
        "attention_mask": np.ones((batch_size, seq_length)),
        "token_type_ids": np.zeros((batch_size, seq_length))
    }
    
    for name, data in inputs.items():
        module.set_input(name, data.astype("int64"))
    
    # 基准测试
    evaluator = module.module.time_evaluator("run", dev, number=100)
    result = evaluator()
    
    print(f"Threads: {num_threads}, Latency: {result.mean * 1000:.2f} ms")

# 测试不同线程数
for threads in [1, 2, 4, 8]:
    run_bert_multithread("bert_base_arm.so", threads)
```

## 5. 性能基准测试

```python
# examples/bert/benchmark_bert.py
"""BERT 性能测试"""
import tvm
from tvm.contrib import graph_executor
import numpy as np
import time

def benchmark_bert(lib_path, batch_size=1, seq_length=128):
    """基准测试 BERT"""
    
    lib = tvm.runtime.load_module(lib_path)
    dev = tvm.cpu(0)
    module = graph_executor.GraphModule(lib["default"](dev))
    
    # 准备输入
    inputs = {
        "input_ids": np.random.randint(0, 1000, (batch_size, seq_length), dtype="int64"),
        "attention_mask": np.ones((batch_size, seq_length), dtype="int64"),
        "token_type_ids": np.zeros((batch_size, seq_length), dtype="int64")
    }
    
    for name, data in inputs.items():
        module.set_input(name, data)
    
    # 预热
    for _ in range(10):
        module.run()
    
    # 测试
    latencies = []
    for _ in range(100):
        start = time.time()
        module.run()
        latencies.append((time.time() - start) * 1000)
    
    print(f"=== BERT Benchmark (batch={batch_size}, seq_len={seq_length}) ===")
    print(f"Mean: {np.mean(latencies):.2f} ms")
    print(f"Std: {np.std(latencies):.2f} ms")
    print(f"P50: {np.percentile(latencies, 50):.2f} ms")
    print(f"P95: {np.percentile(latencies, 95):.2f} ms")
    print(f"P99: {np.percentile(latencies, 99):.2f} ms")

# 测试
print("FP32:")
benchmark_bert("bert_base_arm.so")

print("\nINT8:")
benchmark_bert("bert_base_int8_arm.so")
```

## 6. 精度评估

```python
# examples/bert/evaluate_accuracy.py
"""评估 BERT 精度"""
from transformers import BertModel, BertTokenizer
import torch
import tvm
from tvm.contrib import graph_executor
import numpy as np

def evaluate_bert_accuracy(lib_path, test_sentences):
    """评估精度"""
    
    # PyTorch 模型 (参考)
    pytorch_model = BertModel.from_pretrained("bert-base-uncased")
    pytorch_model.eval()
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    
    # TVM 模型
    lib = tvm.runtime.load_module(lib_path)
    dev = tvm.cpu(0)
    tvm_module = graph_executor.GraphModule(lib["default"](dev))
    
    cosine_similarities = []
    
    for text in test_sentences:
        # PyTorch 推理
        encoding = tokenizer(text, return_tensors="pt", padding="max_length",
                           max_length=128, truncation=True)
        
        with torch.no_grad():
            pytorch_output = pytorch_model(**encoding).last_hidden_state.numpy()
        
        # TVM 推理
        for name, tensor in encoding.items():
            tvm_module.set_input(name, tensor.numpy().astype("int64"))
        
        tvm_module.run()
        tvm_output = tvm_module.get_output(0).numpy()
        
        # 计算余弦相似度
        from scipy.spatial.distance import cosine
        similarity = 1 - cosine(
            pytorch_output.flatten(),
            tvm_output.flatten()
        )
        
        cosine_similarities.append(similarity)
    
    avg_similarity = np.mean(cosine_similarities)
    print(f"Average cosine similarity: {avg_similarity:.6f}")
    
    return avg_similarity

# 测试
test_sentences = [
    "This is a test sentence.",
    "BERT is a powerful language model.",
    "TVM enables efficient deployment."
]

evaluate_bert_accuracy("bert_base_arm.so", test_sentences)
```

## 7. 参考资料

- [BERT Paper](https://arxiv.org/abs/1810.04805)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
