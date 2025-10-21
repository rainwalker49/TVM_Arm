# 模块6：端侧部署实战

## 一、移动端 SOC 平台

### 1. 高通骁龙平台的 AI 能力

**答案：**

**1. 高通 Snapdragon 8 Gen 3 架构：**

```
AI 引擎组成:
├── Hexagon NPU (AI 加速器)
│   ├── Tensor Accelerator (矩阵运算)
│   ├── HVX (向量处理，1024-bit)
│   └── HMX (矩阵扩展，用于 Transformer)
├── Adreno GPU (图形 + 计算)
└── Kryo CPU (通用计算)

性能指标:
- NPU: 45 TOPS (INT8)
- GPU: 10 TFLOPS (FP16)
- 功耗: 5-15W
```

**2. Qualcomm Neural Processing SDK (SNPE)：**

```python
import qti.aisw.dlc_utils as dlc
from qti.aisw.converters.pytorch import pytorch_to_dlc

# 1. PyTorch 模型转换为 DLC
model = torchvision.models.mobilenet_v2(pretrained=True)
model.eval()

input_shape = (1, 3, 224, 224)
dummy_input = torch.randn(input_shape)

dlc_path = pytorch_to_dlc.convert(
    model=model,
    input_dim=input_shape,
    output_path="mobilenet_v2.dlc"
)

# 2. 量化
from qti.aisw.dlc_utils import modeltools

modeltools.quantize_dlc(
    input_dlc="mobilenet_v2.dlc",
    output_dlc="mobilenet_v2_quantized.dlc",
    input_list="input_list.txt",  # 校准数据
    quantization_overrides="quantization_overrides.json"
)

# 3. 运行时推理
from qti.aisw.dlc_utils import snpe_dlc_utils

# C++ 推理代码
```

**C++ 推理：**

```cpp
#include "SNPE/SNPE.hpp"
#include "DlContainer/IDlContainer.hpp"

// 加载模型
std::unique_ptr<zdl::DlContainer::IDlContainer> container = 
    zdl::DlContainer::IDlContainer::open("mobilenet_v2_quantized.dlc");

// 创建 SNPE 实例
zdl::SNPE::SNPEBuilder snpeBuilder(container.get());
std::unique_ptr<zdl::SNPE::SNPE> snpe = snpeBuilder
    .setOutputLayers({})  // 使用默认输出
    .setRuntimeProcessor(zdl::DlSystem::Runtime_t::DSP)  // 使用 Hexagon DSP
    .setUseUserSuppliedBuffers(false)
    .build();

// 推理
zdl::DlSystem::ITensorFactory& tensorFactory = zdl::SNPE::SNPEFactory::getTensorFactory();
std::unique_ptr<zdl::DlSystem::ITensor> input = tensorFactory.createTensor(inputShape);

// 填充输入数据
std::copy(inputData.begin(), inputData.end(), input->begin());

// 执行推理
snpe->execute(input.get(), outputMap);

// 获取输出
zdl::DlSystem::ITensor* output = outputMap.getTensor("output");
```

---

### 2. 华为麒麟/昇腾平台部署

**答案：**

**1. 华为 HiAI（麒麟 NPU）：**

```java
// Android 端使用 HiAI
import com.huawei.hiai.vision.visionkit.text.TextDetector;

// 1. 加载模型
ModelManager modelManager = new ModelManager(context);
ModelBuildOptions options = new ModelBuildOptions();
options.setTargetDeviceType(ModelBuildOptions.DEVICE_TYPE_NPU);  // 使用 NPU

Model model = modelManager.buildModel(
    modelBuffer,  // OM 模型文件
    options
);

// 2. 推理
Tensor inputTensor = model.getTensorByIndex(0);
inputTensor.write(inputData, 0, inputData.length);

model.runModel(inputTensors, outputTensors);

Tensor outputTensor = outputTensors.get(0);
float[] output = new float[outputTensor.getSize()];
outputTensor.read(output, 0, output.length);
```

**2. 昇腾 CANN（服务器侧）：**

```python
import acl

# 1. 初始化 ACL
acl.init()
device_id = 0
context, ret = acl.rt.create_context(device_id)

# 2. 加载模型
model_path = "resnet50.om"
model_id, ret = acl.mdl.load_from_file(model_path)
model_desc = acl.mdl.create_desc()

# 3. 创建输入/输出
input_dataset = acl.mdl.create_dataset()
input_buffer = acl.create_data_buffer(input_data, input_size)
acl.mdl.add_dataset_buffer(input_dataset, input_buffer)

output_dataset = acl.mdl.create_dataset()

# 4. 执行推理
ret = acl.mdl.execute(model_id, input_dataset, output_dataset)

# 5. 获取输出
output_buffer = acl.mdl.get_dataset_buffer(output_dataset, 0)
output_data = acl.get_data_buffer_addr(output_buffer)
```

---

### 3. 地平线 Horizon 芯片部署

**答案：**

**地平线 Journey 5（征程 5）：**

```
特点:
- 贝叶斯架构 (BPU)
- 128 TOPS (INT8)
- 支持多任务并行
- 适用: 自动驾驶感知

部署流程:
PyTorch/ONNX → Horizon Toolchain → .bin (量化模型) → 车端部署
```

**Horizon 模型转换：**

```python
# 使用 hb_mapper 转换
from horizon_tc_ui import HB_ONNXRuntime

# 1. ONNX 转换配置
config = {
    "model_parameters": {
        "onnx_model": "yolov5.onnx",
        "march": "bayes",  # Journey 5
        "output_model_file_prefix": "yolov5_quantized"
    },
    "input_parameters": {
        "input_name": "images",
        "input_shape": "1x3x640x640",
        "input_type_train": "rgb",
        "input_type_rt": "nv12"  # 运行时输入格式
    },
    "calibration_parameters": {
        "calibration_type": "kl_divergence",
        "cal_data_dir": "./calibration_data",
        "cal_data_type": "float32"
    }
}

# 2. 编译
hb_mapper makertbin --config config.yaml

# 3. C++ 推理
```

**C++ 推理（BPU）：**

```cpp
#include "dnn/hb_dnn.h"

// 加载模型
hbPackedDNNHandle_t packed_dnn_handle;
hbDNNInitializeFromFiles(&packed_dnn_handle, &model_file_name, 1);

// 获取模型输入/输出
hbDNNHandle_t dnn_handle;
const char **model_name_list;
int model_count = 0;
hbDNNGetModelNameList(&model_name_list, &model_count, packed_dnn_handle);
hbDNNGetModelHandle(&dnn_handle, packed_dnn_handle, model_name_list[0]);

// 创建输入 Tensor
hbDNNTensor input_tensor;
hbDNNTensor output_tensor;

// 准备输入数据（NV12 格式，零拷贝）
input_tensor.properties.tensorLayout = HB_DNN_LAYOUT_NCHW;
input_tensor.properties.tensorType = HB_DNN_IMG_TYPE_NV12;
input_tensor.sysMem[0].virAddr = (void*)nv12_data;
input_tensor.sysMem[0].phyAddr = phy_addr;

// 推理
hbDNNInfer(&output_tensor, &input_tensor, dnn_handle, nullptr);

// 获取结果
float* output_data = (float*)output_tensor.sysMem[0].virAddr;
```

---

## 二、大模型端侧部署

### 4. LLM 量化技术（GPTQ、AWQ）

**答案：**

**1. GPTQ（Per-Group Quantization）：**

```python
# GPTQ 原理：最小化量化误差的权重重排
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

# 量化配置
quantize_config = BaseQuantizeConfig(
    bits=4,  # 4-bit 量化
    group_size=128,  # 分组大小
    desc_act=False,
    sym=True,
    true_sequential=True
)

# 加载模型
model = AutoGPTQForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantize_config=quantize_config
)

# 使用校准数据量化
model.quantize(calibration_dataset)

# 保存量化模型
model.save_quantized("llama-2-7b-gptq-4bit")

# 推理
model.generate(input_ids, max_length=100)
```

**GPTQ 核心算法：**

```python
import torch

def gptq_quantize(weight, bits=4, group_size=128):
    """
    GPTQ 量化算法
    weight: [out_features, in_features]
    """
    n, m = weight.shape
    num_groups = (m + group_size - 1) // group_size
    
    quantized_weight = torch.zeros_like(weight, dtype=torch.int8)
    scales = torch.zeros(n, num_groups)
    
    for i in range(num_groups):
        start = i * group_size
        end = min((i + 1) * group_size, m)
        group_weight = weight[:, start:end]
        
        # 计算量化参数
        max_val = group_weight.abs().max(dim=1, keepdim=True)[0]
        scale = max_val / (2 ** (bits - 1) - 1)
        scales[:, i] = scale.squeeze()
        
        # 量化
        quantized_group = torch.round(group_weight / scale).clamp(
            -(2**(bits-1)), 2**(bits-1)-1
        )
        quantized_weight[:, start:end] = quantized_group
    
    return quantized_weight, scales

# 反量化
def gptq_dequantize(quantized_weight, scales, group_size=128):
    n, m = quantized_weight.shape
    weight = torch.zeros_like(quantized_weight, dtype=torch.float32)
    
    for i in range((m + group_size - 1) // group_size):
        start = i * group_size
        end = min((i + 1) * group_size, m)
        scale = scales[:, i:i+1]
        weight[:, start:end] = quantized_weight[:, start:end].float() * scale
    
    return weight
```

**2. AWQ（Activation-aware Weight Quantization）：**

```python
from awq import AutoAWQForCausalLM

# AWQ 会根据激活值重要性调整量化策略
model = AutoAWQForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")

# 量化
model.quantize(
    tokenizer,
    quant_config={
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": 4,
        "version": "GEMM"
    },
    calib_data="calibration.json"
)

# 保存
model.save_quantized("llama-2-7b-awq-4bit")
```

**性能对比（Llama-2-7B）：**

| 方法 | 精度 | 模型大小 | 速度 | 困惑度 |
|------|------|----------|------|--------|
| FP16 | 16-bit | 13 GB | 1× | 5.68 |
| GPTQ-4bit | 4-bit | 3.5 GB | 3.2× | 5.79 |
| AWQ-4bit | 4-bit | 3.5 GB | 3.5× | 5.72 |
| GGUF-Q4_K_M | 4-bit | 4.1 GB | 2.8× | 5.85 |

---

### 5. KV Cache 优化技术

**答案：**

**1. KV Cache 原理：**

```python
# Transformer 推理时，已生成的 token 的 KV 可以复用
def transformer_decode_with_cache(input_ids, past_key_values=None):
    """
    input_ids: [batch, 1]  # 只输入新 token
    past_key_values: 缓存的历史 KV
    """
    # 只计算新 token 的 Query
    query = input_ids @ W_q  # [batch, 1, hidden_size]
    
    if past_key_values is not None:
        # 复用历史 KV
        past_key, past_value = past_key_values
        
        # 只计算新 token 的 KV
        new_key = input_ids @ W_k
        new_value = input_ids @ W_v
        
        # 拼接
        key = torch.cat([past_key, new_key], dim=1)  # [batch, seq_len, hidden]
        value = torch.cat([past_value, new_value], dim=1)
    else:
        # 第一次，计算所有 KV
        key = input_ids @ W_k
        value = input_ids @ W_v
    
    # Attention
    scores = query @ key.transpose(-2, -1) / sqrt(d_k)
    attn = softmax(scores, dim=-1)
    output = attn @ value
    
    # 返回新的 KV 缓存
    return output, (key, value)

# 自回归生成
past_kv = None
for i in range(max_length):
    output, past_kv = transformer_decode_with_cache(input_ids[:, i:i+1], past_kv)
    next_token = output.argmax(dim=-1)
    input_ids = torch.cat([input_ids, next_token], dim=1)
```

**2. KV Cache 显存占用：**

```python
# LLaMA-2-7B 参数
num_layers = 32
num_heads = 32
head_dim = 128
hidden_size = 4096  # num_heads * head_dim

# KV Cache 大小（FP16）
batch_size = 1
seq_length = 2048

kv_cache_size = (
    batch_size * seq_length * num_layers * 2 *  # 2 for K and V
    hidden_size * 2  # 2 bytes for FP16
) / (1024**3)  # 转换为 GB

print(f"KV Cache: {kv_cache_size:.2f} GB")  # ~1 GB
```

**3. PagedAttention（vLLM）：**

```python
# vLLM 使用分页管理 KV Cache
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-2-7b-hf",
    tensor_parallel_size=1,
    gpu_memory_utilization=0.9
)

# 多个请求共享 KV Cache 页
prompts = [
    "Once upon a time,",
    "In a galaxy far, far away,",
    "The quick brown fox"
]

sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=100)
outputs = llm.generate(prompts, sampling_params)

# vLLM 优势:
# - 共享 KV Cache 页（节省显存）
# - 动态批处理（提高吞吐量）
# - Continuous Batching（低延迟）
```

**PagedAttention 原理：**

```
传统 KV Cache:
Request 1: [████████████████] (连续分配 2048 tokens)
Request 2: [████████████████]
→ 显存碎片，利用率低

PagedAttention:
Request 1: [Page 0][Page 1][Page 2]...  (每页 64 tokens)
Request 2: [Page 5][Page 6][Page 1]...  (共享 Page 1)
→ 零碎片，高利用率（提升 2-3× 吞吐量）
```

---

### 6. 模型并行与流水线并行

**答案：**

**1. Tensor Parallelism（张量并行）：**

```python
# Megatron-LM 风格的张量并行
import torch.distributed as dist

class ParallelLinear(nn.Module):
    def __init__(self, in_features, out_features, world_size):
        super().__init__()
        self.world_size = world_size
        # 每个 GPU 持有部分参数
        self.weight = nn.Parameter(torch.randn(out_features // world_size, in_features))
    
    def forward(self, x):
        # 1. 所有 GPU 计算各自的部分
        local_output = F.linear(x, self.weight)
        
        # 2. AllReduce 汇总结果
        dist.all_reduce(local_output, op=dist.ReduceOp.SUM)
        
        return local_output / self.world_size

# MLP 层并行
# GPU 0: W1[0:2048, :]
# GPU 1: W1[2048:4096, :]
# GPU 2: W1[4096:6144, :]
# GPU 3: W1[6144:8192, :]
```

**2. Pipeline Parallelism（流水线并行）：**

```python
# GPipe 风格的流水线并行
class PipelineModel(nn.Module):
    def __init__(self, num_stages=4):
        super().__init__()
        # 模型分成 4 个阶段
        self.stage_0 = nn.Sequential(layers[0:8])   # GPU 0
        self.stage_1 = nn.Sequential(layers[8:16])  # GPU 1
        self.stage_2 = nn.Sequential(layers[16:24]) # GPU 2
        self.stage_3 = nn.Sequential(layers[24:32]) # GPU 3
    
    def forward(self, x, micro_batches=4):
        # 将 batch 分成 4 个 micro-batch
        chunks = x.chunk(micro_batches, dim=0)
        outputs = []
        
        for chunk in chunks:
            # 流水线执行
            x0 = self.stage_0(chunk).to('cuda:1')
            x1 = self.stage_1(x0).to('cuda:2')
            x2 = self.stage_2(x1).to('cuda:3')
            x3 = self.stage_3(x2)
            outputs.append(x3)
        
        return torch.cat(outputs, dim=0)

# 流水线时间线:
# Time:  0   1   2   3   4   5   6
# GPU 0: [m0][m1][m2][m3]
# GPU 1:     [m0][m1][m2][m3]
# GPU 2:         [m0][m1][m2][m3]
# GPU 3:             [m0][m1][m2][m3]
```

**3. 3D Parallelism（数据+张量+流水线）：**

```python
# DeepSpeed 3D 并行
from deepspeed.pipe import PipelineModule

model = PipelineModule(
    layers=transformer_layers,
    num_stages=4,  # 流水线并行度
    partition_method='uniform'
)

# 配置
ds_config = {
    "train_micro_batch_size_per_gpu": 1,
    "pipeline": {
        "pipe_partitioned": True,
        "grad_partitioned": True
    },
    "tensor_parallel": {
        "tp_size": 2  # 张量并行度
    },
    "data_parallel_size": 8  # 数据并行度
}

# 总 GPU 数 = 4 (pipeline) × 2 (tensor) × 8 (data) = 64 GPUs
```

**性能对比（LLaMA-2-70B）：**

| 方法 | GPU 数 | 吞吐量 (tokens/s) | 显存/GPU |
|------|--------|-------------------|----------|
| 数据并行 | 8×A100 | - | OOM |
| 张量并行 | 8×A100 | 1,200 | 75 GB |
| 流水线并行 | 8×A100 | 1,500 | 50 GB |
| 3D 并行 | 64×A100 | 12,000 | 40 GB |

---

## 三、性能优化案例

### 7. 实际模型部署优化案例

**答案：**

**案例 1: YOLOv5 移动端优化（骁龙 865）**

```
原始性能:
- 模型: YOLOv5s (FP32)
- 延迟: 180 ms
- 精度: mAP@0.5 = 56.8%

优化步骤:

1. 模型剪枝（15% 通道）
   - 延迟: 140 ms (-22%)
   - 精度: mAP = 55.2% (-1.6%)

2. INT8 量化（PTQ + QAT）
   - 延迟: 45 ms (-68%)
   - 精度: mAP = 55.8% (QAT 恢复)

3. 算子融合（Conv+BN+Swish）
   - 延迟: 38 ms (-16%)
   - 精度: 不变

4. Hexagon DSP 部署
   - 延迟: 28 ms (-26%)
   - 功耗: 1.2W → 0.8W

最终结果:
- 延迟: 28 ms (6.4× 加速)
- 精度: mAP = 55.8% (-1.0%)
- 功耗: 0.8W (-33%)
```

**优化代码：**

```python
# 1. 剪枝
import torch_pruning as tp

model = yolov5s()
DG = tp.DependencyGraph()
DG.build_dependency(model, example_inputs=torch.randn(1, 3, 640, 640))

pruning_ratio = 0.15
for m in model.modules():
    if isinstance(m, nn.Conv2d):
        pruning_plan = DG.get_pruning_plan(m, tp.prune_conv_out_channels, idxs=...)
        pruning_plan.exec()

# 2. QAT 量化
from pytorch_quantization import quant_modules

quant_modules.initialize()
model = yolov5s()
model.cuda()
model.train()

# 训练几个 epoch 进行 QAT
for epoch in range(5):
    for images, targets in train_loader:
        optimizer.zero_grad()
        predictions = model(images)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()

# 导出为 INT8 ONNX
torch.onnx.export(model, dummy_input, "yolov5s_int8.onnx", opset_version=13)

# 3. SNPE 部署
# snpe-onnx-to-dlc --input_network yolov5s_int8.onnx --output_path yolov5s.dlc
# snpe-dlc-quantize --input_dlc yolov5s.dlc --output_dlc yolov5s_quantized.dlc ...
```

**案例 2: Transformer 推理加速（服务器端）**

```
模型: BERT-Base (FP32)
硬件: A100 GPU
原始延迟: 8.5 ms (batch=1)

优化:

1. Flash Attention
   - 延迟: 6.2 ms (-27%)
   - 显存: 4 GB → 2 GB

2. FP16 混合精度
   - 延迟: 4.8 ms (-23%)
   - 精度: 损失 <0.1%

3. TensorRT 优化
   - 层融合（LayerNorm+GELU）
   - Kernel 自动调优
   - 延迟: 2.1 ms (-56%)

4. INT8 量化（PTQ）
   - 延迟: 1.3 ms (-38%)
   - 精度: F1 = 88.5% (vs 89.0% FP32)

最终: 1.3 ms (6.5× 加速)
```

**TensorRT 优化代码：**

```python
import tensorrt as trt
import pycuda.driver as cuda

# 1. ONNX → TensorRT
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, TRT_LOGGER)

with open("bert.onnx", "rb") as f:
    parser.parse(f.read())

# 2. 构建引擎（INT8 量化）
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GB
config.set_flag(trt.BuilderFlag.INT8)

# INT8 校准
class Calibrator(trt.IInt8EntropyCalibrator2):
    def get_batch(self, names):
        # 返回校准数据
        return [input_data]
    
    def read_calibration_cache(self):
        return None
    
    def write_calibration_cache(self, cache):
        with open("calibration.cache", "wb") as f:
            f.write(cache)

config.int8_calibrator = Calibrator()

# 构建
engine = builder.build_engine(network, config)

# 3. 推理
context = engine.create_execution_context()

# 分配内存
d_input = cuda.mem_alloc(input_size)
d_output = cuda.mem_alloc(output_size)

# 执行
cuda.memcpy_htod(d_input, input_data)
context.execute_v2([int(d_input), int(d_output)])
cuda.memcpy_dtoh(output_data, d_output)
```

---

### 8. 常见部署问题排查

**答案：**

**问题 1: 推理速度慢**

```
排查步骤:

1. Profiling 分析瓶颈
   - CPU: perf, gprof
   - GPU: Nsight Systems
   - 移动端: Snapdragon Profiler

2. 检查算子实现
   - 是否使用了低效算子（如动态 shape）
   - 是否触发了 fallback（GPU → CPU）

3. 内存带宽检查
   - 使用 Roofline Model 分析
   - 检查是否内存受限

解决方案:
- 算子融合
- 量化
- 批处理
- 异步执行
```

**示例：TensorRT 算子 Fallback**

```python
# 检查未优化的层
import tensorrt as trt

engine = ...
inspector = engine.create_engine_inspector()

for layer_idx in range(engine.num_layers):
    layer_info = inspector.get_layer_information(layer_idx, trt.LayerInformationFormat.JSON)
    layer_json = json.loads(layer_info)
    
    # 检查是否在 GPU 上执行
    if layer_json["precision"] == "FP32" and config.int8_enabled:
        print(f"警告: 层 {layer_json['name']} 未量化为 INT8")
    
    if layer_json["device"] != "GPU":
        print(f"警告: 层 {layer_json['name']} 在 CPU 上执行（Fallback）")
```

**问题 2: 精度下降**

```
排查:

1. 对比输出
   golden_output = fp32_model(input)
   quantized_output = int8_model(input)
   diff = torch.abs(golden_output - quantized_output).max()
   print(f"最大误差: {diff}")

2. 逐层对比
   for layer_name in model.layers:
       fp32_out = fp32_model.get_layer(layer_name).output
       int8_out = int8_model.get_layer(layer_name).output
       error = cosine_similarity(fp32_out, int8_out)
       if error < threshold:
           print(f"{layer_name} 精度异常")

3. 检查量化参数
   - Scale 是否合理
   - ZeroPoint 是否正确
   - 是否有 Outlier

解决:
- Per-channel 量化
- QAT（量化感知训练）
- 混合精度（敏感层用 FP16）
```

**问题 3: 显存溢出（OOM）**

```
排查:

1. 分析显存占用
   # PyTorch
   print(torch.cuda.memory_summary())
   
   # TensorRT
   engine.get_device_memory_size()

2. 定位大内存占用
   - 模型参数
   - KV Cache（Transformer）
   - 中间激活值

解决:
- Gradient Checkpointing（训练时）
- KV Cache 量化（INT8/INT4）
- PagedAttention（推理时）
- 模型并行
```

**示例：KV Cache 量化**

```python
# 量化 KV Cache 为 INT8
def quantize_kv_cache(key, value):
    # 计算 scale
    key_scale = key.abs().max() / 127
    value_scale = value.abs().max() / 127
    
    # 量化
    key_int8 = torch.round(key / key_scale).clamp(-128, 127).to(torch.int8)
    value_int8 = torch.round(value / value_scale).clamp(-128, 127).to(torch.int8)
    
    return key_int8, value_int8, key_scale, value_scale

# 反量化
def dequantize_kv_cache(key_int8, value_int8, key_scale, value_scale):
    key = key_int8.float() * key_scale
    value = value_int8.float() * value_scale
    return key, value

# 使用
key_int8, value_int8, key_scale, value_scale = quantize_kv_cache(key, value)
# 显存占用: 75% reduction (FP16 → INT8)
```

---

## 四、学习资源

### 推荐资料：
1. **官方文档**:
   - Qualcomm SNPE SDK Documentation
   - NVIDIA TensorRT Developer Guide
   - Huawei CANN Documentation

2. **论文**:
   - GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers
   - AWQ: Activation-aware Weight Quantization for LLM Compression
   - PagedAttention: Efficient Memory Management for Large Language Model Serving (vLLM)

3. **开源项目**:
   - llama.cpp: CPU 推理优化
   - vLLM: GPU 高吞吐量推理
   - MLC-LLM: 端侧 LLM 部署

4. **实践**:
   - 在手机上部署 MobileNet
   - 使用 TensorRT 优化 BERT
   - 部署量化后的 LLaMA

---

**下一步**: 学习模块 7（自动驾驶算法）和模块 8（系统设计与项目经验）。
