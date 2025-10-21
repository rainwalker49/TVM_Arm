# 模块 3: 模型部署与推理优化

**重要性**: ⭐⭐⭐⭐⭐ (极高，核心职责)  
**预计面试题数**: 45+  
**学习时间**: 3-4 天  
**难度**: 高

---

## 📋 知识点概览

### 1. 量化技术（高频必考）
- INT8/FP16/混合精度量化
- PTQ (Post-Training Quantization)
- QAT (Quantization-Aware Training)
- 量化校准方法

### 2. 算子融合（高频）
- Conv+BN+ReLU 融合
- 融合策略与收益分析
- 自定义融合规则

### 3. 图优化（高频）
- 常量折叠
- 死代码消除
- 算子替换与重写
- Layout 优化

### 4. 推理框架（必考）
- TensorRT 原理与使用
- ONNX Runtime
- MNN/NCNN 对比

### 5. 性能分析（高频）
- Profiling 工具
- 性能瓶颈分析
- 内存优化

---

## 📝 面试题目清单

### 一、量化技术（15 题）

#### 1. 解释 INT8 量化的原理和计算流程
**考察点**: 量化基础原理

<details>
<summary>详细解答</summary>

**量化原理**:
将 FP32 的 [-max, max] 范围映射到 INT8 的 [-127, 127] 范围。

**量化公式**:
```
量化: Q = round(R / Scale) + ZeroPoint
反量化: R = (Q - ZeroPoint) * Scale

其中:
Scale = (Rmax - Rmin) / (Qmax - Qmin)
ZeroPoint = Qmin - round(Rmin / Scale)
```

**计算流程**:
```python
# 1. 收集激活值统计信息（校准阶段）
min_val, max_val = get_activation_range(calibration_data)

# 2. 计算量化参数
scale = (max_val - min_val) / 255
zero_point = -round(min_val / scale)

# 3. 量化
def quantize(fp32_value):
    return np.clip(round(fp32_value / scale + zero_point), 0, 255)

# 4. INT8 计算（以 Conv 为例）
def int8_conv(input_q, weight_q, scale_in, scale_w, zero_in, zero_w):
    # INT8 矩阵乘
    output_q = conv2d_int8(input_q, weight_q)
    
    # Rescale 到输出 scale
    scale_out = scale_in * scale_w / scale_output
    output_q = (output_q - zero_out) * scale_out + zero_out
    
    return output_q

# 5. 反量化（如果需要）
def dequantize(q_value):
    return (q_value - zero_point) * scale
```

**关键优化点**:
1. **对称量化 vs 非对称量化**:
   - 对称: ZeroPoint = 0（简化计算）
   - 非对称: 更高精度，但计算开销大

2. **Per-tensor vs Per-channel**:
   - Per-tensor: 整个 tensor 一个 scale
   - Per-channel: 每个输出通道独立 scale（精度更高）

3. **量化粒度**:
   - 权重: Per-channel 量化（离线完成）
   - 激活: Per-tensor 量化（runtime 动态）

**误差分析**:
```python
# 量化误差
quantization_error = |original - dequantize(quantize(original))|

# 典型误差
- INT8: < 0.5% Top-1 accuracy drop
- INT4: 1-2% accuracy drop (需要 QAT)
```

**实际应用**:
```cpp
// TensorRT INT8 量化
builder->setInt8Mode(true);
builder->setInt8Calibrator(calibrator);

// ONNX Runtime INT8
session_options.graph_optimization_level = GraphOptimizationLevel::ORT_ENABLE_ALL;
session_options.add_session_config_entry("session.use_int8", "1");
```
</details>

---

#### 2. PTQ 和 QAT 的区别，如何选择？
**考察点**: 量化策略

<details>
<summary>详细解答</summary>

| 对比项 | PTQ (训练后量化) | QAT (量化感知训练) |
|-------|-----------------|-------------------|
| **训练阶段** | 不需要 | 需要重新训练 |
| **精度** | 一般 | 更高 |
| **时间成本** | 低（分钟级） | 高（小时/天级） |
| **适用场景** | 精度损失可接受 | 精度要求严格 |
| **实现难度** | 简单 | 较复杂 |

**PTQ 流程**:
```python
# 1. 加载 FP32 模型
model = load_fp32_model()

# 2. 准备校准数据（100-1000张图）
calibration_data = load_calibration_data()

# 3. 收集激活值统计
activation_stats = collect_statistics(model, calibration_data)

# 4. 计算量化参数
scales, zero_points = compute_quantization_params(activation_stats)

# 5. 量化模型
quantized_model = quantize_model(model, scales, zero_points)
```

**QAT 流程**:
```python
# 1. 在训练中插入 FakeQuantize 节点
model_qat = prepare_qat_model(model_fp32)

# 2. Fine-tune 训练
for epoch in range(num_epochs):
    for batch in train_loader:
        # Forward: 模拟量化
        output = model_qat(batch)
        loss = criterion(output, labels)
        
        # Backward: 使用 STE (Straight-Through Estimator)
        loss.backward()
        optimizer.step()

# 3. 转换为 INT8 模型
quantized_model = convert_to_int8(model_qat)
```

**选择策略**:
```
使用 PTQ 当:
✓ 精度损失 < 1% 可接受
✓ 没有训练资源
✓ 快速验证部署可行性
✓ 模型对量化不敏感（如 ResNet）

使用 QAT 当:
✓ 精度要求严格（如医疗、自动驾驶）
✓ PTQ 精度损失 > 2%
✓ 有充足训练资源
✓ 模型对量化敏感（如 MobileNet, EfficientNet）
```

**PyTorch 实现**:
```python
# PTQ
import torch.quantization as quant

model_fp32 = load_model()
model_fp32.eval()

# 设置量化配置
model_fp32.qconfig = quant.get_default_qconfig('fbgemm')
model_prepared = quant.prepare(model_fp32)

# 校准
with torch.no_grad():
    for data in calibration_loader:
        model_prepared(data)

# 转换为 INT8
model_int8 = quant.convert(model_prepared)

# QAT
model_qat = quant.prepare_qat(model_fp32.train())
# ... 训练 ...
model_int8 = quant.convert(model_qat.eval())
```
</details>

---

#### 3. 如何选择量化校准数据？KL 散度校准原理
**考察点**: 量化校准方法

<details>
<summary>详细解答</summary>

**校准数据选择原则**:
1. **数量**: 100-1000 张图像（更多不一定更好）
2. **分布**: 覆盖典型场景，避免极端样本
3. **质量**: 真实数据 > 合成数据
4. **多样性**: 包含不同光照、角度、距离

**KL 散度校准（TensorRT 使用）**:

**原理**: 找到最佳阈值 T，使得量化前后的激活分布 KL 散度最小。

```
KL(P || Q) = Σ P(i) * log(P(i) / Q(i))

其中:
P: 原始 FP32 激活分布
Q: INT8 量化后的分布
```

**算法流程**:
```python
def calibrate_threshold_kl_divergence(activations):
    # 1. 统计激活值直方图
    hist, bin_edges = np.histogram(activations, bins=2048)
    
    # 2. 遍历可能的阈值
    best_threshold = None
    min_kl_div = float('inf')
    
    for i in range(128, 2048):  # 从 128 到 2048
        threshold = bin_edges[i]
        
        # 3. 量化分布
        p = hist[:i] / np.sum(hist[:i])  # 截断并归一化
        q = quantize_distribution(p, num_bins=128)
        
        # 4. 计算 KL 散度
        kl_div = kl_divergence(p, q)
        
        if kl_div < min_kl_div:
            min_kl_div = kl_div
            best_threshold = threshold
    
    return best_threshold

def quantize_distribution(dist, num_bins):
    # 将分布量化到 num_bins 个桶
    quantized = np.zeros(num_bins)
    bin_size = len(dist) // num_bins
    
    for i in range(num_bins):
        start = i * bin_size
        end = start + bin_size
        quantized[i] = np.sum(dist[start:end])
    
    return quantized / np.sum(quantized)

def kl_divergence(p, q):
    # 添加小值避免 log(0)
    p = np.clip(p, 1e-10, 1.0)
    q = np.clip(q, 1e-10, 1.0)
    return np.sum(p * np.log(p / q))
```

**TensorRT 校准器实现**:
```cpp
class Int8EntropyCalibrator : public nvinfer1::IInt8EntropyCalibrator2 {
private:
    std::vector<std::string> imageFiles;
    int batchSize;
    int inputSize;
    void* deviceInput;
    std::vector<char> calibrationCache;
    
public:
    Int8EntropyCalibrator(const std::vector<std::string>& images, int batch) 
        : imageFiles(images), batchSize(batch) {
        cudaMalloc(&deviceInput, batchSize * inputSize * sizeof(float));
    }
    
    int getBatchSize() const override {
        return batchSize;
    }
    
    bool getBatch(void* bindings[], const char* names[], int nbBindings) override {
        // 读取下一批图像到 deviceInput
        if (currentBatch >= imageFiles.size()) return false;
        
        // ... 预处理图像 ...
        bindings[0] = deviceInput;
        currentBatch += batchSize;
        return true;
    }
    
    const void* readCalibrationCache(size_t& length) override {
        // 读取已保存的校准缓存
        length = calibrationCache.size();
        return calibrationCache.data();
    }
    
    void writeCalibrationCache(const void* cache, size_t length) override {
        // 保存校准结果
        calibrationCache.assign((char*)cache, (char*)cache + length);
    }
};
```

**其他校准方法**:
1. **MinMax**: 使用 [min, max] 范围（最简单，精度较低）
2. **Percentile**: 使用 [p1, p99] 范围（去除异常值）
3. **MSE**: 最小化均方误差
4. **Entropy**: KL 散度（TensorRT 默认，效果好）
</details>

---

#### 4-15. 更多量化题目

4. **Per-channel 量化 vs Per-tensor 量化的权衡**
5. **混合精度量化策略（敏感层 FP16，其他 INT8）**
6. **量化误差累积问题及解决**
7. **BN 层量化如何处理**
8. **动态量化 vs 静态量化**
9. **对称量化 vs 非对称量化**
10. **量化 Concat/Add 等算子的挑战**
11. **如何量化 Transformer 模型**
12. **量化对模型精度的影响评估**
13. **INT4 量化可行性分析**
14. **权重共享与量化结合**
15. **量化模型的部署优化**

---

### 二、算子融合（10 题）

#### 16. Conv+BN+ReLU 融合的原理和实现
**考察点**: 算子融合

<details>
<summary>详细解答</summary>

**融合原理**:

BatchNorm 和 ReLU 可以融合到 Conv 层，减少内存访问和计算开销。

**数学推导**:

原始流程:
```
1. Conv:      Y = W * X + B
2. BatchNorm: Y' = γ * (Y - μ) / √(σ² + ε) + β
3. ReLU:      Out = max(0, Y')
```

融合后:
```
Y' = γ * (W*X + B - μ) / √(σ² + ε) + β
   = (γ / √(σ² + ε)) * W * X + (γ * (B - μ) / √(σ² + ε) + β)
   = W' * X + B'

其中:
W' = γ * W / √(σ² + ε)
B' = γ * (B - μ) / √(σ² + ε) + β

最终: Out = max(0, W' * X + B')
```

**实现代码**:
```python
def fuse_conv_bn_relu(conv, bn, relu):
    """
    融合 Conv + BN + ReLU
    
    Args:
        conv: Conv2d 层
        bn: BatchNorm2d 层
        relu: ReLU 层
    
    Returns:
        fused_conv: 融合后的 Conv 层
    """
    # 1. 提取参数
    conv_weight = conv.weight.data
    conv_bias = conv.bias.data if conv.bias is not None else torch.zeros(conv.out_channels)
    
    bn_weight = bn.weight.data
    bn_bias = bn.bias.data
    bn_mean = bn.running_mean
    bn_var = bn.running_var
    bn_eps = bn.eps
    
    # 2. 计算融合参数
    scale = bn_weight / torch.sqrt(bn_var + bn_eps)
    
    fused_weight = conv_weight * scale.view(-1, 1, 1, 1)
    fused_bias = (conv_bias - bn_mean) * scale + bn_bias
    
    # 3. 创建融合层
    fused_conv = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        bias=True
    )
    
    fused_conv.weight.data = fused_weight
    fused_conv.bias.data = fused_bias
    
    # 4. 添加 ReLU（作为激活函数）
    return nn.Sequential(fused_conv, nn.ReLU(inplace=True))
```

**TensorRT 自动融合**:
```python
# TensorRT 会自动识别并融合这些模式
model = nn.Sequential(
    nn.Conv2d(3, 64, 3, padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU(inplace=True)
)

# 转换为 TensorRT
# Conv+BN+ReLU 自动融合为单个 kernel
```

**性能收益**:
- **内存访问**: 减少 2 次读写（BN 和 ReLU 的中间结果）
- **计算量**: BN 计算在推理时零开销
- **延迟**: 减少 20-30%
- **带宽**: 节省 60% 内存带宽

**注意事项**:
1. 只在推理时融合（训练时需要独立的 BN 统计）
2. Conv 必须有 bias（或添加零 bias）
3. 确保 BN 处于 eval 模式（使用 running_mean/var）

**ONNX 图优化**:
```python
import onnx
from onnxoptimizer import optimize

model = onnx.load("model.onnx")
optimized_model = optimize(model, ['fuse_bn_into_conv'])
onnx.save(optimized_model, "model_optimized.onnx")
```
</details>

---

#### 17. 算子融合的收益分析和限制
**考察点**: 融合策略

<details>
<summary>详细解答</summary>

**常见融合模式**:

| 融合模式 | 收益 | 限制 |
|---------|-----|------|
| Conv+BN | 30% 延迟降低 | 仅推理时 |
| Conv+ReLU | 20% 延迟降低 | 输出被其他算子使用时不能融合 |
| Conv+Add | 15% 延迟降低 | Residual connection |
| GEMM+Bias+ReLU | 25% 延迟降低 | - |
| DepthwiseConv+BN+ReLU | 35% 延迟降低 | MobileNet 专用 |

**融合决策树**:
```
是否可以融合？
├─ 是否推理阶段？ → No: 不融合
├─ 中间结果是否被复用？ → Yes: 不融合
├─ 算子是否连续？ → No: 不融合
├─ 内存是否够用？ → No: 分块融合
└─ 是否有硬件支持？ → No: 考虑软件融合
```

**融合限制**:
1. **数据依赖**:
   ```python
   # 不能融合
   x = conv1(input)
   y = conv2(x)
   z = conv3(x)  # x 被多次使用
   ```

2. **内存限制**:
   ```python
   # 大 tensor 融合可能 OOM
   # 需要考虑临时缓冲区大小
   ```

3. **精度要求**:
   ```python
   # 某些融合可能引入精度损失
   # 如 FP16 累加的精度问题
   ```

**自动融合框架**:
```python
class FusionOptimizer:
    def __init__(self, model):
        self.model = model
        self.fusion_patterns = [
            ('Conv', 'BatchNorm', 'ReLU'),
            ('Conv', 'ReLU'),
            ('Linear', 'ReLU'),
            ('Conv', 'Add', 'ReLU'),  # ResNet
        ]
    
    def optimize(self):
        graph = build_graph(self.model)
        
        for pattern in self.fusion_patterns:
            matches = find_pattern(graph, pattern)
            for match in matches:
                if can_fuse(match):
                    fuse_nodes(graph, match)
        
        return build_model(graph)
    
    def can_fuse(self, nodes):
        # 检查融合条件
        if has_multiple_consumers(nodes[0]):
            return False
        if not memory_sufficient(nodes):
            return False
        return True
```

**性能测试**:
```python
import time
import torch

# 原始模型
model_original = nn.Sequential(
    nn.Conv2d(3, 64, 3, padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU()
)

# 融合模型
model_fused = fuse_conv_bn_relu(
    model_original[0],
    model_original[1],
    model_original[2]
)

# 性能测试
input_tensor = torch.randn(1, 3, 224, 224).cuda()

# Warmup
for _ in range(10):
    _ = model_original(input_tensor)

# 测试原始模型
start = time.time()
for _ in range(100):
    _ = model_original(input_tensor)
torch.cuda.synchronize()
time_original = (time.time() - start) / 100

# 测试融合模型
start = time.time()
for _ in range(100):
    _ = model_fused(input_tensor)
torch.cuda.synchronize()
time_fused = (time.time() - start) / 100

print(f"Speedup: {time_original / time_fused:.2f}x")
```
</details>

---

#### 18-25. 更多算子融合题目

18. **如何自动识别可融合的算子模式**
19. **Multi-head Attention 融合优化**
20. **LayerNorm 融合策略**
21. **Elementwise 算子融合**
22. **Concat 算子的融合优化**
23. **自定义融合规则的实现**
24. **融合对精度的影响**
25. **融合与量化的协同优化**

---

### 三、图优化（10 题）

#### 26. 常量折叠（Constant Folding）原理
**考察点**: 图优化技术

<details>
<summary>详细解答</summary>

**定义**: 在编译时计算常量表达式，减少运行时计算。

**示例**:
```python
# 优化前
y = x * 2 + 3 - 1  # 2, 3, 1 都是常量

# 优化后
y = x * 2 + 2      # 3 - 1 = 2 在编译时计算
```

**ONNX 图优化**:
```python
# 优化前的 ONNX 图
input -> Mul(2) -> Add(3) -> Sub(1) -> output

# 优化后
input -> Mul(2) -> Add(2) -> output  # Add(3) 和 Sub(1) 折叠
```

**实现**:
```python
class ConstantFolder:
    def __init__(self, graph):
        self.graph = graph
    
    def fold(self):
        changed = True
        while changed:
            changed = False
            for node in self.graph.nodes:
                if self.is_constant_node(node):
                    # 计算常量值
                    value = self.evaluate(node)
                    # 替换为 Constant 节点
                    self.replace_with_constant(node, value)
                    changed = True
    
    def is_constant_node(self, node):
        # 所有输入都是常量
        return all(self.is_constant(input) for input in node.inputs)
    
    def evaluate(self, node):
        # 执行节点计算
        if node.op_type == 'Add':
            return node.inputs[0].value + node.inputs[1].value
        elif node.op_type == 'Mul':
            return node.inputs[0].value * node.inputs[1].value
        # ... 其他算子
```

**应用场景**:
1. **预处理融合**: 均值减法、归一化
2. **Shape 计算**: Reshape/Transpose 参数
3. **权重计算**: BN 融合后的权重

**ONNX Optimizer**:
```python
from onnx import optimizer

# 启用常量折叠
optimized_model = optimizer.optimize(model, ['eliminate_identity', 'fuse_consecutive_transposes'])
```
</details>

---

#### 27-35. 更多图优化题目

27. **死代码消除（Dead Code Elimination）**
28. **公共子表达式消除（CSE）**
29. **算子替换与重写**
30. **Layout 优化（NCHW vs NHWC）**
31. **子图匹配与替换**
32. **数据流分析**
33. **循环展开优化**
34. **内存重用优化**
35. **计算图分区策略**

---

### 四、推理框架（10 题）

#### 36. TensorRT 的优化流程和关键技术
**考察点**: TensorRT 原理

<details>
<summary>详细解答</summary>

**TensorRT 优化流程**:
```
ONNX/TF/PyTorch Model
    ↓
1. Parser: 解析为 TensorRT 网络定义
    ↓
2. Builder: 构建优化引擎
    ├─ Layer & Tensor Fusion
    ├─ Precision Calibration (INT8/FP16)
    ├─ Kernel Auto-Tuning
    ├─ Dynamic Tensor Memory
    └─ Multi-Stream Execution
    ↓
3. Engine: 生成优化后的推理引擎
    ↓
4. Runtime: 执行推理
```

**关键技术**:

1. **Layer Fusion**:
```cpp
// 自动融合 Conv+BN+ReLU
// Vertical Fusion: 纵向融合（相同输入）
// Horizontal Fusion: 横向融合（相同类型）
```

2. **Precision Calibration**:
```cpp
builder->setInt8Mode(true);
builder->setInt8Calibrator(calibrator);
// 自动选择 FP32/FP16/INT8
```

3. **Kernel Auto-Tuning**:
```cpp
// 为每个 layer 选择最优 kernel
builder->setMaxWorkspaceSize(1 << 30);  // 1GB workspace
```

4. **Dynamic Shape**:
```cpp
// 支持动态 batch/resolution
builder->createOptimizationProfile();
profile->setDimensions("input", OptProfileSelector::kMIN, Dims4{1, 3, 224, 224});
profile->setDimensions("input", OptProfileSelector::kOPT, Dims4{8, 3, 224, 224});
profile->setDimensions("input", OptProfileSelector::kMAX, Dims4{16, 3, 224, 224});
```

**完整示例**:
```cpp
// 1. 创建 Builder
IBuilder* builder = createInferBuilder(logger);
INetworkDefinition* network = builder->createNetworkV2(
    1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH));

// 2. 解析 ONNX
IParser* parser = nvonnxparser::createParser(*network, logger);
parser->parseFromFile("model.onnx", ILogger::Severity::kWARNING);

// 3. 配置优化选项
IBuilderConfig* config = builder->createBuilderConfig();
config->setMaxWorkspaceSize(1 << 30);
config->setFlag(BuilderFlag::kFP16);  // 启用 FP16

// INT8 量化
if (use_int8) {
    config->setFlag(BuilderFlag::kINT8);
    config->setInt8Calibrator(calibrator);
}

// 4. 构建引擎
ICudaEngine* engine = builder->buildEngineWithConfig(*network, *config);

// 5. 序列化保存
IHostMemory* serialized = engine->serialize();
std::ofstream file("model.engine", std::ios::binary);
file.write((const char*)serialized->data(), serialized->size());

// 6. 推理
IExecutionContext* context = engine->createExecutionContext();
context->enqueue(batchSize, buffers, stream, nullptr);
```

**性能对比**:
| 框架 | FP32 | FP16 | INT8 |
|-----|------|------|------|
| PyTorch | 100ms | 55ms | - |
| ONNX Runtime | 80ms | 45ms | 35ms |
| **TensorRT** | **60ms** | **30ms** | **20ms** |

**优化建议**:
1. 使用 FP16/INT8 加速
2. 设置足够的 workspace
3. 使用 CUDA Graph 减少启动开销
4. 启用 DLA（Jetson 平台）
</details>

---

#### 37-45. 更多推理框架题目

37. **ONNX Runtime 的执行流程**
38. **MNN vs NCNN vs TNN 对比**
39. **推理框架的内存管理**
40. **动态 Shape 推理的挑战**
41. **多流并发推理**
42. **CUDA Graph 优化**
43. **Triton Inference Server 使用**
44. **推理框架的 Profiling 工具**
45. **跨平台推理部署（CPU/GPU/NPU）**

---

## 🎯 实战案例

### 案例 1: ResNet-50 量化部署

**需求**: 将 ResNet-50 从 FP32 优化到 INT8，精度损失 < 1%。

**方案**:
```python
# 1. 导出 ONNX
torch.onnx.export(model, dummy_input, "resnet50.onnx")

# 2. TensorRT 量化
import tensorrt as trt

builder = trt.Builder(logger)
network = builder.create_network()
parser = trt.OnnxParser(network, logger)
parser.parse_from_file("resnet50.onnx")

config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.INT8)
config.int8_calibrator = ImagenetCalibrator(calibration_data)

engine = builder.build_engine(network, config)

# 3. 验证精度
accuracy_fp32 = 76.13%
accuracy_int8 = 75.89%  # 损失 0.24%，满足要求
latency_speedup = 3.2x
```

---

## 📚 推荐资源

### 文档
- TensorRT Developer Guide
- ONNX Runtime Performance Tuning
- PyTorch Quantization Documentation

### 论文
- "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference" (Google, 2018)
- "Mixed Precision Training" (NVIDIA, 2018)

---

**下一模块**: [模块 4: AI 编译器技术](./module_4_ai_compiler.md)
