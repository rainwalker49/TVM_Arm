# 模块2：深度学习模型与框架

## 一、PyTorch/TensorFlow 框架原理

### 1. PyTorch 的自动微分机制是如何实现的？

**答案：**

PyTorch 使用动态计算图（Dynamic Computational Graph）和反向传播实现自动微分：

**核心概念：**
- **Tensor**: 带有 `requires_grad=True` 的张量会记录操作历史
- **Function**: 每个操作对应一个 `Function` 对象，保存前向和反向传播函数
- **计算图**: 动态构建，每次前向传播都会创建新的计算图

**实现原理：**

```python
import torch

# 1. 前向传播 - 构建计算图
x = torch.tensor([2.0], requires_grad=True)
y = torch.tensor([3.0], requires_grad=True)

z = x * y + x**2  # z = xy + x²
# 计算图: z -> AddBackward -> (MulBackward, PowBackward) -> x, y

# 2. 反向传播 - 链式法则计算梯度
z.backward()  # dz/dz = 1

print(f"x.grad = {x.grad}")  # dz/dx = y + 2x = 3 + 2*2 = 7
print(f"y.grad = {y.grad}")  # dz/dy = x = 2
```

**自定义反向传播：**

```python
class MyReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return input.clamp(min=0)
    
    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input[input < 0] = 0
        return grad_input

# 使用自定义函数
x = torch.randn(5, requires_grad=True)
y = MyReLU.apply(x)
y.sum().backward()
```

**关键机制：**
1. **grad_fn**: 每个 Tensor 记录创建它的函数
2. **ctx**: 上下文对象保存前向传播的中间结果
3. **链式法则**: `∂L/∂x = ∂L/∂y · ∂y/∂x`

---

### 2. PyTorch 和 TensorFlow 的计算图有什么区别？

**答案：**

| 特性 | PyTorch | TensorFlow 1.x | TensorFlow 2.x |
|------|---------|----------------|----------------|
| **图构建** | 动态图（Define-by-Run） | 静态图（Define-and-Run） | 默认动态图 |
| **调试** | 容易（Python调试器） | 困难（需要Session） | 容易 |
| **性能** | 较低（解释执行） | 高（编译优化） | 兼顾两者 |
| **部署** | TorchScript 转静态图 | 原生支持 | SavedModel |
| **灵活性** | 高（动态控制流） | 低 | 高 |

**PyTorch 动态图示例：**

```python
import torch

def dynamic_network(x, use_dropout=True):
    x = torch.relu(x)
    if use_dropout:  # 动态控制流
        x = torch.dropout(x, p=0.5, train=True)
    return x

# 每次调用可以有不同的计算图
x = torch.randn(10, 20)
y1 = dynamic_network(x, use_dropout=True)
y2 = dynamic_network(x, use_dropout=False)
```

**TensorFlow 2.x 动态图（Eager Execution）：**

```python
import tensorflow as tf

@tf.function  # 转换为静态图以提升性能
def optimized_fn(x):
    return tf.nn.relu(x)

x = tf.constant([1.0, -2.0, 3.0])
y = optimized_fn(x)
```

**TorchScript 转静态图：**

```python
import torch

class MyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(10, 5)
    
    def forward(self, x):
        return torch.relu(self.fc(x))

model = MyModel()
scripted_model = torch.jit.script(model)  # 转为静态图
scripted_model.save("model.pt")
```

---

### 3. 介绍 PyTorch 的分布式训练机制（DDP、FSDP）

**答案：**

**1. DistributedDataParallel (DDP):**

- **原理**: 数据并行，每个 GPU 持有完整模型，处理不同数据
- **通信**: AllReduce 同步梯度
- **适用**: 模型能放入单 GPU，数据量大

```python
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# 初始化进程组
dist.init_process_group(backend='nccl', init_method='env://')
local_rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local_rank)

# 创建模型并封装为 DDP
model = MyModel().cuda(local_rank)
model = DDP(model, device_ids=[local_rank])

# 训练循环
for data, target in train_loader:
    data, target = data.cuda(local_rank), target.cuda(local_rank)
    optimizer.zero_grad()
    output = model(data)
    loss = criterion(output, target)
    loss.backward()  # 自动同步梯度
    optimizer.step()
```

**2. FullyShardedDataParallel (FSDP):**

- **原理**: 模型分片，每个 GPU 只持有部分参数和优化器状态
- **通信**: AllGather 前向传播，ReduceScatter 反向传播
- **适用**: 大模型（如 GPT、LLaMA）

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

# 自动分片策略
auto_wrap_policy = size_based_auto_wrap_policy(
    min_num_params=1e8  # 超过 100M 参数的层会被分片
)

model = FSDP(
    model,
    auto_wrap_policy=auto_wrap_policy,
    mixed_precision=torch.distributed.fsdp.MixedPrecision(
        param_dtype=torch.float16,
        reduce_dtype=torch.float16,
        buffer_dtype=torch.float32,
    )
)
```

**对比：**

| 特性 | DDP | FSDP |
|------|-----|------|
| 内存占用 | 每个 GPU 存完整模型 | 模型分片，显存节省 |
| 通信量 | AllReduce 梯度 | AllGather + ReduceScatter |
| 适用场景 | 中小模型 | 大模型（>10B） |
| 实现复杂度 | 简单 | 复杂 |

---

## 二、卷积神经网络（CNN）

### 4. 详细解释卷积操作的计算过程

**答案：**

**1. 标准卷积（Standard Convolution）：**

```
输入: H×W×C_in
卷积核: K×K×C_in×C_out
输出: H'×W'×C_out

其中: H' = (H + 2P - K) / S + 1
     W' = (W + 2P - K) / S + 1
```

**计算过程：**

```python
import torch
import torch.nn.functional as F

# 输入: [Batch, Channels, Height, Width]
x = torch.randn(1, 3, 224, 224)  # RGB 图像
weight = torch.randn(64, 3, 3, 3)  # 64 个 3×3 卷积核
bias = torch.randn(64)

# 卷积计算
output = F.conv2d(x, weight, bias, stride=1, padding=1)
print(output.shape)  # [1, 64, 224, 224]

# 手动实现卷积（理解计算过程）
def manual_conv2d(input, kernel):
    B, C_in, H, W = input.shape
    C_out, _, K, _ = kernel.shape
    H_out = H - K + 1
    W_out = W - K + 1
    
    output = torch.zeros(B, C_out, H_out, W_out)
    
    for b in range(B):
        for c_out in range(C_out):
            for h in range(H_out):
                for w in range(W_out):
                    # 提取感受野
                    patch = input[b, :, h:h+K, w:w+K]
                    # 点积求和
                    output[b, c_out, h, w] = torch.sum(patch * kernel[c_out])
    
    return output
```

**2. 深度可分离卷积（Depthwise Separable Convolution）：**

分为 Depthwise + Pointwise 两步：

```python
# Depthwise: 每个通道独立卷积
depthwise = torch.nn.Conv2d(
    in_channels=3, 
    out_channels=3,  # out = in
    kernel_size=3, 
    groups=3  # 关键参数
)

# Pointwise: 1×1 卷积混合通道
pointwise = torch.nn.Conv2d(
    in_channels=3, 
    out_channels=64, 
    kernel_size=1
)

# 计算量对比
# 标准卷积: K×K×C_in×C_out×H×W = 3×3×3×64×224×224 ≈ 87M
# 深度可分离: (K×K×C_in + C_in×C_out)×H×W = (3×3×3 + 3×64)×224×224 ≈ 10M
# 压缩比: 8.7×
```

---

### 5. ResNet 的残差连接为什么有效？

**答案：**

**核心原理：**

ResNet 通过残差连接（Skip Connection）解决了深度网络的**退化问题**（degradation problem）：

```python
# 残差块
class ResidualBlock(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = torch.nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = torch.nn.BatchNorm2d(channels)
        self.bn2 = torch.nn.BatchNorm2d(channels)
    
    def forward(self, x):
        identity = x  # 保存输入
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = torch.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity  # 残差连接: F(x) + x
        out = torch.relu(out)
        
        return out
```

**为什么有效？**

1. **缓解梯度消失：**

反向传播时梯度可以直接通过 skip connection 传递：

```
∂L/∂x = ∂L/∂y · (∂F(x)/∂x + 1)
```

即使 `∂F(x)/∂x` 很小，梯度仍能通过 `+1` 项传递。

2. **更容易优化：**

网络学习的是**残差** `F(x) = H(x) - x`，而不是直接学习 `H(x)`。当 `H(x) ≈ x` 时（恒等映射），只需让 `F(x) → 0`，比学习恒等映射更容易。

3. **模型集成视角：**

ResNet 可以看作多个浅层网络的集成：

```
y = x + F₁(x) + F₂(F₁(x)) + F₃(F₂(F₁(x))) + ...
```

**实验证据：**

- ResNet-34 比 Plain-34 准确率高 2.8%
- ResNet-152 可以训练到 152 层而不退化
- 残差连接使网络更深时性能持续提升

---

### 6. 介绍不同的卷积变体及其应用场景

**答案：**

**1. 空洞卷积（Dilated/Atrous Convolution）：**

```python
# 扩大感受野，不增加参数
dilated_conv = torch.nn.Conv2d(64, 64, kernel_size=3, dilation=2)

# dilation=2 时，3×3 卷积的感受野 = 5×5
# 适用: 语义分割（DeepLab）、音频生成（WaveNet）
```

**2. 分组卷积（Group Convolution）：**

```python
# 减少计算量，增加模型宽度
group_conv = torch.nn.Conv2d(64, 128, kernel_size=3, groups=4)

# 参数量: (64/4) × 128 × 3 × 3 = 18K (vs 标准卷积 73K)
# 适用: MobileNet, ShuffleNet, ResNeXt
```

**3. 可变形卷积（Deformable Convolution）：**

```python
from torchvision.ops import DeformConv2d

# 卷积核采样位置可学习
deform_conv = DeformConv2d(64, 64, kernel_size=3, padding=1)

# 适用: 目标检测（Deformable DETR）、姿态估计
```

**4. 深度卷积（Depthwise Convolution）：**

```python
# 每个通道独立卷积
depthwise = torch.nn.Conv2d(64, 64, kernel_size=3, groups=64)

# 计算量: 64 × 3 × 3 × H × W (vs 标准卷积 64 × 64 × 3 × 3 × H × W)
# 适用: 轻量级网络（MobileNet）
```

**应用场景对比：**

| 卷积类型 | 优势 | 缺点 | 典型应用 |
|----------|------|------|----------|
| 标准卷积 | 通用、效果好 | 计算量大 | ResNet, VGG |
| 深度可分离 | 参数少、速度快 | 表达能力弱 | MobileNet |
| 空洞卷积 | 感受野大 | 网格效应 | DeepLab, WaveNet |
| 分组卷积 | 参数效率高 | 通道间交互少 | ResNeXt |
| 可变形卷积 | 几何自适应 | 计算开销大 | DCN, DETR |

---

## 三、Transformer 架构

### 7. 详细解释 Multi-Head Attention 的计算过程

**答案：**

**1. Self-Attention 公式：**

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

**2. Multi-Head Attention 原理：**

```python
import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度
        
        # 线性投影
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # 1. 线性投影并分割为多头
        # [batch, seq_len, d_model] -> [batch, num_heads, seq_len, d_k]
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 2. 计算 Scaled Dot-Product Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention = torch.softmax(scores, dim=-1)
        context = torch.matmul(attention, V)
        
        # 3. 拼接多头并输出投影
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(context)
        
        return output, attention
```

**3. 计算复杂度分析：**

- **时间复杂度**: O(n² · d)，其中 n 是序列长度，d 是模型维度
- **空间复杂度**: O(n²)（存储 attention map）

**4. 为什么需要多头？**

- 不同的头可以关注不同的特征子空间
- 类似于 CNN 的多个卷积核

**示例：**

```python
# 使用示例
mha = MultiHeadAttention(d_model=512, num_heads=8)
x = torch.randn(32, 100, 512)  # [batch, seq_len, d_model]
output, attn = mha(x, x, x)

print(output.shape)  # [32, 100, 512]
print(attn.shape)    # [32, 8, 100, 100]
```

---

### 8. Transformer 相比 RNN/LSTM 有什么优势？

**答案：**

| 特性 | RNN/LSTM | Transformer |
|------|----------|-------------|
| **并行化** | 串行计算，无法并行 | 全并行，训练快 10× |
| **长程依赖** | 梯度消失/爆炸 | 直接建模，无距离衰减 |
| **计算复杂度** | O(n·d²) | O(n²·d) |
| **内存占用** | O(n·d) | O(n²) |
| **位置信息** | 隐式编码 | 需要位置编码 |

**1. 并行化优势：**

```python
# RNN: 必须串行计算
h_1 = rnn_cell(x_1, h_0)
h_2 = rnn_cell(x_2, h_1)  # 依赖 h_1
h_3 = rnn_cell(x_3, h_2)  # 依赖 h_2

# Transformer: 全并行
Q, K, V = x @ W_q, x @ W_k, x @ W_v  # 一次性计算所有位置
attention = softmax(Q @ K.T / sqrt(d)) @ V
```

**2. 长程依赖：**

```python
# LSTM: 信息经过多个门控，长距离传递会衰减
# 100 步后的梯度 ≈ (0.95)^100 ≈ 0.006

# Transformer: 任意两个位置直接交互
# attention_score[i, j] 直接计算第 i 和第 j 个词的相关性
```

**3. 位置编码：**

```python
# Transformer 需要显式添加位置信息
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * 
                             -(math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(1)]
```

**4. 实际应用对比：**

- **机器翻译**: Transformer (BLEU 28.4) vs LSTM (BLEU 24.6)
- **训练时间**: Transformer 3.5 天 vs LSTM 12 天 (相同硬件)
- **长序列**: Transformer 可处理 10K tokens，LSTM 通常 <1K

---

### 9. Flash Attention 是如何优化 Attention 计算的？

**答案：**

**问题背景：**

标准 Attention 的 GPU 显存瓶颈：

```python
# 标准实现
Q, K, V = x @ W_q, x @ W_k, x @ W_v  # [N, d]
S = Q @ K.T / sqrt(d)  # [N, N] - 显存占用 O(N²)
P = softmax(S)  # [N, N] - 需要保存用于反向传播
O = P @ V  # [N, d]

# 问题: 需要存储 N×N 的矩阵，序列长度 N=4096 时需要 64MB
```

**Flash Attention 优化策略：**

1. **分块计算（Tiling）：**

将 Q, K, V 分成小块，只在 SRAM 中计算：

```python
# 伪代码
def flash_attention(Q, K, V, block_size=64):
    N, d = Q.shape
    O = torch.zeros_like(Q)
    l = torch.zeros(N)  # 用于 online softmax
    m = torch.full((N,), -float('inf'))  # 最大值
    
    # 分块遍历
    for i in range(0, N, block_size):
        Q_block = Q[i:i+block_size]  # 加载到 SRAM
        
        for j in range(0, N, block_size):
            K_block = K[j:j+block_size]
            V_block = V[j:j+block_size]
            
            # 在 SRAM 中计算 attention
            S_block = Q_block @ K_block.T / sqrt(d)
            
            # Online softmax 更新
            m_new = torch.max(m[i:i+block_size], S_block.max(dim=1))
            l_new = l[i:i+block_size] * torch.exp(m[i:i+block_size] - m_new) + \
                    torch.sum(torch.exp(S_block - m_new.unsqueeze(1)), dim=1)
            
            # 更新输出
            O[i:i+block_size] = O[i:i+block_size] * ... + \
                                torch.exp(S_block - m_new.unsqueeze(1)) @ V_block
            
            m[i:i+block_size] = m_new
            l[i:i+block_size] = l_new
    
    return O / l.unsqueeze(1)
```

2. **减少 HBM 访问：**

- 标准 Attention: 9N² + 4Nd HBM 访问
- Flash Attention: 4N² + 6Nd HBM 访问（减少 50%）

3. **Recomputation（重计算）：**

反向传播时不保存 attention map，而是重新计算：

```
空间: O(N²) -> O(N)
时间: 增加 <20%（重计算开销小于 IO 节省）
```

**性能提升：**

| 序列长度 | 标准 Attention | Flash Attention | 加速比 |
|----------|----------------|-----------------|--------|
| 512 | 0.5 ms | 0.3 ms | 1.7× |
| 2048 | 8.2 ms | 2.1 ms | 3.9× |
| 4096 | 32.5 ms | 6.8 ms | 4.8× |

**PyTorch 使用：**

```python
import torch
from torch.nn.functional import scaled_dot_product_attention

# PyTorch 2.0+ 内置 Flash Attention
q = torch.randn(32, 8, 1024, 64, device='cuda')  # [B, H, N, d]
k = torch.randn(32, 8, 1024, 64, device='cuda')
v = torch.randn(32, 8, 1024, 64, device='cuda')

# 自动使用 Flash Attention（如果硬件支持）
output = scaled_dot_product_attention(q, k, v)
```

---

## 四、自动驾驶感知模型

### 10. YOLO 系列目标检测算法的演进

**答案：**

**1. YOLOv1 (2015):**

- **核心思想**: 将检测问题转为回归问题，直接预测 bbox 和类别
- **网络结构**: 单阶段，7×7 网格，每个网格预测 2 个 bbox
- **损失函数**: 

$$
L = \lambda_{coord}\sum_{i=0}^{S^2}\sum_{j=0}^{B}\mathbb{1}_{ij}^{obj}[(x_i-\hat{x}_i)^2 + (y_i-\hat{y}_i)^2] + \lambda_{coord}\sum_{i=0}^{S^2}\sum_{j=0}^{B}\mathbb{1}_{ij}^{obj}[(\sqrt{w_i}-\sqrt{\hat{w}_i})^2 + (\sqrt{h_i}-\sqrt{\hat{h}_i})^2] + ...
$$

**2. YOLOv3 (2018):**

- **多尺度预测**: 3 个尺度（13×13, 26×26, 52×52）
- **残差网络**: Darknet-53 骨干网络
- **Anchor 机制**: K-means 聚类生成 9 个 anchor

```python
class YOLOv3(nn.Module):
    def __init__(self, num_classes=80):
        super().__init__()
        self.backbone = Darknet53()
        
        # 3 个检测头
        self.head_1 = DetectionHead(1024, num_classes)  # 13×13
        self.head_2 = DetectionHead(512, num_classes)   # 26×26
        self.head_3 = DetectionHead(256, num_classes)   # 52×52
    
    def forward(self, x):
        # 特征金字塔
        c3, c4, c5 = self.backbone(x)
        
        # 多尺度预测
        pred_1 = self.head_1(c5)  # 大目标
        pred_2 = self.head_2(c4)  # 中目标
        pred_3 = self.head_3(c3)  # 小目标
        
        return pred_1, pred_2, pred_3
```

**3. YOLOv5 (2020):**

- **自适应 Anchor**: 训练时自动调整 anchor
- **Mosaic 数据增强**: 4 张图拼接
- **CSPDarknet**: 降低计算量

**4. YOLOv8 (2023):**

- **Anchor-Free**: 无需手动设计 anchor
- **解耦检测头**: 分类和定位分离
- **损失函数**: VFL + DFL + CIoU

```python
# YOLOv8 检测头
class DetectionHead(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # 解耦头
        self.cls_conv = nn.Sequential(...)  # 分类分支
        self.reg_conv = nn.Sequential(...)  # 回归分支
    
    def forward(self, x):
        cls_output = self.cls_conv(x)
        reg_output = self.reg_conv(x)
        return cls_output, reg_output
```

**性能对比（COCO数据集）：**

| 模型 | mAP | FPS | 参数量 |
|------|-----|-----|--------|
| YOLOv3 | 55.3% | 20 | 62M |
| YOLOv5s | 56.8% | 140 | 7.2M |
| YOLOv8n | 52.3% | 163 | 3.2M |
| YOLOv8x | 69.4% | 27 | 68.2M |

---

### 11. BEV（Bird's Eye View）感知的原理和实现

**答案：**

**核心思想：**

将多视角相机图像转换到鸟瞰视角，统一表征 3D 空间：

```
前视相机 → \
左视相机  →  → BEV 特征（200×200×C） → 3D 检测/分割
右视相机 → /
```

**1. LSS (Lift-Splat-Shoot):**

```python
class LiftSplatShoot(nn.Module):
    def __init__(self):
        super().__init__()
        self.depth_net = DepthNet()  # 预测深度分布
        self.bev_encoder = BEVEncoder()
    
    def forward(self, images, camera_params):
        B, N, C, H, W = images.shape  # N=6 个相机
        
        # 1. Lift: 图像特征 → 3D 点云
        depth_dist = self.depth_net(images)  # [B, N, D, H, W]
        img_feats = self.extract_features(images)  # [B, N, C, H, W]
        
        # 将每个像素"提升"到 3D 空间
        points_3d = self.get_geometry(camera_params, depth_dist)
        
        # 2. Splat: 3D 点云 → BEV 网格
        bev_feats = self.splat_to_bev(points_3d, img_feats)  # [B, C, H_bev, W_bev]
        
        # 3. Shoot: BEV 编码器
        output = self.bev_encoder(bev_feats)
        
        return output
    
    def get_geometry(self, camera_params, depth_dist):
        # 相机坐标 → 世界坐标
        K, R, T = camera_params  # 内参、旋转、平移
        
        # 生成像素坐标网格
        grid = self.create_frustum(depth_dist)
        
        # 投影到 3D
        points_cam = K_inv @ grid
        points_world = R @ points_cam + T
        
        return points_world
```

**2. BEVFormer (Transformer-based):**

```python
class BEVFormer(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial_cross_attn = SpatialCrossAttention()
        self.temporal_self_attn = TemporalSelfAttention()
    
    def forward(self, img_feats, bev_queries, prev_bev=None):
        # BEV queries: 可学习的位置查询 [H_bev×W_bev, C]
        
        # 1. 空间交叉注意力: BEV queries 从图像特征中采样
        bev_feats = self.spatial_cross_attn(
            query=bev_queries,
            key=img_feats,
            value=img_feats,
            reference_points=self.get_reference_points()
        )
        
        # 2. 时序自注意力: 融合历史帧
        if prev_bev is not None:
            bev_feats = self.temporal_self_attn(
                query=bev_feats,
                key=torch.cat([bev_feats, prev_bev], dim=1),
                value=torch.cat([bev_feats, prev_bev], dim=1)
            )
        
        return bev_feats
```

**3. 空间交叉注意力（关键创新）：**

```python
def spatial_cross_attention(bev_query, img_feats, camera_params):
    # bev_query: [H_bev×W_bev, C]
    # img_feats: [N_cam, H_img, W_img, C]
    
    # 1. 为每个 BEV query 生成 3D 参考点
    ref_3d = bev_to_3d(bev_query)  # [H_bev×W_bev, N_points, 3]
    
    # 2. 将 3D 点投影到各个相机平面
    ref_2d = project_to_cameras(ref_3d, camera_params)  # [H_bev×W_bev, N_cam, N_points, 2]
    
    # 3. 从图像特征中采样
    sampled_feats = grid_sample(img_feats, ref_2d)  # [H_bev×W_bev, N_cam, N_points, C]
    
    # 4. 加权聚合
    attn_weights = compute_attention(bev_query, sampled_feats)
    output = weighted_sum(sampled_feats, attn_weights)
    
    return output
```

**应用场景：**

- **3D 目标检测**: 检测车辆、行人、障碍物
- **车道线检测**: BEV 空间下车道线更直观
- **占用栅格预测**: 预测哪些 BEV 网格被占用
- **轨迹预测**: 统一坐标系下预测多智能体轨迹

---

### 12. 多传感器融合（摄像头 + LiDAR）的方法

**答案：**

**融合方式分类：**

1. **Early Fusion（早期融合）**: 在特征提取前融合原始数据
2. **Deep Fusion（深度融合）**: 在中间层特征融合
3. **Late Fusion（后期融合）**: 在检测结果层面融合

**1. PointPainting（深度融合）：**

将语义分割结果"涂"到点云上：

```python
class PointPainting:
    def __init__(self):
        self.seg_net = SemanticSegmentation()  # 图像分割网络
        self.lidar_det = PointPillars()        # 点云检测网络
    
    def forward(self, image, lidar_points, calib):
        # 1. 图像语义分割
        seg_map = self.seg_net(image)  # [H, W, num_classes]
        
        # 2. 将点云投影到图像平面
        points_2d = project_lidar_to_image(lidar_points, calib)
        
        # 3. 为每个点云点附加语义信息
        semantic_scores = grid_sample(seg_map, points_2d)
        painted_points = torch.cat([lidar_points, semantic_scores], dim=-1)
        # 原始: [N, 4] (x,y,z,intensity)
        # 涂色后: [N, 4+num_classes]
        
        # 4. 点云检测
        detections = self.lidar_det(painted_points)
        
        return detections
```

**2. BEVFusion（BEV 空间融合）：**

在统一的 BEV 空间融合多模态特征：

```python
class BEVFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.camera_encoder = CameraEncoder()
        self.lidar_encoder = LiDAREncoder()
        self.fusion_layer = ConvBNReLU(C_cam + C_lidar, C_fused)
        self.detection_head = DetectionHead()
    
    def forward(self, images, lidar_points, calib):
        # 1. 相机 BEV 特征
        bev_cam = self.camera_encoder(images, calib)  # [B, C_cam, H_bev, W_bev]
        
        # 2. LiDAR BEV 特征
        bev_lidar = self.lidar_encoder(lidar_points)  # [B, C_lidar, H_bev, W_bev]
        
        # 3. 特征融合（简单拼接或复杂注意力）
        bev_fused = self.fusion_layer(torch.cat([bev_cam, bev_lidar], dim=1))
        
        # 4. 检测头
        detections = self.detection_head(bev_fused)
        
        return detections
```

**3. TransFusion（Transformer 融合）：**

使用 Transformer 跨模态交互：

```python
class TransFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_generator = QueryGenerator()
        self.cross_modal_attn = nn.MultiheadAttention(embed_dim=256, num_heads=8)
    
    def forward(self, img_feats, lidar_feats):
        # 1. 从 LiDAR 生成目标查询
        queries = self.query_generator(lidar_feats)  # [N_query, C]
        
        # 2. 跨模态注意力: queries 从图像特征中提取信息
        refined_queries, attn = self.cross_modal_attn(
            query=queries,
            key=img_feats,
            value=img_feats
        )
        
        # 3. 解码为检测结果
        boxes = self.bbox_decoder(refined_queries)
        
        return boxes
```

**性能对比（nuScenes 数据集）：**

| 方法 | 输入 | mAP | NDS |
|------|------|-----|-----|
| PointPillars | LiDAR | 58.3% | 64.5% |
| BEVDet | Camera | 45.7% | 50.3% |
| PointPainting | LiDAR+Cam | 62.1% | 68.2% |
| BEVFusion | LiDAR+Cam | 68.5% | 71.4% |

**优势分析：**

- **互补性**: 相机提供丰富语义，LiDAR 提供精确深度
- **鲁棒性**: 单一传感器失效时系统仍可工作
- **远近结合**: 相机适合远距离，LiDAR 适合近距离

---

## 五、模型训练技巧

### 13. 学习率调度策略有哪些？

**答案：**

**1. StepLR（阶梯衰减）：**

```python
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, 
    step_size=30,  # 每 30 个 epoch
    gamma=0.1      # 学习率 × 0.1
)

# 学习率变化: 0.1 → 0.01 (epoch 30) → 0.001 (epoch 60)
```

**2. CosineAnnealingLR（余弦退火）：**

$$
\eta_t = \eta_{min} + \frac{1}{2}(\eta_{max} - \eta_{min})(1 + \cos(\frac{T_{cur}}{T_{max}}\pi))
$$

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=100,      # 周期
    eta_min=1e-6    # 最小学习率
)

# 平滑下降，避免突变
```

**3. WarmupCosine（预热 + 余弦）：**

```python
def get_lr(epoch, warmup_epochs=5, total_epochs=100, base_lr=0.1):
    if epoch < warmup_epochs:
        # 线性预热
        return base_lr * (epoch + 1) / warmup_epochs
    else:
        # 余弦退火
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return 0.5 * base_lr * (1 + math.cos(math.pi * progress))

# 常用于 Transformer 训练
```

**4. OneCycleLR（超收敛）：**

```python
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=0.1,
    total_steps=len(train_loader) * epochs,
    pct_start=0.3,  # 前 30% 步数用于上升
    anneal_strategy='cos'
)

# 学习率先升后降，能快速收敛
```

**5. ReduceLROnPlateau（自适应）：**

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,     # 衰减因子
    patience=10,    # 容忍 10 个 epoch 不降
    verbose=True
)

# 训练循环
for epoch in range(epochs):
    train_loss = train(...)
    val_loss = validate(...)
    scheduler.step(val_loss)  # 根据验证集 loss 调整
```

**对比：**

| 策略 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| StepLR | 简单稳定 | 突变可能影响收敛 | 分类任务 |
| CosineAnnealing | 平滑下降 | 需设置周期 | 大部分任务 |
| WarmupCosine | 避免初期发散 | 超参数多 | Transformer |
| OneCycleLR | 快速收敛 | 需精确步数 | 有限时间训练 |
| ReduceLROnPlateau | 自适应 | 可能过早衰减 | 不确定的任务 |

---

### 14. 批归一化（Batch Normalization）的原理和注意事项

**答案：**

**1. 原理：**

对每个 mini-batch 进行归一化：

$$
\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}
$$

$$
y = \gamma \hat{x} + \beta
$$

其中 $\gamma, \beta$ 是可学习参数。

**2. 实现：**

```python
class BatchNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        
        # 可学习参数
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        
        # 移动平均（用于推理）
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
    
    def forward(self, x):
        # x: [B, C, H, W]
        if self.training:
            # 训练模式: 使用 batch 统计量
            mean = x.mean(dim=(0, 2, 3), keepdim=True)
            var = x.var(dim=(0, 2, 3), keepdim=True, unbiased=False)
            
            # 更新移动平均
            self.running_mean = (1 - self.momentum) * self.running_mean + \
                                self.momentum * mean.squeeze()
            self.running_var = (1 - self.momentum) * self.running_var + \
                               self.momentum * var.squeeze()
        else:
            # 推理模式: 使用移动平均
            mean = self.running_mean.view(1, -1, 1, 1)
            var = self.running_var.view(1, -1, 1, 1)
        
        # 归一化
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        
        # 缩放和平移
        out = self.gamma.view(1, -1, 1, 1) * x_norm + self.beta.view(1, -1, 1, 1)
        
        return out
```

**3. 注意事项：**

**问题 1: 小 Batch Size**

```python
# batch_size=2 时，统计量不准确
# 解决: 使用 Group Normalization 或 Layer Normalization

class GroupNorm(nn.Module):
    def __init__(self, num_groups, num_channels):
        super().__init__()
        self.num_groups = num_groups
        self.gn = nn.GroupNorm(num_groups, num_channels)
    
    def forward(self, x):
        return self.gn(x)  # 在通道维度分组归一化
```

**问题 2: 训练/推理不一致**

```python
# 常见错误: 忘记设置 eval 模式
model.eval()  # 必须！否则使用 batch 统计量而非移动平均
with torch.no_grad():
    output = model(input)
```

**问题 3: 分布式训练**

```python
# 使用 SyncBatchNorm 同步多卡统计量
model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
model = nn.parallel.DistributedDataParallel(model)
```

**4. 归一化方法对比：**

| 方法 | 归一化维度 | 适用场景 | 优点 | 缺点 |
|------|-----------|----------|------|------|
| Batch Norm | [B, H, W] | CNN, 大 batch | 加速收敛 | 依赖 batch size |
| Layer Norm | [C, H, W] | Transformer | 不受 batch 影响 | 可能欠拟合 |
| Instance Norm | [H, W] | 风格迁移 | 独立样本 | 损失批次信息 |
| Group Norm | [C//G, H, W] | 小 batch 任务 | 折中方案 | 需调整组数 |

---

## 六、学习资源

### 推荐书籍：
1. 《动手学深度学习》（李沐）- PyTorch/TensorFlow 实战
2. 《Deep Learning》（Goodfellow）- 理论基础
3. 《Hands-On Machine Learning》- 工程实践

### 在线课程：
1. Stanford CS231n - 计算机视觉
2. Stanford CS224n - NLP 与 Transformer
3. Fast.ai - 实用深度学习

### 论文阅读：
1. ResNet, Transformer, YOLO, BEVFormer 原论文
2. 关注 CVPR/ICCV/NeurIPS 最新工作

### 代码实践：
1. PyTorch 官方教程
2. Hugging Face Transformers 库
3. MMDetection 目标检测框架
4. 复现经典模型（从 LeNet 到 YOLO）

---

**下一步**: 继续学习模块 4（AI 编译器技术）和模块 5（硬件架构与优化）。
