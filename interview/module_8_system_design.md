# 模块8：系统设计与项目经验

## 一、系统设计题

### 1. 设计一个通用的模型推理服务

**答案：**

**系统架构：**

```
Client (HTTP/gRPC)
    ↓
API Gateway (负载均衡)
    ↓
┌─────────────────────────────┐
│   Model Serving Framework   │
│  ┌─────────┬────────┬─────┐ │
│  │ Model   │ Model  │ ... │ │
│  │ Manager │ Cache  │     │ │
│  └─────────┴────────┴─────┘ │
│  ┌─────────────────────────┐│
│  │   Inference Engine      ││
│  │  ┌──────┬──────┬──────┐││
│  │  │GPU 0 │GPU 1 │GPU N │││
│  │  └──────┴──────┴──────┘││
│  └─────────────────────────┘│
└─────────────────────────────┘
    ↓
Monitoring & Logging
```

**核心组件设计：**

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import asyncio
from typing import Dict, List
import numpy as np

class InferenceRequest(BaseModel):
    model_name: str
    inputs: List[List[float]]
    batch_size: int = 1

class InferenceResponse(BaseModel):
    outputs: List[List[float]]
    latency_ms: float
    model_version: str

class ModelManager:
    """模型管理器"""
    def __init__(self):
        self.models: Dict[str, torch.nn.Module] = {}
        self.model_configs: Dict[str, dict] = {}
        self.device_map: Dict[str, str] = {}  # 模型到设备的映射
    
    def load_model(self, model_name: str, model_path: str, device: str = "cuda:0"):
        """加载模型"""
        # 检查是否已加载
        if model_name in self.models:
            print(f"模型 {model_name} 已加载")
            return
        
        # 加载模型
        model = torch.jit.load(model_path)
        model.eval()
        model.to(device)
        
        # 预热
        dummy_input = torch.randn(1, 3, 224, 224).to(device)
        for _ in range(10):
            with torch.no_grad():
                _ = model(dummy_input)
        
        self.models[model_name] = model
        self.device_map[model_name] = device
        self.model_configs[model_name] = {
            'path': model_path,
            'device': device,
            'version': '1.0'
        }
        
        print(f"模型 {model_name} 加载到 {device}")
    
    def unload_model(self, model_name: str):
        """卸载模型"""
        if model_name in self.models:
            del self.models[model_name]
            del self.device_map[model_name]
            del self.model_configs[model_name]
            torch.cuda.empty_cache()
    
    def get_model(self, model_name: str):
        """获取模型"""
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 未加载")
        return self.models[model_name]

class InferenceEngine:
    """推理引擎"""
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.request_queue = asyncio.Queue()
        self.batch_size = 8
        self.max_wait_time = 0.01  # 10ms
    
    async def infer(self, model_name: str, inputs: np.ndarray) -> np.ndarray:
        """异步推理"""
        # 将请求放入队列
        future = asyncio.Future()
        await self.request_queue.put((model_name, inputs, future))
        
        # 等待结果
        result = await future
        return result
    
    async def batch_processor(self):
        """批处理器（Dynamic Batching）"""
        while True:
            batch = []
            start_time = asyncio.get_event_loop().time()
            
            # 收集一批请求
            while len(batch) < self.batch_size:
                try:
                    # 等待请求，但有超时
                    timeout = self.max_wait_time - (asyncio.get_event_loop().time() - start_time)
                    if timeout <= 0:
                        break
                    
                    item = await asyncio.wait_for(
                        self.request_queue.get(), 
                        timeout=timeout
                    )
                    batch.append(item)
                except asyncio.TimeoutError:
                    break
            
            if not batch:
                await asyncio.sleep(0.001)
                continue
            
            # 按模型分组
            model_batches = {}
            for model_name, inputs, future in batch:
                if model_name not in model_batches:
                    model_batches[model_name] = []
                model_batches[model_name].append((inputs, future))
            
            # 执行推理
            for model_name, items in model_batches.items():
                inputs_list = [item[0] for item in items]
                futures = [item[1] for item in items]
                
                # 批量推理
                try:
                    batch_input = torch.cat([torch.from_numpy(inp) for inp in inputs_list])
                    model = self.model_manager.get_model(model_name)
                    device = self.model_manager.device_map[model_name]
                    
                    with torch.no_grad():
                        batch_output = model(batch_input.to(device))
                    
                    # 分发结果
                    outputs = torch.split(batch_output, 1)
                    for future, output in zip(futures, outputs):
                        future.set_result(output.cpu().numpy())
                
                except Exception as e:
                    for future in futures:
                        future.set_exception(e)

class InferenceService:
    """推理服务"""
    def __init__(self):
        self.model_manager = ModelManager()
        self.inference_engine = InferenceEngine(self.model_manager)
        self.app = FastAPI()
        
        # 启动批处理器
        asyncio.create_task(self.inference_engine.batch_processor())
        
        # 定义 API
        self.setup_routes()
    
    def setup_routes(self):
        @self.app.post("/predict", response_model=InferenceResponse)
        async def predict(request: InferenceRequest):
            import time
            start = time.time()
            
            try:
                inputs = np.array(request.inputs, dtype=np.float32)
                outputs = await self.inference_engine.infer(
                    request.model_name, 
                    inputs
                )
                
                latency = (time.time() - start) * 1000
                
                return InferenceResponse(
                    outputs=outputs.tolist(),
                    latency_ms=latency,
                    model_version=self.model_manager.model_configs[request.model_name]['version']
                )
            
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/load_model")
        async def load_model(model_name: str, model_path: str, device: str = "cuda:0"):
            try:
                self.model_manager.load_model(model_name, model_path, device)
                return {"status": "success", "model": model_name}
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/health")
        async def health():
            return {
                "status": "healthy",
                "loaded_models": list(self.model_manager.models.keys())
            }

# 使用
if __name__ == "__main__":
    import uvicorn
    
    service = InferenceService()
    
    # 加载模型
    service.model_manager.load_model("resnet50", "resnet50.pt", "cuda:0")
    
    # 启动服务
    uvicorn.run(service.app, host="0.0.0.0", port=8000)
```

**性能优化：**

```python
class OptimizedInferenceEngine(InferenceEngine):
    def __init__(self, model_manager):
        super().__init__(model_manager)
        
        # 1. 多 GPU 支持
        self.gpu_queues = {
            "cuda:0": asyncio.Queue(),
            "cuda:1": asyncio.Queue()
        }
        
        # 2. 模型预加载
        self.warmup_models()
        
        # 3. 内存池
        self.tensor_pool = TensorPool()
    
    def warmup_models(self):
        """预热所有模型"""
        for model_name, model in self.model_manager.models.items():
            device = self.model_manager.device_map[model_name]
            dummy_input = torch.randn(self.batch_size, 3, 224, 224).to(device)
            
            for _ in range(10):
                with torch.no_grad():
                    _ = model(dummy_input)
    
    async def multi_gpu_processor(self, device: str):
        """每个 GPU 一个处理器"""
        queue = self.gpu_queues[device]
        
        while True:
            batch = await self.collect_batch(queue)
            
            # 在对应 GPU 上推理
            for model_name, items in batch.items():
                model = self.model_manager.get_model(model_name)
                # ... 推理逻辑
```

**监控和日志：**

```python
from prometheus_client import Counter, Histogram, Gauge
import logging

# Metrics
request_count = Counter('inference_requests_total', 'Total inference requests', ['model', 'status'])
latency_histogram = Histogram('inference_latency_seconds', 'Inference latency', ['model'])
gpu_utilization = Gauge('gpu_utilization_percent', 'GPU utilization', ['gpu'])

class MonitoredInferenceEngine(InferenceEngine):
    async def infer(self, model_name: str, inputs: np.ndarray) -> np.ndarray:
        import time
        start = time.time()
        
        try:
            result = await super().infer(model_name, inputs)
            
            # 记录成功
            request_count.labels(model=model_name, status='success').inc()
            latency_histogram.labels(model=model_name).observe(time.time() - start)
            
            return result
        
        except Exception as e:
            # 记录失败
            request_count.labels(model=model_name, status='error').inc()
            logging.error(f"推理失败: {model_name}, {str(e)}")
            raise
    
    async def monitor_gpu(self):
        """监控 GPU 利用率"""
        import pynvml
        pynvml.nvmlInit()
        
        while True:
            for i in range(torch.cuda.device_count()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_utilization.labels(gpu=f"cuda:{i}").set(util.gpu)
            
            await asyncio.sleep(1)
```

---

### 2. 设计一个模型训练平台

**答案：**

**架构设计：**

```
┌──────────────────────────────────┐
│      Training Platform           │
│                                  │
│  ┌────────────┐  ┌────────────┐ │
│  │ Experiment │  │   Model    │ │
│  │  Manager   │  │  Registry  │ │
│  └────────────┘  └────────────┘ │
│                                  │
│  ┌──────────────────────────┐   │
│  │   Distributed Training   │   │
│  │  ┌─────┬─────┬─────┐     │   │
│  │  │Node1│Node2│NodeN│     │   │
│  │  └─────┴─────┴─────┘     │   │
│  └──────────────────────────┘   │
│                                  │
│  ┌────────────┐  ┌────────────┐ │
│  │   Data     │  │ Checkpoint │ │
│  │  Manager   │  │  Manager   │ │
│  └────────────┘  └────────────┘ │
└──────────────────────────────────┘
```

**实现：**

```python
from dataclasses import dataclass
from typing import Optional, Dict, Any
import mlflow
import torch.distributed as dist

@dataclass
class TrainingConfig:
    model_name: str
    dataset: str
    epochs: int
    batch_size: int
    learning_rate: float
    optimizer: str
    loss_function: str
    distributed: bool = False
    num_gpus: int = 1
    mixed_precision: bool = False
    checkpoint_interval: int = 5

class ExperimentManager:
    """实验管理"""
    def __init__(self, tracking_uri: str):
        mlflow.set_tracking_uri(tracking_uri)
        self.current_experiment = None
    
    def create_experiment(self, name: str, description: str) -> str:
        """创建实验"""
        experiment_id = mlflow.create_experiment(
            name=name,
            tags={"description": description}
        )
        return experiment_id
    
    def start_run(self, experiment_id: str, run_name: str, config: TrainingConfig):
        """开始训练 run"""
        self.current_experiment = mlflow.start_run(
            experiment_id=experiment_id,
            run_name=run_name
        )
        
        # 记录配置
        mlflow.log_params(config.__dict__)
        
        return self.current_experiment
    
    def log_metrics(self, metrics: Dict[str, float], step: int):
        """记录指标"""
        mlflow.log_metrics(metrics, step=step)
    
    def log_model(self, model, artifact_path: str):
        """保存模型"""
        mlflow.pytorch.log_model(model, artifact_path)
    
    def end_run(self):
        """结束 run"""
        mlflow.end_run()

class DistributedTrainer:
    """分布式训练器"""
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.setup_distributed()
    
    def setup_distributed(self):
        """初始化分布式环境"""
        if self.config.distributed:
            dist.init_process_group(backend='nccl')
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            torch.cuda.set_device(self.rank)
        else:
            self.rank = 0
            self.world_size = 1
    
    def train(self, model, train_loader, val_loader, experiment_manager):
        """训练循环"""
        # 包装为 DDP
        if self.config.distributed:
            model = torch.nn.parallel.DistributedDataParallel(
                model, 
                device_ids=[self.rank]
            )
        
        # 优化器
        optimizer = self.get_optimizer(model)
        
        # 混合精度
        scaler = torch.cuda.amp.GradScaler() if self.config.mixed_precision else None
        
        # 训练
        for epoch in range(self.config.epochs):
            train_metrics = self.train_epoch(
                model, train_loader, optimizer, scaler, epoch
            )
            
            val_metrics = self.validate(model, val_loader, epoch)
            
            # 只在 rank 0 记录
            if self.rank == 0:
                metrics = {**train_metrics, **val_metrics}
                experiment_manager.log_metrics(metrics, step=epoch)
                
                # 保存 checkpoint
                if (epoch + 1) % self.config.checkpoint_interval == 0:
                    self.save_checkpoint(model, optimizer, epoch)
        
        if self.rank == 0:
            experiment_manager.log_model(model, "final_model")
    
    def train_epoch(self, model, dataloader, optimizer, scaler, epoch):
        """训练一个 epoch"""
        model.train()
        total_loss = 0
        
        for batch_idx, (data, target) in enumerate(dataloader):
            data, target = data.cuda(), target.cuda()
            
            optimizer.zero_grad()
            
            # 混合精度
            if scaler:
                with torch.cuda.amp.autocast():
                    output = model(data)
                    loss = F.cross_entropy(output, target)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(data)
                loss = F.cross_entropy(output, target)
                loss.backward()
                optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        return {'train_loss': avg_loss}
    
    def validate(self, model, dataloader, epoch):
        """验证"""
        model.eval()
        total_loss = 0
        correct = 0
        
        with torch.no_grad():
            for data, target in dataloader:
                data, target = data.cuda(), target.cuda()
                output = model(data)
                loss = F.cross_entropy(output, target)
                total_loss += loss.item()
                
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct / len(dataloader.dataset)
        
        return {'val_loss': avg_loss, 'val_accuracy': accuracy}
    
    def save_checkpoint(self, model, optimizer, epoch):
        """保存 checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': self.config
        }
        
        path = f"checkpoint_epoch_{epoch}.pth"
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")

# 使用示例
if __name__ == "__main__":
    # 配置
    config = TrainingConfig(
        model_name="resnet50",
        dataset="imagenet",
        epochs=90,
        batch_size=256,
        learning_rate=0.1,
        optimizer="sgd",
        loss_function="cross_entropy",
        distributed=True,
        num_gpus=8,
        mixed_precision=True
    )
    
    # 创建实验
    exp_manager = ExperimentManager("http://mlflow-server:5000")
    exp_id = exp_manager.create_experiment(
        name="ResNet50_ImageNet",
        description="Training ResNet50 on ImageNet"
    )
    
    # 开始训练
    exp_manager.start_run(exp_id, "run_1", config)
    
    trainer = DistributedTrainer(config)
    model = create_model(config.model_name)
    train_loader, val_loader = create_dataloaders(config)
    
    trainer.train(model, train_loader, val_loader, exp_manager)
    
    exp_manager.end_run()
```

---

## 二、项目经验准备（STAR 方法）

### 3. 如何用 STAR 方法描述项目？

**STAR 方法：**
- **S (Situation)**: 项目背景和面临的问题
- **T (Task)**: 你的任务和目标
- **A (Action)**: 你采取的行动和技术方案
- **R (Result)**: 最终结果和影响

**示例 1: 模型部署优化项目**

**Situation (背景):**
```
公司的目标检测模型 YOLOv5 在移动端（骁龙 865）上推理延迟达到 180ms，
无法满足实时性要求（<50ms），影响用户体验。
```

**Task (任务):**
```
作为算法工程师，我负责优化模型在移动端的推理性能，
目标是将延迟降低到 50ms 以下，同时保持精度损失 <2%。
```

**Action (行动):**
```
1. 性能分析
   - 使用 Snapdragon Profiler 分析瓶颈
   - 发现主要耗时在 Conv 层（120ms）和后处理（40ms）

2. 模型优化
   a) 结构剪枝 (15% 通道)
      - 使用 Torch-Pruning 库进行依赖分析
      - 基于 L1-norm 重要性剪枝
      - 微调 5 个 epoch 恢复精度
   
   b) INT8 量化
      - 收集 1000 张校准图片
      - 使用 KL 散度校准法确定量化参数
      - QAT 训练 10 个 epoch
   
   c) 算子融合
      - Conv + BN + Swish → Conv_BN_Swish
      - 减少 30% 内存访问
   
   d) Hexagon DSP 部署
      - 使用 SNPE SDK 转换模型
      - 将计算密集算子 offload 到 DSP
      - 降低功耗 33%

3. 后处理优化
   - NMS 算法改用 NEON 向量化
   - 延迟从 40ms 降至 10ms

4. 工程实现
   - 异步推理pipeline（预处理和推理并行）
   - 零拷贝输入（NV12 格式直接推理）
```

**Result (结果):**
```
- 延迟: 180ms → 28ms (6.4× 加速)
- 精度: mAP 56.8% → 55.8% (-1.0%)
- 功耗: 1.2W → 0.8W (-33%)
- 商业价值: 
  * 产品顺利上线，用户满意度提升 15%
  * 技术方案申请专利
  * 经验沉淀为公司移动端部署标准流程
```

---

**示例 2: 大模型推理优化**

**Situation:**
```
公司部署 LLaMA-7B 模型进行对话服务，单卡 A100 吞吐量仅 8 QPS，
无法满足业务需求（目标 50 QPS），且显存占用达到 70GB。
```

**Task:**
```
优化 LLaMA-7B 推理性能，提升吞吐量至 50+ QPS，
降低显存占用以支持更大 batch size。
```

**Action:**
```
1. Profiling 分析
   - 使用 Nsight Systems 分析
   - 发现瓶颈：
     * Attention 占 60% 时间
     * KV Cache 占用 24GB 显存
     * Batch size 受限于显存

2. Flash Attention
   - 替换标准 Attention 为 Flash Attention 2
   - 减少 HBM 访问 50%
   - Attention 耗时降低 40%

3. KV Cache 优化
   - INT8 量化 KV Cache
   - PagedAttention (vLLM)
   - 显存占用: 24GB → 8GB

4. Continuous Batching
   - 实现动态批处理
   - 不同长度的请求共享计算
   - 提升 GPU 利用率从 45% 到 85%

5. 算子融合
   - RoPE + Attention 融合
   - LayerNorm + Linear 融合
   - 减少 Kernel 启动开销

6. 混合精度
   - FP16 推理（保留 FP32 累加器）
   - 精度损失 <0.5%
```

**Result:**
```
- 吞吐量: 8 QPS → 62 QPS (7.75× 提升)
- 延迟: P50 125ms → 80ms, P99 450ms → 180ms
- 显存: 70GB → 32GB (支持更大 batch)
- 成本: 单位 token 成本降低 85%
- 影响: 支撑日均 1000 万次对话请求
```

---

**示例 3: 自动驾驶感知算法**

**Situation:**
```
公司自动驾驶项目需要部署 BEV 感知算法，
但现有方案（LSS）在车载芯片（Orin）上延迟 200ms，
无法满足实时性要求（<100ms）。
```

**Task:**
```
优化 BEV 感知算法，使其在 Orin 上延迟 <100ms，
同时保持检测精度（NDS >45%）。
```

**Action:**
```
1. 算法选型
   - 对比 LSS、BEVFormer、BEVDet
   - 选择 BEVDet（速度快，易部署）

2. 模型压缩
   - Backbone: ResNet50 → EfficientNet-B2
   - BEV 分辨率: 200×200 → 128×128
   - 减少参数量 40%

3. TensorRT 优化
   - 转换为 TensorRT engine
   - 启用 FP16 + INT8 混合精度
   - 自定义 CUDA Kernel 优化 BEV pooling

4. 多任务融合
   - 检测 + 分割共享 Backbone
   - 减少重复计算

5. 后处理优化
   - NMS 改用 CUDA 实现
   - 并行化 BBox 解码

6. Pipeline 优化
   - 图像预处理异步化
   - 使用 TensorRT Stream 重叠计算和传输
```

**Result:**
```
- 延迟: 200ms → 85ms (2.35× 加速)
- 精度: NDS 46.8% → 45.2% (-1.6%)
- 功耗: 30W → 22W
- 商业价值:
  * 满足量产车型实时性要求
  * 支持的路测里程达 100 万公里
  * 算法专利申请 2 项
```

---

## 三、行为面试准备

### 4. 常见行为面试问题

**1. 介绍一个最有挑战的项目**

**回答框架：**
```
挑战: 什么让这个项目困难？
方案: 你如何分析和解决问题？
学习: 你从中学到了什么？
```

**示例：**
```
挑战:
我们需要将 Transformer 模型部署到功耗受限的边缘设备（5W），
但标准实现功耗达 15W。

分析:
1. Profiling 发现 Attention 占 70% 功耗
2. 研究发现大部分 attention score 接近 0（稀疏性）
3. 硬件分析显示内存访问是功耗瓶颈

方案:
1. 实现 Top-K Attention（只计算最重要的 k 个）
2. 量化为 INT8
3. 使用 Tensor Core 加速矩阵乘
4. 优化内存布局减少 DRAM 访问

结果:
功耗: 15W → 4.8W
精度: 仅下降 0.3%

学习:
1. 硬件特性对优化至关重要
2. 稀疏性可以极大提升效率
3. 理论创新需要工程实现才能落地
```

---

**2. 描述一次团队合作经历**

**回答要点：**
```
- 角色: 你在团队中的定位
- 协作: 如何与他人配合
- 冲突: 如何处理分歧
- 结果: 团队的成就
```

**示例：**
```
项目: 多模态大模型训练

我的角色:
负责训练基础设施和分布式优化

团队协作:
- 与算法团队定期同步训练指标
- 与工程团队协调 GPU 集群资源
- 每周技术分享会讨论优化方案

处理分歧:
算法团队希望用更大的 batch size（提升性能），
但会导致 GPU 显存溢出。

我提出 3 种方案:
1. Gradient Accumulation
2. Gradient Checkpointing
3. ZeRO 优化器

通过实验对比，选择 ZeRO（效果最好）

成果:
- 支持 175B 参数模型训练
- 训练效率提升 40%
- 团队发表顶会论文
```

---

**3. 如何学习新技术？**

**回答框架：**
```
动机 → 方法 → 实践 → 总结
```

**示例：**
```
学习 TVM 编译器的经历：

动机:
项目需要在多种硬件上部署模型，
希望用统一框架替代手工优化。

学习方法:
1. 官方文档 (1 周)
   - 理解 Relay IR 和 TIR
   - 学习 Schedule 原语

2. 源码阅读 (2 周)
   - 研究 AutoTVM 实现
   - 分析算子融合逻辑

3. 论文研读
   - TVM OSDI'18 论文
   - Ansor OSDI'20 论文

4. 实践项目 (4 周)
   - 优化 ResNet 推理
   - 实现自定义 Pass
   - 对比 TensorRT 性能

总结:
- 撰写技术博客（获 5000+ 阅读）
- 为公司建立 TVM 部署规范
- 给团队做技术分享

持续学习:
- 关注 TVM 社区动态
- 参与开源贡献（提交 2 个 PR）
```

---

## 四、面试技巧

### 5. 技术面试答题策略

**问题分类和应对：**

**1. 概念题（是什么）**
```
策略: 定义 → 原理 → 应用 → 对比

示例: "什么是 Batch Normalization?"

回答:
定义: 对 mini-batch 的激活值进行归一化
原理: 减少内部协变量偏移，加速收敛
公式: y = γ(x-μ)/σ + β
应用: CNN、ResNet、Transformer
对比: 与 Layer Norm 的区别...
```

**2. 原理题（为什么）**
```
策略: 问题 → 分析 → 解决 → 证明

示例: "为什么 Transformer 需要位置编码?"

回答:
问题: Attention 是置换不变的，无法区分顺序
分析: 语言理解需要位置信息
解决: 正弦/余弦位置编码
      PE(pos, 2i) = sin(pos/10000^(2i/d))
证明: 可以表示相对位置关系
      PE(pos+k) 可由 PE(pos) 线性表示
```

**3. 实现题（怎么做）**
```
策略: 思路 → 伪代码 → 复杂度 → 优化

示例: "实现 Flash Attention"

回答:
思路:
1. 分块计算（Tiling）
2. Online Softmax
3. 减少 HBM 访问

伪代码:
for block_i in range(num_blocks):
    Q_block = load_Q(block_i)
    for block_j in range(num_blocks):
        K_block, V_block = load_KV(block_j)
        S_block = Q_block @ K_block.T
        update_softmax_online()
        update_output()

复杂度:
时间: O(N²d) 不变
空间: O(N) (vs 标准 O(N²))
HBM: O(Nd) (vs O(N²d))

优化:
- SRAM 利用
- Kernel fusion
- 支持 Causal Mask
```

**4. 设计题（系统设计）**
```
策略: 需求 → 架构 → 模块 → 权衡

示例: "设计模型服务系统"

回答:
需求分析:
- QPS: 1000
- 延迟: P99 < 100ms
- 多模型支持
- 高可用

架构:
[Client] → [Load Balancer] → [Model Servers] → [Model Cache]

关键模块:
1. 模型管理: 加载/卸载/版本控制
2. 批处理: Dynamic Batching
3. 多 GPU: 负载均衡
4. 监控: Prometheus + Grafana

技术选型:
- FastAPI (异步 API)
- TorchServe / TensorRT
- Redis (模型缓存)
- K8s (部署)

权衡:
- 延迟 vs 吞吐量 (batch size)
- 显存 vs 性能 (模型数量)
- 复杂度 vs 灵活性 (自研 vs 开源)
```

---

### 6. 面试注意事项

**Do (应该做的):**
```
✓ 先理解问题再回答
  "让我确认一下问题..."

✓ 结构化表达
  "这个问题我从三个方面回答..."

✓ 给出具体例子
  "在我之前的项目中..."

✓ 承认不知道
  "这个我不太确定，但我的理解是..."

✓ 主动交流
  "我可以详细解释这部分吗？"

✓ 展示思考过程
  "我先分析一下这个问题的关键点..."

✓ 准备问题问面试官
  "我想了解一下团队的技术栈..."
```

**Don't (不应该做的):**
```
✗ 不懂装懂
✗ 答非所问
✗ 过度冗长
✗ 批评前公司/同事
✗ 对技术问题说"这很简单"
✗ 打断面试官
✗ 消极态度
```

---

## 五、面试清单

### 7. 面试前准备

**技术准备：**
```
□ 复习 8 个模块的核心知识点
□ 准备 3-5 个项目的 STAR 描述
□ 刷 LeetCode 算法题 (50+ 中等题)
□ 复习 C++/Python 基础语法
□ 了解目标公司的技术栈
□ 准备技术博客/开源项目链接
```

**项目准备：**
```
□ 整理项目代码和文档
□ 准备项目架构图
□ 量化项目成果（延迟、精度、成本）
□ 总结技术难点和创新点
□ 准备演示 Demo（如果有）
```

**心理准备：**
```
□ 模拟面试练习（找朋友或 Mock Interview）
□ 准备自我介绍（1 分钟和 3 分钟版本）
□ 列出自己的优势和劣势
□ 准备反问面试官的问题
□ 调整作息，保证面试时精神状态
```

**材料准备：**
```
□ 简历（PDF 格式，突出重点）
□ 作品集/论文/专利
□ 笔记本电脑（用于远程面试）
□ 白纸和笔（用于草稿）
□ 测试网络和摄像头
```

---

### 8. 面试流程和时间安排

**典型面试流程：**
```
第一轮: 电话/视频初筛 (30-45 min)
- 基础技术问题
- 项目经历
- 动机和期望

第二轮: 技术面试 (1-2 hours)
- 深度技术问题
- 系统设计
- 算法题

第三轮: 项目面试 (1 hour)
- 详细介绍项目
- 技术难点深挖
- 代码 Review

第四轮: HR 面试 (30-45 min)
- 软技能
- 团队协作
- 薪资谈判

Onsite: 多轮连续面试 (3-5 hours)
```

**4 周备战计划：**
```
Week 1: 基础巩固
- 复习模块 1（C++/算法）
- 复习模块 2（深度学习）
- 刷算法题 20 道

Week 2: 核心技术
- 复习模块 3（部署优化）
- 复习模块 4（AI 编译器）
- 复习模块 5（硬件优化）
- 整理项目经历

Week 3: 领域知识
- 复习模块 6（端侧部署）
- 复习模块 7（自动驾驶）
- 准备系统设计
- Mock Interview

Week 4: 冲刺准备
- 重点知识回顾
- 项目 STAR 演练
- 调整状态
- 准备材料
```

---

## 六、资源汇总

**学习资源：**
1. 书籍: 《深度学习》《CUDA 编程》《系统设计面试》
2. 在线课程: Coursera, Udacity, Fast.ai
3. 论文: arXiv, CVPR, NeurIPS
4. 开源项目: PyTorch, TVM, TensorRT

**面试资源：**
1. LeetCode (算法)
2. System Design Primer (系统设计)
3. Glassdoor (面经)
4. 牛客网 (笔试)

**社区：**
1. GitHub
2. Stack Overflow
3. Reddit r/MachineLearning
4. 知乎

---

**祝你面试顺利！相信通过系统的准备，你一定能拿到理想的 Offer！** 🎉
