# TVM ARM 支持完整实施 TODO List

## 🎯 项目目标
从零开始为 TVM 添加完整的 ARM 平台支持，包括 Cortex-A、Cortex-M 系列处理器和相关加速器。

---

## 📋 总体 TODO List（按优先级）

### ⭐ Phase 0: 前期准备（1-2周）

- [ ] **环境搭建**
  - [ ] 安装 ARM 交叉编译工具链（gcc-arm-linux-gnueabihf, gcc-aarch64-linux-gnu）
  - [ ] 安装 QEMU ARM 模拟器（qemu-arm, qemu-aarch64）
  - [ ] 准备 ARM 开发板（Raspberry Pi 4, Jetson Nano等）
  - [ ] 配置 ARM Docker 环境
  - [ ] 安装 ARM 性能分析工具（perf, ARM Streamline）

- [ ] **学习和调研**
  - [ ] 阅读 ARM 架构手册（ARMv7-A/ARMv8-A Reference Manual）
  - [ ] 学习 NEON 指令集编程
  - [ ] 了解 ARM Compute Library 架构
  - [ ] 研究 LLVM ARM 后端实现
  - [ ] 分析现有 TVM 架构（x86/CUDA 实现）

- [ ] **代码库分析**
  - [ ] 分析 TVM Target 系统
  - [ ] 分析 TVM LLVM CodeGen 架构
  - [ ] 分析 TVM Runtime 架构
  - [ ] 研究 TVM Tensor Intrinsic 机制
  - [ ] 了解 TVM Auto-Tuning 流程

---

### ⭐ Phase 1: 基础架构（2-3周）

#### 1.1 Target 定义
- [ ] **创建 ARM Target 解析器**
  - [ ] 实现 `src/target/parsers/aprofile.cc`（Cortex-A）
  - [ ] 实现 `src/target/parsers/mprofile.cc`（Cortex-M）
  - [ ] 添加 Target 注册代码
  - [ ] 支持 mtriple 解析（arm-*-*, aarch64-*-*）
  - [ ] 支持 mcpu 解析（cortex-a53, cortex-a72等）
  - [ ] 支持 mattr 解析（+neon, +sve, +dotprod等）

- [ ] **Target 特性检测**
  - [ ] 实现 `is_aarch64` 检测
  - [ ] 实现 `has_neon` 检测
  - [ ] 实现 `has_sve` 检测
  - [ ] 实现 `has_dotprod` 检测
  - [ ] 实现 `has_i8mm` 检测
  - [ ] 实现 `has_fp16` 检测
  - [ ] 实现 `has_bf16` 检测

- [ ] **Target Keys 定义**
  - [ ] 添加 "arm_cpu" key
  - [ ] 添加 "arm_cortex_a" key
  - [ ] 添加 "arm_cortex_m" key
  - [ ] 添加版本信息（armv7, armv8, armv9）

#### 1.2 LLVM 代码生成
- [ ] **创建 ARM CodeGen**
  - [ ] 实现 `src/target/llvm/codegen_arm.cc`
  - [ ] 继承 CodeGenCPU 基类
  - [ ] 实现 ARM 特定初始化
  - [ ] 配置 LLVM TargetMachine
  - [ ] 设置数据布局（data layout）
  - [ ] 配置调用约定（calling convention）

- [ ] **内建函数映射**
  - [ ] 实现标量指令映射
  - [ ] 实现 NEON 指令映射
  - [ ] 实现 SVE 指令映射
  - [ ] 添加内存操作优化
  - [ ] 添加分支优化

#### 1.3 CMake 构建支持
- [ ] **修改构建系统**
  - [ ] 更新 `cmake/config.cmake`
  - [ ] 添加 ARM 相关选项
    ```cmake
    set(USE_ARM_COMPUTE_LIB OFF)
    set(USE_ARM_COMPUTE_LIB_GRAPH_EXECUTOR OFF)
    set(ARM_COMPUTE_LIB_HOME /path/to/acl)
    ```
  - [ ] 添加交叉编译支持
  - [ ] 配置 ARM 工具链文件
  - [ ] 添加 QEMU 测试支持

---

### ⭐ Phase 2: 运行时支持（1-2周）

#### 2.1 基础运行时
- [ ] **内存管理**
  - [ ] 实现 ARM 内存分配器
  - [ ] 支持对齐分配（NEON 128-bit, SVE 可变）
  - [ ] 实现缓存友好的内存布局
  - [ ] 添加 NUMA 感知（多核系统）

- [ ] **线程池**
  - [ ] 实现 ARM 线程绑定（CPU affinity）
  - [ ] 支持大小核调度（big.LITTLE）
  - [ ] 实现负载均衡

- [ ] **模块加载**
  - [ ] 支持 ARM 共享库加载
  - [ ] 支持 ARM32/ARM64 双模式
  - [ ] 实现符号解析

#### 2.2 性能计数器
- [ ] **PMU 集成**
  - [ ] 集成 ARM PMU（Performance Monitoring Unit）
  - [ ] 实现周期计数
  - [ ] 实现指令计数
  - [ ] 实现缓存性能监控

---

### ⭐ Phase 3: NEON 优化（2-3周）

#### 3.1 NEON 内建函数
- [ ] **Tensor Intrinsics 定义**
  - [ ] 创建 `python/tvm/tir/tensor_intrin/arm_cpu.py`
  - [ ] 实现 `get_dotprod_intrin()` - INT8 点积
  - [ ] 实现 `get_i8mm_intrin()` - INT8 矩阵乘法
  - [ ] 实现 `get_fp16_gemm_intrin()` - FP16 GEMM
  - [ ] 实现 `get_sdot_intrin()` - 有符号点积
  - [ ] 实现 `get_udot_intrin()` - 无符号点积

#### 3.2 NEON 算子实现
- [ ] **卷积优化**
  - [ ] NEON conv2d（im2col + gemm）
  - [ ] NEON depthwise conv2d
  - [ ] NEON winograd conv2d
  - [ ] 添加自动调优模板

- [ ] **矩阵乘法优化**
  - [ ] NEON GEMM（FP32）
  - [ ] NEON GEMM（FP16）
  - [ ] NEON GEMM（INT8）
  - [ ] 分块优化（cache tiling）

- [ ] **池化和激活**
  - [ ] NEON max_pool
  - [ ] NEON avg_pool
  - [ ] NEON ReLU/ReLU6
  - [ ] NEON sigmoid/tanh

- [ ] **归约操作**
  - [ ] NEON reduce_sum
  - [ ] NEON reduce_max
  - [ ] NEON softmax

#### 3.3 向量化支持
- [ ] **循环向量化**
  - [ ] 支持 128-bit 向量（4x float32, 8x float16）
  - [ ] 支持谓词化（predication）
  - [ ] 支持向量展开（unrolling）

---

### ⭐ Phase 4: ARM Compute Library 集成（2-3周）

#### 4.1 ACL Runtime
- [ ] **创建 ACL Runtime**
  - [ ] 实现 `src/runtime/contrib/arm_compute_lib/acl_runtime.cc`
  - [ ] 实现 ACL 张量包装器
  - [ ] 实现 ACL 内存管理器
  - [ ] 实现 `acl_allocator.cc`
  - [ ] 实现 `acl_utils.cc`

- [ ] **算子绑定**
  - [ ] Conv2D → NEConvolutionLayer
  - [ ] DepthwiseConv2D → NEDepthwiseConvolutionLayer
  - [ ] Dense → NEFullyConnectedLayer
  - [ ] Pooling → NEPoolingLayer
  - [ ] BatchNorm → NEBatchNormalizationLayer
  - [ ] Softmax → NESoftmaxLayer

#### 4.2 BYOC 集成
- [ ] **创建 ACL Codegen**
  - [ ] 实现 Relay 到 ACL 图转换
  - [ ] 支持子图分区
  - [ ] 实现序列化/反序列化
  - [ ] 添加测试用例

---

### ⭐ Phase 5: Cortex-M 支持（1-2周）

#### 5.1 CMSIS-NN 集成
- [ ] **CMSIS-NN Runtime**
  - [ ] 创建 CMSIS-NN 运行时包装器
  - [ ] 支持 DSP 指令（Cortex-M4/M7）
  - [ ] 支持 MVE 指令（Cortex-M55/M85）

- [ ] **算子映射**
  - [ ] Conv2D → arm_convolve_*
  - [ ] DepthwiseConv2D → arm_depthwise_conv_*
  - [ ] Dense → arm_fully_connected_*
  - [ ] Pooling → arm_pool_*

#### 5.2 MicroTVM 集成
- [ ] 支持 Cortex-M AOT 编译
- [ ] 添加 Cortex-M 内存规划
- [ ] 实现零拷贝推理

---

### ⭐ Phase 6: 高级特性（3-4周）

#### 6.1 SVE 支持
- [ ] **SVE 代码生成**
  - [ ] 实现 SVE 向量化
  - [ ] 支持可变长度向量（128-2048 bits）
  - [ ] 实现 SVE 谓词（predicate）
  - [ ] 添加 SVE 内建函数

#### 6.2 混合精度
- [ ] **FP16 支持**
  - [ ] FP16 算子实现
  - [ ] FP16 NEON 优化
  - [ ] FP16 自动转换

- [ ] **BFloat16 支持**
  - [ ] BF16 算子实现
  - [ ] BF16 NEON 优化

#### 6.3 量化支持
- [ ] **INT8 量化**
  - [ ] Per-tensor 量化
  - [ ] Per-channel 量化
  - [ ] 使用 DotProd 指令
  - [ ] 使用 I8MM 指令

#### 6.4 Ethos-U NPU
- [ ] **Ethos-U 集成**
  - [ ] Vela 编译器集成
  - [ ] 算子卸载
  - [ ] 混合执行（CPU + NPU）

---

### ⭐ Phase 7: 自动调优（2-3周）

#### 7.1 Meta Schedule 配置
- [ ] **ARM 调度规则**
  - [ ] 多级分块（L1/L2/L3 cache）
  - [ ] NEON 向量化规则
  - [ ] 并行化规则（多核）

- [ ] **代价模型训练**
  - [ ] 收集 ARM 性能数据
  - [ ] 训练 XGBoost 模型
  - [ ] 建立特征提取器

#### 7.2 AutoTVM 模板
- [ ] **算子模板**
  - [ ] Conv2D 模板
  - [ ] GEMM 模板
  - [ ] Depthwise Conv 模板
  - [ ] Pooling 模板

---

### ⭐ Phase 8: 测试和验证（2-3周）

#### 8.1 单元测试
- [ ] **C++ 测试**
  - [ ] 创建 `tests/cpp/target/parsers/aprofile_test.cc`
  - [ ] 创建 `tests/cpp/target/parsers/mprofile_test.cc`
  - [ ] 测试 Target 解析
  - [ ] 测试特性检测
  - [ ] 测试 LLVM CodeGen

- [ ] **Python 测试**
  - [ ] 创建 `tests/python/target/test_arm_target.py`
  - [ ] 创建 `tests/python/codegen/test_target_codegen_arm.py`
  - [ ] 测试 Relay 编译
  - [ ] 测试 Relax 编译
  - [ ] 测试算子正确性

#### 8.2 集成测试
- [ ] **端到端测试**
  - [ ] ResNet-50 测试
  - [ ] MobileNet-V2 测试
  - [ ] BERT-Base 测试
  - [ ] YOLOv5 测试

#### 8.3 性能测试
- [ ] **基准测试**
  - [ ] MLPerf Inference 基准
  - [ ] 对比 TensorFlow Lite
  - [ ] 对比 PyTorch Mobile
  - [ ] 对比原生 ARM Compute Library

---

### ⭐ Phase 9: 文档和示例（1-2周）

#### 9.1 技术文档
- [ ] 完成所有 30 个技术文档（见 README.md）
- [ ] 添加架构图和流程图
- [ ] 添加 API 参考
- [ ] 添加性能调优指南

#### 9.2 示例代码
- [ ] **基础示例**
  - [ ] Hello World（ARM）
  - [ ] 简单推理示例
  - [ ] 量化推理示例

- [ ] **高级示例**
  - [ ] MobileNet 部署
  - [ ] BERT 优化
  - [ ] 自定义算子

---

### ⭐ Phase 10: CI/CD 和发布（1周）

#### 10.1 持续集成
- [ ] **Jenkins/GitHub Actions**
  - [ ] 创建 `ci/jenkins/templates/arm_jenkinsfile.groovy.j2`
  - [ ] 配置 ARM 构建任务
  - [ ] 配置 ARM 测试任务
  - [ ] 添加交叉编译验证

- [ ] **Docker 镜像**
  - [ ] 创建 `docker/Dockerfile.ci_arm`
  - [ ] 添加 ARM 工具链
  - [ ] 添加 ARM Compute Library
  - [ ] 配置 QEMU 模拟器

#### 10.2 发布准备
- [ ] 代码审查
- [ ] 性能报告
- [ ] 文档完善
- [ ] 社区宣传

---

## 📊 实施进度跟踪

### 总体统计
- **总任务数**: 150+
- **预计工时**: 88-142 人天
- **预计周期**: 3-6 个月
- **推荐团队**: 2-3 名工程师

### 里程碑
1. **M1**: 基础架构完成（Week 5）
2. **M2**: NEON 优化完成（Week 9）
3. **M3**: ACL 集成完成（Week 12）
4. **M4**: 测试覆盖完成（Week 15）
5. **M5**: 正式发布（Week 18）

---

## 🔧 关键依赖

### 外部库
- LLVM >= 14.0（ARM 后端）
- ARM Compute Library >= 23.08
- CMSIS-NN >= 5.0（Cortex-M）
- Vela >= 3.0（Ethos-U）

### 工具链
- gcc-arm-linux-gnueabihf >= 11.0
- gcc-aarch64-linux-gnu >= 11.0
- QEMU >= 7.0

---

## 📝 验收标准

### 功能性
- [ ] 所有 Relay 算子在 ARM 上可运行
- [ ] 支持 FP32/FP16/INT8 数据类型
- [ ] ACL 集成通过所有测试
- [ ] CMSIS-NN 集成通过所有测试

### 性能
- [ ] ResNet-50: >= 80% 峰值性能
- [ ] MobileNet-V2: >= 85% 峰值性能
- [ ] BERT-Base: >= 75% 峰值性能

### 质量
- [ ] 代码覆盖率 >= 80%
- [ ] 所有测试通过（x86 模拟 + 真机）
- [ ] 无内存泄漏
- [ ] 文档完整

---

**文档版本**: v1.0  
**创建时间**: 2025-01-18  
**状态**: 规划中
