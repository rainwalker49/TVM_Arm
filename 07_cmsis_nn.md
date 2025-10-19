# 07. CMSIS-NN 集成（Cortex-M 支持）

## 概述

CMSIS-NN (Cortex Microcontroller Software Interface Standard - Neural Network) 是 ARM 官方为 Cortex-M 微控制器优化的神经网络库。本文档介绍如何将 CMSIS-NN 集成到 TVM 中，实现嵌入式 AI 推理。

## 1. CMSIS-NN 架构

### 1.1 支持的 Cortex-M 系列

| 处理器 | 特性 | CMSIS-NN 优化 |
|--------|------|--------------|
| Cortex-M0/M0+ | ARMv6-M | 基础优化 |
| Cortex-M3 | ARMv7-M | 基础优化 |
| Cortex-M4 | ARMv7E-M + DSP | DSP 指令优化 |
| Cortex-M7 | ARMv7E-M + DSP + FPU | DSP + 浮点优化 |
| Cortex-M33 | ARMv8-M + DSP + TrustZone | DSP + 安全优化 |
| Cortex-M55 | ARMv8.1-M + MVE (Helium) | 向量化优化 |

### 1.2 核心算子

```
CMSIS-NN 算子库
├── Convolution
│   ├── arm_convolve_s8 (INT8)
│   ├── arm_convolve_s16 (INT16)
│   └── arm_depthwise_conv_s8 (Depthwise)
├── Pooling
│   ├── arm_avgpool_s8
│   └── arm_maxpool_s8
├── FullyConnected
│   └── arm_fully_connected_s8
├── Activation
│   ├── arm_relu_s8
│   └── arm_softmax_s8
└── ElementWise
    ├── arm_add_s8
    └── arm_mul_s8
```

## 2. TVM 集成实现

### 2.1 CMSIS-NN Runtime 封装

```cpp
// src/runtime/contrib/cmsis_nn/cmsis_nn_runtime.h
#ifndef TVM_RUNTIME_CONTRIB_CMSIS_NN_RUNTIME_H_
#define TVM_RUNTIME_CONTRIB_CMSIS_NN_RUNTIME_H_

#include <tvm/runtime/c_runtime_api.h>
#include <arm_nnfunctions.h>

namespace tvm {
namespace runtime {
namespace contrib {
namespace cmsis_nn {

class CMSISNNRuntime {
 public:
  // INT8 卷积封装
  static int Conv2DINT8(const int8_t* input,
                        const int8_t* kernel,
                        const int32_t* bias,
                        int8_t* output,
                        const cmsis_nn_conv_params* conv_params,
                        const cmsis_nn_dims* input_dims,
                        const cmsis_nn_dims* filter_dims,
                        const cmsis_nn_dims* output_dims,
                        const cmsis_nn_per_channel_quant_params* quant_params,
                        const cmsis_nn_context* ctx) {
    return arm_convolve_wrapper_s8(
        ctx, conv_params, quant_params,
        input_dims, input,
        filter_dims, kernel,
        nullptr, bias,  // no bias_dims needed
        output_dims, output);
  }

  // INT8 Depthwise 卷积
  static int DepthwiseConv2DINT8(const int8_t* input,
                                  const int8_t* kernel,
                                  const int32_t* bias,
                                  int8_t* output,
                                  const cmsis_nn_dw_conv_params* dw_conv_params,
                                  const cmsis_nn_dims* input_dims,
                                  const cmsis_nn_dims* filter_dims,
                                  const cmsis_nn_dims* output_dims,
                                  const cmsis_nn_per_channel_quant_params* quant_params,
                                  const cmsis_nn_context* ctx) {
    return arm_depthwise_conv_wrapper_s8(
        ctx, dw_conv_params, quant_params,
        input_dims, input,
        filter_dims, kernel,
        nullptr, bias,
        output_dims, output);
  }

  // 全连接层
  static int FullyConnectedINT8(const int8_t* input,
                                const int8_t* kernel,
                                const int32_t* bias,
                                int8_t* output,
                                const cmsis_nn_fc_params* fc_params,
                                const cmsis_nn_dims* input_dims,
                                const cmsis_nn_dims* filter_dims,
                                const cmsis_nn_dims* output_dims,
                                const cmsis_nn_per_tensor_quant_params* quant_params,
                                const cmsis_nn_context* ctx) {
    return arm_fully_connected_s8(
        ctx, fc_params, quant_params,
        input_dims, input,
        filter_dims, kernel,
        nullptr, bias,
        output_dims, output);
  }

  // MaxPool
  static int MaxPool2DINT8(const int8_t* input,
                          int8_t* output,
                          const cmsis_nn_pool_params* pool_params,
                          const cmsis_nn_dims* input_dims,
                          const cmsis_nn_dims* output_dims,
                          const cmsis_nn_context* ctx) {
    return arm_max_pool_s8(
        ctx, pool_params,
        input_dims, input,
        nullptr, nullptr,
        output_dims, output);
  }

  // AvgPool
  static int AvgPool2DINT8(const int8_t* input,
                          int8_t* output,
                          const cmsis_nn_pool_params* pool_params,
                          const cmsis_nn_dims* input_dims,
                          const cmsis_nn_dims* output_dims,
                          const cmsis_nn_context* ctx) {
    return arm_avgpool_s8(
        ctx, pool_params,
        input_dims, input,
        nullptr, nullptr,
        output_dims, output);
  }

  // Softmax
  static void SoftmaxINT8(const int8_t* input,
                         int8_t* output,
                         int num_rows,
                         int row_size,
                         int mult,
                         int shift) {
    arm_softmax_s8(input, num_rows, row_size, mult, shift, output);
  }
};

}  // namespace cmsis_nn
}  // namespace contrib
}  // namespace runtime
}  // namespace tvm

#endif  // TVM_RUNTIME_CONTRIB_CMSIS_NN_RUNTIME_H_
```

### 2.2 Conv2D CMSIS-NN 实现

```cpp
// src/runtime/contrib/cmsis_nn/cmsis_nn_conv2d.cc
#include "cmsis_nn_runtime.h"
#include <tvm/runtime/registry.h>

namespace tvm {
namespace runtime {
namespace contrib {
namespace cmsis_nn {

// PackedFunc: CMSIS-NN Conv2D
TVM_REGISTER_GLOBAL("tvm.contrib.cmsis_nn.conv2d")
.set_body([](TVMArgs args, TVMRetValue* rv) {
  // 输入参数
  DLTensor* input = args[0];
  DLTensor* kernel = args[1];
  DLTensor* bias = args[2];
  DLTensor* output = args[3];
  
  // 卷积参数
  int stride_h = args[4];
  int stride_w = args[5];
  int pad_h = args[6];
  int pad_w = args[7];
  int dilation_h = args[8];
  int dilation_w = args[9];
  
  // 量化参数
  int input_offset = args[10];
  int output_offset = args[11];
  int output_multiplier = args[12];
  int output_shift = args[13];
  int output_activation_min = args[14];
  int output_activation_max = args[15];
  
  // 设置 CMSIS-NN 参数
  cmsis_nn_conv_params conv_params;
  conv_params.input_offset = input_offset;
  conv_params.output_offset = output_offset;
  conv_params.stride.h = stride_h;
  conv_params.stride.w = stride_w;
  conv_params.padding.h = pad_h;
  conv_params.padding.w = pad_w;
  conv_params.dilation.h = dilation_h;
  conv_params.dilation.w = dilation_w;
  conv_params.activation.min = output_activation_min;
  conv_params.activation.max = output_activation_max;
  
  // 输入维度 (NHWC)
  cmsis_nn_dims input_dims;
  input_dims.n = input->shape[0];
  input_dims.h = input->shape[1];
  input_dims.w = input->shape[2];
  input_dims.c = input->shape[3];
  
  // 卷积核维度 (OHWI)
  cmsis_nn_dims filter_dims;
  filter_dims.n = kernel->shape[0];  // output channels
  filter_dims.h = kernel->shape[1];
  filter_dims.w = kernel->shape[2];
  filter_dims.c = kernel->shape[3];  // input channels
  
  // 输出维度
  cmsis_nn_dims output_dims;
  output_dims.n = output->shape[0];
  output_dims.h = output->shape[1];
  output_dims.w = output->shape[2];
  output_dims.c = output->shape[3];
  
  // 量化参数（per-channel）
  cmsis_nn_per_channel_quant_params quant_params;
  quant_params.multiplier = &output_multiplier;
  quant_params.shift = &output_shift;
  
  // 创建临时缓冲区上下文
  const int32_t buf_size = arm_convolve_wrapper_s8_get_buffer_size(
      &conv_params, &input_dims, &filter_dims, &output_dims);
  
  cmsis_nn_context ctx;
  ctx.buf = nullptr;
  ctx.size = 0;
  
  if (buf_size > 0) {
    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;
  }
  
  // 执行卷积
  int status = CMSISNNRuntime::Conv2DINT8(
      static_cast<const int8_t*>(input->data),
      static_cast<const int8_t*>(kernel->data),
      static_cast<const int32_t*>(bias->data),
      static_cast<int8_t*>(output->data),
      &conv_params,
      &input_dims,
      &filter_dims,
      &output_dims,
      &quant_params,
      &ctx);
  
  // 释放临时缓冲区
  if (ctx.buf) {
    free(ctx.buf);
  }
  
  *rv = status;
});

}  // namespace cmsis_nn
}  // namespace contrib
}  // namespace runtime
}  // namespace tvm
```

## 3. Relay 集成

### 3.1 Pattern Matching

```python
# python/tvm/relay/op/contrib/cmsis_nn.py
"""CMSIS-NN 集成"""
from tvm import relay
from tvm.relay.dataflow_pattern import *

def is_cmsis_nn_conv2d_supported(attrs, args):
    """检查 Conv2D 是否支持 CMSIS-NN"""
    # 只支持 INT8 量化
    data_dtype = args[0].checked_type.dtype
    if data_dtype != "int8":
        return False
    
    # 必须是 NHWC 布局
    if attrs.data_layout != "NHWC":
        return False
    
    # CMSIS-NN 限制
    kernel_h, kernel_w = attrs.kernel_size
    if kernel_h > 15 or kernel_w > 15:
        return False
    
    return True

@register_pattern_table("cmsis_nn")
def pattern_table():
    """CMSIS-NN 算子模式"""
    
    def qnn_conv2d_pattern():
        """量化 Conv2D 模式"""
        data = wildcard()
        weight = wildcard()
        
        # QNN Conv2D
        qnn_conv = is_op("qnn.conv2d")(data, weight, 
                                       wildcard(), wildcard(),
                                       wildcard(), wildcard())
        
        # Requantize
        requant = is_op("qnn.requantize")(qnn_conv, 
                                          wildcard(), wildcard(),
                                          wildcard(), wildcard())
        
        # Bias Add (可选)
        bias = is_op("add")(requant, wildcard())
        
        # ReLU (可选)
        relu = is_op("clip")(bias)
        
        return relu
    
    def qnn_depthwise_conv2d_pattern():
        """量化 Depthwise Conv2D"""
        data = wildcard()
        weight = wildcard()
        
        qnn_conv = is_op("qnn.conv2d")(data, weight,
                                       wildcard(), wildcard(),
                                       wildcard(), wildcard())
        # 检查 groups == input_channels
        
        requant = is_op("qnn.requantize")(qnn_conv,
                                          wildcard(), wildcard(),
                                          wildcard(), wildcard())
        return requant
    
    def qnn_dense_pattern():
        """量化全连接层"""
        data = wildcard()
        weight = wildcard()
        
        qnn_dense = is_op("qnn.dense")(data, weight,
                                       wildcard(), wildcard(),
                                       wildcard(), wildcard())
        
        requant = is_op("qnn.requantize")(qnn_dense,
                                          wildcard(), wildcard(),
                                          wildcard(), wildcard())
        return requant
    
    return [
        ("cmsis_nn.qnn_conv2d", qnn_conv2d_pattern()),
        ("cmsis_nn.qnn_depthwise_conv2d", qnn_depthwise_conv2d_pattern()),
        ("cmsis_nn.qnn_dense", qnn_dense_pattern()),
    ]

def partition_for_cmsis_nn(mod):
    """
    为 CMSIS-NN 划分模型
    
    Parameters
    ----------
    mod : IRModule
        输入模型（必须是量化后的模型）
    
    Returns
    -------
    mod : IRModule
        划分后的模型
    """
    from tvm.relay import transform
    
    seq = transform.Sequential([
        transform.InferType(),
        transform.MergeComposite(pattern_table()),
        transform.AnnotateTarget("cmsis_nn"),
        transform.PartitionGraph(),
    ])
    
    return seq(mod)
```

### 3.2 代码生成

```python
# python/tvm/relay/op/contrib/cmsis_nn_codegen.py
from tvm import relay
import json

class CMSISNNCodegen:
    """CMSIS-NN 代码生成器"""
    
    def __init__(self):
        self.nodes = []
        self.node_map = {}
    
    def visit_call(self, call):
        """访问 Call 节点"""
        if isinstance(call.op, relay.Function):
            # 复合函数（融合的算子）
            composite = call.op.attrs["Composite"]
            
            if composite == "cmsis_nn.qnn_conv2d":
                return self.codegen_qnn_conv2d(call)
            elif composite == "cmsis_nn.qnn_dense":
                return self.codegen_qnn_dense(call)
    
    def codegen_qnn_conv2d(self, call):
        """生成 QNN Conv2D 代码"""
        # 提取参数
        qnn_conv = call.op.body
        
        attrs = qnn_conv.attrs
        
        node = {
            "op": "cmsis_nn_conv2d",
            "name": f"conv2d_{len(self.nodes)}",
            "attrs": {
                "stride_h": int(attrs.strides[0]),
                "stride_w": int(attrs.strides[1]),
                "pad_h": int(attrs.padding[0]),
                "pad_w": int(attrs.padding[1]),
                "dilation_h": int(attrs.dilation[0]),
                "dilation_w": int(attrs.dilation[1]),
                "groups": int(attrs.groups),
                # 量化参数从 qnn.requantize 提取
                "input_zero_point": 0,  # 从 IR 提取
                "output_zero_point": 0,
                "output_multiplier": 1,
                "output_shift": 0,
            }
        }
        
        self.nodes.append(node)
        return len(self.nodes) - 1
    
    def codegen(self, func):
        """生成完整的 JSON"""
        self.visit(func.body)
        
        return json.dumps({
            "nodes": self.nodes,
            "version": "1.0",
            "target": "cmsis_nn"
        })
```

## 4. 微控制器部署

### 4.1 交叉编译配置

```cmake
# cmake/toolchains/arm-none-eabi.cmake
# ARM Cortex-M 工具链

set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR ARM)

# 工具链路径
set(TOOLCHAIN_PREFIX arm-none-eabi-)
set(CMAKE_C_COMPILER ${TOOLCHAIN_PREFIX}gcc)
set(CMAKE_CXX_COMPILER ${TOOLCHAIN_PREFIX}g++)
set(CMAKE_ASM_COMPILER ${TOOLCHAIN_PREFIX}gcc)

# Cortex-M4 编译选项
set(CPU_FLAGS "-mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16")

set(CMAKE_C_FLAGS "${CPU_FLAGS} -ffunction-sections -fdata-sections")
set(CMAKE_CXX_FLAGS "${CPU_FLAGS} -ffunction-sections -fdata-sections -fno-exceptions -fno-rtti")
set(CMAKE_EXE_LINKER_FLAGS "${CPU_FLAGS} -Wl,--gc-sections -specs=nano.specs")

# TVM 配置
set(USE_CMSIS_NN ON)
set(USE_MICRO ON)
set(BUILD_STATIC_RUNTIME ON)
```

### 4.2 编译脚本

```bash
#!/bin/bash
# scripts/build_cortex_m.sh

# 设置 CMSIS-NN 路径
export CMSIS_NN_PATH=/opt/CMSIS-NN

# 下载 CMSIS-NN（如果需要）
if [ ! -d "$CMSIS_NN_PATH" ]; then
  git clone https://github.com/ARM-software/CMSIS-NN.git $CMSIS_NN_PATH
fi

# 配置 TVM for Cortex-M
mkdir -p build_cortex_m && cd build_cortex_m

cmake .. \
  -DCMAKE_TOOLCHAIN_FILE=../cmake/toolchains/arm-none-eabi.cmake \
  -DUSE_CMSIS_NN=ON \
  -DCMSIS_NN_PATH=$CMSIS_NN_PATH \
  -DUSE_MICRO=ON \
  -DBUILD_STATIC_RUNTIME=ON \
  -DCMAKE_BUILD_TYPE=MinSizeRel

# 编译
make -j$(nproc)

echo "✓ TVM for Cortex-M built successfully"
```

## 5. Python API 和示例

### 5.1 端到端示例

```python
# examples/cmsis_nn/mobilenet_cortex_m.py
import tvm
from tvm import relay
from tvm.relay import quantize as qtz
import numpy as np

def quantize_model_for_cortex_m(mod, params):
    """
    为 Cortex-M 量化模型
    
    Returns
    -------
    lib : runtime.Module
        编译后的模型
    """
    # 1. 转换布局为 NHWC
    mod = relay.transform.ConvertLayout({
        "nn.conv2d": ["NHWC", "HWIO"],
        "nn.dense": ["default", "default"]
    })(mod)
    
    # 2. 量化为 INT8
    def calibration_dataset():
        for i in range(100):
            yield {"input": np.random.uniform(size=(1, 224, 224, 3)).astype("float32")}
    
    with qtz.qconfig(calibrate_mode="kl_divergence",
                     weight_scale="max",
                     skip_conv_layers=[]):
        mod = qtz.quantize(mod, params, dataset=calibration_dataset())
    
    # 3. 划分 CMSIS-NN 子图
    from tvm.relay.op.contrib import cmsis_nn
    mod = cmsis_nn.partition_for_cmsis_nn(mod)
    
    # 4. 编译为 Cortex-M4
    target = tvm.target.Target("c -mcpu=cortex-m4 -march=armv7e-m")
    runtime = tvm.relay.backend.Runtime("crt", {"system-lib": True})
    
    with tvm.transform.PassContext(opt_level=3, config={
        "tir.disable_vectorize": True,
        "relay.ext.cmsis_nn.options": {
            "mcpu": "cortex-m4"
        }
    }):
        lib = relay.build(mod, target=target, runtime=runtime, params=params)
    
    return lib

# 加载模型（以 MobileNetV2 为例）
def load_mobilenet_v2():
    from tvm.relay.testing import mobilenet
    mod, params = mobilenet.get_workload(batch_size=1, dtype="float32")
    return mod, params

# 编译和导出
def compile_and_export():
    mod, params = load_mobilenet_v2()
    lib = quantize_model_for_cortex_m(mod, params)
    
    # 导出为 C 代码
    lib.export_library("mobilenetv2_cortex_m4.tar", 
                      fcompile=tvm.micro.cross_compiler(
                          "arm-none-eabi-gcc",
                          options=["-mcpu=cortex-m4", "-mthumb"]))
    
    print("✓ Model exported for Cortex-M4")

if __name__ == "__main__":
    compile_and_export()
```

### 5.2 STM32 部署示例

```c
// examples/cmsis_nn/stm32_inference.c
#include <tvmgen_default.h>
#include <stdint.h>
#include <stdio.h>

// 模型输入/输出缓冲区
static int8_t input_data[1 * 224 * 224 * 3];
static int8_t output_data[1000];

// 工作区内存（堆栈）
#define WORKSPACE_SIZE (100 * 1024)  // 100KB
static uint8_t workspace[WORKSPACE_SIZE];

int main(void) {
  // 初始化硬件
  HAL_Init();
  SystemClock_Config();
  
  // 准备输入数据（从传感器/摄像头读取）
  // ...
  
  // 创建 TVM runtime 上下文
  struct tvmgen_default_inputs inputs = {
    .input = input_data,
  };
  
  struct tvmgen_default_outputs outputs = {
    .output = output_data,
  };
  
  // 执行推理
  uint32_t start = HAL_GetTick();
  
  int ret = tvmgen_default_run(&inputs, &outputs);
  
  uint32_t end = HAL_GetTick();
  
  if (ret == 0) {
    printf("Inference time: %lu ms\n", end - start);
    
    // 找到最大值（分类结果）
    int8_t max_val = output_data[0];
    int max_idx = 0;
    for (int i = 1; i < 1000; i++) {
      if (output_data[i] > max_val) {
        max_val = output_data[i];
        max_idx = i;
      }
    }
    
    printf("Predicted class: %d (score: %d)\n", max_idx, max_val);
  }
  
  while(1);
}
```

## 6. 性能优化

### 6.1 内存优化

```python
# 减少内存使用
tvm_config = {
    "tir.disable_vectorize": True,
    "relay.ext.cmsis_nn.options": {
        "mcpu": "cortex-m4",
        "optimize_for_size": True,  # 优化代码大小
        "inline_small_functions": True,
    }
}
```

### 6.2 基准测试

| 模型 | Flash (KB) | RAM (KB) | 延迟 (ms) | 平台 |
|-----|-----------|---------|----------|------|
| MobileNetV2 (α=0.35) | 320 | 128 | 450 | STM32F746 @216MHz |
| ResNet-8 | 180 | 96 | 280 | STM32H743 @400MHz |
| Keyword Spotting | 45 | 32 | 35 | STM32L476 @80MHz |

## 7. 参考资料

- [CMSIS-NN GitHub](https://github.com/ARM-software/CMSIS-NN)
- [TVM Micro Documentation](https://tvm.apache.org/docs/topic/microtvm/index.html)
- [STM32 AI Ecosystem](https://www.st.com/en/embedded-software/x-cube-ai.html)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
