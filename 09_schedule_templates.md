# 09. ARM 调度模板库

## 概述

TVM 调度模板提供了针对特定算子和硬件平台的预定义优化策略。本文档介绍 ARM 平台的调度模板库，包括 Conv2D、MatMul、Pooling 等核心算子的优化模板。

## 1. 调度模板架构

### 1.1 模板层次结构

```
ARM Schedule Templates
├── Generic Templates (通用模板)
│   ├── spatial_pack - 空间分块
│   ├── reduce_split - 归约轴分割
│   └── vectorize_inner - 内层向量化
├── Conv2D Templates
│   ├── direct_simd - Direct + NEON
│   ├── im2col_gemm - Im2Col + GEMM
│   ├── winograd - Winograd 快速卷积
│   └── depthwise - Depthwise 专用
├── MatMul Templates
│   ├── blocked_gemm - 分块 GEMM
│   ├── outer_product - 外积法
│   └── batch_gemm - 批量 GEMM
└── Pooling Templates
    ├── spatial_pack_pool
    └── vectorized_pool
```

### 1.2 模板注册机制

```python
# python/tvm/topi/arm_cpu/schedule_templates.py
"""ARM CPU 调度模板注册系统"""
from tvm import te, autotvm
from tvm.autotvm.task.space import SplitEntity, OtherOptionEntity

# 全局模板注册表
_ARM_SCHEDULE_TEMPLATES = {}

def register_schedule_template(name):
    """装饰器：注册调度模板"""
    def decorator(func):
        _ARM_SCHEDULE_TEMPLATES[name] = func
        return func
    return decorator

def get_schedule_template(name):
    """获取已注册的调度模板"""
    if name not in _ARM_SCHEDULE_TEMPLATES:
        raise ValueError(f"Schedule template '{name}' not found")
    return _ARM_SCHEDULE_TEMPLATES[name]

def list_schedule_templates():
    """列出所有可用模板"""
    return list(_ARM_SCHEDULE_TEMPLATES.keys())
```

## 2. Conv2D 调度模板

### 2.1 Direct SIMD 模板

```python
# python/tvm/topi/arm_cpu/conv2d_templates.py
@register_schedule_template("arm_cpu.conv2d_nchw.direct_simd")
@autotvm.template("arm_cpu/conv2d_nchw_direct")
def conv2d_nchw_direct_template(cfg, data, kernel, strides, padding, dilation, out_dtype):
    """
    Direct Conv2D 调度模板（NCHW 布局）
    
    可调参数：
    - tile_n: batch 分块大小
    - tile_c: 输出通道分块大小
    - tile_h, tile_w: 空间维度分块大小
    - tile_rc: 输入通道分块大小
    - unroll_kw: 是否展开 kernel width
    """
    batch, in_channel, in_h, in_w = data.shape
    out_channel, _, k_h, k_w = kernel.shape
    
    # 计算输出形状
    out_h = (in_h + 2 * padding[0] - k_h) // strides[0] + 1
    out_w = (in_w + 2 * padding[1] - k_w) // strides[1] + 1
    
    # Padding
    if padding[0] > 0 or padding[1] > 0:
        data_pad = tvm.topi.nn.pad(data, [0, 0, padding[0], padding[1]])
    else:
        data_pad = data
    
    # Convolution
    rc = te.reduce_axis((0, in_channel), name="rc")
    rh = te.reduce_axis((0, k_h), name="rh")
    rw = te.reduce_axis((0, k_w), name="rw")
    
    conv = te.compute(
        (batch, out_channel, out_h, out_w),
        lambda n, c, h, w: te.sum(
            data_pad[n, rc, h * strides[0] + rh, w * strides[1] + rw].astype(out_dtype) *
            kernel[c, rc, rh, rw].astype(out_dtype),
            axis=[rc, rh, rw]
        ),
        name="conv2d"
    )
    
    # 创建调度
    s = te.create_schedule(conv.op)
    
    # ========== 配置空间定义 ==========
    
    # Spatial axes split factors
    cfg.define_split("tile_n", batch, num_outputs=2)
    cfg.define_split("tile_c", out_channel, num_outputs=4)
    cfg.define_split("tile_h", out_h, num_outputs=2)
    cfg.define_split("tile_w", out_w, num_outputs=2)
    
    # Reduction axes split factors
    cfg.define_split("tile_rc", in_channel, num_outputs=2)
    cfg.define_split("tile_rh", k_h, num_outputs=1)
    cfg.define_split("tile_rw", k_w, num_outputs=1)
    
    # Unroll and vectorize
    cfg.define_knob("unroll_kw", [True, False])
    cfg.define_knob("auto_unroll_max_step", [0, 512, 1500])
    cfg.define_knob("unroll_explicit", [True, False])
    
    # ========== 应用调度 ==========
    
    n, c, h, w = s[conv].op.axis
    rc, rh, rw = s[conv].op.reduce_axis
    
    # Split axes
    bn, tn = cfg["tile_n"].apply(s, conv, n)
    bc, tc, ic, cc = cfg["tile_c"].apply(s, conv, c)
    bh, th = cfg["tile_h"].apply(s, conv, h)
    bw, tw = cfg["tile_w"].apply(s, conv, w)
    
    brc, trc = cfg["tile_rc"].apply(s, conv, rc)
    
    # Reorder
    s[conv].reorder(bn, bc, bh, bw, brc, tn, tc, th, tw, trc, ic, rh, rw, cc)
    
    # Parallel
    s[conv].parallel(bc)
    
    # Vectorize
    s[conv].vectorize(cc)
    
    # Unroll
    if cfg["unroll_kw"].val:
        s[conv].unroll(rw)
    
    s[conv].pragma(bc, "auto_unroll_max_step", cfg["auto_unroll_max_step"].val)
    s[conv].pragma(bc, "unroll_explicit", cfg["unroll_explicit"].val)
    
    return s, [data, kernel, conv]
```

### 2.2 Im2Col + GEMM 模板

```python
@register_schedule_template("arm_cpu.conv2d_nhwc.im2col_gemm")
@autotvm.template("arm_cpu/conv2d_nhwc_im2col")
def conv2d_nhwc_im2col_template(cfg, data, kernel, strides, padding, dilation, out_dtype):
    """
    Im2Col + GEMM Conv2D 模板（NHWC 布局）
    
    可调参数：
    - bn: batch 分块
    - bh, bw: 空间分块
    - bc: 输出通道分块
    - bk: reduction 分块
    """
    batch, in_h, in_w, in_channel = data.shape
    out_channel, k_h, k_w, _ = kernel.shape
    
    out_h = (in_h + 2 * padding[0] - k_h) // strides[0] + 1
    out_w = (in_w + 2 * padding[1] - k_w) // strides[1] + 1
    
    # Padding
    data_pad = tvm.topi.nn.pad(data, [0, padding[0], padding[1], 0])
    
    # Im2Col
    im2col = te.compute(
        (batch, out_h, out_w, k_h, k_w, in_channel),
        lambda n, h, w, kh, kw, c: 
            data_pad[n, h * strides[0] + kh, w * strides[1] + kw, c],
        name="im2col"
    )
    
    # Reshape for GEMM
    # im2col: (N, H, W, KH, KW, IC) -> (N*H*W, KH*KW*IC)
    # kernel: (OC, KH, KW, IC) -> (OC, KH*KW*IC)
    
    k = te.reduce_axis((0, k_h * k_w * in_channel), name="k")
    output = te.compute(
        (batch, out_h, out_w, out_channel),
        lambda n, h, w, oc: te.sum(
            im2col[n, h, w, k // (k_w * in_channel), (k // in_channel) % k_w, k % in_channel].astype(out_dtype) *
            kernel[oc, k // (k_w * in_channel), (k // in_channel) % k_w, k % in_channel].astype(out_dtype),
            axis=k
        ),
        name="conv2d"
    )
    
    s = te.create_schedule(output.op)
    
    # ========== 配置空间 ==========
    
    cfg.define_split("tile_n", batch, num_outputs=2)
    cfg.define_split("tile_h", out_h, num_outputs=2)
    cfg.define_split("tile_w", out_w, num_outputs=2)
    cfg.define_split("tile_c", out_channel, num_outputs=3)
    cfg.define_split("tile_k", k_h * k_w * in_channel, num_outputs=3)
    
    # ========== 应用调度 ==========
    
    # Cache for locality
    AA = s.cache_read(im2col, "local", [output])
    WW = s.cache_read(kernel, "local", [output])
    CC = s.cache_write(output, "local")
    
    n, h, w, c = s[output].op.axis
    
    # Split
    bn, tn = cfg["tile_n"].apply(s, output, n)
    bh, th = cfg["tile_h"].apply(s, output, h)
    bw, tw = cfg["tile_w"].apply(s, output, w)
    bc, tc, ic = cfg["tile_c"].apply(s, output, c)
    
    # Reorder outer loops
    s[output].reorder(bn, bh, bw, bc, tn, th, tw, tc, ic)
    
    # Parallel
    s[output].parallel(bc)
    
    # Compute at
    s[CC].compute_at(s[output], tc)
    
    # Inner GEMM
    n, h, w, c = s[CC].op.axis
    k, = s[CC].op.reduce_axis
    
    bk, tk, ik = cfg["tile_k"].apply(s, CC, k)
    s[CC].reorder(n, h, w, c, bk, tk, ik)
    
    # Vectorize
    s[CC].vectorize(ik)
    
    # Cache loads
    s[AA].compute_at(s[CC], bk)
    s[WW].compute_at(s[CC], bk)
    
    # Im2Col inline
    s[im2col].compute_inline()
    
    return s, [data, kernel, output]
```

### 2.3 Winograd 模板

```python
@register_schedule_template("arm_cpu.conv2d_winograd")
@autotvm.template("arm_cpu/conv2d_winograd")
def conv2d_winograd_template(cfg, data, kernel, strides, padding, dilation, 
                             out_dtype, tile_size=2):
    """
    Winograd F(2x2, 3x3) 快速卷积模板
    
    适用条件：
    - 3x3 kernel
    - stride = 1
    - 无 dilation
    
    可调参数：
    - bna: batch tile
    - bP, bQ: 空间 tile
    - bK: 输出通道 tile
    - bC: 输入通道 tile
    """
    assert strides[0] == 1 and strides[1] == 1
    assert kernel.shape[1] == 3 and kernel.shape[2] == 3
    
    batch, in_h, in_w, in_channel = data.shape
    out_channel, _, _, _ = kernel.shape
    
    out_h = in_h + 2 * padding[0] - 2
    out_w = in_w + 2 * padding[1] - 2
    
    # Number of tiles
    P = (out_h + tile_size - 1) // tile_size
    Q = (out_w + tile_size - 1) // tile_size
    
    alpha = tile_size + 3 - 1  # 4 for F(2x2, 3x3)
    
    # Winograd transforms (defined elsewhere)
    U = winograd_transform_kernel(kernel, tile_size)  # (alpha, alpha, OC, IC)
    V = winograd_transform_input(data, tile_size, padding)  # (alpha, alpha, N, P, Q, IC)
    
    # Batched GEMM
    ci = te.reduce_axis((0, in_channel), name="ci")
    M = te.compute(
        (alpha, alpha, batch, P, Q, out_channel),
        lambda eps, nu, n, p, q, co: te.sum(
            V[eps, nu, n, p, q, ci] * U[eps, nu, co, ci],
            axis=ci
        ),
        name="bgemm"
    )
    
    # Inverse transform
    output = winograd_inverse_transform(M, tile_size)
    
    s = te.create_schedule(output.op)
    
    # ========== 配置空间 ==========
    
    cfg.define_split("tile_bna", batch, num_outputs=2)
    cfg.define_split("tile_P", P, num_outputs=2)
    cfg.define_split("tile_Q", Q, num_outputs=2)
    cfg.define_split("tile_K", out_channel, num_outputs=3)
    cfg.define_split("tile_C", in_channel, num_outputs=2)
    
    # ========== 调度 Batched GEMM ==========
    
    eps, nu, n, p, q, co = s[M].op.axis
    ci, = s[M].op.reduce_axis
    
    # Split
    bna, tna = cfg["tile_bna"].apply(s, M, n)
    bP, tP = cfg["tile_P"].apply(s, M, p)
    bQ, tQ = cfg["tile_Q"].apply(s, M, q)
    bK, tK, iK = cfg["tile_K"].apply(s, M, co)
    bC, tC = cfg["tile_C"].apply(s, M, ci)
    
    # Reorder
    s[M].reorder(eps, nu, bna, bP, bQ, bK, bC, tna, tP, tQ, tK, tC, iK)
    
    # Parallel
    s[M].parallel(bna)
    s[M].parallel(bP)
    
    # Vectorize
    s[M].vectorize(iK)
    
    return s, [data, kernel, output]
```

## 3. MatMul 调度模板

### 3.1 分块 GEMM 模板

```python
@register_schedule_template("arm_cpu.matmul_blocked")
@autotvm.template("arm_cpu/matmul")
def matmul_template(cfg, A, B, out_dtype="float32"):
    """
    分块矩阵乘法模板
    
    可调参数：
    - bn, bm, bk: 三个维度的分块大小
    - vlen: 向量化长度
    """
    M, K = A.shape
    K, N = B.shape
    
    k = te.reduce_axis((0, K), name="k")
    C = te.compute(
        (M, N),
        lambda i, j: te.sum(A[i, k].astype(out_dtype) * B[k, j].astype(out_dtype), axis=k),
        name="C"
    )
    
    s = te.create_schedule(C.op)
    
    # ========== 配置空间 ==========
    
    # 分块因子
    cfg.define_split("tile_m", M, num_outputs=3, filter=lambda x: x.size[-1] <= 32)
    cfg.define_split("tile_n", N, num_outputs=3, filter=lambda x: x.size[-1] <= 32)
    cfg.define_split("tile_k", K, num_outputs=2)
    
    # 向量化长度
    cfg.define_knob("vlen", [4, 8, 16])
    
    # 展开策略
    cfg.define_knob("auto_unroll_max_step", [0, 512, 1500])
    
    # ========== 应用调度 ==========
    
    AA = s.cache_read(A, "local", [C])
    BB = s.cache_read(B, "local", [C])
    CC = s.cache_write(C, "local")
    
    i, j = s[C].op.axis
    
    # Split M dimension
    mo, mi, mii = cfg["tile_m"].apply(s, C, i)
    
    # Split N dimension
    jo, ji, jii = cfg["tile_n"].apply(s, C, j)
    
    # Vectorize innermost
    jii_outer, jii_inner = s[C].split(jii, factor=cfg["vlen"].val)
    
    # Reorder
    s[C].reorder(mo, jo, mi, ji, mii, jii_outer, jii_inner)
    
    # Parallel
    s[C].parallel(mo)
    s[C].parallel(jo)
    
    # Vectorize
    s[C].vectorize(jii_inner)
    
    # Compute CC at mi
    s[CC].compute_at(s[C], ji)
    
    # Split reduction
    i_c, j_c = s[CC].op.axis
    k_c, = s[CC].op.reduce_axis
    ko, ki = cfg["tile_k"].apply(s, CC, k_c)
    
    s[CC].reorder(i_c, j_c, ko, ki)
    s[CC].vectorize(j_c)
    s[CC].unroll(ki)
    
    # Cache reads
    s[AA].compute_at(s[CC], ko)
    s[BB].compute_at(s[CC], ko)
    
    # Unroll hint
    s[C].pragma(mo, "auto_unroll_max_step", cfg["auto_unroll_max_step"].val)
    
    return s, [A, B, C]
```

### 3.2 Batch MatMul 模板

```python
@register_schedule_template("arm_cpu.batch_matmul")
@autotvm.template("arm_cpu/batch_matmul")
def batch_matmul_template(cfg, A, B, out_dtype="float32"):
    """
    批量矩阵乘法模板
    
    输入：
    - A: (B, M, K)
    - B: (B, K, N)
    
    输出：
    - C: (B, M, N)
    """
    B, M, K = A.shape
    _, _, N = B.shape
    
    k = te.reduce_axis((0, K), name="k")
    C = te.compute(
        (B, M, N),
        lambda b, i, j: te.sum(
            A[b, i, k].astype(out_dtype) * B[b, k, j].astype(out_dtype), 
            axis=k
        ),
        name="C"
    )
    
    s = te.create_schedule(C.op)
    
    # ========== 配置空间 ==========
    
    cfg.define_split("tile_b", B, num_outputs=2)
    cfg.define_split("tile_m", M, num_outputs=2)
    cfg.define_split("tile_n", N, num_outputs=3)
    cfg.define_split("tile_k", K, num_outputs=2)
    
    # ========== 应用调度 ==========
    
    b, i, j = s[C].op.axis
    k, = s[C].op.reduce_axis
    
    # Split batch
    bo, bi = cfg["tile_b"].apply(s, C, b)
    
    # Split spatial
    io, ii = cfg["tile_m"].apply(s, C, i)
    jo, ji, jii = cfg["tile_n"].apply(s, C, j)
    
    # Split reduction
    ko, ki = cfg["tile_k"].apply(s, C, k)
    
    # Reorder
    s[C].reorder(bo, io, jo, bi, ko, ii, ji, ki, jii)
    
    # Parallel batch
    s[C].parallel(bo)
    s[C].parallel(io)
    
    # Vectorize
    s[C].vectorize(jii)
    
    return s, [A, B, C]
```

## 4. Depthwise Conv2D 模板

```python
@register_schedule_template("arm_cpu.depthwise_conv2d")
@autotvm.template("arm_cpu/depthwise_conv2d_nhwc")
def depthwise_conv2d_template(cfg, data, kernel, strides, padding, dilation, out_dtype):
    """
    Depthwise Convolution 专用模板（NHWC）
    
    特点：
    - 每个输入通道独立卷积
    - 无需大量内存
    - NEON 友好
    """
    batch, in_h, in_w, in_channel = data.shape
    filter_h, filter_w, _, channel_mult = kernel.shape
    
    out_h = (in_h + 2 * padding[0] - filter_h) // strides[0] + 1
    out_w = (in_w + 2 * padding[1] - filter_w) // strides[1] + 1
    out_channel = in_channel * channel_mult
    
    # Padding
    data_pad = tvm.topi.nn.pad(data, [0, padding[0], padding[1], 0])
    
    # Depthwise convolution
    rh = te.reduce_axis((0, filter_h), name="rh")
    rw = te.reduce_axis((0, filter_w), name="rw")
    
    output = te.compute(
        (batch, out_h, out_w, out_channel),
        lambda n, h, w, c: te.sum(
            data_pad[n, h * strides[0] + rh, w * strides[1] + rw, c // channel_mult].astype(out_dtype) *
            kernel[rh, rw, c // channel_mult, c % channel_mult].astype(out_dtype),
            axis=[rh, rw]
        ),
        name="depthwise_conv2d"
    )
    
    s = te.create_schedule(output.op)
    
    # ========== 配置空间 ==========
    
    cfg.define_split("tile_n", batch, num_outputs=2)
    cfg.define_split("tile_h", out_h, num_outputs=3)
    cfg.define_split("tile_w", out_w, num_outputs=3)
    cfg.define_split("tile_c", out_channel, num_outputs=3)
    
    cfg.define_knob("unroll_kh", [True, False])
    cfg.define_knob("unroll_kw", [True, False])
    
    # ========== 应用调度 ==========
    
    n, h, w, c = s[output].op.axis
    rh, rw = s[output].op.reduce_axis
    
    # Split
    bn, tn = cfg["tile_n"].apply(s, output, n)
    bh, mh, th = cfg["tile_h"].apply(s, output, h)
    bw, mw, tw = cfg["tile_w"].apply(s, output, w)
    bc, mc, tc = cfg["tile_c"].apply(s, output, c)
    
    # Reorder
    s[output].reorder(bn, bh, bw, bc, tn, mh, mw, mc, th, tw, rh, rw, tc)
    
    # Parallel
    s[output].parallel(bn)
    fused = s[output].fuse(bh, bw)
    s[output].parallel(fused)
    
    # Vectorize
    s[output].vectorize(tc)
    
    # Unroll kernel
    if cfg["unroll_kh"].val:
        s[output].unroll(rh)
    if cfg["unroll_kw"].val:
        s[output].unroll(rw)
    
    return s, [data, kernel, output]
```

## 5. 模板使用示例

### 5.1 手动应用模板

```python
# examples/schedule_templates/apply_template.py
import tvm
from tvm import te, autotvm
from tvm.topi.arm_cpu import conv2d_nchw_direct_template

# 定义输入
batch, in_channel, in_h, in_w = 1, 64, 56, 56
out_channel, k_h, k_w = 128, 3, 3

data = te.placeholder((batch, in_channel, in_h, in_w), dtype="float32", name="data")
kernel = te.placeholder((out_channel, in_channel, k_h, k_w), dtype="float32", name="kernel")

# 创建配置
cfg = autotvm.ConfigSpace()

# 应用模板
s, args = conv2d_nchw_direct_template(cfg, data, kernel, 
                                      strides=(1, 1), 
                                      padding=(1, 1),
                                      dilation=(1, 1),
                                      out_dtype="float32")

# 编译
target = "llvm -mcpu=cortex-a72 -mattr=+neon"
func = tvm.build(s, args, target=target, name="conv2d")

# 查看生成的代码
print(tvm.lower(s, args, simple_mode=True))
```

### 5.2 配合 AutoTVM 使用

```python
# examples/schedule_templates/autotvm_tuning.py
import tvm
from tvm import autotvm
from tvm.topi.arm_cpu import conv2d_nchw_direct_template

# 定义 tuning task
task = autotvm.task.create(
    "arm_cpu/conv2d_nchw_direct",
    args=(data, kernel, (1, 1), (1, 1), (1, 1), "float32"),
    target="llvm -mcpu=cortex-a72 -mattr=+neon"
)

# 配置 tuner
tuner = autotvm.tuner.XGBTuner(task)

# 开始 tuning
tuner.tune(
    n_trial=1000,
    measure_option=autotvm.measure_option(
        builder=autotvm.LocalBuilder(),
        runner=autotvm.LocalRunner(number=10, repeat=3, timeout=4)
    ),
    callbacks=[autotvm.callback.log_to_file("conv2d_tuning.log")]
)

# 应用最佳配置
with autotvm.apply_history_best("conv2d_tuning.log"):
    with tvm.target.Target("llvm -mcpu=cortex-a72 -mattr=+neon"):
        s, args = conv2d_nchw_direct_template.fget_compute(data, kernel, (1, 1), (1, 1), (1, 1), "float32")
        func = tvm.build(s, args, name="conv2d_optimized")
```

## 6. 模板库管理

### 6.1 模板配置文件

```json
{
  "arm_cpu_templates": {
    "conv2d": {
      "nchw_direct": {
        "applicable": {
          "layout": "NCHW",
          "kernel_size": [1, 3, 5, 7],
          "stride": [1, 2]
        },
        "default_config": {
          "tile_n": [1, 1],
          "tile_c": [1, 8, 4, 4],
          "tile_h": [4, 8],
          "tile_w": [4, 8],
          "tile_rc": [8, 8]
        }
      },
      "nhwc_im2col": {
        "applicable": {
          "layout": "NHWC",
          "kernel_size": [3, 5, 7],
          "stride": [1, 2]
        }
      },
      "winograd": {
        "applicable": {
          "layout": "NHWC",
          "kernel_size": [3],
          "stride": [1]
        }
      }
    },
    "matmul": {
      "blocked": {
        "applicable": {
          "dtype": ["float32", "float16"]
        },
        "default_config": {
          "tile_m": [4, 8, 4],
          "tile_n": [64, 4, 4],
          "tile_k": [16, 8],
          "vlen": 4
        }
      }
    }
  }
}
```

### 6.2 自动选择模板

```python
# python/tvm/topi/arm_cpu/template_selector.py
def select_best_template(op_name, workload, target):
    """
    根据 workload 自动选择最佳模板
    
    Parameters
    ----------
    op_name : str
        算子名称，如 "conv2d", "matmul"
    workload : tuple
        工作负载参数
    target : Target
        目标平台
    
    Returns
    -------
    template : callable
        选中的调度模板
    """
    if op_name == "conv2d":
        layout, kernel_size, stride = workload[:3]
        
        # Winograd 优先（3x3, stride=1）
        if kernel_size == (3, 3) and stride == (1, 1) and layout == "NHWC":
            return conv2d_winograd_template
        
        # Im2Col + GEMM（大 kernel）
        if kernel_size[0] >= 5 and layout == "NHWC":
            return conv2d_nhwc_im2col_template
        
        # Direct SIMD（默认）
        return conv2d_nchw_direct_template
    
    elif op_name == "matmul":
        return matmul_template
    
    else:
        raise ValueError(f"Unknown operator: {op_name}")
```

## 7. 参考资料

- [TVM AutoTVM Tutorial](https://tvm.apache.org/docs/how_to/tune_with_autotvm/index.html)
- [Schedule Primitives](https://tvm.apache.org/docs/reference/api/python/te.html#schedule-primitives)
- [Halide Scheduling Tutorial](https://halide-lang.org/tutorials/)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18  
**维护者**: TVM ARM Support Team
