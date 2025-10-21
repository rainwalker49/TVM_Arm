# 模块5：硬件架构与优化

## 一、CPU 架构

### 1. 现代 CPU 的层次结构和特性

**答案：**

**1. CPU 核心组成：**

```
CPU Core
├── 控制单元 (Control Unit)
├── 算术逻辑单元 (ALU)
├── 浮点单元 (FPU)
├── SIMD 单元 (SSE/AVX/NEON)
├── L1 Cache (指令 + 数据)
└── 寄存器文件
```

**2. 缓存层次：**

| 层级 | 大小 | 延迟 | 带宽 | 共享范围 |
|------|------|------|------|----------|
| L1 Cache | 32-64 KB | 4 cycles | ~1 TB/s | 单核 |
| L2 Cache | 256-512 KB | 12 cycles | ~500 GB/s | 单核 |
| L3 Cache | 8-64 MB | 40 cycles | ~300 GB/s | 多核共享 |
| DRAM | 8-128 GB | 200 cycles | ~50 GB/s | 全系统 |

**3. ARM Cortex-A 系列：**

```cpp
// Cortex-A76 特性
- 乱序执行 (Out-of-Order)
- 8 路超标量
- 分支预测
- NEON SIMD (128-bit)
- 64 KB L1 Cache (I + D)
- 512 KB L2 Cache

// big.LITTLE 架构
Big Core (Cortex-A76): 高性能，高功耗
LITTLE Core (Cortex-A55): 低性能，低功耗

// 动态调度
void process_data(float *data, int size) {
    // 根据负载动态迁移到 big/LITTLE core
    if (size > THRESHOLD) {
        set_cpu_affinity(BIG_CORE);  // 大任务用大核
    } else {
        set_cpu_affinity(LITTLE_CORE);  // 小任务用小核
    }
}
```

**4. x86 架构特性：**

```cpp
// Intel Core i9 特性
- AVX-512: 512-bit SIMD (16×float32)
- 超线程 (Hyper-Threading)
- Turbo Boost: 动态超频
- Smart Cache: 共享 L3

// AVX-512 示例
#include <immintrin.h>

void vector_add_avx512(float *a, float *b, float *c, int n) {
    for (int i = 0; i < n; i += 16) {
        __m512 va = _mm512_load_ps(&a[i]);
        __m512 vb = _mm512_load_ps(&b[i]);
        __m512 vc = _mm512_add_ps(va, vb);
        _mm512_store_ps(&c[i], vc);
    }
}
// 性能: 16× 标量计算
```

---

### 2. SIMD 指令集（SSE/AVX/NEON）的使用

**答案：**

**1. x86 SIMD 演进：**

| 指令集 | 向量宽度 | float32 | 年份 | 典型 CPU |
|--------|----------|---------|------|----------|
| SSE | 128-bit | 4 | 1999 | Pentium III |
| AVX | 256-bit | 8 | 2011 | Sandy Bridge |
| AVX-512 | 512-bit | 16 | 2016 | Skylake-X |

**2. ARM NEON：**

```cpp
#include <arm_neon.h>

// 向量加法
void neon_add(float *a, float *b, float *c, int n) {
    int i;
    for (i = 0; i <= n - 4; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);  // 加载 4 个 float
        float32x4_t vb = vld1q_f32(&b[i]);
        float32x4_t vc = vaddq_f32(va, vb);  // 向量加法
        vst1q_f32(&c[i], vc);                // 存储结果
    }
    // 处理剩余元素
    for (; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

// ReLU 激活
void neon_relu(float *data, int n) {
    float32x4_t zero = vdupq_n_f32(0.0f);
    for (int i = 0; i <= n - 4; i += 4) {
        float32x4_t v = vld1q_f32(&data[i]);
        v = vmaxq_f32(v, zero);  // max(x, 0)
        vst1q_f32(&data[i], v);
    }
}

// 点积
float neon_dot(float *a, float *b, int n) {
    float32x4_t sum_vec = vdupq_n_f32(0.0f);
    for (int i = 0; i <= n - 4; i += 4) {
        float32x4_t va = vld1q_f32(&a[i]);
        float32x4_t vb = vld1q_f32(&b[i]);
        sum_vec = vmlaq_f32(sum_vec, va, vb);  // FMA: sum += a * b
    }
    // 水平求和
    float32x2_t sum_pair = vadd_f32(vget_low_f32(sum_vec), vget_high_f32(sum_vec));
    return vget_lane_f32(vpadd_f32(sum_pair, sum_pair), 0);
}
```

**3. AVX-2 示例：**

```cpp
#include <immintrin.h>

// 256-bit 向量化矩阵乘法（简化版）
void avx2_matmul(float *A, float *B, float *C, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j += 8) {  // 每次处理 8 个元素
            __m256 sum = _mm256_setzero_ps();
            
            for (int k = 0; k < N; k++) {
                __m256 a = _mm256_set1_ps(A[i * N + k]);  // 广播
                __m256 b = _mm256_load_ps(&B[k * N + j]); // 加载 8 个
                sum = _mm256_fmadd_ps(a, b, sum);         // FMA
            }
            
            _mm256_store_ps(&C[i * N + j], sum);
        }
    }
}

// INT8 量化推理（AVX2 VNNI 扩展）
void avx2_int8_gemm(int8_t *A, int8_t *B, int32_t *C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j += 16) {
            __m256i sum = _mm256_setzero_si256();
            
            for (int k = 0; k < K; k += 4) {
                __m256i a = _mm256_set1_epi32(*(int32_t*)&A[i*K + k]);
                __m256i b = _mm256_load_si256((__m256i*)&B[k*N + j]);
                sum = _mm256_add_epi32(sum, _mm256_maddubs_epi16(a, b));
            }
            
            _mm256_store_si256((__m256i*)&C[i*N + j], sum);
        }
    }
}
```

**4. 性能对比：**

```cpp
// 向量加法基准测试
const int N = 1 << 20;  // 1M 元素

// 标量版本: ~5 ms
for (int i = 0; i < N; i++)
    c[i] = a[i] + b[i];

// NEON 版本: ~1.3 ms (3.8× 加速)
for (int i = 0; i < N; i += 4) {
    float32x4_t va = vld1q_f32(&a[i]);
    float32x4_t vb = vld1q_f32(&b[i]);
    vst1q_f32(&c[i], vaddq_f32(va, vb));
}

// AVX-512 版本: ~0.6 ms (8.3× 加速)
for (int i = 0; i < N; i += 16) {
    __m512 va = _mm512_load_ps(&a[i]);
    __m512 vb = _mm512_load_ps(&b[i]);
    _mm512_store_ps(&c[i], _mm512_add_ps(va, vb));
}
```

---

### 3. CPU 缓存优化技巧

**答案：**

**1. Cache Line 对齐：**

```cpp
// Cache Line 通常为 64 字节
#define CACHE_LINE_SIZE 64

// 避免 False Sharing
struct ThreadData {
    alignas(CACHE_LINE_SIZE) int counter;  // 对齐到 cache line
    char padding[CACHE_LINE_SIZE - sizeof(int)];
};

ThreadData thread_data[NUM_THREADS];  // 每个线程独占 cache line

// 错误示例（False Sharing）
int counters[NUM_THREADS];  // 多个计数器在同一 cache line
#pragma omp parallel for
for (int i = 0; i < NUM_THREADS; i++) {
    counters[i]++;  // 导致 cache line 乒乓，性能下降 10×
}
```

**2. 数据布局优化（AoS vs SoA）：**

```cpp
// Array of Structures (AoS) - 缓存不友好
struct Particle {
    float x, y, z;     // 位置
    float vx, vy, vz;  // 速度
    float mass;
};
Particle particles[N];

// 处理位置（只需 x,y,z，但加载了整个结构）
for (int i = 0; i < N; i++) {
    particles[i].x += particles[i].vx * dt;  // 低效
}

// Structure of Arrays (SoA) - 缓存友好
struct ParticleSystem {
    float x[N], y[N], z[N];
    float vx[N], vy[N], vz[N];
    float mass[N];
};

// 处理位置（连续访问，SIMD 友好）
for (int i = 0; i < N; i++) {
    system.x[i] += system.vx[i] * dt;  // 高效，可向量化
}
```

**3. Blocking/Tiling（分块）：**

```cpp
// 矩阵乘法：优化缓存利用
void matmul_blocked(float *A, float *B, float *C, int N) {
    const int BLOCK = 32;  // 块大小匹配 L1 Cache
    
    for (int ii = 0; ii < N; ii += BLOCK)
        for (int jj = 0; jj < N; jj += BLOCK)
            for (int kk = 0; kk < N; kk += BLOCK)
                // 小块在 L1 Cache 中
                for (int i = ii; i < min(ii+BLOCK, N); i++)
                    for (int j = jj; j < min(jj+BLOCK, N); j++)
                        for (int k = kk; k < min(kk+BLOCK, N); k++)
                            C[i*N + j] += A[i*N + k] * B[k*N + j];
}

// 性能提升: 5-10× (Cache Miss 减少 80%)
```

**4. 预取（Prefetching）：**

```cpp
// 软件预取
void process_with_prefetch(Data *data, int n) {
    for (int i = 0; i < n; i++) {
        // 提前预取下一个元素
        if (i + 8 < n) {
            __builtin_prefetch(&data[i + 8], 0, 1);  // 预取到 L2
        }
        
        process(data[i]);  // 处理当前元素
    }
}

// ARM NEON 预取
void neon_prefetch_process(float *data, int n) {
    for (int i = 0; i < n; i += 4) {
        __pld(&data[i + 16]);  // 预取
        float32x4_t v = vld1q_f32(&data[i]);
        // 处理...
    }
}
```

**5. Loop Interchange（循环交换）：**

```cpp
// 低效：按列访问（Cache Miss 多）
for (int j = 0; j < N; j++)
    for (int i = 0; i < N; i++)
        C[i][j] = A[i][j] + B[i][j];

// 高效：按行访问（连续内存）
for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
        C[i][j] = A[i][j] + B[i][j];

// Cache Miss 率: 列访问 ~80%, 行访问 ~5%
```

**6. 性能分析工具：**

```bash
# Linux perf 分析 Cache
perf stat -e cache-references,cache-misses,L1-dcache-load-misses ./program

# 输出示例
#  1,234,567,890  cache-references
#     12,345,678  cache-misses              #  1.00% of all cache refs
#    123,456,789  L1-dcache-load-misses     # 10.00% of all L1-dcache hits
```

---

## 二、GPU 架构

### 4. GPU 的计算模型（CUDA 为例）

**答案：**

**1. CUDA 层次结构：**

```
Grid (网格)
├── Block 0
│   ├── Thread 0
│   ├── Thread 1
│   └── ...
├── Block 1
│   └── ...
└── ...

每个 Block:
- 最多 1024 个线程
- 共享内存 (Shared Memory)
- 在同一个 SM 上执行

每个 Thread:
- 独立执行
- 私有寄存器
- 访问全局/共享内存
```

**2. 内存层次：**

| 内存类型 | 大小 | 延迟 | 带宽 | 作用域 |
|----------|------|------|------|--------|
| 寄存器 | ~256 KB/SM | 1 cycle | ~20 TB/s | 线程私有 |
| Shared Memory | 48-96 KB/SM | ~30 cycles | ~15 TB/s | Block 共享 |
| L1 Cache | 128 KB/SM | ~30 cycles | ~10 TB/s | Block 共享 |
| L2 Cache | 6 MB | ~200 cycles | ~3 TB/s | 全局 |
| Global Memory | 8-80 GB | ~400 cycles | ~900 GB/s | 全局 |

**3. CUDA Kernel 示例：**

```cuda
// 向量加法
__global__ void vector_add(float *a, float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

// 启动
int n = 1 << 20;
int threads = 256;
int blocks = (n + threads - 1) / threads;
vector_add<<<blocks, threads>>>(d_a, d_b, d_c, n);

// 矩阵乘法（使用 Shared Memory）
__global__ void matmul_shared(float *A, float *B, float *C, int N) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;
    
    float sum = 0.0f;
    
    for (int t = 0; t < N / TILE_SIZE; t++) {
        // 协作加载到 Shared Memory
        As[ty][tx] = A[row * N + t * TILE_SIZE + tx];
        Bs[ty][tx] = B[(t * TILE_SIZE + ty) * N + col];
        __syncthreads();  // 同步
        
        // 计算
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    
    C[row * N + col] = sum;
}
```

**4. Warp 执行模型：**

```cuda
// Warp = 32 个线程同时执行相同指令（SIMT）

// Warp Divergence（分支发散）- 性能杀手
__global__ void divergent_kernel(int *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (data[idx] > 0) {
        // 部分线程执行这里
        data[idx] = data[idx] * 2;
    } else {
        // 其他线程执行这里
        data[idx] = data[idx] + 1;
    }
    // 实际执行时间 = max(分支1, 分支2)，效率降低
}

// 优化：减少分支
__global__ void optimized_kernel(int *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int is_positive = data[idx] > 0;
    // 所有线程执行相同指令
    data[idx] = is_positive ? (data[idx] * 2) : (data[idx] + 1);
}
```

**5. Tensor Core（A100/H100）：**

```cuda
// Tensor Core: 专用矩阵乘法单元
// A100: FP16 输入，FP32 输出，每个 SM 4 个 Tensor Core
// D = A × B + C，其中 A, B 为 16×16 矩阵

#include <mma.h>
using namespace nvcuda;

__global__ void wmma_matmul(half *A, half *B, float *C, int M, int N, int K) {
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int warpN = (blockIdx.y * blockDim.y + threadIdx.y);
    
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    
    wmma::fill_fragment(c_frag, 0.0f);
    
    for (int i = 0; i < K; i += 16) {
        wmma::load_matrix_sync(a_frag, A + warpM * 16 * K + i, K);
        wmma::load_matrix_sync(b_frag, B + i * N + warpN * 16, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);  // 矩阵乘累加
    }
    
    wmma::store_matrix_sync(C + warpM * 16 * N + warpN * 16, c_frag, N, wmma::mem_row_major);
}

// 性能: FP16 GEMM 可达 312 TFLOPS (A100)
```

---

### 5. GPU 性能优化技巧

**答案：**

**1. Occupancy 优化：**

```cuda
// Occupancy = 活跃 Warp 数 / 最大 Warp 数

// 低 Occupancy（寄存器使用过多）
__global__ void low_occupancy_kernel() {
    float reg[100];  // 占用 100 个寄存器
    // SM 寄存器不足，只能运行少量 Block
}

// 高 Occupancy
__global__ void high_occupancy_kernel() {
    float reg[10];  // 少量寄存器
    // 可以并发运行更多 Block
}

// 查看 Occupancy
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, kernel, blockSize, 0);
float occupancy = (numBlocks * blockSize / warpSize) / (float)maxWarpsPerSM;
```

**2. 内存合并访问（Coalescing）：**

```cuda
// 非合并访问（低效）
__global__ void uncoalesced(float *data) {
    int idx = threadIdx.x;
    float val = data[idx * 32];  // 每个线程访问相距 32 的地址
    // 32 个事务，带宽利用率 ~3%
}

// 合并访问（高效）
__global__ void coalesced(float *data) {
    int idx = threadIdx.x;
    float val = data[idx];  // 连续访问
    // 1 个事务，带宽利用率 100%
}

// 性能差异: 10-20×
```

**3. Shared Memory Bank Conflict：**

```cuda
// Shared Memory 分为 32 个 Bank

// Bank Conflict（冲突）
__shared__ float shared[32][32];
float val = shared[threadIdx.x][threadIdx.x];  // 对角线访问，32-way conflict

// 无冲突
__shared__ float shared[32][33];  // 填充 1 列
float val = shared[threadIdx.x][threadIdx.x];  // 无冲突

// 性能提升: 2-3×
```

**4. 异步拷贝和计算重叠：**

```cuda
// 使用 CUDA Stream
cudaStream_t stream1, stream2;
cudaStreamCreate(&stream1);
cudaStreamCreate(&stream2);

// Stream 1: 拷贝 chunk 1
cudaMemcpyAsync(d_data1, h_data1, size, cudaMemcpyHostToDevice, stream1);
kernel<<<grid, block, 0, stream1>>>(d_data1, ...);
cudaMemcpyAsync(h_result1, d_result1, size, cudaMemcpyDeviceToHost, stream1);

// Stream 2: 拷贝 chunk 2（与 Stream 1 重叠）
cudaMemcpyAsync(d_data2, h_data2, size, cudaMemcpyHostToDevice, stream2);
kernel<<<grid, block, 0, stream2>>>(d_data2, ...);

cudaStreamSynchronize(stream1);
cudaStreamSynchronize(stream2);

// 性能提升: 隐藏 PCIe 传输延迟
```

**5. Kernel Fusion（算子融合）：**

```cuda
// 未融合：两个 Kernel
__global__ void add_kernel(float *a, float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    c[idx] = a[idx] + b[idx];
}

__global__ void relu_kernel(float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    c[idx] = max(c[idx], 0.0f);
}

add_kernel<<<grid, block>>>(a, b, c, n);
relu_kernel<<<grid, block>>>(c, n);
// 问题: 中间结果写回全局内存

// 融合 Kernel
__global__ void add_relu_fused(float *a, float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = a[idx] + b[idx];
    c[idx] = max(sum, 0.0f);  // 中间结果在寄存器
}

add_relu_fused<<<grid, block>>>(a, b, c, n);
// 性能提升: 减少全局内存访问，2× 加速
```

---

### 6. CUDA 和 OpenCL 的区别

**答案：**

| 特性 | CUDA | OpenCL |
|------|------|--------|
| **厂商** | NVIDIA 独有 | 跨平台标准 |
| **支持硬件** | NVIDIA GPU | GPU/CPU/FPGA/DSP |
| **编程语言** | CUDA C/C++ | OpenCL C |
| **性能** | 最优（NVIDIA 硬件） | 通用，略低 |
| **生态** | 成熟（cuDNN/TensorRT） | 相对较弱 |
| **学习曲线** | 中等 | 较陡 |

**CUDA 示例：**

```cuda
// CUDA Kernel
__global__ void saxpy(float a, float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

// 启动
saxpy<<<(n+255)/256, 256>>>(2.0f, x, y, n);
```

**OpenCL 等效代码：**

```c
// OpenCL Kernel (字符串形式)
const char *kernelSource = R"(
__kernel void saxpy(float a, __global float *x, __global float *y, int n) {
    int i = get_global_id(0);
    if (i < n) y[i] = a * x[i] + y[i];
}
)";

// 编译和启动（更复杂）
cl_program program = clCreateProgramWithSource(context, 1, &kernelSource, NULL, NULL);
clBuildProgram(program, 1, &device, NULL, NULL, NULL);
cl_kernel kernel = clCreateKernel(program, "saxpy", NULL);

clSetKernelArg(kernel, 0, sizeof(float), &a);
clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_x);
clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_y);
clSetKernelArg(kernel, 3, sizeof(int), &n);

size_t globalSize = (n + 255) / 256 * 256;
size_t localSize = 256;
clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &globalSize, &localSize, 0, NULL, NULL);
```

**选择建议：**
- **CUDA**: NVIDIA GPU + 追求极致性能
- **OpenCL**: 跨平台兼容性需求

---

## 三、其他加速器

### 7. DSP（数字信号处理器）的特点和应用

**答案：**

**1. DSP 架构特点：**

```
特点:
- 专用 MAC (Multiply-Accumulate) 单元
- 哈佛架构（指令/数据分离）
- 零开销循环 (Zero-Overhead Loop)
- 低功耗（相比 CPU/GPU）
- VLIW (Very Long Instruction Word)

应用场景:
- 音频处理
- 图像滤波
- 信号调制/解调
- 嵌入式 AI（边缘设备）
```

**2. Hexagon DSP（高通）：**

```c
// HVX (Hexagon Vector eXtensions) 向量化
#include "hexagon_protos.h"

void hvx_vector_add(uint8_t *a, uint8_t *b, uint8_t *c, int n) {
    HVX_Vector *va = (HVX_Vector *)a;
    HVX_Vector *vb = (HVX_Vector *)b;
    HVX_Vector *vc = (HVX_Vector *)c;
    
    for (int i = 0; i < n / 128; i++) {  // 128 字节/向量
        vc[i] = Q6_Vub_vadd_VubVub(va[i], vb[i]);
    }
}

// INT8 矩阵乘法（利用 DP4 指令）
int32_t hvx_dot_product(int8_t *a, int8_t *b, int n) {
    HVX_Vector sum = Q6_V_vzero();
    for (int i = 0; i < n / 128; i++) {
        HVX_Vector va = *((HVX_Vector *)&a[i * 128]);
        HVX_Vector vb = *((HVX_Vector *)&b[i * 128]);
        sum = Q6_Vw_vdmpyacc_VwVbVb(sum, va, vb);  // 4×INT8 乘累加
    }
    return Q6_Vw_vsum(sum);
}
```

**3. DSP vs CPU/GPU：**

| 特性 | CPU | GPU | DSP |
|------|-----|-----|-----|
| **计算能力** | 中 | 高 | 中低 |
| **功耗** | 高（10-100W） | 很高（100-300W） | 低（0.5-5W） |
| **延迟** | 低 | 高 | 极低 |
| **适用** | 通用计算 | 大规模并行 | 实时信号处理 |

---

### 8. NPU/TPU 等专用 AI 加速器的原理

**答案：**

**1. Google TPU v4：**

```
架构:
- 脉动阵列 (Systolic Array)
- 128×128 MAC 单元矩阵
- INT8/BF16 混合精度
- HBM 内存（1.2 TB/s 带宽）

计算流程:
    Weight Preload
         ↓
    [Systolic Array] ← Input Stream
         ↓
    Accumulator
         ↓
    Activation
         ↓
    Output

性能:
- 275 TFLOPS (BF16)
- 功耗: ~200W
```

**2. 脉动阵列原理：**

```
矩阵乘法: C = A × B

A 数据从左流入，B 数据从上流入，结果累积在 PE (Processing Element) 中

  b₀ b₁ b₂
a₀ [PE][PE][PE]  → c₀₀ c₀₁ c₀₂
a₁ [PE][PE][PE]  → c₁₀ c₁₁ c₁₂
a₂ [PE][PE][PE]  → c₂₀ c₂₁ c₂₂

每个 PE 执行:
  result += input_a * input_b
  pass input_a to right
  pass input_b to bottom
```

**伪代码：**

```cpp
// Systolic Array 模拟
void systolic_matmul(int8_t A[M][K], int8_t B[K][N], int32_t C[M][N]) {
    int32_t accumulator[M][N] = {0};
    
    // 脉动计算
    for (int t = 0; t < M + K + N - 2; t++) {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                int k = t - i - j;
                if (k >= 0 && k < K) {
                    accumulator[i][j] += A[i][k] * B[k][j];
                }
            }
        }
    }
    
    // 复制到输出
    memcpy(C, accumulator, sizeof(accumulator));
}
```

**3. 华为昇腾 NPU（Ascend 910）：**

```
特点:
- 达芬奇架构
- Cube 单元（3D MAC 阵列）
- Vector 单元（SIMD）
- Scalar 单元（控制逻辑）

编程模型（TIK）:
```

```python
import tbe.dsl as tbe

# TIK (Tensor Iterator Kernel) 编程
@tbe.kernel
def add_custom(input_a, input_b, output, kernel_name="add_custom"):
    data_a = tbe.placeholder(shape=(1024,), name="data_a", dtype="float16")
    data_b = tbe.placeholder(shape=(1024,), name="data_b", dtype="float16")
    
    # 使用 Vector 单元执行向量加法
    res = tbe.vadd(data_a, data_b)
    
    # 数据搬运
    with tbe.build_config(offset_factor=1):
        tbe.emit(tbe.call_extern(output.dtype, "copy_ubuf_to_gm",
                                 output.access_ptr("w"), res.access_ptr("r")))
```

**4. 性能对比（ResNet-50 推理）：**

| 硬件 | 吞吐量 (images/s) | 延迟 (ms) | 功耗 (W) |
|------|-------------------|-----------|----------|
| Intel Xeon (CPU) | 50 | 20 | 150 |
| NVIDIA A100 (GPU) | 5,000 | 0.2 | 250 |
| Google TPU v4 | 8,000 | 0.125 | 200 |
| Ascend 910 (NPU) | 6,500 | 0.15 | 310 |

---

## 四、性能分析与优化

### 9. 如何进行性能 Profiling？

**答案：**

**1. CPU Profiling（Linux perf）：**

```bash
# 采样分析
perf record -g ./program
perf report

# 输出热点函数
#  50.00%  matmul
#  30.00%  conv2d
#  10.00%  relu

# 硬件计数器
perf stat -e cycles,instructions,cache-misses,branch-misses ./program

# 火焰图
perf script | stackcollapse-perf.pl | flamegraph.pl > flame.svg
```

**2. GPU Profiling（NVIDIA Nsight）：**

```bash
# Nsight Systems（系统级）
nsys profile --stats=true ./program

# Nsight Compute（Kernel 级）
ncu --metrics sm_efficiency,achieved_occupancy ./program

# 关键指标
SM Efficiency: 80%         # SM 利用率
Achieved Occupancy: 0.65   # 实际占用率
Memory Throughput: 750 GB/s
Warp Execution Efficiency: 95%
```

**3. 代码插桩（Manual Profiling）：**

```cpp
#include <chrono>

class Timer {
    std::chrono::time_point<std::chrono::high_resolution_clock> start;
public:
    Timer() : start(std::chrono::high_resolution_clock::now()) {}
    
    double elapsed() {
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double>(end - start).count();
    }
};

// 使用
Timer timer;
matmul(A, B, C, N);
printf("MatMul: %.3f ms\n", timer.elapsed() * 1000);
```

**4. TensorRT Profiler：**

```cpp
class MyProfiler : public nvinfer1::IProfiler {
public:
    void reportLayerTime(const char* layerName, float ms) override {
        printf("%s: %.3f ms\n", layerName, ms);
    }
};

MyProfiler profiler;
context->setProfiler(&profiler);
context->executeV2(buffers);

// 输出
// Conv2D_1: 2.5 ms
// ReLU_1: 0.1 ms
// Pool_1: 0.8 ms
```

---

### 10. Roofline Model 性能分析方法

**答案：**

**Roofline Model** 用于判断程序是计算受限还是带宽受限：

**1. 基本概念：**

```
Performance (GFLOPS) = min(Peak_FLOPS, Memory_BW × Arithmetic_Intensity)

Arithmetic Intensity (AI) = FLOPs / Bytes_Accessed

Peak Performance (屋顶)
    |          /
    |        /
    |      /  ← 内存带宽限制
    |    /
    |  /______ ← 计算能力限制
    |/
    +————————————————————→ Arithmetic Intensity
```

**2. 示例计算：**

```cpp
// 向量加法: c[i] = a[i] + b[i]
// FLOPs = N (N 次加法)
// Memory = 3N×4 bytes (读 a,b, 写 c, float32)
// AI = N / (12N) = 1/12 ≈ 0.083 FLOPs/Byte

// 硬件参数
Peak_FLOPS = 1000 GFLOPS
Memory_BW = 200 GB/s

// 性能上限
Compute_Bound = 1000 GFLOPS
Memory_Bound = 200 GB/s × 0.083 = 16.6 GFLOPS

// 实际性能受限于 Memory_Bound = 16.6 GFLOPS (内存瓶颈)

// 矩阵乘法: C = A × B (N×N)
// FLOPs = 2N³
// Memory = 3N²×4 bytes (假设无复用)
// AI = 2N³ / (12N²) = N/6

// 当 N=1024 时, AI = 170 FLOPs/Byte (计算受限)
```

**3. 优化策略：**

```
内存受限 (AI < Ridge Point):
- 减少内存访问（复用数据）
- 使用 Cache/Shared Memory
- 数据压缩（FP16/INT8）
- 向量化（提高 bandwidth 利用）

计算受限 (AI > Ridge Point):
- 提升计算效率（SIMD/Tensor Core）
- 减少无用计算
- 循环展开
- 算子融合
```

**4. 实际测量：**

```python
import numpy as np
import time

def benchmark_roofline(func, A, B):
    # 预热
    for _ in range(10):
        func(A, B)
    
    # 测量
    start = time.time()
    for _ in range(100):
        C = func(A, B)
    elapsed = time.time() - start
    
    # 计算性能
    N = A.shape[0]
    flops = 2 * N**3 * 100  # 矩阵乘法 FLOP 数
    gflops = flops / elapsed / 1e9
    
    # 计算 AI（假设无 Cache 复用）
    bytes_accessed = (N**2 * 3) * 4 * 100  # 3 个矩阵，float32
    ai = flops / bytes_accessed
    
    print(f"Performance: {gflops:.2f} GFLOPS")
    print(f"Arithmetic Intensity: {ai:.2f} FLOPs/Byte")
    
    # 判断瓶颈
    ridge_point = peak_flops / memory_bw  # 例如 1000 / 200 = 5
    if ai < ridge_point:
        print("Memory-bound (内存受限)")
    else:
        print("Compute-bound (计算受限)")
```

---

## 五、学习资源

### 推荐资料：
1. **书籍**:
   - 《Computer Architecture: A Quantitative Approach》- Hennessy & Patterson
   - 《CUDA by Example》- Sanders & Kandrot
   - 《ARM NEON Optimization Guide》

2. **课程**:
   - Stanford CS149: Parallel Computing
   - NVIDIA DLI: CUDA Programming
   - MIT 6.824: Distributed Systems

3. **文档**:
   - ARM Architecture Reference Manual
   - CUDA Programming Guide
   - Intel Optimization Manual

4. **工具**:
   - perf, valgrind, gprof (CPU)
   - Nsight Systems/Compute (GPU)
   - Intel VTune Profiler

### 实践项目：
1. 用 NEON 优化卷积算子
2. 实现 CUDA 矩阵乘法并优化到 >80% 峰值性能
3. 分析真实模型的 Roofline
4. 对比不同硬件（CPU/GPU/NPU）的推理性能

---

**下一步**: 继续学习模块 6（端侧部署实战）和模块 7（自动驾驶算法）。
