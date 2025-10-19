# 16. ARM 交叉编译指南

## 概述

交叉编译是在一个平台（主机）上生成另一个平台（目标）的可执行代码。本文档详细介绍如何为 ARM 平台进行 TVM 交叉编译。

## 1. 交叉编译基础

### 1.1 交叉编译架构

```
Cross-Compilation Architecture
├── Host Platform (开发机)
│   ├── x86_64 Linux/Windows/macOS
│   ├── TVM Compiler
│   └── Cross-compilation toolchain
├── Target Platform (目标设备)
│   ├── ARM Cortex-A (ARMv7/v8/v9)
│   ├── ARM Cortex-M (M0/M4/M7/M55)
│   └── 运行生成的代码
└── Build Process
    ├── 1. 编译 TVM Relay 模型
    ├── 2. 生成目标平台代码
    ├── 3. 使用交叉编译器链接
    └── 4. 部署到目标设备
```

### 1.2 工具链准备

```bash
# examples/cross_compilation/setup_toolchain.sh
#!/bin/bash
# 设置 ARM 交叉编译工具链

echo "=== Setting up ARM Cross-compilation Toolchain ==="

# ========== 1. 安装交叉编译器 ==========

# Ubuntu/Debian
if [ -f /etc/debian_version ]; then
    echo "Installing ARM toolchains on Debian/Ubuntu..."
    
    # ARMv7 (32-bit)
    sudo apt-get update
    sudo apt-get install -y gcc-arm-linux-gnueabihf g++-arm-linux-gnueabihf
    
    # ARMv8/v9 (64-bit)
    sudo apt-get install -y gcc-aarch64-linux-gnu g++-aarch64-linux-gnu
    
    # Cortex-M (bare-metal)
    sudo apt-get install -y gcc-arm-none-eabi
fi

# macOS
if [ "$(uname)" == "Darwin" ]; then
    echo "Installing ARM toolchains on macOS..."
    
    # Using Homebrew
    brew install arm-linux-gnueabihf-binutils
    brew install --cask gcc-arm-embedded
fi

# ========== 2. 验证安装 ==========

echo -e "\n=== Verifying Installation ==="

# ARMv7
if command -v arm-linux-gnueabihf-gcc &> /dev/null; then
    echo "✓ ARMv7 toolchain:"
    arm-linux-gnueabihf-gcc --version | head -n 1
fi

# ARMv8/v9
if command -v aarch64-linux-gnu-gcc &> /dev/null; then
    echo "✓ ARMv8/v9 toolchain:"
    aarch64-linux-gnu-gcc --version | head -n 1
fi

# Cortex-M
if command -v arm-none-eabi-gcc &> /dev/null; then
    echo "✓ Cortex-M toolchain:"
    arm-none-eabi-gcc --version | head -n 1
fi

# ========== 3. 设置环境变量 ==========

echo -e "\n=== Setting Environment Variables ==="

cat >> ~/.bashrc << 'EOF'

# ARM Cross-compilation Toolchain
export ARM_TOOLCHAIN_ROOT=/usr
export ARMV7_CC=arm-linux-gnueabihf-gcc
export ARMV7_CXX=arm-linux-gnueabihf-g++
export ARMV8_CC=aarch64-linux-gnu-gcc
export ARMV8_CXX=aarch64-linux-gnu-g++
export CORTEX_M_CC=arm-none-eabi-gcc
export CORTEX_M_CXX=arm-none-eabi-g++

EOF

echo "✓ Toolchain setup completed"
echo "  Please run: source ~/.bashrc"
```

## 2. TVM 交叉编译配置

### 2.1 编译 TVM Runtime for ARM

```bash
# examples/cross_compilation/build_tvm_runtime_arm.sh
#!/bin/bash
# 编译 TVM Runtime for ARM

TVM_HOME=/path/to/tvm
BUILD_DIR=$TVM_HOME/build_arm

echo "=== Building TVM Runtime for ARM ==="

# ========== ARMv8 (AArch64) ==========

mkdir -p $BUILD_DIR/aarch64
cd $BUILD_DIR/aarch64

cmake $TVM_HOME \
    -DCMAKE_SYSTEM_NAME=Linux \
    -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
    -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc \
    -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
    -DCMAKE_FIND_ROOT_PATH=/usr/aarch64-linux-gnu \
    -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER \
    -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=ONLY \
    -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY \
    -DUSE_LLVM=ON \
    -DUSE_GRAPH_EXECUTOR=ON \
    -DUSE_MICRO=ON \
    -DBUILD_STATIC_RUNTIME=ON

make -j$(nproc)

echo "✓ ARMv8 runtime built: $BUILD_DIR/aarch64/libtvm_runtime.a"

# ========== ARMv7 (32-bit) ==========

mkdir -p $BUILD_DIR/armv7
cd $BUILD_DIR/armv7

cmake $TVM_HOME \
    -DCMAKE_SYSTEM_NAME=Linux \
    -DCMAKE_SYSTEM_PROCESSOR=armv7 \
    -DCMAKE_C_COMPILER=arm-linux-gnueabihf-gcc \
    -DCMAKE_CXX_COMPILER=arm-linux-gnueabihf-g++ \
    -DCMAKE_C_FLAGS="-march=armv7-a -mfpu=neon" \
    -DCMAKE_CXX_FLAGS="-march=armv7-a -mfpu=neon" \
    -DUSE_LLVM=ON \
    -DUSE_GRAPH_EXECUTOR=ON \
    -DBUILD_STATIC_RUNTIME=ON

make -j$(nproc)

echo "✓ ARMv7 runtime built: $BUILD_DIR/armv7/libtvm_runtime.a"

# ========== Cortex-M (Bare-metal) ==========

mkdir -p $BUILD_DIR/cortex-m
cd $BUILD_DIR/cortex-m

cmake $TVM_HOME \
    -DCMAKE_SYSTEM_NAME=Generic \
    -DCMAKE_SYSTEM_PROCESSOR=arm \
    -DCMAKE_C_COMPILER=arm-none-eabi-gcc \
    -DCMAKE_CXX_COMPILER=arm-none-eabi-g++ \
    -DCMAKE_C_FLAGS="-mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16" \
    -DCMAKE_CXX_FLAGS="-mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16" \
    -DUSE_MICRO=ON \
    -DBUILD_STATIC_RUNTIME=ON

make -j$(nproc)

echo "✓ Cortex-M runtime built: $BUILD_DIR/cortex-m/libtvm_runtime.a"
```

### 2.2 Python 交叉编译接口

```python
# examples/cross_compilation/cross_compile.py
"""TVM 交叉编译 Python 接口"""
import tvm
from tvm import relay
import numpy as np

# ========== 1. 定义目标平台 ==========

# ARMv8 Cortex-A72 (64-bit)
target_aarch64 = tvm.target.Target(
    "llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a72 -mattr=+neon"
)

# ARMv7 Cortex-A9 (32-bit)
target_armv7 = tvm.target.Target(
    "llvm -mtriple=armv7-linux-gnueabihf -mcpu=cortex-a9 -mattr=+neon"
)

# Cortex-M4 (bare-metal)
target_cortex_m4 = tvm.target.Target(
    "c -mcpu=cortex-m4 -march=armv7e-m -mfloat-abi=hard -mfpu=fpv4-sp-d16"
)

# ========== 2. 编译模型 ==========

def cross_compile_model(mod, params, target, output_file):
    """交叉编译 Relay 模型"""
    
    print(f"Cross-compiling for {target}...")
    
    # 编译
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    # 导出
    lib.export_library(output_file, cc=get_cross_compiler(target))
    
    print(f"✓ Compiled: {output_file}")
    
    return lib

def get_cross_compiler(target):
    """获取交叉编译器"""
    
    if "aarch64" in str(target):
        return "aarch64-linux-gnu-gcc"
    elif "armv7" in str(target):
        return "arm-linux-gnueabihf-gcc"
    elif "cortex-m" in str(target):
        return "arm-none-eabi-gcc"
    else:
        return "gcc"

# ========== 3. 示例：编译 MobileNetV2 ==========

def compile_mobilenet_for_arm():
    """编译 MobileNetV2 for ARM"""
    
    # 加载模型
    mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
    
    # 编译为不同 ARM 目标
    targets = {
        "aarch64": (target_aarch64, "mobilenetv2_aarch64.so"),
        "armv7": (target_armv7, "mobilenetv2_armv7.so"),
    }
    
    for name, (target, output) in targets.items():
        cross_compile_model(mod, params, target, output)

if __name__ == "__main__":
    compile_mobilenet_for_arm()
```

## 3. 高级交叉编译技巧

### 3.1 静态链接 Runtime

```python
# examples/cross_compilation/static_link_runtime.py
"""静态链接 TVM Runtime"""
import tvm
from tvm import relay
from tvm.contrib import cc

def build_static_binary(mod, params, target, output_binary):
    """构建包含 runtime 的静态二进制文件"""
    
    # 编译模型
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    # 导出为静态库
    temp_dir = "./temp_build"
    lib_path = f"{temp_dir}/model.o"
    lib.export_library(lib_path, cc=get_cross_compiler(target))
    
    # 链接 TVM runtime 和模型
    # 假设 runtime 已预编译
    runtime_lib = "/path/to/libtvm_runtime.a"
    
    # 链接命令
    cc_compiler = get_cross_compiler(target)
    link_cmd = [
        cc_compiler,
        lib_path,
        runtime_lib,
        "-o", output_binary,
        "-static",
        "-lpthread", "-ldl", "-lm"
    ]
    
    import subprocess
    subprocess.run(link_cmd, check=True)
    
    print(f"✓ Static binary created: {output_binary}")

# 使用
# mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
# build_static_binary(mod, params, target_aarch64, "mobilenet_static")
```

### 3.2 交叉编译 + AutoTVM

```python
# examples/cross_compilation/cross_compile_with_autotvm.py
"""结合 AutoTVM 的交叉编译"""
import tvm
from tvm import relay, autotvm
from tvm.autotvm.tuner import XGBTuner

def cross_compile_with_tuning(mod, params, target, tuning_log):
    """交叉编译并应用调优结果"""
    
    # 提取调优任务
    tasks = autotvm.task.extract_from_program(
        mod["main"],
        target=target,
        params=params
    )
    
    print(f"Extracted {len(tasks)} tuning tasks")
    
    # 配置远程 RPC（如果目标设备可用）
    # 这里假设使用本地模拟或已有调优日志
    
    if tuning_log and os.path.exists(tuning_log):
        print(f"Loading tuning log: {tuning_log}")
        
        # 应用调优结果编译
        with autotvm.apply_history_best(tuning_log):
            with tvm.transform.PassContext(opt_level=3):
                lib = relay.build(mod, target=target, params=params)
    else:
        print("No tuning log, compiling with defaults")
        with tvm.transform.PassContext(opt_level=3):
            lib = relay.build(mod, target=target, params=params)
    
    return lib

# 使用
# mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
# lib = cross_compile_with_tuning(
#     mod, params,
#     target_aarch64,
#     tuning_log="mobilenet_aarch64_tuning.log"
# )
```

### 3.3 多目标编译

```python
# examples/cross_compilation/multi_target_compile.py
"""同时为多个 ARM 目标编译"""
import tvm
from tvm import relay
import os

def multi_target_compile(mod, params, output_dir="./compiled_models"):
    """为多个 ARM 目标编译"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 定义目标列表
    targets = {
        "cortex-a53": "llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a53 -mattr=+neon",
        "cortex-a72": "llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a72 -mattr=+neon",
        "cortex-a75": "llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a75 -mattr=+neon,+dotprod",
        "cortex-a510": "llvm -mtriple=aarch64-linux-gnu -mcpu=cortex-a510 -mattr=+neon,+i8mm",
    }
    
    results = {}
    
    for name, target_str in targets.items():
        print(f"\n{'='*60}")
        print(f"Compiling for {name}")
        print('='*60)
        
        target = tvm.target.Target(target_str)
        output_file = f"{output_dir}/model_{name}.so"
        
        # 编译
        with tvm.transform.PassContext(opt_level=3):
            lib = relay.build(mod, target=target, params=params)
        
        # 导出
        lib.export_library(output_file, cc="aarch64-linux-gnu-gcc")
        
        # 记录大小
        file_size = os.path.getsize(output_file) / (1024 * 1024)  # MB
        results[name] = {
            "file": output_file,
            "size_mb": file_size,
            "target": target_str
        }
        
        print(f"✓ Compiled: {output_file} ({file_size:.2f} MB)")
    
    # 打印汇总
    print(f"\n{'='*60}")
    print("Compilation Summary")
    print('='*60)
    
    for name, info in results.items():
        print(f"{name:15s}: {info['size_mb']:6.2f} MB - {info['file']}")
    
    return results

# 使用
# mod, params = relay.testing.mobilenet.get_workload(batch_size=1)
# results = multi_target_compile(mod, params)
```

## 4. Sysroot 配置

### 4.1 使用 Sysroot

```bash
# examples/cross_compilation/setup_sysroot.sh
#!/bin/bash
# 配置 ARM sysroot（用于链接目标平台库）

SYSROOT_DIR=/opt/arm-sysroot

echo "=== Setting up ARM Sysroot ==="

# ========== 1. 创建 Sysroot 目录 ==========

mkdir -p $SYSROOT_DIR/{lib,usr/lib,usr/include}

# ========== 2. 从目标设备复制库文件 ==========

# 方法 1: 使用 scp 从目标设备复制
# scp -r user@arm-device:/lib/* $SYSROOT_DIR/lib/
# scp -r user@arm-device:/usr/lib/* $SYSROOT_DIR/usr/lib/
# scp -r user@arm-device:/usr/include/* $SYSROOT_DIR/usr/include/

# 方法 2: 使用 QEMU 挂载目标文件系统
# mount -o loop arm-rootfs.img /mnt/arm-rootfs
# cp -r /mnt/arm-rootfs/lib/* $SYSROOT_DIR/lib/
# cp -r /mnt/arm-rootfs/usr/lib/* $SYSROOT_DIR/usr/lib/

# 方法 3: 从交叉编译工具链复制
cp -r /usr/aarch64-linux-gnu/* $SYSROOT_DIR/

echo "✓ Sysroot created: $SYSROOT_DIR"

# ========== 3. 配置 CMake Toolchain File ==========

cat > arm_toolchain.cmake << EOF
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(CMAKE_SYSROOT $SYSROOT_DIR)

set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
EOF

echo "✓ CMake toolchain file created: arm_toolchain.cmake"
```

### 4.2 使用 Toolchain File 编译

```bash
# examples/cross_compilation/build_with_sysroot.sh
#!/bin/bash
# 使用 sysroot 编译

TVM_HOME=/path/to/tvm
BUILD_DIR=$TVM_HOME/build_arm_sysroot

mkdir -p $BUILD_DIR
cd $BUILD_DIR

cmake $TVM_HOME \
    -DCMAKE_TOOLCHAIN_FILE=../arm_toolchain.cmake \
    -DUSE_LLVM=ON \
    -DUSE_GRAPH_EXECUTOR=ON

make -j$(nproc)

echo "✓ Built with sysroot"
```

## 5. 交叉编译验证

### 5.1 使用 QEMU 验证

```bash
# examples/cross_compilation/test_with_qemu.sh
#!/bin/bash
# 使用 QEMU 验证交叉编译结果

# 安装 QEMU
sudo apt-get install -y qemu-user qemu-user-static

# ========== 测试 ARMv8 二进制 ==========

echo "=== Testing ARMv8 binary with QEMU ==="

# 编译测试程序
cat > test_arm.c << 'EOF'
#include <stdio.h>
int main() {
    printf("Hello from ARM!\n");
    return 0;
}
EOF

aarch64-linux-gnu-gcc test_arm.c -o test_arm
file test_arm

# 使用 QEMU 运行
qemu-aarch64-static -L /usr/aarch64-linux-gnu ./test_arm

# ========== 测试 TVM 模型 ==========

echo -e "\n=== Testing TVM model with QEMU ==="

# 假设已编译 TVM 模型和测试程序
# qemu-aarch64-static -L /usr/aarch64-linux-gnu ./tvm_inference_test

echo "✓ QEMU verification completed"
```

### 5.2 性能分析工具

```python
# examples/cross_compilation/profile_cross_compiled.py
"""分析交叉编译模型的性能"""
import os
import subprocess

def profile_on_target(model_path, target_device, test_input):
    """在目标设备上分析性能"""
    
    # 复制模型到目标设备
    print(f"Deploying to {target_device}...")
    
    scp_cmd = [
        "scp",
        model_path,
        f"{target_device}:/tmp/model.so"
    ]
    subprocess.run(scp_cmd, check=True)
    
    # 复制测试程序
    # ...
    
    # 在目标设备上运行
    ssh_cmd = [
        "ssh", target_device,
        "cd /tmp && ./run_inference.sh"
    ]
    
    result = subprocess.run(ssh_cmd, capture_output=True, text=True)
    print(result.stdout)
    
    # 分析结果
    # ...

# 使用
# profile_on_target(
#     "mobilenetv2_aarch64.so",
#     "user@192.168.1.100",
#     test_data
# )
```

## 6. 常见问题

### 6.1 链接错误

```bash
# 问题: undefined reference to `dlopen`
# 解决: 添加 -ldl

aarch64-linux-gnu-gcc model.o -ltvm_runtime -ldl -lpthread -lm -o inference

# 问题: cannot find -lstdc++
# 解决: 使用 g++ 或显式指定库路径

aarch64-linux-gnu-g++ model.o -ltvm_runtime \
    -L/usr/aarch64-linux-gnu/lib -lstdc++ -o inference
```

### 6.2 运行时错误

```python
# 问题: TVM 运行时版本不匹配
# 解决: 确保编译和运行使用相同的 TVM 版本

# 检查版本
import tvm
print(f"TVM version: {tvm.__version__}")

# 问题: 找不到共享库
# 解决: 设置 LD_LIBRARY_PATH

# export LD_LIBRARY_PATH=/path/to/tvm_runtime:$LD_LIBRARY_PATH
```

### 6.3 性能不佳

```python
# 问题: 交叉编译后性能差
# 原因可能:
# 1. 未启用目标 CPU 特性（NEON/DotProd）
# 2. 未进行 AutoTVM 调优
# 3. 使用了错误的布局（NCHW vs NHWC）

# 解决方案:
# 1. 正确指定 target
target = tvm.target.Target(
    "llvm -mtriple=aarch64-linux-gnu "
    "-mcpu=cortex-a72 "
    "-mattr=+neon,+fp-armv8,+crypto"
)

# 2. 使用 AutoTVM 调优
# 3. 转换为 NHWC 布局
```

## 7. 最佳实践

### 7.1 交叉编译检查清单

```python
# Cross-compilation Checklist

checklist = {
    "1. 工具链": [
        "✓ 安装正确的交叉编译器",
        "✓ 验证编译器版本",
        "✓ 设置环境变量"
    ],
    "2. 目标配置": [
        "✓ 正确的 triple (aarch64/armv7)",
        "✓ 正确的 CPU 型号",
        "✓ 启用硬件特性 (NEON/DotProd)"
    ],
    "3. 编译选项": [
        "✓ 优化级别 (-O3)",
        "✓ 链接选项 (-ldl -lpthread)",
        "✓ 静态/动态链接选择"
    ],
    "4. 验证": [
        "✓ 检查生成的二进制文件 (file命令)",
        "✓ QEMU 模拟测试",
        "✓ 目标设备实测"
    ],
    "5. 优化": [
        "✓ AutoTVM 调优",
        "✓ 布局优化",
        "✓ 算子融合"
    ]
}
```

### 7.2 推荐工作流程

```bash
# 1. 开发阶段: 使用 x86 快速迭代
python train_model.py
python optimize_model.py

# 2. 交叉编译: 为目标平台编译
python cross_compile.py --target aarch64

# 3. 验证: 使用 QEMU 验证
./verify_with_qemu.sh

# 4. 调优: 在目标设备上调优（如果可用）
python autotvm_tune_remote.py --device arm-device

# 5. 部署: 部署到生产环境
./deploy_to_target.sh
```

## 8. 参考资料

- [TVM Cross Compilation](https://tvm.apache.org/docs/how_to/deploy/cross_compile.html)
- [ARM Toolchain Guide](https://developer.arm.com/tools-and-software/open-source-software/developer-tools/gnu-toolchain)
- [QEMU User Mode](https://qemu-project.gitlab.io/qemu/user/main.html)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18  
**维护者**: TVM ARM Support Team
