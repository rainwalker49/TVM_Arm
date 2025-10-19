# 17. Docker 和 CI/CD 集成

## 概述

本文档介绍如何配置 ARM 平台的 Docker 构建环境和 CI/CD 持续集成流程。

## 1. ARM Docker 环境

### 1.1 Dockerfile 配置

```dockerfile
# docker/Dockerfile.ci_arm
FROM arm64v8/ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# ========== 基础工具 ==========
RUN apt-get update && apt-get install -y \
    git wget curl vim \
    build-essential cmake ninja-build \
    python3 python3-pip python3-dev \
    && rm -rf /var/lib/apt/lists/*

# ========== ARM 工具链 ==========
RUN apt-get update && apt-get install -y \
    gcc-arm-linux-gnueabihf \
    g++-arm-linux-gnueabihf \
    gcc-aarch64-linux-gnu \
    g++-aarch64-linux-gnu \
    && rm -rf /var/lib/apt/lists/*

# ========== LLVM ==========
RUN wget https://apt.llvm.org/llvm.sh && \
    chmod +x llvm.sh && \
    ./llvm.sh 14 && \
    rm llvm.sh

# ========== Python 依赖 ==========
RUN pip3 install --no-cache-dir \
    numpy scipy \
    decorator attrs \
    tornado psutil \
    xgboost cloudpickle

# ========== TVM ==========
WORKDIR /workspace
COPY . /workspace/tvm
WORKDIR /workspace/tvm

RUN mkdir build && cd build && \
    cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DUSE_LLVM=ON \
    -DUSE_GRAPH_EXECUTOR=ON \
    -DUSE_PROFILER=ON && \
    make -j$(nproc)

ENV PYTHONPATH=/workspace/tvm/python:${PYTHONPATH}
ENV TVM_HOME=/workspace/tvm

CMD ["/bin/bash"]
```

### 1.2 构建脚本

```bash
#!/bin/bash
# docker/build_arm_docker.sh

docker build -f docker/Dockerfile.ci_arm \
    -t tvm-ci-arm:latest \
    --build-arg JOBS=$(nproc) \
    .
```

## 2. Jenkins CI 配置

### 2.1 Jenkinsfile

```groovy
// ci/jenkins/arm_pipeline.groovy

pipeline {
    agent {
        docker {
            image 'tvm-ci-arm:latest'
            label 'arm64'
        }
    }
    
    stages {
        stage('Build') {
            steps {
                sh '''
                    mkdir -p build
                    cd build
                    cmake .. -DUSE_LLVM=ON
                    make -j$(nproc)
                '''
            }
        }
        
        stage('Test') {
            steps {
                sh '''
                    cd build
                    ctest --output-on-failure
                '''
            }
        }
        
        stage('Benchmark') {
            steps {
                sh '''
                    python3 tests/python/relay/test_arm_performance.py
                '''
            }
        }
    }
    
    post {
        always {
            junit 'build/test-results/*.xml'
            archiveArtifacts 'build/libtvm*.so'
        }
    }
}
```

## 3. GitHub Actions

### 3.1 ARM 测试工作流

```yaml
# .github/workflows/arm-ci.yml
name: ARM CI

on: [push, pull_request]

jobs:
  arm64-build:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up QEMU
      uses: docker/setup-qemu-action@v2
      with:
        platforms: arm64
    
    - name: Build Docker image
      run: |
        docker build -f docker/Dockerfile.ci_arm \
          -t tvm-arm-test .
    
    - name: Run tests
      run: |
        docker run --rm tvm-arm-test \
          bash -c "cd build && ctest"
    
    - name: Upload artifacts
      uses: actions/upload-artifact@v3
      with:
        name: arm-build
        path: build/*.so
```

## 4. 交叉编译 CI

```bash
# ci/scripts/cross_compile_arm.sh
#!/bin/bash

set -e

TOOLCHAIN_FILE=cmake/toolchains/aarch64-linux-gnu.cmake

mkdir -p build_cross_arm
cd build_cross_arm

cmake .. \
    -DCMAKE_TOOLCHAIN_FILE=../${TOOLCHAIN_FILE} \
    -DCMAKE_BUILD_TYPE=Release \
    -DUSE_LLVM=OFF

make -j$(nproc)

echo "✓ Cross-compilation successful"
```

## 5. 性能回归测试

```python
# ci/scripts/performance_regression.py
"""性能回归测试"""
import tvm
from tvm import relay
import numpy as np
import json

def benchmark_model(model_name, target):
    """基准测试模型"""
    
    if model_name == "resnet50":
        mod, params = relay.testing.resnet.get_workload(num_layers=50)
    elif model_name == "mobilenet":
        mod, params = relay.testing.mobilenet.get_workload()
    
    with tvm.transform.PassContext(opt_level=3):
        lib = relay.build(mod, target=target, params=params)
    
    dev = tvm.device(str(target), 0)
    module = tvm.contrib.graph_executor.GraphModule(lib["default"](dev))
    
    # 预热
    for _ in range(10):
        module.run()
    
    # 测试
    evaluator = module.module.time_evaluator("run", dev, number=100)
    result = evaluator()
    
    return result.mean * 1000  # ms

if __name__ == "__main__":
    target = "llvm -mcpu=cortex-a72"
    
    results = {}
    for model in ["resnet50", "mobilenet"]:
        latency = benchmark_model(model, target)
        results[model] = latency
        print(f"{model}: {latency:.2f} ms")
    
    with open("benchmark_results.json", "w") as f:
        json.dump(results, f)
```

## 6. 参考资料

- [TVM CI Documentation](https://tvm.apache.org/docs/contribute/ci.html)
- [Docker Multi-arch](https://docs.docker.com/build/building/multi-platform/)

---

**文档版本**: 1.0  
**最后更新**: 2025-10-18
