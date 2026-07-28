# SGLang Dockerfile — Source build from v0.5.16 branch
# ubuntu:24.04 base + git clone + editable install from source.
# No nvidia/cuda base image; PyTorch bundles its own CUDA libraries.
# Includes pip-installed CUDA 13 nvcc for JIT (DeepGEMM / Triton / FlashInfer),
# FlashInfer prebuilt cubin + jit-cache, Mooncake transfer engine, and RDMA/NUMA
# libs for PD disaggregation.
#
# Build:
#   docker build -f docker/nightly.Dockerfile -t sglang:v0.5.16 .
# Run:
#   docker run --gpus all --shm-size 32g --ipc=host \
#       -p 30000:30000 \
#       -v ~/.cache/huggingface:/root/.cache/huggingface \
#       sglang:v0.5.16 \
#       python3 -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct --host 0.0.0.0 --port 30000
#
# Reference: https://docs.sglang.io/docs/get-started/install#method-2-from-source

FROM ubuntu:24.04

# Install Python 3.12 + pip + source-build system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-dev \
    python3-pip \
    python3-venv \
    build-essential \
    ca-certificates \
    curl \
    git \
    libssl-dev \
    protobuf-compiler \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 \
    && ln -sf /usr/bin/python3.12 /usr/bin/python \
    && python3 -m pip config set global.break-system-packages true

# Install uv for faster package management
RUN pip install uv

# Install Rust for setuptools-rust extensions built by editable installs.
ENV PATH="/root/.cargo/bin:${PATH}"
RUN curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --no-modify-path --profile minimal \
    && rustc --version \
    && cargo --version

# Clone SGLang source (wip/wuhu/fix-CP-bug branch)
WORKDIR /sgl-workspace
RUN git clone -b wip/wuhu/fix-CP-bug https://github.com/hualin-wu-2000/sglang.git

# Install SGLang from source (editable mode, installs all dependencies)
WORKDIR /sgl-workspace/sglang
RUN uv pip install --system --break-system-packages -e "python"

# RDMA / NUMA (Mooncake RDMA + PD transfer)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libibverbs1 librdmacm1 ibverbs-providers rdma-core ibverbs-utils libnuma1 \
    && rm -rf /var/lib/apt/lists/* && ldconfig

# Mooncake transfer engine (CUDA 13)
RUN pip install "mooncake-transfer-engine-cuda13==0.3.11.post1"

# CUDA 13 compiler toolchain (for JIT kernels)
RUN pip install --force-reinstall --no-deps \
    "nvidia-cuda-nvcc==13.0.88" "nvidia-cuda-crt==13.0.88" \
    "nvidia-nvvm==13.0.88" "nvidia-cuda-cccl==13.0.85"

# CUDA discovery and libcudart.so symlinks
RUN CU=/usr/local/lib/python3.12/dist-packages/nvidia/cu13 && \
    CUDART=$(ls ${CU}/lib*/libcudart.so.* 2>/dev/null | head -1) && \
    if [ -z "$CUDART" ]; then echo "libcudart.so.* not found under ${CU}"; exit 1; fi && \
    ln -sfn ${CU} /usr/local/cuda && \
    mkdir -p ${CU}/lib ${CU}/lib64 && \
    ln -sf "$CUDART" ${CU}/lib64/libcudart.so && \
    ln -sf "$CUDART" ${CU}/lib/libcudart.so

# Point JIT toolchains (DeepGEMM / Triton / FlashInfer) at the pip-installed CUDA
ENV CUDA_HOME=/usr/local/cuda

# FlashInfer prebuilt artifacts to skip slow runtime JIT and enable cubin-only
# kernels without network access. Keep the version aligned with flashinfer_python
# in python/pyproject.toml. cubin is CUDA-agnostic; jit-cache is CUDA 13 (cu130).
RUN pip install flashinfer-cubin==0.6.14 --index-url https://flashinfer.ai/whl \
    && pip install flashinfer-jit-cache==0.6.14 --index-url https://flashinfer.ai/whl/cu130

WORKDIR /sgl-workspace/sglang
CMD ["/bin/bash"]
