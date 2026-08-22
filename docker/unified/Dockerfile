# Unified multi-stage Dockerfile for AI inference tools (ALL-IN-ONE backend build)
#
# A single container that builds and runs llama.cpp, whisper.cpp,
# stable-diffusion.cpp, audio.cpp, ik_llama.cpp and llama-swap with EVERY
# backend active in the same binaries: CUDA, SYCL, OpenVINO, Vulkan and CPU
# (oneAPI). Only the nvidia/cuda image is used -- for BOTH stages.
#
# Stage 1 (builder): the CUDA *devel* image. General build tooling is installed
#         here; the per-backend SDKs/drivers are installed by install-drivers.sh
#         (dev) and the tools are cloned by install-tools.sh. The actual compile
#         (cmake) happens here in the Dockerfile, and `cmake --install` is the
#         last step of every tool so the result is a clean /opt/install tree.
# Stage 2 (runtime): the CUDA *runtime* image. install-drivers.sh (run) copies
#         the runtime libraries/drivers from stage 1 and the finished /opt/install
#         tree is copied in its entirety.
#
# Usage:
#   docker buildx build -t llama-swap:unified-aio docker/unified
#   docker buildx build --build-arg CMAKE_CUDA_ARCHITECTURES="86;89" -t llama-swap:unified-aio docker/unified
#
# All-in-one = every backend enabled at once. This requires all backend SDKs to
# be present in the builder, so install-drivers.sh is called once with "all".
# At runtime the container therefore carries the CUDA, Intel (compute-runtime +
# OpenVINO), Vulkan and CPU runtimes; the right one is used based on the device.
#
# Build args (see also build-image.sh):
#   CMAKE_CUDA_ARCHITECTURES  SASS arch list, default "60;61;75;86;89" (Pascal..Ada).
#                             70/80/90/100/120 still run via PTX JIT; add them
#                             here for native SASS at the cost of build time.
#   LLAMA_REF WHISPER_REF SD_REF AUDIO_REF IK_LLAMA_REF
#             Pin a source tool to a commit hash / tag / branch (default master/main).
#   LS_VERSION            Pin llama-swap to a version (default latest).

ARG BACKEND=cuda

# ══════════════════════════════════════════════════════════════════════════
# STAGE 1 -- BUILD (CUDA devel). General build tools only.
# ══════════════════════════════════════════════════════════════════════════
FROM nvidia/cuda:12.9.1-devel-ubuntu24.04 AS builder

ARG CMAKE_CUDA_ARCHITECTURES="60;61;75;86;89"
ARG LLAMA_REF=master
ARG WHISPER_REF=master
ARG SD_REF=master
ARG AUDIO_REF=main
ARG IK_LLAMA_REF=main
ARG LS_VERSION=latest
ARG WHISPER_FFMPEG=yes

ENV DEBIAN_FRONTEND=noninteractive \
    CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} \
    CMAKE_BUILD_TYPE=Release \
    CCACHE_DIR=/ccache \
    CCACHE_MAXSIZE=4G \
    PATH="/usr/lib/ccache:${PATH}" \
    CARGO_HOME=/opt/cargo \
    RUSTUP_HOME=/opt/rustup \
    PATH="/opt/cargo/bin:${PATH}"

WORKDIR /build

# General build tools only. Per-backend SDKs/drivers (CUDA already present from
# the base image; SYCL/OpenVINO/Vulkan/CPU) are installed by install-drivers.sh.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ninja-build python3 python3-pip libssl-dev \
    curl ca-certificates ccache make wget pkg-config file jq \
    libavcodec-dev libavformat-dev libavutil-dev libswresample-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Rust (needed by llama.cpp's llama-convert / ggml-convert Rust tools).
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
        sh -s -- -y --profile minimal --default-toolchain stable && \
    chmod -R a+rx /opt/rustup /opt/cargo

# Clean install root produced by `cmake --install` in the build stages below.
ENV INSTALL_ROOT=/opt/install

# Per-backend development SDKs + drivers, installed once for every backend.
COPY install-drivers.sh /build/
RUN bash /build/install-drivers.sh dev all

# Fetch (identify + clone) the latest -- or pinned -- source for every tool.
# The actual build lives in the Dockerfile so compile options stay editable.
COPY install-tools.sh /build/
RUN bash /build/install-tools.sh llama.cpp  "${LLAMA_REF}" && \
    bash /build/install-tools.sh whisper.cpp "${WHISPER_REF}" && \
    bash /build/install-tools.sh sd          "${SD_REF}" && \
    bash /build/install-tools.sh audio.cpp   "${AUDIO_REF}" && \
    bash /build/install-tools.sh ik_llama    "${IK_LLAMA_REF}" && \
    bash /build/install-tools.sh llama-swap  "${LS_VERSION}"

# ── whisper.cpp ──────────────────────────────────────────────────────────
WORKDIR /src/whisper.cpp
RUN rm -rf build && \
    cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON \
        -DGGML_CUDA=ON -DGGML_SYCL=ON -DGGML_OPENVINO=ON -DGGML_VULKAN=ON \
        "-DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}" \
        -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs\ -lcuda \
        -DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs\ -lcuda \
        -DWHISPER_FFMPEG=${WHISPER_FFMPEG} \
        -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=OFF \
        . && \
    cmake --build build --config Release -j"$(nproc)" && \
    cmake --install build --prefix ${INSTALL_ROOT} --component runtime && \
    cmake --install build --prefix ${INSTALL_ROOT} --component development

# ── stable-diffusion.cpp ─────────────────────────────────────────────────
WORKDIR /src/sd
RUN rm -rf build && \
    cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON \
        -DGGML_CUDA=ON -DGGML_SYCL=ON -DGGML_OPENVINO=ON -DGGML_VULKAN=ON \
        "-DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}" \
        -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs\ -lcuda \
        -DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs\ -lcuda \
        -DSD_BUILD_EXAMPLES=ON \
        . && \
    cmake --build build --config Release -j"$(nproc)" && \
    cmake --install build --prefix ${INSTALL_ROOT} --component runtime && \
    cmake --install build --prefix ${INSTALL_ROOT} --component development

# ── llama.cpp ────────────────────────────────────────────────────────────
WORKDIR /src/llama.cpp
RUN rm -rf build && \
    cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON \
        -DGGML_CUDA=ON -DGGML_SYCL=ON -DGGML_OPENVINO=ON -DGGML_VULKAN=ON \
        "-DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}" \
        -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
        -DLLAMA_BUILD_TESTS=OFF \
        . && \
    cmake --build build --config Release -j"$(nproc)" && \
    cmake --install build --prefix ${INSTALL_ROOT} --component runtime && \
    cmake --install build --prefix ${INSTALL_ROOT} --component development

# ── ik_llama.cpp (CUDA) ──────────────────────────────────────────────────
WORKDIR /src/ik_llama.cpp
RUN rm -rf build && \
    cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DGGML_NATIVE=OFF \
        -DGGML_CUDA=ON \
        "-DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}" \
        -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs\ -lcuda\ -Wl,--allow-shlib-undefined \
        . && \
    cmake --build build --config Release -j"$(nproc)" --target llama-server && \
    # install as ik-llama-server to avoid colliding with llama.cpp's llama-server
    mkdir -p ${INSTALL_ROOT}/bin && \
    install -m 0755 build/bin/llama-server ${INSTALL_ROOT}/bin/ik-llama-server

# ── llama-swap (release binary) + vllm-wrapper (built from source) ───────
COPY install-llama-swap.sh /build/
COPY install-vllm-wrapper.sh /build/
RUN bash /build/install-llama-swap.sh "${LS_VERSION}" && \
    bash /build/install-vllm-wrapper.sh "${LS_VERSION}"

# Collect the two downloaded/built binaries into the install tree so the whole
# tree can be copied into the runtime stage in one step.
RUN install -m 0755 /install/bin/llama-swap      ${INSTALL_ROOT}/bin/llama-swap && \
    install -m 0755 /install/bin/vllm-wrapper    ${INSTALL_ROOT}/bin/vllm-wrapper && \
    rm -rf /install/bin/llama-swap /install/bin/vllm-wrapper

# Consolidate any runtime shared libraries the tools reference.
RUN find ${INSTALL_ROOT} -name '*.so*' -type f -exec cp -n {} ${INSTALL_ROOT}/lib/ \; 2>/dev/null || true

# ══════════════════════════════════════════════════════════════════════════
# STAGE 2 -- RUN (CUDA runtime). Drivers + the finished install tree.
# ══════════════════════════════════════════════════════════════════════════
FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04 AS runtime

ARG BACKEND=cuda
ENV DEBIAN_FRONTEND=noninteractive
ARG RUN_UID=1000

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl && rm -rf /var/lib/apt/lists/*

# Runtime drivers / libraries for every backend, copied from the builder stage
# (no network needed here; install-drivers.sh "run" reads them from the build).
COPY --from=builder /build /build
RUN bash /build/install-drivers.sh run all

# The complete, clean install tree produced by `cmake --install` in stage 1.
COPY --from=builder /opt/install /opt/install
RUN export PATH="/opt/install/bin:${PATH}" && \
    ( find /opt/install -name '*.so*' -type f -exec ln -sf {} /usr/local/lib/ \; ; true ) && \
    ldconfig

# llama-swap service files (kept from the original image layout).
COPY config.example.yaml /etc/llama-swap/config/config.yaml
COPY audiocpp-server.example.json /etc/llama-swap/audiocpp-server.example.json
RUN sed -i "s/__BACKEND__/${BACKEND}/" /etc/llama-swap/audiocpp-server.example.json && \
    mkdir -p /models && chown -R ${RUN_UID}:${RUN_UID} /etc/llama-swap /models && \
    echo "backends: cuda sycl openvino vulkan cpu (all-in-one)" > /versions.txt && \
    echo "build_timestamp: $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> /versions.txt

ENV PATH="/opt/install/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/install/lib:/opt/intel/oneapi/mkl/latest/lib64:/opt/intel/oneapi/mkl-devel/latest/lib64:/opt/intel/oneapi/compiler/latest/lib/ocloc:/opt/intel/oneapi/dpcpp/2025.1.3/lib/ocloc" \
    ONEAPI_ROOT=/opt/intel/oneapi \
    LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:${ONEAPI_ROOT}/mkl/latest/lib64"

WORKDIR /models
USER ${RUN_UID}
ENTRYPOINT ["llama-swap"]
CMD ["-config", "/etc/llama-swap/config/config.yaml", "-listen", "0.0.0.0:8080", "-watch-config"]
