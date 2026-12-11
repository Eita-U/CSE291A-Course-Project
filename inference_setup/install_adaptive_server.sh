#!/usr/bin/env bash
set -euo pipefail

# Build the fit-gated adaptive llama-server in its own tree.
# This does not check out, patch, or build llama.cpp/. That tree stays the
# baseline produced by install_everything.sh.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LLAMA_DIR="$PROJECT_ROOT/llama.cpp-adaptive"
BASELINE_DIR="$PROJECT_ROOT/llama.cpp"

if [ "$LLAMA_DIR" = "$BASELINE_DIR" ]; then
    echo "Error: the adaptive tree must not be the baseline tree." >&2
    exit 1
fi

CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
VENV_DIR="$SCRIPT_DIR/.venv"
MODEL_FILE="models/qwen3-1.7b/Qwen3-1.7B-Q8_0.gguf"
PATCH="$SCRIPT_DIR/fit-gated-llama-server.patch"

baseline_digest() {
    local f digest=""
    for f in \
        "$BASELINE_DIR/tools/server/server-context.cpp" \
        "$BASELINE_DIR/tools/server/server-task.cpp" \
        "$BASELINE_DIR/tools/server/server-task.h" \
        "$BASELINE_DIR/tools/server/server-queue.cpp" \
        "$BASELINE_DIR/tools/server/server-queue.h"
    do
        if [ -f "$f" ]; then
            digest+="$(sha256sum "$f")"$'\n'
        fi
    done
    printf '%s' "$digest"
}

BASELINE_DIGEST="$(baseline_digest)"

sudo apt-get update
sudo apt-get install -y \
    git \
    cmake \
    build-essential \
    libcurl4-openssl-dev \
    pkg-config \
    pciutils \
    python3-venv \
    software-properties-common \
    ubuntu-drivers-common

if ! command -v nvidia-smi >/dev/null; then
    lspci | grep -qi nvidia || {
        echo "Error: no NVIDIA GPU found on this instance." >&2
        exit 1
    }

    sudo ubuntu-drivers install --gpgpu
    echo "NVIDIA driver installed. Reboot, then rerun this script." >&2
    exit 1
fi

nvidia-smi >/dev/null || {
    echo "Error: nvidia-smi failed. If the driver was just installed, reboot and rerun." >&2
    exit 1
}

if ! command -v nvcc >/dev/null; then
    if [ -x "$CUDA_BIN/nvcc" ]; then
        export PATH="$CUDA_BIN:$PATH"
        grep -qs "$CUDA_BIN" "$HOME/.bashrc" || echo "export PATH=$CUDA_BIN:\$PATH" >> "$HOME/.bashrc"
    else
        sudo add-apt-repository -y multiverse
        sudo apt-get update
        sudo apt-get install -y nvidia-cuda-toolkit
    fi
fi

command -v nvcc >/dev/null || {
    echo "Error: CUDA toolkit (nvcc) missing." >&2
    exit 1
}

nvidia-smi
nvcc --version

if [ ! -d "$LLAMA_DIR/.git" ]; then
    if [ -e "$LLAMA_DIR" ]; then
        echo "Error: $LLAMA_DIR exists but is not a Git repository." >&2
        exit 1
    fi

    git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi

cd "$LLAMA_DIR"

# Undo an earlier apply of this patch so a rerun starts from the pinned commit.
git checkout -- tools/server/server-context.cpp tools/server/server-queue.h tools/server/server-queue.cpp

LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-d854d98bae598388ecea1ed84396587e5edc326d}"

if [ "$(git rev-parse HEAD)" != "$(git rev-parse --verify --quiet "$LLAMA_CPP_COMMIT^{commit}" || true)" ]; then
    git fetch origin
    git checkout "$LLAMA_CPP_COMMIT"
fi

# Fit-gated concurrency only. The baseline KV-metrics patch is not applied here.
git apply -p0 "$PATCH"
echo "Applied fit-gated adaptive concurrency patch."

cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON

cmake --build build \
    --target llama-server \
    -j "${BUILD_JOBS:-2}"

BINARY="$LLAMA_DIR/build/bin/llama-server"

if [ ! -x "$BINARY" ]; then
    echo "Error: llama-server build failed." >&2
    exit 1
fi

cd "$PROJECT_ROOT"

if [ "$(baseline_digest)" != "$BASELINE_DIGEST" ]; then
    echo "Error: the baseline llama.cpp tree changed." >&2
    exit 1
fi

[ -x "$VENV_DIR/bin/python" ] || python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip --version >/dev/null 2>&1 || "$VENV_DIR/bin/python" -m ensurepip --upgrade

for requirements in inference_setup/requirements.txt requirements-backend.txt requirements-bench.txt; do
    if [ -f "$requirements" ]; then
        "$VENV_DIR/bin/python" -m pip install -r "$requirements"
    fi
done

"$VENV_DIR/bin/python" -m pip install 'huggingface_hub>=0.25,<2'

if [ ! -f "$MODEL_FILE" ]; then
    "$VENV_DIR/bin/python" -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='Qwen/Qwen3-1.7B-GGUF', filename='$(basename "$MODEL_FILE")', local_dir='$(dirname "$MODEL_FILE")')"
fi

sha256sum -c model.sha256

echo
echo "Adaptive llama-server built successfully."
echo "Binary: $BINARY"
echo "Commit: $(git -C "$LLAMA_DIR" rev-parse HEAD)"
echo "Baseline tree llama.cpp/ was not modified."
echo "Start with:"
echo "  LLAMA_SERVER_BIN=llama.cpp-adaptive/build/bin/llama-server PORT=8080 CTX_SIZE=8192 PARALLEL=4 GPU_LAYERS=99 KV_UNIFIED=1 bash inference_setup/start_server.sh"
