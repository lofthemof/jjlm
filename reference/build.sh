#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
cmake -S .reference/llama.cpp -B .reference/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=ON -DGGML_METAL=OFF -DGGML_BLAS=OFF \
  -DGGML_ACCELERATE=ON -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON
cmake --build .reference/build --target llama-bench -j 6
clang++ -std=c++20 -O3 -Wall -Wextra reference/logits.cpp \
  -I.reference/llama.cpp/include -I.reference/llama.cpp/ggml/include \
  -L.reference/build/src -L.reference/build/ggml/src \
  -lllama -lggml -lggml-cpu -lggml-base -framework Accelerate \
  -o .reference/build/bin/reference-logits
