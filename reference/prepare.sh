#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
commit=26c4f74c721af944961d61e71f27a9ad41021027
revision=23749fefcc72300e3a2ad315e1317431b06b590a
sha=9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031
model=Qwen3-0.6B-Q8_0.gguf
src=.reference/llama.cpp
mkdir -p .reference
if [[ ! -d $src ]]; then
    git init -q "$src"
    git -C "$src" fetch --depth 1 https://github.com/ggml-org/llama.cpp "$commit"
    git -C "$src" checkout -q --detach FETCH_HEAD
fi
if [[ $(git -C "$src" rev-parse HEAD) != "$commit" || -n $(git -C "$src" status --porcelain) ]]; then
    echo "Expected a clean llama.cpp checkout at $commit" >&2
    exit 1
fi
if [[ ! -f .reference/$model ]]; then
    curl -fL --retry 3 -o ".reference/$model.part" \
        "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/$revision/$model"
    echo "$sha  .reference/$model.part" | shasum -a 256 -c -
    mv ".reference/$model.part" ".reference/$model"
fi
echo "$sha  .reference/$model" | shasum -a 256 -c -
bash reference/build.sh
