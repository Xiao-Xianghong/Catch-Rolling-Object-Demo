#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

fetch() {
    local url="$1" target="$2"
    [[ -s "$target" ]] && return 0
    mkdir -p -- "$(dirname -- "$target")"
    curl --fail --show-error --location --retry 3 --connect-timeout 20 --output "$target.partial" "$url"
    mv -- "$target.partial" "$target"
}

piper_rev=10eb262ca3456da124c9eac08410277eece9b319
piper_asset=piper_girpper_D435
piper_url="https://raw.githubusercontent.com/agilexrobotics/agx_arm_sim/$piper_rev/agx_arm_description/urdf/USD/$piper_asset"
for file in "$piper_asset.usd" configuration/"$piper_asset"_base.usd \
    configuration/"$piper_asset"_physics.usd configuration/"$piper_asset"_robot.usd \
    configuration/"$piper_asset"_sensor.usd; do
    fetch "$piper_url/$file" "assets/$piper_asset/$file"
done
if [[ "${1:-}" == --robot-only ]]; then
    exit 0
fi

sam_rev=2b90b9f5ceec907a1c18123530e92e794ad901a4
sam_src=third_party/sam2
if [[ ! -f "$sam_src/sam2/configs/sam2.1/sam2.1_hiera_t.yaml" ]]; then
    temp_dir="$(mktemp -d)"
    trap 'rm -rf -- "$temp_dir"' EXIT
    fetch "https://codeload.github.com/facebookresearch/sam2/tar.gz/$sam_rev" "$temp_dir/sam2.tar.gz"
    mkdir -p -- "$sam_src"
    tar xzf "$temp_dir/sam2.tar.gz" --strip-components=1 -C "$sam_src"
fi
fetch https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt models/sam2.1_hiera_tiny.pt

dino=https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71
for file in config.json preprocessor_config.json tokenizer.json tokenizer_config.json \
    special_tokens_map.json added_tokens.json vocab.txt model.safetensors; do
    fetch "$dino/$file" "models/grounding-dino-tiny/$file"
done
