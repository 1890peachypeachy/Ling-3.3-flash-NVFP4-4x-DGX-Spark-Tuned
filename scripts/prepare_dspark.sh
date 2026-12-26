#!/usr/bin/env bash
# Run once per shared checkpoint or copy the verified directory to all ranks.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
dest=${DRAFT_DIR:-/var/tmp/models/Ling-3.3-flash-dspark-5f452e1}
mkdir -p "$dest"
cd "$dest"
base=https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/resolve
meta=209b980dcb8f20f130dabf04f279fdb4ecfe6f0c
weights=5f452e1905d30e78829b2fb0b3bdd9ad461c80db
fetch() {
  local path=$1 rev=$2 name=$3 hash=$4
  if [[ ! -e "$path" ]]; then
    curl -fSL --retry 3 -o "$path.part" "$base/$rev/$name"
    echo "$hash  $path.part" | sha256sum -c -
    mv "$path.part" "$path"
  fi
  echo "$hash  $path" | sha256sum -c -
}
mkdir -p source
fetch source/config.json "$meta" config.json 56a2c7e004b3bec6666676877a5c4eec41e969b12eaddce1c5efe133be41008e
fetch draft_model.safetensors.index.json "$meta" draft_model.safetensors.index.json bdc1068b529c502826469ef836f6aba9fc5aa2e4b1dedb4f155cf004171c61f9
python3 "$root/scripts/make_draft.py" source config.json.part
echo '5ee07f1d4f5ac590800c812b38eb94f2b9fb8230b853194acc9a5ad35adb8359  config.json.part' | sha256sum -c -
mv config.json.part config.json
fetch draft_model.safetensors "$weights" draft_model.safetensors 8a7fef9dfd2bd737b9d929c71ce2294cac2d09485349926809d681b9a5afa9a0
