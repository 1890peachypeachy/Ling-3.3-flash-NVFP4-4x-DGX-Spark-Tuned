#!/usr/bin/env bash
# Run once per shared checkpoint or copy the verified directory to all ranks.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
dest=${DRAFT_DIR:-/var/tmp/models/Ling-3.3-flash-dspark-7516999}
mkdir -p "$dest"
cd "$dest"
base=https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/resolve
rev=75169994ab632375fed7c84011b090390ab04abc
fetch() {
  local path=$1 r=$2 name=$3 hash=$4
  if [[ ! -e "$path" ]]; then
    curl -fSL --retry 3 -o "$path.part" "$base/$r/$name"
    echo "$hash  $path.part" | sha256sum -c -
    mv "$path.part" "$path"
  fi
  echo "$hash  $path" | sha256sum -c -
}
mkdir -p source
fetch source/config.json "$rev" config.json 56a2c7e004b3bec6666676877a5c4eec41e969b12eaddce1c5efe133be41008e
fetch draft_model.safetensors.index.json "$rev" draft_model.safetensors.index.json bdc1068b529c502826469ef836f6aba9fc5aa2e4b1dedb4f155cf004171c61f9
python3 "$root/scripts/make_draft.py" source config.json.part
echo '5ee07f1d4f5ac590800c812b38eb94f2b9fb8230b853194acc9a5ad35adb8359  config.json.part' | sha256sum -c -
mv config.json.part config.json
fetch draft_model.safetensors "$rev" draft_model.safetensors 2381082eb6eac4383306cce5e212b566094504befdf6cc0510e68b8c6b1c2dbd
