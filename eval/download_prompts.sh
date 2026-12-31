#!/usr/bin/env bash
# Download the VBench prompts into eval/prompts/:
#   all_dimension_longer.txt   CogVideoX-1.5 and Wan2.1
#   hunyuan_all_dimension.txt  HunyuanVideo
set -euo pipefail

COMMIT=45938148fff724f21781868796429ea317ecad3c
BASE=https://raw.githubusercontent.com/Vchitect/VBench/$COMMIT/prompts/augmented_prompts
DIR="$(cd "$(dirname "$0")" && pwd)/prompts"

mkdir -p "$DIR"
curl -fsSL "$BASE/gpt_enhanced_prompts/all_dimension_longer.txt" -o "$DIR/all_dimension_longer.txt"
curl -fsSL "$BASE/hunyuan_all_dimension.txt" -o "$DIR/hunyuan_all_dimension.txt"

cd "$DIR"
sha256sum -c - <<'EOF'
58ed0665de52c1bdb4820af01327f5cc1138bedbeedcc63902751056f6bf5768  all_dimension_longer.txt
bb1f6c7c27390eb268ef1e25faa196169ee7dc8a30741290bdd9c30c5970d9fe  hunyuan_all_dimension.txt
EOF
