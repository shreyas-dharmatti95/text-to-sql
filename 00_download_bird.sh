#!/usr/bin/env bash
# 00_download_bird.sh — download BIRD into data/bird/
#
#   bash 00_download_bird.sh          # dev set only (start here, ~11 databases)
#   bash 00_download_bird.sh train    # also the train set (much larger download)
#
# If a link stops working, get the files from https://bird-bench.github.io
# and unzip them anywhere inside data/bird/ — the scripts search that folder.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/bird
cd data/bird

fetch () {   # $1 = name (dev|train)
  local name="$1"
  local url="https://bird-bench.oss-cn-beijing.aliyuncs.com/${name}.zip"
  if [ ! -f "${name}.zip" ]; then
    echo "⬇️  downloading ${url}"
    curl -L --fail -o "${name}.zip" "${url}"
  else
    echo "✓ ${name}.zip already downloaded"
  fi
  echo "📦 unzipping ${name}.zip"
  unzip -q -o "${name}.zip" -x "__MACOSX/*"
  # BIRD ships the databases as a zip *inside* the zip — unzip that too
  find . -name "${name}_databases.zip" -not -path "*/__MACOSX/*" | while read -r inner; do
    echo "📦 unzipping nested ${inner}"
    unzip -q -o "${inner}" -d "$(dirname "${inner}")" -x "__MACOSX/*"
  done
}

fetch dev
if [ "${1:-}" = "train" ]; then
  fetch train
fi

echo
echo "✅ done. Files found:"
find . -maxdepth 3 \( -name "*.json" -o -name "*_databases" \) -not -path "*/__MACOSX/*" | sort
