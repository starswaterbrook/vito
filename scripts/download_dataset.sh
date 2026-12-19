#!/usr/bin/env bash

set -euo pipefail

readonly SHARD_COUNT=520
readonly SOURCE_SHARD_COUNT=2148
readonly SOURCE_URL="https://storage.googleapis.com/searchless_chess/data/train"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
output_dir="${repo_root}/data/train"

mkdir -p "${output_dir}"

for ((index = 0; index < SHARD_COUNT; index++)); do
    printf -v source_index "%05d" "${index}"
    printf -v source_count "%05d" "${SOURCE_SHARD_COUNT}"
    printf -v local_count "%05d" "${SHARD_COUNT}"

    source_name="action_value-${source_index}-of-${source_count}_data.bag"
    local_name="action_value-${source_index}-of-${local_count}_data.bag"

    wget \
        --tries=5 \
        --timeout=30 \
        --output-document="${output_dir}/${local_name}" \
        "${SOURCE_URL}/${source_name}"
done
