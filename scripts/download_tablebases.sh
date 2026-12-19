#!/usr/bin/env bash

set -euo pipefail

readonly GAVIOTA_URL="https://tablebase.lichess.ovh/tables/standard/Gaviota"
readonly SYZYGY_URL="http://tablebase.sesse.net/syzygy/3-4-5/"

readonly GAVIOTA_FILES=(
    kbbk.gtb.cp4
    kbk.gtb.cp4
    kbkb.gtb.cp4
    kbkn.gtb.cp4
    kbkp.gtb.cp4
    kbnk.gtb.cp4
    kbpk.gtb.cp4
    knk.gtb.cp4
    knkn.gtb.cp4
    knkp.gtb.cp4
    knnk.gtb.cp4
    knpk.gtb.cp4
    kpk.gtb.cp4
    kpkp.gtb.cp4
    kppk.gtb.cp4
    kqbk.gtb.cp4
    kqk.gtb.cp4
    kqkb.gtb.cp4
    kqkn.gtb.cp4
    kqkp.gtb.cp4
    kqkq.gtb.cp4
    kqkr.gtb.cp4
    kqnk.gtb.cp4
    kqpk.gtb.cp4
    kqqk.gtb.cp4
    kqrk.gtb.cp4
    krbk.gtb.cp4
    krk.gtb.cp4
    krkb.gtb.cp4
    krkn.gtb.cp4
    krkp.gtb.cp4
    krkr.gtb.cp4
    krnk.gtb.cp4
    krpk.gtb.cp4
    krrk.gtb.cp4
)

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
gaviota_dir="${repo_root}/tablebases/gaviota"
syzygy_dir="${repo_root}/tablebases/syzygy"

mkdir -p "${gaviota_dir}" "${syzygy_dir}"

for filename in "${GAVIOTA_FILES[@]}"; do
    wget --output-document="${gaviota_dir}/${filename}" "${GAVIOTA_URL}/${filename}"
done

mapfile -t syzygy_files < <(
    wget --quiet --output-document=- "${SYZYGY_URL}" \
        | grep -oE 'href="[^"/]+\.(rtbw|rtbz)"' \
        | sed -E 's/^href="//; s/"$//' \
        | sort -u
)

for filename in "${syzygy_files[@]}"; do
    wget --output-document="${syzygy_dir}/${filename}" "${SYZYGY_URL}${filename}"
done
