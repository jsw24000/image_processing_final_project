#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/lyra2_env.sh"
checkout="$(dirname "$LYRA2_SOURCE")"
revision="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"]["revision"])' "$PROJECT_ROOT/configs/lyra2-model-lock.json")"
official=https://github.com/nv-tlabs/lyra.git
fresh=false
if [[ ! -d "$checkout/.git" ]]; then
  [[ ! -e "$checkout" ]] || { echo 'Existing non-Git Lyra directory; preserve it first.' >&2; exit 1; }
  git clone --depth 1 --filter=blob:none --no-checkout "$official" "$checkout"
  fresh=true
fi
[[ "$(git -C "$checkout" remote get-url origin)" == "$official" ]] || {
  echo 'Unexpected upstream repository; refusing to alter it.' >&2; exit 1;
}
[[ "$fresh" == true || -z "$(git -C "$checkout" status --porcelain)" ]] || {
  echo 'Lyra checkout has modifications; preserve them before setup.' >&2; exit 1;
}
if ! git -C "$checkout" cat-file -e "$revision^{commit}" 2>/dev/null; then
  git -C "$checkout" fetch --depth 1 origin "$revision"
fi
# Git 2.34 requires --cone on init, not on set.
git -C "$checkout" sparse-checkout init --cone
git -C "$checkout" sparse-checkout set Lyra-2/lyra_2 Lyra-2/assets Lyra-2/scripts
git -C "$checkout" checkout --detach "$revision"
git -C "$checkout" submodule update --init --depth 1 \
  Lyra-2/lyra_2/_src/inference/vipe Lyra-2/lyra_2/_src/inference/depth_anything_3
git -C "$checkout" rev-parse HEAD
git -C "$checkout" submodule status -- \
  Lyra-2/lyra_2/_src/inference/vipe Lyra-2/lyra_2/_src/inference/depth_anything_3
