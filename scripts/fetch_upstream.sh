#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/runtime_env.sh"
revision=424db4487de308a39e5137afbe85e7568a96193f
if [[ ! -d "$FLASHWORLD_SOURCE/.git" ]]; then
  git clone https://github.com/imlixinyang/FlashWorld.git "$FLASHWORLD_SOURCE"
fi
if [[ -n "$(git -C "$FLASHWORLD_SOURCE" status --porcelain)" ]]; then
  echo 'Upstream checkout has modifications; preserve them before setup.' >&2
  exit 1
fi
git -C "$FLASHWORLD_SOURCE" checkout --detach "$revision"
git -C "$FLASHWORLD_SOURCE" rev-parse HEAD
