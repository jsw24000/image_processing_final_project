#!/usr/bin/env bash
# Optional, offline-at-runtime Stage 1 model. Never alter the Stage 2 manifest.
set -euo pipefail
source "$(dirname "$0")/runtime_env.sh"
root="$FLASHWORLD_DATA_ROOT"
findmnt -T "$root"
df -hT "$root"
[[ -d "$root" && -w "$root" && "$(findmnt -n -o TARGET -T "$root")" != / ]] || exit 1

file=RealESRGAN_x2plus.pth
target="$root/models/$file"
sha="$(python -c 'from backend.services.image_translation.super_resolution import WEIGHTS_SHA256; print(WEIGHTS_SHA256)')"
verify() {
  printf '%s  %s\n' "$sha" "$1" | sha256sum --check
}
if [[ -e "$target" ]]; then
  verify "$target"
  exit 0
fi
mkdir -p "$root/models"
part="$(mktemp "$root/models/$file.XXXXXX")"
trap 'rm -f -- "$part"' EXIT
curl --fail --location --proto '=https' --output "$part" \
  "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/$file"
verify "$part"
mv -n -- "$part" "$target"
verify "$target"
