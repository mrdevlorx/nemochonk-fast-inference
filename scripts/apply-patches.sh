#!/usr/bin/env bash
# Apply the NemoChonk NVFP4-Spark patches to the pinned Hyperflare checkouts.
#
# Expected layout:
#   $HYPERFLARE_ROOT/core      hyperflare-inference checkout
#   $HYPERFLARE_ROOT/recipes   hyperflare-recipes checkout
# Default root: $HOME/.local/share/eurokitty/engines/hyperflare
#
# Usage:
#   HYPERFLARE_ROOT=/path/to/hyperflare ./scripts/apply-patches.sh
#
# The script is idempotent: an already-applied patch is reported and skipped.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HF_ROOT="${HYPERFLARE_ROOT:-$HOME/.local/share/eurokitty/engines/hyperflare}"
CORE="$HF_ROOT/core"
RECIPES="$HF_ROOT/recipes"
CORE_PATCH="$HERE/patches/0001-core-storage-high-window.patch"
CORE_PUBLISHER_PATCH="$HERE/patches/0003-core-publisher-checkpoint-fallback.patch"
RECIPE_PATCH="$HERE/patches/0002-recipes-mistral5-nvfp4-dual.patch"

EXPECTED_CORE="434b732f30e3522d6c27b844be1b2cf6b7d83f1a"
EXPECTED_RECIPES="9c9d48606eda60b89e3028c3be4ac2c8b91a5818"

[ -d "$CORE/.git" ] || { echo "missing git checkout: $CORE" >&2; exit 1; }
[ -d "$RECIPES/.git" ] || { echo "missing git checkout: $RECIPES" >&2; exit 1; }
[ -f "$CORE_PATCH" ] && [ -f "$CORE_PUBLISHER_PATCH" ] && [ -f "$RECIPE_PATCH" ] || { echo "patch files missing" >&2; exit 1; }

check_head() {
    local dir="$1" expected="$2" label="$3" actual
    actual="$(git -C "$dir" rev-parse HEAD)"
    if [ "$actual" != "$expected" ]; then
        echo "WARNING: $label is at $actual, not pinned $expected." >&2
        echo "         The patches were made for the pinned commit; expect conflicts on other revisions." >&2
    fi
}
check_head "$CORE" "$EXPECTED_CORE" "hyperflare-inference"
check_head "$RECIPES" "$EXPECTED_RECIPES" "hyperflare-recipes"

apply_once() {
    local dir="$1" patch="$2" label="$3"
    if git -C "$dir" apply --reverse --check "$patch" >/dev/null 2>&1; then
        echo "already applied: $label"
        return 0
    fi
    if ! git -C "$dir" apply --check "$patch" >/dev/null 2>&1; then
        echo "ERROR: $label does not apply cleanly to $dir" >&2
        git -C "$dir" apply --stat "$patch" >&2 || true
        exit 1
    fi
    git -C "$dir" apply "$patch"
    echo "applied: $label -> $dir"
}

apply_once "$CORE" "$CORE_PATCH" "core-storage-high-window"
apply_once "$CORE" "$CORE_PUBLISHER_PATCH" "core-publisher-checkpoint-fallback"
apply_once "$RECIPES" "$RECIPE_PATCH" "mistral5-nvfp4-dual"

# Syntax check only; the deployment guide builds and links the real environment.
python3 -m py_compile \
    "$CORE/ignition/preparation/core_storage.py" \
    "$CORE/ignition/cli/serve.py" \
    "$RECIPES/hyperflare_recipes/recipes/mistral5/bootstrap.py" \
    "$RECIPES/hyperflare_recipes/recipes/mistral5/config.py" \
    "$RECIPES/hyperflare_recipes/recipes/mistral5/decoder.py" \
    "$RECIPES/hyperflare_recipes/recipes/mistral5/gdp.py" \
    "$RECIPES/hyperflare_recipes/recipes/mistral5/recipe.py" \
    "$RECIPES/hyperflare_recipes/recipes/mistral5/weights.py"
echo "patches present; python syntax OK"
